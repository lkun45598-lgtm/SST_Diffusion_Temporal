"""SST patch Dataset（单帧 / 连续小时多帧窗口），按 docs/implementation_plan.md §4、§8 的 E/V/H 语义。

返回 dict（全是 float32 张量，T=帧数，单帧 T=1）：
  x   (T,1,H,W)  归一化后的真值，E 外与无效位置填 0（仅作数值占位，由掩码区分）
  y   (T,1,H,W)  观测 = x·V
  V   (T,1,H,W)  可见观测 1/0
  E   (T,1,H,W)  参与扩散的海域 1/0
  L   (T,1,H,W)  计损位置 1/0（H = E \\ V 且真值可信）

阶段语义：
  mur / llc （整场标签）：E = 联合海域 ∧ 本帧有限；人工云 C 在 E 内；V = E − C；L = C。
  jaxa （真实观测）：M_real = isfinite ∧ ql>=4 ∧ 海域；人工 S 只从 M_real 内抽；
      V = M_real − S；L = S。**真实缺测（云下）既不在 V 也不在 L，断言保证 L ⊆ M_real。**
多帧：LLC 要求窗口内每帧时间戳严格相差 1 小时；JAXA/MUR 按各自缓存序号连续（JAXA 同样检查 1 小时）。
"""
import json, os
import numpy as np
import torch
import yaml

from . import grids
from .cloudmask import get_bank

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP = {"mur": np.timedelta64(1, "D"), "llc": np.timedelta64(1, "h"), "jaxa": np.timedelta64(1, "h")}
MIN_OCEAN, MIN_OBS = 0.3, 0.3        # patch 内海域 / 有效观测占比下限


def load_norm(path=None):
    c = yaml.safe_load(open(path or os.path.join(ROOT, "configs", "data", "norm.yaml")))
    return float(c["mu"]), float(c["scale"])


class SSTDataset(torch.utils.data.Dataset):
    def __init__(self, source, patch=256, frames=1, length=10000, ratio=(0.1, 0.8), seed=0,
                 center="global", scale=None):
        """center="global"：x_norm=(x-mu_全局)/scale（2026-12-05 之前的做法）；
        center="visible"：mu 换成本样本 V 内（整窗口所有帧）观测的均值；只用观测像素，不泄漏云洞真值。
        scale=None 用 norm.yaml 的全局 std；center="visible" 时应传入 patch 内 std 的 RMS，
        否则归一化后的信号 std 远小于 1，与 sigma_data 不匹配（实测 0.30 vs 设计值 1.0）。"""
        assert source in ("mur", "llc", "jaxa")
        assert center in ("global", "visible")
        self.center = center
        self.source, self.patch, self.T, self.length = source, patch, frames, length
        self.ratio, self.seed = ratio, seed
        self.mu, self.scale_global = load_norm()
        self.scale = float(scale) if scale else self.scale_global
        d = os.path.join(ROOT, "cache", source)
        idx = json.load(open(os.path.join(d, "index.json")))
        self.N = len(idx)
        self.t = np.array([np.datetime64(e["time"]) for e in idx])
        self.sst = np.memmap(os.path.join(d, "sst.dat"), "f4", "r", shape=(self.N, *grids.SHAPE))
        self.ql = (np.memmap(os.path.join(d, "ql.dat"), "u1", "r", shape=(self.N, *grids.SHAPE))
                   if source == "jaxa" else None)
        self.stats = np.fromfile(os.path.join(d, "stats.dat"), "f4")
        done = np.load(os.path.join(d, "done.npy"))
        self.ocean = np.load(os.path.join(ROOT, "cache", "target_mask.npz"))["ocean"]
        ok = done.copy()
        if source == "jaxa":                                   # 有效观测比例太低的帧没有训练价值
            ok &= self.stats >= MIN_OBS * self.ocean.mean()
        # 合法起点：窗口内每帧完成、且时间戳严格等间隔
        starts = []
        for i in np.where(ok[: self.N - frames + 1])[0]:
            if ok[i:i + frames].all() and (frames == 1 or
                    np.all(np.diff(self.t[i:i + frames]) == STEP[source])):
                starts.append(i)
        self.starts = np.array(starts)
        assert len(self.starts) > 0, f"{source}: 没有可用窗口"

    def __len__(self):
        return self.length

    def _frame(self, i):
        x = np.asarray(self.sst[i])
        m = np.isfinite(x) & self.ocean
        if self.ql is not None:
            m &= np.asarray(self.ql[i]) >= 4
        return x, m

    def __getitem__(self, k):
        rng = np.random.default_rng((self.seed, k))
        P, T = self.patch, self.T
        H, W = grids.SHAPE
        for _ in range(50):                                    # 重采样直到 patch 内海域/观测足够
            s = int(self.starts[rng.integers(len(self.starts))])
            y0, x0 = int(rng.integers(0, H - P + 1)), int(rng.integers(0, W - P + 1))
            fr = [self._frame(s + j) for j in range(T)]
            sl = (slice(y0, y0 + P), slice(x0, x0 + P))
            xs = np.stack([f[0][sl] for f in fr])
            ms = np.stack([f[1][sl] for f in fr])             # 真实可信像素
            if ms.mean() >= (MIN_OCEAN if self.source != "jaxa" else MIN_OBS):
                eo = self.ocean[sl]
                if eo.mean() >= MIN_OCEAN:
                    break
        eo = self.ocean[sl]
        # 云洞形状取自真实 JAXA 缺失掩码；多帧窗口用连续小时的掩码，保留真实云移运动
        region = ms.all(0) if self.source != "jaxa" else ms.any(0)
        C = get_bank().sample(sl, region, T, rng, ratio=self.ratio)
        if self.source == "jaxa":
            S = C & ms                                         # 只从真实观测里抽
            V = ms & ~S
            L = S
            assert (L <= ms).all(), "泄漏：计损位置落在真实缺测上"
            E = np.broadcast_to(eo, ms.shape).copy()
        else:
            E = ms.copy()                                      # 模式场：整场可信
            V = E & ~C
            L = E & C
        mu = float(xs[V].mean()) if self.center == "visible" else self.mu
        assert np.isfinite(mu), "V 为空，无法逐样本中心化"
        xn = np.where(ms, (xs - mu) / self.scale, 0.0).astype("f4")
        Vf, Ef, Lf = (a.astype("f4")[:, None] for a in (V, E, L))
        x = torch.from_numpy(xn)[:, None]
        return dict(x=x, y=x * torch.from_numpy(Vf), V=torch.from_numpy(Vf),
                    E=torch.from_numpy(Ef), L=torch.from_numpy(Lf),
                    mu=torch.tensor(mu, dtype=torch.float32),
                    t=str(self.t[s]), yx=(y0, x0))
