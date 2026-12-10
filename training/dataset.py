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
from scipy.ndimage import gaussian_filter, map_coordinates

from . import grids
from .cloudmask import get_bank

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP = {"mur": np.timedelta64(1, "D"), "llc": np.timedelta64(1, "h"), "jaxa": np.timedelta64(1, "h")}
MIN_OCEAN, MIN_OBS = 0.3, 0.3        # patch 内海域 / 有效观测占比下限
MIN_VIS = 0.01                       # 高缺失下 patch 内可见像素下限（相对海域）；低于它无法中心化
MIN_VIS_PX = 64                      # 同时要求绝对像素数，避免小海域块被误判


def _block_sum(a, ys, xs):
    """按 ys/xs 给出的切点做二维分块求和（np.add.reduceat，避免 Python 循环）。"""
    return np.add.reduceat(np.add.reduceat(a, ys[:-1], axis=0), xs[:-1], axis=1)


def coarse_grid(x, V, mu0, gy=96, gx=72):
    """整场 → (gy,gx) 粗尺度场（°C）。只用可见像素 V，绝不碰云下真值。

    每格先取可见像素均值；整格无观测的格用多尺度归一化卷积外推，最后仍缺的用全局 mu0。
    """
    H, W = x.shape
    ys = np.linspace(0, H, gy + 1).astype(int)
    xs = np.linspace(0, W, gx + 1).astype(int)
    num = _block_sum(np.where(V, x, 0.0).astype("f8"), ys, xs)
    den = _block_sum(V.astype("f8"), ys, xs)
    c = np.where(den > 0.5, num / np.maximum(den, 1e-9), np.nan)
    for sg in (1, 2, 4, 8, 16, 32):             # 由细到粗补空格子
        m = np.isfinite(c)
        if m.all():
            break
        n2 = gaussian_filter(np.where(m, c, 0.0), sg)
        d2 = gaussian_filter(m.astype("f8"), sg)
        # 只接受本尺度下确有邻近观测支撑的格子；d2≈0 时 n2/d2 会退化成 0 °C，
        # 必须留给更大尺度，否则陆地深处会被填成 0 并在海岸处被双线性混进 patch。
        ok = ~m & (d2 > 1e-3)
        c = np.where(ok, n2 / np.maximum(d2, 1e-9), c)
    return np.where(np.isfinite(c), c, mu0)


def crop_coarse(c, y0, x0, P, shape, mu0, scale):
    """把粗尺度场双线性取样到 patch 区域，并按全局 mu 归一化（保留绝对量级）。"""
    H, W = shape
    gy, gx = c.shape
    yy = (np.arange(y0, y0 + P) + 0.5) / H * gy - 0.5
    xx = (np.arange(x0, x0 + P) + 0.5) / W * gx - 0.5
    gyi, gxi = np.meshgrid(yy, xx, indexing="ij")
    g = map_coordinates(c, np.stack([gyi, gxi]), order=1, mode="nearest")
    return ((g - mu0) / scale).astype("f4")
SPLIT_FRAC = (0.8, 0.1, 0.1)         # train / val / test（用户 2026-12-06 指定 8:1:1）
SPLIT_IDS = {"train": 0, "val": 1, "test": 2}
# 划分方式（用户 2026-12-06 指定）：
#   chrono  ：整体按时间顺序切（MUR 24 年、JAXA 10 年，时间够长，季节自然覆盖）
#   monthly ：每个自然月内部按时间顺序切（LLC 只有约 14 个月，整体切会让 val/test 全落在秋季）
SPLIT_MODE = {"mur": "chrono", "jaxa": "chrono", "llc": "monthly"}


def _cut(n, frac=SPLIT_FRAC):
    a = int(round(n * frac[0]))
    b = int(round(n * (frac[0] + frac[1])))
    lab = np.zeros(n, "i1")
    lab[a:b], lab[b:] = 1, 2
    return lab


def split_labels(t, mode="chrono", frac=SPLIT_FRAC):
    """逐帧划分标签：0=train 1=val 2=test。t 须按时间升序。

    chrono ：全部帧按时间顺序 8:1:1。
    monthly：每个自然月内按时间顺序 8:1:1（月初 train、月中后段 val、月末 test）。
    多帧窗口是否合法由调用方检查"窗口内所有帧同一标签"，因此窗口不会跨段。
    """
    assert np.all(np.diff(t) > np.timedelta64(0, "s")), "时间戳必须严格升序"
    if mode == "chrono":
        return _cut(len(t), frac)
    assert mode == "monthly", mode
    month = t.astype("datetime64[M]")
    lab = np.empty(len(t), "i1")
    for m in np.unique(month):
        idx = np.where(month == m)[0]
        lab[idx] = _cut(len(idx), frac)
    return lab


def split_bounds(t, frac=SPLIT_FRAC):
    """chrono 模式下各段的 [起, 止) 时间，只用于日志打印。"""
    lab = _cut(len(t), frac)
    out = {}
    for name, k in SPLIT_IDS.items():
        i = np.where(lab == k)[0]
        out[name] = (t[i[0]], t[i[-1]] + np.timedelta64(1, "s"))
    return out


def load_norm(path=None):
    c = yaml.safe_load(open(path or os.path.join(ROOT, "configs", "data", "norm.yaml")))
    return float(c["mu"]), float(c["scale"])


class SSTDataset(torch.utils.data.Dataset):
    def __init__(self, source, patch=256, frames=1, length=10000, ratio=(0.1, 0.8), seed=0,
                 center="global", scale=None, split="all", global_ctx=False,
                 gctx_gy=96, gctx_gx=72, target="all", min_vis=True,
                 global_in=False, gin_shape=(88, 120), fusion=False, static_geo=False):
        """center="global"：x_norm=(x-mu_全局)/scale（2026-12-05 之前的做法）；
        center="visible"：mu 换成本样本 V 内（整窗口所有帧）观测的均值；只用观测像素，不泄漏云洞真值。
        scale=None 用 norm.yaml 的全局 std；center="visible" 时应传入 patch 内 std 的 RMS，
        否则归一化后的信号 std 远小于 1，与 sigma_data 不匹配（实测 0.30 vs 设计值 1.0）。
        split="train"/"val"/"test"：按时间顺序 8:1:1 切分，多帧窗口整段必须落在同一段内；
        "all"：不切分（2026-12-06 之前的全部实验都是这样，训练与验证日期重叠）。

        以下三项 2026-12-06 新增（12 帧时空重建），默认值 = 旧行为：
        target="last"：只重建最后一帧——L 只在第 T 帧非零；前 T-1 帧只作条件，其 x 只保留
            可见像素（x=y，云下不给真值，杜绝过去帧云下真值经加噪输入泄漏）；云洞缺失率按
            第 T 帧计。
        min_vis=False：去掉"patch 可见像素过少就重抽云掩码"的门槛，让模型练本地零观测的情形
            （推理时这类块照样出现；时序与全局分支提供信息）。
        global_in=True：额外返回 Gx (T,3,gy,gx)：整场按块平均到 gin_shape 的低分辨率输入，
            通道 = [可见像素块均值（全局 mu/scale 归一化，无观测格填 0）, 块内可见覆盖率,
            块内海域比例]；只用可见像素，不碰云下真值。以及 pos (4,) = patch 在整场中的
            [y0/H, x0/W, P/H, P/W]。"""
        assert target in ("all", "last")
        # fusion=True（早期融合，需 target=last、global_in）：额外返回
        #   C  (1, 2T+1, P, P)：[y_1..y_T, V_1..V_T, E_T]，网络条件通道（只含可见观测）
        #   Gt (1, gy, gx)    ：第 T 帧真值的海域块均值（归一化），全局分支辅助监督的**标签**
        #   Gm (1, gy, gx)    ：Gt 有效格（块内有海域）
        assert not fusion or (target == "last" and global_in), "fusion 需要 target=last 且 global_in"
        self.fusion = bool(fusion)
        self.target, self.min_vis = target, bool(min_vis)
        self.global_in, self.gin_shape = bool(global_in), tuple(gin_shape)
        assert source in ("mur", "llc", "jaxa")
        assert center in ("global", "visible")
        assert split in ("all", "train", "val", "test")
        self.center, self.split = center, split
        self.global_ctx, self.gctx_gy, self.gctx_gx = global_ctx, gctx_gy, gctx_gx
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
        # 静态地理通道（2026-12-09）：云洞里唯一的非观测信息。depth/dist/slope 各自归一化到
        # O(1)，陆地恒为 0（与 E 掩码配合，网络能区分"浅海"与"陆地"）。
        self.static_geo = bool(static_geo)
        if self.static_geo:
            g = np.load(os.path.join(ROOT, "cache", "static", "geo.npz"))
            dep = np.clip(np.log1p(g["depth"]) / np.log1p(6000.0), 0.0, 1.0)
            dis = np.clip(g["dist"] / 300.0, 0.0, 1.0)
            slp = np.clip(np.log1p(g["slope"]) / np.log1p(280.0), 0.0, 1.0)
            self.geo = np.stack([dep, dis, slp]).astype("f4")      # (3,H,W)
        ok = done.copy()
        if source == "jaxa":                                   # 有效观测比例太低的帧没有训练价值
            ok &= self.stats >= MIN_OBS * self.ocean.mean()
        # 合法起点：窗口内每帧完成、且时间戳严格等间隔
        if split != "all":
            self.split_mode = SPLIT_MODE[source]
            lab = split_labels(self.t, self.split_mode)
            want = SPLIT_IDS[split]
            sel = np.where(lab == want)[0]
            self.split_range = (str(self.t[sel[0]]), str(self.t[sel[-1]]))
        starts = []
        for i in np.where(ok[: self.N - frames + 1])[0]:
            if split != "all" and not np.all(lab[i:i + frames] == want):
                continue                                       # 整个窗口必须落在本段内，防止跨段泄漏
            if ok[i:i + frames].all() and (frames == 1 or
                    np.all(np.diff(self.t[i:i + frames]) == STEP[source])):
                starts.append(i)
        self.starts = np.array(starts)
        assert len(self.starts) > 0, f"{source}/{split}: 没有可用窗口"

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
        need = max(MIN_VIS_PX, MIN_VIS * eo.sum())
        rf = -1 if self.target == "last" else 0    # 缺失率按被重建的那一帧计
        for _ in range(20 if self.min_vis else 1):  # 高缺失率下重抽，避免整块零观测的退化样本
            C, j = get_bank().sample(sl, region, T, rng, ratio=self.ratio, return_index=True,
                                     ratio_frame=rf)
            if self.source == "jaxa":
                S = C & ms                         # 只从真实观测里抽
                V = ms & ~S
                L = S
                E = np.broadcast_to(eo, ms.shape).copy()
            else:
                E = ms.copy()                      # 模式场：整场可信
                V = E & ~C
                L = E & C
            if not self.min_vis or V.sum() >= need:
                break
        assert self.source != "jaxa" or (L <= ms).all(), "泄漏：计损位置落在真实缺测上"
        if self.target == "last":
            L = L.copy()
            L[:-1] = False                         # 只在第 T 帧计损
        mu = float(xs[V].mean()) if (self.center == "visible" and V.any()) else self.mu
        assert np.isfinite(mu), "V 为空且 center 不是 global"
        xn = np.where(ms, (xs - mu) / self.scale, 0.0).astype("f4")
        if self.target == "last":
            xn[:-1] = np.where(V[:-1], xn[:-1], 0.0)   # 过去帧只留可见像素，云下不给真值
        Vf, Ef, Lf = (a.astype("f4")[:, None] for a in (V, E, L))
        x = torch.from_numpy(xn)[:, None]
        out = dict(x=x, y=x * torch.from_numpy(Vf), V=torch.from_numpy(Vf),
                   E=torch.from_numpy(Ef), L=torch.from_numpy(Lf),
                   mu=torch.tensor(mu, dtype=torch.float32),
                   t=str(self.t[s]), yx=(y0, x0))
        if self.global_ctx:
            g = self._coarse(s, j, sl)                       # (P,P)，只用可见像素
            out["G"] = torch.from_numpy(np.repeat(g[None, None], T, axis=0))   # (T,1,P,P)
        if self.global_in:
            out["Gx"] = torch.from_numpy(self._global_lowres(s, j, region if self.source != "jaxa"
                                                            else None))
            out["pos"] = torch.tensor([y0 / H, x0 / W, P / H, P / W], dtype=torch.float32)
        if self.fusion:
            yv = (x * torch.from_numpy(Vf))[:, 0]                       # (T,P,P)
            out["C"] = torch.cat([yv, torch.from_numpy(Vf)[:, 0],
                                  torch.from_numpy(Ef)[-1:, 0]], 0)[None]   # (1,2T+1,P,P)
            gt, gm = self._coarse_truth(s)
            out["Gt"], out["Gm"] = torch.from_numpy(gt)[None], torch.from_numpy(gm)[None]
        if self.static_geo:                       # 静态地理：不随时间变，单独一路返回
            out["P"] = torch.from_numpy(self.geo[:, sl[0], sl[1]]).float()[None]   # (1,3,P,P)
        return out

    def _full_masks(self, s, j):
        """整场 (T,H,W) 的 E/V，与 patch 内的构造逐位同一规则（check_dataset_t12.py 核对）。"""
        T, full = self.T, (slice(None), slice(None))
        bank = get_bank()
        xs_f, ms_f = zip(*[self._frame(s + t) for t in range(T)])
        xs_f, ms_f = np.stack(xs_f), np.stack(ms_f)
        # 与 bank.raw 同一取帧规则：连续小时则 j..j+T-1，否则同一帧复制
        cons = (j + T <= bank.N and bool(bank.ok[j:j + T].all()) and
                (T == 1 or bool(np.all(np.diff(bank.t[j:j + T]) == np.timedelta64(1, "h")))))
        idxs = list(range(j, j + T)) if cons else [j] * T
        miss = np.stack([bank.missing(i, full) for i in idxs])
        if self.source == "jaxa":
            S = miss & ms_f
            E_f = np.broadcast_to(self.ocean, ms_f.shape)
            V_f = ms_f & ~S
        else:
            region = ms_f.all(0)
            E_f = ms_f
            V_f = E_f & ~(miss & region)
        return xs_f, E_f, V_f

    def _coarse_truth(self, s):
        """第 T 帧真值在有效海域上的块均值（归一化）与有效格掩码。只作训练标签。"""
        x, m = self._frame(s + self.T - 1)
        H, W = grids.SHAPE
        gy, gx = self.gin_shape
        ys = np.linspace(0, H, gy + 1).astype(int)
        xs_ = np.linspace(0, W, gx + 1).astype(int)
        num = _block_sum(np.where(m, x, 0.0).astype("f8"), ys, xs_)
        den = _block_sum(m.astype("f8"), ys, xs_)
        gm = den > 0
        gt = np.where(gm, (num / np.maximum(den, 1.0) - self.mu) / self.scale, 0.0)
        return gt.astype("f4"), gm.astype("f4")

    def _global_lowres(self, s, j, _region_unused=None):
        """整场 → (T,3,gy,gx)：[可见块均值(归一化), 可见覆盖率, 海域比例]。只用 V。"""
        xs_f, E_f, V_f = self._full_masks(s, j)
        H, W = grids.SHAPE
        gy, gx = self.gin_shape
        ys = np.linspace(0, H, gy + 1).astype(int)
        xs_ = np.linspace(0, W, gx + 1).astype(int)
        area = _block_sum(np.ones((H, W)), ys, xs_)
        out = np.zeros((self.T, 3, gy, gx), "f4")
        for t in range(self.T):
            v = V_f[t]
            num = _block_sum(np.where(v, xs_f[t], 0.0).astype("f8"), ys, xs_)
            den = _block_sum(v.astype("f8"), ys, xs_)
            mean = np.where(den > 0, num / np.maximum(den, 1.0), np.nan)
            out[t, 0] = np.where(den > 0, (mean - self.mu) / self.scale, 0.0)
            out[t, 1] = den / area
            out[t, 2] = _block_sum(np.asarray(E_f[t], "f8"), ys, xs_) / area
        return out

    def _coarse(self, s, j, sl):
        """整场粗尺度场（只用可见像素），取样到 patch 并按**全局** mu 归一化。

        用全局 mu 而不是 patch 可见均值，是为了把这个通道做成"绝对量级"的参考：
        center=visible 已经把主通道的绝对温度减掉了，模型否则不知道这块是 18 还是 28 °C。
        """
        full = (slice(None), slice(None))
        x = np.asarray(self.sst[s], dtype="f8")
        vis = np.isfinite(x) & self.ocean
        if self.ql is not None:
            vis &= np.asarray(self.ql[s]) >= 4
        M = get_bank().missing(j, full) & vis
        c = coarse_grid(x, vis & ~M, self.mu, self.gctx_gy, self.gctx_gx)
        return crop_coarse(c, sl[0].start, sl[1].start, self.patch, grids.SHAPE,
                           self.mu, self.scale)
