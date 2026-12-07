"""人工云洞：形状一比一取自真实 JAXA 缺失掩码（用户 2026-12-04 指定）。

缺失 = ~(isfinite(sst) & quality_level >= 4)。流程：
  1. 从 JAXA 缓存随机取一帧（只用已构建完成的帧），在目标 patch 位置原样裁出缺失掩码；
  2. 掩码形状不做任何修改；缺失率不在目标区间就换一帧重抽；
  3. 多帧窗口用连续小时的真实掩码，保留真实的云移运动。

不整帧读盘，只读 patch 切片。
"""
import json, os
import numpy as np

from . import grids

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOUR = np.timedelta64(1, "h")


class RealCloudBank:
    """真实 JAXA 缺失掩码库。只持有 memmap，不在内存里整帧复制。"""

    def __init__(self, cache_dir=None):
        d = cache_dir or os.path.join(ROOT, "cache", "jaxa")
        idx = json.load(open(os.path.join(d, "index.json")))
        self.N = len(idx)
        self.t = np.array([np.datetime64(e["time"]) for e in idx])
        self.sst = np.memmap(os.path.join(d, "sst.dat"), "f4", "r", shape=(self.N, *grids.SHAPE))
        self.ql = np.memmap(os.path.join(d, "ql.dat"), "u1", "r", shape=(self.N, *grids.SHAPE))
        self.ok = np.load(os.path.join(d, "done.npy"))     # 构建中：只用已完成帧
        self.pool = np.where(self.ok)[0]
        assert len(self.pool) > 0, "JAXA 缓存里没有已完成的帧"

    def cons_pool(self, T):
        """能起 T 个连续小时（且都已构建）的起点；按 T 缓存。"""
        if not hasattr(self, "_cons"):
            self._cons = {}
        if T not in self._cons:
            ok, hr = self.ok, np.diff(self.t) == HOUR
            c = [i for i in self.pool
                 if i + T <= self.N and ok[i:i + T].all() and hr[i:i + T - 1].all()]
            assert c, f"JAXA 缓存里没有 {T} 连续小时的窗口"
            self._cons[T] = np.array(c)
        return self._cons[T]

    def missing(self, i, sl):
        x = np.asarray(self.sst[i][sl])
        q = np.asarray(self.ql[i][sl])
        return ~(np.isfinite(x) & (q >= 4))

    def raw(self, i, sl, region, T=1):
        """真实掩码窗口；若 i 起不是连续小时，则复用同一张（返回的 flag 会标明）。"""
        cons = i + T <= self.N and bool(self.ok[i:i + T].all()) and \
            (T == 1 or bool(np.all(np.diff(self.t[i:i + T]) == HOUR)))
        idxs = list(range(i, i + T)) if cons else [i] * T
        return np.stack([self.missing(j, sl) & region for j in idxs])

    def sample(self, sl, region, T, rng, ratio=(0.1, 0.8), tries=300, return_index=False,
               ratio_frame=0):
        """返回 (T,P,P) bool 云洞掩码：真实 JAXA 缺失掩码一比一搬过来，不改形状。

        只做"换帧重抽"：缺失率（相对 region）不在 ratio 区间就丢弃，抽下一帧。
        多帧窗口用连续小时的真实掩码；缺失率以窗口第 ratio_frame 帧为准（默认 0 = 旧行为；
        只重建最后一帧时传 -1，让被重建帧的缺失率服从目标分布）。
        return_index=True 时额外返回所用 JAXA 帧号（全局场需要同一帧的整帧掩码）。
        """
        n_reg = max(int(region.sum()), 1)
        pool = self.pool if T == 1 else self.cons_pool(T)  # T>1 只取连续小时起点，杜绝"静止云"复制
        best, best_gap, best_i = None, 9.0, int(pool[0])
        for _ in range(tries):
            i = int(pool[rng.integers(len(pool))])
            m = self.raw(i, sl, region, T)
            r = float(m[ratio_frame].sum()) / n_reg
            if ratio[0] <= r <= ratio[1]:
                return (m, i) if return_index else m
            gap = min(abs(r - ratio[0]), abs(r - ratio[1]))
            if gap < best_gap:
                best, best_gap, best_i = m, gap, i
        return (best, best_i) if return_index else best    # 兜底：最接近区间的一帧，仍是原样真实掩码


_BANK = None


def get_bank():
    global _BANK
    if _BANK is None:
        _BANK = RealCloudBank()
    return _BANK
