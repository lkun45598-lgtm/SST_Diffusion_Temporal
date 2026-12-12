"""JAXA 距平数据集（微调用）：A = (SST - C_jaxa) / sigma_jaxa，损失只算晴空像素。

与 LLC 数据集的关键差别
----------------------
JAXA 是真实观测，云下没有真值。因此：
  * 输入场 x：有效像素是真实距平，无效像素填 0（即气候态距平均值）；
  * E：仍是海洋掩码（与推理时一致，SDA 需要完整海洋场做条件）；
  * valid：损失掩码，只有晴空（quality_level>=4）且气候态可用的像素为 1。

这个填 0 的做法会让先验在"云下"学到零距平的先验偏好，是微调的已知偏差；推理时由观测
引导（SDA）纠正。若日后要更干净，可改成 mask-aware 的条件训练。

划分
----
按年份切分（时间连续，避免自相关泄漏）：train/val/test 年份由 manifest['split_years'] 指定。
"""
import json
from pathlib import Path

import numpy as np
import torch

SHAPE = (701, 951)


def annual_basis(doy):
    h = (doy.astype(np.float64) - 1.0) * 24.0
    ta = 2 * np.pi * h / (365.25 * 24.0)
    return np.stack([np.ones_like(ta), np.sin(ta), np.cos(ta),
                     np.sin(2 * ta), np.cos(2 * ta)], axis=-1).astype('f4')


class JAXAAnomalyDataset(torch.utils.data.Dataset):
    def __init__(self, manifest, split='train', patch=256, length=10000, seed=0, rank=0,
                 frames=None, full=False):
        if split not in ('train', 'val', 'test'):
            raise ValueError('split must be train/val/test')
        self.manifest_path = Path(manifest).resolve()
        self.manifest = json.loads(self.manifest_path.read_text())
        self.cache = Path(self.manifest['cache'])
        self.clim_path = Path(self.manifest['climatology'])
        self.frames = int(frames) if frames is not None else self.manifest.get('sequence_frames', 1)
        self.stride = self.manifest.get('stride_hours', 1)
        self.span = (self.frames - 1) * self.stride + 1
        self.patch, self.length = int(patch), int(length)
        self.seed, self.rank = int(seed), int(rank)
        self.full = bool(full)
        self.mu = float(self.manifest['norm']['mu'])
        self.scale = float(self.manifest['norm']['scale'])

        z = np.load(self.clim_path)
        self.beta = z['beta'].reshape(-1, 5).astype('f4')
        self.clim_ok = np.isfinite(self.beta[:, 0]).reshape(SHAPE)
        self.ocean = z['ocean'].astype(bool)

        idx = json.loads((self.cache / 'index.json').read_text())
        self.times = np.array([r['time'] for r in idx], dtype='datetime64[s]')
        years = self.times.astype('datetime64[Y]').astype(int) + 1970
        sy = self.manifest['split_years']
        lo, hi = sy[split]
        mask = (years >= lo) & (years <= hi)
        cand = np.flatnonzero(mask)
        cand = cand[cand + self.span <= len(self.times)]
        if cand.size == 0:
            raise ValueError(f'{split}: 年份 {lo}-{hi} 没有合法窗口')
        self.starts = cand
        self.doy_all = ((self.times.astype('datetime64[D]')
                         - self.times.astype('datetime64[Y]').astype('datetime64[D]'))
                        .astype('timedelta64[D]').astype('i8') + 1).clip(1, 366)
        self.data = None
        self.ql = None

    def __len__(self):
        return self.length

    def _open(self):
        n = len(self.times)
        if self.data is None:
            self.data = np.memmap(self.cache / 'sst.dat', 'f4', 'r', shape=(n,) + SHAPE)
            self.ql = np.memmap(self.cache / 'ql.dat', 'u1', 'r', shape=(n,) + SHAPE)

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        self._open()
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.rank, index]))
        start = int(rng.choice(self.starts))
        h, w = SHAPE
        # 随机裁块会撞上大片云：有效像素不足就换一块，否则这些样本对损失几乎无贡献。
        for _attempt in range(8):
            if self.full:
                y = x = 0; ph, pw = h, w
                om = self.ocean; ck = self.clim_ok
            else:
                p = self.patch; ph = pw = p
                for _ in range(200):
                    y, x = int(rng.integers(h - p + 1)), int(rng.integers(w - p + 1))
                    om = self.ocean[y:y + p, x:x + p]; ck = self.clim_ok[y:y + p, x:x + p]
                    if (om & ck).mean() >= 0.3:
                        break
                else:
                    raise RuntimeError('No accepted ocean patch after 200 attempts')

            vals = np.empty((self.frames, 1, ph, pw), 'f4')
            vald = np.empty((self.frames, 1, ph, pw), 'f4')
            for k, i in enumerate(range(start, start + self.span, self.stride)):
                v = np.asarray(self.data[i, y:y + ph, x:x + pw])
                q = np.asarray(self.ql[i, y:y + ph, x:x + pw])
                ok = np.isfinite(v) & (q >= 4) & om & ck
                beta_local = self.beta.reshape(h, w, 5)[y:y + ph, x:x + pw].reshape(-1, 5)
                C_local = annual_basis(np.array([self.doy_all[i]]))[0] @ np.nan_to_num(
                    beta_local, nan=0.0).T
                anom = np.where(ok.ravel(), (v.ravel() - C_local) / self.scale,
                                0.0).reshape(ph, pw)
                vals[k, 0] = anom.astype('f4')
                vald[k, 0] = (ok & om).astype('f4')
            if self.full or float(vald.mean()) >= 0.1:
                break

        E = np.broadcast_to(om.astype('f4'), (self.frames, 1, ph, pw)).copy()
        return dict(x=torch.from_numpy(vals), E=torch.from_numpy(E),
                    valid=torch.from_numpy(vald),
                    doy=torch.tensor(0.0), time_start=str(self.times[start]),
                    patch_yx=torch.tensor([y, x]))
