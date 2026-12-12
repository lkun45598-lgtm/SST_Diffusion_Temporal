"""Deterministic full-SST 24-frame samples, using a prepared LLC-only domain."""
import json
from pathlib import Path

import numpy as np
import torch

from .dataset import split_labels


class LLCUnconditionalDataset(torch.utils.data.Dataset):
    def __init__(self, manifest, split='train', patch=256, length=10000, seed=0, rank=0,
                 frames=None, full=False):
        if split not in ('train', 'val', 'test'):
            raise ValueError('split must be train/val/test')
        self.manifest_path = Path(manifest).resolve()
        self.manifest = json.loads(self.manifest_path.read_text())
        self.cache = Path(self.manifest['cache'])
        # frames 覆盖：单帧预热用 frames=1，窗口起点仍取 manifest 的 train/val/test 起点。
        self.frames = int(frames) if frames is not None else self.manifest.get('sequence_frames',24)
        self.stride = self.manifest.get('stride_hours',1)
        self.span = (self.frames-1)*self.stride+1
        for path, expected in self.manifest['files'].items():
            actual = Path(path).stat()
            if actual.st_size != expected['bytes'] or actual.st_mtime_ns != expected['mtime_ns']:
                raise ValueError(f'Cache changed since preparation: {path}')
        self.patch, self.length = int(patch), int(length)
        self.seed, self.rank = int(seed), int(rank)
        self.full = bool(full)
        self.mu = self.manifest['norm']['mu']
        self.scale = self.manifest['norm']['scale']
        z = np.load(self.manifest_path.parent/'domain.npz')
        self.ocean = z['ocean'].astype(bool)
        self.starts = z[f'{split}_starts']
        self.times = np.array([r['time'] for r in json.loads((self.cache/'index.json').read_text())], dtype='datetime64[s]')
        # 多帧窗口必须整段落在缓存内：不裁掉越界起点会让 __getitem__ 静默取到不足 frames 帧，
        # 下游形状在第 71 行切片后才炸（或更糟，广播成错形状）。这里按 span 显式过滤。
        n_before = len(self.starts)
        self.starts = self.starts[self.starts + self.span <= len(self.times)]
        if len(self.starts) == 0:
            raise ValueError(f'{split}: 没有跨度 {self.span} 帧的合法窗口起点')
        if len(self.starts) < n_before:
            print(f'[data] {split}: 剔除越界起点 {n_before - len(self.starts)} 个，剩 {len(self.starts)}')
        labels = split_labels(self.times, mode='monthly')
        split_id = ('train','val','test').index(split)
        assert len(self.starts) > 0 and (self.full or 0 < patch <= min(self.ocean.shape))
        assert all(np.all(labels[i:i+self.span] == split_id) and np.all(np.diff(self.times[i:i+self.span:self.stride]) == np.timedelta64(self.stride,'h')) for i in self.starts)
        self.data = None

    def __len__(self):
        return self.length

    def _doy(self, t):
        """day-of-year（含小数），用 sin/cos 表达以避开年界 365→1 的不连续。"""
        year = t.astype('datetime64[Y]').astype('datetime64[D]')
        return float((t.astype('datetime64[D]') - year).astype('timedelta64[D]').astype(float))

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.rank, index]))
        start = int(rng.choice(self.starts))
        h,w = self.ocean.shape
        if self.full:
            # 整场作为单样本：不裁剪，掩码就是海域掩码；长宽独立，不能用同一个 p。
            y=x=0; ph,pw = h,w; mask=self.ocean; attempts=0
        else:
            p = self.patch
            ph=pw=p
            for attempts in range(1000):
                y,x = int(rng.integers(h-p+1)), int(rng.integers(w-p+1))
                mask = self.ocean[y:y+p,x:x+p]
                if mask.mean() >= 0.3:
                    break
            else:
                raise RuntimeError('No accepted ocean patch after 1000 attempts')
        if self.data is None:
            self.data = np.memmap(self.cache/'sst.dat', mode='r', dtype='f4', shape=(len(self.times),h,w))
        values = self.data[start:start+self.span:self.stride,y:y+ph,x:x+pw]
        if not np.isfinite(values[:,mask]).all():
            raise ValueError('Cache changed or manifest includes an invalid frame')
        values = np.where(mask, (values-self.mu)/self.scale, 0).astype('f4')
        masks = np.broadcast_to(mask, (self.frames,ph,pw)).copy().astype('f4')
        return dict(x=torch.from_numpy(values[:,None]), E=torch.from_numpy(masks[:,None]),
                    doy=torch.tensor(self._doy(self.times[start+self.span-1]),dtype=torch.float32),
                    time_start=str(self.times[start]), time_end=str(self.times[start+self.span-1]),
                    patch_yx=torch.tensor([y,x]), rejected_crops=attempts)
