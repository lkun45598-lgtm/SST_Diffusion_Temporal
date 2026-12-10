"""Deterministic full-SST 24-frame samples, using a prepared LLC-only domain."""
import json
from pathlib import Path

import numpy as np
import torch

from .dataset import split_labels


class LLCUnconditionalDataset(torch.utils.data.Dataset):
    def __init__(self, manifest, split='train', patch=256, length=10000, seed=0, rank=0,
                 frames=None):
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
        self.mu = self.manifest['norm']['mu']
        self.scale = self.manifest['norm']['scale']
        z = np.load(self.manifest_path.parent/'domain.npz')
        self.ocean = z['ocean'].astype(bool)
        self.starts = z[f'{split}_starts']
        self.times = np.array([r['time'] for r in json.loads((self.cache/'index.json').read_text())], dtype='datetime64[s]')
        labels = split_labels(self.times, mode='monthly')
        split_id = ('train','val','test').index(split)
        assert len(self.starts) > 0 and 0 < patch <= min(self.ocean.shape)
        assert all(np.all(labels[i:i+self.span] == split_id) and np.all(np.diff(self.times[i:i+self.span:self.stride]) == np.timedelta64(self.stride,'h')) for i in self.starts)
        self.data = None

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.rank, index]))
        start = int(rng.choice(self.starts))
        h,w = self.ocean.shape
        p = self.patch
        for attempts in range(1000):
            y,x = int(rng.integers(h-p+1)), int(rng.integers(w-p+1))
            mask = self.ocean[y:y+p,x:x+p]
            if mask.mean() >= 0.3:
                break
        else:
            raise RuntimeError('No accepted ocean patch after 1000 attempts')
        if self.data is None:
            self.data = np.memmap(self.cache/'sst.dat', mode='r', dtype='f4', shape=(len(self.times),h,w))
        values = self.data[start:start+self.span:self.stride,y:y+p,x:x+p]
        if not np.isfinite(values[:,mask]).all():
            raise ValueError('Cache changed or manifest includes an invalid frame')
        values = np.where(mask, (values-self.mu)/self.scale, 0).astype('f4')
        masks = np.broadcast_to(mask, (self.frames,p,p)).copy().astype('f4')
        return dict(x=torch.from_numpy(values[:,None]), E=torch.from_numpy(masks[:,None]),
                    time_start=str(self.times[start]), time_end=str(self.times[start+self.span-1]),
                    patch_yx=torch.tensor([y,x]), rejected_crops=attempts)
