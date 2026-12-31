"""One fresh output directory per verification run and read-only prepared panels."""

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..protocol import DEV, END, H, W, hr

assert END == hr("2024-04")

# Set only by the CLI before importing the verification workers. Reloaded by spawn.
ROOT = Path(os.environ.get("PHYSRES_INPUT", "panels"))
RUN = Path(os.environ.get("PHYSRES_RUN", "verification"))
WORK = RUN / "work"
RESULTS = RUN / "results"
RECEIPTS = RUN / "receipts"
LAT = 29 - 0.02 * np.arange(H)
LON = 104 + 0.02 * np.arange(W)
MODELS = ["M1", "M2", "M2+", "M3", "M4", "M5a", "M5b", "DIRECT_past-Fair"]
TARGETS = ["pt", "d1", "d3", "d6", "d12", "warm", "a4", "a8", "a16", "a32"]
DIFFUSION = ("M5a", "M5b")


def read(path):
    return (
        path.read_text(encoding="utf8")
        if path.suffix != ".json"
        else json.loads(path.read_text(encoding="utf8"))
    )


def save(path, value):
    path.write_text(
        json.dumps(value, allow_nan=False, indent=2, default=lambda x: x.item()), encoding="utf8"
    )


def table(path, rows):
    if not rows:
        raise ValueError(f"Empty output: {path.name}")
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def info(stage, **payload):
    save(RECEIPTS / (stage + ".json"), dict(stage=stage, **payload))


def runpool(fn, jobs, limit):
    n = min(int(os.environ.get("PHYSRES_WORKERS", "1")), limit)
    if n == 1:
        return [fn(job) for job in jobs]
    with ProcessPoolExecutor(n) as ex:
        return list(ex.map(fn, jobs))


def mm(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def wk(block):
    return WORK / f"b{block}"


def file(block, name):
    return wk(block) / (name + ".npy")


def ar(block, name):
    return mm(file(block, name))


def out(block, name, shape, dt="f4"):
    if np.isscalar(shape):
        shape = (int(shape),)
    return np.lib.format.open_memmap(file(block, name), "w+", dtype=dt, shape=shape)


def source(block, name):
    return mm(ROOT / f"b{block}" / (name + ".npy"))


def wetmask():
    wet = mm(ROOT / "wet.npy")
    if wet.shape != (H, W) or wet.dtype != np.bool_ or not wet.any():
        raise ValueError("Expected a nonempty native boolean ocean mask")
    return wet


def validate_time(metadata):
    """Check the complete list of time ranges before opening any field arrays."""
    if metadata["train_start"] != "2019-01" or metadata["train_end_exclusive"] != "2023-07":
        raise ValueError("Training statistics must stop at 2023-07 exclusive")
    starts = list(map(hr, metadata["starts"]))
    if len(starts) != 4:
        raise ValueError("Four development panels are required")
    for b, start in enumerate(starts):
        month = hr(DEV[b])
        # Bootstrap weights assume nine distinct UTC+8 dates per 192-hour block.
        dates = (start + 191 + 8) // 24 - (start + 8) // 24 + 1
        if start < month or start + 192 > min(month + 744, END) or dates != 9:
            raise ValueError(f"Unexpected scoring range for block {b}")
    return starts
