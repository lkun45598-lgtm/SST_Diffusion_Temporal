"""三个数据源 → 目标网格的读取器。

统一约定：返回 (°C, 有效掩码)，形状 (701, 951)，第 0 行在北。缺失/云/陆地均为 NaN + 掩码，
不以 0 表示缺失。
"""
import os

import numpy as np
import xarray as xr

from . import grids
from .grids import CACHE, SHAPE

K2C = 273.15


def _fill(ds, name):
    return np.asarray(ds[name].values, dtype="f4")


def read_mur(path, land_only_check=False):
    """MUR 逐日 L4：analysed_sst(K) -> °C。海洋掩码 = 有限值。直接抽点到 0.02°。"""
    with xr.open_dataset(path, decode_times=False) as ds:
        sst = grids.mur_crop(ds.analysed_sst.isel(time=0))
        v = _fill({"v": sst}, "v") - K2C
    ocean = np.isfinite(v)
    v = np.where(ocean, v, np.nan).astype("f4")
    assert v.shape == SHAPE, v.shape
    return v, ocean


def read_jaxa(path, qc_min=4):
    """JAXA L3C 逐小时：sea_surface_temperature(K) -> °C，quality_level >= qc_min 才算有效。"""
    with xr.open_dataset(path, decode_times=False) as ds:
        sst = grids.jaxa_crop(ds.sea_surface_temperature.isel(time=0))
        ql = grids.jaxa_crop(ds.quality_level.isel(time=0))
        v = _fill({"v": sst}, "v") - K2C
        q = _fill({"v": ql}, "v")
    valid = np.isfinite(v) & np.isfinite(q) & (q >= qc_min)
    v = np.where(valid, v, np.nan).astype("f4")
    assert v.shape == SHAPE, v.shape
    return v, valid


def llc_wet_subset(path=None):
    """LLC face5 子区的 0/1 湿掩码（nj, ni），首次读取后缓存为 npy。"""
    path = path or os.path.join(CACHE, "llc_face5_wet.npy")
    j0, j1 = grids.LLC_J
    i0, i1 = grids.LLC_I
    if os.path.exists(path):
        wet = np.load(path)
        if wet.shape == (j1 - j0, i1 - i0):     # 目标网格改过时旧缓存形状不符，直接重建
            return wet
    with xr.open_dataset(grids.LLC_MASK_NC, decode_times=False) as ds:
        wet = ds.maskC.isel(face=grids.LLC_FACE, j=slice(j0, j1), i=slice(i0, i1)).values
    wet = (np.asarray(wet) > 0).astype("u1")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, wet)
    return wet


def read_llc(path, weights=None, wet=None):
    """LLC4320 全球表层逐小时：sst(°C) -> 目标网格。返回 (sst, ocean_fraction)。"""
    weights = weights if weights is not None else grids.load_llc_weights()
    wet = wet if wet is not None else llc_wet_subset()
    j0, j1 = grids.LLC_J
    i0, i1 = grids.LLC_I
    with xr.open_dataset(path, decode_times=False) as ds:
        f = ds.sst.isel(face=grids.LLC_FACE, time=0,
                        j=slice(j0, j1), i=slice(i0, i1)).values
    sst, frac = grids.llc_regrid(f, wet, weights)
    return sst, frac


def read_jaxa_full(path):
    """JAXA L3C 原始值：返回 (sst °C，quality_level uint8)。QC 过滤留到取用时做。"""
    with xr.open_dataset(path, decode_times=False) as ds:
        sst = grids.jaxa_crop(ds.sea_surface_temperature.isel(time=0))
        ql = grids.jaxa_crop(ds.quality_level.isel(time=0))
        v = _fill({"v": sst}, "v") - K2C
        q = _fill({"v": ql}, "v")
    q = np.where(np.isfinite(q), q, 0).astype("u1")
    assert v.shape == SHAPE, v.shape
    return v.astype("f4"), q
