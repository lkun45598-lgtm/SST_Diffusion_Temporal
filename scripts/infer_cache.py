"""推理结果缓存。

扩散采样是目前最贵的一步（K=8 × 32 步 × n 个样本），画图、评估、换指标都不该重跑。
这里按"输入配置的哈希"落盘，配置一致就直接读回。

只缓存**网络输出**，不缓存指标：指标可以随时重算，采样不可以。
键里包含 ckpt 路径与 step，换模型会自动失效，不会读到旧结果。
"""
import hashlib, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, "outputs", "reports", "eval", "cache")


def make_key(**kw):
    """配置 → 短哈希。ckpt 用绝对路径 + 修改时间，避免同名文件换内容后误命中。"""
    kw = dict(kw)
    p = kw.pop("ckpt", "")
    if p and os.path.exists(p):
        kw["_ckpt"] = (os.path.abspath(p), os.path.getsize(p), int(os.path.getmtime(p)))
    else:
        kw["_ckpt"] = p
    s = json.dumps(kw, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def _path(name, key):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{name}_{key}.npz")


def load(name, key):
    p = _path(name, key)
    return np.load(p)["arr"] if os.path.exists(p) else None


def save(name, key, arr):
    p = _path(name, key)
    np.savez_compressed(p, arr=arr)
    return p
