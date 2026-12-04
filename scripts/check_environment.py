"""Step 0 环境检查：Python / torch / CUDA / GPU 占用 / 依赖 / 第三方仓库 commit 与许可证。
用法: /home/lz/miniconda3/envs/pytorch/bin/python scripts/check_environment.py
只读，不写文件。"""
import importlib, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


print("python", sys.version.split()[0], sys.executable)
for m in ["numpy", "torch", "xarray", "netCDF4", "h5py", "scipy", "matplotlib", "pywt", "yaml"]:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:11s} {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"  {m:11s} MISSING ({type(e).__name__})")

try:
    import torch
    print("cuda available", torch.cuda.is_available(), "| torch cuda", torch.version.cuda,
          "| n_gpu", torch.cuda.device_count())
except Exception as e:
    print("torch import failed:", e)

print("\nGPU (index, name, used MiB, total MiB, util %):")
print(sh("nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu "
         "--format=csv,noheader"))
print("\n注意：多人共用，用 util≈0 且 used 很小的卡；未点明卡号不启动训练。")

edm = os.path.join(ROOT, "third_party", "edm")
print("\nEDM repo:", edm)
print("  commit ", sh(f"git -C {edm} log -1 --format='%H %ad'"))
print("  license", sh(f"head -3 {edm}/LICENSE.txt | tr '\\n' ' '"))
print("STeP: 仓库无 LICENSE 文件 -> 仅借鉴思路，不复制代码（2026-12-04 经 GitHub API 核实）")

for p in ["/data/NSCS_ocean_data", "/data1"]:
    print(f"\ndf {p}:", sh(f"df -h {p} | tail -1"))
