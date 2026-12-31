"""Run the four-block CPU verification on prepared development panels."""

import argparse
import importlib
import os
import subprocess
from pathlib import Path

STAGES = (
    "prepare",
    "analytic_and_fair",
    "fair_bridge",
    "ecc_attribution",
    "structure_phase",
    "trajectory_regimes",
    "residual_fusion",
    "uqfit",
    "uqcore",
    "uq_correlated",
    "risk",
    "comparison",
)


def compile_helpers(destination):
    """Compile bundled scoring functions into a new working directory."""
    for name in ("box", "mixtures"):
        source = Path(__file__).with_name(name + ".cpp")
        flags = ["-static"] if os.name == "nt" else ["-fPIC"]
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-std=c++17",
                "-shared",
                *flags,
                str(source),
                "-o",
                str(destination / (name + ".so")),
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Root containing statistics.json, wet.npy and b0..b3",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory outside the input tree"
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Maximum parallel CPU workers (default 1)"
    )
    args = parser.parse_args()
    source = args.input.resolve(strict=True)
    run = args.output.resolve()
    if not __debug__:
        parser.error("Verification requires Python assertions. Remove -O and PYTHONOPTIMIZE.")
    if args.workers < 1 or run.exists() or source in run.parents:
        parser.error(
            "Choose a positive worker count and a fresh destination outside the input tree"
        )
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PHYSRES_INPUT=str(source),
        PHYSRES_RUN=str(run),
        PHYSRES_WORKERS=str(args.workers),
    )
    from .context import RECEIPTS, RESULTS, WORK, read, validate_time

    validate_time(read(source / "statistics.json"))
    run.mkdir(parents=True, exist_ok=False)
    for path in (WORK, RESULTS, RECEIPTS):
        path.mkdir()
    compile_helpers(WORK)
    for name in STAGES:
        print(f"Running {name}", flush=True)
        importlib.import_module("." + name, __package__).run()


if __name__ == "__main__":
    main()
