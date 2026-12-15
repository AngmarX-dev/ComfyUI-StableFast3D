from __future__ import annotations
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
env = os.environ.copy()
env.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
env.setdefault("MAX_JOBS", "4")

for package_dir in (ROOT / "uv_unwrapper", ROOT / "texture_baker"):
    print(f"\n=== Building {package_dir.name} ===", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", "."],
        cwd=package_dir,
        env=env,
        check=True,
    )
print("\nBoth SF3D native extensions built and installed.", flush=True)
