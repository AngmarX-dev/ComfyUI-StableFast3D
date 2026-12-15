from pathlib import Path
import os
import torch
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension, CUDA_HOME

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "texture_baker"
sources = [str(PKG / "csrc" / "baker.cpp")]
use_cuda = torch.cuda.is_available() and CUDA_HOME is not None and os.getenv("SF3D_DISABLE_CUDA", "0") != "1"
if use_cuda:
    sources.append(str(PKG / "csrc" / "baker_kernel.cu"))
    ext = CUDAExtension(
        "texture_baker._C",
        sources,
        extra_compile_args={
            "cxx": ["/O2", "/std:c++17", "/openmp"],
            "nvcc": ["-O3", "-std=c++17", "-Xcompiler=/O2"],
        },
    )
else:
    ext = CppExtension(
        "texture_baker._C",
        sources,
        extra_compile_args=["/O2", "/std:c++17", "/openmp"],
    )

setup(
    name="sf3d-texture-baker-local",
    version="0.0.1",
    packages=find_packages(),
    ext_modules=[ext],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
