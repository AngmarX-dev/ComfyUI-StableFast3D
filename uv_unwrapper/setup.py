from pathlib import Path
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "uv_unwrapper"
sources = [
    str(PKG / "csrc" / "bvh.cpp"),
    str(PKG / "csrc" / "intersect.cpp"),
    str(PKG / "csrc" / "unwrapper.cpp"),
]
ext = CppExtension(
    "uv_unwrapper._C",
    sources,
    extra_compile_args=["/O2", "/std:c++17", "/openmp"],
)
setup(
    name="sf3d-uv-unwrapper-local",
    version="0.0.1",
    packages=find_packages(),
    ext_modules=[ext],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
