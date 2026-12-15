@echo off
setlocal
set "VSROOT=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
if not exist "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" (
  echo Visual Studio 2022 C++ Build Tools were not found.
  exit /b 1
)
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set "TORCH_CUDA_ARCH_LIST=8.9"
set "MAX_JOBS=4"
python build_extensions.py
if errorlevel 1 (
  echo Native extension build failed. Keep the full error log for diagnosis.
  exit /b 1
)
echo Native extension build completed.
