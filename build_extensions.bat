@echo off
setlocal
set "VSROOT=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
set "PY=%~dp0..\..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo ComfyUI Desktop Python was not found at:
  echo %PY%
  echo Edit PY in this file to point to your ComfyUI .venv Python executable.
  exit /b 1
)
if not exist "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" (
  echo Visual Studio 2022 C++ Build Tools were not found.
  exit /b 1
)
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set "TORCH_CUDA_ARCH_LIST=8.9"
set "MAX_JOBS=4"
"%PY%" build_extensions.py
if errorlevel 1 (
  echo Native extension build failed. Keep the full error log for diagnosis.
  exit /b 1
)
echo Native extension build completed.
