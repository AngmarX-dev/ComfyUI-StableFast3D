# ComfyUI-StableFast3D — Standalone Local Model

A ComfyUI custom node that vendors the Stable Fast 3D Python architecture and native extension sources inside this repository. It does not import the separate `custom_nodes/stable-fast-3d` folder and does not download the Stable Fast 3D model checkpoint or DINOv2/CLIP weights.

## Existing local checkpoint

The default checkpoint is:

`ComfyUI/models/diffusion_models/stable-fast-3d.safetensors`

The DINOv2 and CLIP parameters are included in this checkpoint and are loaded from it. Keep your existing checkpoint in place.

## What is bundled

- Stable Fast 3D model architecture, DINOv2 implementation, tokenizer, transformer, decoder and image estimator.
- Upstream `texture_baker` CUDA/C++ sources.
- Upstream `uv_unwrapper` C++ sources.
- Windows/MSVC-oriented build scripts for the two native extensions.
- Verified first-run download of the upstream 160-resolution tetrahedra geometry asset (about 15 MB). This is a geometry data file, not a model weight file.

The upstream license is retained in `UPSTREAM_LICENSE.md`.

## Windows build (ComfyUI Desktop)

This build path targets the tested machine configuration of Python 3.13, PyTorch 2.12.1+cu130, CUDA Toolkit 13.3, Visual Studio 2022 Build Tools and Windows SDK 10.0.26100.0. Other versions may need build-flag adjustments.

1. Make sure this repository is at `ComfyUI/custom_nodes/ComfyUI-StableFast3D`.
2. Install the Python dependencies that are missing from your ComfyUI virtual environment. In particular, the image estimator requires `open_clip_torch`. Use the ComfyUI Desktop Python, not system Python:
   ```powershell
   $Py = "$env:LOCALAPPDATA\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\.venv\Scripts\python.exe"
   & $Py -m pip install open_clip_torch==2.24.0
   ```
   Do not reinstall or upgrade PyTorch as part of this step.
3. Double-click `build_extensions.bat` or run it from a terminal. It activates the Visual Studio 2022 x64 compiler and builds the local `uv_unwrapper` and `texture_baker` extensions using the ComfyUI virtual environment.
4. Restart ComfyUI.
5. Connect **Stable Fast 3D Loader (Local) → Stable Fast 3D Image to 3D (Local) → Stable Fast 3D Save GLB (Local)**.

The build script sets `TORCH_CUDA_ARCH_LIST=8.9` for the RTX 4050 Laptop GPU. CUDA Toolkit 13.3 versus the PyTorch CUDA 13.0 build is a compatibility point that must be validated by the actual extension build; successful toolkit detection alone is not a build test.

## Nodes

1. **Stable Fast 3D Loader (Local)** — selects an existing local `.safetensors` checkpoint from `models/diffusion_models`.
2. **Stable Fast 3D Image to 3D (Local)** — generates a textured mesh from one image. Use `remesh=none` unless optional remeshing packages are installed.
3. **Stable Fast 3D Save GLB (Local)** — exports the generated mesh to the ComfyUI output directory.

## Optional remeshing

The default `remesh=none` path does not require `gpytoolbox` or `pynanoinstantmeshes`. Those packages are imported only if triangle or quad remeshing is selected.

## Current validation status

The source has been vendored and the Windows build pipeline has been added. The native extensions have not yet been compiled on the target machine, and a complete image-to-GLB generation has not yet been validated. Do not treat the node as production-ready until both tests pass.
