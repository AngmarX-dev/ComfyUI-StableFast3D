# ComfyUI-StableFast3D — Standalone Local Model

A ComfyUI custom node containing the Stable Fast 3D model architecture and local inference code. It does not import the separate `custom_nodes/stable-fast-3d` folder and does not download the model checkpoint or DINOv2/CLIP weights.

## Existing local checkpoint

Keep the existing checkpoint at:

`ComfyUI/models/diffusion_models/stable-fast-3d.safetensors`

The DINOv2 and CLIP parameters are included in this checkpoint.

## Backend

The `texture_baker` and `uv_unwrapper` Python packages now use pure-Python/PyTorch implementations. **No MSVC, CUDA Toolkit, PyTorch C++ headers, or native extension build is required.** The original upstream C++/CUDA sources and setup files remain for reference but are not imported by the runtime backend.

The UV fallback keeps the upstream cube-projection layout but omits the native BVH overlap-splitting stage. Some meshes may consequently have overlapping UV islands and texture artifacts. The CPU rasterizer is slower than the upstream native implementation, especially at high bake resolutions. These trade-offs require validation with actual generated meshes.

## Install

1. Place this repository at `ComfyUI/custom_nodes/ComfyUI-StableFast3D`.
2. Use ComfyUI Desktop Python to install only missing Python dependencies. In particular, the image estimator requires `open_clip_torch`:
   ```powershell
   $Py = "$env:LOCALAPPDATA\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\.venv\Scripts\python.exe"
   & $Py -m pip install open_clip_torch==2.24.0
   ```
   Do not reinstall or upgrade PyTorch for this node.
3. Do **not** run `build_extensions.bat`; native compilation is no longer part of installation.
4. Restart ComfyUI.

The first model load downloads the upstream 160-resolution tetrahedra geometry asset (about 15 MB). This is geometry data, not a model weight file.

## Nodes

1. **Stable Fast 3D Loader (Local)** — selects the local `.safetensors` checkpoint.
2. **Stable Fast 3D Image to 3D (Local)** — generates a textured mesh from one image. Use `remesh=none` unless optional remeshing packages are installed.
3. **Stable Fast 3D Save GLB (Local)** — exports the generated mesh to ComfyUI output.

## Optional remeshing

The default `remesh=none` path does not require `gpytoolbox` or `pynanoinstantmeshes`. Those packages are imported only if their remeshing methods are selected.

## Validation

The pure-Python backend has been added but has not yet been executed in the target ComfyUI environment. A successful import test and a complete image-to-GLB generation are still required before considering the node validated.
