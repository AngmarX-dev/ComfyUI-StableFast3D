# ComfyUI-StableFast3D

A Windows-friendly, backend-only ComfyUI integration of **Stable Fast 3D (SF3D)** based on the official [Stability-AI/stable-fast-3d](https://github.com/Stability-AI/stable-fast-3d) codebase. It provides image-to-mesh generation and GLB file export. 3D visualization is handled by ComfyUI's own 3D Preview, not by a bundled web interface.

## Local checkpoint

Keep `stable-fast-3d.safetensors` in `ComfyUI/models/diffusion_models`. DINOv2 and CLIP parameters are included in this checkpoint; the local loader does not download model weights or require Hugging Face authentication. The tetrahedra geometry asset is downloaded once and hash-verified.

## Install

Use ComfyUI Desktop's own Python interpreter:

```powershell
$Py = "$env:LOCALAPPDATA\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\.venv\Scripts\python.exe"
& $Py -m pip install -r requirements-node.txt
```

This requirements file intentionally does not install or replace PyTorch/torchvision. Keep ComfyUI Desktop's CUDA-enabled PyTorch. Do not run `build_extensions.bat` for the local fallback.

## Nodes

- **Stable Fast 3D Loader (Local)** — loads the local checkpoint.
- **Stable Fast 3D Image to 3D (Local)** — reconstructs a textured mesh from one image. `background_mode=auto` preserves an existing alpha channel and otherwise removes the background before reconstruction; use `keep` only when the full image should be treated as the subject. A supplied `MASK` input takes precedence.
- **Stable Fast 3D Save GLB (Local)** — saves the GLB file to ComfyUI's output directory and returns a typed `model_3d` (`FILE_3D_GLB`) output for direct connection to ComfyUI's 3D Preview.

For a 6 GB GPU, start at texture resolution **512** and `remesh=none`.

## GPU and CPU stages

The loader logs the actual model device; the inference node logs the device and peak CUDA allocation. If CUDA is available but ComfyUI selects CPU, a warning appears in the ComfyUI log.

The Windows fallback performs UV projection and rasterization with Python/PyTorch. These post-processing stages include CPU work, so GPU utilization may drop after neural inference finishes. The fallback UV unwrap does not include the upstream native BVH overlap-splitting stage, so some models may have overlapping UV islands. High texture resolutions are slower than the upstream native CUDA implementation.

## Optional remeshing

Install `requirements-remesh.txt` only if using triangle or quad remeshing. The default `none` mode does not require those packages.

## Validation

The Windows CI workflow checks Python syntax, SF3D/DINOv2/OpenCLIP imports, and the pure-Python rasterizer. CI cannot verify a complete image-to-GLB generation with your private local checkpoint; that final end-to-end test must run inside ComfyUI.

## License

See `LICENSE.md`, `UPSTREAM_LICENSE.md`, and the [official model card](https://huggingface.co/stabilityai/stable-fast-3d). Model weights have separate access and license conditions.
