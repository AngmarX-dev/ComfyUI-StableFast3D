# ComfyUI-StableFast3D

A Windows-friendly ComfyUI integration of **Stable Fast 3D (SF3D)** based on the official [Stability-AI/stable-fast-3d](https://github.com/Stability-AI/stable-fast-3d) codebase. The official model architecture and local ComfyUI integration are retained, with a Windows pure-Python fallback for UV unwrapping and texture baking.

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
- **Stable Fast 3D Image to 3D (Local)** — reconstructs a textured mesh from one image.
- **Stable Fast 3D Save GLB (Local)** — saves the GLB and displays it in the embedded 3D viewer.

For a 6 GB GPU, start at texture resolution **512** and `remesh=none`.

## GPU and CPU stages

The loader logs the actual model device; the inference node logs the device and peak CUDA allocation. If CUDA is available but ComfyUI selects CPU, a warning appears in the ComfyUI log.

The Windows fallback performs UV projection and rasterization with Python/PyTorch. These post-processing stages include CPU work, so GPU utilization may drop after neural inference finishes. The fallback UV unwrap does not include the upstream native BVH overlap-splitting stage, so some models may have overlapping UV islands. High texture resolutions are slower than the upstream native CUDA implementation.

## Optional remeshing

Install `requirements-remesh.txt` only if using triangle or quad remeshing. The default `none` mode does not require those packages.

## Upstream CLI and Gradio demo

The upstream `run.py` and `gradio_app.py` entry points are included. They use the official gated Hugging Face model by default. Accept the model license and obtain access before using those standalone entry points. Install `requirements.txt` or `requirements-demo.txt` only in a separate environment, not in the existing ComfyUI Desktop environment.

## Validation

The Windows CI workflow checks Python syntax, SF3D/DINOv2/OpenCLIP imports, and the pure-Python rasterizer. CI cannot verify a complete image-to-GLB generation with your private local checkpoint; that final end-to-end test must run inside ComfyUI.

## License

See `LICENSE.md`, `UPSTREAM_LICENSE.md`, and the [official model card](https://huggingface.co/stabilityai/stable-fast-3d). Model weights have separate access and license conditions.
