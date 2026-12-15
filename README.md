# ComfyUI-StableFast3D (Local Model Loader)

A small ComfyUI custom-node wrapper that uses an existing Stable Fast 3D checkpoint from ComfyUI's model directory. It does **not** download model weights.

## Expected local setup

- Existing checkpoint: `ComfyUI/models/diffusion_models/stable-fast-3d.safetensors`
- Existing upstream SF3D source folder: `ComfyUI/custom_nodes/stable-fast-3d/`
- This repository cloned beside it: `ComfyUI/custom_nodes/ComfyUI-StableFast3D/`

The upstream source folder is reused for the SF3D architecture and mesh utilities. This wrapper does not fetch the SF3D checkpoint or DINOv2 weights from Hugging Face; DINOv2 is initialized from its architecture and its parameters are loaded from the local SF3D checkpoint.

## Nodes

1. **Stable Fast 3D Loader (Local)** — selects a local `.safetensors` file from `models/diffusion_models`; defaults to `stable-fast-3d.safetensors`.
2. **Stable Fast 3D Image to 3D (Local)** — converts one input image to a textured mesh.
3. **Stable Fast 3D Save GLB (Local)** — exports the mesh to `ComfyUI/output` as a GLB file.

## Install

1. Clone this repository into `ComfyUI/custom_nodes/ComfyUI-StableFast3D`.
2. Keep the already-installed `stable-fast-3d` source folder beside it.
3. Restart ComfyUI.
4. In the workflow, connect **Loader (Local) → Image to 3D (Local) → Save GLB (Local)**.

No second copy of the model checkpoint is required. If the upstream SF3D source or its Python dependencies are not installed, the loader will report that prerequisite.

## Notes

- The checkpoint must be a compatible, complete Stable Fast 3D checkpoint. If its state dictionary does not contain the DINOv2 parameters, the loader will stop with a checkpoint mismatch rather than silently using random weights.
- SF3D is memory-intensive. Start with a single image and 512 texture resolution if memory is limited.
