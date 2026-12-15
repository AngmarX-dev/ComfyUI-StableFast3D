import os
import sys
import logging
from contextlib import nullcontext

from comfy_api.latest import Types

import folder_paths
import comfy.model_management
import numpy as np
import torch
import trimesh
from PIL import Image
from trimesh.exchange import gltf

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
# ComfyUI loads custom-node __init__.py by file path; it does not always add
# the plugin directory to sys.path. Add it before importing sibling modules.
if PLUGIN_DIR not in sys.path:
    sys.path.insert(0, PLUGIN_DIR)

CATEGORY = "StableFast3D/Local"

def _get_sf3d_class():
    # All SF3D Python sources are vendored inside this custom-node repository.
    # The repository contains an outer folder named "uv_unwrapper" and the
    # actual importable package one level deeper:
    #   uv_unwrapper/uv_unwrapper/__init__.py
    # If PLUGIN_DIR is searched first, Python treats the outer folder as a
    # namespace package and never reaches the real package. Put the inner
    # package root before PLUGIN_DIR.
    uv_package_root = os.path.join(PLUGIN_DIR, "uv_unwrapper")
    texture_package_root = os.path.join(PLUGIN_DIR, "texture_baker")
    local_paths = [uv_package_root, texture_package_root, PLUGIN_DIR]
    for path in local_paths:
        if path in sys.path:
            sys.path.remove(path)
    sys.path[:0] = local_paths

    # A legacy custom node can leave an empty namespace package cached under
    # the same name. Remove that foreign package before importing our vendored
    # implementation, otherwise `from uv_unwrapper import Unwrapper` fails.
    cached_uv = sys.modules.get("uv_unwrapper")
    cached_file = getattr(cached_uv, "__file__", None)
    expected_init = os.path.join(uv_package_root, "uv_unwrapper", "__init__.py")
    if cached_uv is not None:
        cached_path = os.path.realpath(cached_file) if cached_file else None
        expected_path = os.path.realpath(expected_init)
        if cached_path != expected_path:
            for module_name in list(sys.modules):
                if module_name == "uv_unwrapper" or module_name.startswith("uv_unwrapper."):
                    sys.modules.pop(module_name, None)

    from sf3d.system import SF3D
    from sf3d.utils import resize_foreground
    return SF3D, resize_foreground


def _local_dinov2_config():
    # DINOv2-L architecture. Its trained parameters are loaded from the
    # existing Stable Fast 3D safetensors checkpoint, avoiding a HF download.
    from transformers.models.dinov2.configuration_dinov2 import Dinov2Config
    return Dinov2Config(
        image_size=518,
        patch_size=14,
        num_channels=3,
        hidden_size=1024,
        num_hidden_layers=24,
        num_attention_heads=16,
        mlp_ratio=4,
        hidden_act="gelu",
        layer_norm_eps=1e-6,
        attention_probs_dropout_prob=0.0,
        hidden_dropout_prob=0.0,
        qkv_bias=True,
        layerscale_value=1.0,
        drop_path_rate=0.0,
        use_swiglu_ffn=False,
    )


def _load_local_model(weight_name):
    from omegaconf import OmegaConf
    from safetensors.torch import load_model

    logging.info("Stable Fast 3D: loader stage 1/6 - checking tetrahedra asset")
    from ensure_assets import ensure_tetrahedra_asset
    ensure_tetrahedra_asset()
    logging.info("Stable Fast 3D: loader stage 1/6 - tetrahedra asset ready")

    logging.info("Stable Fast 3D: loader stage 2/6 - importing SF3D backend")
    SF3D, _ = _get_sf3d_class()
    logging.info("Stable Fast 3D: loader stage 2/6 - backend imported")

    config_path = os.path.join(PLUGIN_DIR, "config.yaml")
    weight_path = folder_paths.get_full_path("diffusion_models", weight_name)

    if not weight_path or not os.path.isfile(weight_path):
        raise FileNotFoundError(
            f"Model '{weight_name}' was not found in ComfyUI/models/diffusion_models."
        )

    # Prevent the upstream tokenizer from downloading facebook/dinov2-large.
    # The DINOv2 weights are expected to be part of the SF3D checkpoint.
    logging.info("Stable Fast 3D: loader stage 3/6 - preparing local DINOv2 configuration")
    from sf3d.models.tokenizers.dinov2 import Dinov2Model
    had_own_method = "from_pretrained" in Dinov2Model.__dict__
    original_method = Dinov2Model.__dict__.get("from_pretrained")

    def offline_from_pretrained(cls, *args, **kwargs):
        return cls(_local_dinov2_config())

    Dinov2Model.from_pretrained = classmethod(offline_from_pretrained)
    try:
        logging.info("Stable Fast 3D: loader stage 4/6 - reading config and constructing model; this can take time and RAM")
        cfg = OmegaConf.load(config_path)
        OmegaConf.resolve(cfg)
        model = SF3D(cfg)
        logging.info("Stable Fast 3D: loader stage 4/6 - model structure created")
    finally:
        if had_own_method:
            Dinov2Model.from_pretrained = original_method
        else:
            delattr(Dinov2Model, "from_pretrained")

    logging.info("Stable Fast 3D: loader stage 5/6 - loading checkpoint weights from %s", weight_path)
    missing, unexpected = load_model(model, weight_path)
    logging.info("Stable Fast 3D: loader stage 5/6 - checkpoint read finished")
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint/model architecture mismatch. "
            f"Missing keys: {len(missing)}; unexpected keys: {len(unexpected)}."
        )

    device = torch.device(comfy.model_management.get_torch_device())
    if device.type == "cpu" and torch.cuda.is_available():
        logging.warning("Stable Fast 3D: ComfyUI selected CPU although CUDA is available. Check ComfyUI VRAM/device settings.")
    logging.info("Stable Fast 3D: loader stage 6/6 - moving model to %s", device)
    model.to(device)
    model.eval()
    actual_device = next(model.parameters()).device
    if actual_device.type != device.type:
        raise RuntimeError(f"Stable Fast 3D device mismatch: requested {device}, model is on {actual_device}.")
    if actual_device.type == "cuda":
        logging.info("Stable Fast 3D: model is on %s (%s)", actual_device, torch.cuda.get_device_name(actual_device))
    else:
        logging.info("Stable Fast 3D: model is running on %s", actual_device)
    return model


class StableFast3DLocalLoader:
    CATEGORY = CATEGORY
    FUNCTION = "load"
    RETURN_TYPES = ("SF3D_MODEL",)
    RETURN_NAMES = ("model",)

    @classmethod
    def INPUT_TYPES(cls):
        names = [
            name for name in folder_paths.get_filename_list("diffusion_models")
            if name.lower().endswith(".safetensors")
        ]
        preferred = "stable-fast-3d.safetensors"
        if preferred in names:
            names.remove(preferred)
            names.insert(0, preferred)
        return {"required": {"model_name": (names or [preferred],)}}

    def load(self, model_name):
        logging.info("Stable Fast 3D: Loader node execution started for %s", model_name)
        model = _load_local_model(model_name)
        logging.info("Stable Fast 3D: Loader node execution completed successfully")
        return (model,)


class StableFast3DLocalImageTo3D:
    CATEGORY = CATEGORY
    FUNCTION = "generate"
    RETURN_TYPES = ("MESH",)
    RETURN_NAMES = ("mesh",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("SF3D_MODEL",),
                "image": ("IMAGE",),
                "foreground_ratio": ("FLOAT", {"default": 0.85, "min": 0.1, "max": 1.0, "step": 0.01}),
                "background_mode": (["auto", "remove", "keep"], {"default": "auto"}),
                "texture_resolution": ("INT", {"default": 512, "min": 512, "max": 2048, "step": 256}),
                "remesh": (["none", "triangle", "quad"],),
                "vertex_count": ("INT", {"default": -1, "min": -1, "max": 20000, "step": 100}),
            },
            "optional": {"mask": ("MASK",)},
        }

    def generate(self, model, image, foreground_ratio, background_mode, texture_resolution, remesh, vertex_count, mask=None):
        if image.shape[0] != 1:
            raise ValueError("Stable Fast 3D Local processes one image at a time.")

        SF3D, resize_foreground = _get_sf3d_class()
        image_np = torch.clamp(torch.round(255.0 * image[0]), 0, 255).to(torch.uint8).cpu().numpy()
        pil_image = Image.fromarray(image_np)

        if mask is not None:
            mask_np = np.clip(255.0 * mask[0].detach().cpu().numpy(), 0, 255).astype(np.uint8)
            pil_image = pil_image.convert("RGB")
            pil_image.putalpha(Image.fromarray(mask_np, mode="L"))
        else:
            if pil_image.mode != "RGBA":
                pil_image = pil_image.convert("RGBA")
            alpha_has_transparency = pil_image.getextrema()[3][0] < 255
            should_remove = background_mode == "remove" or (
                background_mode == "auto" and not alpha_has_transparency
            )
            if should_remove:
                from sf3d.utils import remove_background
                logging.info("Stable Fast 3D: removing image background before reconstruction")
                pil_image = remove_background(pil_image, force=(background_mode == "remove"))
                logging.info("Stable Fast 3D: background removal completed")

        pil_image = resize_foreground(pil_image, foreground_ratio)
        device = next(model.parameters()).device
        amp_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if device.type == "cuda" else nullcontext()
        )

        logging.info("Stable Fast 3D: inference started on %s", device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode(), amp_context:
            mesh, _ = model.run_image(
                pil_image,
                bake_resolution=texture_resolution,
                remesh=remesh,
                vertex_count=vertex_count,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            logging.info("Stable Fast 3D: peak CUDA allocation %.0f MiB", torch.cuda.max_memory_allocated(device) / (1024 * 1024))

        if mesh is None or getattr(mesh, "vertices", np.empty((0, 3))).shape[0] == 0:
            raise ValueError("Stable Fast 3D did not detect a usable subject.")
        return ([mesh],)


class StableFast3DLocalSaveGLB:
    CATEGORY = CATEGORY
    FUNCTION = "save"
    OUTPUT_NODE = True
    RETURN_TYPES = ("FILE_3D_GLB",)
    RETURN_NAMES = ("model_3d",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": ("MESH",),
                "filename_prefix": ("STRING", {"default": "StableFast3D"}),
            }
        }

    def save(self, mesh, filename_prefix):
        output_dir = folder_paths.get_output_directory()
        if not mesh:
            raise ValueError("Stable Fast 3D received an empty mesh batch.")

        saved = []
        last_saved_path = None
        for index, item in enumerate(mesh):
            scene = trimesh.Scene(item)
            glb = gltf.export_glb(scene, include_normals=True)
            folder, filename, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, output_dir)
            filename = filename.replace("%batch_num%", str(index))
            path = os.path.join(folder, f"{filename}_{counter:05}_.glb")
            with open(path, "wb") as file:
                file.write(glb)
            saved.append(path)
            last_saved_path = path
            logging.info("Stable Fast 3D saved: %s", path)

        # Use the exact disk-backed GLB that was saved above. This avoids
        # maintaining a second in-memory copy and lets Preview3DAdvanced
        # copy the same verified file into its temp directory.
        file3d = Types.File3D(last_saved_path, file_format="glb")
        return {"ui": {"text": saved}, "result": (file3d,)}


NODE_CLASS_MAPPINGS = {
    "StableFast3DLocalLoader": StableFast3DLocalLoader,
    "StableFast3DLocalImageTo3D": StableFast3DLocalImageTo3D,
    "StableFast3DLocalSaveGLB": StableFast3DLocalSaveGLB,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StableFast3DLocalLoader": "Stable Fast 3D Loader (Local)",
    "StableFast3DLocalImageTo3D": "Stable Fast 3D Image to 3D (Local)",
    "StableFast3DLocalSaveGLB": "Stable Fast 3D Save GLB (Local)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
