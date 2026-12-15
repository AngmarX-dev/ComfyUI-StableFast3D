from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "texture_baker"))
sys.path.insert(0, str(ROOT / "uv_unwrapper"))

import torch
from texture_baker import TextureBaker
from uv_unwrapper import Unwrapper
from sf3d.models.tokenizers.dinov2 import Dinov2Model
from transformers.models.dinov2.configuration_dinov2 import Dinov2Config
from sf3d.system import SF3D
import open_clip


def main() -> None:
    assert Dinov2Model is not None
    config = Dinov2Config(mlp_ratio=4)
    assert type(config.mlp_ratio) is int, type(config.mlp_ratio)
    assert SF3D is not None
    assert open_clip is not None
    baker = TextureBaker()
    Unwrapper()

    uv = torch.tensor([[0.05, 0.05], [0.95, 0.05], [0.05, 0.95]], dtype=torch.float32)
    faces = torch.tensor([[0, 1, 2]], dtype=torch.long)
    rast = baker.rasterize(uv, faces, 16)
    mask = baker.get_mask(rast)
    assert rast.shape == (16, 16, 4), rast.shape
    assert int(mask.sum()) > 0, "Rasterizer produced an empty mask"

    attrs = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    baked = baker.interpolate(attrs, rast, faces)
    assert baked.shape == (16, 16, 3), baked.shape
    assert torch.isfinite(baked).all(), "Interpolation produced non-finite values"
    assert torch.allclose(baked[~mask], torch.zeros_like(baked[~mask]))

    print("SF3D MODEL IMPORT: OK")
    print("DINOv2 / Transformers compatibility: OK")
    print("OpenCLIP import: OK")
    print("PURE-PYTHON BACKEND: OK")
    print("Torch:", torch.__version__)
    print("Rasterized pixels:", int(mask.sum()))
    print("Raster shape:", tuple(rast.shape))
    print("Baked shape:", tuple(baked.shape))


if __name__ == "__main__":
    main()
