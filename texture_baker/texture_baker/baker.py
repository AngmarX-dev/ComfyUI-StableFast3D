from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


class TextureBaker(nn.Module):
    """Pure-Python CPU UV rasterizer and device-aware PyTorch interpolator."""

    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def rasterize(self, uv: Tensor, face_indices: Tensor, bake_resolution: int) -> Tensor:
        if bake_resolution <= 0:
            raise ValueError("bake_resolution must be positive")
        uv_np = uv.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        faces_np = face_indices.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy()
        res = int(bake_resolution)
        rast = np.zeros((res, res, 4), dtype=np.float32)
        rast[..., 3] = -1.0

        for face_id, face in enumerate(faces_np):
            tri = uv_np[face]
            u0, v0 = tri[0]
            u1, v1 = tri[1]
            u2, v2 = tri[2]
            min_x = max(0, int(np.floor(min(u0, u1, u2) * res)))
            max_x = min(res - 1, int(np.ceil(max(u0, u1, u2) * res)))
            min_y = max(0, int(np.floor((1.0 - max(v0, v1, v2)) * res)))
            max_y = min(res - 1, int(np.ceil((1.0 - min(v0, v1, v2)) * res)))
            if min_x > max_x or min_y > max_y:
                continue

            rows = np.arange(min_y, max_y + 1, dtype=np.float32)[:, None]
            cols = np.arange(min_x, max_x + 1, dtype=np.float32)[None, :]
            px = np.broadcast_to(cols / res, (rows.shape[0], cols.shape[1]))
            py = np.broadcast_to(1.0 - rows / res, (rows.shape[0], cols.shape[1]))
            denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
            if abs(float(denom)) < 1e-12:
                continue
            b0 = ((v1 - v2) * (px - u2) + (u2 - u1) * (py - v2)) / denom
            b1 = ((v2 - v0) * (px - u2) + (u0 - u2) * (py - v2)) / denom
            b2 = 1.0 - b0 - b1
            inside = (b0 >= -1e-6) & (b1 >= -1e-6) & (b2 >= -1e-6)
            view = rast[min_y:max_y + 1, min_x:max_x + 1]
            view[inside, 0] = b0[inside]
            view[inside, 1] = b1[inside]
            view[inside, 2] = b2[inside]
            view[inside, 3] = float(face_id)
        return torch.from_numpy(rast)

    def get_mask(self, rast: Tensor) -> Tensor:
        return rast[..., -1] >= 0

    @torch.no_grad()
    def interpolate(self, attr: Tensor, rast: Tensor, face_indices: Tensor) -> Tensor:
        device, dtype = attr.device, attr.dtype
        rast_dev = rast.to(device=device, dtype=torch.float32)
        faces = face_indices.to(device=device, dtype=torch.long)
        valid = rast_dev[..., 3] >= 0
        out = torch.zeros((*rast_dev.shape[:2], attr.shape[-1]), device=device, dtype=dtype)
        if not bool(valid.any()):
            return out
        face_ids = rast_dev[..., 3][valid].long()
        tri = faces[face_ids]
        bary = rast_dev[..., :3][valid].to(dtype=dtype)
        out[valid] = (attr[tri] * bary.unsqueeze(-1)).sum(dim=1)
        return out

    def forward(self, attr: Tensor, uv: Tensor, face_indices: Tensor, bake_resolution: int) -> Tensor:
        rast = self.rasterize(uv, face_indices, bake_resolution)
        return self.interpolate(attr, rast, face_indices)
