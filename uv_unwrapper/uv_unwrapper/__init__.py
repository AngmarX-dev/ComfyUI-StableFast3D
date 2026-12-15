"""Pure-Python UV unwrapper backend.

The geometric projection and atlas layout are the upstream SF3D implementation.
The native overlap resolver is replaced by a deterministic face-group fallback,
so this module does not require a compiled PyTorch extension.
"""
from .unwrap import Unwrapper

__all__ = ["Unwrapper"]
