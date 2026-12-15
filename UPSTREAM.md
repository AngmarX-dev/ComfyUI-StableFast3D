# Upstream integration

- Official source: https://github.com/Stability-AI/stable-fast-3d
- Synced upstream revision: ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2
- The local ComfyUI loader and Windows pure-Python backend are intentionally retained.
- The Transformers 5-compatible DINOv2 helper, Windows setup files, and hash-verified tetrahedra downloader are retained.
- Large binary demo media and the tetrahedra asset are not duplicated in Git; the latter is downloaded by `ensure_assets.py`.
- Upstream license text is preserved in `LICENSE.md` and `UPSTREAM_LICENSE.md`.
