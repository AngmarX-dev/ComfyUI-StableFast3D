from __future__ import annotations
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TETS = ROOT / "load" / "tets" / "160_tets.npz"
URL = "https://raw.githubusercontent.com/Stability-AI/stable-fast-3d/main/load/tets/160_tets.npz"
EXPECTED_GIT_BLOB_SHA = "aba9d5d874a72434414bb82a7bc888af51503e5b"


def _git_blob_sha(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def ensure_tetrahedra_asset() -> str:
    if TETS.is_file():
        data = TETS.read_bytes()
        if _git_blob_sha(data) == EXPECTED_GIT_BLOB_SHA:
            return str(TETS)
        raise RuntimeError(
            f"SF3D tetrahedra asset checksum mismatch: {TETS}. "
            "Remove the damaged asset and restart ComfyUI to fetch a clean copy."
        )

    TETS.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix="160_tets.", suffix=".download", dir=TETS.parent)
    os.close(fd)
    try:
        request = urllib.request.Request(URL, headers={"User-Agent": "ComfyUI-StableFast3D"})
        with urllib.request.urlopen(request, timeout=60) as response, open(temp_name, "wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        data = Path(temp_name).read_bytes()
        actual = _git_blob_sha(data)
        if actual != EXPECTED_GIT_BLOB_SHA:
            raise RuntimeError(
                "Downloaded SF3D tetrahedra asset failed integrity verification "
                f"(expected {EXPECTED_GIT_BLOB_SHA}, got {actual})."
            )
        os.replace(temp_name, TETS)
        return str(TETS)
    finally:
        if os.path.exists(temp_name):
            os.remove(temp_name)
