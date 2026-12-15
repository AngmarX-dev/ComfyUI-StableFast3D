# Runtime assets

The only upstream geometry asset required by the default SF3D configuration is `load/tets/160_tets.npz` (about 15 MB). It is fetched from the official Stable Fast 3D source repository on first model load and verified against the pinned Git blob SHA. This is not a model checkpoint; the user's existing `stable-fast-3d.safetensors` remains local and is not downloaded.
