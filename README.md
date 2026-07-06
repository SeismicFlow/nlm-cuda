# nlm3d-cuda

GPU-accelerated 3-D Non-Local Means denoising, single CuPy file. Drop-in replacement for `skimage.restoration.denoise_nl_means` (3-D, `fast_mode=True`).

```python
from nlm3d_cuda import denoise_nl_means   # was: from skimage.restoration import denoise_nl_means
```

## Requirements

- Python 3.10+
- NVIDIA GPU + CUDA Toolkit (12.x or 13.x)
- CuPy — see `requirements.txt`

## Install

```bash
pip install -r requirements.txt
```

CuPy ships as a CUDA-version-specific wheel, so it's not hardcoded. Open `requirements.txt` and uncomment the line matching your CUDA version (check with `nvidia-smi`). Defaults to CUDA 12.x.

## Usage

```python
import numpy as np
from nlm3d_cuda import denoise_nl_means

volume = np.random.rand(64, 64, 64).astype(np.float32)
denoised = denoise_nl_means(volume, patch_size=7, patch_distance=11, h=0.1)
```

`image` must be a single-channel 3-D volume, shape `(nt, ni, nx)`.

## Parameters

| Parameter | Type | Default | Notes |
|---|---|---|---|
| `image` | `np.ndarray` / `cp.ndarray` | required | shape `(nt, ni, nx)` |
| `patch_size` | int | 7 | forced odd internally |
| `patch_distance` | int | 11 | search radius, voxels |
| `h` | float | 0.1 | filter strength, must be > 0 |
| `sigma` | float | 0.0 | noise std estimate; 0 = no correction |
| `fast_mode` | bool | True | accepted for signature compatibility only |
| `preserve_range` | bool | False | accepted for signature compatibility only |
| `channel_axis` | — | None | accepted for signature compatibility only, not implemented |
| `keep_on_gpu` | bool | False | return `cp.ndarray` instead of `np.ndarray` |

## How it works

One CUDA kernel, JIT-compiled via NVRTC on first call and cached for the process. A 4-tier shared-memory caching cascade automatically picks the most aggressive tier that fits a 46 KB shared-memory budget for the given `patch_size` / `patch_distance` / dtype, falling back if it doesn't:

- **Tier 3** — entire search+patch neighborhood cached in one shared-memory tile, loaded once per block.
- **Tier 2** — candidate tile extended in both the `i` and `x` axes; only the outer `dt` loop reloads.
- **Tier 1** — candidate tile extended in `x` only; reloads once per `(dt, di)` pair.
- **Tier 0** — reloads the full tile every shift. Smallest shared-memory footprint, universal fallback.

dtype-adaptive: `float32` input runs an all-float32 pipeline, `float64` input runs an all-float64 pipeline (the fast-exponential step uses 64-bit arithmetic in both cases, to match skimage's actual numerical behavior there).

Three implementation details that matter, found by reading skimage's actual Cython source rather than its docs:
1. The patch is an **asymmetric** `(2p)^3` box (`[1-p, p]` per axis) — not a symmetric `(2p+1)^3` box centered on the voxel.
2. Normalization divides by `patch_size**3`, but the Wiest-Daessle sigma correction subtracts using the true `(2p)^3` box volume — two different volumes in one formula, both intentional.
3. The weight isn't `exp(-distance)` — skimage always uses the Schraudolph (1999) fast-exponential bit-hack, reproduced here.

## Accuracy

Verified against real, installed scikit-image v0.26.0 (not just against this library's own earlier output), same test conditions across tiers:

- Tiers 0, 1, 2: max diff `0.0` vs. skimage
- Tier 3: max diff `0.0` (no sigma correction) / `6.7e-08` (sigma correction active)
- float64 pipeline (all tiers): max diff `4.441e-16` — float64 machine epsilon

## Performance

GTX 1080 Ti, `patch_distance=3` benchmark, Tier 3, multi-session confirmed:

- float32: 3.26s (128x vs. CPU skimage)
- float64: 7.83s (53x vs. CPU skimage)

These are hardware- and parameter-specific — re-benchmark on your own GPU before trusting a comparison. GPU clock/thermal state alone caused a 15-20% swing between benchmark sessions during development on identical kernel code; see the module docstring for the full account.

## Limitations

- Single-channel 3-D volumes only. `channel_axis` is accepted for signature compatibility but not implemented.
- The 46 KB shared-memory budget caps valid `patch_size` / `patch_distance` combinations. The cascade falls back through tiers automatically; it only raises `ValueError` if even Tier 0 can't fit a single thread block.

## References

- Buades, Coll, Morel (2005), IEEE CVPR.
- Darbon, Cunha, Chan, Osher, Jensen (2008), IEEE ISBI.
- Froment (2014), IPOL 4, 300-326.
- Wiest-Daessle et al. (2008), ISMRM.
- Schraudolph (1999), Neural Computation 11(4), 853-862.

## License

This project is licensed under the MIT License — see LICENSE for details.
