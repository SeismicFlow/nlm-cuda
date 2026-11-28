# nlm_cuda

A GPU (CUDA / CuPy) drop-in replacement for scikit-image's
`skimage.restoration.denoise_nl_means`. Its results are **bit-for-bit identical**
to scikit-image 0.26.0 and it runs **60–78× faster** on a GTX 1080 Ti
(~1300× in classic mode).

```python
from nlm_cuda import denoise_nl_means          # instead of
# from skimage.restoration import denoise_nl_means

denoised = denoise_nl_means(volume, patch_size=7, patch_distance=3, h=0.1)
```

It has the same parameters, defaults, return values and exceptions as scikit-image.
Existing code only needs the import changed.

---

## Contents

- `nlm_cuda.py`: the library, a single file whose only dependencies are NumPy and CuPy.
- `test_nlm_cuda.py`: the verification and benchmark suite. It compares against
  scikit-image and writes a JSON report.
- `results.txt`: the log of the final verification run.
- `New folder (9)`: the previous version (1.0.0), its README and its results.

## Requirements

- An NVIDIA GPU (any compute capability CuPy supports; the reference results below
  come from a GTX 1080 Ti, compute capability 6.1).
- Python 3.9 or newer, NumPy, CuPy (`cupy-cuda12x` or the build that matches your CUDA).
- scikit-image 0.26.0, only to run the test suite. Exactness is defined against
  this version.

Kernels are compiled at run time by NVRTC on first use and cached on disk by CuPy,
so no CUDA toolkit or C++ compiler is needed. The first call for a new configuration
therefore takes a little longer.

> On Windows, CuPy may print `UserWarning: CUDA path could not be detected`.
> It is harmless. Set the `CUDA_PATH` environment variable to silence it.

## Scope: what is reproduced exactly

All branches of scikit-image's implementation are covered:

- **Fast mode** (the default) for 2D, 3D and 4D images, with any number of channels.
- **Classic mode** (`fast_mode=False`) for 2D (any number of channels) and 3D.
- **Data types and options:** float32 and float64 pipelines, `sigma` noise correction,
  `preserve_range`, and `channel_axis` (including scikit-image's own squeeze/moveaxis
  behaviour).
- **Input handling:** integer, bool and float16 inputs are converted the same way;
  arguments are coerced the same way; invalid inputs raise the same exceptions.
- **Special values:** NaN, ±Inf, ±0 and float32 subnormals are handled exactly as on
  the CPU. NaN *positions* match. NaN *payload bits* are not compared, because GPUs
  produce canonical NaNs.

Inputs can be NumPy or CuPy arrays. With a CuPy input the result stays on the GPU.

"Bitwise identical" means identical to scikit-image's compiled x86-64 wheels
(Windows/Linux builds: SSE2, no FMA).

## Results (GTX 1080 Ti, final verification run)

The final run of `test_nlm_cuda.py` passed **2415 of 2415 checks** (fixed exact-match
cases, every dtype and edge case, 250 random fuzz configurations, 1938 runs across
execution plans and kernel variants, the CuPy-input tests, the benchmarks and the
diagnosis). In addition, random configurations that take the new sweep path were
checked separately against scikit-image, all bit-identical: 40 in 3D (sizes 40–80³,
patch 1–9, distance 1–5) and 25 in 2D (200–700 pixels, distance up to 11), with
float32/float64, `sigma`, flat regions and injected NaN/±Inf/subnormal/−0 values
(`_work/fuzz_sweep.py`).

| Workload | 1.0.0 | **1.1.0** | gain | scikit-image (CPU) | speed-up vs CPU |
|---|---:|---:|---:|---:|---:|
| 3D float32 192³, patch 7, dist 3 (paper setting) | 0.564 s | **0.298 s** | 1.9× | 23.3 s\* | **78×** |
| 3D float32 96³, skimage defaults (patch 7, dist 11) | 3.006 s | **2.032 s** | 1.5× | 123.3 s\* | **61×** |
| 3D float64 128³, patch 5, dist 3, sigma | 0.150 s | **0.101 s** | 1.5× | 7.5 s | **74×** |
| 2D float32 2048², defaults | 0.273 s | **0.173 s** | 1.6× | 12.8 s | **74×** |
| 2D float32 RGB 1536², patch 5, dist 6 | 0.165 s | **0.068 s** | 2.4× | 3.3 s | **49×** |
| 4D float32 40⁴, patch 3, dist 2 | 1.030 s | 1.027 s | — | 38.9 s\* | 38× |
| 2D classic mode 512², patch 7, dist 7 | 0.007 s | 0.007 s | — | 8.9 s\* | ~1300× |

\* CPU time extrapolated from cropped runs (`--cpu-full` measures the full size).
Absolute times vary by roughly ±5–10% with GPU clocks and temperature.

Other sizes measured during development (same GPU, 1.0.0 → 1.1.0): 3D 64³
43 → 23 ms, 3D 256³ 1.22 → 0.72 s, 2D 512² 35 → 15.5 ms.

### Where the time goes now (192³, per-kernel, serialised)

| Stage | 1.0.0 | 1.1.0 |
|---|---:|---:|
| integral images | 0.292 s (26% of FP64 peak) | ~0.135 s (~57%) |
| patch distances | 0.147 s | ~0.106 s |
| accumulation | 0.067 s | ~0.045 s (~90%) |

### The lower bound imposed by exactness

Floating-point addition is not associative. The only way to get scikit-image's
exact bits is to perform the **same float64 additions in the same order**:

- **3D integral:** 9 FP64 operations per voxel and shift (+1 with `sigma`).
- **Distance:** 7 additions + 1 multiplication.
- **Accumulation:** 2 additions per applied contribution. The weight × value product
  is exact for float32 images (21 × 24 significant bits) and is now formed on the
  integer pipes, so it no longer uses the FP64 unit.

So the run time can never be lower than `required FP64 operations / FP64 throughput`.
GeForce cards run FP64 at 1/32 (Pascal) or 1/64 (Turing and later) of FP32, so this is
the binding limit there. For the 192³ case that bound is **0.179 s** at the nominal
clock. 1.1.0 runs at 0.298 s, i.e. **62% of the bound** (1.0.0: 32%).

The built-in diagnosis (`diagnose()`, last section of `results.txt`) shows what
separates the integral kernel from the bound: with only its arithmetic and shuffles
it runs at 86% of FP64 peak; the remaining cost is the per-step integer work of the
image loads and the read-back of the previous plane group (removing all loads: 1.28×),
not the stores (1.02×) and not the barriers. The distance pass is limited by on-chip
(L1/L2) load throughput, not by DRAM and not by its FP64 additions (both verified by
ablation).

## How it works

1. **Integral pass: one thread block sweeps a whole shift** (2D, 3D single-channel).
   - Lanes are 32 consecutive rows, time is columns, each lane one column behind the
     previous one. In 3D the warps of a block are consecutive planes; in 2D the row
     blocks rotate over the warps.
   - The row neighbour comes from a warp shuffle. The plane neighbour comes from a
     tiny shared exchange with the previous warp (barrier every K steps). Lane 0
     gets the last row of the previous row block from a shared ring.
   - Warp 0 reads the previous plane group's last plane back from the buffer.
   - There is **no synchronisation between thread blocks at all**. Each block
     processes the full region of its shift, and a batch of G shifts runs as G blocks.
   - Image and integral use **diagonal-blocked layouts**, in which such a skewed run
     of 32 rows is contiguous. Every load and store is therefore a full-width access.
   - The recurrence is evaluated in exactly scikit-image's order.
2. **Stale-buffer semantics (3D).** scikit-image reuses one integral buffer and never
   clears it, so shifts with `t_row <= -2` read rows left by shift
   `(t_pln-1, d, min(d, ncol-1-c))`. These rows are archived explicitly. The integral
   kernel now writes the archive itself; there is no separate copy kernel.
3. **Distance pass.** It reads the 8 integral corners per centre from
   **shared-memory tiles**. In 3D a block of 8×32 centres walks a chunk of planes with
   a ring of 2o+1 plane slabs, so each integral value is fetched about once per block.
   It then applies skimage's `_fast_exp` weight through an exact integer certificate
   (IEEE division only in ambiguous cases).
4. **Accumulation.** Gather form, in skimage's exact per-voxel order.
   - All loads are issued unconditionally, so the loads of several shifts are in
     flight together. The updates themselves stay conditional, as in skimage.
   - The exact weight × value product is formed with integer instructions.
5. **Float32 subnormals.** CuPy compiles every kernel with `-ftz=true`, which would
   flush float32 subnormals to zero. All float32 arithmetic and conversions are
   therefore written as PTX instructions without `.ftz`, or done bitwise.
6. **No FMA** is ever emitted (checked in the generated PTX).

4D and multichannel 3D use the 1.0.0 tiled-wavefront integral kernel (unchanged).
So do volumes too small for the 3D plane-group hand-over (small volumes are
milliseconds anyway).

## Automatic tuning

Every execution plan produces identical bits, so tuning affects speed only.

- **Sweep kernels** (warps per block and barrier interval):
  - The first batches of the first call for a problem class are timed with each
    candidate (kernels precompiled first).
  - With too few batches, the candidates are tried over the following calls, one per
    call, by wall time; the first call of the process is never sampled because it
    includes JIT compilation.
  - The winner is remembered.
- **Tiled-wavefront kernel** (4D, multichannel 3D): as in 1.0.0 (tile shape, shifts per
  thread, prefetch, staged stores, register cap, batch sizes).
- **Where it's stored:** in memory, and in `~/.cache/nlm_cuda/tuning.json`, or the path
  in `NLM_CUDA_TUNE_FILE`. The cache format version changed in 1.1.0 (`v10`), so old
  entries are ignored.
- `autotune(image, ...)` runs an exhaustive offline search for the tiled kernel.

## API

```python
denoise_nl_means(image, patch_size=7, patch_distance=11, h=0.1, fast_mode=True,
                 sigma=0.0, *, preserve_range=False, channel_axis=None)
```
Same as scikit-image. Returns a NumPy array, or a CuPy array if `image` was a CuPy array.

```python
last_run_info()
```
A dict describing the last call: the mode, the plan (`('sweep', W, K, L, CPS)` for the
sweep path) and where it came from, the required FP64 operations and the achieved
fraction of FP64 peak, the integral kernel's registers and occupancy, the distance
kernel used, online-tuning timings, and the per-kernel profile when profiling is on.

```python
set_profiling(True)          # or environment variable NLM_CUDA_PROFILE=1
```
Per-kernel timing for the following calls (kernels are serialised while profiling).

```python
autotune(image, patch_size=7, patch_distance=11, h=0.1, sigma=0.0, *,
         channel_axis=None, preserve_range=False, max_shifts=None, save=True, verbose=True)
```
Exhaustive plan search for the tiled-wavefront kernel; returns `(best_plan, timings)`.

```python
diagnose(shape=(128, 128, 128), patch_size=7, patch_distance=3, h=0.1, dtype=np.float32)
```
Bottleneck analysis: the GPU's real FP64 add throughput and latency, and the integral
kernel timed with one cost removed at a time (diagnostic variants, results discarded),
plus the previous kernel for comparison. Returns a JSON-serialisable dict.

### Environment variables

| Variable | Effect |
|---|---|
| `NLM_CUDA_TUNE_FILE` | Location of the tuning cache. Default: `~/.cache/nlm_cuda/tuning.json`. |
| `NLM_CUDA_AUTOTUNE=0` | Disable online tuning (use the model's / default plan). |
| `NLM_CUDA_PROFILE=1` | Enable per-kernel profiling. |
| `NLM_CUDA_SWEEP=0` | Use the 1.0.0 tiled-wavefront path everywhere (for comparison). |
| `NLM_CUDA_SW_W`, `NLM_CUDA_SW_K` / `NLM_CUDA_SW2_W`, `NLM_CUDA_SW2_K` | Fix the 3D / 2D sweep parameters (disables their tuning). |
| `NLM_CUDA_PERSIST_TUNE=1` | Experimental, tiled kernel only: persistent integral blocks. |

## Running the tests

```bash
python test_nlm_cuda.py                 # full suite (~4-5 min on a GTX 1080 Ti)
python test_nlm_cuda.py --quick         # smaller sizes
python test_nlm_cuda.py --only bench    # sections: env api exact dtypes edge fuzz sweep cupy bench diagnose
python test_nlm_cuda.py --no-profile    # skip the per-kernel profile in the benchmark
python test_nlm_cuda.py --cpu-full      # measure scikit-image at full size instead of extrapolating
```

The suite prints a log and writes `nlm_cuda_test_report.json` next to the script.
Every result is compared bit for bit against scikit-image 0.26.0. Many of the suite's
volumes are small and run on the tiled path; the sweep path is exercised by the
benchmarks and larger cases. (The per-kernel profile printed in the benchmark section
is a serialised diagnostic run and can read high after the earlier sections; the GPU
times above are the real, overlapped runs.)

## What was tried and did not help (GTX 1080 Ti)

These are recorded so that the "fastest" claim can be checked:

- **Integer-only corner sums in the distance pass** (exact certificate, FP64 fallback):
  bitwise exact but slower. Removing the 7 FP64 additions entirely (a diagnostic) does
  not speed the pass up at all, so its FP64 additions are not the bottleneck.
- **Plane-sweep distance with register FIFOs, and parallelogram lane mappings**:
  slower than shared-memory tiles.
- **Processing 2 or 4 columns per step in the integral sweep**: slower, because the
  dependent chain per step grows.
- **More concurrent shifts (2 blocks per SM)**: no gain, so the integral kernel is not
  latency-bound at 16 warps per SM.
- **Integral ring in global memory, longer prefetch, float64 image storage**: no gain
  or more registers.

## Notes and limitations

- Exactness is defined against **scikit-image 0.26.0** on x86-64. Other skimage
  versions may differ wherever skimage itself changed.
- Classic mode (`fast_mode=False`) covers 2D and 3D, the same as scikit-image.
- GPU memory decides how many shifts run concurrently. Large volumes run in more
  batches but give the same results.
- On Pascal the per-block shared-memory limit (48 KB) reduces the warps per block of the
  3D sweep for wide volumes (width above about 220). The results are the same, only
  less parallel.
- Speed depends mainly on the GPU's FP64 throughput. Data-centre GPUs (V100, A100,
  H100, with FP64 at 1/2 of FP32) are expected to be much faster than GeForce cards.
  That is not measured here.
