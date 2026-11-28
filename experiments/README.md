# Revision experiments

Everything here tests the locked library `../nlm_cuda.py` (1.1.0, SHA-256 recorded in every
result file). Nothing in this folder modifies it.

| Script | What it does | Output |
|---|---|---|
| `common.py` | paths, data loaders (seismic `.npz`, MRHead `.nrrd`), environment capture, bitwise comparison | |
| `e1_seismic_exactness.py` | Figure 3 volume, full size, Figure 3 parameters: nlm_cuda vs skimage, whole volume / boundary shell / interior; also the submitted 1.0 output | `results/e1_seismic.json`, `seismic_{cpu,gpu}.npy` |
| `e1_mrhead_exactness.py` | MRHead MRI: int16 with preserve_range False/True, uint8, float32/float64, several patch/distance settings, skimage defaults, transposed and strided views, thin slabs whose halo exceeds the axis | `results/e1_mrhead.json` |
| `bench_worker.py` | one timing measurement in a fresh process (see its docstring for the timed interval) | one JSON line |
| `run_bench.py gpu / scale / cpu` | the timing suites (independent processes, repeated calls, cache states, parameter grid, plan comparison, v1.0 tiers, torch_nlm) | `results/bench_*.jsonl` |
| `e2_cpu_threads.py` | checks that skimage's NLM runs single-threaded | `results/e2_cpu_threads.json` |
| `torch_nlm_fixed.py` | torch_nlm's 3-D function with its return value corrected (labelled "fixed" everywhere) | |
| `e4_quality.py` | denoising quality on MRHead + Rician noise: nlm_cuda vs torch_nlm (published and fixed), each with its best strength | `results/e4_quality.json` |
| `e5_install_check.py` | run inside a clean venv; where NVRTC/runtime come from + bitwise checks | `logs/e5_install*.log` |
| `analyze.py` | tables (`results/table_*.md/.csv`) and result figures | |
| `fig_diagrams.py`, `fig_seismic.py` | Figure 1, NLM diagram, Figure 3 | `figures/` |
| `fig_quality.py` | denoising-quality panels (MRHead + Rician noise) | `figures/fig_quality.*` |
| `overnight.py`, `wrapup.py` | unattended runs that produced the final results (1.2.0, then 1.2.1 fixes) | `logs/overnight.log`, `logs/wrapup.log` |

## Synthetic data
`bench_worker.make_volume(shape, dtype, seed)`: a centred cube of 1.0 (half the side length) on 0.0,
plus N(0, 0.3^2) noise from `numpy.random.default_rng(seed)`, seed 2024, generated in float64 and cast.

## Real data
* Seismic: an example field seismic volume, proprietary and not distributed
  (305 x 585 x 419 samples, 4 ms sampling, float32).
* MRI: 3D Slicer sample "MRHead", `../data/MRHead.nrrd`, from
  https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/cc211f0dfd9a05ca3841ce1141b292898b2dd2d3f08286affadf823a7e58df93
  (the file name is its SHA-256), int16, 130 x 256 x 256, spacing 1 x 1 x 1.3 mm.

## External code
`../external/torch_nlm` = https://github.com/josegcpa/torch_nlm at commit 1cea499 (MIT). The PyPI
package of the same code is `nlm_torch` 0.1.0 (the README's `pip install torch_nlm` does not resolve).
