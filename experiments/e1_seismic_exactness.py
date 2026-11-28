"""E1a: Figure 3 volume, full size, nlm_cuda vs scikit-image (same input, same call).

Reproduces the original Figure 3 script (nlm3d_denoise_compare.py): patch_size=5,
patch_distance=6, h = sigma = 4 * estimate_sigma(volume), fast_mode=True, float32.
Saves both outputs, the bitwise comparison (whole volume and boundary shell) and
timings.
"""
import os
import time

import numpy as np

import common

PATCH_SIZE, PATCH_DISTANCE = 5, 6


def main():
    from skimage.restoration import denoise_nl_means as sk_nlm, estimate_sigma
    import nlm_cuda

    vol, meta = common.load_seismic()
    sig = float(estimate_sigma(vol, channel_axis=None)) * 4.0
    kw = dict(patch_size=PATCH_SIZE, patch_distance=PATCH_DISTANCE, h=sig, sigma=sig,
              fast_mode=True, channel_axis=None)
    out = dict(env=common.environment(), shape=vol.shape, dtype=str(vol.dtype),
               input_stats=dict(min=float(vol.min()), max=float(vol.max()),
                                mean=float(vol.mean()), std=float(vol.std())),
               params=kw, estimate_sigma=sig / 4.0,
               dataset=dict(name="example seismic volume (proprietary, not distributed)",
                            sampling_interval_ms=meta.get("sampling_interval_ms")))

    # GPU: first call (includes compile / tuning), then 3 steady-state calls
    g_times = []
    for i in range(4):
        t = time.perf_counter()
        g = nlm_cuda.denoise_nl_means(vol, **kw)
        g_times.append(time.perf_counter() - t)
    out["gpu_times_s"] = g_times
    out["gpu_info"] = {k: v for k, v in nlm_cuda.last_run_info().items()
                       if isinstance(v, (int, float, str, bool, list, tuple, type(None)))}
    np.save(os.path.join(common.RESULTS, "seismic_gpu.npy"), g)
    common.save_json("e1_seismic.json", out)
    print("GPU", g_times, flush=True)

    t = time.perf_counter()
    c = sk_nlm(vol, **kw)
    out["cpu_time_s"] = time.perf_counter() - t
    np.save(os.path.join(common.RESULTS, "seismic_cpu.npy"), c)
    print("CPU", out["cpu_time_s"], flush=True)

    out["compare_full"] = common.compare(g, c)
    half = PATCH_SIZE // 2 + PATCH_DISTANCE
    m = common.boundary_mask(vol.shape, half)
    out["boundary_width"] = half
    out["compare_boundary"] = common.compare(g[m], c[m])
    out["compare_interior"] = common.compare(g[~m], c[~m])
    # the outputs of the submitted version (1.0), kept in the project root
    old = np.load(os.path.join(common.PROJECT, "input_denoise_cuda.npz"), allow_pickle=True)["tensor"][..., 0]
    oldsk = np.load(os.path.join(common.PROJECT, "input_denoise_skimage.npz"), allow_pickle=True)["tensor"][..., 0]
    out["old_v1_gpu_vs_cpu_now"] = common.compare(old, c)
    out["old_skimage_file_vs_cpu_now"] = common.compare(oldsk, c)
    common.save_json("e1_seismic.json", out)
    print(out["compare_full"], out["compare_boundary"], out["old_v1_gpu_vs_cpu_now"], sep="\n")


if __name__ == "__main__":
    main()
