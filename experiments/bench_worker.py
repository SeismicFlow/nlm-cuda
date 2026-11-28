"""One benchmark measurement in a fresh process; prints one JSON line.

    python bench_worker.py --method nlm_cuda --shape 192 192 192 --patch 7 --dist 3

Methods
  nlm_cuda          NumPy in -> NumPy out (the normal drop-in call; end-to-end)
  nlm_cuda_device   CuPy in -> CuPy out (data already on the GPU; no transfers)
  nlm3d_v1          the submitted version 1.0 (files/nlm3d_cuda.py), NumPy in/out
  torch_nlm         torch_nlm.nlm3d as published, NumPy in -> NumPy out
  torch_nlm_fixed   torch_nlm with its return value corrected (torch_nlm_fixed.py)
  skimage           scikit-image 0.26.0 denoise_nl_means (CPU)

Timed interval for the NumPy methods: from the NumPy array in host memory to
the NumPy result in host memory, i.e. input conversion, allocation, H2D copy,
all kernels, synchronisation and D2H copy.  The first call of the process is
reported separately (`first_call_s`); `times_s` are the following calls.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import common


def make_volume(shape, dtype, seed):
    """Synthetic test volume: centred cube of 1.0 on 0.0, plus N(0, 0.3^2) noise."""
    rng = np.random.default_rng(seed)
    x = np.zeros(shape, np.float64)
    x[tuple(slice(n // 4, 3 * n // 4) for n in shape)] = 1.0
    return (x + 0.3 * rng.standard_normal(shape)).astype(dtype)


def load_input(a):
    if a.input == "synthetic":
        return make_volume(tuple(a.shape), np.dtype(a.dtype), a.seed)
    if a.input == "seismic":
        v, _ = common.load_seismic()
    elif a.input == "mrhead":
        v, _ = common.load_mrhead()
    else:
        v = np.load(a.input)
    if a.dtype != "native":
        v = v.astype(a.dtype)
    return np.ascontiguousarray(v)


class PeakTracker:
    """Wraps CuPy's default pool to record the peak of bytes in use."""

    def __init__(self, cp):
        self.cp = cp
        self.pool = cp.get_default_memory_pool()
        self.peak = 0

    def malloc(self, size):
        m = self.pool.malloc(size)
        u = self.pool.used_bytes()
        if u > self.peak:
            self.peak = u
        return m

    def reset(self):
        self.peak = self.pool.used_bytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--input", default="synthetic")
    ap.add_argument("--shape", type=int, nargs="+", default=[128, 128, 128])
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--patch", type=int, default=7)
    ap.add_argument("--dist", type=int, default=11)
    ap.add_argument("--h", type=float, default=0.25)
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--sub", type=int, default=32, help="torch_nlm sub_filter_size")
    ap.add_argument("--kmean", type=int, default=3, help="torch_nlm kernel_size_mean")
    ap.add_argument("--save", default="", help="save the last output (.npy)")
    ap.add_argument("--force-tier", type=int, default=-1, help="nlm3d_v1: force a tier")
    ap.add_argument("--split", action="store_true", help="nlm_cuda: also time H2D / D2H separately")
    a = ap.parse_args()

    img = load_input(a)
    res = dict(method=a.method, input=a.input, shape=list(img.shape), dtype=str(img.dtype),
               patch=a.patch, dist=a.dist, h=a.h, sigma=a.sigma, pid=os.getpid(),
               env_overrides={k: v for k, v in os.environ.items()
                              if k.startswith("NLM_CUDA") or k == "CUPY_CACHE_DIR"})
    kw = dict(patch_size=a.patch, patch_distance=a.dist, h=a.h, sigma=a.sigma)

    if a.method == "skimage":
        from skimage.restoration import denoise_nl_means
        fn = lambda: denoise_nl_means(img, fast_mode=True, **kw)  # noqa: E731
        sync = lambda: None  # noqa: E731
        tracker = None
    elif a.method in ("nlm_cuda", "nlm_cuda_device", "nlm3d_v1"):
        t0 = time.perf_counter()
        import cupy as cp
        tracker = PeakTracker(cp)
        cp.cuda.set_allocator(tracker.malloc)
        cp.cuda.Device(0).use()
        cp.zeros(1).sum()                    # create the CUDA context outside the timed calls
        cp.cuda.Device().synchronize()
        res["context_init_s"] = time.perf_counter() - t0

        def sync():
            cp.cuda.Device().synchronize()

        if a.method == "nlm3d_v1":
            sys.path.insert(0, common.OLD_LIB_DIR)
            import nlm3d_cuda as old
            if a.force_tier >= 0:
                orig = old._select_block
                old._select_block = (lambda p, d, eb, tier:
                                     orig(p, d, eb, tier) if tier == a.force_tier else None)
            fn = lambda: old.denoise_nl_means(img, **kw)  # noqa: E731
        else:
            import nlm_cuda
            if a.method == "nlm_cuda":
                fn = lambda: nlm_cuda.denoise_nl_means(img, **kw)  # noqa: E731
            else:
                dimg = cp.asarray(img)
                sync()
                fn = lambda: nlm_cuda.denoise_nl_means(dimg, **kw)  # noqa: E731
    elif a.method in ("torch_nlm", "torch_nlm_fixed"):
        t0 = time.perf_counter()
        import torch
        torch.zeros(1, device="cuda").sum()
        torch.cuda.synchronize()
        res["context_init_s"] = time.perf_counter() - t0
        if a.method == "torch_nlm":
            sys.path.insert(0, common.TORCH_NLM_DIR)
            from torch_nlm import nlm3d as tfn
        else:
            from torch_nlm_fixed import nlm3d_fixed as tfn
        std = a.h
        res["torch_kwargs"] = dict(kernel_size=2 * a.dist + 1, std=std, kernel_size_mean=a.kmean,
                                   sub_filter_size=a.sub)

        def fn():
            with torch.no_grad():
                x = torch.as_tensor(img).to("cuda")
                y = tfn(x, kernel_size=2 * a.dist + 1, std=std, kernel_size_mean=a.kmean,
                        sub_filter_size=a.sub)
                return y.cpu().numpy()

        sync = torch.cuda.synchronize
        tracker = None
    else:
        raise SystemExit(f"unknown method {a.method}")

    def timed():
        t = time.perf_counter()
        out = fn()
        sync()
        return time.perf_counter() - t, out

    try:
        if tracker:
            tracker.reset()
        if a.method.startswith("torch"):
            import torch
            torch.cuda.reset_peak_memory_stats()
        dt, out = timed()
        res["first_call_s"] = dt
        ts = []
        for _ in range(a.repeats):
            dt, out = timed()
            ts.append(dt)
        res["times_s"] = ts
        if ts:
            res["median_s"] = float(np.median(ts))
            res["min_s"] = float(np.min(ts))
            res["max_s"] = float(np.max(ts))
        if tracker:
            res["peak_device_bytes"] = int(tracker.peak)
            if a.method in ("nlm_cuda", "nlm_cuda_device"):
                import nlm_cuda
                if hasattr(nlm_cuda, "_lib_pool"):      # 1.2.1+: temporaries live in the library's pool
                    res["peak_device_bytes"] += int(nlm_cuda._lib_pool().total_bytes())
        if a.method.startswith("torch"):
            import torch
            res["peak_device_bytes"] = int(torch.cuda.max_memory_allocated())
        if a.method in ("nlm_cuda", "nlm_cuda_device"):
            import nlm_cuda
            info = nlm_cuda.last_run_info()
            res["info"] = {k: v for k, v in info.items()
                           if k not in ("profile",) and not isinstance(v, (np.ndarray,))}
        if a.split and a.method == "nlm_cuda":
            import cupy as cp
            h2d, d2h = [], []
            for _ in range(max(3, a.repeats)):
                t = time.perf_counter(); d = cp.asarray(img); sync(); h2d.append(time.perf_counter() - t)
                t = time.perf_counter(); cp.asnumpy(d); sync(); d2h.append(time.perf_counter() - t)
                del d
            res["h2d_s"] = float(np.median(h2d))
            res["d2h_s"] = float(np.median(d2h))
        if a.save:
            o = out if isinstance(out, np.ndarray) else out.get()
            np.save(a.save, o)
        res["ok"] = True
    except Exception as e:  # noqa: BLE001
        res["ok"] = False
        res["error"] = f"{type(e).__name__}: {str(e)[:400]}"
    print("RESULT " + json.dumps(res, default=common._jsonable), flush=True)


if __name__ == "__main__":
    main()
