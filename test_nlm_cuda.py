# -*- coding: utf-8 -*-
"""
test_nlm_cuda.py -- conformance, exactness, robustness and speed tests for
nlm_cuda.denoise_nl_means against skimage.restoration.denoise_nl_means.

Put this file next to nlm_cuda.py and run:

    python test_nlm_cuda.py                 # everything (default sizes)
    python test_nlm_cuda.py --quick         # smaller fuzz / sweep / benchmark
    python test_nlm_cuda.py --cpu-full      # also time skimage on the FULL benchmark
                                            # volumes and check them bit for bit (slow)
    python test_nlm_cuda.py --autotune      # tune plans on this GPU before benchmarking
    python test_nlm_cuda.py --only api exact edge   # run selected sections

Sections
--------
env      versions, GPU, compile / first-call smoke test
api      signature identical to scikit-image (names, defaults, kinds)
exact    deterministic matrix: every branch x dtype x sigma x channels x geometry
dtypes   integer / bool / float16 inputs, preserve_range, channel_axis forms
edge     degenerate parameters, NaN/inf inputs, tiny/size-1 images, and that
         invalid inputs raise the SAME exception type and message
fuzz     random configurations (seeded)
sweep    every execution plan (tile shape x concurrent shifts x one/two buffer
         sets, i.e. with and without kernel overlap) on medium volumes, each
         repeated: catches races / ordering bugs that only real GPU concurrency
         can expose; also the online tuner and the profiler
cupy     CuPy arrays in -> CuPy arrays out
bench    GPU time vs scikit-image CPU time, speed-up, the achieved fraction
         of the GPU's theoretical FP64 throughput (the exactness lower bound),
         and a per-kernel time breakdown (--no-profile to skip)
diagnose bottleneck analysis of the integral pass: measured FP64 add throughput
         and latency of the GPU, and the integral kernel timed with one cost
         removed at a time (results of those variants are discarded)

"Exact" means: same shape, same dtype, identical bits everywhere, NaN at the
same positions (NaN payload bits are not compared).  A JSON report is written
(--json, default nlm_cuda_test_report.json).
"""
import argparse
import inspect
import itertools
import json
import math
import os
import platform
import sys
import tempfile
import time
import traceback
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import skimage  # noqa: E402
from skimage.restoration import denoise_nl_means as sk_nlm  # noqa: E402

import nlm_cuda  # noqa: E402

gpu_nlm = nlm_cuda.denoise_nl_means

# ---------------------------------------------------------------------------
#                               bookkeeping
# ---------------------------------------------------------------------------
RESULTS = []          # dicts: section, name, ok, detail, seconds
_COLOR = sys.stdout.isatty() and os.name != "nt" or os.environ.get("FORCE_COLOR")


def _c(s, code):
    return f"\033[{code}m{s}\033[0m" if _COLOR else s


def record(section, name, ok, detail="", seconds=None, **extra):
    RESULTS.append(dict(section=section, name=name, ok=bool(ok), detail=detail,
                        seconds=seconds, **extra))
    tag = _c("PASS", 32) if ok else _c("FAIL", 31)
    t = f" [{seconds:.2f}s]" if seconds is not None else ""
    print(f"  {tag} {name}{t}" + (f"  -- {detail}" if detail and not ok else
                                    (f"  ({detail})" if detail else "")), flush=True)


def header(title):
    print("\n" + _c("=" * 78, 36) + f"\n{title}\n" + _c("=" * 78, 36), flush=True)


def _sync():
    try:
        import cupy as cp
        cp.cuda.get_current_stream().synchronize()
    except Exception:
        pass


# ---------------------------------------------------------------------------
#                       bitwise comparison of results
# ---------------------------------------------------------------------------
def _ordered(u, bits):
    """Map float bit patterns to integers ordered like the floats (for ULPs)."""
    s = u.astype(np.int64) if bits == 32 else u.view(np.int64)
    if bits == 32:
        s = np.where(s >= 2 ** 31, s - 2 ** 32, s)
        return np.where(s < 0, -(2 ** 31) - s, s)
    return np.where(s < 0, np.iinfo(np.int64).min - s, s)


def compare(gpu, ref):
    """-> (ok, detail).  Exact = same shape, dtype, bits; NaN positions equal."""
    try:
        import cupy as cp
        if isinstance(gpu, cp.ndarray):
            gpu = cp.asnumpy(gpu)
    except Exception:
        pass
    gpu = np.asarray(gpu)
    ref = np.asarray(ref)
    if gpu.shape != ref.shape:
        return False, f"shape {gpu.shape} != reference {ref.shape}"
    if gpu.dtype != ref.dtype:
        return False, f"dtype {gpu.dtype} != reference {ref.dtype}"
    if gpu.size == 0:
        return True, "empty, shape/dtype match"
    if gpu.dtype.kind != "f":
        return (np.array_equal(gpu, ref), "non-float")
    bits = gpu.dtype.itemsize * 8
    ut = np.uint32 if bits == 32 else np.uint64
    a = np.ascontiguousarray(gpu).view(ut)
    b = np.ascontiguousarray(ref).view(ut)
    gn, rn = np.isnan(gpu), np.isnan(ref)
    nan_mismatch = int((gn != rn).sum())
    bad = (a != b) & ~(gn & rn)
    nbad = int(bad.sum())
    if nbad == 0:
        nn = int(gn.sum())
        return True, "bitwise identical" + (f", {nn} NaN at same positions" if nn else "")
    first = tuple(int(i) for i in np.argwhere(bad)[0])
    fin = bad & ~gn & ~rn
    maxabs = float(np.max(np.abs(gpu[fin].astype(np.float64) - ref[fin].astype(np.float64)))) if fin.any() else float("nan")
    ulps = int(np.max(np.abs(_ordered(a[fin], bits) - _ordered(b[fin], bits)))) if fin.any() else -1
    return False, (f"{nbad}/{gpu.size} values differ (NaN-position mismatches {nan_mismatch}), "
                   f"max |diff| {maxabs:.3e}, max {ulps} ulp, first at {first}: "
                   f"gpu {gpu[first]!r} vs skimage {ref[first]!r}")


def call(f, args, kwargs):
    """Run f, capturing result / exception and warnings."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = time.perf_counter()
        try:
            r = f(*args, **kwargs)
            _sync()
            out = ("ok", r)
        except Exception as e:  # noqa: BLE001
            out = ("err", type(e).__name__, str(e), traceback.format_exc(limit=3))
        dt = time.perf_counter() - t
    warns = sorted({f"{x.category.__name__}: {x.message}" for x in w})
    return out, warns, dt


def check_case(section, name, args=(), kwargs=None, compare_warnings=True):
    kwargs = kwargs or {}
    ref, wref, tref = call(sk_nlm, args, kwargs)
    got, wgot, tgot = call(gpu_nlm, args, kwargs)
    if ref[0] == "ok" and got[0] == "ok":
        ok, detail = compare(got[1], ref[1])
        if ok and compare_warnings and wref != wgot:
            ok, detail = False, f"warnings differ: gpu {wgot} vs skimage {wref}"
    elif ref[0] == "err" and got[0] == "err":
        ok = ref[1:3] == got[1:3]
        detail = (f"same {ref[1]}" if ok else
                  f"gpu raised {got[1]}: {got[2]!r} | skimage raised {ref[1]}: {ref[2]!r}")
    elif ref[0] == "err":
        ok, detail = False, f"skimage raised {ref[1]}: {ref[2]!r} but gpu returned a result"
    else:
        ok, detail = False, f"gpu raised {got[1]}: {got[2]!r}\n{got[3]}"
    record(section, name, ok, detail, seconds=tgot, cpu_seconds=tref)
    return ok


# ---------------------------------------------------------------------------
#                               sections
# ---------------------------------------------------------------------------
def section_env(args):
    header("ENVIRONMENT")
    info = dict(python=platform.python_version(), platform=platform.platform(),
                numpy=np.__version__, skimage=skimage.__version__,
                nlm_cuda=getattr(nlm_cuda, "__version__", "?"))
    try:
        import cupy as cp
        info["cupy"] = getattr(cp, "__version__", "?")
        try:
            info["cuda_runtime"] = cp.cuda.runtime.runtimeGetVersion()
            info["cuda_driver"] = cp.cuda.runtime.driverGetVersion()
        except Exception:
            pass
        p = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        name = p.get("name", b"?")
        info["gpu"] = name.decode(errors="ignore") if isinstance(name, bytes) else str(name)
        info["compute_capability"] = f"{p.get('major')}.{p.get('minor')}"
        info["sms"] = p.get("multiProcessorCount")
        info["gpu_memory_GiB"] = round(cp.cuda.runtime.memGetInfo()[1] / 2 ** 30, 2)
        dev = nlm_cuda._device_info()
        info["fp64_peak_Gops_per_s"] = round(dev["fp64_ops_per_s"] / 1e9, 1)
    except Exception as e:  # noqa: BLE001
        info["cupy_error"] = repr(e)
    for k, v in info.items():
        print(f"  {k:22s} {v}")
    ref_ver = getattr(nlm_cuda, "SKIMAGE_REFERENCE_VERSION", "0.26.0")
    record("env", f"scikit-image is {ref_ver}", skimage.__version__ == ref_ver,
           f"installed {skimage.__version__}; exactness is defined against {ref_ver}")

    # first calls compile every kernel family (NVRTC); report how long that takes
    rng = np.random.default_rng(0)
    smoke = [("fast 2D", (rng.random((20, 21)).astype(np.float32),), dict(patch_size=3, patch_distance=2)),
             ("fast 3D", (rng.random((10, 11, 12)).astype(np.float32),), dict(patch_size=3, patch_distance=2)),
             ("fast 4D", (rng.random((6, 6, 7, 7)).astype(np.float32),), dict(patch_size=3, patch_distance=1)),
             ("classic 2D", (rng.random((20, 21)).astype(np.float32),), dict(patch_size=3, patch_distance=2, fast_mode=False)),
             ("classic 3D", (rng.random((8, 9, 10)).astype(np.float32),), dict(patch_size=3, patch_distance=1, fast_mode=False))]
    for name, a, kw in smoke:
        out, _, dt = call(gpu_nlm, a, kw)
        ok = out[0] == "ok"
        record("env", f"compile + first call: {name}", ok,
               "" if ok else f"{out[1]}: {out[2]}\n{out[3]}", seconds=dt)
    # subnormal handling of float<->double conversions on this GPU (diagnostic):
    # nlm_cuda converts bitwise, so only the "bitwise" results must be exact.
    try:
        pr = nlm_cuda._probe_conversions()
        info["conversion_probe"] = pr
        print(f"  conversion probe: non-FTZ hardware f32->f64 exact={pr['f2d_hw_exact']}, "
              f"f64->f32 exact={pr['d2f_hw_exact']} (expected True: CuPy compiles with -ftz=true,"
              " nlm_cuda's float32 instructions are written without .ftz)")
        record("env", "bitwise float<->double conversions exact on this GPU",
               pr["f2d_int_exact"] and pr["d2f_int_exact"], str(pr))
        record("env", "float32 instructions keep subnormals despite CuPy's -ftz=true",
               pr["f2d_hw_exact"] and pr["d2f_hw_exact"], str(pr))
    except Exception as e:  # noqa: BLE001
        record("env", "conversion probe", False, f"{type(e).__name__}: {e}")
    return info


def section_api(args):
    header("API CONFORMANCE")
    sg = inspect.signature(gpu_nlm)
    sr = inspect.signature(sk_nlm)
    pg = [(p.name, p.kind, p.default) for p in sg.parameters.values()]
    pr = [(p.name, p.kind, p.default) for p in sr.parameters.values()]
    record("api", "signature identical (names, order, kinds, defaults)", pg == pr,
           f"gpu {sg} vs skimage {sr}" if pg != pr else str(sg))


def _img(rng, shape, dtype):
    a = rng.random(shape)
    if np.dtype(dtype).kind == "f":
        return a.astype(dtype)
    return a


def section_exact(args):
    header("EXACTNESS MATRIX (every branch x dtype x sigma x geometry)")
    rng = np.random.default_rng(1234)
    n = 0
    groups = [
        # (label, shape, channel_axis, fast_mode, [(patch_size, patch_distance, h)])
        ("fast 2D gray", (37, 41), None, True, [(3, 2, 0.1), (4, 3, 0.15), (5, 5, 0.1), (7, 11, 0.08)]),
        ("fast 2D RGB", (33, 29, 3), -1, True, [(3, 2, 0.1), (5, 4, 0.2), (7, 11, 0.1)]),
        ("fast 3D gray", (14, 15, 16), None, True, [(3, 1, 0.1), (5, 2, 0.15), (3, 3, 0.1), (7, 3, 0.08), (6, 4, 0.2)]),
        ("fast 3D 2-channel", (10, 11, 12, 2), -1, True, [(3, 2, 0.15), (5, 3, 0.2)]),
        ("fast 4D gray", (6, 7, 6, 7), None, True, [(3, 1, 0.2), (3, 2, 0.25), (4, 1, 0.2)]),
        ("fast 4D 2-channel", (5, 6, 5, 6, 2), -1, True, [(3, 1, 0.3)]),
        ("classic 2D gray", (24, 27), None, False, [(3, 2, 0.1), (4, 3, 0.15), (7, 5, 0.1)]),
        ("classic 2D RGB", (20, 22, 3), -1, False, [(3, 2, 0.2), (5, 3, 0.2)]),
        ("classic 3D gray", (9, 10, 11), None, False, [(3, 2, 0.1), (5, 2, 0.2)]),
    ]
    for label, shape, ca, fast, geos in groups:
        for dtype in (np.float32, np.float64):
            img = _img(rng, shape, dtype)
            for ps, pd, h in geos:
                for sigma in (0.0, 0.06):
                    hh = h * 0.8 if sigma else h
                    name = (f"{label:18s} {np.dtype(dtype).name:7s} patch={ps} dist={pd:2d} "
                            f"h={hh:.3f} sigma={sigma}")
                    check_case("exact", name, (img,),
                               dict(patch_size=ps, patch_distance=pd, h=hh, sigma=sigma,
                                    fast_mode=fast, channel_axis=ca))
                    n += 1
    return n


def section_dtypes(args):
    header("INPUT DTYPES, preserve_range, channel_axis")
    rng = np.random.default_rng(99)
    base = rng.random((19, 23))
    kw = dict(patch_size=3, patch_distance=3, h=0.15)
    conv = {
        "uint8": (base * 255).astype(np.uint8),
        "uint16": (base * 65535).astype(np.uint16),
        "uint32": (base * 4e9).astype(np.uint32),
        "int8": ((base - 0.5) * 250).astype(np.int8),
        "int16": ((base - 0.5) * 6e4).astype(np.int16),
        "int32": ((base - 0.5) * 2e9).astype(np.int32),
        "int64": ((base - 0.5) * 9e18).astype(np.int64),
        "bool": base > 0.5,
        "float16": base.astype(np.float16),
        "float32": base.astype(np.float32),
        "float64": base,
        "float64 non-contiguous": rng.random((19, 46))[:, ::2],
        "float32 Fortran order": np.asfortranarray(base.astype(np.float32)),
    }
    for nm, a in conv.items():
        for fast in (True, False):
            check_case("dtypes", f"{nm:24s} fast_mode={fast}", (a,), dict(kw, fast_mode=fast))
    for nm in ("uint8", "uint16", "int16", "float32"):
        hh = {"uint8": 30.0, "uint16": 8000.0, "int16": 8000.0, "float32": 0.15}[nm]
        check_case("dtypes", f"{nm:24s} preserve_range=True", (conv[nm],),
                   dict(patch_size=3, patch_distance=3, h=hh, preserve_range=True))
    rgb = rng.random((15, 17, 3)).astype(np.float32)
    vol2 = rng.random((8, 9, 10, 2)).astype(np.float32)
    for nm, a, ca in [("channel_axis=-1", rgb, -1), ("channel_axis=2", rgb, 2),
                      ("channel_axis=0", np.moveaxis(rgb, -1, 0).copy(), 0),
                      ("channel_axis=1", np.moveaxis(rgb, -1, 1).copy(), 1),
                      ("channel_axis=(0,)", np.moveaxis(rgb, -1, 0).copy(), (0,)),
                      ("channel_axis=[-1]", rgb, [-1]),
                      ("channel_axis=np.int64(0)", np.moveaxis(rgb, -1, 0).copy(), np.int64(0)),
                      ("3D, channel_axis=0", np.moveaxis(vol2, -1, 0).copy(), 0),
                      ("single channel, channel_axis=0 (squeeze quirk)",
                       rng.random((1, 12, 13)).astype(np.float32), 0),
                      ("single channel, channel_axis=-1", rng.random((12, 13, 1)).astype(np.float32), -1),
                      ("uint8 RGB channel_axis=-1", (rgb * 255).astype(np.uint8), -1)]:
        check_case("dtypes", nm, (a,), dict(kw, channel_axis=ca))
    check_case("dtypes", "image as keyword + channel_axis=0 (skimage does not move it)",
               (), dict(kw, image=np.moveaxis(rgb, -1, 0).copy(), channel_axis=0))
    check_case("dtypes", "classic 2D RGB channel_axis=0", (np.moveaxis(rgb, -1, 0).copy(),),
               dict(kw, channel_axis=0, fast_mode=False))


def section_edge(args):
    header("EDGE CASES AND ERRORS (must match result or exception exactly)")
    rng = np.random.default_rng(7)
    f32 = rng.random((17, 19)).astype(np.float32)
    v3 = rng.random((9, 10, 11)).astype(np.float32)
    nan = f32.copy(); nan[3, 4] = np.nan; nan[0, 0] = np.inf; nan[5, 5] = -np.inf
    nan3 = v3.copy(); nan3[2, 3, 4] = np.nan
    outl = np.where(f32 > 0.97, 1e4, f32).astype(np.float32)
    spec = f32.copy()
    spec[f32 < 0.15] = 0.0
    spec[(f32 >= 0.15) & (f32 < 0.25)] = -0.0
    spec[(f32 >= 0.25) & (f32 < 0.30)] = np.float32(1e-40)       # float32 subnormals
    spec[(f32 >= 0.30) & (f32 < 0.32)] = np.float32(-1.4e-45)
    spec[(f32 >= 0.32) & (f32 < 0.33)] = np.float32(3e38)
    spec3 = v3.copy(); spec3[v3 < 0.2] = 0.0; spec3[(v3 >= 0.2) & (v3 < 0.25)] = np.float32(2e-39)
    kw = dict(patch_size=3, patch_distance=2, h=0.2)
    cases = [
        ("float32 zeros/-0/subnormal/huge values", (spec,), kw),
        ("float32 zeros/-0/subnormal values, sigma", (spec,), dict(kw, sigma=0.2)),
        ("3D float32 zeros/subnormal values", (spec3,), dict(patch_size=3, patch_distance=2, h=0.2, sigma=0.1)),
        ("classic float32 zeros/-0/subnormal values", (spec,), dict(kw, fast_mode=False)),
        ("classic 3D float32 zeros/subnormal values", (spec3,), dict(patch_size=3, patch_distance=1, h=0.2, fast_mode=False)),
        ("patch_size even (4)", (f32,), dict(patch_size=4, patch_distance=2, h=0.2)),
        ("patch_size 0", (f32,), dict(patch_size=0, patch_distance=2, h=0.2)),
        ("patch_size 1", (f32,), dict(patch_size=1, patch_distance=2, h=0.2)),
        ("patch_size -1", (f32,), dict(patch_size=-1, patch_distance=2, h=0.2)),
        ("patch_size -1, 3D", (v3,), dict(patch_size=-1, patch_distance=2, h=0.2)),
        ("patch_size > image (multiple reflections)", (f32[:4, :5],), dict(patch_size=11, patch_distance=6, h=0.2)),
        ("patch_distance 0", (f32,), dict(patch_size=3, patch_distance=0, h=0.2)),
        ("patch_distance > image", (f32[:6, :7],), dict(patch_size=3, patch_distance=20, h=0.2)),
        ("patch_distance -1", (f32,), dict(patch_size=3, patch_distance=-1, h=0.2)),
        ("patch_distance -3 (2D normalisation range)", (f32,), dict(patch_size=7, patch_distance=-3, h=0.2)),
        ("patch_distance -3, 3D (3D normalisation range)", (v3,), dict(patch_size=7, patch_distance=-3, h=0.2)),
        ("patch_distance -10 (negative padding)", (f32,), dict(patch_size=3, patch_distance=-10, h=0.2)),
        ("h = 0", (f32,), dict(patch_size=3, patch_distance=2, h=0.0)),
        ("h = 0, 3D", (v3,), dict(patch_size=3, patch_distance=2, h=0.0)),
        ("h negative", (f32,), dict(patch_size=3, patch_distance=2, h=-0.2)),
        ("h = inf", (f32,), dict(patch_size=3, patch_distance=2, h=np.inf)),
        ("h = nan", (f32,), dict(patch_size=3, patch_distance=2, h=np.nan)),
        ("h huge", (f32,), dict(patch_size=3, patch_distance=2, h=1e30)),
        ("h tiny", (f32,), dict(patch_size=3, patch_distance=2, h=1e-30)),
        ("h as int", (f32,), dict(patch_size=3, patch_distance=2, h=1)),
        ("h as numpy float32", (f32,), dict(patch_size=3, patch_distance=2, h=np.float32(0.2))),
        ("sigma as numpy float32", (f32,), dict(kw, sigma=np.float32(0.07))),
        ("sigma as int", (f32,), dict(kw, sigma=1)),
        ("sigma negative", (f32,), dict(kw, sigma=-0.05)),
        ("sigma huge", (f32,), dict(kw, sigma=10.0)),
        ("patch_size numpy int64", (f32,), dict(patch_size=np.int64(5), patch_distance=np.int32(2), h=0.2)),
        ("fast_mode=0 (falsy int)", (f32,), dict(kw, fast_mode=0)),
        ("NaN/inf in image, fast 2D", (nan,), kw),
        ("NaN/inf in image, classic 2D", (nan,), dict(kw, fast_mode=False)),
        ("NaN in image, fast 3D", (nan3,), kw),
        ("NaN in image, classic 3D", (nan3,), dict(kw, fast_mode=False)),
        ("outliers -> int overflow in classic weights", (outl,), dict(patch_size=5, patch_distance=3, h=0.01, fast_mode=False)),
        ("constant image", (np.full((12, 13), 0.5, np.float32),), kw),
        ("all zeros float64", (np.zeros((12, 13)),), kw),
        ("tiny 1x1", (f32[:1, :1],), kw),
        ("tiny 2x2", (f32[:2, :2],), dict(patch_size=3, patch_distance=5, h=0.2)),
        ("size-1 axis (1, N) -> squeezed", (f32[:1],), kw),
        ("size-1 axes 3D (1, 1, N)", (v3[:1, :1],), kw),
        ("classic, patch_distance -1", (f32,), dict(kw, patch_distance=-1, fast_mode=False)),
        ("classic, patch_size 0", (f32,), dict(kw, patch_size=0, fast_mode=False)),
        ("classic, h = 0", (f32,), dict(kw, h=0.0, fast_mode=False)),
        ("classic, large search window", (rng.random((40, 37)).astype(np.float32),),
         dict(patch_size=7, patch_distance=40, h=0.05, fast_mode=False)),
        # errors
        ("ERR 1D image", (f32[0],), kw),
        ("ERR 5D grayscale", (rng.random((3, 3, 3, 3, 3)),), kw),
        ("ERR classic 3D multichannel", (rng.random((5, 6, 7, 2)),), dict(kw, channel_axis=-1, fast_mode=False)),
        ("ERR classic 4D", (rng.random((4, 4, 4, 4)),), dict(kw, fast_mode=False)),
        ("ERR complex image", (f32.astype(np.complex64),), kw),
        ("ERR object image", (f32.astype(object),), kw),
        ("ERR python list image", (f32.tolist(),), kw),
        ("ERR big-endian float64", (f32.astype(">f8"),), kw),
        ("ERR patch_size float", (f32,), dict(patch_size=3.0, patch_distance=2, h=0.2)),
        ("ERR patch_distance str", (f32,), dict(patch_size=3, patch_distance="2", h=0.2)),
        ("ERR h str", (f32,), dict(patch_size=3, patch_distance=2, h="0.2")),
        ("ERR h None", (f32,), dict(patch_size=3, patch_distance=2, h=None)),
        ("ERR channel_axis=(0, 1)", (rng.random((8, 9, 3)),), dict(kw, channel_axis=(0, 1))),
        ("ERR channel_axis out of range", (rng.random((8, 9, 3)),), dict(kw, channel_axis=5)),
        ("ERR empty image", (np.zeros((0, 5), np.float32),), kw),
        ("empty channel axis", (np.zeros((5, 6, 0), np.float32),), dict(kw, channel_axis=-1)),
    ]
    for name, a, k in cases:
        check_case("edge", name, a, k)


def _random_config(rng):
    nd = int(rng.choice([2, 2, 3, 3, 4]))
    multichannel = bool(rng.random() < 0.3)
    fast = True if nd == 4 or (nd == 3 and multichannel) else bool(rng.random() < 0.75)
    lim = {2: 26, 3: 13, 4: 7}[nd]
    shape = [int(rng.integers(1, lim + 1)) for _ in range(nd)]
    if rng.random() < 0.15:
        shape[int(rng.integers(nd))] = 1
    nch = int(rng.integers(1, 4)) if multichannel else 1
    ps = int(rng.integers(0, 8 if nd < 4 else 5))
    pd = int(rng.integers(0, {2: 7, 3: 4, 4: 2}[nd] + 1))
    if not fast:
        pd = min(pd, 3 if nd == 3 else 5)
        if nd == 3:
            ps = min(ps, 5)
    dtype = rng.choice(["float32", "float64", "uint8", "uint16", "int16"])
    h = float(rng.choice([0.0, 0.02, 0.1, 0.3, 1.0, 25.0])) if dtype in ("uint8", "uint16", "int16") else \
        float(rng.choice([0.0, 0.03, 0.1, 0.2, 0.5]))
    sigma = float(rng.choice([0.0, 0.0, 0.02, 0.1]))
    preserve = bool(rng.random() < 0.2)
    ca = None
    if multichannel:
        ax = int(rng.integers(0, nd + 1))
        shape.insert(ax, nch)
        ca = ax if rng.random() < 0.5 else ax - (nd + 1)
    raw = rng.random(shape)
    if dtype == "uint8":
        img = (raw * 255).astype(np.uint8)
    elif dtype == "uint16":
        img = (raw * 65535).astype(np.uint16)
    elif dtype == "int16":
        img = ((raw - 0.5) * 60000).astype(np.int16)
    else:
        img = raw.astype(dtype)
    kw = dict(patch_size=ps, patch_distance=pd, h=h, fast_mode=fast, sigma=sigma,
              preserve_range=preserve, channel_axis=ca)
    return img, kw


def section_fuzz(args):
    header(f"RANDOMISED CONFIGURATIONS (n={args.fuzz}, seed={args.seed})")
    rng = np.random.default_rng(args.seed)
    for i in range(args.fuzz):
        img, kw = _random_config(rng)
        desc = (f"#{i:03d} {img.dtype.name:7s} shape={img.shape} " +
                " ".join(f"{k}={v}" for k, v in kw.items() if k != "preserve_range" or v))
        check_case("fuzz", desc, (img,), kw)


def section_sweep(args):
    header("EXECUTION-PLAN SWEEP (tile shape x concurrent shifts, repeated)")
    rng = np.random.default_rng(42)
    q = args.quick
    probs = [
        ("3D", rng.random((24, 28, 32) if q else (40, 48, 56)).astype(np.float32), dict(patch_size=5, patch_distance=3, h=0.1)),
        ("3D sigma f64", rng.random((20, 22, 26) if q else (32, 36, 40)), dict(patch_size=7, patch_distance=2, h=0.1, sigma=0.05)),
        ("2D", rng.random((180, 97) if q else (420, 257)).astype(np.float32), dict(patch_size=7, patch_distance=6, h=0.1)),
        ("4D", rng.random((8, 9, 10, 11) if q else (12, 13, 14, 15)).astype(np.float32), dict(patch_size=3, patch_distance=2, h=0.2)),
    ]
    for label, img, kw in probs:
        nd = img.ndim
        t = time.perf_counter()
        ref = sk_nlm(img, **kw)
        tcpu = time.perf_counter() - t
        print(f"  reference {label} {img.shape}: skimage {tcpu:.1f}s")
        Gs = [1] if nd == 4 else ([1, 3, 8, 64] if not q else [1, 8])
        nbs = [1] if nd == 4 else [1, 2]
        tiles = list(nlm_cuda._TILES[nd])
        if nd != 4:   # neighbour-prefetch and register-capped variants of the integral kernel
            tiles += [t[:3] + (t[3] if len(t) > 3 else 1, 1, 1) for t in nlm_cuda._TILES[nd][:4]]
            tiles += [nlm_cuda._TILES[nd][0][:3] + (1, 1, 3), nlm_cuda._TILES[nd][0][:3] + (1, 0, 2)]
        # staged coalesced integral stores (write-back), alone and with prefetch / grouping
        tiles += [t[:3] + (t[3] if len(t) > 3 else 1, p, 1, 1)
                  for t in nlm_cuda._TILES[nd][:4] for p in ((0, 1) if nd != 4 else (0,))]
        tiles += [t[:3] + (t[3], 1 if nd != 4 else 0, 1, 1) for t in nlm_cuda._TILES[nd] if len(t) > 3]
        # staged coalesced image loads (write-back + PST), with / without prefetch and grouping
        tiles += [t[:3] + (t[3] if len(t) > 3 else 1, p, 1, 1, 1)
                  for t in nlm_cuda._TILES[nd] for p in ((0, 1) if nd != 4 else (0,))]
        for tile, G, nb in itertools.product(tiles, Gs, nbs):
                nlm_cuda._force_config = (tile, G, max(G, 16), nb)
                try:
                    for rep in range(args.repeat):
                        out, _, dt = call(gpu_nlm, (img,), kw)
                        info = nlm_cuda.last_run_info()
                        plan = (f"tile={tile} G={info.get('concurrent_shifts')} K={info.get('group')} "
                                f"sets={info.get('buffer_sets')}")
                        if out[0] != "ok":
                            record("sweep", f"{label} {plan} run {rep}", False, f"{out[1]}: {out[2]}\n{out[3]}", dt)
                            break
                        ok, detail = compare(out[1], ref)
                        record("sweep", f"{label} {plan} run {rep}", ok, detail, dt)
                finally:
                    nlm_cuda._force_config = None
    # persistent integral CTAs (capped grid, tiles taken in a loop)
    for label, img, kw in probs:
        ref = sk_nlm(img, **kw)
        nd = img.ndim
        try:
            for tile in (nlm_cuda._TILES[nd][0], nlm_cuda._TILES[nd][0][:3] + (1, 0 if nd == 4 else 1, 1, 1)):
                for cap in (1, 2, 3):
                    for G in ((1,) if nd == 4 else (1, 64)):
                        nlm_cuda._CAP_OVERRIDE = cap
                        nlm_cuda._force_config = (tile, G, 64, 1 if nd == 4 else 2)
                        out, _, dt = call(gpu_nlm, (img,), kw)
                        ok = out[0] == "ok" and compare(out[1], ref)[0]
                        record("sweep", f"{label} persistent CTAs/SM={cap} tile={tile} G={G}", ok,
                               "" if ok else (str(out[1:3]) if out[0] != "ok" else compare(out[1], ref)[1]), dt)
        finally:
            nlm_cuda._CAP_OVERRIDE = None
            nlm_cuda._force_config = None
    # plane-sweep distance kernel forced on (2-D / 3-D), several chunk sizes
    for label, img, kw in probs:
        if img.ndim == 4:
            continue
        ref = sk_nlm(img, **kw)
        saved_chunk = nlm_cuda._DIST_CHUNK
        try:
            for chunk in (64, 7, 3):
                nlm_cuda._DIST_OVERRIDE, nlm_cuda._DIST_CHUNK = 1, chunk
                for G in (1, 64):
                    nlm_cuda._force_config = (nlm_cuda._TILES[img.ndim][0], G, 64, 2)
                    out, _, dt = call(gpu_nlm, (img,), kw)
                    info = nlm_cuda.last_run_info()
                    ok = out[0] == "ok" and compare(out[1], ref)[0]
                    record("sweep", f"{label} plane-sweep distance chunk={chunk} G={G} "
                           f"({info.get('distance_kernel')})", ok,
                           "" if ok else (str(out[1:3]) if out[0] != "ok" else compare(out[1], ref)[1]), dt)
        finally:
            nlm_cuda._DIST_OVERRIDE, nlm_cuda._DIST_CHUNK = None, saved_chunk
            nlm_cuda._force_config = None
    # repeated default-plan runs: any race shows up as a non-reproducible bit
    img, kw = probs[0][1], probs[0][2]
    ref = sk_nlm(img, **kw)
    outs = []
    for rep in range(max(3, args.repeat * 2)):
        out, _, dt = call(gpu_nlm, (img,), kw)
        if out[0] == "ok":
            outs.append(out[1])
    same = len(outs) > 1 and all(compare(o, outs[0])[0] for o in outs)
    record("sweep", f"default plan, {len(outs)} repeated runs bitwise reproducible", same)
    record("sweep", "default plan equals skimage", bool(outs) and compare(outs[0], ref)[0])
    # online tuning path (forced on a small problem; uses a throw-away tuning file)
    saved = (nlm_cuda._TUNE_PATH, nlm_cuda._tuned, nlm_cuda._TUNE_MIN_SECONDS)
    tmpf = os.path.join(tempfile.mkdtemp(), "tuning.json")
    try:
        nlm_cuda._TUNE_PATH, nlm_cuda._tuned, nlm_cuda._TUNE_MIN_SECONDS = tmpf, None, 0.0
        for label, img, kw in probs:
            ref = sk_nlm(img, **kw)
            for rep in range(2):
                out, _, dt = call(gpu_nlm, (img,), kw)
                info = nlm_cuda.last_run_info()
                ok = out[0] == "ok" and compare(out[1], ref)[0]
                record("sweep", f"{label} online-tuned run {rep}: plan from {info.get('plan_source')}, "
                       f"tile={info.get('tile')} {info.get('online_tuning_ps_per_op') or ''}", ok,
                       "" if ok else (out[1:] if out[0] != "ok" else compare(out[1], ref)[1]), dt)
            nlm_cuda.set_profiling(True)
            try:
                out, _, dt = call(gpu_nlm, (img,), kw)
            finally:
                nlm_cuda.set_profiling(False)
            info = nlm_cuda.last_run_info()
            ok = out[0] == "ok" and compare(out[1], ref)[0] and "profile" in info
            record("sweep", f"{label} profiled run", ok, "" if ok else str(out[:3]), dt)
    finally:
        nlm_cuda._TUNE_PATH, nlm_cuda._tuned, nlm_cuda._TUNE_MIN_SECONDS = saved


def section_cupy(args):
    header("CUPY ARRAYS IN -> CUPY ARRAYS OUT")
    import cupy as cp
    rng = np.random.default_rng(5)
    cases = [("fast 3D float32", rng.random((10, 12, 14)).astype(np.float32), {}),
             ("fast 2D uint8 RGB", (rng.random((20, 22, 3)) * 255).astype(np.uint8), dict(channel_axis=-1)),
             ("classic 2D int16", ((rng.random((18, 19)) - 0.5) * 3e4).astype(np.int16), dict(fast_mode=False)),
             ("fast 2D float64 channel_axis=0", rng.random((2, 16, 17)), dict(channel_axis=0))]
    for name, a, extra in cases:
        kw = dict(patch_size=3, patch_distance=2, h=0.15, **extra)
        ref = sk_nlm(a, **kw)
        try:
            out = gpu_nlm(cp.asarray(a), **kw)
            is_cp = isinstance(out, cp.ndarray)
            ok, detail = compare(out, ref)
            record("cupy", name, ok and is_cp, detail if is_cp else "result is not a CuPy array")
        except Exception as e:  # noqa: BLE001
            record("cupy", name, False, f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
#                                 benchmark
# ---------------------------------------------------------------------------
def _gpu_time(img, kw, repeats):
    # warm-up: compile, first allocation, and the online tuning calls (the first
    # call times kernel variants, the next few time the persistent-CTA cap)
    ntune = 0
    for _ in range(8):
        t = time.perf_counter()
        gpu_nlm(img, **kw)
        _sync()
        ntune += 1
        info = nlm_cuda.last_run_info()
        if info.get("mode") != "fast" or info.get("tuning_complete", True):
            break
    if ntune > 1:
        print(f"    ({ntune} warm-up / tuning calls before timing)")
    ts, out = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        out = gpu_nlm(img, **kw)
        _sync()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)), out, nlm_cuda.last_run_info()


def _cpu_estimate(img, kw, budget_s):
    """Time skimage on centred crops of growing size and extrapolate linearly in
    the padded voxel count (the fast algorithm's work is shifts x padded voxels)."""
    nd = img.ndim if kw.get("channel_axis") is None else img.ndim - 1
    pad = (kw.get("patch_size", 7) | 1) // 2 + kw.get("patch_distance", 11) + 1
    full = np.prod([n + 2 * pad for n in img.shape[:nd]])
    frac = 0.15
    last = None
    while True:
        side = [max(4, int(round(n * frac ** (1.0 / nd)))) for n in img.shape[:nd]]
        sl = tuple(slice((n - s) // 2, (n - s) // 2 + s) for n, s in zip(img.shape[:nd], side))
        crop = np.ascontiguousarray(img[sl])
        t = time.perf_counter()
        sk_nlm(crop, **kw)
        dt = time.perf_counter() - t
        vox = np.prod([s + 2 * pad for s in side])
        last = dt * full / vox
        if dt > budget_s / 4 or frac >= 1.0:
            return last, frac >= 1.0
        frac = min(1.0, frac * max(2.0, (budget_s / 4) / max(dt, 1e-3)))


def section_bench(args):
    header("BENCHMARK (GPU vs scikit-image on this machine's CPU)")
    if args.autotune:
        print("  autotuning (results cached for this GPU; every plan is bitwise identical)...")
    s = args.bench_scale
    rng = np.random.default_rng(2024)

    def vol(shape, dtype=np.float32):
        shape = tuple(max(8, int(round(n * s))) for n in shape)
        x = np.zeros(shape, np.float64)
        sl = tuple(slice(n // 4, 3 * n // 4) for n in shape)
        x[sl] = 1.0
        return (x + 0.3 * rng.standard_normal(shape)).astype(dtype)

    small = args.quick
    workloads = [
        ("3D float32, patch 7, dist 3 (your paper's setting)", vol((96,) * 3 if small else (192,) * 3),
         dict(patch_size=7, patch_distance=3, h=0.25)),
        ("3D float32, skimage defaults (patch 7, dist 11)", vol((48,) * 3 if small else (96,) * 3),
         dict(patch_size=7, patch_distance=11, h=0.25)),
        ("3D float64, patch 5, dist 3, sigma", vol((64,) * 3 if small else (128,) * 3, np.float64),
         dict(patch_size=5, patch_distance=3, h=0.2, sigma=0.3)),
        ("2D float32 grayscale, defaults", vol((1024, 1024) if small else (2048, 2048)),
         dict(patch_size=7, patch_distance=11, h=0.25)),
        ("2D float32 RGB, patch 5, dist 6", np.stack([vol((768, 768) if small else (1536, 1536))] * 3, -1),
         dict(patch_size=5, patch_distance=6, h=0.25, channel_axis=-1)),
        ("4D float32, patch 3, dist 2", vol((24,) * 4 if small else (40,) * 4),
         dict(patch_size=3, patch_distance=2, h=0.25)),
        ("2D classic (fast_mode=False), patch 7, dist 7", vol((256, 256) if small else (512, 512)),
         dict(patch_size=7, patch_distance=7, h=0.25, fast_mode=False)),
    ]
    if args.bench_shape:
        workloads.insert(0, (f"3D float32 custom {tuple(args.bench_shape)}, patch 7, dist 3",
                             (0.3 * rng.standard_normal(tuple(args.bench_shape))).astype(np.float32),
                             dict(patch_size=7, patch_distance=3, h=0.25)))
    rows = []
    for name, img, kw in workloads:
        print(f"\n  {name}: shape {img.shape}")
        try:
            if args.autotune and kw.get("fast_mode", True):
                nlm_cuda.autotune(img, **{k: v for k, v in kw.items() if k != "fast_mode"},
                                  verbose=False)
            tg, out, info = _gpu_time(img, kw, args.bench_repeats)
        except Exception as e:  # noqa: BLE001
            record("bench", name, False, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}")
            continue
        if args.cpu_full:
            t = time.perf_counter()
            ref = sk_nlm(img, **kw)
            tc, exact_est = time.perf_counter() - t, "measured"
            ok, detail = compare(out, ref)
            record("bench", f"{name}: full-size result bitwise identical", ok, detail)
        else:
            tc, full = _cpu_estimate(img, kw, args.cpu_budget)
            exact_est = "measured" if full else "estimated"
        frac = info.get("fp64_roofline_fraction") if info.get("mode") == "fast" else None
        row = dict(workload=name, shape=list(img.shape), gpu_s=tg, cpu_s=tc, cpu_kind=exact_est,
                   speedup=tc / tg, plan=[info.get("tile"), info.get("concurrent_shifts"), info.get("group")],
                   fp64_fraction=frac, required_fp64_Gops=(info.get("required_fp64_ops") or 0) / 1e9)
        rows.append(row)
        print(f"    GPU {tg:9.3f} s   skimage {tc:10.2f} s ({exact_est})   speed-up {tc / tg:8.1f}x")
        if frac is not None:
            lb = info["required_fp64_ops"] / info["device_fp64_ops_per_s"]
            print(f"    FP64 work {row['required_fp64_Gops']:.1f} Gop -> exactness lower bound "
                  f"{lb:.3f} s on this GPU; achieved {100 * frac:.0f}% of FP64 peak "
                  f"(plan tile={info.get('tile')} G={info.get('concurrent_shifts')} K={info.get('group')})")
        ik = info.get("integral_kernel")
        if ik:
            row["integral_kernel"] = ik
            print(f"    integral kernel: {ik.get('regs')} registers/thread, {ik.get('spill_bytes')} B spilled, "
                  f"{ik.get('blocks_per_sm')} blocks x {ik.get('threads_per_block')} threads per SM "
                  f"({ik.get('warps_per_sm')} warps), {ik.get('shared_bytes_per_block')} B shared/block")
        if frac is not None:
            row["persistent_ctas_per_sm"] = info.get("persistent_ctas_per_sm")
            row["cap_tuning_ps_per_op"] = info.get("cap_tuning_ps_per_op")
            print(f"    persistent integral CTAs per SM: {info.get('persistent_ctas_per_sm') or 'off'}"
                  + (f"  (timed, ps per op: {info['cap_tuning_ps_per_op']})"
                     if info.get("cap_tuning_ps_per_op") else ""))
            row["distance_kernel"] = info.get("distance_kernel")
            print(f"    distance kernel: {info.get('distance_kernel')}"
                  + (f"  (timed, ps per voxel: {info['online_tuning_distance_ps_per_voxel']})"
                     if info.get("online_tuning_distance_ps_per_voxel") else ""))
            print(f"    plan from {info.get('plan_source')}, buffer sets {info.get('buffer_sets')}"
                  + (f", online tuning (ps per integral op): {info['online_tuning_ps_per_op']}"
                     if info.get("online_tuning_ps_per_op") else ""))
        if frac is not None and not args.no_profile:
            nlm_cuda.set_profiling(True)
            try:
                gpu_nlm(img, **kw)
                _sync()
                prof = nlm_cuda.last_run_info().get("profile", {})
            finally:
                nlm_cuda.set_profiling(False)
            tot = sum(v["seconds"] for v in prof.values()) or 1.0
            row["profile"] = prof
            print(f"    per-kernel profile (serialised run, {tot:.3f} s of GPU time):")
            for fam in ("pad", "integral", "archive", "distance", "accumulate", "finalize"):
                if fam in prof:
                    v = prof[fam]
                    fr = f"{100 * v['fp64_fraction']:5.1f}% of FP64 peak" if v["fp64_ops"] else ""
                    print(f"      {fam:11s} {v['seconds']:8.4f} s  {100 * v['seconds'] / tot:5.1f}% of time  {fr}")
        record("bench", name, True, f"{tc / tg:.1f}x vs skimage", seconds=tg)
    if rows:
        print("\n  " + "-" * 92)
        print(f"  {'workload':52s} {'GPU s':>8s} {'CPU s':>9s} {'speed-up':>9s} {'FP64 %':>7s}")
        for r in rows:
            fr = f"{100 * r['fp64_fraction']:.0f}" if r["fp64_fraction"] is not None else "-"
            print(f"  {r['workload'][:52]:52s} {r['gpu_s']:8.3f} {r['cpu_s']:9.1f}"
                  f"{'*' if r['cpu_kind'] == 'estimated' else ' '}{r['speedup']:8.1f}x {fr:>7s}")
        print("  (* = skimage time extrapolated from cropped runs; use --cpu-full to measure)")
        print("  FP64 % = required FP64 operations / (GPU time x theoretical FP64 rate at base"
              " boost clock); values near 100% mean the run sits at the bound that bitwise"
              " exactness imposes.")
    return rows


def section_diagnose(args):
    header("INTEGRAL-PASS BOTTLENECK DIAGNOSIS (timing only, results discarded)")
    print("  Each variant removes one cost from the integral kernel; the removal that"
          " speeds it up most\n  is the bottleneck.  Also measures this GPU's real FP64"
          " add throughput and latency.")
    shape = (96,) * 3 if args.quick else (192,) * 3
    try:
        r = nlm_cuda.diagnose(shape=shape, patch_size=7, patch_distance=3, h=0.25, verbose=False)
    except Exception as e:  # noqa: BLE001
        record("diagnose", "diagnose() ran", False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
        return None
    mb = r.get("fp64_microbenchmark", {})
    print(f"\n  FP64 add microbenchmark: {mb.get('fp64_add_ops_per_s', 0) / 1e9:.1f} Gop/s measured vs "
          f"{mb.get('nominal_fp64_ops_per_s', 0) / 1e9:.1f} nominal "
          f"({100 * mb.get('measured_fraction_of_nominal', 0):.0f}%), dependent-add latency "
          f"{mb.get('fp64_add_latency_cycles', 0):.1f} cycles")
    print(f"  workload {tuple(shape)} float32, patch 7, dist 3; plan {r.get('plan')}")
    var = r.get("integral_variants", {})
    base = next((v for k_, v in var.items() if "baseline" in k_), {}).get("seconds")
    for name, v in var.items():
        k = v.get("kernel") or {}
        rel = f"{base / v['seconds']:5.2f}x" if base and v.get("seconds") else "   - "
        print(f"    {name:<40s} {1e3 * v['seconds']:9.1f} ms  {rel} vs baseline  "
              f"{100 * v['fp64_fraction']:5.1f}% FP64 peak  regs {k.get('regs')}, "
              f"{k.get('blocks_per_sm')} blocks/SM, spill {k.get('spill_bytes')} B")
    record("diagnose", "diagnose() ran", bool(var), "")
    return r


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=None,
                    choices=["env", "api", "exact", "dtypes", "edge", "fuzz", "sweep", "cupy", "bench",
                             "diagnose"])
    ap.add_argument("--skip", nargs="+", default=[])
    ap.add_argument("--quick", action="store_true", help="smaller fuzz, sweep and benchmark sizes")
    ap.add_argument("--fuzz", type=int, default=None, help="number of random configurations")
    ap.add_argument("--seed", type=int, default=20261120)
    ap.add_argument("--repeat", type=int, default=None, help="repeats per plan in the sweep")
    ap.add_argument("--bench-repeats", type=int, default=3)
    ap.add_argument("--bench-scale", type=float, default=1.0, help="scale benchmark sizes")
    ap.add_argument("--no-profile", action="store_true", help="skip the per-kernel profile run in bench")
    ap.add_argument("--bench-shape", type=int, nargs=3, default=None,
                    help="extra 3D float32 benchmark volume, e.g. 512 512 400")
    ap.add_argument("--cpu-full", action="store_true",
                    help="run skimage on the full benchmark volumes (slow) and compare them bitwise")
    ap.add_argument("--cpu-budget", type=float, default=30.0,
                    help="seconds of skimage time per workload for the extrapolated CPU estimate")
    ap.add_argument("--autotune", action="store_true", help="autotune each benchmark workload first")
    ap.add_argument("--json", default=os.path.join(HERE, "nlm_cuda_test_report.json"))
    args = ap.parse_args()
    if args.fuzz is None:
        args.fuzz = 60 if args.quick else 250
    if args.repeat is None:
        args.repeat = 1 if args.quick else 2
    sections = args.only or ["env", "api", "exact", "dtypes", "edge", "fuzz", "sweep", "cupy", "bench",
                             "diagnose"]
    sections = [s for s in sections if s not in args.skip]

    t0 = time.perf_counter()
    report = dict(args=vars(args))
    fns = dict(env=section_env, api=section_api, exact=section_exact, dtypes=section_dtypes,
               edge=section_edge, fuzz=section_fuzz, sweep=section_sweep, cupy=section_cupy,
               bench=section_bench, diagnose=section_diagnose)
    for sname in sections:
        try:
            r = fns[sname](args)
            if sname in ("env", "bench", "diagnose"):
                report[sname] = r
        except KeyboardInterrupt:
            print("\ninterrupted")
            break
        except Exception as e:  # noqa: BLE001
            record(sname, f"section {sname} crashed", False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}")

    header("SUMMARY")
    by = {}
    for r in RESULTS:
        by.setdefault(r["section"], [0, 0])
        by[r["section"]][0 if r["ok"] else 1] += 1
    for sname, (p, f) in by.items():
        print(f"  {sname:8s} {p:5d} passed {f:5d} failed")
    fails = [r for r in RESULTS if not r["ok"]]
    total = len(RESULTS)
    print(f"\n  {total - len(fails)}/{total} checks passed in {time.perf_counter() - t0:.0f} s")
    if fails:
        print(_c("\n  FAILURES:", 31))
        for r in fails[:60]:
            print(f"   [{r['section']}] {r['name']}\n      {r['detail'][:1500]}")
        if len(fails) > 60:
            print(f"   ... and {len(fails) - 60} more (see JSON report)")
    else:
        print(_c("\n  ALL CHECKS PASSED: nlm_cuda is bitwise identical to scikit-image "
                 f"{skimage.__version__} on every tested branch.", 32))
    report["results"] = RESULTS
    try:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        print(f"\n  report written to {args.json}")
    except OSError as e:
        print(f"  could not write report: {e}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
