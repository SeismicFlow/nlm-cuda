# -*- coding: utf-8 -*-
"""
nlm_cuda -- bitwise-exact GPU drop-in replacement for
``skimage.restoration.denoise_nl_means`` (scikit-image 0.26).

    from nlm_cuda import denoise_nl_means      # instead of
    # from skimage.restoration import denoise_nl_means

Scope
-----
Every branch of scikit-image's implementation is reproduced:

* fast mode (default) for 2-D, 3-D and 4-D images, any number of channels;
* classic mode (``fast_mode=False``) for 2-D (any channels) and 3-D;
* float32 and float64 pipelines, ``sigma`` noise correction, ``preserve_range``,
  ``channel_axis`` (including scikit-image's own squeeze/moveaxis quirks),
  dtype conversion of integer/bool/float16 inputs, argument coercion and the
  same exceptions for the same invalid inputs.

Results are bit-for-bit identical to scikit-image's compiled x86-64 build
(the Windows/Linux wheels: SSE2, no FMA, ``cvttsd2si``).  NaN payloads are not
compared (GPUs produce canonical NaNs); NaN *positions* match.

Inputs may also be CuPy arrays, in which case the result stays on the GPU.
Only dependencies: NumPy and CuPy.  Kernels are JIT-compiled by NVRTC once per
configuration and cached on disk by CuPy.

How exactness is achieved
-------------------------
scikit-image's fast mode works entirely in float64.  For every shift ``t`` it
builds an integral image of ``(padded - padded[t])**2`` with an 8-term
(3-D) inclusion-exclusion recurrence, then reads 8 corners per voxel.  Because
floating-point addition is not associative, the *only* way to get identical
bits is to perform the same IEEE operations in the same order.  Two
non-obvious facts had to be reproduced:

1. The recurrence is a sequential 3-D dependency chain.  On the GPU it is run
   as a skewed wavefront: one thread per line of the volume, lines advance
   one 4-column block per step, offset by their local coordinate sum, so every
   value a thread needs was produced one step earlier.  Tiles of lines are
   dispatched in diagonal order by an atomic ticket and synchronise through
   per-tile step counters (deadlock-free at any occupancy).
2. scikit-image reuses ONE integral buffer for all shifts and never clears
   it.  In 3-D, shifts with ``t_row <= -2`` read stale rows left behind by
   shift ``(t_pln-1, d, min(d, ncol-1-c))``.  This rule was derived by hand
   and verified by brute-force simulation; the GPU keeps an explicit archive
   of exactly those rows so many shifts can run concurrently in separate
   buffers.  2-D never reads stale data; 4-D runs one shift at a time in a
   single buffer, which reproduces the stale reads by construction.

The weight ``alpha * _fast_exp(-max(dist,0)/den)`` only depends on the integer
``trunc(EXP_A * dist/den)``.  It is computed with one multiplication plus an
exact integer certificate; the tiny fraction of pairs (~1e-8) where the
certificate cannot decide fall back to the IEEE division.  Weights are stored
as their high 32 bits (the low 32 bits are always zero), and accumulation is
done in gather form in skimage's exact per-voxel order.

Performance model
-----------------
Bitwise exactness pins the arithmetic to scikit-image's float64 operation
sequence: per voxel and shift, 9 FP64 operations for the 3-D integral (+1 with
``sigma``), 8 for the distance (7 adds + 1 multiply) and 3 per contribution for
the accumulation.  The additions cannot be removed or reassociated without
changing bits, so on any GPU the run time is bounded below by
``required_fp64_ops / device_fp64_peak``.  GeForce cards run FP64 at 1/32
(Pascal) or 1/64 (Turing..Blackwell) of FP32, which makes this the binding
limit there.

The kernels execute at most that operation count (checked in the generated
PTX: no extra FP64 instructions, no FMA); everything else -- weight logic, the
max(distance, 0) clamp, float32->float64 conversion of the image -- runs on
the integer pipes, which are otherwise idle on FP64-bound GPUs.  For float32
images the accumulation's weight * value product is exact (21 x 24 significant
bits) and is formed on the integer pipes too (FP64 multiply only for zero,
subnormal or non-finite values), which removes a third of its FP64 work.
float32 images are kept as float32 on the GPU (exact), halving image traffic.
CuPy compiles every kernel with -ftz=true (appended after the caller's
options), which would flush float32 subnormals to zero; all float32
arithmetic, comparisons and conversions here are therefore written as PTX
instructions without .ftz (or done bitwise), so subnormals behave as in SSE2.

Sweep pipeline (2-D any channels, 3-D one channel): the integral image of one
shift is computed by ONE thread block sweeping the whole region -- lanes are
32 consecutive rows, warps are planes (3-D) or round-robin row blocks (2-D),
time is columns, lanes skewed by one column.  Row neighbours come from warp
shuffles, plane neighbours from a tiny shared exchange between adjacent warps,
and the lane-31 -> lane-0 hand-over of consecutive row blocks from a shared
ring; there is no inter-block synchronisation at all, and the 3-D archive of
stale rows is written by the integral kernel itself.  Image and integral live
in "diagonal-blocked" layouts in which such a skewed run of 32 rows is
contiguous, so every load and store is a full-width access.  The distance
maps are computed from shared-memory tiles of the integral (3-D: a ring of
2o+1 plane slabs, so every integral value is fetched about once per block).
The sweep parameters (warps per block, barrier interval) are timed online on
the first batches (or, with few batches, over the first calls) and remembered
per GPU and problem class.  4-D and multichannel 3-D use the tiled wavefront
below.

Execution: the integral pass of a batch of G shifts runs on one CUDA stream
while the distance maps and the ordered accumulation of the previous batch run
on a second stream (two integral buffer sets, event-synchronised), so the
FP64-heavy and the memory-heavy kernels overlap.  Tile shape, G, the
accumulation group K and the number of buffer sets come from an analytic model
of the device (SM count, FP64 rate, occupancy limits, free memory).  The best
model candidates (re-ranked with the driver's real occupancy of each compiled
kernel, plus variants with producer-tile neighbour prefetch and with a
register cap) are then timed on the first batches of the first large call
and the fastest is remembered per GPU model and problem class (in memory and
in a JSON file, see ``NLM_CUDA_TUNE_FILE``; ``NLM_CUDA_AUTOTUNE=0`` disables
this).  ``autotune()`` performs an exhaustive offline search instead.

Volume-size independence (1.2): the whole-volume pipeline above keeps one
full-size float64 integral buffer per concurrent shift, so on large volumes
memory, not compute, limits the number of shifts in flight (500^3 on an
11 GB card: 3 of 56 integral CTAs).  Two further pipelines remove that limit
(3-D, one channel):

* streaming: the volume is processed in slabs of S output planes; each shift
  keeps only a ring of integral planes and a ring of distance-map planes, the
  integral sweep of slab k+1 overlaps the distances / accumulation of slab k.
  scikit-image's stale rows (shifts (tp, t_row <= -2) read rows left by
  (tp-1, d, .)) are precomputed by nlm_arch3p from the same recurrence, so one
  batch may span several t_pln values and the number of concurrent shifts is
  set by the device's resident integral CTAs, not by the volume;
* out-of-core: as streaming, but the padded image enters plane rings and the
  float64 sums stream between pinned host memory and the GPU one slab at a
  time, so volumes larger than GPU memory run with bounded device memory.

The pipeline is chosen per call from the device's properties and free memory:
streaming when the whole-volume pipeline cannot keep one integral CTA per
resident slot busy, out-of-core when the in-core pipelines do not fit (or a
whole-volume index would exceed 32 bits).  Every pipeline performs the same
IEEE operations in the same order: results are bitwise identical.

``last_run_info()`` reports the FP64 operations the call required (with the
accumulation counted only for pairs scikit-image does not skip), the device's
theoretical FP64 rate and the achieved fraction.  ``set_profiling(True)`` (or
``NLM_CUDA_PROFILE=1``) adds a per-kernel time breakdown.  ``diagnose()``
measures the device's real FP64 add throughput and latency and times the
integral kernel with one cost removed at a time (bottleneck analysis).
"""
import functools
import itertools
import json
import math
import operator
import os
import struct
import threading
import time
import warnings

import numpy as np

__all__ = ["denoise_nl_means", "last_run_info", "autotune", "set_profiling", "diagnose"]
__version__ = "1.2.1"
SKIMAGE_REFERENCE_VERSION = "0.26.0"

# ---------------------------------------------------------------------------
#                       lazy CuPy import / array helpers
# ---------------------------------------------------------------------------
_cp_mod = None


def _cupy():
    global _cp_mod
    if _cp_mod is None:
        try:
            import cupy
        except ImportError as exc:  # pragma: no cover
            raise ImportError("nlm_cuda requires CuPy (pip install cupy-cuda12x)") from exc
        _cp_mod = cupy
    return _cp_mod


def _is_cupy(a):
    if _cp_mod is None:
        mod = type(a).__module__
        if not mod.startswith("cupy"):
            return False
        _cupy()
    return isinstance(a, _cp_mod.ndarray)


def _xp_of(a):
    return _cupy() if _is_cupy(a) else np


# ---------------------------------------------------------------------------
#        Port of the scikit-image 0.26 Python layer (dtype handling etc.)
# ---------------------------------------------------------------------------
def _build_type_tables():
    names = ("int8", "byte", "int16", "short", "int32", "int64", "longlong", "int_",
             "intp", "intc", "uint8", "ubyte", "uint16", "ushort", "uint32", "uint64",
             "ulonglong", "uint", "uintp", "uintc")
    integer_types = [getattr(np, n) for n in names if hasattr(np, n)] + [int]
    rng = {t: (np.iinfo(t).min, np.iinfo(t).max) for t in integer_types}
    dtype_range = {bool: (False, True), np.bool_: (False, True), float: (-1, 1),
                   np.float16: (-1, 1), np.float32: (-1, 1), np.float64: (-1, 1)}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        if hasattr(np, "bool8"):
            dtype_range[np.bool8] = (False, True)
    dtype_range.update(rng)
    return list(dtype_range.keys())


_supported_types = _build_type_tables()


def _dtype_itemsize(itemsize, *dtypes):
    return next(dt for dt in dtypes if np.dtype(dt).itemsize >= itemsize)


def _img_as_float(image, xp):
    """skimage.util.img_as_float == _convert(image, np.floating)."""
    image = xp.asarray(image)
    dtypeobj_in = image.dtype
    dtypeobj_out = np.dtype("float64")
    dtype_in = dtypeobj_in.type
    dtype_out = dtypeobj_out.type
    kind_in = dtypeobj_in.kind
    itemsize_in = dtypeobj_in.itemsize
    if np.issubdtype(dtype_in, np.floating):
        return image
    if not (dtype_in in _supported_types and dtype_out in _supported_types):
        raise ValueError(f"Cannot convert from {dtypeobj_in} to {dtypeobj_out}.")
    if kind_in in "ui":
        imin_in = np.iinfo(dtype_in).min
        imax_in = np.iinfo(dtype_in).max
    if kind_in == "b":
        return image.astype(dtype_out)
    computation_type = _dtype_itemsize(itemsize_in, dtype_out, np.float32, np.float64)
    if kind_in == "u":
        image = xp.multiply(image, 1.0 / imax_in, dtype=computation_type)
    elif kind_in == "i":
        image = xp.multiply(image, 1.0 / imax_in, dtype=computation_type)
        xp.maximum(image, -1.0, out=image)
    else:
        image = xp.add(image, 0.5, dtype=computation_type)
        image *= 2 / (imax_in - imin_in)
    return xp.asarray(image, dtype_out)


def _convert_to_float(image, preserve_range, xp):
    """skimage._shared.utils.convert_to_float."""
    if image.dtype == np.float16:
        return image.astype(np.float32)
    if preserve_range:
        if image.dtype.char not in "df":
            image = image.astype(float)
    else:
        image = _img_as_float(image, xp)
    return image


def _channel_as_last_axis(func):
    """skimage._shared.utils.channel_as_last_axis() (default arguments)."""

    @functools.wraps(func)
    def fixed_func(*args, **kwargs):
        channel_axis = kwargs.get("channel_axis", None)
        if channel_axis is None:
            return func(*args, **kwargs)
        if np.isscalar(channel_axis):
            channel_axis = (channel_axis,)
        if len(channel_axis) > 1:
            raise ValueError("only a single channel axis is currently supported")
        if channel_axis == (-1,) or channel_axis == -1:
            return func(*args, **kwargs)
        new_args = []
        for pos, arg in enumerate(args):
            if pos == 0:
                new_args.append(_xp_of(arg).moveaxis(arg, channel_axis[0], -1))
            else:
                new_args.append(arg)
        kwargs["channel_axis"] = -1
        out = func(*tuple(new_args), **kwargs)
        out = _xp_of(out).moveaxis(out, -1, channel_axis[0])
        return out

    return fixed_func


# ---- Cython argument coercion (Py_ssize_t, float64_t, fused ndarray) -------
def _cy_ssize(x):
    v = operator.index(x)
    if not (-(1 << 63) <= v < (1 << 63)):
        raise OverflowError("Python int too large to convert to C ssize_t")
    return int(v)


def _cy_double(x):
    if isinstance(x, float):
        return float(x)
    t = type(x)
    if hasattr(t, "__float__"):
        r = t.__float__(x)
        if not isinstance(r, float):
            raise TypeError(f"{t.__name__}.__float__ returned non-float (type {type(r).__name__})")
        return float(r)
    if hasattr(t, "__index__"):
        return float(operator.index(x))
    raise TypeError(f"must be real number, not {t.__name__}")


def _cy_dispatch(image):
    """Fused-type dispatch on ``cnp.ndarray[np_floats, ...]``."""
    if not (isinstance(image, np.ndarray) or _is_cupy(image)):
        raise TypeError("No matching signature found")
    dt = image.dtype
    if dt.kind != "f" or dt.itemsize not in (4, 8):
        raise TypeError("No matching signature found")


def _cy_buffer(image, ndim):
    """Buffer acquisition checks of ``cnp.ndarray[np_floats, ndim=n]``."""
    dt = image.dtype
    if not dt.isnative:
        raise ValueError("Big-endian buffer not supported on little-endian compiler")
    if dt.type not in (np.float32, np.float64):
        exp = "float32_t" if dt.itemsize == 4 else "float64_t"
        raise ValueError(f"Buffer dtype mismatch, expected '{exp}' but got 'long double'")
    if image.ndim != ndim:
        raise ValueError(f"Buffer has wrong number of dimensions (expected {ndim}, got {image.ndim})")
    return np.float32 if dt.type == np.float32 else np.float64


def _cdiv(a, b):
    """C integer division (truncation toward zero), as compiled with cdivision=True."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def _pad_index_maps(shape, widths):
    """Index maps reproducing ``np.pad(image, widths, mode='reflect')`` exactly
    (including its exceptions); np.pad only copies, so gathering through these
    maps is bitwise identical."""
    if any(n == 0 for n in shape) or any(w0 < 0 or w1 < 0 for w0, w1 in widths):
        np.pad(np.empty(shape, dtype=np.uint8), widths, mode="reflect")   # raises like skimage
    maps = []
    for n, (w0, w1) in zip(shape, widths):
        maps.append(np.pad(np.arange(n, dtype=np.int64), (w0, w1), mode="reflect").astype(np.int32))
    return maps


# ---------------------------------------------------------------------------
#                       CUDA source and compilation cache
# ---------------------------------------------------------------------------
_CUDA_SOURCE = r"""// ============================================================================
//  nlm_cuda kernels.  Every arithmetic operation that influences a result bit
//  is written with an explicit round-to-nearest intrinsic (no FMA contraction
//  is possible even if --fmad=false were dropped), in the exact order used by
//  scikit-image 0.26 (_nl_means_denoising.pyx), so results are bitwise
//  identical to the x86-64 SSE2 build of scikit-image.
//
//  Kernel family is selected at compile time with NLM_KIND_*:
//     NLM_KIND_INT      wavefront integral image (fast mode), dataflow-scheduled
//     NLM_KIND_AUX      pad gather, distance->weight map, ordered accumulation,
//                       archive copy, finalize (fast mode)
//     NLM_KIND_SLOW2D   classic NLM, 2-D (+channels)
//     NLM_KIND_SLOW3D   classic NLM, 3-D
// ============================================================================
#ifndef NLM_EMU
#define NLM_DEV static __device__ __forceinline__
#define NLM_GLOBAL extern "C" __global__
#define NLM_LDG(p) __ldg(p)
#define NLM_LDCG(p) __ldcg(p)
#define NLM_EXTERN_SHARED(T, name) extern __shared__ T name[]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
#define NLM_SPIN_PAUSE() __nanosleep(32)
#else
#define NLM_SPIN_PAUSE() do { } while (0)
#endif
#endif

typedef long long nlm_i64;
typedef unsigned long long nlm_u64;

// Padded-image storage type of the fast mode: float when the input is float32
// (every value is exactly representable, the float->double conversion is
// exact), halving the image traffic; double otherwise.
#if defined(NLM_PF32) && NLM_PF32
typedef float nlm_pt;
#else
typedef double nlm_pt;
#endif
// float <-> double conversions done bitwise on the integer pipes.  Exact for
// every input (normal, subnormal, zero, Inf; NaN quieted like x86), and immune
// to any flush-to-zero compiler mode; also keeps the conversion off the FP64
// pipe, the bottleneck on most GPUs.
NLM_DEV double nlm_f2d(float f) {
    const unsigned u = __float_as_uint(f);
    const unsigned m = u & 0x7FFFFFFFu;
    const nlm_u64 sgn = (nlm_u64)(u & 0x80000000u) << 32;
    nlm_u64 r;
    if (m - 0x00800000u < 0x7F000000u) {                 // normal: 1 <= exponent <= 254
        r = sgn | (((nlm_u64)m + (896ull << 23)) << 29);
    } else if (m == 0u) {                                 // +-0
        r = sgn;
    } else if (m < 0x00800000u) {                         // subnormal: m * 2^-149
        const int p = 31 - __clz((int)m);                 // leading bit, 0..22
        r = sgn | ((nlm_u64)(p + 874) << 52) | (((nlm_u64)m << (52 - p)) & 0xFFFFFFFFFFFFFull);
    } else if (m == 0x7F800000u) {                        // +-Inf
        r = sgn | 0x7FF0000000000000ull;
    } else {                                              // NaN (quieted, payload kept)
        r = sgn | 0x7FF8000000000000ull | ((nlm_u64)(m & 0x7FFFFFu) << 29);
    }
    return __longlong_as_double((long long)r);
}
// double -> float, round to nearest even (x86 cvtsd2ss, no FTZ/DAZ)
NLM_DEV float nlm_d2f(double x) {
    const nlm_u64 b = (nlm_u64)__double_as_longlong(x);
    const unsigned sgn = (unsigned)(b >> 32) & 0x80000000u;
    const int e = (int)((b >> 52) & 0x7FF);
    const nlm_u64 m = b & 0xFFFFFFFFFFFFFull;
    unsigned r;
    if (e == 0x7FF) {
        r = (m == 0) ? (sgn | 0x7F800000u) : (sgn | 0x7FC00000u | (unsigned)(m >> 29));
    } else if (e == 0) {
        r = sgn;                                          // |x| < 2^-1022 -> +-0
    } else {
        const nlm_u64 mant = m | (1ull << 52);
        int fe = e - 1023 + 127;
        if (fe >= 1) {
            nlm_u64 q = mant >> 29;
            const nlm_u64 rem = mant & ((1ull << 29) - 1), half = 1ull << 28;
            if (rem > half || (rem == half && (q & 1))) ++q;
            if (q == (1ull << 24)) { q >>= 1; ++fe; }
            r = (fe >= 0xFF) ? (sgn | 0x7F800000u) : (sgn | ((unsigned)fe << 23) | ((unsigned)q & 0x7FFFFFu));
        } else {
            const int sh = 926 - e;                       // >= 30
            if (sh >= 54) {
                r = sgn;
            } else {
                nlm_u64 q = mant >> sh;
                const nlm_u64 rem = mant & ((1ull << sh) - 1), half = 1ull << (sh - 1);
                if (rem > half || (rem == half && (q & 1))) ++q;
                r = sgn | (unsigned)q;                    // q == 2^23 is the smallest normal
            }
        }
    }
    return __uint_as_float(r);
}
NLM_DEV double nlm_f2d(double f) { return f; }
NLM_DEV float nlm_to_real(double v, float*) { return nlm_d2f(v); }
NLM_DEV double nlm_to_real(double v, double*) { return v; }
NLM_DEV void nlm_ld4(const float* p, double& a, double& b, double& c, double& d) {
    const float4 x = NLM_LDG((const float4*)p);
    a = nlm_f2d(x.x); b = nlm_f2d(x.y); c = nlm_f2d(x.z); d = nlm_f2d(x.w);
}
NLM_DEV void nlm_ldraw4(const float* p, float* d) {
    const float4 x = NLM_LDG((const float4*)p);
    d[0] = x.x; d[1] = x.y; d[2] = x.z; d[3] = x.w;
}
NLM_DEV void nlm_ldraw4(const double* p, double* d) {
    const double2 x = NLM_LDG((const double2*)p);
    const double2 y = NLM_LDG((const double2*)(p + 2));
    d[0] = x.x; d[1] = x.y; d[2] = y.x; d[3] = y.y;
}
NLM_DEV void nlm_ld4(const double* p, double& a, double& b, double& c, double& d) {
    const double2 x = NLM_LDG((const double2*)p);
    const double2 y = NLM_LDG((const double2*)(p + 2));
    a = x.x; b = x.y; c = y.x; d = y.y;
}

#define NLM_MIN(a, b) ((a) < (b) ? (a) : (b))
#define NLM_MAX(a, b) ((a) > (b) ? (a) : (b))

// ---- IEEE round-to-nearest arithmetic, never contracted -------------------
NLM_DEV double nlm_dadd(double a, double b) { return __dadd_rn(a, b); }
NLM_DEV double nlm_dsub(double a, double b) { return __dadd_rn(a, -b); }
NLM_DEV double nlm_dmul(double a, double b) { return __dmul_rn(a, b); }
NLM_DEV double nlm_ddiv(double a, double b) { return __ddiv_rn(a, b); }
// float32: CuPy appends -ftz=true to every compilation (after the caller's
// options), which turns __fadd_rn & co. into the .ftz variants that flush
// subnormal inputs and results to zero.  Inline PTX without .ftz is immune to
// any compiler flag and gives IEEE 754 results, like SSE2 without FTZ/DAZ.
#ifndef NLM_EMU
NLM_DEV float nlm_radd(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
NLM_DEV float nlm_rsub(float a, float b) { float r; asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
NLM_DEV float nlm_rmul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
NLM_DEV float nlm_rdiv(float a, float b) { float r; asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
NLM_DEV bool nlm_rgt(float a, float b) {
    unsigned r;
    asm("{\n\t.reg .pred p;\n\tsetp.gt.f32 p, %1, %2;\n\tselp.u32 %0, 1, 0, p;\n\t}" : "=r"(r) : "f"(a), "f"(b));
    return r != 0u;
}
NLM_DEV double nlm_cvt_f2d_hw(float a) { double r; asm("cvt.f64.f32 %0, %1;" : "=d"(r) : "f"(a)); return r; }
NLM_DEV float nlm_cvt_d2f_hw(double a) { float r; asm("cvt.rn.f32.f64 %0, %1;" : "=f"(r) : "d"(a)); return r; }
#else
NLM_DEV float nlm_radd(float a, float b) { return __fadd_rn(a, b); }
NLM_DEV float nlm_rsub(float a, float b) { return __fadd_rn(a, -b); }
NLM_DEV float nlm_rmul(float a, float b) { return __fmul_rn(a, b); }
NLM_DEV float nlm_rdiv(float a, float b) { return __fdiv_rn(a, b); }
NLM_DEV bool nlm_rgt(float a, float b) { return a > b; }
NLM_DEV double nlm_cvt_f2d_hw(float a) { return (double)a; }
NLM_DEV float nlm_cvt_d2f_hw(double a) { return (float)a; }
#endif
NLM_DEV double nlm_radd(double a, double b) { return __dadd_rn(a, b); }
NLM_DEV double nlm_rsub(double a, double b) { return __dadd_rn(a, -b); }
NLM_DEV double nlm_rmul(double a, double b) { return __dmul_rn(a, b); }
NLM_DEV double nlm_rdiv(double a, double b) { return __ddiv_rn(a, b); }
NLM_DEV bool nlm_rgt(double a, double b) { return a > b; }

// ---- skimage _fast_exp, with x86 cvttsd2si semantics -----------------------
#define NLM_EXP_A_BITS 0x41371547652B82FELL   /* 1512775.3951951856938 */
#define NLM_EXP_BC 1072632447u

// (int32_t)y on x86-64 (cvttsd2si): NaN / out of range -> 0x80000000
NLM_DEV int nlm_cvtt_x86(double y) {
    if (!(y > -2147483649.0 && y < 2147483648.0)) return (-2147483647 - 1);
    return (int)y;
}
NLM_DEV double nlm_exp_a() { return __longlong_as_double(NLM_EXP_A_BITS); }
NLM_DEV unsigned nlm_fast_exp_hi(double y) {     // high word of _fast_exp(y)
    return (unsigned)nlm_cvtt_x86(nlm_dmul(nlm_exp_a(), y)) + NLM_EXP_BC;
}
NLM_DEV double nlm_fast_exp_x86(double y) { return __hiloint2double((int)nlm_fast_exp_hi(y), 0); }

// ============================================================================
//                                FAST MODE
// ============================================================================
// Per-shift parameter record (int32), shared by all fast-mode kernels.
#define NLM_PRM_T0 0      /* shift along line slot 0 (time)  */
#define NLM_PRM_T1 1      /* shift along line slot 1 (plane) */
#define NLM_PRM_T2 2      /* shift along line slot 2 (row)   */
#define NLM_PRM_TC 3      /* shift along columns (>= 0)      */
#define NLM_PRM_LO0 4
#define NLM_PRM_LO1 5
#define NLM_PRM_LO2 6
#define NLM_PRM_HI0 7
#define NLM_PRM_HI1 8
#define NLM_PRM_HI2 9
#define NLM_PRM_CE 10     /* integral columns [1, CE)            */
#define NLM_PRM_NB 11     /* number of 4-column blocks           */
#define NLM_PRM_NT0 12    /* tiles along each line slot          */
#define NLM_PRM_NT1 13
#define NLM_PRM_NT2 14
#define NLM_PRM_STEPS 15  /* wavefront steps for one tile        */
#define NLM_PRM_ARCH 16   /* 3-D: row face comes from archive    */
#define NLM_PRM_AMIN 17   /* 3-D: first plane valid in archive   */
#define NLM_PRM_HALVE 18  /* alpha == 0.5 (t_col == 0)           */
#define NLM_PRM_ORDER 19  /* +1 target first, -1 ref first, 0 null shift */
#define NLM_NPRM 20

#define NLM_MR 1   /* mask bit: line slot 2 (row)   */
#define NLM_MP 2   /* mask bit: line slot 1 (plane) */
#define NLM_MT 4   /* mask bit: line slot 0 (time)  */

#if defined(NLM_KIND_INT)
// ---------------------------------------------------------------------------
// Integral image of (padded - shifted)^2 for G shifts at once, one buffer per
// shift.  Recurrence is evaluated in exactly skimage's order.  Each CTA owns a
// tile of T0 x T1 x T2 "lines" (a line = all columns of one (time,plane,row)).
// Thread = line; lines advance one 4-column block per step, skewed by their
// local coordinate sum so in-tile neighbours are always one step ahead.
// Cross-tile neighbours are read from global memory after waiting on the
// producer tile's published step counter.  Tiles are handed out by an atomic
// ticket in diagonal order, so every producer holds an earlier ticket than its
// consumers and is already resident: deadlock-free at any occupancy.
// ---------------------------------------------------------------------------
#define NLM_NT (NLM_T0 * NLM_T1 * NLM_T2)
#define NLM_NL (NLM_NDIM - 1)
#define NLM_NMASK ((1 << NLM_NL) - 1)
#ifndef NLM_S
#define NLM_S 1
#endif
// NLM_PREF: neighbour blocks of producer tiles (global memory) are loaded one
//   wavefront step ahead, taking the L2 latency off each step's critical path.
// NLM_MINB: minimum resident blocks per SM requested from the register allocator.
// NLM_ABL:  diagnostics only (results are wrong): 1 = no global neighbour loads,
//   2 = no inter-tile waits / barriers / publication, 4 = no integral stores,
//   8 = no padded-image loads.
#ifndef NLM_PREF
#define NLM_PREF 0
#endif
#ifndef NLM_MINB
#define NLM_MINB 1
#endif
#ifndef NLM_ABL
#define NLM_ABL 0
#endif
#if NLM_NATURAL
#undef NLM_PREF
#define NLM_PREF 0
#endif
// NLM_WB = W > 0: write-back staging.  Integral blocks stay in the shared ring
// for W steps and are then written by the whole CTA as contiguous runs (16
// consecutive doubles per line for W = 4) instead of one scattered 32-byte
// piece per thread and step.  Progress is published only after a write-back.
#ifndef NLM_WB
#define NLM_WB 0
#endif
#ifndef NLM_PERSIST
#define NLM_PERSIST 0
#endif
#if NLM_PERSIST
#define NLM_TILE_DONE continue
#else
#define NLM_TILE_DONE return
#endif
#if NLM_WB
#if NLM_WB < NLM_RING
#error "NLM_WB must be >= NLM_RING"
#endif
#if (NLM_PUB % NLM_WB) != 0
#error "NLM_PUB must be a multiple of NLM_WB"
#endif
#define NLM_RSLOTS NLM_WB
#define NLM_NTP (NLM_NT + 1)
#define NLM_RSS0 (NLM_S * 4 * NLM_NTP)
// slot stride = 4 (mod 16) doubles and row stride = 1 (mod 16): the write-back
// reads (step q, column j) pairs of one line from 16 distinct bank pairs
#define NLM_RSS (NLM_RSS0 + ((4 - NLM_RSS0 % 16 + 16) % 16))
#else
#define NLM_RSLOTS NLM_RING
#define NLM_NTP NLM_NT
#define NLM_RSS (NLM_S * 4 * NLM_NT)
#endif
// NLM_PST: staged padded-image loads (needs NLM_WB, one channel).  At the
// start of each W-step window the CTA loads, for every line, the W image
// blocks of the line and the W new blocks of the shifted line as contiguous
// runs into shared memory (after the ring); each step then reads its blocks
// from there instead of one scattered 16-byte piece per thread.
#ifndef NLM_PST
#define NLM_PST 0
#endif
#if NLM_PST && (!NLM_WB || NLM_NCH != 1)
#error "NLM_PST needs NLM_WB and a single channel"
#endif
#define NLM_RIDX(slot, s, j, L) ((size_t)(slot) * NLM_RSS + (size_t)((s) * 4 + (j)) * NLM_NTP + (L))
// window of padded-image values of the shifted line: offsets tcm0 + s + j for
// s < S, j < 4 must be addressable -> (S + 6) values, rounded up to chunks of 4
#define NLM_NCHUNK ((NLM_S + 6 + 3) / 4)
#define NLM_NWIN (4 * NLM_NCHUNK)
#if NLM_NL == 1
#define NLM_FOR_MASKS(X) X(NLM_MR)
#elif NLM_NL == 2
#define NLM_FOR_MASKS(X) X(NLM_MR) X(NLM_MP) X(NLM_MP | NLM_MR)
#else
#define NLM_FOR_MASKS(X) X(NLM_MR) X(NLM_MP) X(NLM_MP | NLM_MR) X(NLM_MT) X(NLM_MT | NLM_MR) \
    X(NLM_MT | NLM_MP) X(NLM_MT | NLM_MP | NLM_MR)
#endif

// Neighbour block (4 columns) of shift s in direction mask M: from the shared
// ring when the neighbour line is in this tile (it ran one or more steps
// earlier), else from global memory (producer tile, zero face or 3-D archive).
template <int M>
NLM_DEV void nlm_fetch_nb(double (&v)[4], const double* __restrict__ ring, int t, int tid, int s,
                      int l0, int l1, int l2, int u0, int u1, int u2,
                      const int* __restrict__ sp, const double* B, int k,
                      const double* __restrict__ arch, int E1, int E2, int CS)
{
    const bool in_tile = (!(M & NLM_MT) || l0 > 0) && (!(M & NLM_MP) || l1 > 0) && (!(M & NLM_MR) || l2 > 0);
    if (in_tile) {
        const int pc = ((M & NLM_MT) ? 1 : 0) + ((M & NLM_MP) ? 1 : 0) + ((M & NLM_MR) ? 1 : 0);
        const int off = ((M & NLM_MT) ? NLM_T1 * NLM_T2 : 0) + ((M & NLM_MP) ? NLM_T2 : 0) + ((M & NLM_MR) ? 1 : 0);
        const double* r = ring + NLM_RIDX((t - pc) % NLM_RSLOTS, s, 0, tid - off);
        v[0] = r[0]; v[1] = r[NLM_NTP]; v[2] = r[2 * NLM_NTP]; v[3] = r[3 * NLM_NTP];
        return;
    }
#if NLM_ABL & 1
    v[0] = 0.0; v[1] = 0.0; v[2] = 0.0; v[3] = 0.0;
    return;
#endif
    const int q0 = u0 - ((M & NLM_MT) ? 1 : 0);
    const int q1 = u1 - ((M & NLM_MP) ? 1 : 0);
    const int q2 = u2 - ((M & NLM_MR) ? 1 : 0);
    const bool face0 = (M & NLM_MT) && q0 < sp[NLM_PRM_LO0];
    const bool face1 = (M & NLM_MP) && q1 < sp[NLM_PRM_LO1];
    const bool face2 = (M & NLM_MR) && q2 < sp[NLM_PRM_LO2];
    const double* src = B + (((nlm_i64)q0 * E1 + q1) * E2 + q2) * CS + 4 * (nlm_i64)k;
#if !NLM_NATURAL
    if (face0 || face1 || face2) {
#if NLM_NDIM == 3
        // plane face is always zero; row face is either zero or the archived
        // rows of shift (tp-1, d, min(d, ncol-1-c)) -- see the module notes.
        // (identical for every shift of a group: they differ only in t_col)
        if (!face1 && sp[NLM_PRM_ARCH] && q1 >= sp[NLM_PRM_AMIN]) {
            const double* a = arch + (((nlm_i64)(q2 - 1) * E1 + q1) * CS) + 4 * (nlm_i64)k;
            const double2 x = NLM_LDG((const double2*)a);
            const double2 y = NLM_LDG((const double2*)(a + 2));
            v[0] = x.x; v[1] = x.y; v[2] = y.x; v[3] = y.y;
            return;
        }
#endif
        v[0] = 0.0; v[1] = 0.0; v[2] = 0.0; v[3] = 0.0;
        return;
    }
#else
    (void)face0; (void)face1; (void)face2; (void)arch;
#endif
    // in-region producer tile (or, in natural mode, the buffer's stale face)
    const double2 x = NLM_LDCG((const double2*)src);
    const double2 y = NLM_LDCG((const double2*)(src + 2));
    v[0] = x.x; v[1] = x.y; v[2] = y.x; v[3] = y.y;
}

template <int M>
NLM_DEV bool nlm_in_tile(int l0, int l1, int l2) {
    return (!(M & NLM_MT) || l0 > 0) && (!(M & NLM_MP) || l1 > 0) && (!(M & NLM_MR) || l2 > 0);
}
template <int M>
NLM_DEV void nlm_ring_nb(double (&v)[4], const double* __restrict__ ring, int t, int tid, int s) {
    const int pc = ((M & NLM_MT) ? 1 : 0) + ((M & NLM_MP) ? 1 : 0) + ((M & NLM_MR) ? 1 : 0);
    const int off = ((M & NLM_MT) ? NLM_T1 * NLM_T2 : 0) + ((M & NLM_MP) ? NLM_T2 : 0) + ((M & NLM_MR) ? 1 : 0);
    const double* r = ring + NLM_RIDX((t - pc) % NLM_RSLOTS, s, 0, tid - off);
    v[0] = r[0]; v[1] = r[NLM_NTP]; v[2] = r[2 * NLM_NTP]; v[3] = r[3 * NLM_NTP];
}
// Global source of the neighbour blocks of direction M for a line that is on
// the tile face (same decisions as nlm_fetch_nb, without the block index):
// returns the block-0 address and the per-shift stride; null = zero face.
template <int M>
NLM_DEV const double* nlm_src_nb(long long& str, int u0, int u1, int u2,
                                 const int* __restrict__ sp, const double* B0, long long bstride,
                                 const double* __restrict__ arch, int E1, int E2, int CS)
{
    str = bstride;
#if NLM_ABL & 1
    return (const double*)0;
#endif
    const int q0 = u0 - ((M & NLM_MT) ? 1 : 0);
    const int q1 = u1 - ((M & NLM_MP) ? 1 : 0);
    const int q2 = u2 - ((M & NLM_MR) ? 1 : 0);
    const bool face0 = (M & NLM_MT) && q0 < sp[NLM_PRM_LO0];
    const bool face1 = (M & NLM_MP) && q1 < sp[NLM_PRM_LO1];
    const bool face2 = (M & NLM_MR) && q2 < sp[NLM_PRM_LO2];
    if (face0 || face1 || face2) {
#if NLM_NDIM == 3
        if (!face1 && sp[NLM_PRM_ARCH] && q1 >= sp[NLM_PRM_AMIN]) {
            str = 0;
            return arch + (((nlm_i64)(q2 - 1) * E1 + q1) * CS);
        }
#endif
        return (const double*)0;
    }
    return B0 + (((nlm_i64)q0 * E1 + q1) * E2 + q2) * CS;
}

// ---------------------------------------------------------------------------
// One CTA = one tile of lines x one GROUP of up to NLM_S shifts that differ
// only in t_col (consecutive in skimage's order).  They share every line,
// the padded-image loads, the wavefront schedule and all synchronisation;
// their recurrences are independent and interleave (instruction-level
// parallelism).  Each shift still runs exactly skimage's operation sequence.
// grp[2*g] = first shift of group g (absolute index), grp[2*g+1] = count.
// ---------------------------------------------------------------------------
NLM_GLOBAL void __launch_bounds__(NLM_NT, NLM_MINB)
nlm_int(const nlm_pt* __restrict__ P, double* __restrict__ buf, long long bstride,
        const int* __restrict__ prm, int g0, int G, const int* __restrict__ grp,
        const int* __restrict__ tiles, const int* __restrict__ cum,
        const int* __restrict__ dcnt, const int* __restrict__ doff, int ndiag,
        int* flags, int nflag, int gn1, int gn2, int* ctrl,
        const double* __restrict__ arch,
        int E1, int E2, int CS, int CSP, double nvar)
{
    NLM_EXTERN_SHARED(double, ring);
    __shared__ int s_ticket;
    const int tid = (int)threadIdx.x;
#if NLM_PERSIST
    // persistent CTAs: a capped grid takes tiles until the batch is exhausted,
    // leaving the rest of each SM to the other stream's kernels.  A CTA takes
    // a ticket only while running and waits only on earlier tickets, so the
    // dataflow schedule stays deadlock-free whatever else occupies the GPU.
    const int nticket = G * cum[ndiag];
    for (;;) {
    if (tid == 0) s_ticket = atomicAdd(ctrl, 1);
    __syncthreads();
    const int ticket = s_ticket;
    __syncthreads();                      // every thread has the ticket before it is replaced
    if (ticket >= nticket) break;         // uniform
#else
    if (tid == 0) s_ticket = atomicAdd(ctrl, 1);
    __syncthreads();
    const int ticket = s_ticket;
#endif

    int dl = 0, dh = ndiag;
    while (dh - dl > 1) {
        const int mid = (dl + dh) >> 1;
        if (G * cum[mid] <= ticket) dl = mid; else dh = mid;
    }
    const int cnt = dcnt[dl];
    const int idx = ticket - G * cum[dl];
    const int g = idx / cnt;
    const int* tl = tiles + 3 * (doff[dl] + (idx - g * cnt));
    const int a0 = tl[0], a1 = tl[1], a2 = tl[2];
    const int gfirst = grp[2 * g], gcount = grp[2 * g + 1];
    const int* sp = prm + (nlm_i64)gfirst * NLM_NPRM;      // first shift: smallest t_col
    if (a0 >= sp[NLM_PRM_NT0] || a1 >= sp[NLM_PRM_NT1] || a2 >= sp[NLM_PRM_NT2]) NLM_TILE_DONE;  // uniform

    const int l2 = tid % NLM_T2;
    const int l1 = (tid / NLM_T2) % NLM_T1;
    const int l0 = tid / (NLM_T2 * NLM_T1);
    const int skew = l0 + l1 + l2;
    const int u0 = sp[NLM_PRM_LO0] + a0 * NLM_T0 + l0;
    const int u1 = sp[NLM_PRM_LO1] + a1 * NLM_T1 + l1;
    const int u2 = sp[NLM_PRM_LO2] + a2 * NLM_T2 + l2;
    const bool vline = (u0 < sp[NLM_PRM_HI0]) && (u1 < sp[NLM_PRM_HI1]) && (u2 < sp[NLM_PRM_HI2]);
#if NLM_WB
    const int base0 = sp[NLM_PRM_LO0] + a0 * NLM_T0, base1 = sp[NLM_PRM_LO1] + a1 * NLM_T1;
    const int base2 = sp[NLM_PRM_LO2] + a2 * NLM_T2;
    const int hi0 = sp[NLM_PRM_HI0], hi1 = sp[NLM_PRM_HI1], hi2 = sp[NLM_PRM_HI2];
#endif
    const int ce0 = sp[NLM_PRM_CE], NB = sp[NLM_PRM_NB], total = sp[NLM_PRM_STEPS];
    const int tc0 = sp[NLM_PRM_TC];
    const int tcm = tc0 & 3;
    double* B0 = buf + (nlm_i64)(gfirst - g0) * bstride;
    int* myflags = flags + (nlm_i64)g * nflag;
    const int mylin = (a0 * gn1 + a1) * gn2 + a2;

    const nlm_i64 lineA = ((nlm_i64)u0 * E1 + u1) * E2 + u2;
    const nlm_i64 lineB = ((nlm_i64)(u0 + sp[NLM_PRM_T0]) * E1 + (u1 + sp[NLM_PRM_T1])) * E2 + (u2 + sp[NLM_PRM_T2]);
    const nlm_i64 outoff = lineA * CS;
#if NLM_NCH == 1
    const nlm_pt* pa = P + lineA * CSP;
    const nlm_pt* pbw = P + lineB * CSP + (tc0 - tcm);
    double bw[NLM_NWIN];
#pragma unroll
    for (int i = 0; i < NLM_NWIN; ++i) bw[i] = 0.0;
#else
    const nlm_pt* pa = P + lineA * CSP * NLM_NCH;
    const nlm_pt* pb = P + (lineB * CSP + tc0) * NLM_NCH;
#endif
    double nb[NLM_S][NLM_NMASK][4];
    double pv[NLM_S][NLM_NMASK];
    double own[NLM_S];
#pragma unroll
    for (int s = 0; s < NLM_S; ++s) {
        own[s] = 0.0;
#pragma unroll
        for (int m = 0; m < NLM_NMASK; ++m) pv[s][m] = 0.0;
    }
    // Producer tiles must have completed `need` steps before this tile runs
    // steps [t0, t0 + PUB).  Only thread 0 polls; it remembers what it saw, so
    // a producer that is far ahead is not polled again.  The acquire fence is
    // issued only after an actual poll; the following __syncthreads()
    // publishes the acquired data to the rest of the block.
    int seen[NLM_NMASK];
#pragma unroll
    for (int m = 0; m < NLM_NMASK; ++m) seen[m] = 0;
#define NLM_WAIT_FOR(t0)                                                                       \
    {                                                                                          \
        bool polled = false;                                                                   \
        _Pragma("unroll") for (int M = 1; M <= NLM_NMASK; ++M) {                                   \
            if (((M & NLM_MT) && a0 == 0) || ((M & NLM_MP) && a1 == 0) || ((M & NLM_MR) && a2 == 0)) continue; \
            int need = (t0) + NLM_PUB + NLM_PREF + ((M & NLM_MT) ? NLM_T0 - 1 : 0) + ((M & NLM_MP) ? NLM_T1 - 1 : 0) \
                       + ((M & NLM_MR) ? NLM_T2 - 1 : 0);                                          \
            if (need > total) need = total;                                                    \
            if (seen[M - 1] >= need) continue;                                                 \
            const int pl = ((a0 - ((M & NLM_MT) ? 1 : 0)) * gn1 + (a1 - ((M & NLM_MP) ? 1 : 0))) * gn2 \
                           + (a2 - ((M & NLM_MR) ? 1 : 0));                                        \
            volatile int* f = myflags + pl;                                                    \
            int v = *f;                                                                        \
            while (v < need) { NLM_SPIN_PAUSE(); v = *f; }                                     \
            seen[M - 1] = v;                                                                   \
            polled = true;                                                                     \
        }                                                                                      \
        if (polled) __threadfence();                                                           \
    }
#if NLM_PREF
    const double* gsrc[NLM_NMASK];
    long long gstr[NLM_NMASK];
#define NLM_SRC(M) gsrc[(M) - 1] = nlm_src_nb<M>(gstr[(M) - 1], u0, u1, u2, sp, B0, bstride, arch, E1, E2, CS);
    NLM_FOR_MASKS(NLM_SRC)
#undef NLM_SRC
    double pf[NLM_S][NLM_NMASK][4];
    auto prefetch = [&](int kn) {
#pragma unroll
        for (int s = 0; s < NLM_S; ++s) {
            if (NLM_S > 1 && s >= gcount) break;
#pragma unroll
            for (int m = 0; m < NLM_NMASK; ++m) {
                const int M = m + 1;
                const bool it = (!(M & NLM_MT) || l0 > 0) && (!(M & NLM_MP) || l1 > 0) && (!(M & NLM_MR) || l2 > 0);
                if (!it && gsrc[m]) {
                    const double* a = gsrc[m] + s * gstr[m] + 4 * (nlm_i64)kn;
                    const double2 x = NLM_LDCG((const double2*)a);
                    const double2 y = NLM_LDCG((const double2*)(a + 2));
                    pf[s][m][0] = x.x; pf[s][m][1] = x.y; pf[s][m][2] = y.x; pf[s][m][3] = y.y;
                } else {
                    pf[s][m][0] = 0.0; pf[s][m][1] = 0.0; pf[s][m][2] = 0.0; pf[s][m][3] = 0.0;
                }
            }
        }
    };
#endif
#if !(NLM_ABL & 2)
    if (tid == 0) NLM_WAIT_FOR(0);
    __syncthreads();
#endif
#if NLM_PREF
    if (vline && skew == 0 && NB > 0) prefetch(0);
#endif

    for (int t = 0; t < total; ++t) {
        const int k = t - skew;
#if NLM_PREF
        double cur[NLM_S][NLM_NMASK][4];
#pragma unroll
        for (int s = 0; s < NLM_S; ++s)
#pragma unroll
            for (int m = 0; m < NLM_NMASK; ++m)
#pragma unroll
                for (int j = 0; j < 4; ++j) cur[s][m][j] = pf[s][m][j];
        if (vline && k + 1 >= 0 && k + 1 < NB) prefetch(k + 1);
#endif
#if NLM_PST
        nlm_pt* const stg = (nlm_pt*)(ring + (size_t)NLM_RSLOTS * NLM_RSS);
        if ((t % NLM_WB) == 0) {
            // part 0: image blocks kk of line L; part 1: shifted-line blocks kk + NCHUNK - 1
            for (int e = tid; e < NLM_NT * 2 * NLM_WB; e += NLM_NT) {
                const int L = e / (2 * NLM_WB);
                const int r = e - L * (2 * NLM_WB);
                const int part = r / NLM_WB, j = r - part * NLM_WB;
                const int m2 = L % NLM_T2, m1 = (L / NLM_T2) % NLM_T1, m0 = L / (NLM_T2 * NLM_T1);
                const int kk = t + j - (m0 + m1 + m2);
                const int w0 = base0 + m0, w1 = base1 + m1, w2 = base2 + m2;
                if (w0 < hi0 && w1 < hi1 && w2 < hi2 && kk >= part && kk < NB) {
                    nlm_pt* dst = stg + ((size_t)(part * NLM_WB + j) * (NLM_NT + 1) + L) * 4;
                    if (part == 0) {
                        const nlm_i64 la = ((nlm_i64)w0 * E1 + w1) * E2 + w2;
                        nlm_ldraw4(P + la * CSP + 4 * (nlm_i64)kk, dst);
                    } else {
                        const nlm_i64 lb = ((nlm_i64)(w0 + sp[NLM_PRM_T0]) * E1 + (w1 + sp[NLM_PRM_T1])) * E2
                                           + (w2 + sp[NLM_PRM_T2]);
                        nlm_ldraw4(P + lb * CSP + (tc0 - tcm) + 4 * (nlm_i64)(kk + NLM_NCHUNK - 1), dst);
                    }
                }
            }
            __syncthreads();
        }
#endif
        if (vline && k >= 0 && k < NB) {
            // ---- shared loads of the padded image (both lines) -----------
#if NLM_NCH == 1
            double a[4];
#if NLM_ABL & 8
            a[0] = nlm_dmul(0.25, (double)k); a[1] = nlm_dadd(a[0], 1.0);
            a[2] = nlm_dadd(a[0], 2.0); a[3] = nlm_dadd(a[0], 3.0);
#pragma unroll
            for (int i = 0; i < NLM_NWIN; ++i) bw[i] = nlm_dsub(a[i & 3], (double)i);
            (void)pa; (void)pbw;
#elif NLM_PST
            if (k == 0) {
                nlm_ld4(pa, a[0], a[1], a[2], a[3]);
#pragma unroll
                for (int q = 0; q < NLM_NCHUNK; ++q)
                    nlm_ld4(pbw + 4 * q, bw[4 * q], bw[4 * q + 1], bw[4 * q + 2], bw[4 * q + 3]);
            } else {
                const int q = t % NLM_WB;
                const nlm_pt* sa = stg + ((size_t)q * (NLM_NT + 1) + tid) * 4;
                const nlm_pt* sb = stg + ((size_t)(NLM_WB + q) * (NLM_NT + 1) + tid) * 4;
#pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = nlm_f2d(sa[i]);
#pragma unroll
                for (int i = 0; i < NLM_NWIN - 4; ++i) bw[i] = bw[i + 4];
#pragma unroll
                for (int i = 0; i < 4; ++i) bw[NLM_NWIN - 4 + i] = nlm_f2d(sb[i]);
            }
#else
            nlm_ld4(pa + 4 * (nlm_i64)k, a[0], a[1], a[2], a[3]);
            if (k == 0) {
#pragma unroll
                for (int q = 0; q < NLM_NCHUNK; ++q)
                    nlm_ld4(pbw + 4 * q, bw[4 * q], bw[4 * q + 1], bw[4 * q + 2], bw[4 * q + 3]);
            } else {
#pragma unroll
                for (int i = 0; i < NLM_NWIN - 4; ++i) bw[i] = bw[i + 4];
                const int q = NLM_NCHUNK - 1;
                nlm_ld4(pbw + 4 * (nlm_i64)(k + q), bw[4 * q], bw[4 * q + 1], bw[4 * q + 2], bw[4 * q + 3]);
            }
#endif  // NLM_ABL & 8
#endif
#pragma unroll
            for (int s = 0; s < NLM_S; ++s) {
                if (NLM_S > 1 && s >= gcount) break;        // uniform per block
                const int ce = ce0 - s;
                double* B = B0 + (nlm_i64)s * bstride;
                double (&nbs)[NLM_NMASK][4] = nb[s];
#if NLM_PREF
#define NLM_GET(M)                                                                    \
                if (nlm_in_tile<M>(l0, l1, l2)) nlm_ring_nb<M>(nbs[(M) - 1], ring, t, tid, s); \
                else { _Pragma("unroll") for (int j = 0; j < 4; ++j) nbs[(M) - 1][j] = cur[s][(M) - 1][j]; }
                NLM_FOR_MASKS(NLM_GET)
#undef NLM_GET
#else
                nlm_fetch_nb<NLM_MR>(nbs[NLM_MR - 1], ring, t, tid, s, l0, l1, l2, u0, u1, u2, sp, B, k, arch, E1, E2, CS);
#if NLM_NL >= 2
                nlm_fetch_nb<NLM_MP>(nbs[NLM_MP - 1], ring, t, tid, s, l0, l1, l2, u0, u1, u2, sp, B, k, arch, E1, E2, CS);
                nlm_fetch_nb<NLM_MP | NLM_MR>(nbs[(NLM_MP | NLM_MR) - 1], ring, t, tid, s, l0, l1, l2, u0, u1, u2, sp, B, k, arch, E1, E2, CS);
#endif
#if NLM_NL >= 3
                nlm_fetch_nb<NLM_MT>(nbs[NLM_MT - 1], ring, t, tid, s, l0, l1, l2, u0, u1, u2, sp, B, k, arch, E1, E2, CS);
                nlm_fetch_nb<NLM_MT | NLM_MR>(nbs[(NLM_MT | NLM_MR) - 1], ring, t, tid, s, l0, l1, l2, u0, u1, u2, sp, B, k, arch, E1, E2, CS);
                nlm_fetch_nb<NLM_MT | NLM_MP>(nbs[(NLM_MT | NLM_MP) - 1], ring, t, tid, s, l0, l1, l2, u0, u1, u2, sp, B, k, arch, E1, E2, CS);
                nlm_fetch_nb<NLM_MT | NLM_MP | NLM_MR>(nbs[(NLM_MT | NLM_MP | NLM_MR) - 1], ring, t, tid, s, l0, l1, l2, u0, u1, u2, sp, B, k, arch, E1, E2, CS);
#endif
#endif
                // ---- squared differences D for the 4 columns ------------
                double D[4];
#if NLM_NCH == 1
                {
                    double b0, b1, b2, b3;
                    // window offset tcm + s (compile-time after unrolling)
                    switch (tcm) {
                        case 0:  b0 = bw[s + 0]; b1 = bw[s + 1]; b2 = bw[s + 2]; b3 = bw[s + 3]; break;
                        case 1:  b0 = bw[s + 1]; b1 = bw[s + 2]; b2 = bw[s + 3]; b3 = bw[s + 4]; break;
                        case 2:  b0 = bw[s + 2]; b1 = bw[s + 3]; b2 = bw[s + 4]; b3 = bw[s + 5]; break;
                        default: b0 = bw[s + 3]; b1 = bw[s + 4]; b2 = bw[s + 5]; b3 = bw[s + 6]; break;
                    }
                    const double d0 = nlm_dsub(a[0], b0), d1 = nlm_dsub(a[1], b1);
                    const double d2 = nlm_dsub(a[2], b2), d3 = nlm_dsub(a[3], b3);
                    D[0] = nlm_dmul(d0, d0); D[1] = nlm_dmul(d1, d1); D[2] = nlm_dmul(d2, d2); D[3] = nlm_dmul(d3, d3);
                }
#else
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = 4 * k + j;
                    double acc = 0.0;
                    if (c >= 1 && c < ce) {
#pragma unroll
                        for (int ch = 0; ch < NLM_NCH; ++ch) {
                            const double tt = nlm_dsub(nlm_f2d(NLM_LDG(pa + (nlm_i64)c * NLM_NCH + ch)),
                                                   nlm_f2d(NLM_LDG(pb + (nlm_i64)(c + s) * NLM_NCH + ch)));
                            acc = (ch == 0) ? nlm_dmul(tt, tt) : nlm_dadd(acc, nlm_dmul(tt, tt));
                        }
                    }
                    D[j] = acc;
                }
#endif
#if NLM_VAR
#pragma unroll
                for (int j = 0; j < 4; ++j) D[j] = nlm_dsub(D[j], nvar);
#endif
                // ---- recurrence, exactly skimage's left-to-right order ----
                double vv[4];
                double ow = own[s];
#define NLM_NBC(m, j) nbs[(m) - 1][j]
#define NLM_NBP(m, j) ((j) == 0 ? pv[s][(m) - 1] : nbs[(m) - 1][(j) - 1])
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    double v;
                    const int c = 4 * k + j;
                    if (c == 0) {
                        v = 0.0;
                    } else {
#if NLM_NDIM == 2
                        v = nlm_dadd(D[j], NLM_NBC(NLM_MR, j));
                        v = nlm_dadd(v, ow);
                        v = nlm_dsub(v, NLM_NBP(NLM_MR, j));
#elif NLM_NDIM == 3
                        v = nlm_dadd(D[j], NLM_NBC(NLM_MP, j));
                        v = nlm_dadd(v, NLM_NBC(NLM_MR, j));
                        v = nlm_dadd(v, ow);
                        v = nlm_dadd(v, NLM_NBP(NLM_MP | NLM_MR, j));
                        v = nlm_dsub(v, NLM_NBC(NLM_MP | NLM_MR, j));
                        v = nlm_dsub(v, NLM_NBP(NLM_MR, j));
                        v = nlm_dsub(v, NLM_NBP(NLM_MP, j));
#else
                        v = nlm_dadd(D[j], NLM_NBC(NLM_MT, j));
                        v = nlm_dadd(v, NLM_NBC(NLM_MP, j));
                        v = nlm_dadd(v, NLM_NBC(NLM_MR, j));
                        v = nlm_dadd(v, ow);
                        v = nlm_dadd(v, NLM_NBP(NLM_MP | NLM_MR, j));
                        v = nlm_dadd(v, NLM_NBP(NLM_MT | NLM_MR, j));
                        v = nlm_dadd(v, NLM_NBP(NLM_MT | NLM_MP, j));
                        v = nlm_dadd(v, NLM_NBC(NLM_MT | NLM_MP | NLM_MR, j));
                        v = nlm_dsub(v, NLM_NBP(NLM_MR, j));
                        v = nlm_dsub(v, NLM_NBP(NLM_MP, j));
                        v = nlm_dsub(v, NLM_NBC(NLM_MP | NLM_MR, j));
                        v = nlm_dsub(v, NLM_NBP(NLM_MT, j));
                        v = nlm_dsub(v, NLM_NBC(NLM_MT | NLM_MR, j));
                        v = nlm_dsub(v, NLM_NBC(NLM_MT | NLM_MP, j));
                        v = nlm_dsub(v, NLM_NBP(NLM_MT | NLM_MP | NLM_MR, j));
#endif
                    }
                    vv[j] = v;
                    ow = v;
                }
#undef NLM_NBC
#undef NLM_NBP
                own[s] = ow;
                double* rw = ring + NLM_RIDX(t % NLM_RSLOTS, s, 0, tid);
                rw[0] = vv[0]; rw[NLM_NTP] = vv[1]; rw[2 * NLM_NTP] = vv[2]; rw[3 * NLM_NTP] = vv[3];
                double* Bout = B + outoff;
                if ((NLM_ABL & 4) != 0 || NLM_WB != 0) {
                } else if (4 * k + 3 < ce) {
                    double2* o = (double2*)(Bout + 4 * (nlm_i64)k);
                    o[0] = make_double2(vv[0], vv[1]);
                    o[1] = make_double2(vv[2], vv[3]);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (4 * k + j < ce) Bout[4 * (nlm_i64)k + j] = vv[j];
                }
#pragma unroll
                for (int m = 0; m < NLM_NMASK; ++m) pv[s][m] = nbs[m][3];
            }
        }
#if !(NLM_ABL & 2)
        if (tid == 0 && ((t + 1) % NLM_PUB) == 0 && t + 1 < total) NLM_WAIT_FOR(t + 1);
        __syncthreads();
#endif
#if NLM_WB && !(NLM_ABL & 4)
        // ---- write-back of the steps [tb, t] of every line of the tile ----
        if (((t + 1) % NLM_WB) == 0 || t + 1 == total) {
#if NLM_ABL & 2
            __syncthreads();
#endif
            const int tb = (t / NLM_WB) * NLM_WB;      // ring slot of step tb + q is q
            const int nq = t + 1 - tb;
#pragma unroll
            for (int s = 0; s < NLM_S; ++s) {
                if (NLM_S > 1 && s >= gcount) break;
                const int ce = ce0 - s;
                double* Bs = B0 + (nlm_i64)s * bstride;
#pragma unroll 4
                for (int e = tid; e < NLM_NT * NLM_WB * 4; e += NLM_NT) {
                    const int L = e / (NLM_WB * 4);
                    const int r = e - L * (NLM_WB * 4);
                    const int q = r >> 2, j = r & 3;
                    const int m2 = L % NLM_T2, m1 = (L / NLM_T2) % NLM_T1, m0 = L / (NLM_T2 * NLM_T1);
                    const int kk = tb + q - (m0 + m1 + m2);
                    const int c = 4 * kk + j;
                    const int w0 = base0 + m0, w1 = base1 + m1, w2 = base2 + m2;
                    if (q < nq && kk >= 0 && kk < NB && c < ce && w0 < hi0 && w1 < hi1 && w2 < hi2)
                        Bs[(((nlm_i64)w0 * E1 + w1) * E2 + w2) * CS + c] = ring[NLM_RIDX(q, s, j, L)];
                }
            }
            __syncthreads();
        }
#endif
#if !(NLM_ABL & 2)
        if (tid == 0 && (((t + 1) % NLM_PUB) == 0 || t + 1 == total)) {
            __threadfence();
            *((volatile int*)(myflags + mylin)) = t + 1;
        }
#else
        (void)mylin;
#endif
    }
#if NLM_PERSIST
    __syncthreads();                      // ring / staging buffers free for the next tile
    }
#endif
#undef NLM_WAIT_FOR
}
#endif  // NLM_KIND_INT

#if defined(NLM_KIND_AUX)
// ---------------------------------------------------------------------------
// Padded image gather: P[line][c][ch] = src[idx0[u0]][idx1[u1]][idx2[u2]][idxc[c]][ch]
// (index maps produced on the host by numpy.pad on arange -> exact np.pad).
// ---------------------------------------------------------------------------
#if NLM_PF32
NLM_DEV nlm_pt nlm_as_pt(float x) { return x; }
NLM_DEV nlm_pt nlm_as_pt(double x) { return nlm_d2f(x); }
#else
NLM_DEV nlm_pt nlm_as_pt(float x) { return nlm_f2d(x); }
NLM_DEV nlm_pt nlm_as_pt(double x) { return x; }
#endif
template <typename T>
NLM_DEV void nlm_pad_gather(const T* __restrict__ src, nlm_pt* __restrict__ P,
                        const int* __restrict__ ix0, const int* __restrict__ ix1,
                        const int* __restrict__ ix2, const int* __restrict__ ixc,
                        int E0, int E1, int E2, int C, int CSP,
                        int S1, int S2, int SC, int nch)
{
    const nlm_i64 total = (nlm_i64)E0 * E1 * E2 * C * nch;
    for (nlm_i64 i = (nlm_i64)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (nlm_i64)gridDim.x * blockDim.x) {
        nlm_i64 r = i;
        const int ch = (int)(r % nch); r /= nch;
        const int c = (int)(r % C); r /= C;
        const int u2 = (int)(r % E2); r /= E2;
        const int u1 = (int)(r % E1); r /= E1;
        const int u0 = (int)r;
        const nlm_i64 s = ((((nlm_i64)ix0[u0] * S1 + ix1[u1]) * S2 + ix2[u2]) * SC + ixc[c]) * nch + ch;
        const nlm_i64 dsti = ((((nlm_i64)u0 * E1 + u1) * E2 + u2) * CSP + c) * nch + ch;
        P[dsti] = nlm_as_pt(src[s]);
    }
}
NLM_GLOBAL void nlm_pad_f32(const float* __restrict__ src, nlm_pt* __restrict__ P,
                            const int* __restrict__ ix0, const int* __restrict__ ix1,
                            const int* __restrict__ ix2, const int* __restrict__ ixc,
                            int E0, int E1, int E2, int C, int CSP, int S1, int S2, int SC, int nch)
{ nlm_pad_gather<float>(src, P, ix0, ix1, ix2, ixc, E0, E1, E2, C, CSP, S1, S2, SC, nch); }
NLM_GLOBAL void nlm_pad_f64(const double* __restrict__ src, nlm_pt* __restrict__ P,
                            const int* __restrict__ ix0, const int* __restrict__ ix1,
                            const int* __restrict__ ix2, const int* __restrict__ ixc,
                            int E0, int E1, int E2, int C, int CSP, int S1, int S2, int SC, int nch)
{ nlm_pad_gather<double>(src, P, ix0, ix1, ix2, ixc, E0, E1, E2, C, CSP, S1, S2, SC, nch); }

// ---------------------------------------------------------------------------
// Archive copy (3-D): rows 1..d-1 of shift (tp, d, tc) for the columns whose
// last writer in skimage's single integral buffer is this shift.
// arch[(r-1)][p][c] = B[p][r][c]
// ---------------------------------------------------------------------------
NLM_GLOBAL void nlm_archive(const double* __restrict__ B, double* __restrict__ arch,
                            int nrows, int p_lo, int p_hi, int c_lo, int c_hi,
                            int E1, int E2, int CS)
{
    const int nc = c_hi - c_lo, np_ = p_hi - p_lo;
    const nlm_i64 total = (nlm_i64)nrows * np_ * nc;
    for (nlm_i64 i = (nlm_i64)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (nlm_i64)gridDim.x * blockDim.x) {
        const int c = c_lo + (int)(i % nc);
        const nlm_i64 r2 = i / nc;
        const int p = p_lo + (int)(r2 % np_);
        const int r = 1 + (int)(r2 / np_);
        arch[((nlm_i64)(r - 1) * E1 + p) * CS + c] = B[((nlm_i64)p * E2 + r) * CS + c];
    }
}

// ---------------------------------------------------------------------------
// Patch distance -> stored weight.  Returns 0 if skimage skips the pair
// (distance > 5), otherwise the high 32 bits of alpha*_fast_exp(-distance)
// (the low 32 bits of every such weight are zero).
//
// distance = max(sum, 0) / den  ;  skip if distance > 5 ;
// w = alpha * fast_exp(-distance)  (alpha = 0.5 when t_col == 0)
//
// Fast path: y0 = m * K with K = RN(EXP_A/den) approximates
// y = RN(EXP_A * RN(m/den)) to within 4.0004 ulp, so trunc(y0) == trunc(y) unless
// frac(y0) is within 64 ulp of an integer, and the cutoff decision is certain
// outside a 2^-46 relative band around 5*EXP_A.  Ambiguous cases (about 1e-7
// of all pairs) take the exact IEEE division path.  Bitwise identical either way.
// ---------------------------------------------------------------------------
NLM_DEV unsigned nlm_dist_to_hi(double dist, double den, double K, nlm_i64 tlo, nlm_i64 thi,
                            int fastok, int halve, int* err)
{
    // Cython max(distance, 0.0) == (0.0 > dist) ? 0.0 : dist, on the integer
    // pipes: negative non-zero, non-NaN values become +0.0; -0.0 and NaN pass.
    const nlm_i64 db = __double_as_longlong(dist);
    const nlm_i64 dabs = db & 0x7FFFFFFFFFFFFFFFLL;
    const bool neg = (db < 0) && dabs != 0 && dabs <= 0x7FF0000000000000LL;
    const double m = neg ? 0.0 : dist;
    const nlm_i64 mb = neg ? 0LL : db;
    const nlm_i64 mabs = mb & 0x7FFFFFFFFFFFFFFFLL;
    int k = 0;
    bool exact = (fastok == 0) || (mabs > 0x7FF0000000000000LL);   // NaN -> exact path
    if (!exact && mabs != 0) {
        const double y0 = nlm_dmul(m, K);
        const nlm_i64 yb = __double_as_longlong(y0);
        if (yb > thi) return 0u;                       // distance > 5 for certain
        if (yb >= tlo) {
            exact = true;
        } else {
            const int e = (int)((yb >> 52) & 0x7FF) - 1023;
            if (e < 0) {
                if (yb > 0x3FEFFFFF00000000LL) exact = true;   // y0 within 2^-20 of 1
                else k = 0;
            } else {
                const nlm_i64 mant = (yb & 0xFFFFFFFFFFFFFLL) | 0x10000000000000LL;
                const int sh = 52 - e;
                const nlm_i64 fmask = (1LL << sh) - 1;
                const nlm_i64 fr = mant & fmask;
                if (fr < 64 || fr > fmask - 64) exact = true;
                else k = -(int)(mant >> sh);
            }
        }
    }
    if (exact) {
        const double q = nlm_ddiv(m, den);
        if (q > 5.0) return 0u;
        k = nlm_cvtt_x86(nlm_dmul(nlm_exp_a(), -q));
    }
    unsigned hi = (unsigned)k + NLM_EXP_BC;
    if (hi == 0u) atomicExch(err, 1);
    if (halve) {
        const unsigned ex = (hi >> 20) & 0x7FFu;
        if (ex >= 2u && ex <= 0x7FEu) {
            hi -= (1u << 20);                                   // exact *0.5
        } else if (ex != 0x7FFu) {
            const double w = nlm_dmul(0.5, __hiloint2double((int)hi, 0));
            if (__double2loint(w) != 0 || __double2hiint(w) == 0) atomicExch(err, 1);
            hi = (unsigned)__double2hiint(w);
        }
    }
    return hi;
}

// Distance map for the union box crop U (crop - t) of every shift in a batch.
// Grid: x = columns (32 per block), y = lines (8 per block, grid-stride), z = shift.
// Corner addresses are the voxel address plus compile-free constant offsets.
NLM_GLOBAL void nlm_dist(const double* __restrict__ buf, long long bstride,
                         const int* __restrict__ prm, int g0,
                         unsigned* __restrict__ maps, long long mstride,
                         int E1, int E2, int CS,
                         int M1, int M2, int MCS,
                         int N0, int N1, int N2, int NC,
                         int pad, int d, int o,
                         double den, double K, long long tlo, long long thi, int fastok,
                         int* err)
{
    const int g = (int)blockIdx.z;
    const int* sp = prm + (nlm_i64)(g0 + g) * NLM_NPRM;
    const int t0 = sp[NLM_PRM_T0], t1 = sp[NLM_PRM_T1], t2 = sp[NLM_PRM_T2], tc = sp[NLM_PRM_TC];
    const int halve = sp[NLM_PRM_HALVE];
    const int s0 = (NLM_NDIM >= 4) ? N0 + abs(t0) : 1;
    const int s1 = (NLM_NDIM >= 3) ? N1 + abs(t1) : 1;
    const int s2 = N2 + abs(t2);
    const int sc = NC + tc;
    const int b0 = (NLM_NDIM >= 4) ? pad - NLM_MAX(0, t0) : 0;
    const int b1 = (NLM_NDIM >= 3) ? pad - NLM_MAX(0, t1) : 0;
    const int b2 = pad - NLM_MAX(0, t2);
    const int bc = pad - tc;
    const double* B = buf + (nlm_i64)g * bstride;
    unsigned* Mp = maps + (nlm_i64)g * mstride;
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= sc) return;
    const int y3 = bc + c;
    // corner offsets: +-o along each axis
    const nlm_i64 o3 = o;
    const nlm_i64 o2 = (nlm_i64)o * CS;
    const nlm_i64 o1 = (nlm_i64)o * E2 * CS;
    const nlm_i64 o0 = (nlm_i64)o * E1 * E2 * CS;
    const int nline = s0 * s1 * s2;
    for (int li = (int)(blockIdx.y * blockDim.y + threadIdx.y); li < nline;
         li += (int)(gridDim.y * blockDim.y)) {
        const int i2 = li % s2;
        const int r = li / s2;
        const int i1 = r % s1;
        const int i0 = r / s1;
        const int y0 = b0 + i0, y1 = b1 + i1, y2 = b2 + i2;
        const double* Bc = B + ((((nlm_i64)y0 * E1 + y1) * E2 + y2) * CS + y3);
#define NLM_IAT(a, b_, c_, dd) NLM_LDG(Bc + ((a) * o0 + (b_) * o1 + (c_) * o2 + (dd) * o3))
        double s;
#if NLM_NDIM == 2
        s = nlm_dadd(NLM_IAT(0, 0, +1, +1), NLM_IAT(0, 0, -1, -1));
        s = nlm_dsub(s, NLM_IAT(0, 0, -1, +1));
        s = nlm_dsub(s, NLM_IAT(0, 0, +1, -1));
#elif NLM_NDIM == 3
        s = nlm_dsub(NLM_IAT(0, +1, +1, +1), NLM_IAT(0, -1, -1, -1));
        s = nlm_dadd(s, NLM_IAT(0, -1, -1, +1));
        s = nlm_dadd(s, NLM_IAT(0, -1, +1, -1));
        s = nlm_dadd(s, NLM_IAT(0, +1, -1, -1));
        s = nlm_dsub(s, NLM_IAT(0, -1, +1, +1));
        s = nlm_dsub(s, NLM_IAT(0, +1, -1, +1));
        s = nlm_dsub(s, NLM_IAT(0, +1, +1, -1));
#else
        s = nlm_dsub(NLM_IAT(-1, -1, -1, -1), NLM_IAT(-1, -1, -1, +1));
        s = nlm_dsub(s, NLM_IAT(-1, -1, +1, -1));
        s = nlm_dadd(s, NLM_IAT(-1, -1, +1, +1));
        s = nlm_dsub(s, NLM_IAT(-1, +1, -1, -1));
        s = nlm_dadd(s, NLM_IAT(-1, +1, -1, +1));
        s = nlm_dadd(s, NLM_IAT(-1, +1, +1, -1));
        s = nlm_dsub(s, NLM_IAT(-1, +1, +1, +1));
        s = nlm_dsub(s, NLM_IAT(+1, -1, -1, -1));
        s = nlm_dadd(s, NLM_IAT(+1, -1, -1, +1));
        s = nlm_dadd(s, NLM_IAT(+1, -1, +1, -1));
        s = nlm_dsub(s, NLM_IAT(+1, -1, +1, +1));
        s = nlm_dadd(s, NLM_IAT(+1, +1, -1, -1));
        s = nlm_dsub(s, NLM_IAT(+1, +1, -1, +1));
        s = nlm_dsub(s, NLM_IAT(+1, +1, +1, -1));
        s = nlm_dadd(s, NLM_IAT(+1, +1, +1, +1));
#endif
#undef NLM_IAT
        const unsigned hi = nlm_dist_to_hi(s, den, K, tlo, thi, fastok, halve, err);
        const int m0 = (NLM_NDIM >= 4) ? y0 - (pad - d) : 0;
        const int m1 = (NLM_NDIM >= 3) ? y1 - (pad - d) : 0;
        const int m2 = y2 - (pad - d), mc = y3 - (pad - d);
        Mp[(((nlm_i64)m0 * M1 + m1) * M2 + m2) * MCS + mc] = hi;
    }
}

#if defined(NLM_O) && (NLM_NDIM == 2 || NLM_NDIM == 3) && NLM_O >= 1
// ---------------------------------------------------------------------------
// Distance maps, plane-sweep form (same arithmetic as nlm_dist, operand by
// operand).  The outer axis (planes in 3-D, rows in 2-D) is walked by each
// thread; the integral values at outer offset +o are kept in a register ring
// of depth 2o and reused as the -o operands 2o steps later, so every integral
// value is loaded once per thread instead of twice, in coalesced row runs.
// Grid: x = columns (32/block); y = (row tile, outer chunk) in 3-D, outer
// chunks (8/block) in 2-D; z = shift of the batch.
// ---------------------------------------------------------------------------
#define NLM_DD (2 * NLM_O)
NLM_GLOBAL void nlm_dist_sw(const double* __restrict__ buf, long long bstride,
                            const int* __restrict__ prm, int g0,
                            unsigned* __restrict__ maps, long long mstride,
                            int E1, int E2, int CS,
                            int M1, int M2, int MCS,
                            int N0, int N1, int N2, int NC,
                            int pad, int d, int o,
                            double den, double K, long long tlo, long long thi, int fastok,
                            int* err, int chunk)
{
    const int g = (int)blockIdx.z;
    const int* sp = prm + (nlm_i64)(g0 + g) * NLM_NPRM;
    const int t1 = sp[NLM_PRM_T1], t2 = sp[NLM_PRM_T2], tc = sp[NLM_PRM_TC];
    const int halve = sp[NLM_PRM_HALVE];
    const int s1 = (NLM_NDIM >= 3) ? N1 + abs(t1) : 1;
    const int s2 = N2 + abs(t2);
    const int sc = NC + tc;
    const int b1 = (NLM_NDIM >= 3) ? pad - NLM_MAX(0, t1) : 0;
    const int b2 = pad - NLM_MAX(0, t2);
    const int bc = pad - tc;
    const double* B = buf + (nlm_i64)g * bstride;
    unsigned* Mp = maps + (nlm_i64)g * mstride;
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    (void)o;
#if NLM_NDIM == 3
    const int nrt = (N2 + d + (int)blockDim.y - 1) / (int)blockDim.y;
    const int rt = (int)blockIdx.y % nrt, ch = (int)blockIdx.y / nrt;
    const int i2 = rt * (int)blockDim.y + (int)threadIdx.y;
    const int nout = s1;
    if (c >= sc || i2 >= s2) return;
    const nlm_i64 ostep = (nlm_i64)E2 * CS;                  // outer axis: planes
    const nlm_i64 rstep = (nlm_i64)NLM_O * CS;               // rows +-o
    const double* Bc = B + (((nlm_i64)b1 * E2 + (b2 + i2)) * CS + (bc + c));
#define NLM_NV 4
#else
    const int ch = (int)(blockIdx.y * blockDim.y + threadIdx.y);
    const int nout = s2;
    if (c >= sc) return;
    const nlm_i64 ostep = (nlm_i64)CS;                       // outer axis: rows
    const double* Bc = B + ((nlm_i64)b2 * CS + (bc + c));
#define NLM_NV 2
#endif
    const int p0 = ch * chunk;
    if (p0 >= nout) return;
    const int p1 = NLM_MIN(nout, p0 + chunk);
    const nlm_i64 oo = (nlm_i64)NLM_O * ostep;               // outer +-o
    const nlm_i64 cc = NLM_O;                                // columns +-o
    // v[k]: values at outer offset +o; 3-D k = 2*row(-) + col(-), 2-D k = col(-)
#if NLM_NDIM == 3
#define NLM_LOADP(v, i)                                                              \
    {                                                                                \
        const double* q_ = Bc + (nlm_i64)(i) * ostep + oo;                           \
        v[0] = NLM_LDG(q_ + rstep + cc); v[1] = NLM_LDG(q_ + rstep - cc);            \
        v[2] = NLM_LDG(q_ - rstep + cc); v[3] = NLM_LDG(q_ - rstep - cc);            \
    }
#else
#define NLM_LOADP(v, i)                                                              \
    {                                                                                \
        const double* q_ = Bc + (nlm_i64)(i) * ostep + oo;                           \
        v[0] = NLM_LDG(q_ + cc); v[1] = NLM_LDG(q_ - cc);                            \
    }
#endif
    double fifo[NLM_DD][NLM_NV];
#pragma unroll
    for (int ph = 0; ph < NLM_DD; ++ph) NLM_LOADP(fifo[ph], p0 - NLM_DD + ph);
    for (int base = p0; base < p1; base += NLM_DD) {
#pragma unroll
        for (int ph = 0; ph < NLM_DD; ++ph) {
            const int i = base + ph;
            if (i >= p1) break;
            double P[NLM_NV];
            NLM_LOADP(P, i);
            const double (&Q)[NLM_NV] = fifo[ph];                // values at outer offset -o
            double s;
#if NLM_NDIM == 3
            // nlm_dist: (+,+,+) - (-,-,-) + (-,-,+) + (-,+,-) + (+,-,-) - (-,+,+) - (+,-,+) - (+,+,-)
            s = nlm_dsub(P[0], Q[3]);
            s = nlm_dadd(s, Q[2]);
            s = nlm_dadd(s, Q[1]);
            s = nlm_dadd(s, P[3]);
            s = nlm_dsub(s, Q[0]);
            s = nlm_dsub(s, P[2]);
            s = nlm_dsub(s, P[1]);
#else
            // nlm_dist: (+,+) + (-,-) - (-,+) - (+,-)
            s = nlm_dadd(P[0], Q[1]);
            s = nlm_dsub(s, Q[0]);
            s = nlm_dsub(s, P[1]);
#endif
#pragma unroll
            for (int k = 0; k < NLM_NV; ++k) fifo[ph][k] = P[k];
            const unsigned hi = nlm_dist_to_hi(s, den, K, tlo, thi, fastok, halve, err);
#if NLM_NDIM == 3
            const int m1 = b1 + i - (pad - d), m2 = b2 + i2 - (pad - d);
#else
            const int m1 = 0, m2 = b2 + i - (pad - d);
#endif
            const int mc = bc + c - (pad - d);
            Mp[(((nlm_i64)m1) * M2 + m2) * MCS + mc] = hi;
        }
    }
#undef NLM_LOADP
#undef NLM_NV
    (void)M1; (void)N0;
}
#endif

// ---------------------------------------------------------------------------
// Ordered accumulation (gather form).  For every output voxel x and every
// shift t of the group, in skimage's order, apply the "reference" pair (x,x+t)
// and the "target" pair (x-t,x) in the order skimage's raster loop visits them.
// Per-shift address deltas (map and padded image) and visiting order are
// precomputed on the host and staged in shared memory.  The number of
// contributions actually applied (non-skipped pairs) is accumulated in *napp
// for the throughput report.
// Grid: x = columns (32 per block), y = lines (8 per block, grid-stride).
// ---------------------------------------------------------------------------
#define NLM_KMAX 64
// weight * image value.  Weights carry 21 significant bits (high word only)
// and float32 values 24, so the product is exact and can be formed on the
// integer pipes: mantissa product (exact, <= 45 bits), exponent sum, sign.
// Zero / subnormal / non-finite values (and any exponent out of range) take
// the FP64 multiply, which gives the same bits for every input.
NLM_DEV double nlm_wmul(unsigned h, double w, double v) { return nlm_dmul(w, v); }
NLM_DEV double nlm_wmul(unsigned h, double w, float v) {
#if NLM_WMULI
    const unsigned u = __float_as_uint(v);
    const int ev = (int)((u >> 23) & 0xFFu), ew = (int)((h >> 20) & 0x7FFu);
    const unsigned long long p = (unsigned long long)((h & 0xFFFFFu) | 0x100000u)
                               * (unsigned long long)((u & 0x7FFFFFu) | 0x800000u);   // [2^43, 2^45)
    const int c = (int)(p >> 44);
    const int ed = ew + ev - 127 + c;
    if (ev != 0 && ev != 0xFF && ed > 0 && ed < 0x7FF && (h >> 31) == 0u)
        return __longlong_as_double((long long)(((unsigned long long)(u >> 31) << 63)
                                                | ((unsigned long long)ed << 52)
                                                | ((p << (9 - c)) & 0xFFFFFFFFFFFFFull)));
#endif
    return nlm_dmul(w, nlm_f2d(v));
}
NLM_GLOBAL void nlm_acc(const nlm_pt* __restrict__ P, const unsigned* __restrict__ maps,
                        long long mstride, const long long* __restrict__ dmap_all,
                        const long long* __restrict__ dp_all, const int* __restrict__ ord_all,
                        int g0, int K,
                        double* __restrict__ W, double* __restrict__ R,
                        int E1, int E2, int CSP, int M1, int M2, int MCS,
                        int N0, int N1, int N2, int NC, int pad, int d,
                        unsigned long long* __restrict__ napp)
{
    __shared__ nlm_i64 s_dm[NLM_KMAX];
    __shared__ nlm_i64 s_dp[NLM_KMAX];
    __shared__ int s_or[NLM_KMAX];
    __shared__ unsigned s_cnt;
    const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    if (tid == 0) s_cnt = 0u;
    for (int i = tid; i < K; i += (int)(blockDim.x * blockDim.y)) {
        s_dm[i] = dmap_all[g0 + i];
        s_dp[i] = dp_all[g0 + i];
        s_or[i] = ord_all[g0 + i];
    }
    __syncthreads();
    const int ic = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int nline = (ic < NC) ? N0 * N1 * N2 : 0;
    unsigned cnt = 0u;
    for (int li = (int)(blockIdx.y * blockDim.y + threadIdx.y); li < nline;
         li += (int)(gridDim.y * blockDim.y)) {
        const int i2 = li % N2;
        const int r = li / N2;
        const int i1 = r % N1;
        const int i0 = r / N1;
        const int x0 = (NLM_NDIM >= 4) ? pad + i0 : 0;
        const int x1 = (NLM_NDIM >= 3) ? pad + i1 : 0;
        const int x2 = pad + i2, xc = pad + ic;
        const int m0 = (NLM_NDIM >= 4) ? i0 + d : 0;
        const int m1 = (NLM_NDIM >= 3) ? i1 + d : 0;
        const int m2 = i2 + d, mc = ic + d;
        const nlm_i64 mbase = (((nlm_i64)m0 * M1 + m1) * M2 + m2) * MCS + mc;
        const nlm_i64 pbase = ((((nlm_i64)x0 * E1 + x1) * E2 + x2) * CSP + xc) * NLM_NCH;
        const nlm_i64 i = (nlm_i64)li * NC + ic;
        double wsum = W[i];
        double rs[NLM_NCH];
#pragma unroll
        for (int ch = 0; ch < NLM_NCH; ++ch) rs[ch] = R[i * NLM_NCH + ch];
        const unsigned* Mp = maps + mbase;
        // all loads of an iteration are unconditional (the addresses are always
        // valid), so the loads of several shifts are in flight together; the
        // updates themselves stay conditional, exactly as in skimage
#pragma unroll 4
        for (int gg = 0; gg < K; ++gg, Mp += mstride) {
            const nlm_i64 dm = s_dm[gg], dp = s_dp[gg];
            const unsigned href = NLM_LDG(Mp);
            const unsigned htgt = NLM_LDG(Mp - dm);
            const nlm_pt* vref = P + pbase + dp;
            const nlm_pt* vtgt = P + pbase - dp;
            nlm_pt xr[NLM_NCH], xt[NLM_NCH];
#pragma unroll
            for (int ch = 0; ch < NLM_NCH; ++ch) { xr[ch] = NLM_LDG(vref + ch); xt[ch] = NLM_LDG(vtgt + ch); }
            const bool tfirst = s_or[gg] > 0;
            const unsigned h1 = tfirst ? htgt : href;
            const unsigned h2 = tfirst ? href : htgt;
            cnt += (h1 != 0u) + (h2 != 0u);
            if (h1) {
                const double w = __hiloint2double((int)h1, 0);
                wsum = nlm_dadd(wsum, w);
#pragma unroll
                for (int ch = 0; ch < NLM_NCH; ++ch)
                    rs[ch] = nlm_dadd(rs[ch], nlm_wmul(h1, w, tfirst ? xt[ch] : xr[ch]));
            }
            if (h2) {
                const double w = __hiloint2double((int)h2, 0);
                wsum = nlm_dadd(wsum, w);
#pragma unroll
                for (int ch = 0; ch < NLM_NCH; ++ch)
                    rs[ch] = nlm_dadd(rs[ch], nlm_wmul(h2, w, tfirst ? xr[ch] : xt[ch]));
            }
        }
        W[i] = wsum;
#pragma unroll
        for (int ch = 0; ch < NLM_NCH; ++ch) R[i * NLM_NCH + ch] = rs[ch];
    }
    if (cnt) atomicAdd(&s_cnt, cnt);
    __syncthreads();
    if (tid == 0 && s_cnt) atomicAdd(napp, (unsigned long long)s_cnt);
}

// Diagnostic: FP64 add throughput (many warps, NLM_DPB_ILP independent chains
// per thread) and latency (one warp, one chain) of this GPU.
#ifndef NLM_DPB_ILP
#define NLM_DPB_ILP 8
#endif
NLM_GLOBAL void nlm_dpbench(double* __restrict__ out, int iters, double b)
{
    double x[NLM_DPB_ILP];
#pragma unroll
    for (int i = 0; i < NLM_DPB_ILP; ++i) x[i] = (double)(threadIdx.x + i);
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int i = 0; i < NLM_DPB_ILP; ++i) x[i] = nlm_dadd(x[i], b);
    }
    double r = 0.0;
#pragma unroll
    for (int i = 0; i < NLM_DPB_ILP; ++i) r = nlm_dadd(r, x[i]);
    if (r == -1.0 || threadIdx.x == 0) out[blockIdx.x] = r;
}

// Diagnostic: hardware vs bitwise conversions on given values.
NLM_GLOBAL void nlm_probe(const float* __restrict__ fin, const double* __restrict__ din,
                          double* __restrict__ f2d_hw, double* __restrict__ f2d_int,
                          float* __restrict__ d2f_hw, float* __restrict__ d2f_int, int n)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        f2d_hw[i] = nlm_cvt_f2d_hw(fin[i]);
        f2d_int[i] = nlm_f2d(fin[i]);
        d2f_hw[i] = nlm_cvt_d2f_hw(din[i]);
        d2f_int[i] = nlm_d2f(din[i]);
    }
}

// result /= weights ; cast to the output dtype (float32 or float64)
NLM_GLOBAL void nlm_final_f32(const double* __restrict__ W, const double* __restrict__ R,
                              float* __restrict__ out, long long n)
{
    for (nlm_i64 i = (nlm_i64)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (nlm_i64)gridDim.x * blockDim.x)
        out[i] = nlm_d2f(nlm_ddiv(R[i], W[i / NLM_NCH]));
}
NLM_GLOBAL void nlm_final_f64(const double* __restrict__ W, const double* __restrict__ R,
                              double* __restrict__ out, long long n)
{
    for (nlm_i64 i = (nlm_i64)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (nlm_i64)gridDim.x * blockDim.x)
        out[i] = nlm_ddiv(R[i], W[i / NLM_NCH]);
}
#endif  // NLM_KIND_AUX

// ============================================================================
//                                SLOW MODE
// ============================================================================
#if defined(NLM_KIND_SLOW2D) || defined(NLM_KIND_SLOW3D)
typedef NLM_REAL nlm_real;
// skimage: return _fast_exp(-max(0.0, distance))  [max -> (d > 0.0) ? d : 0.0]
NLM_DEV nlm_real nlm_weight_from_distance(nlm_real dist) {
    const double dd = nlm_f2d(dist);
    const double m = (dd > 0.0) ? dd : 0.0;
    return nlm_to_real(nlm_fast_exp_x86(-m), (nlm_real*)0);
}
#endif

#if defined(NLM_KIND_SLOW2D)
// One thread per output pixel; padded image tile (search window + patch) in
// shared memory when it fits, central patch in registers.
#define NLM_OFF (NLM_PS / 2)
NLM_GLOBAL void __launch_bounds__(NLM_BX * NLM_BY)
nlm_slow2d(const nlm_real* __restrict__ pad, const nlm_real* __restrict__ w, nlm_real var,
           int d, int nrow, int ncol, int pcol, nlm_real* __restrict__ out, int row0)
{
    NLM_EXTERN_SHARED(nlm_real, tile);
    const int col = (int)(blockIdx.x * NLM_BX + threadIdx.x);
    const int row = row0 + (int)(blockIdx.y * NLM_BY + threadIdx.y);
#if NLM_SMEM
    // tile covers padded rows [tr0, tr1) and cols [tc0, tc1)
    const int brow0 = row0 + (int)(blockIdx.y * NLM_BY), bcol0 = (int)(blockIdx.x * NLM_BX);
    const int brow1 = NLM_MIN(brow0 + NLM_BY, nrow) - 1, bcol1 = NLM_MIN(bcol0 + NLM_BX, ncol) - 1;
    const int tr0 = brow0 - NLM_MIN(d, brow0), tc0 = bcol0 - NLM_MIN(d, bcol0);
    const int tr1 = brow1 + NLM_MIN(d + 1, nrow - brow1) - 1 + (NLM_PS > 0 ? NLM_PS : 1);
    const int tc1 = bcol1 + NLM_MIN(d + 1, ncol - bcol1) - 1 + (NLM_PS > 0 ? NLM_PS : 1);
    const int tw = tc1 - tc0;
    {
        const int n = (tr1 - tr0) * tw * NLM_NCH;
        for (int i = (int)(threadIdx.y * NLM_BX + threadIdx.x); i < n; i += NLM_BX * NLM_BY) {
            const int ch = i % NLM_NCH, rc = i / NLM_NCH;
            const int rr = tr0 + rc / tw, cc = tc0 + rc % tw;
            tile[i] = pad[((nlm_i64)rr * pcol + cc) * NLM_NCH + ch];
        }
    }
    __syncthreads();
#define NLM_PADV(r_, c_, ch_) tile[(((r_) - tr0) * tw + ((c_) - tc0)) * NLM_NCH + (ch_)]
#else
#define NLM_PADV(r_, c_, ch_) NLM_LDG(pad + ((nlm_i64)(r_) * pcol + (c_)) * NLM_NCH + (ch_))
#endif
    if (row >= nrow || col >= ncol) return;
    const int i_start = row - NLM_MIN(d, row), i_end = row + NLM_MIN(d + 1, nrow - row);
    const int j_start = col - NLM_MIN(d, col), j_end = col + NLM_MIN(d + 1, ncol - col);
#if NLM_CREG && NLM_PS > 0
    nlm_real cp[NLM_PS][NLM_PS][NLM_NCH];
#pragma unroll
    for (int a = 0; a < NLM_PS; ++a)
#pragma unroll
        for (int b = 0; b < NLM_PS; ++b)
#pragma unroll
            for (int ch = 0; ch < NLM_NCH; ++ch) cp[a][b][ch] = NLM_PADV(row + a, col + b, ch);
#define NLM_CENT(a, b, ch) cp[a][b][ch]
#else
#define NLM_CENT(a, b, ch) NLM_PADV(row + (a), col + (b), ch)
#endif
    nlm_real wsum = (nlm_real)0;
    nlm_real nv[NLM_NCH];
#pragma unroll
    for (int ch = 0; ch < NLM_NCH; ++ch) nv[ch] = (nlm_real)0;
    for (int i = i_start; i < i_end; ++i) {
        for (int j = j_start; j < j_end; ++j) {
            nlm_real dist = (nlm_real)0;
            bool cut = false;
#pragma unroll
            for (int a = 0; a < NLM_PS; ++a) {
                if (nlm_rgt(dist, (nlm_real)5.0)) { cut = true; break; }
#pragma unroll
                for (int b = 0; b < NLM_PS; ++b) {
                    const nlm_real wab = w[a * NLM_PS + b];
#pragma unroll
                    for (int ch = 0; ch < NLM_NCH; ++ch) {
                        const nlm_real tmp = nlm_rsub(NLM_CENT(a, b, ch), NLM_PADV(i + a, j + b, ch));
#if NLM_VAR
                        dist = nlm_radd(dist, nlm_rmul(wab, nlm_rsub(nlm_rmul(tmp, tmp), var)));
#else
                        dist = nlm_radd(dist, nlm_rmul(wab, nlm_rmul(tmp, tmp)));
#endif
                    }
                }
            }
            const nlm_real weight = cut ? (nlm_real)0 : nlm_weight_from_distance(dist);
            wsum = nlm_radd(wsum, weight);
#pragma unroll
            for (int ch = 0; ch < NLM_NCH; ++ch)
                nv[ch] = nlm_radd(nv[ch], nlm_rmul(weight, NLM_PADV(i + NLM_OFF, j + NLM_OFF, ch)));
        }
    }
#pragma unroll
    for (int ch = 0; ch < NLM_NCH; ++ch)
        out[((nlm_i64)row * ncol + col) * NLM_NCH + ch] = nlm_rdiv(nv[ch], wsum);
#undef NLM_CENT
#undef NLM_PADV
}
#endif  // NLM_KIND_SLOW2D

#if defined(NLM_KIND_SLOW3D)
#define NLM_OFF (NLM_PS / 2)
NLM_GLOBAL void __launch_bounds__(NLM_BX * NLM_BY * NLM_BZ)
nlm_slow3d(const nlm_real* __restrict__ pad, const nlm_real* __restrict__ w, nlm_real var,
           int d, int npln, int nrow, int ncol, int prow, int pcol, nlm_real* __restrict__ out, int pln0)
{
    NLM_EXTERN_SHARED(nlm_real, wsm);
    const int nw = (NLM_PS > 0) ? NLM_PS * NLM_PS * NLM_PS : 0;
    for (int i = (int)((threadIdx.z * NLM_BY + threadIdx.y) * NLM_BX + threadIdx.x); i < nw;
         i += NLM_BX * NLM_BY * NLM_BZ)
        wsm[i] = w[i];
    __syncthreads();
    const int col = (int)(blockIdx.x * NLM_BX + threadIdx.x);
    const int row = (int)(blockIdx.y * NLM_BY + threadIdx.y);
    const int pln = pln0 + (int)(blockIdx.z * NLM_BZ + threadIdx.z);
    if (pln >= npln || row >= nrow || col >= ncol) return;
#define NLM_PADV(p_, r_, c_) NLM_LDG(pad + ((nlm_i64)(p_) * prow + (r_)) * pcol + (c_))
    const int i_start = pln - NLM_MIN(d, pln), i_end = pln + NLM_MIN(d + 1, npln - pln);
    const int j_start = row - NLM_MIN(d, row), j_end = row + NLM_MIN(d + 1, nrow - row);
    const int k_start = col - NLM_MIN(d, col), k_end = col + NLM_MIN(d + 1, ncol - col);
    nlm_real wsum = (nlm_real)0, nv = (nlm_real)0;
    for (int i = i_start; i < i_end; ++i)
        for (int j = j_start; j < j_end; ++j)
            for (int k = k_start; k < k_end; ++k) {
                nlm_real dist = (nlm_real)0;
                bool cut = false;
#pragma unroll 1
                for (int a = 0; a < NLM_PS; ++a) {
                    if (nlm_rgt(dist, (nlm_real)5.0)) { cut = true; break; }
#pragma unroll 1
                    for (int b = 0; b < NLM_PS; ++b) {
                        const nlm_real* cw = wsm + (a * NLM_PS + b) * NLM_PS;
#pragma unroll
                        for (int c = 0; c < NLM_PS; ++c) {
                            const nlm_real tmp = nlm_rsub(NLM_PADV(pln + a, row + b, col + c), NLM_PADV(i + a, j + b, k + c));
#if NLM_VAR
                            dist = nlm_radd(dist, nlm_rmul(cw[c], nlm_rsub(nlm_rmul(tmp, tmp), var)));
#else
                            dist = nlm_radd(dist, nlm_rmul(cw[c], nlm_rmul(tmp, tmp)));
#endif
                        }
                    }
                }
                const nlm_real weight = cut ? (nlm_real)0 : nlm_weight_from_distance(dist);
                wsum = nlm_radd(wsum, weight);
                nv = nlm_radd(nv, nlm_rmul(weight, NLM_PADV(i + NLM_OFF, j + NLM_OFF, k + NLM_OFF)));
            }
    out[((nlm_i64)pln * nrow + row) * ncol + col] = nlm_rdiv(nv, wsum);
#undef NLM_PADV
}
#endif  // NLM_KIND_SLOW3D

// ============================================================================
//            FAST MODE, 3-D "sweep" pipeline (diagonal-blocked layouts)
// ============================================================================
// Layouts (element indices; rows r, columns c, planes p of the padded volume):
//   padded image  Pd(p, r, c) = ((p*PRB + r/32)*PDW + c + r%32)*32 + r%32
//   integral      B (p, r, c) = ((p*NRB + r/8 )*DW  + c + r%8 )*8  + r%8
// A run of consecutive rows whose columns decrease by one per row (the
// wavefront of the integral sweep, see nlm_int3) maps to contiguous memory.
NLM_DEV int nlm_pidx(int p, int r, int PRB, int PDW) {
    return ((p * PRB + (r >> 5)) * PDW + (r & 31)) * 32 + (r & 31);
}
NLM_DEV int nlm_bidx(int p, int r, int NRB, int DW) {
    return ((p * NRB + (r >> 3)) * DW + (r & 7)) * 8 + (r & 7);
}
// streaming pipeline: integral / map planes live in rings (plane p in slot p % R)
#ifndef NLM_STREAM
#define NLM_STREAM 0
#endif
#if NLM_STREAM
#define NLM_RSLOT(p, R) ((p) % (R))
#else
#define NLM_RSLOT(p, R) (p)
#endif

#if defined(NLM_KIND_INT3)
// ---------------------------------------------------------------------------
// Integral image of one shift per CTA, swept over the whole region.
//  * warp w handles the planes lo1 + g*W + w (plane groups g = 0, 1, ...);
//    its lines (g, row) form one flattened sequence of positions n, taken in
//    blocks of 32: lane i handles position 32*b + i;
//  * time = columns: lane i of warp w processes column c of block b at step
//    t = b*CE + c + i + K*w.  Hence, at every step,
//      row neighbour   (p, r-1, c): lane i-1 one step earlier  -> shuffle
//                      (lane 0: lane 31 of the previous block -> shared ring)
//      plane neighbour (p-1, r, c): warp w-1, K steps earlier  -> shared exchange
//                      (warp 0: last warp of the previous plane group, finished
//                       long ago -> read back from the integral buffer)
//  * barrier every K steps; no inter-CTA synchronisation at all.
// The recurrence is evaluated in exactly scikit-image's order.  The row face
// is zero or the archived stale rows (see nlm_fetch_nb); plane and column
// faces are zero.
// ---------------------------------------------------------------------------
#ifndef NLM_MINB
#define NLM_MINB 1
#endif
#define NLM_K2 (2 * NLM_K)
#ifndef NLM_CPS
#define NLM_CPS 1       /* columns per step */
#endif
#ifndef NLM_L
#define NLM_L NLM_K2    /* prefetch distance = unrolled chunk, a multiple of 2K */
#endif
#if NLM_L % NLM_K2
#error "NLM_L must be a multiple of 2K"
#endif
#ifndef NLM_ABL3
#define NLM_ABL3 0      /* diagnostics only: 1 no stores, 2 no loads, 4 no barriers */
#endif
struct nlm_cur3 {
    int c;          // column (< 0: lane not started yet)
    int n;          // position in the warp's sequence
    int val;        // position inside the region
    int rf;         // first row of the region (row face)
    int pz;         // first plane group (warp 0: plane face)
    int ia, ib;     // image index of line A column 0 / line B column tc
    int io, iu;     // integral index of the own line / of line (p-1, r), column 0
    int fx, fy;     // archive index (column 0) of the X / Y face values, -1 = zero
    int aw;         // archive write index (column 0) when this shift is an archive producer, else -1
};
struct nlm_geo3 {
    int w, NPOS, NR, lo1, lo2, hi1, tp, tr, tc, PRB, PDW, NRB, DW, arch_on, amin, E1, CSA;
    int prod;       // archive producer: rows 1..d-1 of this shift are kept for the next t_pln
    int RP;         // streaming: planes held by the integral ring (plane p lives in slot p % RP)
    int RI;         // out-of-core: planes held by the padded-image ring (plane p in slot p % RI)
};
#ifndef NLM_OOC
#define NLM_OOC 0
#endif
#if NLM_OOC
#define NLM_ISLOT(p, R) ((p) % (R))
#else
#define NLM_ISLOT(p, R) (p)
#endif
NLM_DEV void nlm_cur3_set(nlm_cur3& q, int n, const nlm_geo3& G)
{
    q.n = n;
    const int gq = n / G.NR;
    const int r = G.lo2 + (n - gq * G.NR);
    const int p = G.lo1 + gq * NLM_W + G.w;
    q.val = (n < G.NPOS) && (p < G.hi1);
    q.rf = (r == G.lo2);
    q.pz = (gq == 0);
    q.ia = q.ib = q.io = q.iu = 0;
    q.fx = q.fy = q.aw = -1;
    if (q.val) {
        if (G.prod && r <= G.prod - 1) q.aw = ((r - 1) * G.E1 + p) * G.CSA;
        q.ia = nlm_pidx(NLM_ISLOT(p, G.RI), r, G.PRB, G.PDW);
        q.ib = nlm_pidx(NLM_ISLOT(p + G.tp, G.RI), r + G.tr, G.PRB, G.PDW) + 32 * G.tc;
        q.io = nlm_bidx(NLM_RSLOT(p, G.RP), r, G.NRB, G.DW);
        q.iu = (gq > 0) ? nlm_bidx(NLM_RSLOT(p - 1, G.RP), r, G.NRB, G.DW) : 0;
        const int fb = (G.lo2 - 2) * G.E1;
        if (G.arch_on && p >= G.amin) q.fx = (fb + p) * G.CSA;
        if (G.arch_on && p - 1 >= G.amin && p - 1 >= G.lo1) q.fy = (fb + p - 1) * G.CSA;
    }
}

NLM_GLOBAL void __launch_bounds__(NLM_W * 32, NLM_MINB)
nlm_int3(const nlm_pt* __restrict__ P, double* __restrict__ buf, long long bstride,
         const int* __restrict__ prm, int g0, const double* __restrict__ arch,
         int E1, int CSA, int PRB, int PDW, int NRB, int DW, int RS, double nvar,
         double* __restrict__ archw, int dd, int Cfull
#if NLM_STREAM
         , int RP, int Pfrom, int Pto, long long aslot, int NS
#endif
#if NLM_OOC
         , int RI
#endif
         )
{
    NLM_EXTERN_SHARED(double, smem);
    double* const xch = smem;                                  // [W][2K][CPS][32]
    double* const ring = smem + NLM_W * NLM_K2 * NLM_CPS * 32; // [W+1][RS]
    const int lane = (int)(threadIdx.x & 31), w = (int)(threadIdx.x >> 5);
    const int* sp = prm + (nlm_i64)(g0 + (int)blockIdx.x) * NLM_NPRM;
    nlm_geo3 G;
    G.w = w;
    G.tp = sp[NLM_PRM_T1]; G.tr = sp[NLM_PRM_T2]; G.tc = sp[NLM_PRM_TC];
    G.lo1 = sp[NLM_PRM_LO1]; G.lo2 = sp[NLM_PRM_LO2]; G.hi1 = sp[NLM_PRM_HI1];
    G.NR = sp[NLM_PRM_HI2] - G.lo2;
    const int NP = G.hi1 - G.lo1;
    const int NG = (NP + NLM_W - 1) / NLM_W;
#if NLM_STREAM
    // streaming: only the plane groups needed to complete every plane < Pto that
    // the previous launch (target Pfrom) did not complete; the archive of this
    // shift's t_pln is ring slot (tp - 1 + d) % NS, precomputed by nlm_arch3p
    G.RP = RP;
#if NLM_OOC
    G.RI = RI;
#else
    G.RI = 0;
#endif
    const int gb = NLM_MIN(NG, NLM_MAX(0, Pfrom - G.lo1 + NLM_W - 1) / NLM_W);
    const int ge = NLM_MIN(NG, NLM_MAX(0, Pto - G.lo1 + NLM_W - 1) / NLM_W);
    if (gb >= ge) return;                        // uniform per block
    const int n0 = gb * G.NR;
    G.NPOS = ge * G.NR;
    if (sp[NLM_PRM_ARCH]) arch += (nlm_i64)((G.tp - 1 + dd) % NS) * aslot;
#else
    G.RP = 0;
    G.RI = 0;
    const int n0 = 0;
    G.NPOS = NG * G.NR;
#endif
    G.PRB = PRB; G.PDW = PDW; G.NRB = NRB; G.DW = DW;
    G.arch_on = sp[NLM_PRM_ARCH]; G.amin = sp[NLM_PRM_AMIN]; G.E1 = E1; G.CSA = CSA;
    // archive copy (3-D, d >= 2): shift (tp, d, tc) leaves rows 1..d-1 for the
    // shifts (tp+1, t_row <= -2) in the columns it is the last writer of
    // (streaming: precomputed by nlm_arch3p instead)
    G.prod = (!NLM_STREAM && dd >= 2 && G.tr == dd) ? dd : 0;
    const int aclo = (G.tc == dd) ? 1 : Cfull - 1 - G.tc;
    const int achi = (G.tc == dd) ? Cfull - dd : Cfull - G.tc;
    const int CE = sp[NLM_PRM_CE];
    const int CG = (CE + NLM_CPS - 1) / NLM_CPS;              // column groups per line
    const int nblk = (G.NPOS - n0 + 31) / 32;
    const int total = nblk * CG + 31 + NLM_K * (NLM_W - 1);
    const int nchunk = (total + NLM_L - 1) / NLM_L;
    double* const B = buf + (nlm_i64)blockIdx.x * bstride;
    const unsigned FULL = 0xFFFFFFFFu;

    // cursor .c counts column groups of CPS columns
    nlm_cur3 cur;
    cur.c = -(lane + NLM_K * w);
    nlm_cur3_set(cur, n0 + lane, G);
    nlm_cur3 pf = cur;
#define NLM_ADV3(q) { if (++(q).c == CG) { (q).c = 0; nlm_cur3_set((q), (q).n + 32, G); } }
    nlm_pt sa[NLM_L][NLM_CPS], sb[NLM_L][NLM_CPS];
    double su[NLM_L][NLM_CPS];
#pragma unroll
    for (int j = 0; j < NLM_L; ++j)
#pragma unroll
        for (int k = 0; k < NLM_CPS; ++k) su[j][k] = 0.0;
    double* const ringw = ring + (nlm_i64)(w + 1) * RS;       // own lane-31 outputs
    double* const ringu = ring + (nlm_i64)w * RS;             // plane above (warp w-1 / warp 0's U)
#define NLM_LOAD3(j)                                                                         \
    {                                                                                        \
        /* unconditional loads from a clamped (always valid) address: the values */  \
        /* are only used when the same step is active, so no select is needed    */  \
        _Pragma("unroll") for (int k = 0; k < NLM_CPS; ++k) {                                \
            const int cl = NLM_MIN(NLM_MAX(NLM_CPS * pf.c + k, 0), CE - 1);                  \
            sa[j][k] = (NLM_ABL3 & 2) ? (nlm_pt)0 : NLM_LDG(P + pf.ia + 32 * cl);            \
            sb[j][k] = (NLM_ABL3 & 2) ? (nlm_pt)0 : NLM_LDG(P + pf.ib + 32 * cl);            \
            if (w == 0 && !(NLM_ABL3 & 2)) su[j][k] = NLM_LDCG(B + pf.iu + 8 * cl);          \
        }                                                                                    \
        NLM_ADV3(pf)                                                                         \
    }
#pragma unroll
    for (int j = 0; j < NLM_L; ++j) NLM_LOAD3(j)

    // previous step's values of this lane, per column of the group
    double ownq[NLM_CPS], Uq[NLM_CPS], Xq[NLM_CPS], Yq[NLM_CPS];
#pragma unroll
    for (int k = 0; k < NLM_CPS; ++k) { ownq[k] = 0.0; Uq[k] = 0.0; Xq[k] = 0.0; Yq[k] = 0.0; }
    double* const myx = xch + (nlm_i64)w * NLM_K2 * NLM_CPS * 32 + lane;
    const double* const upx = xch + (nlm_i64)(w > 0 ? w - 1 : 0) * NLM_K2 * NLM_CPS * 32 + lane;
    for (int m = 0; m < nchunk; ++m) {
#pragma unroll
        for (int j = 0; j < NLM_L; ++j) {
            nlm_pt av[NLM_CPS], bv[NLM_CPS];
            double uv[NLM_CPS];
#pragma unroll
            for (int k = 0; k < NLM_CPS; ++k) { av[k] = sa[j][k]; bv[k] = sb[j][k]; uv[k] = su[j][k]; }
            NLM_LOAD3(j)
            const bool act = cur.c >= 0 && cur.val;
            const int cb = act ? NLM_CPS * cur.c : 0;             // first column of the group
            double U[NLM_CPS], X[NLM_CPS], Y[NLM_CPS], v[NLM_CPS];
#pragma unroll
            for (int k = 0; k < NLM_CPS; ++k) {
                const int col = cb + k;
                // plane neighbour I[p-1][r][c]: warp w-1 wrote it K steps ago in slot (t-K) mod 2K
                U[k] = (w > 0) ? upx[(((j + NLM_K) % NLM_K2) * NLM_CPS + k) * 32]
                               : ((act && col >= 1 && col < CE && !cur.pz) ? uv[k] : 0.0);
                X[k] = __shfl_up_sync(FULL, ownq[k], 1);           // I[p][r-1][c]
                Y[k] = __shfl_up_sync(FULL, Uq[k], 1);             // I[p-1][r-1][c]
                if (lane == 0) { X[k] = ringw[col]; Y[k] = ringu[col]; }
                if (cur.rf) {       // row face: zero or archived stale rows (rare: one row per plane)
                    const bool fo = act && col >= 1 && col < CE;
                    X[k] = (fo && cur.fx >= 0) ? NLM_LDG(arch + cur.fx + col) : 0.0;
                    Y[k] = (fo && cur.fy >= 0) ? NLM_LDG(arch + cur.fy + col) : 0.0;
                }
            }
#pragma unroll
            for (int k = 0; k < NLM_CPS; ++k) {
                const int col = cb + k;
                const double own = (k == 0) ? ownq[NLM_CPS - 1] : v[k - 1];   // I[p][r][c-1]
                const double Yp = (k == 0) ? Yq[NLM_CPS - 1] : Y[k - 1];      // I[p-1][r-1][c-1]
                const double Xp = (k == 0) ? Xq[NLM_CPS - 1] : X[k - 1];      // I[p][r-1][c-1]
                const double Up = (k == 0) ? Uq[NLM_CPS - 1] : U[k - 1];      // I[p-1][r][c-1]
                double vv = 0.0;
                if (act && col >= 1 && col < CE) {
                    const double a = nlm_f2d(av[k]), b = nlm_f2d(bv[k]);
                    const double df = nlm_dsub(a, b);
                    double D = nlm_dmul(df, df);
#if NLM_VAR
                    D = nlm_dsub(D, nvar);
#endif
                    vv = nlm_dadd(D, U[k]);
                    vv = nlm_dadd(vv, X[k]);
                    vv = nlm_dadd(vv, own);
                    vv = nlm_dadd(vv, Yp);
                    vv = nlm_dsub(vv, Y[k]);
                    vv = nlm_dsub(vv, Xp);
                    vv = nlm_dsub(vv, Up);
                }
                v[k] = vv;
            }
#pragma unroll
            for (int k = 0; k < NLM_CPS; ++k) {
                const int col = cb + k;
                const bool st = act && col < CE;
                if (lane == 31 && st) {
                    ringw[col] = v[k];
                    if (w == 0) ring[col] = U[k];
                }
                myx[((j % NLM_K2) * NLM_CPS + k) * 32] = v[k];
#if !(NLM_ABL3 & 1)
                if (st) B[cur.io + 8 * col] = v[k];
                if (st && cur.aw >= 0 && col >= aclo && col < achi) archw[cur.aw + col] = v[k];
#endif
                ownq[k] = v[k]; Uq[k] = U[k]; Xq[k] = X[k]; Yq[k] = Y[k];
            }
            __syncwarp();
            NLM_ADV3(cur)
#if !(NLM_ABL3 & 4)
            if ((j + 1) % NLM_K == 0) __syncthreads();
#endif
        }
    }
#undef NLM_LOAD3
#undef NLM_ADV3
}
#endif  // NLM_KIND_INT3

#if defined(NLM_KIND_AUX) && defined(NLM_KIND_AUX3)
// padded image gather into the diagonal-blocked layout (3-D, one channel)
template <typename T>
NLM_DEV void nlm_pad3_gather(const T* __restrict__ src, nlm_pt* __restrict__ P,
                             const int* __restrict__ ix1, const int* __restrict__ ix2,
                             const int* __restrict__ ixc, int E1, int E2, int C,
                             int S2, int SC, int PRB, int PDW)
{
    const nlm_i64 total = (nlm_i64)E1 * E2 * C;
    for (nlm_i64 i = (nlm_i64)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (nlm_i64)gridDim.x * blockDim.x) {
        const int c = (int)(i % C);
        const nlm_i64 l = i / C;
        const int r = (int)(l % E2), p = (int)(l / E2);
        const nlm_i64 s = ((nlm_i64)ix1[p] * S2 + ix2[r]) * SC + ixc[c];
        P[nlm_pidx(p, r, PRB, PDW) + 32 * c] = nlm_as_pt(src[s]);
    }
}
NLM_GLOBAL void nlm_pad3_f32(const float* __restrict__ src, nlm_pt* __restrict__ P,
                             const int* __restrict__ ix1, const int* __restrict__ ix2,
                             const int* __restrict__ ixc, int E1, int E2, int C, int S2, int SC,
                             int PRB, int PDW)
{ nlm_pad3_gather<float>(src, P, ix1, ix2, ixc, E1, E2, C, S2, SC, PRB, PDW); }
NLM_GLOBAL void nlm_pad3_f64(const double* __restrict__ src, nlm_pt* __restrict__ P,
                             const int* __restrict__ ix1, const int* __restrict__ ix2,
                             const int* __restrict__ ixc, int E1, int E2, int C, int S2, int SC,
                             int PRB, int PDW)
{ nlm_pad3_gather<double>(src, P, ix1, ix2, ixc, E1, E2, C, S2, SC, PRB, PDW); }

// out-of-core: padded planes [a, b) into the image rings (diagonal-blocked ring
// of RI planes for the sweep, dense ring of RA planes for the accumulation) from
// source planes staged on the device; sslot[p - a] = staging slot of plane p's source
template <typename T>
NLM_DEV void nlm_padwin(const T* __restrict__ src, const int* __restrict__ sslot,
                        const int* __restrict__ ix2, const int* __restrict__ ixc,
                        nlm_pt* __restrict__ P3, nlm_pt* __restrict__ Pd, int a, int b,
                        int E2, int C, int CS, int S2, int SC, int PRB, int PDW, int RI, int RA)
{
    const nlm_i64 total = (nlm_i64)(b - a) * E2 * C;
    const nlm_i64 sps = (nlm_i64)S2 * SC;
    for (nlm_i64 i = (nlm_i64)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (nlm_i64)gridDim.x * blockDim.x) {
        const int c = (int)(i % C);
        const nlm_i64 l = i / C;
        const int r = (int)(l % E2), pl = a + (int)(l / E2);
        const nlm_pt v = nlm_as_pt(src[sslot[pl - a] * sps + (nlm_i64)ix2[r] * SC + ixc[c]]);
        P3[nlm_pidx(pl % RI, r, PRB, PDW) + 32 * c] = v;
        Pd[((nlm_i64)(pl % RA) * E2 + r) * CS + c] = v;
    }
}
NLM_GLOBAL void nlm_padwin_f32(const float* __restrict__ src, const int* __restrict__ sslot,
                               const int* __restrict__ ix2, const int* __restrict__ ixc,
                               nlm_pt* __restrict__ P3, nlm_pt* __restrict__ Pd, int a, int b,
                               int E2, int C, int CS, int S2, int SC, int PRB, int PDW, int RI, int RA)
{ nlm_padwin<float>(src, sslot, ix2, ixc, P3, Pd, a, b, E2, C, CS, S2, SC, PRB, PDW, RI, RA); }
NLM_GLOBAL void nlm_padwin_f64(const double* __restrict__ src, const int* __restrict__ sslot,
                               const int* __restrict__ ix2, const int* __restrict__ ixc,
                               nlm_pt* __restrict__ P3, nlm_pt* __restrict__ Pd, int a, int b,
                               int E2, int C, int CS, int S2, int SC, int PRB, int PDW, int RI, int RA)
{ nlm_padwin<double>(src, sslot, ix2, ixc, P3, Pd, a, b, E2, C, CS, S2, SC, PRB, PDW, RI, RA); }

#if defined(NLM_AR) && NLM_AR >= 1
// ---------------------------------------------------------------------------
// Stale-row archive, precomputed (streaming pipeline).  scikit-image's shifts
// (tp+1, t_row <= -2) read, as their row face, integral rows 1..d-1 left in the
// shared buffer by the shifts (tp, d, tc).  Those rows depend only on rows
// 1..d-1 of the producer, so they are recomputed here, before any consumer
// runs, with exactly nlm_int3's recurrence (same operands, same order), and
// shifts of different t_pln can then be integrated concurrently.
// One warp per producer (blockIdx.x = tc = 0..d).  Lanes are consecutive
// planes, skewed by one column per lane; planes advance in blocks of 32, lane 0
// taking plane p-1 from the previous block's lane 31 through a scratch plane.
// Writes arch[((r-1)*E1 + p)*CS + c] for the columns the producer is the last
// writer of (same as nlm_int3's archive copy).
// ---------------------------------------------------------------------------
NLM_GLOBAL void __launch_bounds__(32)
nlm_arch3p(const nlm_pt* __restrict__ P, double* __restrict__ arch, double* __restrict__ scratch,
           int tp, int d, int E1, int C, int CS, int PRB, int PDW, double nvar)
{
    const int lane = (int)threadIdx.x, tc = (int)blockIdx.x;
    const unsigned FULL = 0xFFFFFFFFu;
    const int lo1 = NLM_MAX(1, -tp), hi1 = NLM_MIN(E1, E1 - tp);
    const int CE = C - tc;
    const int aclo = (tc == d) ? 1 : C - 1 - tc;
    const int achi = (tc == d) ? C - d : C - tc;
    double* const S0 = scratch + (nlm_i64)tc * 2 * NLM_AR * CS;
    for (int pb = lo1; pb < hi1; pb += 32) {
        const int p = pb + lane;
        const bool pv = p < hi1;
        const int par = ((pb - lo1) >> 5) & 1;
        const double* Sprev = S0 + (nlm_i64)(par ^ 1) * NLM_AR * CS;
        double* Scur = S0 + (nlm_i64)par * NLM_AR * CS;
        double own[NLM_AR], Up[NLM_AR];
#pragma unroll
        for (int r = 0; r < NLM_AR; ++r) { own[r] = 0.0; Up[r] = 0.0; }
        for (int t = 0; t < CE + 31; ++t) {
            const int c = t - lane;
            double U[NLM_AR], v[NLM_AR];
#pragma unroll
            for (int r = 0; r < NLM_AR; ++r) U[r] = __shfl_up_sync(FULL, own[r], 1);   // I[p-1][r][c]
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < NLM_AR; ++r)
                    U[r] = (pb > lo1 && c >= 0 && c < CE) ? Sprev[(nlm_i64)r * CS + c] : 0.0;
            }
            const bool act = pv && c >= 1 && c < CE;
#pragma unroll
            for (int r = 0; r < NLM_AR; ++r) {
                double vv = 0.0;
                if (act) {
#if NLM_OOC
                    // compact image: padded rows 1..2d-1 of every plane, dense [p][row-1][c]
                    const double a = nlm_f2d(P[((nlm_i64)p * (2 * d - 1) + r) * C + c]);
                    const double b = nlm_f2d(P[((nlm_i64)(p + tp) * (2 * d - 1) + r + d) * C + c + tc]);
#else
                    const double a = nlm_f2d(P[nlm_pidx(p, r + 1, PRB, PDW) + 32 * c]);
                    const double b = nlm_f2d(P[nlm_pidx(p + tp, r + 1 + d, PRB, PDW) + 32 * (c + tc)]);
#endif
                    const double df = nlm_dsub(a, b);
                    double D = nlm_dmul(df, df);
#if NLM_VAR
                    D = nlm_dsub(D, nvar);
#endif
                    const double X = r ? v[r - 1] : 0.0;      // I[p][r-1][c]
                    const double Xp = r ? own[r - 1] : 0.0;   // I[p][r-1][c-1]
                    const double Y = r ? U[r - 1] : 0.0;      // I[p-1][r-1][c]
                    const double Yp = r ? Up[r - 1] : 0.0;    // I[p-1][r-1][c-1]
                    vv = nlm_dadd(D, U[r]);
                    vv = nlm_dadd(vv, X);
                    vv = nlm_dadd(vv, own[r]);
                    vv = nlm_dadd(vv, Yp);
                    vv = nlm_dsub(vv, Y);
                    vv = nlm_dsub(vv, Xp);
                    vv = nlm_dsub(vv, Up[r]);
                }
                v[r] = vv;
            }
#pragma unroll
            for (int r = 0; r < NLM_AR; ++r) {
                if (act && c >= aclo && c < achi) arch[((nlm_i64)r * E1 + p) * CS + c] = v[r];
                if (lane == 31 && c >= 0 && c < CE) Scur[(nlm_i64)r * CS + c] = v[r];
                own[r] = v[r];
                Up[r] = U[r];
            }
        }
        __threadfence_block();
        __syncwarp();
    }
}
#endif  // NLM_AR

// ---------------------------------------------------------------------------
// Ordered accumulation for the streaming pipeline: as nlm_acc, restricted to the
// output planes [z0, z0 + nz), with the distance maps in a ring of RM planes per
// shift (map plane m in slot m % RM).  Per shift: t1 (plane offset) and the
// in-plane map delta dmi = t2 * MCS + tc.
// ---------------------------------------------------------------------------
NLM_GLOBAL void nlm_accs(const nlm_pt* __restrict__ P, const unsigned* __restrict__ maps,
                         long long mstride, const long long* __restrict__ dmi_all,
                         const int* __restrict__ t1_all, const long long* __restrict__ dp_all,
                         const int* __restrict__ ord_all, int g0, int K,
                         double* __restrict__ W, double* __restrict__ R,
                         int E1, int E2, int CSP, int M2, int MCS, int N2, int NC, int pad, int d,
                         int RM, int z0, int nz, unsigned long long* __restrict__ napp
#if NLM_OOC
                         , int RA
#endif
                         )
{
    __shared__ nlm_i64 s_dm[64];
    __shared__ nlm_i64 s_dp[64];
    __shared__ int s_t1[64];
    __shared__ int s_or[64];
    __shared__ unsigned s_cnt;
    const int tid = (int)(threadIdx.y * blockDim.x + threadIdx.x);
    if (tid == 0) s_cnt = 0u;
    for (int i = tid; i < K; i += (int)(blockDim.x * blockDim.y)) {
        s_dm[i] = dmi_all[g0 + i];
        s_dp[i] = dp_all[g0 + i];
        s_t1[i] = t1_all[g0 + i];
        s_or[i] = ord_all[g0 + i];
    }
    __syncthreads();
    const int ic = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int nline = (ic < NC) ? nz * N2 : 0;
    const nlm_i64 pl = (nlm_i64)M2 * MCS;
    unsigned cnt = 0u;
    for (int li = (int)(blockIdx.y * blockDim.y + threadIdx.y); li < nline;
         li += (int)(gridDim.y * blockDim.y)) {
        const int i2 = li % N2;
        const int i1 = z0 + li / N2;
        const int x1 = pad + i1, x2 = pad + i2, xc = pad + ic;
        const int m1 = i1 + d;
        const nlm_i64 inpl = (nlm_i64)(i2 + d) * MCS + (ic + d);
#if NLM_OOC
        // out-of-core: padded image in a ring of RA planes, W/R hold this slab only;
        // dp_all is the in-plane delta (t2 * CSP + tc) * NCH
        const nlm_i64 plP = (nlm_i64)E2 * CSP * NLM_NCH;
        const nlm_i64 inP = ((nlm_i64)x2 * CSP + xc) * NLM_NCH;
        const nlm_i64 i = ((nlm_i64)(i1 - z0) * N2 + i2) * NC + ic;
#else
        const nlm_i64 pbase = (((nlm_i64)x1 * E2 + x2) * CSP + xc) * NLM_NCH;
        const nlm_i64 i = ((nlm_i64)i1 * N2 + i2) * NC + ic;
#endif
        double wsum = W[i];
        double rs[NLM_NCH];
#pragma unroll
        for (int ch = 0; ch < NLM_NCH; ++ch) rs[ch] = R[i * NLM_NCH + ch];
        const unsigned* Mg = maps;
#pragma unroll 4
        for (int gg = 0; gg < K; ++gg, Mg += mstride) {
            const nlm_i64 dp = s_dp[gg];
            const unsigned href = NLM_LDG(Mg + (m1 % RM) * pl + inpl);
            const unsigned htgt = NLM_LDG(Mg + ((m1 - s_t1[gg]) % RM) * pl + inpl - s_dm[gg]);
#if NLM_OOC
            const nlm_pt* vref = P + ((x1 + s_t1[gg]) % RA) * plP + inP + dp;
            const nlm_pt* vtgt = P + ((x1 - s_t1[gg]) % RA) * plP + inP - dp;
#else
            const nlm_pt* vref = P + pbase + dp;
            const nlm_pt* vtgt = P + pbase - dp;
#endif
            nlm_pt xr[NLM_NCH], xt[NLM_NCH];
#pragma unroll
            for (int ch = 0; ch < NLM_NCH; ++ch) { xr[ch] = NLM_LDG(vref + ch); xt[ch] = NLM_LDG(vtgt + ch); }
            const bool tfirst = s_or[gg] > 0;
            const unsigned h1 = tfirst ? htgt : href;
            const unsigned h2 = tfirst ? href : htgt;
            cnt += (h1 != 0u) + (h2 != 0u);
            if (h1) {
                const double w = __hiloint2double((int)h1, 0);
                wsum = nlm_dadd(wsum, w);
#pragma unroll
                for (int ch = 0; ch < NLM_NCH; ++ch)
                    rs[ch] = nlm_dadd(rs[ch], nlm_wmul(h1, w, tfirst ? xt[ch] : xr[ch]));
            }
            if (h2) {
                const double w = __hiloint2double((int)h2, 0);
                wsum = nlm_dadd(wsum, w);
#pragma unroll
                for (int ch = 0; ch < NLM_NCH; ++ch)
                    rs[ch] = nlm_dadd(rs[ch], nlm_wmul(h2, w, tfirst ? xr[ch] : xt[ch]));
            }
        }
        W[i] = wsum;
#pragma unroll
        for (int ch = 0; ch < NLM_NCH; ++ch) R[i * NLM_NCH + ch] = rs[ch];
    }
    if (cnt) atomicAdd(&s_cnt, cnt);
    __syncthreads();
    if (tid == 0 && s_cnt) atomicAdd(napp, (unsigned long long)s_cnt);
    (void)E1;
}

// archive copy (3-D), integral in the diagonal-blocked layout:
// arch[(r-1)][p][c] = B[p][r][c]
NLM_GLOBAL void nlm_archive3(const double* __restrict__ B, double* __restrict__ arch,
                             int nrows, int p_lo, int p_hi, int c_lo, int c_hi,
                             int E1, int CS, int NRB, int DW)
{
    const int nc = c_hi - c_lo, np_ = p_hi - p_lo;
    const nlm_i64 total = (nlm_i64)nrows * np_ * nc;
    for (nlm_i64 i = (nlm_i64)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (nlm_i64)gridDim.x * blockDim.x) {
        const int c = c_lo + (int)(i % nc);
        const nlm_i64 r2 = i / nc;
        const int p = p_lo + (int)(r2 % np_);
        const int r = 1 + (int)(r2 / np_);
        arch[((nlm_i64)(r - 1) * E1 + p) * CS + c] = B[nlm_bidx(p, r, NRB, DW) + 8 * c];
    }
}

// distance maps (3-D) from the diagonal-blocked integral; arithmetic identical
// to nlm_dist.  Grid: x = columns (32/block), y = lines (8/block), z = shift.
NLM_GLOBAL void nlm_dist3(const double* __restrict__ buf, long long bstride,
                          const int* __restrict__ prm, int g0,
                          unsigned* __restrict__ maps, long long mstride,
                          int NRB, int DW, int M1, int M2, int MCS,
                          int N1, int N2, int NC, int pad, int d, int o,
                          double den, double K, long long tlo, long long thi, int fastok,
                          int* err)
{
    const int g = (int)blockIdx.z;
    const int* sp = prm + (nlm_i64)(g0 + g) * NLM_NPRM;
    const int t1 = sp[NLM_PRM_T1], t2 = sp[NLM_PRM_T2], tc = sp[NLM_PRM_TC];
    const int halve = sp[NLM_PRM_HALVE];
    const int s1 = N1 + abs(t1), s2 = N2 + abs(t2), sc = NC + tc;
    const int b1 = pad - NLM_MAX(0, t1), b2 = pad - NLM_MAX(0, t2), bc = pad - tc;
    const double* B = buf + (nlm_i64)g * bstride;
    unsigned* Mp = maps + (nlm_i64)g * mstride;
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= sc) return;
    const int y3 = bc + c;
    const int nline = s1 * s2;
    for (int li = (int)(blockIdx.y * blockDim.y + threadIdx.y); li < nline;
         li += (int)(gridDim.y * blockDim.y)) {
        const int i2 = li % s2, i1 = li / s2;
        const int y1 = b1 + i1, y2 = b2 + i2;
#define NLM_IAT3(b_, c_, dd) NLM_LDG(B + nlm_bidx(y1 + (b_) * o, y2 + (c_) * o, NRB, DW) + 8 * (y3 + (dd) * o))
        double s;
        s = nlm_dsub(NLM_IAT3(+1, +1, +1), NLM_IAT3(-1, -1, -1));
        s = nlm_dadd(s, NLM_IAT3(-1, -1, +1));
        s = nlm_dadd(s, NLM_IAT3(-1, +1, -1));
        s = nlm_dadd(s, NLM_IAT3(+1, -1, -1));
        s = nlm_dsub(s, NLM_IAT3(-1, +1, +1));
        s = nlm_dsub(s, NLM_IAT3(+1, -1, +1));
        s = nlm_dsub(s, NLM_IAT3(+1, +1, -1));
#undef NLM_IAT3
        const unsigned hi = nlm_dist_to_hi(s, den, K, tlo, thi, fastok, halve, err);
        const int m1 = y1 - (pad - d), m2 = y2 - (pad - d), mc = y3 - (pad - d);
        Mp[(((nlm_i64)m1) * M2 + m2) * MCS + mc] = hi;
    }
    (void)M1;
}

#if defined(NLM_O) && NLM_O >= 1
// ---------------------------------------------------------------------------
// Distance maps (3-D), shared-memory tiled plane sweep.  Same arithmetic as
// nlm_dist, operand by operand.  A block owns 8 rows x 32 columns of centres
// and walks a chunk of planes; the integral values it needs from one plane
// (a (8+2o) x (32+2o) slab) are loaded once into a shared ring of 2o+1 slabs:
// the slab of plane y+o is used now and again 2o planes later as plane y-o.
// About two global loads per centre instead of eight (the kernel is bound by
// L1/L2 request throughput, not by DRAM).  The next slab is prefetched into
// registers while the current plane is computed.
// Grid: x = column tiles, y = row tiles, z = shift * plane chunks.
// ---------------------------------------------------------------------------
#define NLM_TD2 (2 * NLM_O)
#ifndef NLM_RPT
#define NLM_RPT 1   /* centre rows per thread: tile = 8*RPT rows */
#endif
#define NLM_TR (8 * NLM_RPT + NLM_TD2)
#define NLM_TC (32 + NLM_TD2)
#define NLM_TSL (NLM_TR * NLM_TC)
#define NLM_TPT ((NLM_TSL + 255) / 256)
NLM_GLOBAL void __launch_bounds__(256)
nlm_dist3t(const double* __restrict__ buf, long long bstride,
           const int* __restrict__ prm, int g0,
           unsigned* __restrict__ maps, long long mstride,
           int NRB, int DW, int E2, int C, int M2, int MCS, int N1, int N2, int NC, int pad, int d,
           int chunk, int nchk,
           double den, double K, long long tlo, long long thi, int fastok, int* err
#if NLM_STREAM
           , int RP, int RM, int Mlo, int Mhi
#endif
           )
{
    __shared__ double ring[NLM_TD2 + 1][NLM_TSL];
    const int g = (int)blockIdx.z / nchk, ck = (int)blockIdx.z - g * nchk;
    const int* sp = prm + (nlm_i64)(g0 + g) * NLM_NPRM;
    const int t1 = sp[NLM_PRM_T1], t2 = sp[NLM_PRM_T2], tc = sp[NLM_PRM_TC];
    const int halve = sp[NLM_PRM_HALVE];
    const int s1 = N1 + abs(t1), s2 = N2 + abs(t2), sc = NC + tc;
    const int b1 = pad - NLM_MAX(0, t1), b2 = pad - NLM_MAX(0, t2), bc = pad - tc;
#if NLM_STREAM
    // streaming: map planes m in [Mlo, Mhi) (m = y1 - (pad - d)), integral plane
    // q in ring slot q % RP, map plane m in map-ring slot m % RM
    const int i_from = NLM_MAX(0, Mlo + (pad - d) - b1), i_to = NLM_MIN(s1, Mhi + (pad - d) - b1);
    const int p0 = i_from + ck * chunk;
    const int r0 = b2 + 8 * NLM_RPT * (int)blockIdx.y, c0 = bc + 32 * (int)blockIdx.x;
    if (p0 >= i_to || r0 >= b2 + s2 || c0 >= bc + sc) return;   // uniform
    const int p1 = NLM_MIN(i_to, p0 + chunk);
#else
    const int p0 = ck * chunk;
    const int r0 = b2 + 8 * NLM_RPT * (int)blockIdx.y, c0 = bc + 32 * (int)blockIdx.x;
    if (p0 >= s1 || r0 >= b2 + s2 || c0 >= bc + sc) return;   // uniform
    const int p1 = NLM_MIN(s1, p0 + chunk);
#endif
    const double* __restrict__ B = buf + (nlm_i64)g * bstride;
    unsigned* __restrict__ Mp = maps + (nlm_i64)g * mstride;
    const int tx = (int)threadIdx.x, ty = (int)threadIdx.y, tid = ty * 32 + tx;
    const nlm_i64 pst = (nlm_i64)NRB * DW * 8;
    // per-thread slab elements: index into the plane (or -1 outside the buffer)
    int off[NLM_TPT];
#pragma unroll
    for (int k = 0; k < NLM_TPT; ++k) {
        const int e = tid + 256 * k;
        off[k] = -1;
        if (e < NLM_TSL) {
            const int rr = r0 - NLM_O + e / NLM_TC, cc = c0 - NLM_O + e % NLM_TC;
            if (rr >= 0 && rr < E2 && cc >= 0 && cc < C) off[k] = nlm_bidx(0, rr, NRB, DW) + 8 * cc;
        }
    }
    double nx[NLM_TPT];
#define NLM_TLOAD(q)                                                                    \
    {                                                                                   \
        const double* b_ = B + (nlm_i64)NLM_RSLOT(q, RP) * pst;                         \
        _Pragma("unroll") for (int k = 0; k < NLM_TPT; ++k)                             \
            nx[k] = off[k] >= 0 ? NLM_LDG(b_ + off[k]) : 0.0;                           \
    }
#define NLM_TSTORE(slot)                                                                \
    {                                                                                   \
        _Pragma("unroll") for (int k = 0; k < NLM_TPT; ++k) {                           \
            const int e = tid + 256 * k;                                                \
            if (e < NLM_TSL) ring[slot][e] = nx[k];                                     \
        }                                                                               \
    }
    // prologue: planes y-o of the first 2o centres
    for (int ph = 0; ph < NLM_TD2; ++ph) {
        NLM_TLOAD(b1 + p0 - NLM_TD2 + ph + NLM_O)
        NLM_TSTORE(ph)
    }
    NLM_TLOAD(b1 + p0 + NLM_O)
    const int y3 = c0 + tx;
    const int sh = pad - d;
    int snew = NLM_TD2, sold = 0;
    for (int i = p0; i < p1; ++i) {
        NLM_TSTORE(snew)
        __syncthreads();
        if (i + 1 < p1) NLM_TLOAD(b1 + i + 1 + NLM_O)
#pragma unroll
        for (int rq = 0; rq < NLM_RPT; ++rq) {
            const int ty2 = ty + 8 * rq, y2 = r0 + ty2;
            if (y2 < b2 + s2 && y3 < bc + sc) {
                const double* P = ring[snew];
                const double* Q = ring[sold];
                const int ipp = (ty2 + NLM_TD2) * NLM_TC + tx + NLM_TD2, ipm = (ty2 + NLM_TD2) * NLM_TC + tx;
                const int imp = ty2 * NLM_TC + tx + NLM_TD2, imm = ty2 * NLM_TC + tx;
                // (+,+,+) - (-,-,-) + (-,-,+) + (-,+,-) + (+,-,-) - (-,+,+) - (+,-,+) - (+,+,-)
                double s;
                s = nlm_dsub(P[ipp], Q[imm]);
                s = nlm_dadd(s, Q[imp]);
                s = nlm_dadd(s, Q[ipm]);
                s = nlm_dadd(s, P[imm]);
                s = nlm_dsub(s, Q[ipp]);
                s = nlm_dsub(s, P[imp]);
                s = nlm_dsub(s, P[ipm]);
                const int y1 = b1 + i;
                Mp[(((nlm_i64)NLM_RSLOT(y1 - sh, RM)) * M2 + (y2 - sh)) * MCS + (y3 - sh)] =
                    nlm_dist_to_hi(s, den, K, tlo, thi, fastok, halve, err);
            }
        }
        __syncthreads();
        sold = (sold == NLM_TD2) ? 0 : sold + 1;
        snew = (snew == NLM_TD2) ? 0 : snew + 1;
    }
#undef NLM_TLOAD
#undef NLM_TSTORE
}
#undef NLM_TD2
#undef NLM_TR
#undef NLM_TC
#undef NLM_TSL
#undef NLM_TPT
#undef NLM_RPT
#endif  // NLM_O

#endif  // NLM_KIND_AUX3

#if defined(NLM_KIND_AUX) && defined(NLM_KIND_AUX3)
// padded image gather into the diagonal-blocked layout, 2-D: channel ch is
// plane ch (P2(ch, r, c) = nlm_pidx(ch, r) + 32 c)
template <typename T>
NLM_DEV void nlm_pad2_gather(const T* __restrict__ src, nlm_pt* __restrict__ P,
                             const int* __restrict__ ixr, const int* __restrict__ ixc,
                             int E2, int C, int SC, int nch, int PRB, int PDW)
{
    const nlm_i64 total = (nlm_i64)E2 * C * nch;
    for (nlm_i64 i = (nlm_i64)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (nlm_i64)gridDim.x * blockDim.x) {
        const int ch = (int)(i % nch);
        const nlm_i64 l = i / nch;
        const int c = (int)(l % C), r = (int)(l / C);
        const nlm_i64 s = ((nlm_i64)ixr[r] * SC + ixc[c]) * nch + ch;
        P[nlm_pidx(ch, r, PRB, PDW) + 32 * c] = nlm_as_pt(src[s]);
    }
}
NLM_GLOBAL void nlm_pad2_f32(const float* __restrict__ src, nlm_pt* __restrict__ P,
                             const int* __restrict__ ixr, const int* __restrict__ ixc,
                             int E2, int C, int SC, int nch, int PRB, int PDW)
{ nlm_pad2_gather<float>(src, P, ixr, ixc, E2, C, SC, nch, PRB, PDW); }
NLM_GLOBAL void nlm_pad2_f64(const double* __restrict__ src, nlm_pt* __restrict__ P,
                             const int* __restrict__ ixr, const int* __restrict__ ixc,
                             int E2, int C, int SC, int nch, int PRB, int PDW)
{ nlm_pad2_gather<double>(src, P, ixr, ixc, E2, C, SC, nch, PRB, PDW); }

#if defined(NLM_O2)
// ---------------------------------------------------------------------------
// Distance maps (2-D) from the diagonal-blocked integral, shared-memory tile:
// a block computes 32 x 32 centres from one (32+2o) x (32+2o) tile of the
// integral (about 1.4 global loads per centre instead of 4).  Arithmetic
// identical to nlm_dist.  Grid: x = column tiles, y = row tiles, z = shift.
// ---------------------------------------------------------------------------
#define NLM_T2W (32 + 2 * NLM_O2)
NLM_GLOBAL void __launch_bounds__(256)
nlm_dist2t(const double* __restrict__ buf, long long bstride,
           const int* __restrict__ prm, int g0,
           unsigned* __restrict__ maps, long long mstride,
           int NRB, int DW, int E2, int C, int MCS, int N2, int NC, int pad, int d,
           double den, double K, long long tlo, long long thi, int fastok, int* err)
{
    __shared__ double tile[NLM_T2W * NLM_T2W];
    const int g = (int)blockIdx.z;
    const int* sp = prm + (nlm_i64)(g0 + g) * NLM_NPRM;
    const int t2 = sp[NLM_PRM_T2], tc = sp[NLM_PRM_TC];
    const int halve = sp[NLM_PRM_HALVE];
    const int s2 = N2 + abs(t2), sc = NC + tc;
    const int b2 = pad - NLM_MAX(0, t2), bc = pad - tc;
    const int r0 = b2 + 32 * (int)blockIdx.y, c0 = bc + 32 * (int)blockIdx.x;
    if (r0 >= b2 + s2 || c0 >= bc + sc) return;                // uniform
    const double* __restrict__ B = buf + (nlm_i64)g * bstride;
    unsigned* __restrict__ Mp = maps + (nlm_i64)g * mstride;
    const int tx = (int)threadIdx.x, ty = (int)threadIdx.y, tid = ty * 32 + tx;
    for (int e = tid; e < NLM_T2W * NLM_T2W; e += 256) {
        const int rr = r0 - NLM_O2 + e / NLM_T2W, cc = c0 - NLM_O2 + e % NLM_T2W;
        tile[e] = (rr >= 0 && rr < E2 && cc >= 0 && cc < C) ? NLM_LDG(B + nlm_bidx(0, rr, NRB, DW) + 8 * cc) : 0.0;
    }
    __syncthreads();
    const int sh = pad - d;
    const int y3 = c0 + tx;
#pragma unroll
    for (int rq = 0; rq < 4; ++rq) {
        const int ty2 = ty + 8 * rq, y2 = r0 + ty2;
        if (y2 < b2 + s2 && y3 < bc + sc) {
            const double* T = tile + ty2 * NLM_T2W + tx;
            // nlm_dist 2-D: (+,+) + (-,-) - (-,+) - (+,-)
            double s = nlm_dadd(T[2 * NLM_O2 * NLM_T2W + 2 * NLM_O2], T[0]);
            s = nlm_dsub(s, T[2 * NLM_O2]);
            s = nlm_dsub(s, T[2 * NLM_O2 * NLM_T2W]);
            Mp[(nlm_i64)(y2 - sh) * MCS + (y3 - sh)] = nlm_dist_to_hi(s, den, K, tlo, thi, fastok, halve, err);
        }
    }
}
#undef NLM_T2W
#endif  // NLM_O2
#endif  // AUX && AUX3

#if defined(NLM_KIND_INT2)
// ---------------------------------------------------------------------------
// Integral image (2-D, any channels) of one shift per CTA, swept over the
// whole region.  Lanes = rows: the rows of the region are cut into blocks of
// 32, handled round-robin by the W warps; block b starts at step b*DL and
// lane i of it processes column c at step b*DL + c + i (DL >= 32 + K + 1 and
// W*DL >= CE, so a warp has finished block b before it starts block b + W).
//   row neighbour (r-1, c): lane i-1 one step earlier -> shuffle; lane 0:
//   lane 31 of the previous block (previous warp), DL - 31 steps earlier ->
//   small shared ring per warp indexed by column modulo RS, double-buffered
//   by block parity (a warp's next block b + W starts writing while lane 0 of
//   block b + 1 may still be reading the last columns of block b).
// Barrier every K steps.  Recurrence in exactly scikit-image's order; the
// row and column faces are zero (2-D never reads stale rows).
// Image layout: channel ch is plane ch of the diagonal-blocked layout
// (nlm_pidx(ch, r) + 32 c); integral: nlm_bidx(0, r) + 8 c.
// ---------------------------------------------------------------------------
#ifndef NLM_MINB
#define NLM_MINB 1
#endif
#ifndef NLM_L
#define NLM_L 4
#endif
#if NLM_L % NLM_K
#error "NLM_L must be a multiple of K"
#endif
NLM_GLOBAL void __launch_bounds__(NLM_W * 32, NLM_MINB)
nlm_int2(const nlm_pt* __restrict__ P, double* __restrict__ buf, long long bstride,
         const int* __restrict__ prm, int g0, int PRB, int PDW, int NRB, int DW,
         int RS, int DL, double nvar)
{
    NLM_EXTERN_SHARED(double, ring);                           // [2][W][RS]
    const int lane = (int)(threadIdx.x & 31), w = (int)(threadIdx.x >> 5);
    const int* sp = prm + (nlm_i64)(g0 + (int)blockIdx.x) * NLM_NPRM;
    const int tr = sp[NLM_PRM_T2], tc = sp[NLM_PRM_TC];
    const int lo = sp[NLM_PRM_LO2], hi = sp[NLM_PRM_HI2], CE = sp[NLM_PRM_CE];
    const int nblk = (hi - lo + 31) / 32;
    const int period = NLM_W * DL;                             // a warp's block-to-block period
    const int total = (nblk - 1) * DL + CE + 31;
    const int nchunk = (total + NLM_L - 1) / NLM_L;
    double* const B = buf + (nlm_i64)blockIdx.x * bstride;
    const unsigned FULL = 0xFFFFFFFFu;
    const int pstride = PRB * PDW * 32;                        // channel plane of the image

    // cursor: block b (of this warp), column c within the block period
    struct cur2 { int b, c, val, rf, ia, ib, io; };
    auto set = [&](cur2& q) {
        const int r = lo + 32 * q.b + lane;
        q.val = q.b < nblk && r < hi;
        q.rf = (r == lo);
        q.ia = q.ib = q.io = 0;
        if (q.val) {
            q.ia = nlm_pidx(0, r, PRB, PDW);
            q.ib = nlm_pidx(0, r + tr, PRB, PDW) + 32 * tc;
            q.io = nlm_bidx(0, r, NRB, DW);
        }
    };
    cur2 cur;
    cur.b = w; cur.c = -(lane + w * DL);
    set(cur);
    cur2 pf = cur;
#define NLM_ADV2(q) { if (++(q).c == period) { (q).c = 0; (q).b += NLM_W; set(q); } }
    nlm_pt sa[NLM_L][NLM_NCH], sb[NLM_L][NLM_NCH];
#define NLM_LOAD2(j)                                                                         \
    {                                                                                        \
        const bool on = pf.val && pf.c >= 1 && pf.c < CE;                                    \
        _Pragma("unroll") for (int ch = 0; ch < NLM_NCH; ++ch) {                             \
            sa[j][ch] = NLM_LDG(P + (on ? ch * pstride + pf.ia + 32 * pf.c : 0));            \
            sb[j][ch] = NLM_LDG(P + (on ? ch * pstride + pf.ib + 32 * pf.c : 0));            \
        }                                                                                    \
        NLM_ADV2(pf)                                                                         \
    }
#pragma unroll
    for (int j = 0; j < NLM_L; ++j) NLM_LOAD2(j)
    double own = 0.0, Xp = 0.0;
    const int wu = (w == 0) ? NLM_W - 1 : w - 1;                         // warp of block b - 1
    for (int m = 0; m < nchunk; ++m) {
#pragma unroll
        for (int j = 0; j < NLM_L; ++j) {
            nlm_pt av[NLM_NCH], bv[NLM_NCH];
#pragma unroll
            for (int ch = 0; ch < NLM_NCH; ++ch) { av[ch] = sa[j][ch]; bv[ch] = sb[j][ch]; }
            NLM_LOAD2(j)
            const bool act = cur.val && cur.c >= 0 && cur.c < CE;
            const int cc = act ? cur.c : 0;
            double X = __shfl_up_sync(FULL, own, 1);                       // I[r-1][c]
            if (lane == 0) X = ring[((((cur.b - 1) / NLM_W) & 1) * NLM_W + wu) * RS + cc % RS];
            if (cur.rf) X = 0.0;
            double v = 0.0;
            if (act && cur.c > 0) {
                double D = 0.0;
#pragma unroll
                for (int ch = 0; ch < NLM_NCH; ++ch) {
                    const double t = nlm_dsub(nlm_f2d(av[ch]), nlm_f2d(bv[ch]));
                    D = (ch == 0) ? nlm_dmul(t, t) : nlm_dadd(D, nlm_dmul(t, t));
                }
#if NLM_VAR
                D = nlm_dsub(D, nvar);
#endif
                v = nlm_dadd(D, X);
                v = nlm_dadd(v, own);
                v = nlm_dsub(v, Xp);
            }
            if (lane == 31 && act) ring[(((cur.b / NLM_W) & 1) * NLM_W + w) * RS + cc % RS] = v;
            if (act) B[cur.io + 8 * cur.c] = v;
            own = v; Xp = X;
            __syncwarp();
            NLM_ADV2(cur)
            if ((j + 1) % NLM_K == 0) __syncthreads();
        }
    }
#undef NLM_LOAD2
#undef NLM_ADV2
}
#endif  // NLM_KIND_INT2
"""

# no FMA contraction, IEEE division/sqrt: required for exactness.  Flush-to-zero is
# not set here: CuPy appends -ftz=true to every compilation anyway (the float32
# arithmetic is written as PTX without .ftz, see nlm_radd & co.), and passing a
# second --ftz makes older NVRTC builds (e.g. the 12.6 one PyTorch loads into the
# process) fail with "--ftz defined more than once".
_NVRTC_OPTIONS = ("--fmad=false", "--prec-div=true", "--prec-sqrt=true")
_kernel_cache = {}
_cache_lock = threading.Lock()


def _kernel(defines, name):
    key = (defines, name)
    k = _kernel_cache.get(key)
    if k is None:
        with _cache_lock:
            k = _kernel_cache.get(key)
            if k is None:
                cp = _cupy()
                head = "".join(f"#define {a} {b}\n" for a, b in defines)
                # CuPy writes the source with the OS code page (cp1252 on Windows):
                # keep it pure ASCII.
                code = (head + _CUDA_SOURCE).encode("ascii", "replace").decode("ascii")
                k = cp.RawKernel(code, name, options=_NVRTC_OPTIONS)
                _kernel_cache[key] = k
    return k


def _launch(defines, name, grid, block, args, shared_mem=0):
    _kernel(defines, name)(tuple(int(g) for g in grid), tuple(int(b) for b in block),
                           tuple(args), shared_mem=int(shared_mem))


_I32 = np.int32
_I64 = np.int64
_F64 = np.float64

# ---------------------------------------------------------------------------
#                              device information
# ---------------------------------------------------------------------------
_dev_cache = {}
# FP64 lanes per SM by compute capability (NVIDIA CUDA programming guide)
_FP64_LANES = {(6, 0): 32, (6, 1): 4, (6, 2): 4, (7, 0): 32, (7, 2): 32, (7, 5): 2,
               (8, 0): 32, (8, 6): 2, (8, 7): 2, (8, 9): 2, (9, 0): 64,
               (10, 0): 64, (10, 3): 64, (11, 0): 2, (12, 0): 2, (12, 1): 2}
# resident blocks per SM (fallback when the driver does not report it)
_MAX_BLOCKS_SM = {(5, 0): 32, (5, 2): 32, (5, 3): 32, (6, 0): 32, (6, 1): 32, (6, 2): 32,
                  (7, 0): 32, (7, 2): 32, (7, 5): 16, (8, 0): 32, (8, 6): 16, (8, 7): 16,
                  (8, 9): 24, (9, 0): 32, (10, 0): 32, (12, 0): 32}


def _device_info():
    cp = _cupy()
    dev_id = cp.cuda.Device().id
    info = _dev_cache.get(dev_id)
    if info is None:
        p = cp.cuda.runtime.getDeviceProperties(dev_id)
        name = p.get("name", b"?")
        if isinstance(name, bytes):
            name = name.decode(errors="ignore").rstrip("\x00")
        cc = (int(p.get("major", 6)), int(p.get("minor", 1)))
        sms = int(p.get("multiProcessorCount", 1))
        clock_khz = int(p.get("clockRate", 1500000))
        lanes = _FP64_LANES.get(cc, 2 if cc[0] >= 7 else 4)
        max_blocks = int(p.get("maxBlocksPerMultiProcessor", 0)) or _MAX_BLOCKS_SM.get(cc, 16)
        info = dict(id=dev_id, name=name, cc=cc, sms=sms,
                    smem_block=int(p.get("sharedMemPerBlock", 48 * 1024)),
                    smem_sm=int(p.get("sharedMemPerMultiprocessor", 0)) or 64 * 1024,
                    regs_sm=int(p.get("regsPerMultiprocessor", 0)) or 65536,
                    max_blocks_sm=max_blocks,
                    threads_sm=int(p.get("maxThreadsPerMultiProcessor", 2048)),
                    clock_khz=clock_khz, fp64_lanes_sm=lanes,
                    fp64_peak=2.0 * sms * lanes * clock_khz * 1e3,  # FMA = 2 flops
                    fp64_ops_per_s=float(sms * lanes) * clock_khz * 1e3)
        _dev_cache[dev_id] = info
    return info


_pool = None


def _lib_pool():
    """The library's own CuPy memory pool, used for every temporary buffer.  No
    caller array ever lives in it, so its cached free blocks are always reusable
    (no fragmentation by arrays the caller keeps, e.g. previous results) and are
    kept between calls (no re-allocation cost)."""
    global _pool
    if _pool is None:
        _pool = _cupy().cuda.MemoryPool()
    return _pool


def _in_private_pool(fn, *args, **kwargs):
    """Run ``fn`` with the library's pool as allocator; a CuPy result is copied
    into the caller's allocator (device-to-device, a few ms) so that it does not
    pin memory of the library's pool."""
    cp = _cupy()
    user_alloc = cp.cuda.get_allocator()
    try:
        dpool = cp.get_default_memory_pool()
        if dpool.free_bytes():              # unused cache of the default pool: give it back
            dpool.free_all_blocks()
    except Exception:  # pragma: no cover
        pass
    with cp.cuda.using_allocator(_lib_pool().malloc):
        r = fn(*args, **kwargs)
    if _is_cupy(r):
        with cp.cuda.using_allocator(user_alloc):
            r = r.copy()
    return r


def _free_device_bytes():
    """Device memory the library's next allocations can use: free device memory
    plus the free blocks cached by the library's own pool."""
    cp = _cupy()
    return cp.cuda.runtime.memGetInfo()[0] + _lib_pool().free_bytes()


def _probe_conversions():
    """Diagnostic: compares the GPU's hardware float<->double conversions with
    the bitwise ones used by the kernels, on subnormal and special values.
    Returns {'f2d_hw_exact', 'f2d_int_exact', 'd2f_hw_exact', 'd2f_int_exact'}."""
    cp = _cupy()
    f = np.array([1e-40, -1e-40, 1.4e-45, -1.4e-45, 1.17e-38, 0.0, -0.0, 3e38, 1.5, -np.inf],
                 dtype=np.float32)
    dd = np.array([-7.1e-46, 7.0e-46, 1e-40, -3e-39, 1.1754942e-38, 1e-46, 3.4028235e38,
                   3.5e38, -0.0, 0.1], dtype=np.float64)
    n = len(f)
    outs = [cp.zeros(n, np.float64), cp.zeros(n, np.float64), cp.zeros(n, np.float32),
            cp.zeros(n, np.float32)]
    _launch((("NLM_KIND_AUX", 1), ("NLM_NDIM", 2), ("NLM_NCH", 1), ("NLM_PF32", 1)),
            "nlm_probe", (1,), (32,), (cp.asarray(f), cp.asarray(dd), *outs, _I32(n)))
    ref_f2d = f.astype(np.float64).view(np.uint64)
    with np.errstate(over="ignore"):
        ref_d2f = dd.astype(np.float32).view(np.uint32)
    got = [cp.asnumpy(o) for o in outs]
    return dict(f2d_hw_exact=bool(np.array_equal(got[0].view(np.uint64), ref_f2d)),
                f2d_int_exact=bool(np.array_equal(got[1].view(np.uint64), ref_f2d)),
                d2f_hw_exact=bool(np.array_equal(got[2].view(np.uint32), ref_d2f)),
                d2f_int_exact=bool(np.array_equal(got[3].view(np.uint32), ref_d2f)))


_last_info = {}


def last_run_info():
    """Statistics of the most recent call: device, configuration, timing, the
    number of FP64 operations scikit-image's algorithm requires for that call
    and the achieved fraction of the device's theoretical FP64 throughput."""
    return dict(_last_info)


# ---------------------------------------------------------------------------
#                       FAST MODE (Froment / Darbon et al.)
# ---------------------------------------------------------------------------
_EXP_A = struct.unpack("<d", struct.pack("<Q", 0x41371547652B82FE))[0]
NPRM = 20
(PRM_T0, PRM_T1, PRM_T2, PRM_TC, PRM_LO0, PRM_LO1, PRM_LO2, PRM_HI0, PRM_HI1, PRM_HI2,
 PRM_CE, PRM_NB, PRM_NT0, PRM_NT1, PRM_NT2, PRM_STEPS, PRM_ARCH, PRM_AMIN, PRM_HALVE,
 PRM_ORDER) = range(NPRM)

# candidate line tiles (T0, T1, T2) over the (time, plane, row) line slots
# (T0, T1, T2[, S]): S = shifts (consecutive in t_col) processed together per thread
_TILES = {2: [(1, 1, 64), (1, 1, 32), (1, 1, 128), (1, 1, 64, 4), (1, 1, 32, 4), (1, 1, 64, 2),
              (1, 1, 32, 2)],
          3: [(1, 8, 8), (1, 4, 8), (1, 8, 16), (1, 16, 16), (1, 8, 8, 2), (1, 4, 8, 2),
              (1, 8, 16, 2)],
          4: [(2, 2, 8), (1, 4, 8), (2, 4, 8), (4, 4, 8)]}
_RING = {2: 2, 3: 3, 4: 4}
_PUB_OVERRIDE = None     # testing hook
_INT_EXTRA_DEFINES = ()  # diagnostics hook (diagnose()): extra defines of the integral kernel


def _pub_for(geo):
    """Wavefront steps between progress publications of a tile (each costs a
    memory fence): fewer for short lines, where the pipeline lag matters more."""
    if _PUB_OVERRIDE is not None:
        return int(_PUB_OVERRIDE)
    return 4
_KMAX = 64          # NLM_KMAX of the accumulation kernel
_WB_STEPS = 4       # write-back interval of the staged-store integral kernel (= NLM_PUB then)
_GMAX = 64
_REGS_EST = {2: 64, 3: 96, 4: 128}   # register estimate of the integral kernel (planning only)
_PROFILE = os.environ.get("NLM_CUDA_PROFILE", "0").strip() not in ("", "0")
_ONLINE_TUNE = os.environ.get("NLM_CUDA_AUTOTUNE", "1").strip() not in ("", "0")
_TUNE_VERSION = "v10"
_TUNE_MIN_SECONDS = 0.05     # online tuning only when the integral pass is estimated longer
_TUNE_TRIAL_SECONDS = 0.004  # target duration of one timed trial


def set_profiling(enabled=True):
    """Per-kernel timing for the following fast-mode calls (see last_run_info()
    ["profile"]).  Kernels are serialised while profiling, so total run time
    is somewhat longer than in normal (overlapped) operation."""
    global _PROFILE
    _PROFILE = bool(enabled)


def _dbits(x):
    return struct.unpack("<q", struct.pack("<d", x))[0]


def _round_up(x, m):
    return (x + m - 1) // m * m


def _shift_list(nd, d):
    rng = [range(-d, d + 1)] * (nd - 1) + [range(0, d + 1)]
    return list(itertools.product(*rng))


def _shift_order(t):
    for v in t:
        if v != 0:
            return 1 if v > 0 else -1
    return 0


class _FastGeometry:
    """Everything about a fast-mode call that does not depend on the tile shape."""

    def __init__(self, nd, spatial, nch, s, d, o, pad, pf32=False):
        self.nd, self.nch, self.s, self.d, self.o, self.pad = nd, nch, s, d, o, pad
        self.pf32 = bool(pf32)
        self.N = list(spatial)                       # crop (= input) sizes
        self.E = [n + 2 * pad for n in spatial]      # padded extents
        self.C = self.E[-1]
        lines = self.E[:-1]
        self.Eslot = [1] * (3 - len(lines)) + lines  # extents of line slots 0..2
        self.Nslot = [1] * (3 - len(lines)) + self.N[:-1]
        self.NC = self.N[-1]
        self.CS = _round_up(self.C + 12, 4)          # integral & padded column stride
        self.shifts = _shift_list(nd, d)
        self.natural = nd == 4
        self.archive = nd == 3 and d >= 2
        self.Mslot = [1] * (3 - (nd - 1)) + [n + 2 * d for n in self.N[:-1]]
        self.MCS = self.NC + d
        self.map_elems = self.Mslot[0] * self.Mslot[1] * self.Mslot[2] * self.MCS
        self.NL = self.Eslot[0] * self.Eslot[1] * self.Eslot[2]   # lines of a buffer
        self.buf_elems = self.NL * self.CS
        self.ncrop = int(np.prod(self.N))
        # per shift: integral voxels and distance-box voxels (work measures)
        self.vox_int, self.vox_box = [], []
        for t in self.shifts:
            ts, tc, lo, hi, ce = self.region(t)
            v = ce - 1
            for k in range(3):
                v *= max(0, hi[k] - lo[k])
            self.vox_int.append(max(0, v))
            b = self.NC + tc
            for k in range(3 - (nd - 1), 3):
                b *= self.Nslot[k] + abs(ts[k])
            self.vox_box.append(b)

    def slot_shift(self, t):
        line = list(t[:-1])
        return [0] * (3 - len(line)) + line, t[-1]

    def region(self, t):
        ts, tc = self.slot_shift(t)
        lo, hi = [], []
        for k in range(3):
            if k < 3 - (self.nd - 1):
                lo.append(0); hi.append(1)
            else:
                n = self.Eslot[k]
                lo.append(max(1, -ts[k])); hi.append(min(n, n - ts[k]))
        return ts, tc, lo, hi, self.C - tc

    def int_terms(self, var_on):
        terms = {2: 3, 3: 7, 4: 15}[self.nd]
        return 3 * self.nch - 1 + terms + (1 if var_on else 0)

    def shift_tables(self):
        """Per-shift map / padded-image address deltas and visiting order (acc kernel)."""
        n = len(self.shifts)
        dm = np.empty(n, dtype=np.int64)
        dp = np.empty(n, dtype=np.int64)
        od = np.empty(n, dtype=np.int32)
        M1, M2 = self.Mslot[1], self.Mslot[2]
        E1, E2 = self.Eslot[1], self.Eslot[2]
        for i, t in enumerate(self.shifts):
            ts, tc = self.slot_shift(t)
            dm[i] = ((ts[0] * M1 + ts[1]) * M2 + ts[2]) * self.MCS + tc
            dp[i] = (((ts[0] * E1 + ts[1]) * E2 + ts[2]) * self.CS + tc) * self.nch
            od[i] = _shift_order(t)
        return dm, dp, od


def _warp_skew_span(tile):
    """Average spread of the wavefront skew inside one warp of the tile."""
    T0, T1, T2 = tile
    n = T0 * T1 * T2
    spans = []
    for w0 in range(0, n, 32):
        sk = [t // (T1 * T2) + (t // T2) % T1 + t % T2 for t in range(w0, min(n, w0 + 32))]
        spans.append(max(sk) - min(sk))
    return sum(spans) / len(spans)


class _TileConfig:
    """Integral-kernel configuration (T0, T1, T2[, S[, PREF[, MINB[, WB[, PST]]]]]):
    tile of lines, shifts per thread, prefetch of producer-tile neighbours one
    step ahead, minimum resident blocks per SM requested from the compiler,
    write-back staging (0 = each thread stores its own blocks), staged
    coalesced padded-image loads (needs write-back and a single channel)."""

    def __init__(self, geo, tile):
        tile = tuple(int(x) for x in tile)
        self.S = tile[3] if len(tile) > 3 else 1
        self.pref = tile[4] if len(tile) > 4 else 0
        self.minb = max(1, tile[5]) if len(tile) > 5 else 1
        self.wb = _WB_STEPS if (len(tile) > 6 and tile[6]) else 0
        self.pst = 1 if (len(tile) > 7 and tile[7] and self.wb and geo.nch == 1) else 0
        if geo.natural:
            self.S = 1          # 4-D: one shift at a time (single buffer semantics)
            self.pref = 0       # (stale-face reads must not be moved in time)
        t = tile[:3]
        if self.S > 1 or self.pref or self.minb > 1 or self.wb:
            t += (self.S,)
        if self.pref or self.minb > 1 or self.wb:
            t += (self.pref,)
        if self.minb > 1 or self.wb:
            t += (self.minb,)
        if self.wb:
            t += (1,)
        if self.pst:
            t += (1,)
        self.tile = t
        self.occ = None         # measured: blocks/SM, registers, spill bytes
        T0, T1, T2 = tile[:3]
        self.lines = (T0, T1, T2)
        self.nthreads = T0 * T1 * T2
        self.skewmax = (T0 - 1) + (T1 - 1) + (T2 - 1)
        if self.wb:      # same layout as NLM_RIDX in the kernel (padded, W slots)
            ntp = self.nthreads + 1
            rss0 = self.S * 4 * ntp
            rss = rss0 + (4 - rss0 % 16) % 16
            self.ring_bytes = self.wb * rss * 8
            if self.pst:
                self.ring_bytes += 2 * self.wb * ntp * 4 * (4 if geo.pf32 else 8)
        else:
            self.ring_bytes = _RING[geo.nd] * self.S * self.nthreads * 4 * 8
        self._groups = {}
        prm = np.zeros((len(geo.shifts), NPRM), dtype=np.int32)
        gmax = [1, 1, 1]
        d = geo.d
        for i, t in enumerate(geo.shifts):
            ts, tc, lo, hi, ce = geo.region(t)
            nb = (ce + 3) // 4
            nt = [max(0, (hi[k] - lo[k] + self.lines[k] - 1) // self.lines[k]) for k in range(3)]
            gmax = [max(a, b) for a, b in zip(gmax, nt)]
            r = prm[i]
            r[PRM_T0:PRM_T2 + 1] = ts
            r[PRM_TC] = tc
            r[PRM_LO0:PRM_LO2 + 1] = lo
            r[PRM_HI0:PRM_HI2 + 1] = hi
            r[PRM_CE] = ce
            r[PRM_NB] = nb
            r[PRM_NT0:PRM_NT2 + 1] = nt
            r[PRM_STEPS] = nb + self.skewmax
            if geo.archive:
                tp, tr = ts[1], ts[2]
                r[PRM_ARCH] = 1 if (tr <= -2 and tp > -d) else 0
                r[PRM_AMIN] = max(1, 1 - tp)
            r[PRM_HALVE] = 1 if tc == 0 else 0
            r[PRM_ORDER] = _shift_order(t)
        self.prm_host = prm
        self.grid = gmax
        # tiles sorted by diagonal (a0 + a1 + a2)
        coords = sorted(itertools.product(*[range(g) for g in gmax]), key=lambda a: (sum(a), a))
        diag = np.array([sum(a) for a in coords], dtype=np.int64)
        ndiag = int(diag.max()) + 1 if len(coords) else 0
        dcnt = np.bincount(diag, minlength=ndiag).astype(np.int32)
        cum = np.zeros(ndiag + 1, dtype=np.int32)
        cum[1:] = np.cumsum(dcnt)
        self.tiles_host = np.array(coords, dtype=np.int32).reshape(-1)
        self.dcnt_host, self.cum_host, self.doff_host = dcnt, cum, cum[:-1].copy()
        self.ndiag = ndiag
        self.ntiles = len(coords)
        self.uploaded = False

    def upload(self, cp):
        if not self.uploaded:
            self.prm = cp.asarray(self.prm_host.reshape(-1))
            self.tiles = cp.asarray(self.tiles_host)
            self.dcnt = cp.asarray(self.dcnt_host)
            self.cum = cp.asarray(self.cum_host)
            self.doff = cp.asarray(self.doff_host)
            self.uploaded = True

    def defines(self, geo, var_on, persist=0):
        T0, T1, T2 = self.lines
        return (("NLM_KIND_INT", 1), ("NLM_NDIM", geo.nd), ("NLM_NCH", geo.nch),
                ("NLM_VAR", 1 if var_on else 0), ("NLM_NATURAL", 1 if geo.natural else 0),
                ("NLM_PF32", 1 if geo.pf32 else 0),
                ("NLM_T0", T0), ("NLM_T1", T1), ("NLM_T2", T2), ("NLM_PUB", self.wb or _pub_for(geo)),
                ("NLM_RING", _RING[geo.nd]), ("NLM_S", self.S), ("NLM_PREF", self.pref),
                ("NLM_MINB", self.minb), ("NLM_WB", self.wb), ("NLM_PST", self.pst),
                ("NLM_PERSIST", 1 if persist else 0)) + tuple(_INT_EXTRA_DEFINES)

    def variant(self, geo, pref=None, minb=None, wb=None, pst=None):
        t = self.lines + (self.S, self.pref if pref is None else pref,
                          self.minb if minb is None else minb,
                          (1 if self.wb else 0) if wb is None else wb,
                          self.pst if pst is None else pst)
        return _TileConfig(geo, t)

    def fits(self, dev):
        """Dynamic shared memory (ring, staging) within the per-block limit."""
        return self.ring_bytes + 256 <= dev["smem_block"]

    def fitted(self, geo, dev):
        """This configuration, or the nearest one that fits in shared memory:
        drop image staging, then write-back staging."""
        c = self
        if not c.fits(dev) and c.pst:
            c = c.variant(geo, pst=0)
        if not c.fits(dev) and c.wb:
            c = c.variant(geo, wb=0)
        return c

    def limits(self, dev):
        """Blocks/SM allowed by threads, block slots and shared memory (not registers)."""
        return min(dev["threads_sm"] // self.nthreads, dev["max_blocks_sm"],
                   dev["smem_sm"] // (self.ring_bytes + 1024))

    def measure(self, geo, dev, var_on):
        """Compile and query the driver for the real occupancy of this kernel."""
        if self.occ is None:
            self.occ = _kernel_occupancy(self.defines(geo, var_on), "nlm_int",
                                         self.nthreads, self.ring_bytes)
        return self.occ

    def avg_parallel_tiles(self, geo):
        """Average number of simultaneously runnable tiles of one shift."""
        T = self.lines
        lines = [geo.Eslot[k] - 1 if T[k] > 1 or geo.Eslot[k] > 1 else 1 for k in range(3)]
        nt = [max(1, (lines[k] + T[k] - 1) // T[k]) for k in range(3)]
        nb = (geo.C + 3) // 4
        depth = sum(lines[k] for k in range(3) if geo.Eslot[k] > 1) + nb
        life = nb + self.skewmax
        return max(1.0, nt[0] * nt[1] * nt[2] * life / max(depth, 1))

    def blocks_per_sm(self, geo, dev):
        if self.occ is not None:
            return max(1, self.occ["blocks_per_sm"])
        lim = min(dev["threads_sm"] // self.nthreads, dev["max_blocks_sm"],
                  dev["regs_sm"] // (int(_REGS_EST[geo.nd] * (1 + 0.6 * (self.S - 1))) * self.nthreads),
                  dev["smem_sm"] // (self.ring_bytes + 1024))
        return max(1, lim)

    def model_cost(self, geo, dev, G):
        """Relative cost of the integral pass per useful voxel (lower is better):
        lanes idle in the wavefront skew of each warp, lanes without a line in
        edge tiles, neighbour fetches crossing tile faces, and unfilled SMs."""
        nb = max(1, (geo.C + 3) // 4)
        warp_eff = nb / (nb + _warp_skew_span(self.lines))
        used = tot = 0
        for r in self.prm_host:
            v = 1
            for k in range(3):
                v *= max(0, int(r[PRM_HI0 + k]) - int(r[PRM_LO0 + k]))
            used += v
            tot += int(r[PRM_NT0]) * int(r[PRM_NT1]) * int(r[PRM_NT2]) * self.nthreads
        edge_eff = used / tot if tot else 1.0
        boundary = sum(1.0 / self.lines[k] for k in range(3) if geo.Eslot[k] > 1)
        slots = dev["sms"] * self.blocks_per_sm(geo, dev)
        fill = min(1.0, (G / self.S) * self.avg_parallel_tiles(geo) / slots)
        # per-step overhead (loads, sync, addressing) is shared by the S shifts
        amort = 0.5 + 0.5 / self.S
        return amort * (1.0 + 0.3 * boundary) / (warp_eff * max(edge_eff, 1e-3) * max(fill, 1e-3))

    def groups(self, geo, g0, gs):
        """Groups of <= S consecutive shifts of [g0, g0+gs) that differ only in t_col:
        flat int32 [first, count, first, count, ...]."""
        key = (g0, gs)
        r = self._groups.get(key)
        if r is None:
            out = []
            i = g0
            while i < g0 + gs:
                n = 1
                while (n < self.S and i + n < g0 + gs
                       and geo.shifts[i + n][:-1] == geo.shifts[i][:-1]
                       and geo.shifts[i + n][-1] == geo.shifts[i][-1] + n):
                    n += 1
                out += [i, n]
                i += n
            r = np.array(out, dtype=np.int32)
            self._groups[key] = r
        return r


class _Plan:
    def __init__(self, cfgs, G, K, nbuf, source, tune):
        self.cfgs, self.G, self.K, self.nbuf, self.source, self.tune = cfgs, G, K, nbuf, source, tune
        self.dist = None        # distance-kernel variant (0 classic, 1 plane sweep); None = not tuned
        self.cap = None         # persistent integral CTAs per SM (0 = one CTA per tile); None = not tuned


_DIST_OVERRIDE = None   # testing hook: force the distance-kernel variant (0 or 1)
_DIST_CHUNK = 64        # outer-axis steps per thread of the plane-sweep distance kernel
_CAP_OVERRIDE = None    # testing hook: force the persistent-CTA cap (0 = off)
# Persistent integral CTAs (capped grid) are exact and available through
# _CAP_OVERRIDE, but measured no reliable gain on the GTX 1080 Ti, so the
# cross-call exploration of the cap is off by default.
_CAP_EXPLORE = os.environ.get("NLM_CUDA_PERSIST_TUNE", "0") == "1"
_CAP_MIN_SECONDS = 0.05 # cap exploration only for calls at least this long


_force_config = None   # testing/benchmarking hook: (tile, G, K[, nbuf])


def _plan_fast(geo, dev, img_bytes, override=None, allow_tune=True):
    """Choose tile shape(s), concurrent shifts G, accumulation group K and the
    number of integral buffer sets (2 = integral of batch b+1 overlaps the
    distance/accumulation of batch b).
    Priority: explicit override > tuned entry for this GPU/problem class >
    analytic model (then refined online by timing the best candidates)."""
    nsh = len(geo.shifts)
    pbytes = 4 if geo.pf32 else 8
    fixed = (geo.buf_elems * geo.nch * pbytes + 512    # padded image (CS stride)
             + geo.ncrop * 8 * (1 + geo.nch)          # weights + result
             + img_bytes
             + (2 * (geo.d - 1) * geo.Eslot[1] * geo.CS * 8 if geo.archive else 0)
             + (64 << 20))
    budget = int(_free_device_bytes() * 0.85) - fixed
    buf_b = geo.buf_elems * 8
    map_b = geo.map_elems * 4
    if budget < buf_b + map_b:
        raise MemoryError(
            f"nlm_cuda: not enough GPU memory (need about {(fixed + buf_b + map_b) / 2**30:.2f} GiB)")

    lim = _LAUNCH_SECONDS * dev["fp64_ops_per_s"]
    # the integral kernel may share the GPU with distance/accumulation kernels
    # of the other stream: keep it at half the per-launch budget
    g_tdr = max(1, int(0.5 * lim // max(1, geo.buf_elems // geo.CS * geo.C * 10)))
    k_tdr = max(1, int(lim // max(1, geo.ncrop * (2 + 4 * geo.nch))))
    g_cap = (2 * geo.d + 1) * (geo.d + 1) if geo.archive else _GMAX   # batches never span a t_pln iteration
    g_max = 1 if geo.natural else max(1, min(nsh, _GMAX, g_tdr, g_cap))

    def fit(G, K, nbuf):
        G = max(1, min(int(G), g_max))
        while True:
            kk = max(G, min(int(K), _KMAX, nsh, max(G, k_tdr)))
            kk = max(G, kk // G * G)
            while kk > G and nbuf * G * buf_b + kk * map_b > budget:
                kk -= G
            if nbuf * G * buf_b + kk * map_b <= budget:
                return G, kk
            if G == 1:
                return None
            G -= 1

    nbufs = (1,) if geo.natural else (2, 1)
    if override is None and _force_config is not None:
        override = _force_config
    source = "override"
    if override is None:
        override = _tuned_lookup(dev, geo)
        source = "cache"
    if override is not None:
        tile, G, K = override[0], int(override[1]), int(override[2])
        if len(override) > 3 and not geo.natural:
            nb = int(override[3])
            r = fit(G, K, nb)
        else:
            nb, r = 1, fit(G, K, 1)
            if not geo.natural and r is not None and fit(G, K, 2) == r:
                nb = 2          # a second buffer set costs no parallelism: overlap
        if r is None:
            raise MemoryError("nlm_cuda: not enough GPU memory for this plan")
        plan = _Plan([_TileConfig(geo, tile).fitted(geo, dev)], r[0], r[1], nb, source, False)
        if source == "cache":
            ex = _tuned_extra.get(_tune_key(dev, geo), {})
            plan.dist = ex.get("dist")
            plan.cap = ex.get("cap")
        return plan

    cfgs = [_TileConfig(geo, t).fitted(geo, dev) for t in _TILES[geo.nd]]
    r1 = fit(g_max, _KMAX, 1)
    if r1 is None:
        raise MemoryError("nlm_cuda: not enough GPU memory")
    nb, (G, K) = 1, r1
    if not geo.natural and fit(g_max, _KMAX, 2) == r1:
        nb = 2                         # overlap only when it costs no batch size
    cfgs.sort(key=lambda c: c.model_cost(geo, dev, G))
    return _Plan(cfgs, G, K, nb, "model", allow_tune and _ONLINE_TUNE)


_NCAND = 8          # configurations timed by the online tuner


def _tuning_candidates(plan, geo, dev, var_on):
    """Online-tuning shortlist: the model's best tile shapes re-ranked with the
    driver's real occupancy of each compiled kernel, with variants -- staged
    coalesced integral stores (write-back), neighbour prefetch, and a register
    cap that admits more resident blocks per SM when registers limit them.
    (Staged image loads lost on the reference GPU; autotune() still tries them.)"""
    G = plan.G
    top = plan.cfgs[:6]
    for c in top:
        c.measure(geo, dev, var_on)
    top.sort(key=lambda c: c.model_cost(geo, dev, G))
    best = top[0]
    pf = 0 if geo.natural else 1
    one = geo.nch == 1
    out = [best.variant(geo, pref=pf, wb=1), best.variant(geo, wb=1), best]
    wbv = best.variant(geo, pref=pf, wb=1)
    wocc = wbv.measure(geo, dev, var_on)
    if wocc is not None and wocc["blocks_per_sm"] < wbv.limits(dev):
        out.append(wbv.variant(geo, minb=min(wbv.limits(dev), wocc["blocks_per_sm"] + 1)))
    if not geo.natural:
        out.append(best.variant(geo, pref=1))
    if len(top) > 1:
        out.append(top[1].variant(geo, pref=pf, wb=1))
        out.append(top[1])
    occ = best.occ
    if occ is not None and occ["blocks_per_sm"] < best.limits(dev):
        nb = min(best.limits(dev), occ["blocks_per_sm"] + max(1, occ["blocks_per_sm"] // 2))
        out.append(best.variant(geo, minb=nb))
    out += top[2:]
    seen, res = set(), []
    for c in out:
        if c.fits(dev) and c.tile not in seen:
            seen.add(c.tile)
            res.append(c)
    return res[:_NCAND]


def _kernel_occupancy(defines, name, nthreads, smem):
    """{'blocks_per_sm', 'regs', 'spill_bytes'} of a compiled kernel (driver query)."""
    try:
        cp = _cupy()
        k = _kernel(defines, name)
        fn = k.kernel
        nb = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(fn.ptr, int(nthreads), int(smem))
        at = k.attributes
        return dict(blocks_per_sm=int(nb), regs=int(at.get("num_regs", -1)),
                    spill_bytes=int(at.get("local_size_bytes", -1)))
    except Exception:
        return None


# ---- persistent autotuning cache ----------------------------------------------
_TUNE_PATH = os.environ.get(
    "NLM_CUDA_TUNE_FILE", os.path.join(os.path.expanduser("~"), ".cache", "nlm_cuda", "tuning.json"))
_tuned = None
_tuned_extra = {}


_SWEEP3 = os.environ.get("NLM_CUDA_SWEEP", "1").strip() not in ("", "0")
_SW_W = int(os.environ.get("NLM_CUDA_SW_W", "16"))
_SW_K = int(os.environ.get("NLM_CUDA_SW_K", "2"))
_SW_MINB = int(os.environ.get("NLM_CUDA_SW_MINB", "1"))
_ABL3 = 0
_WMULI = os.environ.get("NLM_CUDA_WMULI", "1") == "1"
_SW_DTILE = int(os.environ.get("NLM_CUDA_SW_DTILE", "128"))
_SW_RPT = int(os.environ.get("NLM_CUDA_SW_RPT", "1"))
_SW_CPS = int(os.environ.get("NLM_CUDA_SW_CPS", "1"))
_SW_ENV = any(k in os.environ for k in ("NLM_CUDA_SW_W", "NLM_CUDA_SW_K", "NLM_CUDA_SW2_W", "NLM_CUDA_SW2_K"))
_SW_TUNE = os.environ.get("NLM_CUDA_SW_TUNE", "1").strip() not in ("", "0")
_sw_seen = set()          # problem classes already run once in this process
_SW_CANDS3 = ((16, 2), (8, 2), (16, 1), (8, 4))     # (warps per CTA, barrier interval)
_SW_CANDS2 = ((8, 2), (16, 2), (4, 2), (8, 4))
_SW2_W = int(os.environ.get("NLM_CUDA_SW2_W", "8"))
_SW2_K = int(os.environ.get("NLM_CUDA_SW2_K", "2"))
_SW2_L = int(os.environ.get("NLM_CUDA_SW2_L", "4"))
_SW_L = int(os.environ.get("NLM_CUDA_SW_L", "4"))


def _sweep3_params(geo, dev, W=None, K=None, whole_volume=True):
    """Parameters of the 3-D sweep integral kernel (nlm_int3), or None when it
    does not apply (other dimensionality, channels, or a volume too small for
    the plane-group hand-over of warp 0).  ``whole_volume=False`` (out-of-core
    pipeline, plane rings only): no 32-bit limit on whole-volume buffers."""
    if geo.nd != 3 or geo.nch != 1:
        return None
    W = _SW_W if W is None else W
    K = _SW_K if K is None else K
    E1, E2, C = geo.Eslot[1], geo.Eslot[2], geo.C
    RS = C
    L = max(2 * K, _SW_L // (2 * K) * (2 * K))
    Q = max(1, _SW_CPS)
    while W > 1 and (W * 2 * K * Q * 32 + (W + 1) * RS) * 8 > dev["smem_block"]:
        W //= 2
    for t in geo.shifts:
        _, _, lo, hi, ce = geo.region(t)
        NR, NP = hi[2] - lo[2], hi[1] - lo[1]
        ce = -(-ce // Q)                       # steps per line (column groups)
        if ce < 32 + L + 2 * K + 8 or NR < 1 or NP < 1:
            return None
        NG = -(-NP // W)
        if NG > 1:
            lead = min(((n >> 5) - ((n - NR) >> 5)) * ce + (n & 31) - ((n - NR) & 31)
                       for n in range(NR, NR + 64)) - K * (W - 1)
            if lead < L + 2 * K + 8:
                return None
    PRB, PDW = -(-E2 // 32), C + 31
    NRB, DW = -(-E2 // 8), C + 7
    P_elems, B_elems = E1 * PRB * PDW * 32, E1 * NRB * DW * 8
    if whole_volume and max(P_elems, B_elems) >= 2 ** 31 - 64:
        return None
    return dict(nd=3, W=W, K=K, L=L, MINB=_SW_MINB, CPS=Q, PRB=PRB, PDW=PDW, NRB=NRB, DW=DW,
                RS=RS, P_elems=P_elems, B_elems=B_elems,
                smem=(W * 2 * K * Q * 32 + (W + 1) * RS) * 8)


def _sweep2_params(geo, dev, W=None, K=None):
    """Parameters of the 2-D sweep integral kernel (nlm_int2), or None."""
    if geo.nd != 2 or geo.o > 20:
        return None
    W = _SW2_W if W is None else W
    K = _SW2_K if K is None else K
    L = max(K, _SW2_L // K * K)
    E2, C = geo.Eslot[2], geo.C
    DL = max(32 + K + 2, -(-C // W))
    RS = DL - 31 + 2 * K + 2
    PRB, PDW = -(-E2 // 32), C + 31
    NRB, DW = -(-E2 // 8), C + 7
    P_elems, B_elems = geo.nch * PRB * PDW * 32, NRB * DW * 8
    if max(P_elems, B_elems) >= 2 ** 31 - 64 or 2 * W * RS * 8 > dev["smem_block"]:
        return None
    return dict(nd=2, W=W, K=K, L=L, MINB=1, DL=DL, RS=RS, PRB=PRB, PDW=PDW, NRB=NRB, DW=DW,
                P_elems=P_elems, B_elems=B_elems, smem=2 * W * RS * 8)


def _tune_key(dev, geo):
    vox = max(1, geo.NL * geo.C)
    return (f"{_TUNE_VERSION}|{dev['name']}|sm{dev['cc'][0]}{dev['cc'][1]}|{geo.nd}d|ch{geo.nch}"
            f"|d{geo.d}|o{geo.o}|f{32 if geo.pf32 else 64}|v{int(round(math.log2(vox) * 2))}")


def _tuned_table():
    global _tuned
    if _tuned is None:
        _tuned = {}
        try:
            with open(_TUNE_PATH) as f:
                for k, v in json.load(f).items():
                    if k.startswith(_TUNE_VERSION + "|"):
                        _tuned[k] = (tuple(v[0]), int(v[1]), int(v[2]))
                        if len(v) > 3 and isinstance(v[3], dict):
                            _tuned_extra[k] = dict(v[3])
        except Exception:
            _tuned = {}
    return _tuned


def _tuned_lookup(dev, geo):
    return _tuned_table().get(_tune_key(dev, geo))


def _tuned_store(dev, geo, plan_tuple, save=True, extra=None):
    table = _tuned_table()
    table[_tune_key(dev, geo)] = plan_tuple
    if extra is not None:
        _tuned_extra[_tune_key(dev, geo)] = dict(extra)
    if save:
        try:
            os.makedirs(os.path.dirname(_TUNE_PATH) or ".", exist_ok=True)
            tmp = _TUNE_PATH + f".{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump({k: [list(v[0]), v[1], v[2]] + ([_tuned_extra[k]] if k in _tuned_extra else [])
                           for k, v in table.items()}, f, indent=1)
            os.replace(tmp, _TUNE_PATH)
        except OSError:
            pass


_stream_cache = {}


def _streams(cp):
    key = cp.cuda.Device().id
    st = _stream_cache.get(key)
    if st is None:
        # stream A (integral, on the critical path) gets the higher priority, so
        # its blocks are dispatched first whenever an SM frees up
        try:
            _least, greatest = cp.cuda.runtime.deviceGetStreamPriorityRange()
            st = (cp.cuda.Stream(non_blocking=True, priority=greatest),
                  cp.cuda.Stream(non_blocking=True))
        except Exception:  # pragma: no cover
            st = (cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True))
        _stream_cache[key] = st
    return st


def _precompile(defines, name):
    """Compile and load a kernel now (so that it is not compiled inside a timed region)."""
    k = _kernel(defines, name)
    try:
        k.kernel
    except AttributeError:  # pragma: no cover - very old CuPy
        pass


# ---------------------------------------------------------------------------
#        FAST MODE, 3-D streaming pipeline (memory per shift independent of size)
# ---------------------------------------------------------------------------
# The volume is processed in slabs of S output planes.  For a batch of G shifts
# (in scikit-image order) each slab step runs: the integral sweep of every shift
# up to the planes this slab needs (ring of RP planes per shift), the distance
# maps of the new map planes (ring of RM planes per shift) and the ordered
# accumulation of the slab's output planes.  Per-voxel accumulation order is
# unchanged (batches in shift order, shifts in order inside a batch), every
# integral value is produced by the same recurrence from the same operands, so
# results are bitwise identical to the whole-volume pipeline.  The stale rows
# scikit-image's shifts (tp, t_row <= -2) read are precomputed (nlm_arch3p), so
# a batch may span several t_pln values and G is limited only by memory.
_STREAM_MODE = os.environ.get("NLM_CUDA_STREAM", "auto").strip().lower()
_STREAM_S = int(os.environ.get("NLM_CUDA_STREAM_S", "0"))     # force slab planes (0 = plan)
_STREAM_G = int(os.environ.get("NLM_CUDA_STREAM_G", "0"))     # force concurrent shifts (0 = plan)
_STREAM_GMAX = 1024
_STREAM_SMAX = 64
_STREAM_OVERLAP = os.environ.get("NLM_CUDA_STREAM_OVERLAP", "1") == "1"


def _stream_rings(geo, sw, S, overlap):
    """Ring sizes (integral planes RP, map planes RM) for slabs of S planes.  With
    overlap, the integral of slab k+1 runs while slab k's distances still read
    the ring, so the integral ring holds one more slab."""
    d, o, W = geo.d, geo.o, sw["W"]
    RP = (2 if overlap else 1) * S + 2 * d + 2 * o + W + 2
    RM = S + 2 * d
    return RP, RM


def _stream_plan(geo, dev, sw, budget, slots, overlap):
    """(G, S, RP, RM) for the streaming pipeline.  G = one resident integral CTA
    per slot (fewer only if memory forces it), S as large as fits (>= 8 planes
    preferred, so the distance pass's per-slab ring prologue stays small)."""
    pst = sw["NRB"] * sw["DW"] * 8          # elements of one integral plane
    mpl = geo.Mslot[2] * geo.MCS              # elements of one map plane
    nsh = len(geo.shifts)

    def per_shift(S):
        RP, RM = _stream_rings(geo, sw, S, overlap)
        return RP * pst * 8 + RM * mpl * 4, RP, RM

    smax = max(1, min(_STREAM_SMAX, geo.N[0]))
    s_list = [_STREAM_S] if _STREAM_S else [s for s in (64, 48, 32, 24, 16, 12, 8, 6, 4, 2, 1) if s <= smax]
    cands = [_STREAM_G] if _STREAM_G else [slots] + [max(1, slots >> k) for k in range(1, 12)]
    best = None
    for G in cands:
        G = max(1, min(nsh, G, _STREAM_GMAX))
        for S in s_list:
            b, RP, RM = per_shift(S)
            if G * b <= budget:
                if S >= min(8, smax) or _STREAM_S:
                    return G, S, RP, RM
                if best is None:
                    best = (G, S, RP, RM)
                break
    if best is not None:
        return best
    if _STREAM_S or _STREAM_G:       # forced values do not fit: plan normally
        s_list = [s for s in (64, 48, 32, 24, 16, 12, 8, 6, 4, 2, 1) if s <= smax]
        for G in [slots] + [max(1, slots >> k) for k in range(1, 12)]:
            G = max(1, min(nsh, G, _STREAM_GMAX))
            for S in s_list:
                b, RP, RM = per_shift(S)
                if G * b <= budget:
                    return G, S, RP, RM
    raise MemoryError("nlm_cuda: not enough GPU memory for the streaming pipeline")


def _stream_wanted(geo, dev, sw, img_bytes, pf32):
    """auto mode: stream when the whole-volume pipeline cannot keep one integral
    CTA per resident slot busy (its buffers do not fit G = slots shifts, or
    the t_pln rule caps G below the slots)."""
    occ = _kernel_occupancy((("NLM_KIND_INT3", 1), ("NLM_NDIM", 3), ("NLM_NCH", 1), ("NLM_VAR", 0),
                             ("NLM_PF32", 1 if pf32 else 0), ("NLM_W", sw["W"]), ("NLM_K", sw["K"]),
                             ("NLM_MINB", sw["MINB"]), ("NLM_L", sw["L"]), ("NLM_CPS", sw["CPS"]),
                             ("NLM_ABL3", 0)), "nlm_int3", 32 * sw["W"], sw["smem"])
    slots = dev["sms"] * (max(1, occ["blocks_per_sm"]) if occ else 1)
    pbytes = 4 if pf32 else 8
    fixed = (geo.NL * geo.CS + sw["P_elems"]) * pbytes + geo.ncrop * 16 + img_bytes + (64 << 20)
    budget = int(_free_device_bytes() * 0.85) - fixed
    per_shift = sw["B_elems"] * 8 + geo.map_elems * 4
    g = max(0, budget // max(1, per_shift))
    if geo.archive:
        g = min(g, (2 * geo.d + 1) * (geo.d + 1))
    g = min(g, len(geo.shifts), _GMAX)
    return g < min(slots, len(geo.shifts))


def _fast3_stream(image, geo, dev, sw, s, d, h, var, offset, pad, dtype, maps, spatial, nch,
                  out_is_gpu, t_start, dense_p_elems):
    cp = _cupy()
    nd = 3
    pf32 = dtype == np.float32
    # ---- constants exactly as the Cython code computes them ---------------
    den = nch * h * h * s * s * s
    nvar = nch * (var * 2.0)
    var_on = nvar != 0.0
    fastok = 0
    K_c, tlo, thi = 1.0, 0, 0
    if den > 0.0 and math.isfinite(den):
        K_c = _EXP_A / den
        if math.isfinite(K_c) and K_c > 2.2250738585072014e-308:
            fastok = 1
            base = 5.0 * _EXP_A
            tlo = _dbits(base * (1.0 - 2.0 ** -46))
            thi = _dbits(base * (1.0 + 2.0 ** -46))
    o = offset
    E0, E1, E2 = geo.Eslot
    C, CS = geo.C, geo.CS
    N0, N1, N2 = geo.Nslot
    M0, M1, M2 = geo.Mslot
    MCS, NC = geo.MCS, geo.NC
    sh = pad - d
    shifts = geo.shifts
    nsh = len(shifts)
    profiling = _PROFILE
    prof = []

    # ---- padded images (dense for the accumulation, diagonal-blocked for the sweep)
    img_d = image if out_is_gpu else cp.asarray(image)
    img_d = cp.ascontiguousarray(img_d)
    P = cp.zeros(dense_p_elems * nch + 64, dtype=np.float32 if pf32 else np.float64)
    ix = [cp.asarray(m) for m in maps[:nd]]
    one = cp.zeros(1, dtype=np.int32)
    ixs = [one] * (3 - (nd - 1)) + ix[:-1]
    src_slot = [1] * (3 - (nd - 1)) + list(spatial[:-1])
    aux = (("NLM_KIND_AUX", 1), ("NLM_NDIM", nd), ("NLM_NCH", nch), ("NLM_PF32", 1 if pf32 else 0),
           ("NLM_WMULI", 1 if _WMULI else 0))
    aux3 = (("NLM_KIND_AUX", 1), ("NLM_NDIM", nd), ("NLM_NCH", nch), ("NLM_PF32", 1 if pf32 else 0),
            ("NLM_KIND_AUX3", 1), ("NLM_WMULI", 1 if _WMULI else 0))
    cur = cp.cuda.get_current_stream()
    tot_pad = E0 * E1 * E2 * C * nch

    def ev(timing=False):
        e = cp.cuda.Event(disable_timing=not timing)
        e.record(cur)
        return e

    def timed(fam, fn):
        if profiling:
            e0 = ev(True)
            fn()
            prof.append((fam, e0, ev(True)))
        else:
            fn()

    timed("pad", lambda: _launch(
        aux, "nlm_pad_f32" if pf32 else "nlm_pad_f64",
        (min(65535 * 4, (tot_pad + 255) // 256),), (256,),
        (img_d, P, ixs[0], ixs[1], ixs[2], ix[-1], _I32(E0), _I32(E1), _I32(E2),
         _I32(C), _I32(CS), _I32(src_slot[1]), _I32(src_slot[2]), _I32(spatial[-1]), _I32(nch))))
    P3 = cp.zeros(sw["P_elems"] + 64, dtype=np.float32 if pf32 else np.float64)
    n3 = E1 * E2 * C
    timed("pad", lambda: _launch(
        aux3, "nlm_pad3_f32" if pf32 else "nlm_pad3_f64", (min(65535 * 4, (n3 + 255) // 256),), (256,),
        (img_d, P3, ix[0], ix[1], ix[2], _I32(E1), _I32(E2), _I32(C),
         _I32(spatial[1]), _I32(spatial[2]), _I32(sw["PRB"]), _I32(sw["PDW"]))))
    del img_d, ix, ixs
    W = cp.zeros(geo.ncrop, dtype=np.float64)
    R = cp.zeros(geo.ncrop * nch, dtype=np.float64)
    err = cp.zeros(1, dtype=np.int32)
    napp = cp.zeros(1, dtype=np.uint64)

    # ---- plan: concurrent shifts G and slab planes S from the free memory ----
    int_defs = (("NLM_KIND_INT3", 1), ("NLM_NDIM", 3), ("NLM_NCH", 1),
                ("NLM_VAR", 1 if var_on else 0), ("NLM_PF32", 1 if pf32 else 0),
                ("NLM_W", sw["W"]), ("NLM_K", sw["K"]), ("NLM_MINB", sw["MINB"]),
                ("NLM_L", sw["L"]), ("NLM_CPS", sw["CPS"]), ("NLM_ABL3", 0), ("NLM_STREAM", 1))
    occ = _kernel_occupancy(int_defs, "nlm_int3", 32 * sw["W"], sw["smem"])
    bpsm = max(1, occ["blocks_per_sm"]) if occ else 1
    slots = dev["sms"] * bpsm
    pl = geo.Eslot[1]
    NS = 1
    if geo.archive:
        # producer t_pln values a batch can need: at most ceil(G / shifts per t_pln) + 1
        per_tp = (2 * d + 1) * (d + 1)
        NS = min(2 * d + 1, 2 + (min(nsh, 2 * slots) + per_tp - 1) // per_tp)
    arch_slot = (d - 1) * E1 * CS if geo.archive else 0
    fixed = NS * arch_slot * 8 + (d + 1) * 2 * max(d - 1, 1) * CS * 8 + (64 << 20)
    budget = int(_free_device_bytes() * 0.9) - fixed
    overlap = not profiling and _STREAM_OVERLAP
    G, S, RP, RM = _stream_plan(geo, dev, sw, budget, slots, overlap)
    if geo.archive:
        per_tp = (2 * d + 1) * (d + 1)
        NS = min(2 * d + 1, 2 + (G + per_tp - 1) // per_tp)
    pst = sw["NRB"] * sw["DW"] * 8
    mpl = M2 * MCS
    bstride = RP * pst
    mstride = RM * mpl
    bufs = cp.empty(G * bstride, dtype=np.float64)
    mapsd = cp.empty(G * mstride, dtype=np.uint32)
    arch = cp.zeros(max(1, NS * arch_slot), dtype=np.float64)
    ascr = cp.zeros(max(1, (d + 1) * 2 * max(d - 1, 1) * CS), dtype=np.float64)

    cfg = _TileConfig(geo, _TILES[3][0])
    cfg.upload(cp)
    dm_h, dp_h, od_h = geo.shift_tables()
    t1_h = np.array([t[0] for t in shifts], dtype=np.int32)
    dmi_h = np.array([t[1] * MCS + t[2] for t in shifts], dtype=np.int64)
    dp_d, od_d = cp.asarray(dp_h), cp.asarray(od_h)
    t1_d, dmi_d = cp.asarray(t1_h), cp.asarray(dmi_h)

    rpt = max(1, _SW_RPT)
    while rpt > 1 and (2 * o + 1) * (8 * rpt + 2 * o) * (32 + 2 * o) * 8 > dev["smem_block"]:
        rpt -= 1
    dist_ok = o >= 1 and (2 * o + 1) * (8 * rpt + 2 * o) * (32 + 2 * o) * 8 <= dev["smem_block"]
    if not dist_ok:
        raise NotImplementedError("streaming pipeline needs patch_size >= 3")
    dist_defs = aux3 + (("NLM_O", o), ("NLM_RPT", rpt), ("NLM_STREAM", 1))
    acc_grid_x = (NC + 31) // 32
    arch_defs = aux3 + (("NLM_AR", max(d - 1, 1)), ("NLM_VAR", 1 if var_on else 0))
    arch_done = {}            # producer t_pln -> ring slot holding its archive

    def run_arch(tp_prod):
        slot = (tp_prod + d) % NS
        if arch_done.get(slot) == tp_prod:
            return
        _launch(arch_defs, "nlm_arch3p", (d + 1,), (32,),
                (P3, arch[slot * arch_slot:], ascr, _I32(tp_prod), _I32(d), _I32(E1), _I32(C),
                 _I32(CS), _I32(sw["PRB"]), _I32(sw["PDW"]), _F64(nvar)))
        arch_done[slot] = tp_prod

    # ---- main loop: batches of G shifts in skimage order, slabs of S planes ---
    # Stream A: archives + integral of slab k.  Stream B: distances of slab k,
    # then the ordered accumulation of slab k (so W/R and the map ring are only
    # touched by stream B, in order).  The integral of slab k waits for the
    # distances of slab k-2 (ring slots it overwrites; the ring holds 2 slabs),
    # and a new batch waits for all of stream B (it reuses both rings).
    if overlap:
        sA, sB = _streams(cp)
        e0 = ev()
        sA.wait_event(e0)
        sB.wait_event(e0)
    else:
        sA = sB = cur

    def rec(st):
        e = cp.cuda.Event(disable_timing=True)
        e.record(st)
        return e

    nbat = 0
    tailB = None
    for g0 in range(0, nsh, G):
        gs = min(G, nsh - g0)
        nbat += 1
        with sA:
            if overlap and tailB is not None:
                sA.wait_event(tailB)
            if geo.archive:
                tps = sorted({shifts[i][0] for i in range(g0, g0 + gs)
                              if shifts[i][1] <= -2 and shifts[i][0] > -d})
                for tp in tps:
                    timed("archive", lambda tp=tp: run_arch(tp - 1))
        Pfrom, Mlo = 0, 0
        dist_done = []
        for k, z0 in enumerate(range(0, N1, S)):
            z1 = min(N1, z0 + S)
            Mhi = min(M1, z1 + 2 * d)
            Pto = Mhi + sh + o
            with sA:
                if overlap and k >= 2:
                    sA.wait_event(dist_done[k - 2])
                timed("integral", lambda: _launch(
                    int_defs, "nlm_int3", (gs,), (32 * sw["W"],),
                    (P3, bufs, _I64(bstride), cfg.prm, _I32(g0), arch,
                     _I32(E1), _I32(CS), _I32(sw["PRB"]), _I32(sw["PDW"]), _I32(sw["NRB"]),
                     _I32(sw["DW"]), _I32(sw["RS"]), _F64(nvar), arch, _I32(d), _I32(C),
                     _I32(RP), _I32(Pfrom), _I32(Pto), _I64(arch_slot), _I32(NS)),
                    shared_mem=sw["smem"]))
                e_int = rec(sA) if overlap else None
            chunk = Mhi - Mlo
            nz = z1 - z0
            agrid = (acc_grid_x, max(1, min(65535, (nz * N2 + 7) // 8)))
            with sB:
                if overlap:
                    sB.wait_event(e_int)
                timed("distance", lambda: _launch(
                    dist_defs, "nlm_dist3t",
                    ((NC + d + 31) // 32, (N2 + d + 8 * rpt - 1) // (8 * rpt), gs), (32, 8),
                    (bufs, _I64(bstride), cfg.prm, _I32(g0), mapsd, _I64(mstride),
                     _I32(sw["NRB"]), _I32(sw["DW"]), _I32(E2), _I32(C), _I32(M2), _I32(MCS),
                     _I32(N1), _I32(N2), _I32(NC), _I32(pad), _I32(d), _I32(chunk), _I32(1),
                     _F64(den), _F64(K_c), _I64(tlo), _I64(thi), _I32(fastok), err,
                     _I32(RP), _I32(RM), _I32(Mlo), _I32(Mhi))))
                if overlap:
                    dist_done.append(rec(sB))
                for k0 in range(0, gs, 64):
                    kk = min(64, gs - k0)
                    timed("accumulate", lambda k0=k0, kk=kk: _launch(
                        aux3, "nlm_accs", agrid, (32, 8),
                        (P, mapsd[k0 * mstride:], _I64(mstride), dmi_d, t1_d, dp_d, od_d,
                         _I32(g0 + k0), _I32(kk), W, R, _I32(E1), _I32(E2), _I32(CS), _I32(M2),
                         _I32(MCS), _I32(N2), _I32(NC), _I32(pad), _I32(d), _I32(RM), _I32(z0),
                         _I32(nz), napp)))
            Pfrom, Mlo = Pto, Mhi
        if overlap:
            tailB = rec(sB)
    if overlap:
        cur.wait_event(rec(sA))
        cur.wait_event(rec(sB))

    del bufs, mapsd, arch, ascr
    out = cp.empty(geo.ncrop * nch, dtype=dtype)
    timed("finalize", lambda: _launch(
        aux, "nlm_final_f32" if pf32 else "nlm_final_f64",
        (min(65535, (geo.ncrop * nch + 255) // 256),), (256,), (W, R, out, _I64(geo.ncrop * nch))))
    if int(err.get()[0]) != 0:  # pragma: no cover - only for absurd parameters
        raise NotImplementedError("nlm_cuda: these parameters produce subnormal patch weights "
                                  "that cannot be represented exactly; please report")
    applied = int(napp.get()[0])
    out = out.reshape(tuple(spatial) + (nch,))
    cur.synchronize()
    elapsed = time.perf_counter() - t_start
    ops = _fast_fp64_ops(geo, var_on, applied)
    total_ops = float(sum(ops.values()))
    rate = dev["fp64_ops_per_s"]
    info = dict(mode="fast", ndim=nd, channels=nch, shifts=nsh,
                tile=("stream", sw["W"], sw["K"], S), pipeline="stream",
                concurrent_shifts=G, slab_planes=S, ring_planes=RP, map_ring_planes=RM,
                batches=nbat, archive_slots=NS, integral_ctas_per_sm=bpsm,
                stream_bytes=int(G * (bstride * 8 + mstride * 4)),
                plan_source="stream", device=dev["name"], seconds=elapsed,
                applied_contributions=applied, required_fp64_ops=total_ops,
                required_fp64_ops_by_kernel=ops, device_fp64_ops_per_s=rate,
                fp64_bound_seconds=total_ops / rate,
                fp64_roofline_fraction=total_ops / (elapsed * rate), tuning_complete=True)
    if occ is not None:
        info["integral_kernel"] = dict(occ, kernel="sweep-stream", threads_per_block=32 * sw["W"],
                                       warps_per_sm=occ["blocks_per_sm"] * sw["W"],
                                       shared_bytes_per_block=sw["smem"])
    if profiling:
        fam_t = {}
        for fam, e0, e1 in prof:
            fam_t[fam] = fam_t.get(fam, 0.0) + cp.cuda.get_elapsed_time(e0, e1) * 1e-3
        info["profile"] = {
            fam: dict(seconds=t, fp64_ops=float(ops.get(fam, 0)),
                      fp64_fraction=(float(ops.get(fam, 0)) / (t * rate)) if t > 0 else 0.0)
            for fam, t in fam_t.items()}
    _last_info.clear()
    _last_info.update(info)
    if out_is_gpu:
        return cp.squeeze(out)
    return np.squeeze(cp.asnumpy(out))


# ---------------------------------------------------------------------------
#      FAST MODE, 3-D out-of-core pipeline (volumes larger than GPU memory)
# ---------------------------------------------------------------------------
# Same schedule as _fast3_stream, but nothing of volume size lives on the GPU:
# the padded image enters two plane rings (diagonal-blocked for the sweep, dense
# for the accumulation) through a staging buffer of source planes, the weight
# and result sums of the current slab are moved between pinned host memory and
# the GPU around each accumulation, and the last batch finalises each slab on
# the GPU.  Same kernels, same operands, same order: bitwise identical.
_OOC_MODE = os.environ.get("NLM_CUDA_OOC", "auto").strip().lower()


_empty_pinned_fn = None


def _empty_pinned():
    """cupyx.empty_pinned, resolved once on a helper thread.  The first access to
    this lazily loaded attribute keeps a reference to the calling stack; done
    inside a call it would keep that call's frames (with every GPU buffer they
    reference) alive for the life of the process."""
    global _empty_pinned_fn
    if _empty_pinned_fn is None:
        box = {}

        def load():
            import cupyx
            box["f"] = cupyx.empty_pinned

        t = threading.Thread(target=load)
        t.start()
        t.join()
        _empty_pinned_fn = box["f"]
    return _empty_pinned_fn


def _host_buffer(n, dtype):
    """Pinned host array (fast asynchronous copies), pageable if pinning fails."""
    try:
        return _empty_pinned()((n,), dtype=dtype), True
    except Exception:  # pragma: no cover
        return np.empty(n, dtype=dtype), False


def _ooc_rings(geo, sw, S):
    d, o, W = geo.d, geo.o, sw["W"]
    RP, RM = _stream_rings(geo, sw, S, True)
    RI = 2 * S + 3 * d + o + W + 6                # image rings (see the window bounds below)
    return RP, RM, RI


def _ooc_fixed_bytes(geo, sw, S, pbytes):
    """Device bytes of the out-of-core pipeline that do not scale with G."""
    d = geo.d
    _, _, RI = _ooc_rings(geo, sw, S)
    E1, E2, C, CS = geo.Eslot[1], geo.Eslot[2], geo.C, geo.CS
    p3 = RI * sw["PRB"] * sw["PDW"] * 32 * pbytes
    pdn = RI * E2 * CS * pbytes
    stage = (S + 3 * d + 2 * geo.o + sw["W"] + 8 + 2 * geo.pad) * geo.N[1] * geo.N[2] * pbytes
    slab = S * geo.N[1] * geo.N[2] * (16 + pbytes)
    comp = (E1 * max(1, 2 * d - 1) * C * pbytes) if geo.archive else 0
    arch = (2 * d + 1) * max(d - 1, 0) * E1 * CS * 8 if geo.archive else 0
    return p3 + pdn + stage + slab + comp + arch + (96 << 20)


def _incore_fits(geo, dev, sw, img_bytes, pf32, out_is_gpu):
    """Whether the in-core streaming pipeline fits with one integral CTA per SM
    and slabs of >= 4 planes (image copies + float64 sums + rings)."""
    pbytes = 4 if pf32 else 8
    d = geo.d
    fixed = ((geo.NL * geo.CS + sw["P_elems"]) * pbytes + geo.ncrop * 16
             + (0 if out_is_gpu else img_bytes)
             + ((2 * d + 1) * max(d - 1, 0) * geo.Eslot[1] * geo.CS * 8 if geo.archive else 0)
             + (128 << 20))
    pst = sw["NRB"] * sw["DW"] * 8
    mpl = geo.Mslot[2] * geo.MCS
    RP, RM = _stream_rings(geo, sw, 4, True)
    g = min(len(geo.shifts), dev["sms"])
    return fixed + g * (RP * pst * 8 + RM * mpl * 4) <= int(_free_device_bytes() * 0.9)


def _fast3_ooc(image, geo, dev, sw, s, d, h, var, offset, pad, dtype, maps, spatial, nch,
               out_is_gpu, t_start):
    cp = _cupy()
    nd = 3
    pf32 = dtype == np.float32
    pbytes = 4 if pf32 else 8
    den = nch * h * h * s * s * s
    nvar = nch * (var * 2.0)
    var_on = nvar != 0.0
    fastok = 0
    K_c, tlo, thi = 1.0, 0, 0
    if den > 0.0 and math.isfinite(den):
        K_c = _EXP_A / den
        if math.isfinite(K_c) and K_c > 2.2250738585072014e-308:
            fastok = 1
            base = 5.0 * _EXP_A
            tlo = _dbits(base * (1.0 - 2.0 ** -46))
            thi = _dbits(base * (1.0 + 2.0 ** -46))
    o = offset
    E0, E1, E2 = geo.Eslot
    C, CS = geo.C, geo.CS
    N0, N1, N2 = geo.Nslot
    M0, M1, M2 = geo.Mslot
    MCS, NC = geo.MCS, geo.NC
    sh = pad - d
    shifts = geo.shifts
    nsh = len(shifts)
    ptype = np.float32 if pf32 else np.float64

    # ---- host side: source volume, index maps, compact rows for the archive ----
    src = cp.asnumpy(image) if out_is_gpu else np.asarray(image)
    src = np.ascontiguousarray(src.reshape(spatial), dtype=dtype)
    ix1, ix2, ixc = (np.asarray(m, dtype=np.int64) for m in maps[:3])
    S2, SC = spatial[1], spatial[2]
    aux = (("NLM_KIND_AUX", 1), ("NLM_NDIM", nd), ("NLM_NCH", nch), ("NLM_PF32", 1 if pf32 else 0),
           ("NLM_WMULI", 1 if _WMULI else 0))
    aux3 = aux + (("NLM_KIND_AUX3", 1),)
    aux3o = aux3 + (("NLM_OOC", 1),)
    err = cp.zeros(1, dtype=np.int32)
    napp = cp.zeros(1, dtype=np.uint64)

    int_defs = (("NLM_KIND_INT3", 1), ("NLM_NDIM", 3), ("NLM_NCH", 1),
                ("NLM_VAR", 1 if var_on else 0), ("NLM_PF32", 1 if pf32 else 0),
                ("NLM_W", sw["W"]), ("NLM_K", sw["K"]), ("NLM_MINB", sw["MINB"]),
                ("NLM_L", sw["L"]), ("NLM_CPS", sw["CPS"]), ("NLM_ABL3", 0), ("NLM_STREAM", 1),
                ("NLM_OOC", 1))
    occ = _kernel_occupancy(int_defs, "nlm_int3", 32 * sw["W"], sw["smem"])
    bpsm = max(1, occ["blocks_per_sm"]) if occ else 1
    slots = dev["sms"] * bpsm

    # ---- plan: G and S with the image rings and slab buffers accounted for ----
    pst = sw["NRB"] * sw["DW"] * 8
    mpl = M2 * MCS
    free = int(_free_device_bytes() * 0.9)
    plan = None
    for G in [slots] + [max(1, slots >> k) for k in range(1, 12)]:
        G = max(1, min(nsh, G, _STREAM_GMAX))
        for S in (32, 24, 16, 12, 8, 6, 4, 2, 1):
            S = min(S, N1)
            RP, RM, RI = _ooc_rings(geo, sw, S)
            need = G * (RP * pst * 8 + RM * mpl * 4) + _ooc_fixed_bytes(geo, sw, S, pbytes)
            if need <= free:
                plan = (G, S, RP, RM, RI)
                break
        if plan is not None:
            break
    if plan is None:
        raise MemoryError("nlm_cuda: not enough GPU memory even for the out-of-core pipeline")
    G, S, RP, RM, RI = plan
    if _STREAM_G or _STREAM_S:                     # testing hooks (if they fit)
        G2 = max(1, min(nsh, _STREAM_G or G))
        S2_ = max(1, min(N1, _STREAM_S or S))
        RP2, RM2, RI2 = _ooc_rings(geo, sw, S2_)
        if G2 * (RP2 * pst * 8 + RM2 * mpl * 4) + _ooc_fixed_bytes(geo, sw, S2_, pbytes) <= free:
            G, S, RP, RM, RI = G2, S2_, RP2, RM2, RI2
    NS = 1
    if geo.archive:
        per_tp = (2 * d + 1) * (d + 1)
        NS = min(2 * d + 1, 2 + (G + per_tp - 1) // per_tp)
    arch_slot = (d - 1) * E1 * CS if geo.archive else 0

    # ---- device buffers -------------------------------------------------------
    bstride, mstride = RP * pst, RM * mpl
    bufs = cp.empty(G * bstride, dtype=np.float64)
    mapsd = cp.empty(G * mstride, dtype=np.uint32)
    p3pl = sw["PRB"] * sw["PDW"] * 32
    P3r = cp.zeros(RI * p3pl + 64, dtype=ptype)
    Pdr = cp.zeros(RI * E2 * CS + 64, dtype=ptype)
    nstage = S + 3 * d + 2 * o + sw["W"] + 8 + 2 * pad
    stage = cp.empty(nstage * S2 * SC, dtype=dtype)
    sslot_d = cp.empty(nstage, dtype=np.int32)
    ix2_d, ixc_d = cp.asarray(ix2.astype(np.int32)), cp.asarray(ixc.astype(np.int32))
    slab_n = S * N2 * NC
    Wd = cp.empty(slab_n, dtype=np.float64)
    Rd = cp.empty(slab_n, dtype=np.float64)
    outd = cp.empty(slab_n, dtype=dtype)
    arch = cp.zeros(max(1, NS * arch_slot), dtype=np.float64)
    ascr = cp.zeros(max(1, (d + 1) * 2 * max(d - 1, 1) * CS), dtype=np.float64)
    Pc = None
    if geo.archive:
        Pc = cp.asarray(src[np.ix_(ix1, ix2[1:2 * d], ixc)].astype(ptype, copy=False))
    # host accumulators (pinned when possible) and output
    Wh, pinned = _host_buffer(geo.ncrop, np.float64)
    Rh, _ = _host_buffer(geo.ncrop, np.float64)
    outh, _ = _host_buffer(geo.ncrop, dtype)

    cfg = _TileConfig(geo, _TILES[3][0])
    cfg.upload(cp)
    dp_h, od_h = geo.shift_tables()[1:]
    t1_h = np.array([t[0] for t in shifts], dtype=np.int32)
    dmi_h = np.array([t[1] * MCS + t[2] for t in shifts], dtype=np.int64)
    dpi_h = np.array([(t[1] * CS + t[2]) * nch for t in shifts], dtype=np.int64)   # in-plane image delta
    od_d, t1_d, dmi_d, dpi_d = cp.asarray(od_h), cp.asarray(t1_h), cp.asarray(dmi_h), cp.asarray(dpi_h)

    rpt = max(1, _SW_RPT)
    while rpt > 1 and (2 * o + 1) * (8 * rpt + 2 * o) * (32 + 2 * o) * 8 > dev["smem_block"]:
        rpt -= 1
    if not (o >= 1 and (2 * o + 1) * (8 * rpt + 2 * o) * (32 + 2 * o) * 8 <= dev["smem_block"]):
        raise NotImplementedError("out-of-core pipeline needs patch_size >= 3")
    dist_defs = aux3 + (("NLM_O", o), ("NLM_RPT", rpt), ("NLM_STREAM", 1))
    arch_defs = aux3o + (("NLM_AR", max(d - 1, 1)), ("NLM_VAR", 1 if var_on else 0))
    acc_grid_x = (NC + 31) // 32
    arch_done = {}

    sA, sB = _streams(cp)
    cur = cp.cuda.get_current_stream()

    def rec(st):
        e = cp.cuda.Event(disable_timing=True)
        e.record(st)
        return e

    e0 = rec(cur)
    sA.wait_event(e0)
    sB.wait_event(e0)

    # double-buffered pinned staging of source planes, so that the CPU never
    # waits for the GPU before handing over the next window
    hst = [_host_buffer(nstage * S2 * SC, dtype)[0] for _ in range(2)]
    hsl = [_host_buffer(nstage, np.int32)[0] for _ in range(2)]
    hst_ev = [None, None]
    n_up = [0]

    def upload(a, b):
        """Padded planes [a, b) into the image rings (stream A)."""
        if b <= a:
            return
        srcs = ix1[a:b]
        uniq, inv = np.unique(srcs, return_inverse=True)
        j = n_up[0] % 2
        n_up[0] += 1
        if hst_ev[j] is not None:
            hst_ev[j].synchronize()
        hb, hs = hst[j], hsl[j]
        for k, q in enumerate(uniq):
            hb[k * S2 * SC:(k + 1) * S2 * SC] = src[q].reshape(-1)
        hs[:b - a] = inv
        n = len(uniq) * S2 * SC
        stage[:n].set(hb[:n], stream=sA)
        sslot_d[:b - a].set(hs[:b - a], stream=sA)
        hst_ev[j] = rec(sA)
        tot = (b - a) * E2 * C
        _launch(aux3, "nlm_padwin_f32" if pf32 else "nlm_padwin_f64",
                (min(65535 * 4, (tot + 255) // 256),), (256,),
                (stage, sslot_d, ix2_d, ixc_d, P3r, Pdr, _I32(a), _I32(b), _I32(E2), _I32(C),
                 _I32(CS), _I32(S2), _I32(SC), _I32(sw["PRB"]), _I32(sw["PDW"]), _I32(RI), _I32(RI)))

    def run_arch(tp_prod):
        slot = (tp_prod + d) % NS
        if arch_done.get(slot) == tp_prod:
            return
        _launch(arch_defs, "nlm_arch3p", (d + 1,), (32,),
                (Pc, arch[slot * arch_slot:], ascr, _I32(tp_prod), _I32(d), _I32(E1), _I32(C),
                 _I32(CS), _I32(sw["PRB"]), _I32(sw["PDW"]), _F64(nvar)))
        arch_done[slot] = tp_prod

    nbat = (nsh + G - 1) // G
    tailB = None
    for bi, g0 in enumerate(range(0, nsh, G)):
        gs = min(G, nsh - g0)
        last = bi == nbat - 1
        with sA:
            if tailB is not None:
                sA.wait_event(tailB)
            if geo.archive:
                tps = sorted({shifts[i][0] for i in range(g0, g0 + gs)
                              if shifts[i][1] <= -2 and shifts[i][0] > -d})
                for tp in tps:
                    run_arch(tp - 1)
        Pfrom, Mlo, U = 0, 0, 0
        dist_done, acc_done = [], []
        for k, z0 in enumerate(range(0, N1, S)):
            z1 = min(N1, z0 + S)
            Mhi = min(M1, z1 + 2 * d)
            Pto = Mhi + sh + o
            need_hi = min(E1, Pto + sw["W"] + d + 1)
            with sA:
                if k >= 2:
                    sA.wait_event(acc_done[k - 2])    # image ring slots of slab k-2
                    sA.wait_event(dist_done[k - 2])   # integral ring slots of slab k-2
                upload(U, need_hi)
                U = max(U, need_hi)
                _launch(int_defs, "nlm_int3", (gs,), (32 * sw["W"],),
                        (P3r, bufs, _I64(bstride), cfg.prm, _I32(g0), arch,
                         _I32(E1), _I32(CS), _I32(sw["PRB"]), _I32(sw["PDW"]), _I32(sw["NRB"]),
                         _I32(sw["DW"]), _I32(sw["RS"]), _F64(nvar), arch, _I32(d), _I32(C),
                         _I32(RP), _I32(Pfrom), _I32(Pto), _I64(arch_slot), _I32(NS), _I32(RI)),
                        shared_mem=sw["smem"])
                e_int = rec(sA)
            nz = z1 - z0
            n_sl = nz * N2 * NC
            h0 = z0 * N2 * NC
            agrid = (acc_grid_x, max(1, min(65535, (nz * N2 + 7) // 8)))
            with sB:
                sB.wait_event(e_int)
                _launch(dist_defs, "nlm_dist3t",
                        ((NC + d + 31) // 32, (N2 + d + 8 * rpt - 1) // (8 * rpt), gs), (32, 8),
                        (bufs, _I64(bstride), cfg.prm, _I32(g0), mapsd, _I64(mstride),
                         _I32(sw["NRB"]), _I32(sw["DW"]), _I32(E2), _I32(C), _I32(M2), _I32(MCS),
                         _I32(N1), _I32(N2), _I32(NC), _I32(pad), _I32(d), _I32(Mhi - Mlo), _I32(1),
                         _F64(den), _F64(K_c), _I64(tlo), _I64(thi), _I32(fastok), err,
                         _I32(RP), _I32(RM), _I32(Mlo), _I32(Mhi)))
                dist_done.append(rec(sB))
                if bi == 0:
                    Wd[:n_sl].fill(0)
                    Rd[:n_sl].fill(0)
                else:
                    Wd[:n_sl].set(Wh[h0:h0 + n_sl], stream=sB)
                    Rd[:n_sl].set(Rh[h0:h0 + n_sl], stream=sB)
                for k0 in range(0, gs, 64):
                    kk = min(64, gs - k0)
                    _launch(aux3o, "nlm_accs", agrid, (32, 8),
                            (Pdr, mapsd[k0 * mstride:], _I64(mstride), dmi_d, t1_d, dpi_d, od_d,
                             _I32(g0 + k0), _I32(kk), Wd, Rd, _I32(E1), _I32(E2), _I32(CS), _I32(M2),
                             _I32(MCS), _I32(N2), _I32(NC), _I32(pad), _I32(d), _I32(RM), _I32(z0),
                             _I32(nz), napp, _I32(RI)))
                if last:
                    _launch(aux, "nlm_final_f32" if pf32 else "nlm_final_f64",
                            (min(65535, (n_sl + 255) // 256),), (256,), (Wd, Rd, outd, _I64(n_sl)))
                    outd[:n_sl].get(stream=sB, out=outh[h0:h0 + n_sl], blocking=not pinned)
                else:
                    Wd[:n_sl].get(stream=sB, out=Wh[h0:h0 + n_sl], blocking=not pinned)
                    Rd[:n_sl].get(stream=sB, out=Rh[h0:h0 + n_sl], blocking=not pinned)
                acc_done.append(rec(sB))
            Pfrom, Mlo = Pto, Mhi
        tailB = rec(sB)
    cur.wait_event(rec(sA))
    cur.wait_event(rec(sB))
    cur.synchronize()
    if int(err.get()[0]) != 0:  # pragma: no cover
        raise NotImplementedError("nlm_cuda: these parameters produce subnormal patch weights "
                                  "that cannot be represented exactly; please report")
    applied = int(napp.get()[0])
    del bufs, mapsd, P3r, Pdr, stage, Wd, Rd, outd, arch, ascr, Pc
    elapsed = time.perf_counter() - t_start
    ops = _fast_fp64_ops(geo, var_on, applied)
    total_ops = float(sum(ops.values()))
    rate = dev["fp64_ops_per_s"]
    info = dict(mode="fast", ndim=nd, channels=nch, shifts=nsh, tile=("ooc", sw["W"], sw["K"], S),
                pipeline="out-of-core", concurrent_shifts=G, slab_planes=S, ring_planes=RP,
                map_ring_planes=RM, image_ring_planes=RI, batches=nbat, archive_slots=NS,
                integral_ctas_per_sm=bpsm, host_buffers_pinned=pinned, plan_source="ooc",
                device=dev["name"], seconds=elapsed, applied_contributions=applied,
                required_fp64_ops=total_ops, required_fp64_ops_by_kernel=ops,
                device_fp64_ops_per_s=rate, fp64_bound_seconds=total_ops / rate,
                fp64_roofline_fraction=total_ops / (elapsed * rate), tuning_complete=True)
    _last_info.clear()
    _last_info.update(info)
    out = np.squeeze(np.array(outh, copy=True).reshape(tuple(spatial) + (nch,)))
    if out_is_gpu:
        return cp.asarray(out)
    return out


def _fast_impl(image, s, d, h, var, nd, _override=None, _max_shifts=None):
    """Common body of _fast_nl_means_denoising_{2,3,4}d.  ``_override`` and
    ``_max_shifts`` are used by autotune() only (partial runs are discarded)."""
    _cy_dispatch(image)
    s = _cy_ssize(s)
    d = _cy_ssize(d)
    h = _cy_double(h)
    var = _cy_double(var)
    dtype = _cy_buffer(image, nd + 1)
    if s % 2 == 0:
        s += 1
    offset = _cdiv(s, 2)
    pad = offset + d + 1
    shape = tuple(int(n) for n in image.shape)
    spatial, nch = shape[:nd], shape[nd]
    widths = ((pad, pad),) * nd + ((0, 0),)
    maps = _pad_index_maps(shape, widths)
    out_is_gpu = _is_cupy(image)
    xp = _cupy() if out_is_gpu else np

    crop_len = [len(range(n + 2 * pad)[pad:-pad]) for n in spatial]
    if d < 0 or nch == 0 or any(n == 0 for n in spatial) or any(c == 0 for c in crop_len):
        return _fast_no_shift(shape, nd, pad, offset, dtype, xp, d)
    if offset < 0:
        raise ValueError("patch_size < -1 makes scikit-image read outside its arrays "
                         "(undefined behaviour); not reproducible")

    cp = _cupy()
    dev = _device_info()
    t_start = time.perf_counter()
    pf32 = dtype == np.float32
    geo = _FastGeometry(nd, spatial, nch, s, d, offset, pad, pf32)
    dense_p_elems = geo.buf_elems
    sw = None
    if _SWEEP3:
        sw = _sweep3_params(geo, dev) if nd == 3 else (_sweep2_params(geo, dev) if nd == 2 else None)
    sw_list = []
    if sw is not None:
        sw_fn = _sweep3_params if nd == 3 else _sweep2_params
        tk = _tune_key(dev, geo)
        cached = _tuned_extra.get(tk, {}).get("sweep") if tk in _tuned_table() else None
        if not _SW_ENV and cached:
            c = sw_fn(geo, dev, W=int(cached[0]), K=int(cached[1]))
            if c is not None:
                sw = c
        elif not _SW_ENV and _SW_TUNE and _ONLINE_TUNE and _max_shifts is None and not _PROFILE:
            seen = set()
            for W_, K_ in (_SW_CANDS3 if nd == 3 else _SW_CANDS2):
                c = sw_fn(geo, dev, W=W_, K=K_)
                if c is not None and (c["W"], c["K"]) not in seen:
                    seen.add((c["W"], c["K"]))
                    sw_list.append(c)
            if sw_list:
                sw = sw_list[0]
    img_bytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if nd == 3 and nch == 1 and _max_shifts is None and _override is None and offset >= 1:
        sw_ooc = sw if sw is not None else (_sweep3_params(geo, dev, whole_volume=False) if _SWEEP3 else None)
        if sw_ooc is not None and _OOC_MODE != "off" and (
                _OOC_MODE == "on" or sw is None
                or not _incore_fits(geo, dev, sw, img_bytes, pf32, out_is_gpu)):
            return _fast3_ooc(image, geo, dev, sw_ooc, s, d, h, var, offset, pad, dtype, maps,
                              spatial, nch, out_is_gpu, t_start)
    if (nd == 3 and nch == 1 and sw is not None and _max_shifts is None and _override is None
            and offset >= 1 and _STREAM_MODE != "off"
            and (_STREAM_MODE == "on" or _stream_wanted(geo, dev, sw, img_bytes, pf32))):
        return _fast3_stream(image, geo, dev, sw, s, d, h, var, offset, pad, dtype, maps, spatial,
                             nch, out_is_gpu, t_start, dense_p_elems)
    if sw is not None:
        geo.buf_elems = sw["B_elems"]
    plan = _plan_fast(geo, dev, img_bytes, _override, allow_tune=_max_shifts is None)
    G, K, nbuf = plan.G, plan.K, plan.nbuf
    assert 1 <= G <= K <= _KMAX
    profiling = _PROFILE and _max_shifts is None

    # ---- constants exactly as the Cython code computes them ---------------
    if nd == 2:
        den = nch * h * h * s * s
    elif nd == 3:
        den = nch * h * h * s * s * s
    else:
        den = nch * h * h * s * s * s * s
    var2 = var * 2.0
    nvar = nch * var2
    var_on = nvar != 0.0
    fastok = 0
    K_c, tlo, thi = 1.0, 0, 0
    if den > 0.0 and math.isfinite(den):
        K_c = _EXP_A / den
        if math.isfinite(K_c) and K_c > 2.2250738585072014e-308:
            fastok = 1
            base = 5.0 * _EXP_A
            tlo = _dbits(base * (1.0 - 2.0 ** -46))
            thi = _dbits(base * (1.0 + 2.0 ** -46))

    # ---- schedule: batches of <= G shifts inside groups of <= K shifts -----
    nsh = len(geo.shifts) if _max_shifts is None else min(len(geo.shifts), _max_shifts)
    batches = []        # [g0, gs, slot0, group or None]
    i0 = 0
    while i0 < nsh:
        kk = min(K, nsh - i0)
        pos = 0
        while pos < kk:
            gs = min(G, kk - pos)
            if geo.archive:           # never let a batch straddle a t_pln iteration
                tp0 = geo.shifts[i0 + pos][0]
                n_same = 1
                while n_same < gs and geo.shifts[i0 + pos + n_same][0] == tp0:
                    n_same += 1
                gs = n_same
            batches.append([i0 + pos, gs, pos, None])
            pos += gs
        batches[-1][3] = (i0, kk)
        i0 += kk
    nbat = len(batches)
    # sweep-kernel tuning: the first batches run once with each candidate
    # (serialised, timed); every candidate gives identical results
    sw_sched = []
    sw_explore = None            # candidate tried by this whole call (too few batches to trial)
    sw_pending = False           # cross-call exploration still to come
    if 1 < len(sw_list) < nbat:
        rounds = 2 if 2 * len(sw_list) < nbat else 1
        sw_sched = [c for _ in range(rounds) for c in range(len(sw_list))]
    elif len(sw_list) > 1 and _tune_key(dev, geo) not in _sw_seen:
        # first call of this problem class in the process: kernels are being
        # compiled, so its wall time is not a fair sample; run the default
        _sw_seen.add(_tune_key(dev, geo))
        sw = sw_list[0]
        sw_pending = True
    elif len(sw_list) > 1:
        samples = _tuned_extra.get(_tune_key(dev, geo), {}).get("sweep_t", {})
        todo = [c for c in sw_list if f"W{c['W']}K{c['K']}" not in samples]
        if todo:
            sw = sw_explore = todo[0]
        else:
            sw = min(sw_list, key=lambda c: samples[f"W{c['W']}K{c['K']}"])
    sw_trial = []
    sw_tuning = None
    iops = geo.int_terms(var_on)
    batch_ops = [iops * sum(geo.vox_int[g0:g0 + gs]) for g0, gs, _, _ in batches]

    # ---- online tuning: time the best model candidates on early batches ----
    cfgs = plan.cfgs
    trials = []
    if plan.tune and not profiling and len(cfgs) > 1 and sw is None:
        est = [o / (0.3 * dev["fp64_ops_per_s"]) for o in batch_ops]
        if nbat > 2 and sum(est) > _TUNE_MIN_SECONDS:
            cfgs = _tuning_candidates(plan, geo, dev, var_on)
            ncand = min(_NCAND, len(cfgs), nbat - 1)
            avg = sum(est) / nbat
            r = min(max(1, math.ceil(_TUNE_TRIAL_SECONDS / max(avg, 1e-12))), (nbat - 1) // ncand)
            if ncand > 1 and r >= 1:
                trials = [c for _ in range(r) for c in range(ncand)]
    ncfg = (max(trials) + 1) if trials else 1
    used_cfgs = cfgs[:ncfg]
    sched = [0] * nbat
    for j, c in enumerate(trials):
        sched[j] = c
    grp_off = {}
    grp_host = []
    pos = 0
    for ci, c in enumerate(used_cfgs):
        c.upload(cp)
        if trials:
            _precompile(c.defines(geo, var_on), "nlm_int")
        for bi, (bg0, bgs, _, _) in enumerate(batches):
            if trials or ci == 0:
                gt = c.groups(geo, bg0, bgs)
                grp_off[(ci, bi)] = (pos, len(gt) // 2)
                grp_host.append(gt)
                pos += len(gt)
    grp_d = cp.asarray(np.concatenate(grp_host)) if grp_host else None

    # ---- device buffers -----------------------------------------------------
    img_d = image if out_is_gpu else cp.asarray(image)
    img_d = cp.ascontiguousarray(img_d)
    E0, E1, E2 = geo.Eslot
    CS = geo.CS
    P = cp.zeros(dense_p_elems * nch + 64, dtype=np.float32 if pf32 else np.float64)
    ix = [cp.asarray(m) for m in maps[:nd]]
    one = cp.zeros(1, dtype=np.int32)
    ixs = [one] * (3 - (nd - 1)) + ix[:-1]
    src_slot = [1] * (3 - (nd - 1)) + list(spatial[:-1])
    aux = (("NLM_KIND_AUX", 1), ("NLM_NDIM", nd), ("NLM_NCH", nch), ("NLM_PF32", 1 if pf32 else 0),
           ("NLM_WMULI", 1 if _WMULI else 0))
    tot_pad = E0 * E1 * E2 * geo.C * nch
    cur = cp.cuda.get_current_stream()
    prof = []

    def ev(stream, timing=False):
        e = cp.cuda.Event(disable_timing=not timing)
        e.record(stream)
        return e

    def timed(fam, stream, fn):
        if profiling:
            e0 = ev(stream, True)
            fn()
            prof.append((fam, e0, ev(stream, True)))
        else:
            fn()

    timed("pad", cur, lambda: _launch(
        aux, "nlm_pad_f32" if dtype == np.float32 else "nlm_pad_f64",
        (min(65535 * 4, (tot_pad + 255) // 256),), (256,),
        (img_d, P, ixs[0], ixs[1], ixs[2], ix[-1], _I32(E0), _I32(E1), _I32(E2),
         _I32(geo.C), _I32(CS), _I32(src_slot[1]), _I32(src_slot[2]),
         _I32(spatial[-1]), _I32(nch))))
    p3f32 = pf32
    aux3 = (("NLM_KIND_AUX", 1), ("NLM_NDIM", nd), ("NLM_NCH", nch), ("NLM_PF32", 1 if p3f32 else 0),
            ("NLM_KIND_AUX3", 1))
    P3 = None
    if sw is not None and sw["nd"] == 2:
        P3 = cp.zeros(sw["P_elems"] + 64, dtype=np.float32 if p3f32 else np.float64)
        n2 = E2 * geo.C * nch
        timed("pad", cur, lambda: _launch(
            aux3, "nlm_pad2_f32" if dtype == np.float32 else "nlm_pad2_f64",
            (min(65535 * 4, (n2 + 255) // 256),), (256,),
            (img_d, P3, ix[0], ix[1], _I32(E2), _I32(geo.C), _I32(spatial[1]), _I32(nch),
             _I32(sw["PRB"]), _I32(sw["PDW"]))))
    elif sw is not None:
        P3 = cp.zeros(sw["P_elems"] + 64, dtype=np.float32 if p3f32 else np.float64)
        n3 = E1 * E2 * geo.C
        timed("pad", cur, lambda: _launch(
            aux3, "nlm_pad3_f32" if dtype == np.float32 else "nlm_pad3_f64",
            (min(65535 * 4, (n3 + 255) // 256),), (256,),
            (img_d, P3, ix[0], ix[1], ix[2], _I32(E1), _I32(E2), _I32(geo.C),
             _I32(spatial[1]), _I32(spatial[2]), _I32(sw["PRB"]), _I32(sw["PDW"]))))

    set_elems = G * geo.buf_elems
    # the sweep kernels write every value they (or the distance kernel) read
    bufs = (cp.zeros if sw is None else cp.empty)(nbuf * set_elems, dtype=np.float64)
    mapsd = cp.empty(K * geo.map_elems, dtype=np.uint32)
    W = cp.zeros(geo.ncrop, dtype=np.float64)
    R = cp.zeros(geo.ncrop * nch, dtype=np.float64)
    flags = cp.zeros(G * max(c.ntiles for c in used_cfgs), dtype=np.int32)
    ctrl = cp.zeros(1, dtype=np.int32)
    err = cp.zeros(1, dtype=np.int32)
    napp = cp.zeros(1, dtype=np.uint64)
    dm_h, dp_h, od_h = geo.shift_tables()
    dm_d, dp_d, od_d = cp.asarray(dm_h), cp.asarray(dp_h), cp.asarray(od_h)
    arch = None
    if geo.archive:
        arch_slot = (d - 1) * E1 * CS
        arch = cp.zeros(2 * arch_slot, dtype=np.float64)
    dummy = cp.zeros(4, dtype=np.float64)
    del img_d

    N0, N1, N2 = geo.Nslot
    M0, M1, M2 = geo.Mslot

    def sw_defs(c):
        if c["nd"] == 2:
            return (("NLM_KIND_INT2", 1), ("NLM_NDIM", 2), ("NLM_NCH", nch),
                    ("NLM_VAR", 1 if var_on else 0), ("NLM_PF32", 1 if p3f32 else 0),
                    ("NLM_W", c["W"]), ("NLM_K", c["K"]), ("NLM_MINB", c["MINB"]), ("NLM_L", c["L"]))
        return (("NLM_KIND_INT3", 1), ("NLM_NDIM", 3), ("NLM_NCH", 1),
                ("NLM_VAR", 1 if var_on else 0), ("NLM_PF32", 1 if p3f32 else 0),
                ("NLM_W", c["W"]), ("NLM_K", c["K"]), ("NLM_MINB", c["MINB"]),
                ("NLM_L", c["L"]), ("NLM_CPS", c["CPS"]), ("NLM_ABL3", _ABL3))

    def run_int(cfg, sidx, g0, gs, ci, bi, swc=None):
        swl = swc if swc is not None else sw
        if swl is not None and swl["nd"] == 2:
            _launch(sw_defs(swl), "nlm_int2", (gs,), (32 * swl["W"],),
                    (P3, bufs[sidx * set_elems:], _I64(geo.buf_elems), cfg.prm, _I32(g0),
                     _I32(swl["PRB"]), _I32(swl["PDW"]), _I32(swl["NRB"]), _I32(swl["DW"]),
                     _I32(swl["RS"]), _I32(swl["DL"]), _F64(nvar)),
                    shared_mem=swl["smem"])
            return
        if swl is not None:
            a = aw = dummy
            if geo.archive:
                tp = geo.shifts[g0][0]
                a = arch[((tp - 1 + d) % 2) * arch_slot:]
                aw = arch[((tp + d) % 2) * arch_slot:]
            _launch(sw_defs(swl), "nlm_int3", (gs,), (32 * swl["W"],),
                    (P3, bufs[sidx * set_elems:], _I64(geo.buf_elems), cfg.prm, _I32(g0), a,
                     _I32(E1), _I32(CS), _I32(swl["PRB"]), _I32(swl["PDW"]), _I32(swl["NRB"]),
                     _I32(swl["DW"]), _I32(swl["RS"]), _F64(nvar), aw, _I32(d), _I32(geo.C)),
                    shared_mem=swl["smem"])
            return
        off, ng = grp_off[(ci, bi)]
        flags[: ng * cfg.ntiles].fill(0)
        ctrl.fill(0)
        a = dummy
        if geo.archive:
            tp = geo.shifts[g0][0]
            a = arch[((tp - 1 + d) % 2) * arch_slot:]
        nblk = ng * cfg.ntiles
        pers = cap_now if (cap_now and ci == chosen_ci[0]) else 0
        if pers:
            nblk = min(nblk, dev["sms"] * pers)
        _launch(cfg.defines(geo, var_on, pers), "nlm_int", (nblk,), (cfg.nthreads,),
                (P, bufs[sidx * set_elems:], _I64(geo.buf_elems), cfg.prm, _I32(g0), _I32(ng),
                 grp_d[off:],
                 cfg.tiles, cfg.cum, cfg.dcnt, cfg.doff, _I32(cfg.ndiag),
                 flags, _I32(cfg.ntiles), _I32(cfg.grid[1]), _I32(cfg.grid[2]), ctrl,
                 a, _I32(E1), _I32(E2), _I32(CS), _I32(CS), _F64(nvar)),
                shared_mem=cfg.ring_bytes)

    def run_archive(sidx, g0, gs):
        for g in range(gs):
            t = geo.shifts[g0 + g]
            tp, tr, tc = t
            if tr != d:
                continue
            _, _, lo, hi, ce = geo.region(t)
            c_lo, c_hi = (1, geo.C - d) if tc == d else (geo.C - 1 - tc, geo.C - tc)
            k = (tp + d) % 2
            n = (d - 1) * (hi[1] - lo[1]) * (c_hi - c_lo)
            if sw is not None:
                _launch(aux3, "nlm_archive3", (min(65535, (n + 255) // 256),), (256,),
                        (bufs[sidx * set_elems + g * geo.buf_elems:], arch[k * arch_slot:],
                         _I32(d - 1), _I32(lo[1]), _I32(hi[1]), _I32(c_lo), _I32(c_hi),
                         _I32(E1), _I32(CS), _I32(sw["NRB"]), _I32(sw["DW"])))
                continue
            _launch(aux, "nlm_archive", (min(65535, (n + 255) // 256),), (256,),
                    (bufs[sidx * set_elems + g * geo.buf_elems:], arch[k * arch_slot:],
                     _I32(d - 1), _I32(lo[1]), _I32(hi[1]), _I32(c_lo), _I32(c_hi),
                     _I32(E1), _I32(E2), _I32(CS)))

    maxc = geo.NC + d
    maxl = 1
    for k in range(3 - (nd - 1), 3):
        maxl *= geo.Nslot[k] + d

    dist_sw_ok = nd in (2, 3) and 1 <= offset <= 5
    aux_sw = aux + (("NLM_O", offset),)
    if dist_sw_ok:
        nch_out = -(-((N1 if nd == 3 else N2) + d) // _DIST_CHUNK)
        if nd == 3:
            nrt = -(-(N2 + d) // 8)
            sw_grid_y = nrt * nch_out
        else:
            sw_grid_y = -(-nch_out // 8)
        dist_sw_ok = sw_grid_y <= 65535

    dist3t_rpt = max(1, _SW_RPT)
    while dist3t_rpt > 1 and (2 * offset + 1) * (8 * dist3t_rpt + 2 * offset) * (32 + 2 * offset) * 8 > dev["smem_block"]:
        dist3t_rpt -= 1
    dist3t_ok = (sw is not None and _SW_DTILE > 0 and offset >= 1
                 and (2 * offset + 1) * (8 * dist3t_rpt + 2 * offset) * (32 + 2 * offset) * 8 <= dev["smem_block"])

    def run_dist(sidx, g0, gs, slot0, variant=0):
        if sw is not None and sw["nd"] == 2:
            _launch(aux3 + (("NLM_O2", offset),), "nlm_dist2t",
                    ((geo.NC + d + 31) // 32, (N2 + d + 31) // 32, gs), (32, 8),
                    (bufs[sidx * set_elems:], _I64(geo.buf_elems), cfg0.prm, _I32(g0),
                     mapsd[slot0 * geo.map_elems:], _I64(geo.map_elems),
                     _I32(sw["NRB"]), _I32(sw["DW"]), _I32(E2), _I32(geo.C), _I32(geo.MCS),
                     _I32(N2), _I32(geo.NC), _I32(pad), _I32(d),
                     _F64(den), _F64(K_c), _I64(tlo), _I64(thi), _I32(fastok), err))
            return
        rpt = dist3t_rpt
        if dist3t_ok:
            ch = _SW_DTILE
            nchk = -(-(N1 + d) // ch)
            _launch(aux3 + (("NLM_O", offset), ("NLM_RPT", rpt)), "nlm_dist3t",
                    ((geo.NC + d + 31) // 32, (N2 + d + 8 * rpt - 1) // (8 * rpt), gs * nchk), (32, 8),
                    (bufs[sidx * set_elems:], _I64(geo.buf_elems), cfg0.prm, _I32(g0),
                     mapsd[slot0 * geo.map_elems:], _I64(geo.map_elems),
                     _I32(sw["NRB"]), _I32(sw["DW"]), _I32(E2), _I32(geo.C), _I32(M2), _I32(geo.MCS),
                     _I32(N1), _I32(N2), _I32(geo.NC), _I32(pad), _I32(d), _I32(ch), _I32(nchk),
                     _F64(den), _F64(K_c), _I64(tlo), _I64(thi), _I32(fastok), err))
            return
        if sw is not None:
            _launch(aux3, "nlm_dist3", ((maxc + 31) // 32, min(65535, (maxl + 7) // 8), gs), (32, 8),
                    (bufs[sidx * set_elems:], _I64(geo.buf_elems), cfg0.prm, _I32(g0),
                     mapsd[slot0 * geo.map_elems:], _I64(geo.map_elems),
                     _I32(sw["NRB"]), _I32(sw["DW"]), _I32(M1), _I32(M2), _I32(geo.MCS),
                     _I32(N1), _I32(N2), _I32(geo.NC), _I32(pad), _I32(d), _I32(offset),
                     _F64(den), _F64(K_c), _I64(tlo), _I64(thi), _I32(fastok), err))
            return
        args =(bufs[sidx * set_elems:], _I64(geo.buf_elems), cfg0.prm, _I32(g0),
                mapsd[slot0 * geo.map_elems:], _I64(geo.map_elems),
                _I32(E1), _I32(E2), _I32(CS), _I32(M1), _I32(M2), _I32(geo.MCS),
                _I32(N0), _I32(N1), _I32(N2), _I32(geo.NC), _I32(pad), _I32(d), _I32(offset),
                _F64(den), _F64(K_c), _I64(tlo), _I64(thi), _I32(fastok), err)
        if variant and dist_sw_ok:
            _launch(aux_sw, "nlm_dist_sw", ((maxc + 31) // 32, sw_grid_y, gs), (32, 8),
                    args + (_I32(_DIST_CHUNK),))
        else:
            _launch(aux, "nlm_dist", ((maxc + 31) // 32, min(65535, (maxl + 7) // 8), gs), (32, 8),
                    args)

    # distance kernel: tuned choice, or timed on the (serialised) tuning batches
    dist_choice = plan.dist if plan.dist is not None else 0
    if _DIST_OVERRIDE is not None:
        dist_choice = int(_DIST_OVERRIDE)
    dsched = {}
    if dist_sw_ok and plan.dist is None and _DIST_OVERRIDE is None and len(trials) >= 2:
        for b in range(min(len(trials), 6) // 2 * 2):
            dsched[b] = b % 2
        _precompile(aux_sw, "nlm_dist_sw")
    dist_ev = []
    dtrial_ev = []

    # persistent integral CTAs (cap per SM) so the other stream's distance /
    # accumulation kernels find room on every SM.  Decided by whole-call wall
    # time over the next calls of this problem class (one setting per call).
    tkey = _tune_key(dev, geo)
    cap_now, cap_explore = 0, None
    chosen_ci = [0]
    if _CAP_OVERRIDE is not None:
        cap_now = int(_CAP_OVERRIDE)
    elif not _CAP_EXPLORE:
        cap_now = 0
    elif plan.cap is not None:
        cap_now = int(plan.cap)
    elif (plan.source == "cache" and nbuf == 2 and not profiling and _ONLINE_TUNE
          and _max_shifts is None and tkey in _tuned_table()
          and sum(batch_ops) / (0.3 * dev["fp64_ops_per_s"]) > _CAP_MIN_SECONDS):
        occ0 = cfgs[0].measure(geo, dev, var_on)
        bmax = occ0["blocks_per_sm"] if occ0 else cfgs[0].blocks_per_sm(geo, dev)
        settings = [0] + sorted({max(1, bmax - 1), max(1, (bmax + 1) // 2)} - {0, bmax}, reverse=True)
        samples = _tuned_extra.get(tkey, {}).get("cap_t", {})
        todo = [c for c in settings if str(c) not in samples]
        if todo:
            cap_now = cap_explore = todo[0]
        else:
            cap_now = min(settings, key=lambda c: samples[str(c)][0] / samples[str(c)][1])

    acc_grid = ((geo.NC + 31) // 32, max(1, min(65535, (N0 * N1 * N2 + 7) // 8)))

    def run_acc(g0, kk):
        _launch(aux, "nlm_acc", acc_grid, (32, 8),
                (P, mapsd, _I64(geo.map_elems), dm_d, dp_d, od_d, _I32(g0), _I32(kk), W, R,
                 _I32(E1), _I32(E2), _I32(CS), _I32(M1), _I32(M2), _I32(geo.MCS),
                 _I32(N0), _I32(N1), _I32(N2), _I32(geo.NC), _I32(pad), _I32(d), napp))

    # ---- main loop over shifts, in scikit-image order -----------------------
    # Stream A: integral (+ archive copies) of batch b into buffer set b % nbuf.
    # Stream B: distance maps of batch b, then the ordered accumulation of each
    # completed group.  Dependencies: dist(b) after int(b); int(b) after
    # dist(b - nbuf) (buffer reuse).  Tuning and profiling batches run serially.
    cfg0 = used_cfgs[0]
    for c in (sw_list if sw_sched else ()):                  # compile outside the timed trials
        _precompile(sw_defs(c), "nlm_int3" if c["nd"] == 3 else "nlm_int2")
    sA, sB = _streams(cp)
    tail_B = ev(cur)
    sA.wait_event(tail_B)
    sB.wait_event(tail_B)
    trial_ev = []
    chosen = 0
    tuning = None
    dist_tuning = None
    ntrial = len(trials)
    try:
        for b, (g0, gs, slot0, grp) in enumerate(batches):
            in_trial = b < ntrial
            ci = sched[b] if in_trial else chosen
            cfg = used_cfgs[ci]
            sidx = b % nbuf
            with sA:
                if b >= nbuf:
                    sA.wait_event(dist_ev[b - nbuf])
                if profiling or in_trial:
                    sA.wait_event(tail_B)
                if b < len(sw_sched):
                    sA.wait_event(tail_B)
                    e0 = ev(sA, True)
                    run_int(cfg, sidx, g0, gs, ci, b, sw_list[sw_sched[b]])
                    sw_trial.append((sw_sched[b], e0, ev(sA, True), batch_ops[b]))
                elif in_trial:
                    e0 = ev(sA, True)
                    run_int(cfg, sidx, g0, gs, ci, b)
                    trial_ev.append((ci, e0, ev(sA, True), batch_ops[b]))
                else:
                    timed("integral", sA, lambda: run_int(cfg, sidx, g0, gs, ci, b))
                if geo.archive and sw is None:
                    timed("archive", sA, lambda: run_archive(sidx, g0, gs))
                e_int = ev(sA)
            with sB:
                sB.wait_event(e_int)
                if b in dsched:
                    d0 = ev(sB, True)
                    run_dist(sidx, g0, gs, slot0, dsched[b])
                    dtrial_ev.append((dsched[b], d0, ev(sB, True), sum(geo.vox_box[g0:g0 + gs])))
                else:
                    timed("distance", sB, lambda: run_dist(sidx, g0, gs, slot0, dist_choice))
                dist_ev.append(ev(sB))
                if grp is not None:
                    timed("accumulate", sB, lambda: run_acc(*grp))
                tail_B = ev(sB)
            if sw_sched and b == len(sw_sched) - 1:
                rt = {}
                for c, e0, e1, ops in sw_trial:          # best of the rounds per candidate
                    e1.synchronize()
                    t_ = cp.cuda.get_elapsed_time(e0, e1) * 1e-3 / max(ops, 1)
                    rt[c] = min(rt.get(c, t_), t_)
                best_c = min(rt, key=rt.get)
                sw = sw_list[best_c]
                sw_tuning = {f"W{sw_list[c]['W']}K{sw_list[c]['K']}": round(rt[c] * 1e12, 3) for c in sorted(rt)}
                tk = _tune_key(dev, geo)
                ex_ = dict(_tuned_extra.get(tk, {}), sweep=[sw["W"], sw["K"]], sweep_ps=sw_tuning)
                _tuned_store(dev, geo, _tuned_table().get(tk, (used_cfgs[0].tile, G, K)), extra=ex_)
            if ntrial and b == ntrial - 1:
                acc_t = {}
                for c, e0, e1, ops in trial_ev:
                    e1.synchronize()
                    a = acc_t.setdefault(c, [0.0, 0])
                    a[0] += cp.cuda.get_elapsed_time(e0, e1) * 1e-3
                    a[1] += ops
                rate = {c: v[0] / max(v[1], 1) for c, v in acc_t.items()}
                chosen = min(rate, key=rate.get)
                chosen_ci[0] = chosen
                tuning = {str(used_cfgs[c].tile): round(rate[c] * 1e12, 3) for c in sorted(rate)}
                dacc = {}
                for v_, e0, e1, nvox in dtrial_ev:
                    e1.synchronize()
                    a = dacc.setdefault(v_, [0.0, 0])
                    a[0] += cp.cuda.get_elapsed_time(e0, e1) * 1e-3
                    a[1] += nvox
                if len(dacc) == 2:
                    drate = {v_: a[0] / max(a[1], 1) for v_, a in dacc.items()}
                    dist_choice = min(drate, key=drate.get)
                    dist_tuning = {("plane-sweep" if v_ else "classic"): round(drate[v_] * 1e12, 3)
                                   for v_ in sorted(drate)}
                _tuned_store(dev, geo, (used_cfgs[chosen].tile, G, K),
                             extra=({"dist": int(dist_choice), "dist_ps": dist_tuning} if dsched else {}))
    finally:
        eA = ev(sA)
        eB = ev(sB)
        cur.wait_event(eA)
        cur.wait_event(eB)

    del bufs, mapsd, flags, arch
    out = cp.empty(geo.ncrop * nch, dtype=dtype)
    timed("finalize", cur, lambda: _launch(
        aux, "nlm_final_f32" if dtype == np.float32 else "nlm_final_f64",
        (min(65535, (geo.ncrop * nch + 255) // 256),), (256,), (W, R, out, _I64(geo.ncrop * nch))))
    if int(err.get()[0]) != 0:  # pragma: no cover - only for absurd parameters
        raise NotImplementedError("nlm_cuda: these parameters produce subnormal patch weights "
                                  "that cannot be represented exactly; please report")
    applied = int(napp.get()[0])
    out = out.reshape(tuple(spatial) + (nch,))
    cur.synchronize()
    elapsed = time.perf_counter() - t_start
    final_tile = used_cfgs[chosen].tile
    if _max_shifts is not None:
        return elapsed, (final_tile, G, K)
    ops = _fast_fp64_ops(geo, var_on, applied)
    total_ops = float(sum(ops.values()))
    rate = dev["fp64_ops_per_s"]
    info = dict(mode="fast", ndim=nd, channels=nch, shifts=nsh,
                tile=final_tile if sw is None else ("sweep", sw["W"], sw["K"], sw["L"], sw.get("CPS", 1)),
                concurrent_shifts=G, group=K, buffer_sets=nbuf, plan_source=plan.source,
                device=dev["name"], seconds=elapsed, applied_contributions=applied,
                required_fp64_ops=total_ops, required_fp64_ops_by_kernel=ops,
                device_fp64_ops_per_s=rate, fp64_bound_seconds=total_ops / rate,
                fp64_roofline_fraction=total_ops / (elapsed * rate))
    fc = used_cfgs[chosen]
    if sw is not None:
        occ = _kernel_occupancy(sw_defs(sw), "nlm_int3" if sw["nd"] == 3 else "nlm_int2",
                                32 * sw["W"], sw["smem"])
        if occ is not None:
            info["integral_kernel"] = dict(occ, kernel="sweep", threads_per_block=32 * sw["W"],
                                           warps_per_sm=occ["blocks_per_sm"] * sw["W"],
                                           shared_bytes_per_block=sw["smem"])
        occ = None
    else:
        occ = fc.measure(geo, dev, var_on)
    if occ is not None:
        info["integral_kernel"] = dict(occ, threads_per_block=fc.nthreads,
                                       warps_per_sm=occ["blocks_per_sm"] * ((fc.nthreads + 31) // 32),
                                       shared_bytes_per_block=fc.ring_bytes)
    ex = _tuned_extra.get(tkey, {})
    if cap_explore is not None and tkey in _tuned_table():
        samples = dict(ex.get("cap_t", {}))
        acc_ = samples.get(str(cap_explore), [0.0, 0])
        samples[str(cap_explore)] = [acc_[0] + elapsed / max(total_ops, 1.0), acc_[1] + 1]
        ex = dict(ex, cap_t=samples)
        occ0 = cfgs[0].measure(geo, dev, var_on)
        bmax = occ0["blocks_per_sm"] if occ0 else cfgs[0].blocks_per_sm(geo, dev)
        settings = [0] + sorted({max(1, bmax - 1), max(1, (bmax + 1) // 2)} - {0, bmax}, reverse=True)
        if all(str(c) in samples for c in settings):
            ex["cap"] = min(settings, key=lambda c: samples[str(c)][0] / samples[str(c)][1])
        _tuned_store(dev, geo, _tuned_table()[tkey], extra=ex)
    info["persistent_ctas_per_sm"] = cap_now
    if sw_explore is not None:
        tk = _tune_key(dev, geo)
        ex_ = dict(_tuned_extra.get(tk, {}))
        smp = dict(ex_.get("sweep_t", {}))
        smp[f"W{sw_explore['W']}K{sw_explore['K']}"] = elapsed / max(total_ops, 1.0)
        ex_["sweep_t"] = smp
        if all(f"W{c['W']}K{c['K']}" in smp for c in sw_list):
            b_ = min(sw_list, key=lambda c: smp[f"W{c['W']}K{c['K']}"])
            ex_["sweep"] = [b_["W"], b_["K"]]
            ex_["sweep_ps"] = {k: round(v * 1e12, 3) for k, v in smp.items()}
        _tuned_store(dev, geo, _tuned_table().get(tk, (used_cfgs[0].tile, G, K)), extra=ex_)
    if sw_tuning is not None:
        info["online_tuning_sweep_ps_per_op"] = sw_tuning
    # more tuning to come on the next call(s): kernel variants were just timed
    # (the persistent-CTA cap is explored next), or a cap exploration is open
    info["tuning_complete"] = not ((tuning is not None and nbuf == 2 and _CAP_EXPLORE)
                                   or (cap_explore is not None and "cap" not in ex)
                                   or sw_pending
                                   or (sw_explore is not None
                                       and "sweep" not in _tuned_extra.get(_tune_key(dev, geo), {})))
    if ex.get("cap_t"):
        info["cap_tuning_ps_per_op"] = {k: round(v[0] / v[1] * 1e12, 3) for k, v in ex["cap_t"].items()}
    if dist_tuning is None and ex.get("dist_ps"):
        dist_tuning = ex["dist_ps"]
    if sw is not None:
        info["distance_kernel"] = "tiled" if (sw["nd"] == 2 or dist3t_ok) else "classic"
    else:
        info["distance_kernel"] = "plane-sweep" if (dist_choice and dist_sw_ok) else "classic"
    if dist_tuning is not None:
        info["online_tuning_distance_ps_per_voxel"] = dist_tuning
    if tuning is not None:
        info["plan_source"] = "online"
        info["online_tuning_ps_per_op"] = tuning
    if profiling:
        fam_t = {}
        for fam, e0, e1 in prof:
            fam_t[fam] = fam_t.get(fam, 0.0) + cp.cuda.get_elapsed_time(e0, e1) * 1e-3
        info["profile"] = {
            fam: dict(seconds=t, fp64_ops=float(ops.get(fam, 0)),
                      fp64_fraction=(float(ops.get(fam, 0)) / (t * rate)) if t > 0 else 0.0)
            for fam, t in fam_t.items()}
    _last_info.clear()
    _last_info.update(info)
    if out_is_gpu:
        return cp.squeeze(out)
    return np.squeeze(cp.asnumpy(out))


def _fast_fp64_ops(geo, var_on, applied):
    """FP64 operations scikit-image's fast algorithm performs, per kernel family:
    integral recurrence, corner sums (+ the distance division), the applied
    (non-skipped) weight/result updates and the final normalisation.  Operations
    that are exact and free on the GPU (comparisons, the fast_exp bit trick) are
    not counted, so the reported fraction is conservative."""
    corners = {2: 3, 3: 7, 4: 15}[geo.nd]
    return {"integral": geo.int_terms(var_on) * sum(geo.vox_int),
            "distance": (corners + 1) * sum(geo.vox_box),
            "accumulate": (1 + 2 * geo.nch) * int(applied),
            "finalize": geo.ncrop * geo.nch}


def _fast_no_shift(shape, nd, pad, offset, dtype, xp, d):
    """Fast-mode cases without any shift (patch_distance < 0) or with empty data,
    evaluated exactly like the Cython loops (no GPU work needed): weights stay
    zero, so the normalisation loop over [offset, n-offset) produces 0/0."""
    padded_shape = tuple(n + 2 * pad for n in shape[:nd]) + (shape[nd],)
    result = np.zeros(padded_shape, dtype=np.float64)
    lo = pad if nd == 2 else offset   # the 2-D Cython normalises over [pad_size, n-pad_size)
    if d < 0 and lo >= 0:
        sl = tuple(slice(lo, max(lo, n - lo)) for n in padded_shape[:-1])
        result[sl] = np.nan
    crop = tuple(slice(pad, -pad) for _ in range(nd))
    out = np.squeeze(np.asarray(result[crop], dtype=dtype))
    return xp.asarray(out) if xp is not np else out


def _fast_nl_means_denoising_2d(image, s=7, d=11, h=0.1, var=0.0):
    return _fast_impl(image, s, d, h, var, 2)


def _fast_nl_means_denoising_3d(image, s=5, d=7, h=0.1, var=0.0):
    return _fast_impl(image, s, d, h, var, 3)


def _fast_nl_means_denoising_4d(image, s=3, d=3, h=0.1, var=0.0):
    return _fast_impl(image, s, d, h, var, 4)


# ---------------------------------------------------------------------------
#                       CLASSIC MODE (Buades et al.)
# ---------------------------------------------------------------------------
def _cy_memview_imul(w, factor, dtype):
    """Cython ``w *= factor`` where ``w`` is a typed memoryview: the memoryview
    has no number slots, so Python falls back to ``factor.__rmul__`` (numpy),
    and the product is coerced back into the typed memoryview."""
    mv = memoryview(w)
    mv *= factor
    res = np.ascontiguousarray(mv)
    if res.dtype != dtype:
        exp = "float" if dtype == np.float32 else "double"
        got = "double" if res.dtype == np.float64 else str(res.dtype)
        raise ValueError(f"Buffer dtype mismatch, expected '{exp}' but got '{got}'")
    return res


def _slow_common(image, s, d, h, var, nd):
    _cy_dispatch(image)
    s = _cy_ssize(s)
    d = _cy_ssize(d)
    h = _cy_double(h)
    var = _cy_double(var)
    dtype = _cy_buffer(image, 3)
    if s % 2 == 0:
        s += 1
    return dtype, s, d, h, var


def _slow_weights(nd, s, offset, h, dtype, n_channels):
    """Gaussian patch weights exactly as computed in the Cython code (numpy)."""
    A = float(dtype((s - 1.0) / 4.0))                     # cdef np_floats A
    range_vals = np.arange(-offset, offset + 1, dtype=dtype)
    if nd == 2:
        xg_row, xg_col = np.meshgrid(range_vals, range_vals, indexing="ij")
        w = np.ascontiguousarray(np.exp(-(xg_row * xg_row + xg_col * xg_col) / (2 * A * A)))
        w = _cy_memview_imul(w, 1.0 / (n_channels * np.sum(w) * h * h), dtype)
    else:
        xg_pln, xg_row, xg_col = np.meshgrid(range_vals, range_vals, range_vals, indexing="ij")
        w = np.ascontiguousarray(
            np.exp(-(xg_pln * xg_pln + xg_row * xg_row + xg_col * xg_col) / (2 * A * A)))
        w = _cy_memview_imul(w, 1.0 / (np.sum(w) * h * h), dtype)
    return w


def _gather_pad(image_d, maps, dtype, cp):
    idx = [cp.asarray(m.astype(np.int64)) for m in maps]
    out = image_d
    for ax, ix in enumerate(idx):
        out = cp.take(out, ix, axis=ax)
    return cp.ascontiguousarray(out.astype(dtype, copy=False))


def _nl_means_denoising_2d(image, s=7, d=11, h=0.1, var=0.0):
    dtype, s, d, h, var = _slow_common(image, s, d, h, var, 2)
    offset = _cdiv(s, 2)
    shape = tuple(int(n) for n in image.shape)
    n_row, n_col, n_ch = shape
    maps = _pad_index_maps(shape, ((offset, offset), (offset, offset), (0, 0)))
    out_is_gpu = _is_cupy(image)
    w = _slow_weights(2, s, offset, h, dtype, n_ch)
    var2 = var * 2
    if d < 0 or image.size == 0:
        res = np.full(shape, np.nan, dtype=dtype) if d < 0 else np.empty(shape, dtype=dtype)
        res = np.squeeze(res)
        return _cupy().asarray(res) if out_is_gpu else res
    cp = _cupy()
    dev = _device_info()
    t_start = time.perf_counter()
    img_d = image if out_is_gpu else cp.asarray(image)
    padded = _gather_pad(img_d, maps, dtype, cp)
    pcol = padded.shape[1]
    itemsize = np.dtype(dtype).itemsize
    BX, BY = 32, 8
    gx, gy = (n_col + BX - 1) // BX, (n_row + BY - 1) // BY
    span = max(s, 1)
    tile_bytes = (BY + 2 * max(d, 0) + span) * (BX + 2 * max(d, 0) + span) * n_ch * itemsize
    use_smem = tile_bytes <= min(dev["smem_block"], 48 * 1024)
    creg = s > 0 and s * s * n_ch <= (49 if dtype == np.float32 else 25)
    defs = (("NLM_KIND_SLOW2D", 1), ("NLM_REAL", "float" if dtype == np.float32 else "double"),
            ("NLM_PS", s), ("NLM_NCH", n_ch), ("NLM_VAR", 1 if dtype(var2) != 0 else 0),
            ("NLM_SMEM", 1 if use_smem else 0), ("NLM_CREG", 1 if creg else 0),
            ("NLM_BX", BX), ("NLM_BY", BY))
    out = cp.empty(shape, dtype=dtype)
    wd = cp.asarray(w.reshape(-1))
    per_row = n_col * min(2 * d + 1, n_row) * min(2 * d + 1, n_col) * max(s, 1) ** 2 * n_ch * 5
    rows = _slab(per_row, n_row, BY, dev, dtype)
    for r0 in range(0, n_row, rows):
        nr = min(rows, n_row - r0)
        _launch(defs, "nlm_slow2d", (gx, (nr + BY - 1) // BY), (BX, BY),
                (padded, wd, dtype(var2), _I32(d), _I32(n_row), _I32(n_col), _I32(pcol), out,
                 _I32(r0)),
                shared_mem=tile_bytes if use_smem else 0)
    cp.cuda.get_current_stream().synchronize()
    _record_slow(2, n_ch, dev, t_start)
    if out_is_gpu:
        return cp.squeeze(out)
    return np.squeeze(cp.asnumpy(out))


def _nl_means_denoising_3d(image, s=7, d=11, h=0.1, var=0.0):
    dtype, s, d, h, var = _slow_common(image, s, d, h, var, 3)
    offset = _cdiv(s, 2)
    shape = tuple(int(n) for n in image.shape)
    n_pln, n_row, n_col = shape
    maps = _pad_index_maps(shape, ((offset, offset),) * 3)
    out_is_gpu = _is_cupy(image)
    w = _slow_weights(3, s, offset, h, dtype, 1)
    var2 = var * 2
    if d < 0 or image.size == 0:
        res = np.full(shape, np.nan, dtype=dtype) if d < 0 else np.empty(shape, dtype=dtype)
        return _cupy().asarray(res) if out_is_gpu else res
    cp = _cupy()
    dev = _device_info()
    t_start = time.perf_counter()
    img_d = image if out_is_gpu else cp.asarray(image)
    padded = _gather_pad(img_d, maps, dtype, cp)
    prow, pcol = padded.shape[1], padded.shape[2]
    BX, BY, BZ = 32, 4, 2
    defs = (("NLM_KIND_SLOW3D", 1), ("NLM_REAL", "float" if dtype == np.float32 else "double"),
            ("NLM_PS", s), ("NLM_VAR", 1 if dtype(var2) != 0 else 0),
            ("NLM_BX", BX), ("NLM_BY", BY), ("NLM_BZ", BZ))
    out = cp.empty(shape, dtype=dtype)
    wd = cp.asarray(w.reshape(-1))
    nw = s * s * s if s > 0 else 0
    win = min(2 * d + 1, n_pln) * min(2 * d + 1, n_row) * min(2 * d + 1, n_col)
    per_pln = n_row * n_col * win * max(nw, 1) * 5
    plns = _slab(per_pln, n_pln, BZ, dev, dtype)
    for p0 in range(0, n_pln, plns):
        npl = min(plns, n_pln - p0)
        _launch(defs, "nlm_slow3d",
                ((n_col + BX - 1) // BX, (n_row + BY - 1) // BY, (npl + BZ - 1) // BZ), (BX, BY, BZ),
                (padded, wd, dtype(var2), _I32(d), _I32(n_pln), _I32(n_row), _I32(n_col),
                 _I32(prow), _I32(pcol), out, _I32(p0)),
                shared_mem=max(nw, 1) * np.dtype(dtype).itemsize)
    cp.cuda.get_current_stream().synchronize()
    _record_slow(3, 1, dev, t_start)
    return out if out_is_gpu else cp.asnumpy(out)


# Keep every kernel launch well below the Windows WDDM watchdog (TDR, ~2 s):
# work per launch is bounded by ~0.25 s at the device's peak rate.
_LAUNCH_SECONDS = 0.25


def _slab(per_unit_ops, n_units, align, dev, dtype):
    rate = dev["fp64_ops_per_s"] * (1.0 if dtype == np.float64 else 16.0)
    units = int(_LAUNCH_SECONDS * rate // max(per_unit_ops, 1))
    units = max(align, units // align * align)
    return min(units, max(align, n_units))


def _record_slow(nd, nch, dev, t_start):
    _last_info.clear()
    _last_info.update(dict(mode="classic", ndim=nd, channels=nch, device=dev["name"],
                           seconds=time.perf_counter() - t_start))


def autotune(image, patch_size=7, patch_distance=11, h=0.1, sigma=0.0, *,
             channel_axis=None, preserve_range=False, max_shifts=None, save=True,
             verbose=True):
    """Benchmark the fast-mode execution plans on *this* GPU for problems like
    ``image`` and remember the fastest (in memory and in a JSON file, see
    ``NLM_CUDA_TUNE_FILE``).  Every plan produces bit-identical results, so
    tuning only affects speed.  Later calls on the same GPU model with the
    same dimensionality, channel count, patch geometry and a similar volume
    size use the tuned plan automatically.

    Returns ``(best_plan, timings)`` where a plan is ``(tile, G, K)``.
    """
    xp = _xp_of(image)
    if channel_axis is not None:
        image = xp.moveaxis(image, channel_axis, -1)
    else:
        image = image[..., np.newaxis]
    nd = image.ndim - 1
    if nd < 2 or nd > 4:
        raise NotImplementedError("autotune supports 2D, 3D and 4D images")
    image = _convert_to_float(image, preserve_range, xp)
    if not image.flags.c_contiguous:
        image = xp.ascontiguousarray(image)
    var = sigma * sigma
    s = int(patch_size) + (1 if int(patch_size) % 2 == 0 else 0)
    d = int(patch_distance)
    if d < 0 or s < 1:
        raise ValueError("autotune needs patch_size >= 1 and patch_distance >= 0")
    o = s // 2
    pad = o + d + 1
    spatial = tuple(int(n) for n in image.shape[:nd])
    geo = _FastGeometry(nd, spatial, int(image.shape[nd]), s, d, o, pad,
                        image.dtype == np.float32)
    dev = _device_info()
    iteration = (2 * d + 1) ** (nd - 2) * (d + 1) if nd > 2 else (d + 1)
    nrun = max_shifts or int(min(len(geo.shifts), max(2 * iteration, 128)))
    if geo.natural:
        Gs = [1]
    else:
        g_hi = min(_GMAX, len(geo.shifts),
                   (2 * d + 1) * (d + 1) if geo.archive else _GMAX)
        Gs = sorted({g_hi, max(1, g_hi // 2), max(1, g_hi // 4)}, reverse=True)
    timings = {}
    tiles = list(_TILES[nd])
    if not geo.natural:
        tiles += [_TileConfig(geo, t).variant(geo, pref=1).tile for t in _TILES[nd]]
    tiles += [_TileConfig(geo, t).variant(geo, pref=0 if geo.natural else 1, wb=1).tile
              for t in _TILES[nd]]
    if geo.nch == 1:
        tiles += [_TileConfig(geo, t).variant(geo, pref=0 if geo.natural else 1, wb=1, pst=1).tile
                  for t in _TILES[nd]]
    for tile in tiles:
        for G in Gs:
            plan = (tile, G, _KMAX)
            try:
                _fast_impl(image, s, d, h, var, nd, _override=plan, _max_shifts=min(nrun, 2 * G))
                t, used = _fast_impl(image, s, d, h, var, nd, _override=plan, _max_shifts=nrun)
            except MemoryError:
                break
            if used in timings:
                continue
            timings[used] = t / nrun
            if verbose:
                print(f"nlm_cuda.autotune: tile={tile} G={used[1]:>2} K={used[2]:>2} "
                      f"{1e3 * t / nrun:9.3f} ms/shift", flush=True)
    best = min(timings, key=timings.get)
    _tuned_store(dev, geo, best, save=save)
    if verbose:
        print(f"nlm_cuda.autotune: best plan {best} on {dev['name']}")
    return best, timings


def _dp_bench():
    """Measured FP64 add throughput (ops/s, all SMs, 8 independent chains per
    thread) and dependent-add latency (cycles at the nominal clock)."""
    cp = _cupy()
    dev = _device_info()
    out = cp.zeros(dev["sms"] * 64, dtype=np.float64)
    res = {}
    for ilp, blocks, threads, iters, key in ((8, dev["sms"] * 16, 256, 1024, "throughput"),
                                             (1, 1, 32, 8192, "latency")):
        defs = (("NLM_KIND_AUX", 1), ("NLM_NDIM", 2), ("NLM_NCH", 1), ("NLM_PF32", 0),
                ("NLM_DPB_ILP", ilp))
        args = (out, _I32(iters), _F64(1.0000001))
        _launch(defs, "nlm_dpbench", (blocks,), (threads,), args)       # warm-up
        best = float("inf")
        for _ in range(5):
            e0 = cp.cuda.Event()
            e0.record()
            _launch(defs, "nlm_dpbench", (blocks,), (threads,), args)
            e1 = cp.cuda.Event()
            e1.record()
            e1.synchronize()
            best = min(best, cp.cuda.get_elapsed_time(e0, e1) * 1e-3)
        if key == "throughput":
            res["fp64_add_ops_per_s"] = blocks * threads * iters * ilp / best
        else:
            res["fp64_add_latency_cycles"] = best * dev["clock_khz"] * 1e3 / iters
    res["nominal_fp64_ops_per_s"] = dev["fp64_ops_per_s"]
    res["measured_fraction_of_nominal"] = res["fp64_add_ops_per_s"] / dev["fp64_ops_per_s"]
    return res


def diagnose(shape=(128, 128, 128), patch_size=7, patch_distance=3, h=0.1, dtype=np.float32,
             repeats=2, verbose=True):
    """Bottleneck analysis of the fast mode's integral pass on this GPU.

    Runs one fixed plan with the integral kernel in several *diagnostic*
    variants that each remove one cost (global neighbour loads, inter-tile
    waits and barriers, integral stores, padded-image loads) and reports the
    integral pass time of each, plus the measured FP64 add throughput and
    latency of the device.  Whatever removal speeds the kernel up most is the
    bottleneck.  Results of the diagnostic variants are wrong by design and
    are discarded; nothing is cached.  Returns a dict (JSON-serialisable)."""
    global _INT_EXTRA_DEFINES, _force_config, _PROFILE, _ABL3, _SWEEP3
    cp = _cupy()
    rng = np.random.default_rng(0)
    img = rng.random(shape).astype(dtype)
    old = (_INT_EXTRA_DEFINES, _force_config, _PROFILE, _ABL3, _SWEEP3)
    out = dict(shape=list(shape), patch_size=patch_size, patch_distance=patch_distance,
               dtype=np.dtype(dtype).name)
    try:
        out["fp64_microbenchmark"] = _dp_bench()
        _PROFILE = False
        denoise_nl_means(img, patch_size=patch_size, patch_distance=patch_distance, h=h)
        info = last_run_info()
        tile = tuple(info["tile"])
        if tile and tile[0] == "sweep":
            return _diagnose_sweep(out, img, info, patch_size, patch_distance, h, repeats, verbose)
        S = tile[3] if len(tile) > 3 else 1
        minb = tile[5] if len(tile) > 5 else 1
        G, K, nbuf = info["concurrent_shifts"], info["group"], info["buffer_sets"]
        out["plan"] = [list(tile), G, K, nbuf]
        variants = [("baseline", tile[:3] + (S, 0, minb), ()),
                    ("neighbour prefetch (PREF)", tile[:3] + (S, 1, minb), ()),
                    ("staged coalesced stores (WB)", tile[:3] + (S, 0, minb, 1), ()),
                    ("PREF + WB", tile[:3] + (S, 1, minb, 1), ()),
                    ("staged image loads (WB + PST)", tile[:3] + (S, 0, minb, 1, 1), ()),
                    ("PREF + WB + PST", tile[:3] + (S, 1, minb, 1, 1), ()),
                    ("no global neighbour loads", tile[:3] + (S, 0, minb), (("NLM_ABL", 1),)),
                    ("no waits / barriers / publication", tile[:3] + (S, 0, minb), (("NLM_ABL", 2),)),
                    ("no integral stores", tile[:3] + (S, 0, minb), (("NLM_ABL", 4),)),
                    ("no padded-image loads", tile[:3] + (S, 0, minb), (("NLM_ABL", 8),)),
                    ("arithmetic + ring only (all removed)", tile[:3] + (S, 0, minb), (("NLM_ABL", 15),))]
        if len(img.shape) == 4:
            variants = [v for v in variants if "PREF" not in v[0]]
        _PROFILE = True
        res = {}
        for name, t, extra in variants:
            _INT_EXTRA_DEFINES = extra
            _force_config = (t, G, K, nbuf)
            best = None
            for _ in range(max(1, repeats)):
                try:
                    denoise_nl_means(img, patch_size=patch_size, patch_distance=patch_distance, h=h)
                except NotImplementedError:      # garbage distances of a diagnostic variant
                    pass
                li = last_run_info()
                pr = li.get("profile", {}).get("integral")
                if pr is not None and (best is None or pr["seconds"] < best["seconds"]):
                    best = dict(seconds=pr["seconds"], fp64_fraction=pr["fp64_fraction"])
            if best is not None:
                best["kernel"] = li.get("integral_kernel")
                res[name] = best
            if verbose and best is not None:
                k = best.get("kernel") or {}
                print(f"nlm_cuda.diagnose: {name:<38} {1e3 * best['seconds']:9.2f} ms "
                      f"({100 * best['fp64_fraction']:5.1f}% of FP64 peak)  regs={k.get('regs')} "
                      f"blocks/SM={k.get('blocks_per_sm')} spill={k.get('spill_bytes')}", flush=True)
        out["integral_variants"] = res
    finally:
        _INT_EXTRA_DEFINES, _force_config, _PROFILE, _ABL3, _SWEEP3 = old
    return out


def _diagnose_sweep(out, img, info, patch_size, patch_distance, h, repeats, verbose):
    """diagnose() for the sweep integral kernel (the caller restores the globals)."""
    global _ABL3, _SWEEP3, _PROFILE, _force_config
    out["plan"] = [list(info["tile"]), info["concurrent_shifts"], info["group"], info["buffer_sets"]]
    variants = [("sweep kernel (baseline)", 0, True),
                ("sweep: no integral stores", 1, True),
                ("sweep: no image / read-back loads", 2, True),
                ("sweep: no barriers", 4, True),
                ("sweep: arithmetic + shuffles only", 7, True),
                ("previous tiled-wavefront kernel", 0, False)]
    if img.ndim != 3:
        variants = [variants[0], variants[-1]]
    _PROFILE = True
    _force_config = None
    res = {}
    for name, abl, sweep in variants:
        _ABL3, _SWEEP3 = abl, sweep
        best = None
        for _ in range(max(1, repeats)):
            try:
                denoise_nl_means(img, patch_size=patch_size, patch_distance=patch_distance, h=h)
            except NotImplementedError:      # garbage distances of a diagnostic variant
                pass
            li = last_run_info()
            pr = li.get("profile", {}).get("integral")
            if pr is not None and (best is None or pr["seconds"] < best["seconds"]):
                best = dict(seconds=pr["seconds"], fp64_fraction=pr["fp64_fraction"])
        if best is not None:
            best["kernel"] = li.get("integral_kernel")
            res[name] = best
        if verbose and best is not None:
            k = best.get("kernel") or {}
            print(f"nlm_cuda.diagnose: {name:<38} {1e3 * best['seconds']:9.2f} ms "
                  f"({100 * best['fp64_fraction']:5.1f}% of FP64 peak)  regs={k.get('regs')} "
                  f"blocks/SM={k.get('blocks_per_sm')} spill={k.get('spill_bytes')}", flush=True)
    out["integral_variants"] = res
    return out


# ---------------------------------------------------------------------------
#                               public API
# ---------------------------------------------------------------------------
@_channel_as_last_axis
def denoise_nl_means(
    image,
    patch_size=7,
    patch_distance=11,
    h=0.1,
    fast_mode=True,
    sigma=0.0,
    *,
    preserve_range=False,
    channel_axis=None,
):
    """Perform non-local means denoising on 2D-4D grayscale or RGB images.

    GPU implementation, bitwise identical to
    ``skimage.restoration.denoise_nl_means`` (scikit-image 0.26).  Same
    parameters, same defaults, same return value, same exceptions; see the
    scikit-image documentation for the meaning of every parameter.

    Parameters
    ----------
    image : 2D, 3D or 4D ndarray (NumPy or CuPy), grayscale or multichannel
    patch_size : int, optional
    patch_distance : int, optional
    h : float, optional
    fast_mode : bool, optional
    sigma : float, optional
    preserve_range : bool, optional
    channel_axis : int or None, optional

    Returns
    -------
    result : ndarray
        Denoised image (a CuPy array if ``image`` was a CuPy array).
    """
    xp = _xp_of(image)
    if channel_axis is None:
        multichannel = False
        image = image[..., np.newaxis]
    else:
        multichannel = True

    ndim_no_channel = image.ndim - 1
    if (ndim_no_channel < 2) or (ndim_no_channel > 4):
        raise NotImplementedError(
            "Non-local means denoising is only implemented for 2D, "
            "3D or 4D grayscale or multichannel images."
        )

    image = _convert_to_float(image, preserve_range, xp)
    if not image.flags.c_contiguous:
        image = xp.ascontiguousarray(image)

    kwargs = dict(s=patch_size, d=patch_distance, h=h, var=sigma * sigma)
    if ndim_no_channel == 2:
        nlm_func = _fast_nl_means_denoising_2d if fast_mode else _nl_means_denoising_2d
    elif ndim_no_channel == 3:
        if multichannel and not fast_mode:
            raise NotImplementedError("Multichannel 3D requires fast_mode to be True.")
        if fast_mode:
            nlm_func = _fast_nl_means_denoising_3d
        else:
            # have to drop the size 1 channel axis for slow mode
            image = image[..., 0]
            nlm_func = _nl_means_denoising_3d
    elif ndim_no_channel == 4:
        if fast_mode:
            nlm_func = _fast_nl_means_denoising_4d
        else:
            raise NotImplementedError("4D requires fast_mode to be True.")
    dn = xp.asarray(_in_private_pool(nlm_func, image, **kwargs))
    return dn
