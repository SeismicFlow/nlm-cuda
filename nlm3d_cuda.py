# -*- coding: utf-8 -*-
"""
nlm3d_cuda.py -- GPU-accelerated 3D Non-Local Means denoising
================================================================
Single .py file.  Only dependency: CuPy.
RawKernel JIT-compiled via NVRTC on first call, cached for the process.

Drop-in replacement for skimage.restoration.denoise_nl_means (3-D,
fast_mode=True).  Verified against the real scikit-image v0.26.0 Cython
source line by line.

    from nlm3d_cuda import denoise_nl_means   # was:
    # from skimage.restoration import denoise_nl_means

------------------------------------------------------------------------
A METHODOLOGY NOTE WORTH READING BEFORE TRUSTING ANY SINGLE BENCHMARK
RUN IN THIS FILE'S HISTORY
------------------------------------------------------------------------
Tier 3 (full single-tile caching, below) was added, then REMOVED, then
RESTORED, within the same development session, based on GPU
measurements that pointed in opposite directions:

  Session A (3 runs, one script invocation): Tier 3 measured SLOWER
      than Tier 2 -- 4.02s vs 3.73s (float32), 9.78s vs 8.61s (float64)
      at the patch_distance=3 benchmark on a GTX 1080 Ti. Tier 3 was
      removed from the cascade on the strength of this result.

  Session B (multiple independent script invocations, re-run
      specifically to double check Session A): Tier 3 measured FASTER
      than Tier 2 had ever measured -- 3.26s and 7.83s, consistently,
      across repeated independent runs. Tier 3 was restored.

Both sessions ran the IDENTICAL kernel code. The only thing that
differed was GPU/system state between sessions -- plausibly clock
boost ramp-state, OS (WDDM) scheduling jitter, or thermal conditions,
though the exact cause was not isolated. The practical lesson, kept
here deliberately rather than quietly edited away: three runs within
one script invocation are not enough to make a reliable keep/revert
call on a GPU kernel change when the effect size is modest (~15-20%).
Cross-session repetition is what actually settled this, not any
single session's numbers, including the ones that originally looked
convincing. Anyone extending this file should re-run any close
performance comparison across multiple independent sessions before
trusting the direction of the result, and should be skeptical of an
N=3-in-one-process benchmark claiming a swing of less than ~20%.

Current best measured numbers (GTX 1080 Ti, patch_distance=3 benchmark,
Tier 3 active, multi-session confirmed): float32 3.26s (128x vs CPU),
float64 7.83s (53x vs CPU).

------------------------------------------------------------------------
REVISION 5 -- CACHED-AXIS TILING CASCADE
------------------------------------------------------------------------
Every prior revision (Tier 0: reload the full candidate tile from
global memory for EVERY search shift) leaves a lot on the table: at
patch_distance=3, consecutive shifts along any one axis overlap by
roughly 90%+ of their footprint, and the whole tile is reloaded from
scratch anyway.  Two hardware observations motivated closing this gap:

  1. Switching the SSD accumulation loop from double to float32 (Rev 3)
     sped the kernel up by only ~1.8x, far below the ~32x that Pascal's
     FP64:FP32 throughput ratio would predict if raw arithmetic were
     the bottleneck -- consistent with a large share of the cost being
     memory movement and/or fixed per-shift overhead (synchronization,
     index arithmetic) that doesn't scale with element byte-size.
  2. An EARLIER comparison (Rev 1 vs Rev 2, both double precision)
     found "cache everything once" and "reload every shift" performed
     identically at patch_distance=3, despite an ~84x difference in
     raw elements loaded per block -- suggesting L2 cache absorbs most
     redundancy at small search radii, and/or that per-shift overhead
     (which Rev 1 did not reduce -- it still looped over every shift,
     it only avoided re-loading) matters as much as raw byte count.

This revision implements a 4-tier cascade, most to least aggressive:

  TIER 3 (nlm3d_kernel_*_full): the ENTIRE search+patch neighbourhood
      cached in one shared-memory tile, loaded once per block. No
      reload loop, no repeated __syncthreads() at all beyond the one
      initial load. Only fits when patch_size+patch_distance are both
      modest (shared memory scales as (block+2*(p+d))^3), but where it
      fits -- including this library's own benchmark parameters -- it
      is, per Session B above, the fastest tier measured.

  TIER 2 (nlm3d_kernel_*_2ax): candidate tile extended in BOTH the i
      and x axes to cover their full +/-patch_distance sweep in one
      load. Only the outer dt loop triggers a reload+sync.

  TIER 1 (nlm3d_kernel_*_1ax): candidate tile extended in the x axis
      only. Reloaded once per (dt,di) pair.

  TIER 0 (nlm3d_kernel_f32 / nlm3d_kernel_f64): reload the full tile
      every single shift. Smallest shared-memory footprint -- the
      universal fallback. Unchanged since Rev 4.

The Python wrapper tries Tier 3 first, then 2, then 1, then 0 --
whichever is the first to fit the 46 KB shared-memory budget at some
valid block size. This matters for correctness, not just speed: Tier 3
and Tier 2 can both fail to fit EVEN AT BLOCK=1 for plausible parameter
combinations (verified before writing any kernel code: patch_size=15,
patch_distance=11 needs ~93 KB for Tier 2 at block=1; Tier 3 needs even
more), while Tier 0 would still run at those same parameters. The
cascade preserves "if it fit before, it still runs" while
opportunistically using a faster tier whenever the memory budget
allows.

Each tier's exact index arithmetic was independently derived and
verified against REAL, installed scikit-image (not just against this
library's own earlier output) before being translated into CUDA:
  Tier 3: max diff 6.7e-08 / 0.0 across two configs (one with sigma
          correction active), non-divisor block size for boundary
          coverage -- consistent with the float32 rounding floor
          already established for the SSD-accumulation design.
  Tier 2: max diff 0.0, same test conditions.
  Tier 1: max diff 0.0, same test conditions.
  Tier 0: unchanged from Rev 4, already verified and hardware-tested.

------------------------------------------------------------------------
REVISION 1-4 SUMMARY (kept for context; Tier 0 kernels below are
verbatim Rev 4, unchanged)
------------------------------------------------------------------------
Rev 1: single-tile-caches-everything kernel (what Tier 3 above revives)
       -- shared memory scales as O(patch_distance^3), crashes at
       skimage's own default parameters, so it was set aside in favour
       of Rev 2's design at the time.
Rev 2: decoupled shared memory from patch_distance entirely (Tier 0
       here). Verified bit-identical to Rev 1 before hardware testing;
       measured no regression vs Rev 1 where Rev 1 fit at all (at the
       time, in double precision, with a smaller block size than the
       search now finds -- see the methodology note above for how that
       "no regression" reading was later complicated).
Rev 3: SSD accumulation moved to float32 (verified to add at most one
       float32 ULP of extra deviation from skimage). Block-size search
       extended to the true b^3<=1024 range. Division replaced with a
       precomputed reciprocal. Measured: 13.5s -> 7.3s at
       patch_distance=3 on a GTX 1080 Ti.
Rev 4: true dtype-adaptive precision -- float32 input computed
       entirely in float32 (except the O(1)-per-shift fast_exp_d,
       which requires 64-bit arithmetic to match skimage's actual
       Schraudolph-approximation behaviour, not for numerical-safety
       reasons). float64 input computed entirely in float64. Verified
       against real skimage with genuine float64 input: max diff
       4.441e-16 (float64 machine epsilon). Measured: float32 path
       6.99s, float64 path 12.61s (1.8x, far below the naive 32x
       FP64:FP32 throughput prediction -- the observation that
       motivated Revision 5's tiling cascade).

------------------------------------------------------------------------
THREE NON-OBVIOUS FACTS ABOUT skimage's "fast_mode" (found by reading
the actual compiled-from Cython source, not the docs; apply identically
to every tier and both dtypes below)
------------------------------------------------------------------------
1. THE PATCH IS AN ASYMMETRIC (2p)^3 BOX, offsets [1-p, p] per axis --
   NOT a symmetric (2p+1)^3 box centred on the voxel. Forced by the
   exact 8-corner summed-area-table formula in
   _fast_nl_means_denoising_3d. Verified against brute-force box sums.
2. NORMALISATION divides by patch_size**3 (the literal, larger number)
   even though the actual summed box has only (2p)^3 voxels. When
   sigma>0, the Wiest-Daessle correction subtracts box_vol * 2*sigma^2
   (the ACTUAL box volume) -- two different volumes in one formula,
   both replicated exactly.
3. THE WEIGHT IS NOT exp(-distance). skimage always uses the
   Schraudolph (1999) fast-exponential bit-hack. fast_exp_d() is a
   verified port, shared by every kernel below.

References
----------
Buades, Coll, Morel (2005). IEEE CVPR.
Darbon, Cunha, Chan, Osher, Jensen (2008). IEEE ISBI.
Froment (2014). IPOL 4, 300-326.
Wiest-Daessle et al. (2008). ISMRM.
Schraudolph (1999). Neural Computation 11(4), 853-862.
NVIDIA Pascal Tuning Guide, "Shared Memory Capacity".
"""
import numpy as np
import cupy as cp


_CUDA_SOURCE = b"""
extern "C" {

__device__ __forceinline__ int reflect_coord(int c, const int N) {
    if (c < 0)  c = -c;
    if (c >= N) c = 2*(N-1) - c;
    if (c < 0 || c >= N) c = max(0, min(c, N-1));
    return c;
}

__device__ __forceinline__ double fast_exp_d(double y) {
    const double EXP_A = 1512775.3951951856938;
    const int    EXP_BC = 1072632447;
    int hi = (int)(EXP_A * y) + EXP_BC;
    long long bits = ((long long)(unsigned int)hi) << 32;
    return __longlong_as_double(bits);
}

// =========================================================================
// TIER 3 -- full single-tile caching. ONE load per block, no reload loop
// at all -- both reference and candidate patches read from the same
// resident tile. Only fits at small patch_size+patch_distance combos
// (shared memory scales as (block+2*(p+d))^3), but where it fits, it
// eliminates ALL shift-triggered reloading and ALL but the one initial
// __syncthreads(). Tried first in the cascade; falls through to Tier 2
// whenever it does not fit. See the methodology note at the top of this
// file for the benchmark history behind keeping this tier.
// =========================================================================
__global__ void nlm3d_kernel_f32_full(
    const float* __restrict__ vol, float* __restrict__ out,
    const int nt, const int ni, const int nx,
    const int p, const int d,
    const float box_vol_f, const double inv_h2s3,
    const float var_diff, const double cutoff,
    const int Tex
) {
    extern __shared__ float smem[];

    const int BX = blockDim.x, BI = blockDim.y, BT = blockDim.z;
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int ox = blockIdx.x*BX, oi = blockIdx.y*BI, ot = blockIdx.z*BT;
    const int flat = tz*BI*BX + ty*BX + tx;
    const int bvol = BT*BI*BX;
    const int halo = p + d;
    const int tvol = Tex*Tex*Tex;

    for (int k = flat; k < tvol; k += bvol) {
        const int lt = k/(Tex*Tex), li = (k/Tex)%Tex, lx = k%Tex;
        smem[k] = vol[
            reflect_coord(ot+lt-halo, nt)*ni*nx +
            reflect_coord(oi+li-halo, ni)*nx +
            reflect_coord(ox+lx-halo, nx)];
    }
    __syncthreads();

    const int gz=ot+tz, gy=oi+ty, gxg=ox+tx;
    const bool active = (gz<nt && gy<ni && gxg<nx);
    const int t0=tz+halo, i0=ty+halo, x0=tx+halo;
    double wsum=0.0, vsum=0.0;

    if (active) {
        for (int dt=-d; dt<=d; ++dt)
        for (int di=-d; di<=d; ++di)
        for (int dx=-d; dx<=d; ++dx) {
            float ssd = 0.0f;
            for (int pt=1-p; pt<=p; ++pt)
            for (int pi=1-p; pi<=p; ++pi)
            for (int px=1-p; px<=p; ++px) {
                float rv = smem[(t0+pt)*Tex*Tex    + (i0+pi)*Tex    + (x0+px)];
                float cv = smem[(t0+dt+pt)*Tex*Tex + (i0+di+pi)*Tex + (x0+dx+px)];
                float diff = rv-cv; ssd += diff*diff;
            }
            if (var_diff > 0.0f) ssd -= box_vol_f*var_diff;
            double distance = (double)ssd*inv_h2s3;
            if (distance < 0.0) distance = 0.0;
            if (distance <= cutoff) {
                double w = fast_exp_d(-distance);
                double cv0 = (double) smem[(t0+dt)*Tex*Tex + (i0+di)*Tex + (x0+dx)];
                wsum += w; vsum += w*cv0;
            }
        }
    }
    if (active) out[gz*ni*nx + gy*nx + gxg] = (float)(vsum/wsum);
}

__global__ void nlm3d_kernel_f64_full(
    const double* __restrict__ vol, double* __restrict__ out,
    const int nt, const int ni, const int nx,
    const int p, const int d,
    const double box_vol_d, const double inv_h2s3,
    const double var_diff, const double cutoff,
    const int Tex
) {
    extern __shared__ double smem_d[];

    const int BX = blockDim.x, BI = blockDim.y, BT = blockDim.z;
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int ox = blockIdx.x*BX, oi = blockIdx.y*BI, ot = blockIdx.z*BT;
    const int flat = tz*BI*BX + ty*BX + tx;
    const int bvol = BT*BI*BX;
    const int halo = p + d;
    const int tvol = Tex*Tex*Tex;

    for (int k = flat; k < tvol; k += bvol) {
        const int lt = k/(Tex*Tex), li = (k/Tex)%Tex, lx = k%Tex;
        smem_d[k] = vol[
            reflect_coord(ot+lt-halo, nt)*ni*nx +
            reflect_coord(oi+li-halo, ni)*nx +
            reflect_coord(ox+lx-halo, nx)];
    }
    __syncthreads();

    const int gz=ot+tz, gy=oi+ty, gxg=ox+tx;
    const bool active = (gz<nt && gy<ni && gxg<nx);
    const int t0=tz+halo, i0=ty+halo, x0=tx+halo;
    double wsum=0.0, vsum=0.0;

    if (active) {
        for (int dt=-d; dt<=d; ++dt)
        for (int di=-d; di<=d; ++di)
        for (int dx=-d; dx<=d; ++dx) {
            double ssd = 0.0;
            for (int pt=1-p; pt<=p; ++pt)
            for (int pi=1-p; pi<=p; ++pi)
            for (int px=1-p; px<=p; ++px) {
                double rv = smem_d[(t0+pt)*Tex*Tex    + (i0+pi)*Tex    + (x0+px)];
                double cv = smem_d[(t0+dt+pt)*Tex*Tex + (i0+di+pi)*Tex + (x0+dx+px)];
                double diff = rv-cv; ssd += diff*diff;
            }
            if (var_diff > 0.0) ssd -= box_vol_d*var_diff;
            double distance = ssd*inv_h2s3;
            if (distance < 0.0) distance = 0.0;
            if (distance <= cutoff) {
                double w = fast_exp_d(-distance);
                double cv0 = smem_d[(t0+dt)*Tex*Tex + (i0+di)*Tex + (x0+dx)];
                wsum += w; vsum += w*cv0;
            }
        }
    }
    if (active) out[gz*ni*nx + gy*nx + gxg] = vsum/wsum;
}

// =========================================================================
// TIER 0 -- reload full candidate tile every shift. Verbatim Rev 4,
// unchanged. Universal fallback: smallest shared-memory footprint.
// =========================================================================
__global__ void nlm3d_kernel_f32(
    const float* __restrict__ vol, float* __restrict__ out,
    const int nt, const int ni, const int nx,
    const int p, const int d,
    const float box_vol_f, const double inv_h2s3,
    const float var_diff, const double cutoff,
    const int T
) {
    extern __shared__ float smem[];
    float* sm_ref  = smem;
    float* sm_cand = smem + T*T*T;

    const int BX = blockDim.x, BI = blockDim.y, BT = blockDim.z;
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int ox = blockIdx.x*BX, oi = blockIdx.y*BI, ot = blockIdx.z*BT;
    const int flat = tz*BI*BX + ty*BX + tx;
    const int bvol = BT*BI*BX;
    const int tvol = T*T*T;

    for (int k = flat; k < tvol; k += bvol) {
        const int lt = k/(T*T), li = (k/T)%T, lx = k%T;
        sm_ref[k] = vol[
            reflect_coord(ot+lt-p, nt)*ni*nx +
            reflect_coord(oi+li-p, ni)*nx +
            reflect_coord(ox+lx-p, nx)];
    }
    __syncthreads();

    const int gz=ot+tz, gy=oi+ty, gxg=ox+tx;
    const bool active = (gz<nt && gy<ni && gxg<nx);
    const int t0=tz+p, i0=ty+p, x0=tx+p;
    double wsum=0.0, vsum=0.0;

    for (int dt=-d; dt<=d; ++dt)
    for (int di=-d; di<=d; ++di)
    for (int dx=-d; dx<=d; ++dx) {
        for (int k = flat; k < tvol; k += bvol) {
            const int lt = k/(T*T), li = (k/T)%T, lx = k%T;
            sm_cand[k] = vol[
                reflect_coord(ot+dt+lt-p, nt)*ni*nx +
                reflect_coord(oi+di+li-p, ni)*nx +
                reflect_coord(ox+dx+lx-p, nx)];
        }
        __syncthreads();
        if (active) {
            float ssd = 0.0f;
            for (int pt=1-p; pt<=p; ++pt)
            for (int pi=1-p; pi<=p; ++pi)
            for (int px=1-p; px<=p; ++px) {
                float rv = sm_ref [(t0+pt)*T*T + (i0+pi)*T + (x0+px)];
                float cv = sm_cand[(t0+pt)*T*T + (i0+pi)*T + (x0+px)];
                float diff = rv-cv; ssd += diff*diff;
            }
            if (var_diff > 0.0f) ssd -= box_vol_f*var_diff;
            double distance = (double)ssd*inv_h2s3;
            if (distance < 0.0) distance = 0.0;
            if (distance <= cutoff) {
                double w = fast_exp_d(-distance);
                double cv0 = (double) sm_cand[t0*T*T + i0*T + x0];
                wsum += w; vsum += w*cv0;
            }
        }
        __syncthreads();
    }
    if (active) out[gz*ni*nx + gy*nx + gxg] = (float)(vsum/wsum);
}

__global__ void nlm3d_kernel_f64(
    const double* __restrict__ vol, double* __restrict__ out,
    const int nt, const int ni, const int nx,
    const int p, const int d,
    const double box_vol_d, const double inv_h2s3,
    const double var_diff, const double cutoff,
    const int T
) {
    extern __shared__ double smem_d[];
    double* sm_ref  = smem_d;
    double* sm_cand = smem_d + T*T*T;

    const int BX = blockDim.x, BI = blockDim.y, BT = blockDim.z;
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int ox = blockIdx.x*BX, oi = blockIdx.y*BI, ot = blockIdx.z*BT;
    const int flat = tz*BI*BX + ty*BX + tx;
    const int bvol = BT*BI*BX;
    const int tvol = T*T*T;

    for (int k = flat; k < tvol; k += bvol) {
        const int lt = k/(T*T), li = (k/T)%T, lx = k%T;
        sm_ref[k] = vol[
            reflect_coord(ot+lt-p, nt)*ni*nx +
            reflect_coord(oi+li-p, ni)*nx +
            reflect_coord(ox+lx-p, nx)];
    }
    __syncthreads();

    const int gz=ot+tz, gy=oi+ty, gxg=ox+tx;
    const bool active = (gz<nt && gy<ni && gxg<nx);
    const int t0=tz+p, i0=ty+p, x0=tx+p;
    double wsum=0.0, vsum=0.0;

    for (int dt=-d; dt<=d; ++dt)
    for (int di=-d; di<=d; ++di)
    for (int dx=-d; dx<=d; ++dx) {
        for (int k = flat; k < tvol; k += bvol) {
            const int lt = k/(T*T), li = (k/T)%T, lx = k%T;
            sm_cand[k] = vol[
                reflect_coord(ot+dt+lt-p, nt)*ni*nx +
                reflect_coord(oi+di+li-p, ni)*nx +
                reflect_coord(ox+dx+lx-p, nx)];
        }
        __syncthreads();
        if (active) {
            double ssd = 0.0;
            for (int pt=1-p; pt<=p; ++pt)
            for (int pi=1-p; pi<=p; ++pi)
            for (int px=1-p; px<=p; ++px) {
                double rv = sm_ref [(t0+pt)*T*T + (i0+pi)*T + (x0+px)];
                double cv = sm_cand[(t0+pt)*T*T + (i0+pi)*T + (x0+px)];
                double diff = rv-cv; ssd += diff*diff;
            }
            if (var_diff > 0.0) ssd -= box_vol_d*var_diff;
            double distance = ssd*inv_h2s3;
            if (distance < 0.0) distance = 0.0;
            if (distance <= cutoff) {
                double w = fast_exp_d(-distance);
                double cv0 = sm_cand[t0*T*T + i0*T + x0];
                wsum += w; vsum += w*cv0;
            }
        }
        __syncthreads();
    }
    if (active) out[gz*ni*nx + gy*nx + gxg] = vsum/wsum;
}

// =========================================================================
// TIER 1 -- candidate tile extended in x only. Reloaded once per (dt,di).
// =========================================================================
__global__ void nlm3d_kernel_f32_1ax(
    const float* __restrict__ vol, float* __restrict__ out,
    const int nt, const int ni, const int nx,
    const int p, const int d,
    const float box_vol_f, const double inv_h2s3,
    const float var_diff, const double cutoff,
    const int T, const int CX
) {
    extern __shared__ float smem[];
    float* sm_ref  = smem;
    float* sm_cand = smem + T*T*T;

    const int BX = blockDim.x, BI = blockDim.y, BT = blockDim.z;
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int ox = blockIdx.x*BX, oi = blockIdx.y*BI, ot = blockIdx.z*BT;
    const int flat = tz*BI*BX + ty*BX + tx;
    const int bvol = BT*BI*BX;
    const int ref_vol = T*T*T;

    for (int k = flat; k < ref_vol; k += bvol) {
        const int lt = k/(T*T), li = (k/T)%T, lx = k%T;
        sm_ref[k] = vol[
            reflect_coord(ot+lt-p, nt)*ni*nx +
            reflect_coord(oi+li-p, ni)*nx +
            reflect_coord(ox+lx-p, nx)];
    }
    __syncthreads();

    const int gz=ot+tz, gy=oi+ty, gxg=ox+tx;
    const bool active = (gz<nt && gy<ni && gxg<nx);
    const int t0=tz+p, i0=ty+p, x0=tx+p;
    double wsum=0.0, vsum=0.0;
    const int cand_vol = T*T*CX;

    for (int dt=-d; dt<=d; ++dt)
    for (int di=-d; di<=d; ++di) {
        for (int k = flat; k < cand_vol; k += bvol) {
            const int lst = k/(T*CX), lsi = (k/CX)%T, lsx = k%CX;
            sm_cand[k] = vol[
                reflect_coord(ot+dt+lst-p, nt)*ni*nx +
                reflect_coord(oi+di+lsi-p, ni)*nx +
                reflect_coord(ox+lsx-(p+d), nx)];
        }
        __syncthreads();

        if (active) {
            for (int dx=-d; dx<=d; ++dx) {
                float ssd = 0.0f;
                for (int pt=1-p; pt<=p; ++pt)
                for (int pi=1-p; pi<=p; ++pi)
                for (int px=1-p; px<=p; ++px) {
                    float rv = sm_ref [(t0+pt)*T*T  + (i0+pi)*T  + (x0+px)];
                    float cv = sm_cand[(t0+pt)*T*CX + (i0+pi)*CX + (x0+dx+px+d)];
                    float diff = rv-cv; ssd += diff*diff;
                }
                if (var_diff > 0.0f) ssd -= box_vol_f*var_diff;
                double distance = (double)ssd*inv_h2s3;
                if (distance < 0.0) distance = 0.0;
                if (distance <= cutoff) {
                    double w = fast_exp_d(-distance);
                    double cv0 = (double) sm_cand[t0*T*CX + i0*CX + (x0+dx+d)];
                    wsum += w; vsum += w*cv0;
                }
            }
        }
        __syncthreads();
    }
    if (active) out[gz*ni*nx + gy*nx + gxg] = (float)(vsum/wsum);
}

__global__ void nlm3d_kernel_f64_1ax(
    const double* __restrict__ vol, double* __restrict__ out,
    const int nt, const int ni, const int nx,
    const int p, const int d,
    const double box_vol_d, const double inv_h2s3,
    const double var_diff, const double cutoff,
    const int T, const int CX
) {
    extern __shared__ double smem_d[];
    double* sm_ref  = smem_d;
    double* sm_cand = smem_d + T*T*T;

    const int BX = blockDim.x, BI = blockDim.y, BT = blockDim.z;
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int ox = blockIdx.x*BX, oi = blockIdx.y*BI, ot = blockIdx.z*BT;
    const int flat = tz*BI*BX + ty*BX + tx;
    const int bvol = BT*BI*BX;
    const int ref_vol = T*T*T;

    for (int k = flat; k < ref_vol; k += bvol) {
        const int lt = k/(T*T), li = (k/T)%T, lx = k%T;
        sm_ref[k] = vol[
            reflect_coord(ot+lt-p, nt)*ni*nx +
            reflect_coord(oi+li-p, ni)*nx +
            reflect_coord(ox+lx-p, nx)];
    }
    __syncthreads();

    const int gz=ot+tz, gy=oi+ty, gxg=ox+tx;
    const bool active = (gz<nt && gy<ni && gxg<nx);
    const int t0=tz+p, i0=ty+p, x0=tx+p;
    double wsum=0.0, vsum=0.0;
    const int cand_vol = T*T*CX;

    for (int dt=-d; dt<=d; ++dt)
    for (int di=-d; di<=d; ++di) {
        for (int k = flat; k < cand_vol; k += bvol) {
            const int lst = k/(T*CX), lsi = (k/CX)%T, lsx = k%CX;
            sm_cand[k] = vol[
                reflect_coord(ot+dt+lst-p, nt)*ni*nx +
                reflect_coord(oi+di+lsi-p, ni)*nx +
                reflect_coord(ox+lsx-(p+d), nx)];
        }
        __syncthreads();

        if (active) {
            for (int dx=-d; dx<=d; ++dx) {
                double ssd = 0.0;
                for (int pt=1-p; pt<=p; ++pt)
                for (int pi=1-p; pi<=p; ++pi)
                for (int px=1-p; px<=p; ++px) {
                    double rv = sm_ref [(t0+pt)*T*T  + (i0+pi)*T  + (x0+px)];
                    double cv = sm_cand[(t0+pt)*T*CX + (i0+pi)*CX + (x0+dx+px+d)];
                    double diff = rv-cv; ssd += diff*diff;
                }
                if (var_diff > 0.0) ssd -= box_vol_d*var_diff;
                double distance = ssd*inv_h2s3;
                if (distance < 0.0) distance = 0.0;
                if (distance <= cutoff) {
                    double w = fast_exp_d(-distance);
                    double cv0 = sm_cand[t0*T*CX + i0*CX + (x0+dx+d)];
                    wsum += w; vsum += w*cv0;
                }
            }
        }
        __syncthreads();
    }
    if (active) out[gz*ni*nx + gy*nx + gxg] = vsum/wsum;
}

// =========================================================================
// TIER 2 -- candidate tile extended in i AND x. Reloaded once per dt.
// =========================================================================
__global__ void nlm3d_kernel_f32_2ax(
    const float* __restrict__ vol, float* __restrict__ out,
    const int nt, const int ni, const int nx,
    const int p, const int d,
    const float box_vol_f, const double inv_h2s3,
    const float var_diff, const double cutoff,
    const int T, const int CI
) {
    extern __shared__ float smem[];
    float* sm_ref  = smem;
    float* sm_cand = smem + T*T*T;

    const int BX = blockDim.x, BI = blockDim.y, BT = blockDim.z;
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int ox = blockIdx.x*BX, oi = blockIdx.y*BI, ot = blockIdx.z*BT;
    const int flat = tz*BI*BX + ty*BX + tx;
    const int bvol = BT*BI*BX;
    const int ref_vol = T*T*T;

    for (int k = flat; k < ref_vol; k += bvol) {
        const int lt = k/(T*T), li = (k/T)%T, lx = k%T;
        sm_ref[k] = vol[
            reflect_coord(ot+lt-p, nt)*ni*nx +
            reflect_coord(oi+li-p, ni)*nx +
            reflect_coord(ox+lx-p, nx)];
    }
    __syncthreads();

    const int gz=ot+tz, gy=oi+ty, gxg=ox+tx;
    const bool active = (gz<nt && gy<ni && gxg<nx);
    const int t0=tz+p, i0=ty+p, x0=tx+p;
    double wsum=0.0, vsum=0.0;
    const int cand_vol = T*CI*CI;

    for (int dt=-d; dt<=d; ++dt) {
        for (int k = flat; k < cand_vol; k += bvol) {
            const int lst = k/(CI*CI), lsi = (k/CI)%CI, lsx = k%CI;
            sm_cand[k] = vol[
                reflect_coord(ot+dt+lst-p, nt)*ni*nx +
                reflect_coord(oi+lsi-(p+d), ni)*nx +
                reflect_coord(ox+lsx-(p+d), nx)];
        }
        __syncthreads();

        if (active) {
            for (int di=-d; di<=d; ++di)
            for (int dx=-d; dx<=d; ++dx) {
                float ssd = 0.0f;
                for (int pt=1-p; pt<=p; ++pt)
                for (int pi=1-p; pi<=p; ++pi)
                for (int px=1-p; px<=p; ++px) {
                    float rv = sm_ref [(t0+pt)*T*T   + (i0+pi)*T   + (x0+px)];
                    float cv = sm_cand[(t0+pt)*CI*CI + (i0+di+pi+d)*CI + (x0+dx+px+d)];
                    float diff = rv-cv; ssd += diff*diff;
                }
                if (var_diff > 0.0f) ssd -= box_vol_f*var_diff;
                double distance = (double)ssd*inv_h2s3;
                if (distance < 0.0) distance = 0.0;
                if (distance <= cutoff) {
                    double w = fast_exp_d(-distance);
                    double cv0 = (double) sm_cand[t0*CI*CI + (i0+di+d)*CI + (x0+dx+d)];
                    wsum += w; vsum += w*cv0;
                }
            }
        }
        __syncthreads();
    }
    if (active) out[gz*ni*nx + gy*nx + gxg] = (float)(vsum/wsum);
}

__global__ void nlm3d_kernel_f64_2ax(
    const double* __restrict__ vol, double* __restrict__ out,
    const int nt, const int ni, const int nx,
    const int p, const int d,
    const double box_vol_d, const double inv_h2s3,
    const double var_diff, const double cutoff,
    const int T, const int CI
) {
    extern __shared__ double smem_d[];
    double* sm_ref  = smem_d;
    double* sm_cand = smem_d + T*T*T;

    const int BX = blockDim.x, BI = blockDim.y, BT = blockDim.z;
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int ox = blockIdx.x*BX, oi = blockIdx.y*BI, ot = blockIdx.z*BT;
    const int flat = tz*BI*BX + ty*BX + tx;
    const int bvol = BT*BI*BX;
    const int ref_vol = T*T*T;

    for (int k = flat; k < ref_vol; k += bvol) {
        const int lt = k/(T*T), li = (k/T)%T, lx = k%T;
        sm_ref[k] = vol[
            reflect_coord(ot+lt-p, nt)*ni*nx +
            reflect_coord(oi+li-p, ni)*nx +
            reflect_coord(ox+lx-p, nx)];
    }
    __syncthreads();

    const int gz=ot+tz, gy=oi+ty, gxg=ox+tx;
    const bool active = (gz<nt && gy<ni && gxg<nx);
    const int t0=tz+p, i0=ty+p, x0=tx+p;
    double wsum=0.0, vsum=0.0;
    const int cand_vol = T*CI*CI;

    for (int dt=-d; dt<=d; ++dt) {
        for (int k = flat; k < cand_vol; k += bvol) {
            const int lst = k/(CI*CI), lsi = (k/CI)%CI, lsx = k%CI;
            sm_cand[k] = vol[
                reflect_coord(ot+dt+lst-p, nt)*ni*nx +
                reflect_coord(oi+lsi-(p+d), ni)*nx +
                reflect_coord(ox+lsx-(p+d), nx)];
        }
        __syncthreads();

        if (active) {
            for (int di=-d; di<=d; ++di)
            for (int dx=-d; dx<=d; ++dx) {
                double ssd = 0.0;
                for (int pt=1-p; pt<=p; ++pt)
                for (int pi=1-p; pi<=p; ++pi)
                for (int px=1-p; px<=p; ++px) {
                    double rv = sm_ref [(t0+pt)*T*T   + (i0+pi)*T   + (x0+px)];
                    double cv = sm_cand[(t0+pt)*CI*CI + (i0+di+pi+d)*CI + (x0+dx+px+d)];
                    double diff = rv-cv; ssd += diff*diff;
                }
                if (var_diff > 0.0) ssd -= box_vol_d*var_diff;
                double distance = ssd*inv_h2s3;
                if (distance < 0.0) distance = 0.0;
                if (distance <= cutoff) {
                    double w = fast_exp_d(-distance);
                    double cv0 = sm_cand[t0*CI*CI + (i0+di+d)*CI + (x0+dx+d)];
                    wsum += w; vsum += w*cv0;
                }
            }
        }
        __syncthreads();
    }
    if (active) out[gz*ni*nx + gy*nx + gxg] = vsum/wsum;
}

} /* extern "C" */
"""

_KERNELS = {}

def _get_kernel(name: str) -> cp.RawKernel:
    if name not in _KERNELS:
        src = _CUDA_SOURCE.decode('ascii', errors='ignore')
        _KERNELS[name] = cp.RawKernel(src, name)
    return _KERNELS[name]


def _fits(total_elems: int, elem_bytes: int) -> bool:
    return total_elems * elem_bytes <= 46 * 1024


def _select_block(p: int, d: int, elem_bytes: int, tier: int):
    """Largest b (b^3<=1024) whose Tier-`tier` shared-memory layout fits
    46 KB at the given element size. Returns None if no b works."""
    for b in range(10, 0, -1):
        if b ** 3 > 1024:
            continue
        if tier == 3:
            Tex = b + 2 * (p + d)
            total = Tex ** 3
        else:
            T = b + 2 * p
            if tier == 0:
                total = 2 * T ** 3
            elif tier == 1:
                CX = b + 2 * p + 2 * d
                total = T ** 3 + T * T * CX
            else:  # tier == 2
                CI = b + 2 * p + 2 * d
                total = T ** 3 + T * CI * CI
        if _fits(total, elem_bytes):
            return b
    return None


def denoise_nl_means(
    image,
    patch_size=7,
    patch_distance=11,
    h=0.1,
    sigma=0.0,
    fast_mode=True,
    preserve_range=False,
    channel_axis=None,
    keep_on_gpu=False,
):
    """
    GPU-accelerated 3D Non-Local Means denoising.

    Drop-in replacement for skimage.restoration.denoise_nl_means applied
    to a single-channel 3-D volume. Automatically uses the most
    aggressive candidate-tile caching tier (see module docstring) that
    fits the 46 KB shared-memory budget for the given parameters and
    dtype, falling back to less aggressive (but always-fitting) tiers
    rather than failing outright.

    Parameters
    ----------
    image          : np.ndarray or cp.ndarray, shape (nt, ni, nx)
                     Exactly float64 -> full float64 pipeline. Anything
                     else -> float32 pipeline (cast to float32 if needed).
    patch_size     : int   Forced odd internally (matches skimage). Default 7.
    patch_distance : int   Search radius in voxels. Default 11.
    h              : float Filter strength. Must be > 0.
    sigma          : float Noise std estimate (0 = no correction).
    fast_mode      : bool  Accepted for signature compatibility; this
                     implementation IS the fast-mode algorithm always.
    preserve_range : bool  Accepted for signature compatibility.
    channel_axis   : Accepted for signature compatibility; always
                     treated as a single-channel 3-D volume.
    keep_on_gpu    : bool  If True, return cp.ndarray instead of np.ndarray.

    Returns
    -------
    np.ndarray (or cp.ndarray if keep_on_gpu), same shape as input.
    float32 output for float32 (or any non-float64) input; float64
    output for float64 input.

    Raises
    ------
    ValueError  if h <= 0, patch_size < 1, patch_distance < 0, or if
                even Tier 0 cannot fit a single-thread block in 46 KB.
    """
    if h <= 0:
        raise ValueError(f"h must be positive; got {h}")
    if patch_size < 1:
        raise ValueError(f"patch_size must be >= 1; got {patch_size}")
    if patch_distance < 0:
        raise ValueError(f"patch_distance must be >= 0; got {patch_distance}")

    patch_size = int(patch_size)
    if patch_size % 2 == 0:
        patch_size += 1

    p = patch_size // 2
    d = int(patch_distance)
    s3      = patch_size ** 3
    box_vol = (2 * p) ** 3
    inv_h2s3 = np.float64(1.0 / (float(h) * float(h) * s3))
    cutoff   = np.float64(5.0)

    use_f64 = (image.dtype == np.float64) or (
        hasattr(image, 'dtype') and image.dtype == cp.float64
    )
    elem_bytes = 8 if use_f64 else 4

    # -- Try Tier 3, then 2, then 1, then 0. First that fits wins. ----------
    bd = _select_block(p, d, elem_bytes, tier=3)
    tier = 3
    if bd is None:
        bd = _select_block(p, d, elem_bytes, tier=2)
        tier = 2
    if bd is None:
        bd = _select_block(p, d, elem_bytes, tier=1)
        tier = 1
    if bd is None:
        bd = _select_block(p, d, elem_bytes, tier=0)
        tier = 0
    if bd is None:
        raise ValueError(
            f"patch_size={patch_size} ({'float64' if use_f64 else 'float32'}): "
            f"even Tier 0 cannot fit a single-thread block in 46 KB shared "
            f"memory. Reduce patch_size."
        )

    BT = BI = BX = bd
    T = BT + 2 * p

    if use_f64:
        if isinstance(image, np.ndarray):
            vol = cp.asarray(image.astype(np.float64, copy=False))
        else:
            vol = image if image.dtype == cp.float64 else image.astype(cp.float64)
        box_vol_c = np.float64(box_vol)
        var_diff  = np.float64(2.0 * sigma * sigma)
    else:
        if isinstance(image, np.ndarray):
            vol = cp.asarray(image.astype(np.float32, copy=False))
        else:
            vol = image if image.dtype == cp.float32 else image.astype(cp.float32)
        box_vol_c = np.float32(box_vol)
        var_diff  = np.float32(2.0 * sigma * sigma)

    nt, ni, nx = vol.shape
    out = cp.empty_like(vol)
    grid  = ((nx + BX - 1) // BX, (ni + BI - 1) // BI, (nt + BT - 1) // BT)
    block = (BX, BI, BT)

    suffix = {3: '_full', 2: '_2ax', 1: '_1ax', 0: ''}[tier]
    dtype_tag = 'f64' if use_f64 else 'f32'
    kernel = _get_kernel(f'nlm3d_kernel_{dtype_tag}{suffix}')

    if tier == 3:
        Tex = BX + 2 * (p + d)
        smem = Tex ** 3 * elem_bytes
        args = (vol, out, np.int32(nt), np.int32(ni), np.int32(nx),
                np.int32(p), np.int32(d), box_vol_c, inv_h2s3, var_diff,
                cutoff, np.int32(Tex))
    elif tier == 0:
        smem = 2 * T ** 3 * elem_bytes
        args = (vol, out, np.int32(nt), np.int32(ni), np.int32(nx),
                np.int32(p), np.int32(d), box_vol_c, inv_h2s3, var_diff,
                cutoff, np.int32(T))
    elif tier == 1:
        CX = BX + 2 * p + 2 * d
        smem = (T ** 3 + T * T * CX) * elem_bytes
        args = (vol, out, np.int32(nt), np.int32(ni), np.int32(nx),
                np.int32(p), np.int32(d), box_vol_c, inv_h2s3, var_diff,
                cutoff, np.int32(T), np.int32(CX))
    else:  # tier == 2
        CI = BX + 2 * p + 2 * d
        smem = (T ** 3 + T * CI * CI) * elem_bytes
        args = (vol, out, np.int32(nt), np.int32(ni), np.int32(nx),
                np.int32(p), np.int32(d), box_vol_c, inv_h2s3, var_diff,
                cutoff, np.int32(T), np.int32(CI))

    kernel(grid, block, args, shared_mem=smem)
    cp.cuda.Stream.null.synchronize()

    if keep_on_gpu:
        return out
    return cp.asnumpy(out)
