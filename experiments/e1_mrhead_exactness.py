"""E1b: MRHead (3D Slicer sample MRI, int16 130x256x256) -- nlm_cuda vs scikit-image.

Each case is called identically on both implementations; the outputs are compared
bit for bit over the whole volume, the boundary shell (voxels whose search window
or patch reaches the padding) and the interior.  Timings here are single runs
taken while other jobs were running; they are indicative only (E2/E3 give the
benchmark timings).
"""
import time

import numpy as np

import common


def cases(vol):
    from skimage.restoration import estimate_sigma
    from skimage.util import img_as_float
    f32 = (vol / np.float32(vol.max())).astype(np.float32)        # 0..1 intensity scale
    f64 = vol / float(vol.max())
    s_unit = float(estimate_sigma(img_as_float(vol)))              # scale used by preserve_range=False
    s_raw = float(estimate_sigma(vol.astype(np.float64)))          # raw int16 scale
    s_01 = float(estimate_sigma(f64))
    thin = np.ascontiguousarray(f32[60:63])                        # 3 slices, halo 2+6 > 3
    yield "int16, preserve_range=False", vol, dict(patch_size=5, patch_distance=6, h=0.8 * s_unit,
                                                   sigma=s_unit, preserve_range=False)
    yield "int16, preserve_range=True", vol, dict(patch_size=5, patch_distance=6, h=0.8 * s_raw,
                                                  sigma=s_raw, preserve_range=True)
    yield "uint8 (rescaled), preserve_range=False", (vol * (255.0 / vol.max())).astype(np.uint8), \
        dict(patch_size=5, patch_distance=6, h=0.8 * s_01, sigma=s_01)
    yield "float32 [0,1]", f32, dict(patch_size=5, patch_distance=6, h=0.8 * s_01, sigma=s_01)
    yield "float64 [0,1]", f64, dict(patch_size=5, patch_distance=6, h=0.8 * s_01, sigma=s_01)
    yield "float32 [0,1], sigma=0", f32, dict(patch_size=5, patch_distance=6, h=0.8 * s_01)
    yield "float32 [0,1], patch 3, dist 3", f32, dict(patch_size=3, patch_distance=3, h=0.8 * s_01)
    yield "float32 [0,1], patch 9, dist 2", f32, dict(patch_size=9, patch_distance=2, h=0.8 * s_01,
                                                      sigma=s_01)
    yield "float32 [0,1], skimage defaults (7, 11, h=0.1)", f32, dict()
    yield "float32 transposed view (non-contiguous)", f32.transpose(2, 0, 1), \
        dict(patch_size=5, patch_distance=4, h=0.8 * s_01, sigma=s_01)
    yield "float32 strided slice [::2, 10:-10, ::3]", f32[::2, 10:-10, ::3], \
        dict(patch_size=5, patch_distance=4, h=0.8 * s_01, sigma=s_01)
    yield "float32 thin slab (3 slices, halo 8 > 3)", thin, dict(patch_size=5, patch_distance=6,
                                                                h=0.8 * s_01, sigma=s_01)
    yield "float64 thin slab (3 slices, patch 9, dist 6)", thin.astype(np.float64), \
        dict(patch_size=9, patch_distance=6, h=0.8 * s_01)


def main():
    from skimage.restoration import denoise_nl_means as sk_nlm
    import nlm_cuda
    vol, fields = common.load_mrhead()
    res = dict(env=common.environment(), dataset=dict(
        name="MRHead (3D Slicer sample data)",
        url="https://github.com/Slicer/SlicerTestingData/releases/download/SHA256/"
            "cc211f0dfd9a05ca3841ce1141b292898b2dd2d3f08286affadf823a7e58df93",
        sha256=common.sha256(common.MRHEAD_NRRD), nrrd_header=fields, shape=vol.shape,
        dtype=str(vol.dtype), min=int(vol.min()), max=int(vol.max())), cases=[])
    for name, img, kw in cases(vol):
        nlm_cuda.denoise_nl_means(img, **kw)                         # warm-up / tuning
        t = time.perf_counter(); g = nlm_cuda.denoise_nl_means(img, **kw); tg = time.perf_counter() - t
        t = time.perf_counter(); c = sk_nlm(img, **kw); tc = time.perf_counter() - t
        half = (kw.get("patch_size", 7) | 1) // 2 + kw.get("patch_distance", 11)
        m = common.boundary_mask(c.shape, half)
        row = dict(case=name, input_dtype=str(img.dtype), input_shape=img.shape,
                   input_c_contiguous=bool(img.flags.c_contiguous),
                   params={k: (float(v) if isinstance(v, float) else v) for k, v in kw.items()},
                   output_dtype=str(g.dtype), gpu_s=tg, cpu_s=tc,
                   boundary_width=half, boundary_voxels=int(m.sum()), interior_voxels=int((~m).sum()),
                   full=common.compare(g, c),
                   boundary=common.compare(g[m], c[m]),
                   interior=common.compare(g[~m], c[~m]) if (~m).any() else None)
        res["cases"].append(row)
        print(f"{name:52s} bitwise={row['full']['bitwise_identical']} "
              f"maxabs={row['full']['max_abs_diff']:.3g}  gpu {tg:.3f}s cpu {tc:.1f}s", flush=True)
        common.save_json("e1_mrhead.json", res)


if __name__ == "__main__":
    main()
