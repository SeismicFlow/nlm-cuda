"""E4b: denoising quality on MRHead with synthetic Rician noise.

Reference: MRHead scaled to [0, 1] (float32).  Noisy input: Rician noise,
|ref + n1 + i n2| with n1, n2 ~ N(0, s^2), s in {0.05, 0.10}, fixed seed.
Each method's strength parameter is swept and its best PSNR is reported, so no
method is disadvantaged by a poor setting.

  nlm_cuda          patch 5, distance 6, sigma = s, h = c * s   (identical to skimage;
                    checked bit for bit on the best setting)
  torch_nlm         as published: returns the 3x3x3 mean filter (strength has no effect)
  torch_nlm_fixed   torch_nlm with the return corrected, kernel_size 13 (= 2*6+1),
                    kernel_size_mean 3, std = c * s
"""
import os
import sys
import time

import numpy as np
import torch

import common

sys.path.insert(0, common.TORCH_NLM_DIR)
from torch_nlm import nlm3d  # noqa: E402
from torch_nlm_fixed import nlm3d_fixed  # noqa: E402


def metrics(x, ref, mask):
    from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
    x = x.astype(np.float64)
    r = ref.astype(np.float64)
    return dict(psnr=float(psnr(r, x, data_range=1.0)),
                psnr_head=float(10 * np.log10(1.0 / np.mean((x[mask] - r[mask]) ** 2))),
                ssim=float(ssim(r, x, data_range=1.0)))


def main():
    import nlm_cuda
    from skimage.restoration import denoise_nl_means as sk
    vol, _ = common.load_mrhead()
    ref = (vol / np.float32(vol.max())).astype(np.float32)
    mask = ref > 0.05                      # head region (excludes air background)
    res = dict(env=common.environment(), reference="MRHead / max, float32", mask_fraction=float(mask.mean()),
               levels=[])
    rng = np.random.default_rng(7)
    best_out = {}
    for s in (0.05, 0.10):
        n1 = rng.standard_normal(ref.shape) * s
        n2 = rng.standard_normal(ref.shape) * s
        noisy = np.sqrt((ref + n1) ** 2 + n2 ** 2).astype(np.float32)
        lev = dict(noise_sigma=s, noisy=metrics(noisy, ref, mask), runs=[])
        print(f"s={s}: noisy {lev['noisy']}", flush=True)
        X = torch.as_tensor(noisy).cuda()

        def run(method, c, fn):
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = fn()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t
            m = metrics(out, ref, mask)
            lev["runs"].append(dict(method=method, c=c, time_s=dt, **m))
            print(f"  {method:16s} c={str(c):<5} {m}  {dt:.2f}s", flush=True)
            return out, m

        for c in (0.4, 0.6, 0.8, 1.0, 1.2, 1.5):
            out, m = run("nlm_cuda", c, lambda: nlm_cuda.denoise_nl_means(
                noisy, patch_size=5, patch_distance=6, h=c * s, sigma=s))
            if m["psnr"] >= best_out.get(("nlm_cuda", s), (None, -1))[1]:
                best_out[("nlm_cuda", s)] = (out, m["psnr"], c)
        with torch.no_grad():
            out, m = run("torch_nlm", None, lambda: nlm3d(X, kernel_size=13, std=s, kernel_size_mean=3,
                                                          sub_filter_size=32).cpu().numpy())
            best_out[("torch_nlm", s)] = (out, m["psnr"], None)
            for c in (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0):
                out, m = run("torch_nlm_fixed", c, lambda: nlm3d_fixed(
                    X, kernel_size=13, std=c * s, kernel_size_mean=3, sub_filter_size=32).cpu().numpy())
                if m["psnr"] >= best_out.get(("torch_nlm_fixed", s), (None, -1))[1]:
                    best_out[("torch_nlm_fixed", s)] = (out, m["psnr"], c)
        # bitwise check of the best nlm_cuda setting against scikit-image
        c = best_out[("nlm_cuda", s)][2]
        t = time.perf_counter()
        ref_sk = sk(noisy, patch_size=5, patch_distance=6, h=c * s, sigma=s)
        lev["skimage_check"] = dict(c=c, cpu_s=time.perf_counter() - t,
                                    **common.compare(best_out[("nlm_cuda", s)][0], ref_sk))
        print("  skimage check", lev["skimage_check"], flush=True)
        for meth in ("nlm_cuda", "torch_nlm", "torch_nlm_fixed"):
            runs = [r for r in lev["runs"] if r["method"] == meth]
            lev[f"best_{meth}"] = max(runs, key=lambda r: r["psnr"])
        np.savez_compressed(os.path.join(common.RESULTS, f"quality_mrhead_s{s:.2f}.npz"),
                            ref=ref, noisy=noisy,
                            **{m: best_out[(m, s)][0] for m in ("nlm_cuda", "torch_nlm", "torch_nlm_fixed")})
        res["levels"].append(lev)
        common.save_json("e4_quality.json", res)


if __name__ == "__main__":
    main()
