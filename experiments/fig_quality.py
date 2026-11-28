"""Denoising-quality figure (MRHead + Rician noise): clean, noisy, nlm_cuda (= scikit-image),
torch_nlm as published (box filter), torch_nlm with its return value fixed; best setting of
each method (e4_quality.py).  Mid axial slice."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import common  # noqa: E402

MM = 1 / 25.4
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})


def main():
    q = json.load(open(os.path.join(common.RESULTS, "e4_quality.json")))
    levels = [lv for lv in q["levels"]
              if os.path.exists(os.path.join(common.RESULTS, f"quality_mrhead_s{lv['noise_sigma']:.2f}.npz"))]
    fig, axs = plt.subplots(len(levels), 5, figsize=(180 * MM, 40 * MM * len(levels) + 6 * MM))
    axs = np.atleast_2d(axs)
    for row, lv in zip(axs, levels):
        z = np.load(os.path.join(common.RESULTS, f"quality_mrhead_s{lv['noise_sigma']:.2f}.npz"))
        k = z["ref"].shape[0] // 2
        panels = [("clean (reference)", z["ref"], None),
                  (f"noisy, Rician s={lv['noise_sigma']}", z["noisy"], lv["noisy"]),
                  ("nlm_cuda (= scikit-image)", z["nlm_cuda"], lv["best_nlm_cuda"]),
                  ("torch_nlm as published", z["torch_nlm"], lv["best_torch_nlm"]),
                  ("torch_nlm, return fixed", z["torch_nlm_fixed"], lv["best_torch_nlm_fixed"])]
        for ax, (title, img, m) in zip(row, panels):
            ax.imshow(img[k], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            lab = title if m is None else f"{title}\nPSNR {m['psnr']:.2f} dB, SSIM {m['ssim']:.3f}"
            ax.set_title(lab, fontsize=6.3, loc="left")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(common.FIGURES, f"fig_quality.{ext}"), dpi=600, bbox_inches="tight",
                    pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main()
