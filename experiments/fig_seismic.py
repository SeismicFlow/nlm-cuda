"""Seismic example figure, rendered from the arrays with one colour scale:
(a) input, (b) scikit-image, (c) nlm_cuda, (d) |nlm_cuda - scikit-image| (identically zero)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402

import common  # noqa: E402

MM = 1 / 25.4
INK2, MUTED = "#52514e", "#898781"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.5,
                     "axes.edgecolor": MUTED, "xtick.color": INK2, "ytick.color": INK2,
                     "pdf.fonttype": 42})
DIV = LinearSegmentedColormap.from_list("div", ["#0d366b", "#2a78d6", "#f0efec", "#e34948", "#7a1f1f"])
XLINE_INDEX = 0
CLIP = 50000.0


def main():
    vol, meta = common.load_seismic()
    cpu = np.load(os.path.join(common.RESULTS, "seismic_cpu.npy"), mmap_mode="r")
    gpu = np.load(os.path.join(common.RESULTS, "seismic_gpu.npy"), mmap_mode="r")
    e1 = json.load(open(os.path.join(common.RESULTS, "e1_seismic.json")))
    k = XLINE_INDEX
    a = vol[:, :, k].astype(np.float64)
    c = np.asarray(cpu[:, :, k], np.float64)
    g = np.asarray(gpu[:, :, k], np.float64)
    dt = float(meta.get("sampling_interval_ms", 4.0))
    ext = [-0.5, vol.shape[1] - 0.5, dt * (vol.shape[0] - 1) + dt / 2, -dt / 2]
    fig, axs = plt.subplots(2, 2, figsize=(180 * MM, 105 * MM), sharex=True, sharey=True,
                            gridspec_kw=dict(hspace=0.22, wspace=0.06))
    amp = dict(cmap=DIV, vmin=-CLIP, vmax=CLIP, extent=ext, aspect="auto", interpolation="nearest")
    for ax, img, title in ((axs[0, 0], a, "(a) Input (noisy)"),
                           (axs[0, 1], c, "(b) scikit-image 0.26.0 (CPU)"),
                           (axs[1, 0], g, "(c) nlm_cuda (GPU)")):
        im = ax.imshow(img, **amp)
        ax.set_title(title, loc="left", fontsize=7.5, weight="bold", pad=3)
    d = np.abs(g - c)
    axs[1, 1].imshow(d, cmap="Greys", vmin=0, vmax=1, extent=ext, aspect="auto", interpolation="nearest")
    axs[1, 1].set_title("(d) |(c) - (b)|", loc="left", fontsize=7.5, weight="bold", pad=3)
    full = e1["compare_full"]
    axs[1, 1].text(0.5, 0.5, f"identically zero:\n{full['n_bit_differences']} differing bits in\n"
                             f"{int(np.prod(vol.shape)):,} voxels (whole volume)",
                   transform=axs[1, 1].transAxes, ha="center", va="center", fontsize=7.5, color=INK2)
    for ax in axs[:, 0]:
        ax.set_ylabel("time from top (ms)")
    for ax in axs[1]:
        ax.set_xlabel("inline index")
    for ax in axs.flat:
        ax.tick_params(length=2, labelsize=6.3)
    cb = fig.colorbar(im, ax=axs[:, :], fraction=0.025, pad=0.015)
    cb.set_label("amplitude", fontsize=6.3)
    cb.ax.tick_params(labelsize=6)
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(common.FIGURES, f"fig3_seismic.{e}"), dpi=600, bbox_inches="tight",
                    pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print("ok", float(d.max()))


if __name__ == "__main__":
    main()
