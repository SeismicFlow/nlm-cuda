"""Diagram figures (vector PDF + 600 dpi PNG), sized for a 180 mm double column.

  fig_architecture  -- replaces the old Figure 1 (tier cascade) with nlm_cuda 1.1's pipeline
  fig_nlm_explained -- what NLM computes (a) and how fast mode computes it per shift (b)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch  # noqa: E402
import numpy as np  # noqa: E402

import common  # noqa: E402

MM = 1 / 25.4
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, BLUE_L, BLUE_D = "#2a78d6", "#cde2fb", "#184f95"
ORANGE, ORANGE_L = "#eb6834", "#fbe0d4"
AQUA, AQUA_L = "#1baf7a", "#d3f0e5"
NEUTRAL_L = "#f0efec"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", dict(dpi=600)), ("svg", {})):
        fig.savefig(os.path.join(common.FIGURES, f"{name}.{ext}"), bbox_inches="tight",
                    pad_inches=0.02, facecolor="white", **kw)
    plt.close(fig)


def box(ax, x, y, w, h, title, body="", fc=NEUTRAL_L, ec=MUTED, tc=INK, fs=7.5, bfs=6.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fc, ec=ec, lw=0.7))
    ax.text(x + 1.5, y + h - 1.6, title, ha="left", va="top", fontsize=fs, weight="bold", color=tc)
    if body:
        ax.text(x + 1.5, y + h - 5.6, body, ha="left", va="top", fontsize=bfs, color=INK2,
                linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, color=INK2, style="-|>", lw=0.8, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=7,
                                 color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0))


def fig_architecture():
    fig = plt.figure(figsize=(180 * MM, 118 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 118)
    ax.axis("off")

    # row 1: front end
    box(ax, 2, 92, 52, 24, "1  scikit-image front end",
        "same signature, defaults, argument coercion,\ndtype conversion (img_as_float / preserve_range),\n"
        "channel_axis handling and exceptions as\nskimage 0.26.0; NumPy or CuPy input")
    box(ax, 64, 92, 52, 24, "2  Branch dispatch",
        "fast mode: 2-D, 3-D, 4-D, any channels\nclassic mode (fast_mode=False): 2-D, 3-D\n"
        "float32 / float64 pipelines, sigma correction\n(every branch of skimage's Cython code)")
    box(ax, 126, 92, 52, 24, "3  Planner",
        "device query: SMs, shared memory/block,\nregisters, FP64 rate, free memory\n"
        "pipeline: whole-volume / streaming /\nout-of-core, from size and free memory;\nonline timing of best candidates, cached")
    arrow(ax, 54, 104, 64, 104)
    arrow(ax, 116, 104, 126, 104)

    # fast-mode pipeline frame
    ax.add_patch(FancyBboxPatch((2, 20), 176, 66, boxstyle="round,pad=0,rounding_size=1.5",
                                fc="white", ec=BLUE, lw=0.8))
    ax.text(4, 83.6, "Fast mode (integral-image NLM): batches of G shifts, volume streamed in slabs "
                     "of S planes, two CUDA streams", ha="left", va="top", fontsize=7.5,
            weight="bold", color=BLUE_D)
    arrow(ax, 152, 92, 152, 86)
    ax.text(153.5, 89, "plan: G = resident CTAs, slab S,\nring sizes, warps/block, barrier",
            fontsize=6, color=INK2, va="center")

    # stream A
    ax.text(4, 77, "stream A", fontsize=6.6, color=MUTED, style="italic")
    box(ax, 4, 49, 54, 26, "Integral pass (FP64)",
        "S_t = summed-area table of (u - u(.+t))^2,\nsame IEEE additions, in skimage's order\n"
        "1 block = 1 shift; lanes = rows, warps = planes\n"
        "ring of planes per shift, not the volume\n"
        "(4-D / multichannel: tiled wavefront)", fc=BLUE_L, ec=BLUE)
    box(ax, 4, 23, 54, 22, "Stale rows (3-D), precomputed",
        "skimage reuses one integral buffer; shifts\nwith t_row <= -2 read rows left by shift\n"
        "(t_pln-1, d, .): recomputed exactly, so\nany shifts can run concurrently", fc=NEUTRAL_L)
    arrow(ax, 31, 49, 31, 45)

    # stream B
    ax.text(64, 77, "stream B (previous slab)", fontsize=6.6, color=MUTED, style="italic")
    box(ax, 64, 49, 54, 26, "Distance + weight",
        "patch distance from 8 corners of S_t\n(4 in 2-D), shared-memory tiles\n"
        "w = fast_exp(-max(d - 2 sigma^2, 0) / h^2)\nexact integer certificate; IEEE\ndivision "
        "only for ambiguous pairs", fc=BLUE_L, ec=BLUE)
    box(ax, 124, 49, 52, 26, "Accumulation",
        "gather form, skimage's per-voxel order\nsum w and sum w * u in FP64\n"
        "w * u for float32 formed exactly on\ninteger pipes", fc=BLUE_L, ec=BLUE)
    box(ax, 124, 23, 52, 22, "Finalise",
        "u_hat = sum(w u) / sum(w), crop\npadding, cast to output dtype;\n"
        "NumPy in -> NumPy out,\nCuPy in -> CuPy out", fc=NEUTRAL_L)
    arrow(ax, 58, 62, 64, 62)
    ax.text(61, 63.5, "event", fontsize=5.8, color=MUTED, ha="center")
    arrow(ax, 118, 62, 124, 62)
    arrow(ax, 150, 49, 150, 45)
    box(ax, 64, 23, 54, 22, "Bitwise constraints",
        "no FMA anywhere (checked in PTX)\nfloat32 ops without .ftz: subnormals kept\n"
        "despite CuPy's -ftz=true;\nNaN, Inf and -0 handled as in SSE2", fc=ORANGE_L, ec=ORANGE)

    # bottom row: classic mode + compilation
    box(ax, 2, 1, 86, 16, "Classic mode (fast_mode=False, 2-D / 3-D)",
        "direct Gaussian-weighted patch distances, skimage's loop order and\n"
        "early-exit cutoff reproduced; one thread per output pixel/voxel", fc=AQUA_L, ec=AQUA)
    box(ax, 92, 1, 86, 16, "Compilation and caching",
        "CUDA C++ source compiled at run time by NVRTC (via CuPy);\n"
        "binaries cached on disk by CuPy. Out-of-core: image planes and float64\nsums stream between host and GPU, for volumes larger than GPU memory")
    save(fig, "fig1_architecture")


def fig_nlm_explained():
    vol, _ = common.load_mrhead()
    sl = vol[65].astype(np.float32) / vol.max()
    rng = np.random.default_rng(3)
    noisy = np.clip(sl + 0.06 * rng.standard_normal(sl.shape), 0, 1)

    fig = plt.figure(figsize=(180 * MM, 82 * MM))
    # (a) geometry on a real slice
    axa = fig.add_axes([0.0, 0.04, 0.36, 0.88])
    crop = noisy[70:200, 50:180]
    axa.imshow(crop, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axa.set_xticks([])
    axa.set_yticks([])
    for s in axa.spines.values():
        s.set_color(MUTED)
    ci, cj = 62, 52
    d, p = 18, 4
    axa.add_patch(Rectangle((cj - d - 0.5, ci - d - 0.5), 2 * d + 1, 2 * d + 1, fill=False,
                            ec=AQUA, lw=1.2, ls="--"))
    axa.add_patch(Rectangle((cj - p - 0.5, ci - p - 0.5), 2 * p + 1, 2 * p + 1, fill=False, ec=BLUE, lw=1.4))
    tj, ti = cj + 12, ci - 10
    axa.add_patch(Rectangle((tj - p - 0.5, ti - p - 0.5), 2 * p + 1, 2 * p + 1, fill=False, ec=ORANGE, lw=1.4))
    axa.plot([cj], [ci], "o", ms=3, color=BLUE)
    axa.plot([tj], [ti], "o", ms=3, color=ORANGE)
    axa.annotate("", xy=(tj, ti), xytext=(cj, ci),
                 arrowprops=dict(arrowstyle="-|>", color="white", lw=0.9, mutation_scale=7))
    axa.text(cj + 3, ci + 3.5, "t", color="white", fontsize=8, weight="bold")
    axa.text(1, 2, "(a)", color="white", fontsize=9, weight="bold", va="top")
    axa.text(cj - d, ci + d + 3, "search window  (2D+1)^n,\nD = patch_distance", color=AQUA,
             fontsize=6.6, va="top", weight="bold",
             bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    axa.text(cj - p - 1, ci - p - 2, "patch of i", color=BLUE, fontsize=6.6, ha="right", weight="bold",
             bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    axa.text(tj + p + 1.5, ti - p - 1, "patch of i+t", color=ORANGE, fontsize=6.6, weight="bold",
             bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))

    # (b) formulas + fast-mode per-shift pipeline
    axb = fig.add_axes([0.385, 0.0, 0.615, 1.0])
    axb.set_xlim(0, 115)
    axb.set_ylim(0, 82)
    axb.axis("off")
    axb.text(0, 80, "(b)", fontsize=9, weight="bold", va="top")
    axb.text(6, 80,
             r"$\hat u(i)=\dfrac{\sum_{t\in W} w_t(i)\,u(i+t)}{\sum_{t\in W} w_t(i)},\qquad "
             r"w_t(i)=\exp\!\left(-\dfrac{\max\!\left(d_t(i)-2\sigma^2,\,0\right)}{h^2}\right)$",
             fontsize=8.2, va="top")
    axb.text(6, 66,
             r"$d_t(i)=\dfrac{1}{|P|}\sum_{k\in P}\left(u(i+k)-u(i+t+k)\right)^2$"
             "   (mean squared difference of the two patches)",
             fontsize=7.6, va="top")
    axb.text(6, 57.5, "Fast mode (Darbon et al.; skimage default): for each shift t in the window W,",
             fontsize=7, color=INK2, va="top")
    steps = [("1", r"$e_t=(u-u(\cdot+t))^2$", "squared\ndifference image\n(padded)"),
             ("2", r"$S_t=\mathrm{SAT}(e_t)$", "summed-area table,\nsequential FP64\nadditions"),
             ("3", r"$d_t(i)$ = 8 corners", "patch sum in O(1),\nindependent\nof |P|"),
             ("4", r"$w_t,\ \ \sum w\,u,\ \ \sum w$", "weights\naccumulated in\nper-voxel order")]
    x = 3
    for k, (n, f, cap) in enumerate(steps):
        axb.add_patch(FancyBboxPatch((x, 22), 25, 26, boxstyle="round,pad=0,rounding_size=1.2",
                                     fc=BLUE_L if k < 3 else NEUTRAL_L, ec=BLUE if k < 3 else MUTED, lw=0.7))
        axb.text(x + 1.4, 46.3, n, fontsize=7.5, weight="bold", color=BLUE_D, va="top")
        axb.text(x + 12.5, 38, f, fontsize=7.2, ha="center", va="center")
        axb.text(x + 12.5, 28.5, cap, fontsize=5.9, ha="center", va="center", color=INK2)
        if k < 3:
            arrow(axb, x + 25, 35, x + 28, 35)
        x += 28
    axb.text(3, 16, "Cost per voxel: (2D+1)^n shifts x a constant number of operations, so the run time\n"
                    "is independent of patch_size. Classic mode (fast_mode=False) instead computes every\n"
                    "patch distance directly with Gaussian-weighted patches: cost ~ (2D+1)^n x |P|.",
             fontsize=6.6, color=INK2, va="top", linespacing=1.4)
    save(fig, "fig_nlm_explained")


if __name__ == "__main__":
    fig_architecture()
    fig_nlm_explained()
    print("ok")
