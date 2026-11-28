"""Turns results/bench_gpu.jsonl + results/bench_cpu.jsonl into tables (Markdown + CSV)
and figures.  Safe to rerun at any time; missing measurements are shown as '-'.

    python analyze.py
"""
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

import common

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM = 1 / 25.4
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C_NEW, C_OLD, C_TORCH, C_CPU = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
                     "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 4})


def load(suite):
    path = os.path.join(common.RESULTS, f"bench_{suite}.jsonl")
    rows = defaultdict(list)
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            rows[r["tag"]].append(r)
    return rows


G, C, SC = load("gpu"), load("cpu"), load("scale")
# measurements of the previous library version (1.1), archived before the upgrade
G11 = defaultdict(list)
_arch = os.path.join(common.RESULTS, "archive_1.1", "bench_gpu.jsonl")
if os.path.exists(_arch):
    for _l in open(_arch):
        _r = json.loads(_l)
        G11[_r["tag"]].append(_r)
# 1.1 (whole-volume pipeline) over sizes, from the development sweep (mode "off")
SW11 = {}
_sw = os.path.join(common.REVISION, "dev", "results", "sweep_modes.jsonl")
if os.path.exists(_sw):
    for _l in open(_sw):
        _r = json.loads(_l)
        if _r.get("mode") == "off" and _r.get("median_s"):
            SW11[(_r["n"], _r["p"], _r["d"], _r["dtype"])] = _r["median_s"]


def med(rows):
    ts = [t for r in rows if r.get("ok") for t in r.get("times_s", [])]
    return float(np.median(ts)) if ts else None


def steady(tag):
    """All steady-state call times of a tag, pooled over its processes."""
    ts = [t for r in G.get(tag, []) if r.get("ok") for t in r.get("times_s", [])]
    return np.array(ts)


def gstat(tag):
    ts = steady(tag)
    if not len(ts):
        return None
    rs = [r for r in G[tag] if r.get("ok")]
    per_proc = [float(np.median(r["times_s"])) for r in rs if r.get("times_s")]
    return dict(median=float(np.median(ts)), q1=float(np.percentile(ts, 25)), q3=float(np.percentile(ts, 75)),
                min=float(ts.min()), max=float(ts.max()), n=len(ts), procs=len(rs),
                proc_medians=per_proc, first=[r["first_call_s"] for r in rs],
                peak=max(r.get("peak_device_bytes", 0) for r in rs),
                h2d=np.median([r["h2d_s"] for r in rs if "h2d_s" in r]) if any("h2d_s" in r for r in rs) else None,
                d2h=np.median([r["d2h_s"] for r in rs if "d2h_s" in r]) if any("d2h_s" in r for r in rs) else None,
                info=rs[-1].get("info", {}), ctx=[r.get("context_init_s") for r in rs])


def cpu_time(tag):
    rs = [r for r in C.get(tag, []) if r.get("ok")]
    if not rs:
        return None
    ts = [r["first_call_s"] for r in rs] + [t for r in rs for t in r.get("times_s", [])]
    return float(np.median(ts))


def gpu_error(tag):
    rs = G.get(tag, [])
    return rs[-1].get("error") if rs and not rs[-1].get("ok") else None


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def write_table(name, header, rows):
    md = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    with open(os.path.join(common.RESULTS, f"{name}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(common.RESULTS, f"{name}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"\n## {name}\n" + "\n".join(md))


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", dict(dpi=600))):
        fig.savefig(os.path.join(common.FIGURES, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02,
                    facecolor="white", **kw)
    plt.close(fig)


# ---------------------------------------------------------------------------
def table_main():
    e1 = json.load(open(os.path.join(common.RESULTS, "e1_seismic.json")))
    cases = [("Synthetic 500^3, float32, patch 3, dist 3 (submitted Table 1)", "E2_500_float32", "C_500_float32_skimage"),
             ("Synthetic 500^3, float64, patch 3, dist 3 (submitted Table 1)", "E2_500_float64", "C_500_float64_skimage"),
             ("Synthetic 192^3, float32, patch 7, dist 3", "E2_192_p7d3", "C_192_p7d3_skimage"),
             ("Seismic 305x585x419, float32, patch 5, dist 6 (Figure 3)", "E2_seismic_p5d6", None),
             ("MRHead 130x256x256, float32, patch 5, dist 6", "E2_mrhead_f32_p5d6", "C_mrhead_f32_p5d6_skimage"),
             ("MRHead 130x256x256, float64, patch 5, dist 6", "E2_mrhead_f64_p5d6", "C_mrhead_f64_p5d6_skimage")]
    rows = []
    for name, g, c in cases:
        s = gstat(f"{g}_nlm_cuda")
        sd = gstat(f"{g}_nlm_cuda_device")
        so = gstat(f"{g}_nlm3d_v1")
        tc = cpu_time(c) if c else e1.get("cpu_time_s")
        if s is None:
            rows.append([name] + ["-"] * 12)
            continue
        rows.append([name, fmt(tc, 1), f"{s['median']:.3f} [{s['q1']:.3f}-{s['q3']:.3f}]",
                     f"{s['min']:.3f}-{s['max']:.3f}", f"{s['procs']}x{s['n'] // max(1, s['procs'])}",
                     fmt(sd['median'] if sd else None), fmt(s['h2d']), fmt(s['d2h']),
                     f"{np.median(s['first']):.2f}", f"{s['peak'] / 2 ** 30:.2f}",
                     fmt(tc / s['median'] if tc else None, 0) + "x" if tc else "-",
                     fmt(med(G11.get(f"{g}_nlm_cuda", []))),
                     fmt(so['median'] if so else None), str(s["info"].get("pipeline", "whole-volume")),
                     str(s["info"].get("tile"))])
    write_table("table_main_benchmarks",
                ["Workload", "skimage CPU (s)", "nlm_cuda end-to-end median [IQR] (s)", "range (s)",
                 "procs x calls", "device-resident (s)", "H2D (s)", "D2H (s)", "first call (s)",
                 "peak device mem (GiB)", "speed-up vs CPU", "nlm_cuda 1.1 (s)", "v1.0 (s)", "pipeline",
                 "plan"], rows)


def table_scale():
    rows, data = [], []
    for p, d in ((3, 3), (7, 3), (5, 6)):
        for n in (128, 192, 256, 320, 384, 448, 500):       # scope of the study: up to 500^3
            rn = SC.get(f"S_{n}_p{p}d{d}_nlm_cuda", [])
            ro = SC.get(f"S_{n}_p{p}d{d}_nlm3d_v1", [])
            if not rn and not ro:
                continue
            tn, to = med(rn), med(ro)
            t11 = SW11.get((n, p, d, "float32"))
            if n == 500 and p == 3 and d == 3:
                t11 = med(G11.get("E2_500_float32_nlm_cuda", [])) or t11
            info = (rn[-1].get("info", {}) if rn else {})
            err = (rn[-1].get("error") if rn and not rn[-1].get("ok") else "") or ""
            rows.append([f"{n}^3", p, d, fmt(tn, 3), fmt(t11, 3), fmt(to, 3),
                         fmt(to / tn, 2) if (tn and to) else "-", info.get("pipeline", "whole-volume"),
                         info.get("concurrent_shifts", "-"), fmt(info.get("fp64_roofline_fraction"), 2),
                         fmt(max((r.get("peak_device_bytes", 0) for r in rn), default=0) / 2 ** 30, 2),
                         err[:60]])
            data.append(dict(n=n, p=p, d=d, new=tn, v11=t11, v10=to))
    write_table("table_scale", ["volume", "patch", "dist", "nlm_cuda 1.2 (s)", "nlm_cuda 1.1 (s)", "v1.0 (s)",
                                "v1.0 / 1.2", "pipeline", "concurrent shifts", "FP64 fraction",
                                "peak GiB", "error"], rows)
    return data


def fig_scale(data):
    sets = [(p, d) for p, d in ((3, 3), (7, 3), (5, 6)) if any(r["p"] == p and r["d"] == d for r in data)]
    if not sets:
        return
    fig, axs = plt.subplots(1, len(sets), figsize=(180 * MM, 58 * MM), sharey=False)
    axs = np.atleast_1d(axs)
    for ax, (p, d) in zip(axs, sets):
        rs = sorted((r for r in data if r["p"] == p and r["d"] == d and r["n"] <= 500), key=lambda r: r["n"])
        x = np.array([r["n"] for r in rs], float)
        for key, col, lab, ls in (("v10", C_OLD, "v1.0 (submitted, not exact)", "-"),
                                  ("v11", MUTED, "nlm_cuda 1.1", "--"),
                                  ("new", C_NEW, "nlm_cuda 1.2", "-")):
            y = np.array([r[key] if r[key] else np.nan for r in rs], float)
            if np.isfinite(y).any():
                ax.plot(x, y, ls, marker="o", color=col, label=lab, ms=3.5, lw=1.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([128, 192, 256, 384, 500])
        ax.set_xticklabels(["128^3", "192^3", "256^3", "384^3", "500^3"], fontsize=6.3)
        ax.minorticks_off()
        ax.set_title(f"patch {p}, distance {d}", fontsize=7.5, loc="left", color=INK)
        ax.set_xlabel("volume size")
    axs[0].set_ylabel("time per call (s), float32")
    axs[0].legend(loc="upper left", fontsize=6.2)
    save(fig, "fig_scale")


def table_cache():
    rows = []
    for tag, label in (("E2_192_p7d3_coldcache", "empty CuPy kernel cache + empty tuning cache"),
                       ("E2_192_p7d3_warmcache", "CuPy kernel cache on disk (proc #0 populates it)"),
                       ("E2_192_p7d3_nlm_cuda", "default (populated caches)")):
        for r in G.get(tag, []):
            if r.get("ok"):
                rows.append([label, r["proc"], f"{r.get('context_init_s', 0):.2f}", f"{r['first_call_s']:.3f}",
                             f"{np.median(r['times_s']):.3f}"])
    write_table("table_first_call", ["Cache state", "process", "CUDA context init (s)",
                                     "first call (s)", "steady-state median (s)"], rows)


def old_tier(p, d, dtype="float32"):
    sys.path.insert(0, common.OLD_LIB_DIR)
    import nlm3d_cuda as old
    p = (p | 1) // 2
    eb = 8 if dtype == "float64" else 4
    for tier in (3, 2, 1, 0):
        b = old._select_block(p, d, eb, tier)
        if b is not None:
            return tier, b
    return None, None


def table_grid():
    rows, data = [], []
    for p in (3, 5, 7, 9):
        for d in (1, 2, 3, 5, 7, 11):
            sn, so = gstat(f"E3_grid_p{p}_d{d}_nlm_cuda"), gstat(f"E3_grid_p{p}_d{d}_nlm3d_v1")
            tc = cpu_time(f"C_grid_p{p}_d{d}_skimage")
            tier, b = old_tier(p, d)
            ik = (sn or {}).get("info", {}).get("integral_kernel") or {}
            rows.append([p, d, (2 * d + 1) ** 3, fmt(tc, 2), fmt(sn and sn["median"], 4), fmt(so and so["median"], 4),
                         f"{tier} (b={b})", fmt(tc / sn["median"], 0) if (tc and sn) else "-",
                         fmt(so["median"] / sn["median"], 2) if (so and sn) else "-",
                         str((sn or {}).get("info", {}).get("tile")), ik.get("shared_bytes_per_block", "-"),
                         ik.get("regs", "-"), fmt((sn or {}).get("peak", 0) / 2 ** 20, 0)])
            data.append(dict(p=p, d=d, cpu=tc, new=sn and sn["median"], old=so and so["median"]))
    write_table("table_grid_128", ["patch_size", "patch_distance", "shifts", "skimage CPU (s)", "nlm_cuda (s)",
                                   "v1.0 (s)", "v1.0 tier (block)", "speed-up vs CPU", "v1.0 / nlm_cuda",
                                   "plan", "integral kernel smem/block (B)", "regs", "peak mem (MiB)"], rows)
    rows = []
    for d in (3, 11):
        sn, so = gstat(f"E3_grid64_p7_d{d}_nlm_cuda"), gstat(f"E3_grid64_p7_d{d}_nlm3d_v1")
        tc = cpu_time(f"C_grid64_p7_d{d}_skimage")
        rows.append([7, d, fmt(tc, 2), fmt(sn and sn["median"], 4), fmt(so and so["median"], 4),
                     fmt(tc / sn["median"], 0) if (tc and sn) else "-"])
    write_table("table_grid_128_float64", ["patch_size", "patch_distance", "skimage CPU (s)", "nlm_cuda (s)",
                                           "v1.0 (s)", "speed-up vs CPU"], rows)
    return data


def fig_grid(data):
    if not any(r["new"] for r in data):
        return
    fig, axs = plt.subplots(1, 4, figsize=(180 * MM, 52 * MM), sharey=True)
    for ax, p in zip(axs, (3, 5, 7, 9)):
        rs = [r for r in data if r["p"] == p]
        x = np.array([(2 * r["d"] + 1) ** 3 for r in rs], float)
        for key, col, lab in (("cpu", C_CPU, "scikit-image (CPU)"), ("new", C_NEW, "nlm_cuda (GPU)")):
            y = np.array([r[key] if r[key] else np.nan for r in rs], float)
            ax.plot(x, y, "-o", color=col, label=lab, ms=3.5, lw=1.6,
                    ls="--" if key == "cpu" else "-")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"patch_size = {p}", fontsize=7.5, loc="left", color=INK)
        ax.set_xlabel("search shifts (2D+1)^3")
        ax.set_xticks([27, 125, 343, 1331, 3375, 12167])
        ax.set_xticklabels(["27", "125", "343", "1331", "3375", "12167"], rotation=45, fontsize=6)
        ax.minorticks_off()
    axs[0].set_ylabel("time per call (s), 128^3 float32")
    axs[0].legend(loc="lower right", fontsize=6.3, handlelength=2)
    save(fig, "fig_grid_128")


def table_plans():
    rows = []
    for name in ("192_p7d3", "128_p7d11", "128_p3d1"):
        base = gstat(f"E3_plan_{name}_auto")
        variants = ["auto", "model_only", "tiled_wavefront"] + [f"sweep_W{W}_K{K}" for W in (4, 8, 16)
                                                                 for K in (1, 2, 4)]
        for v in variants:
            s = gstat(f"E3_plan_{name}_{v}")
            err = gpu_error(f"E3_plan_{name}_{v}")
            rows.append([name, v, fmt(s and s["median"], 4), fmt(s["median"] / base["median"], 2)
                         if (s and base) else "-", str((s or {}).get("info", {}).get("tile", err or "-"))[:60]])
    write_table("table_plans", ["workload", "plan", "median (s)", "relative to auto", "plan actually run"], rows)


def table_tiers():
    rows = []
    for p, d in ((3, 3), (5, 3), (7, 3), (3, 5), (5, 2)):
        auto, _ = old_tier(p, d)
        for tier in (0, 1, 2, 3):
            s = gstat(f"E3_v1tier_p{p}_d{d}_tier{tier}")
            err = gpu_error(f"E3_v1tier_p{p}_d{d}_tier{tier}")
            rows.append([p, d, tier, "yes" if tier == auto else "", fmt(s and s["median"], 4),
                         (err or "")[:80]])
    write_table("table_v1_tiers", ["patch_size", "patch_distance", "tier forced", "selected by v1.0 rule",
                                   "median (s)", "note"], rows)


def table_torch():
    rows = []
    for sub in (8, 32, 128, 512):
        for m in ("torch_nlm", "torch_nlm_fixed"):
            s = gstat(f"E4_sub_128_d3_{m}_sub{sub}")
            rows.append(["128^3 d3", m, sub, fmt(s and s["median"], 3), fmt(s and s["peak"] / 2 ** 30, 2),
                         gpu_error(f"E4_sub_128_d3_{m}_sub{sub}") or ""])
    write_table("table_torch_subfilter", ["workload", "method", "sub_filter_size", "median (s)", "peak GiB",
                                          "error"], rows)
    rows, data = [], []
    for n in (64, 128, 192, 256):
        for d in (1, 2, 3, 5):
            r = [f"{n}^3", d]
            vals = {}
            for m in ("nlm_cuda_p3", "nlm_cuda_device_p3", "torch_nlm", "torch_nlm_fixed"):
                s = gstat(f"E4_speed_{n}_d{d}_{m}")
                vals[m] = s
                r += [fmt(s and s["median"], 3), fmt(s and s["peak"] / 2 ** 30, 2)] if m in (
                    "nlm_cuda_p3", "torch_nlm_fixed") else [fmt(s and s["median"], 3)]
            a, b = vals["nlm_cuda_p3"], vals["torch_nlm_fixed"]
            r.append(fmt(b["median"] / a["median"], 1) + "x" if (a and b) else "-")
            rows.append(r)
            data.append(dict(n=n, d=d, new=a and a["median"], torch=b and b["median"],
                             torch_pub=vals["torch_nlm"] and vals["torch_nlm"]["median"]))
    write_table("table_torch_speed", ["volume", "dist", "nlm_cuda (s)", "nlm_cuda peak GiB",
                                      "nlm_cuda device-resident (s)", "torch_nlm as published (s)",
                                      "torch_nlm fixed (s)", "torch_nlm peak GiB", "torch_nlm / nlm_cuda"], rows)
    rows = []
    for tag in sorted(t for t in G if t.startswith(("E4_speed_500", "E4_mrhead", "E4_seismic"))):
        s = gstat(tag)
        rows.append([tag, fmt(s and s["median"], 2), fmt(s and s["peak"] / 2 ** 30, 2), (gpu_error(tag) or "")[:120]])
    write_table("table_torch_large", ["run", "median (s)", "peak GiB", "error"], rows)
    return data


def fig_torch(data):
    if not any(r["new"] for r in data):
        return
    fig, axs = plt.subplots(1, 4, figsize=(180 * MM, 50 * MM), sharey=True)
    for ax, d in zip(axs, (1, 2, 3, 5)):
        rs = [r for r in data if r["d"] == d]
        x = np.array([r["n"] for r in rs], float) ** 3 / 1e6
        for key, col, lab, ls in (("torch", C_TORCH, "torch_nlm (return corrected)", "-"),
                                  ("new", C_NEW, "nlm_cuda", "-")):
            y = np.array([r[key] if r[key] else np.nan for r in rs], float)
            ax.plot(x, y, ls, marker="o", color=col, label=lab, ms=3.5, lw=1.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"D = {d} ({(2 * d + 1) ** 3} offsets)", fontsize=7.2, loc="left", color=INK)
        ax.set_xlabel("volume size")
        ax.minorticks_off()
        ax.set_xticks([0.26, 2.1, 7.1, 16.8])
        ax.set_xticklabels(["64^3", "128^3", "192^3", "256^3"], fontsize=6)
    axs[0].set_ylabel("end-to-end time per call (s)")
    axs[0].legend(loc="upper left", fontsize=6.3)
    save(fig, "fig_torch_speed")


if __name__ == "__main__":
    table_main()
    fig_scale(table_scale())
    table_cache()
    fig_grid(table_grid())
    table_plans()
    table_tiers()
    fig_torch(table_torch())
