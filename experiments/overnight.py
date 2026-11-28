"""Unattended overnight run: finishes the library upgrade and regenerates every
experiment, table and figure with the final library.  Writes a log to
experiments/logs/overnight.log and a summary to REVISION/OVERNIGHT_SUMMARY.md.

Steps (each in its own process, time-limited; a failed step is reported and the
run continues, except that the library is only promoted if the 800^3 check passed):
  0  wait for the 800^3 out-of-core vs scikit-image check (dev/big_check.py)
  1  1000^3 out-of-core timings (dev library)
  2  promote dev/nlm_cuda.py (1.2.0) to REVISION/nlm_cuda.py and release/ (1.1.0 archived)
  3  full test suite (REVISION/test_nlm_cuda.py) -> REVISION/results.txt
  4  E1 seismic exactness (full volume, final library vs scikit-image)
  5  E1 MRHead exactness
  6  GPU benchmark suite (nlm_cuda; torch_nlm / v1.0 measurements reused)
  7  volume-scaling suite 128^3..1000^3 (nlm_cuda 1.2 and v1.0)
  8  scikit-image CPU timings
  9  E4 denoising quality (MRHead + Rician noise)
 10  tables and figures (analyze.py, fig_seismic.py, fig_diagrams.py)
 11  clean-venv install check of the released 1.2.0
 12  summary
"""
import datetime
import glob
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
DEV = os.path.join(REV, "dev")
RES = os.path.join(HERE, "results")
LOG = os.path.join(HERE, "logs", "overnight.log")
PY = sys.executable
ENV = dict(os.environ)
ENV.pop("CUDA_PATH", None)
ENV["PYTHONIOENCODING"] = "utf-8"
status = []


def log(msg):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(name, cmd, cwd, timeout, out=None):
    """Run one step; its stdout/stderr go to logs/<name>.log (or `out`)."""
    t0 = time.time()
    path = out or os.path.join(HERE, "logs", f"overnight_{name}.log")
    log(f"START {name}: {' '.join(cmd)}")
    try:
        with open(path, "w", encoding="utf-8") as f:
            p = subprocess.run(cmd, cwd=cwd, env=ENV, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
        ok = p.returncode == 0
        note = f"exit {p.returncode}"
    except subprocess.TimeoutExpired:
        ok, note = False, f"timeout after {timeout} s"
    except Exception as e:  # noqa: BLE001
        ok, note = False, f"{type(e).__name__}: {e}"
    dt = time.time() - t0
    status.append(dict(step=name, ok=ok, note=note, minutes=round(dt / 60, 1), log=os.path.relpath(path, REV)))
    log(f"END   {name}: {'OK' if ok else 'FAILED'} ({note}, {dt / 60:.1f} min)")
    return ok


def step0_wait_800():
    path = os.path.join(DEV, "results", "big_800_p3d3_float32.json")
    t0 = time.time()
    log("waiting for the 800^3 scikit-image reference")
    while time.time() - t0 < 4 * 3600:
        if os.path.exists(path):
            try:
                r = json.load(open(path))
                if "bitwise_identical" in r:
                    ok = bool(r["bitwise_identical"])
                    status.append(dict(step="800^3 out-of-core vs scikit-image", ok=ok,
                                       note=f"bitwise={ok}, GPU {r['gpu_times_s']}, CPU {r.get('cpu_s', 0):.0f} s",
                                       minutes=round((time.time() - t0) / 60, 1), log="dev/results"))
                    log(f"800^3 check: bitwise={ok}")
                    return ok
            except Exception:  # noqa: BLE001
                pass
        # the reference process may have died: start it again (GPU part + CPU)
        if not any("big_check.py" in " ".join(p) for p in _procs()) and time.time() - t0 > 120:
            log("800^3 reference process not running: starting it")
            return run("big_800", [PY, "-W", "ignore", "big_check.py", "800"], DEV, 4 * 3600) and \
                bool(json.load(open(path)).get("bitwise_identical"))
        time.sleep(60)
    status.append(dict(step="800^3 out-of-core vs scikit-image", ok=False, note="timed out waiting",
                       minutes=240, log=""))
    return False


def _procs():
    try:
        out = subprocess.run(["wmic", "process", "where", "name='python.exe'", "get", "CommandLine"],
                             capture_output=True, text=True, timeout=30).stdout
        return [l.split() for l in out.splitlines() if l.strip()]
    except Exception:  # noqa: BLE001
        return [["big_check.py"]]          # cannot tell: assume running


def step2_promote():
    arch = os.path.join(REV, "archive_1.1.0")
    os.makedirs(arch, exist_ok=True)
    for f in ("nlm_cuda.py", "results.txt", "nlm_cuda_test_report.json", "README.md"):
        src = os.path.join(REV, f)
        if os.path.exists(src) and not os.path.exists(os.path.join(arch, f)):
            shutil.copy2(src, os.path.join(arch, f))
    shutil.copy2(os.path.join(DEV, "nlm_cuda.py"), os.path.join(REV, "nlm_cuda.py"))
    shutil.copy2(os.path.join(DEV, "nlm_cuda.py"), os.path.join(REV, "release", "nlm_cuda.py"))
    with open(os.path.join(REV, "release", "pyproject.toml"), encoding="utf-8") as f:
        t = f.read().replace('version = "1.1.0"', 'version = "1.2.0"')
    with open(os.path.join(REV, "release", "pyproject.toml"), "w", encoding="utf-8") as f:
        f.write(t)
    status.append(dict(step="promote 1.2.0 to REVISION/ and release/ (1.1.0 in archive_1.1.0/)", ok=True,
                       note="", minutes=0, log=""))
    log("promoted dev/nlm_cuda.py (1.2.0)")


def step6_bench_gpu():
    old = os.path.join(RES, "bench_gpu.jsonl")
    a11 = os.path.join(RES, "archive_1.1")
    os.makedirs(a11, exist_ok=True)
    if os.path.exists(old) and not os.path.exists(os.path.join(a11, "bench_gpu.jsonl")):
        shutil.move(old, os.path.join(a11, "bench_gpu.jsonl"))
    for f in ("e1_seismic.json", "e1_mrhead.json"):
        p = os.path.join(RES, f)
        if os.path.exists(p) and not os.path.exists(os.path.join(a11, f)):
            shutil.copy2(p, os.path.join(a11, f))
    ok = run("bench_gpu", [PY, "-u", "run_bench.py", "gpu", "--methods", "nlm_cuda,nlm_cuda_device"], HERE,
             6 * 3600)
    # measurements that do not depend on this library (torch_nlm, v1.0): reuse
    keep = []
    src = os.path.join(a11, "bench_gpu.jsonl")
    if os.path.exists(src):
        for line in open(src):
            r = json.loads(line)
            if r.get("method") in ("torch_nlm", "torch_nlm_fixed", "nlm3d_v1"):
                keep.append(line if line.endswith("\n") else line + "\n")
    with open(os.path.join(RES, "bench_gpu.jsonl"), "a") as f:
        f.writelines(keep)
    log(f"reused {len(keep)} torch_nlm / v1.0 measurements")
    return ok


def summary():
    def read(p):
        try:
            return open(p, encoding="utf-8").read()
        except Exception:  # noqa: BLE001
            return "(missing)\n"

    lines = ["# Overnight run summary", "",
             f"Finished {datetime.datetime.now():%Y-%m-%d %H:%M}. Log: experiments/logs/overnight.log", "",
             "## Steps", "", "| step | result | note | minutes | log |", "|---|---|---|---|---|"]
    for s in status:
        lines.append(f"| {s['step']} | {'OK' if s['ok'] else '**FAILED**'} | {s['note']} | {s['minutes']} | {s['log']} |")
    lines += ["", "## Large volumes (dev/results)", ""]
    for p in sorted(glob.glob(os.path.join(DEV, "results", "big_*.json"))):
        r = json.load(open(p))
        lines.append(f"- {os.path.basename(p)}: GPU {r.get('gpu_times_s')} s, "
                     f"{(r.get('info') or {}).get('pipeline')}, G={(r.get('info') or {}).get('concurrent_shifts')}, "
                     f"FP64 fraction {(r.get('info') or {}).get('fp64_roofline_fraction')}, "
                     f"CPU {r.get('cpu_s')}, bitwise {r.get('bitwise_identical')}")
    tr = os.path.join(REV, "results.txt")
    lines += ["", "## Test suite (REVISION/results.txt, last lines)", "", "```"]
    lines += read(tr).splitlines()[-16:] + ["```"]
    for f in ("e1_seismic.json", "e1_mrhead.json"):
        p = os.path.join(RES, f)
        if os.path.exists(p):
            r = json.load(open(p))
            if f == "e1_seismic.json":
                lines += ["", f"## Seismic exactness: library {r['env'].get('nlm_cuda')}",
                          f"bitwise {r.get('compare_full', {}).get('bitwise_identical')}, "
                          f"GPU calls {[round(x, 2) for x in r.get('gpu_times_s', [])]} s, "
                          f"CPU {r.get('cpu_time_s', 0):.0f} s"]
            else:
                cs = r.get("cases", [])
                lines += ["", f"## MRHead exactness: library {r['env'].get('nlm_cuda')}",
                          f"{sum(c['full']['bitwise_identical'] for c in cs)}/{len(cs)} cases bitwise identical"]
    for t in ("table_main_benchmarks", "table_scale", "table_grid_128", "table_plans", "table_first_call",
              "table_torch_speed", "table_torch_large"):
        lines += ["", f"## {t}", "", read(os.path.join(RES, t + ".md"))]
    q = os.path.join(RES, "e4_quality.json")
    if os.path.exists(q):
        r = json.load(open(q))
        lines += ["", "## Denoising quality (MRHead + Rician noise), best PSNR per method", ""]
        for lev in r.get("levels", []):
            lines.append(f"- noise {lev['noise_sigma']}: noisy {lev['noisy']['psnr']:.2f} dB; "
                         + "; ".join(f"{m} {lev['best_' + m]['psnr']:.2f} dB (SSIM {lev['best_' + m]['ssim']:.3f})"
                                     for m in ("nlm_cuda", "torch_nlm", "torch_nlm_fixed") if 'best_' + m in lev)
                         + f"; nlm_cuda vs skimage bitwise {lev.get('skimage_check', {}).get('bitwise_identical')}")
    with open(os.path.join(REV, "OVERNIGHT_SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log("summary written to REVISION/OVERNIGHT_SUMMARY.md")


def main():
    log("=== overnight run started ===")
    ok800 = step0_wait_800()
    run("big_1000_p3d3", [PY, "-W", "ignore", "big_check.py", "1000", "--no-sk", "--repeats", "1"], DEV, 3600)
    run("big_1000_p5d6", [PY, "-W", "ignore", "big_check.py", "1000", "--patch", "5", "--dist", "6", "--no-sk",
                          "--repeats", "0"], DEV, 3600)
    if not ok800:
        log("800^3 check did not pass: library NOT promoted; experiments not rerun")
        summary()
        return
    step2_promote()
    run("test_suite", [PY, "-W", "ignore", "test_nlm_cuda.py", "--no-profile"], REV, 3 * 3600,
        out=os.path.join(REV, "results.txt"))
    run("e1_seismic", [PY, "-W", "ignore", "-u", "e1_seismic_exactness.py"], HERE, 3 * 3600)
    run("e1_mrhead", [PY, "-W", "ignore", "-u", "e1_mrhead_exactness.py"], HERE, 4 * 3600)
    step6_bench_gpu()
    run("bench_scale", [PY, "-u", "run_bench.py", "scale"], HERE, 6 * 3600)
    run("bench_cpu", [PY, "-u", "run_bench.py", "cpu"], HERE, 6 * 3600)
    run("e4_quality", [PY, "-W", "ignore", "-u", "e4_quality.py"], HERE, 3 * 3600)
    run("analyze", [PY, "-W", "ignore", "analyze.py"], HERE, 1800)
    run("fig_seismic", [PY, "-W", "ignore", "fig_seismic.py"], HERE, 1800)
    run("fig_diagrams", [PY, "-W", "ignore", "fig_diagrams.py"], HERE, 1800)
    vpy = os.path.join(REV, "install_test", "venv_min", "Scripts", "python.exe")
    if os.path.exists(vpy):
        run("install_reinstall", [vpy, "-m", "pip", "install", "--force-reinstall", "--no-deps",
                                  os.path.join(REV, "release")], REV, 1800)
        run("install_check", [vpy, "-W", "ignore", os.path.join(HERE, "e5_install_check.py")],
            os.path.join(REV, "install_test"), 1800)
    summary()
    log("=== overnight run finished ===")


if __name__ == "__main__":
    main()
