"""Final runs with nlm_cuda 1.2.1 (bug-fix release of the overnight-verified 1.2.0).
Log: experiments/logs/wrapup.log"""
import datetime
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
RES = os.path.join(HERE, "results")
PY = sys.executable
ENV = dict(os.environ)
ENV.pop("CUDA_PATH", None)
ENV["PYTHONIOENCODING"] = "utf-8"
LOG = os.path.join(HERE, "logs", "wrapup.log")


def log(m):
    line = f"[{datetime.datetime.now():%H:%M:%S}] {m}"
    print(line, flush=True)
    open(LOG, "a", encoding="utf-8").write(line + "\n")


def run(name, cmd, cwd, out=None, timeout=3 * 3600):
    log(f"START {name}")
    path = out or os.path.join(HERE, "logs", f"wrapup_{name}.log")
    try:
        with open(path, "w", encoding="utf-8") as f:
            r = subprocess.run(cmd, cwd=cwd, env=ENV, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
        log(f"END   {name}: exit {r.returncode}")
    except subprocess.TimeoutExpired:
        log(f"END   {name}: TIMEOUT")


log("=== wrap-up started ===")
run("test_suite", [PY, "-W", "ignore", "test_nlm_cuda.py", "--no-profile"], REV, out=os.path.join(REV, "results.txt"))
# device-resident timings were distorted by the fragmentation bug fixed in 1.2.1: redo them
p = os.path.join(RES, "bench_gpu.jsonl")
shutil.copy2(p, os.path.join(RES, "archive_1.1", "bench_gpu_1.2.0_overnight.jsonl"))
keep = [l for l in open(p) if json.loads(l).get("method") != "nlm_cuda_device"]
open(p, "w").writelines(keep)
run("bench_device", [PY, "-u", "run_bench.py", "gpu", "--methods", "nlm_cuda_device"], HERE)
run("e4_quality", [PY, "-W", "ignore", "-u", "e4_quality.py"], HERE)
run("analyze", [PY, "-W", "ignore", "analyze.py"], HERE)
run("fig_seismic", [PY, "-W", "ignore", "fig_seismic.py"], HERE)
run("fig_diagrams", [PY, "-W", "ignore", "fig_diagrams.py"], HERE)
log("=== wrap-up finished ===")
