"""Benchmark driver: runs bench_worker.py jobs sequentially, one fresh process per
measurement, and appends the results (tagged) to results/<suite>.jsonl.

    python run_bench.py gpu        # E2/E3/E4 GPU timings (run on an otherwise idle GPU)
    python run_bench.py cpu        # scikit-image timings (run on an otherwise idle CPU)

Already completed (tag, process index) pairs are skipped, so a suite can be resumed.
All automatic-plan runs share one tuning cache (results/tuning_cache.json), so the
first process of a problem class performs nlm_cuda's online tuning and the later
processes reuse it, as an installed copy would.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import common

PY = sys.executable
WORKER = os.path.join(common.HERE, "bench_worker.py")
TUNE = os.path.join(common.RESULTS, "tuning_cache.json")


def job(tag, method, procs=1, env=None, **kw):
    return dict(tag=tag, method=method, procs=procs, env=env or {}, kw=kw)


def gpu_jobs():
    J = []
    # ---- E2: main benchmarks, independent processes --------------------------------
    for dt in ("float32", "float64"):
        base = dict(shape=[500, 500, 500], patch=3, dist=3, h=0.1, dtype=dt, repeats=5)
        J.append(job(f"E2_500_{dt}_nlm_cuda", "nlm_cuda", 5, split=True, **base))
        J.append(job(f"E2_500_{dt}_nlm_cuda_device", "nlm_cuda_device", 2, **base))
        J.append(job(f"E2_500_{dt}_nlm3d_v1", "nlm3d_v1", 3, **base))
    base = dict(shape=[192, 192, 192], patch=7, dist=3, h=0.25, repeats=5)
    J.append(job("E2_192_p7d3_nlm_cuda", "nlm_cuda", 5, split=True, **base))
    J.append(job("E2_192_p7d3_nlm_cuda_device", "nlm_cuda_device", 2, **base))
    J.append(job("E2_192_p7d3_nlm3d_v1", "nlm3d_v1", 3, **base))
    # compilation / disk-cache states (each process gets its own empty or populated cache)
    J.append(job("E2_192_p7d3_coldcache", "nlm_cuda", 3, env={"__FRESH_CACHE__": "1"},
                 **dict(base, repeats=2)))
    J.append(job("E2_192_p7d3_warmcache", "nlm_cuda", 3, env={"__SHARED_CACHE__": "1"},
                 **dict(base, repeats=2)))
    # real data
    J.append(job("E2_seismic_p5d6_nlm_cuda", "nlm_cuda", 3, input="seismic", dtype="native",
                 patch=5, dist=6, h=5418.420648187273, sigma=5418.420648187273, repeats=2, split=True))
    J.append(job("E2_seismic_p5d6_nlm3d_v1", "nlm3d_v1", 1, input="seismic", dtype="native",
                 patch=5, dist=6, h=5418.420648187273, sigma=5418.420648187273, repeats=2))
    J.append(job("E2_mrhead_f32_p5d6_nlm_cuda", "nlm_cuda", 3, input="mrhead", dtype="float32",
                 patch=5, dist=6, h=20.0, sigma=0.0, repeats=3, split=True))
    J.append(job("E2_mrhead_f64_p5d6_nlm_cuda", "nlm_cuda", 3, input="mrhead", dtype="float64",
                 patch=5, dist=6, h=20.0, sigma=0.0, repeats=3))
    # ---- E3: parameter grid, 128^3 float32 ------------------------------------------
    for p in (3, 5, 7, 9):
        for d in (1, 2, 3, 5, 7, 11):
            g = dict(shape=[128, 128, 128], patch=p, dist=d, h=0.25, repeats=3)
            J.append(job(f"E3_grid_p{p}_d{d}_nlm_cuda", "nlm_cuda", 1, **g))
            J.append(job(f"E3_grid_p{p}_d{d}_nlm3d_v1", "nlm3d_v1", 1, **g))
    for d in (3, 11):
        g = dict(shape=[128, 128, 128], patch=7, dist=d, h=0.25, repeats=3, dtype="float64")
        J.append(job(f"E3_grid64_p7_d{d}_nlm_cuda", "nlm_cuda", 1, **g))
        J.append(job(f"E3_grid64_p7_d{d}_nlm3d_v1", "nlm3d_v1", 1, **g))
    # ---- E3: plan comparison (every plan is bitwise identical; speed only) ----------
    for name, g in (("192_p7d3", dict(shape=[192, 192, 192], patch=7, dist=3, h=0.25, repeats=3)),
                    ("128_p7d11", dict(shape=[128, 128, 128], patch=7, dist=11, h=0.25, repeats=3)),
                    ("128_p3d1", dict(shape=[128, 128, 128], patch=3, dist=1, h=0.25, repeats=5))):
        J.append(job(f"E3_plan_{name}_auto", "nlm_cuda", 1, **g))
        J.append(job(f"E3_plan_{name}_model_only", "nlm_cuda", 1,
                     env={"NLM_CUDA_AUTOTUNE": "0", "__FRESH_TUNE__": "1"}, **g))
        J.append(job(f"E3_plan_{name}_tiled_wavefront", "nlm_cuda", 1,
                     env={"NLM_CUDA_SWEEP": "0", "__FRESH_TUNE__": "1"}, **g))
        for W in (4, 8, 16):
            for K in (1, 2, 4):
                J.append(job(f"E3_plan_{name}_sweep_W{W}_K{K}", "nlm_cuda", 1,
                             env={"NLM_CUDA_SW_W": str(W), "NLM_CUDA_SW_K": str(K),
                                  "__FRESH_TUNE__": "1"}, **g))
    # ---- E3: submitted version, every tier forced -----------------------------------
    for p, d in ((3, 3), (5, 3), (7, 3), (3, 5), (5, 2)):
        for tier in (0, 1, 2, 3):
            J.append(job(f"E3_v1tier_p{p}_d{d}_tier{tier}", "nlm3d_v1", 1, shape=[128, 128, 128],
                         patch=p, dist=d, h=0.25, repeats=3, force_tier=tier))
    # ---- E4: torch_nlm --------------------------------------------------------------
    for sub in (8, 32, 128, 512):
        for m in ("torch_nlm", "torch_nlm_fixed"):
            J.append(job(f"E4_sub_128_d3_{m}_sub{sub}", m, 1, shape=[128, 128, 128], dist=3,
                         h=0.3, repeats=3, sub=sub))
    for n in (64, 128, 192, 256):
        for d in (1, 2, 3, 5):
            g = dict(shape=[n, n, n], dist=d, h=0.3, repeats=3)
            J.append(job(f"E4_speed_{n}_d{d}_nlm_cuda_p3", "nlm_cuda", 1, patch=3, **g))
            J.append(job(f"E4_speed_{n}_d{d}_nlm_cuda_device_p3", "nlm_cuda_device", 1, patch=3, **g))
            J.append(job(f"E4_speed_{n}_d{d}_torch_nlm", "torch_nlm", 1, sub=32, **g))
            J.append(job(f"E4_speed_{n}_d{d}_torch_nlm_fixed", "torch_nlm_fixed", 1, sub=32, **g))
    for m in ("torch_nlm", "torch_nlm_fixed"):
        for sub in (32, 8, 1):
            J.append(job(f"E4_speed_500_d3_{m}_sub{sub}", m, 1, shape=[500, 500, 500], dist=3,
                         h=0.3, repeats=2, sub=sub))
        J.append(job(f"E4_mrhead_d6_{m}", m, 1, input="mrhead", dtype="float32", dist=6,
                     h=20.0, repeats=3, sub=32))
        J.append(job(f"E4_seismic_d6_{m}", m, 1, input="seismic", dtype="native", dist=6,
                     h=5418.420648187273, repeats=2, sub=8))
    return J


def scale_jobs():
    """Volume-size scaling, 128^3 to 1000^3 (in-core, streaming and out-of-core regimes)."""
    J = []
    for n in (128, 192, 256, 320, 384, 448, 500, 600, 700, 800, 1000):
        rep = 2 if n <= 600 else 1
        for p, d in ((3, 3), (7, 3)):
            g = dict(shape=[n, n, n], patch=p, dist=d, h=0.1, repeats=rep)
            J.append(job(f"S_{n}_p{p}d{d}_nlm_cuda", "nlm_cuda", 1, **g))
            if not (p == 7 and n >= 800):          # v1.0 at patch 7: minutes per call
                J.append(job(f"S_{n}_p{p}d{d}_nlm3d_v1", "nlm3d_v1", 1, **dict(g, repeats=1 if n >= 600 else 2)))
    for n in (128, 256, 320, 500, 800):
        rep = 1 if n >= 500 else 2
        J.append(job(f"S_{n}_p5d6_nlm_cuda", "nlm_cuda", 1, shape=[n, n, n], patch=5, dist=6, h=0.1, repeats=rep))
        if n <= 500:
            J.append(job(f"S_{n}_p5d6_nlm3d_v1", "nlm3d_v1", 1, shape=[n, n, n], patch=5, dist=6, h=0.1,
                         repeats=1))
    return J


def cpu_jobs():
    J = []
    for dt in ("float32", "float64"):
        J.append(job(f"C_500_{dt}_skimage", "skimage", 1, shape=[500, 500, 500], patch=3, dist=3,
                     h=0.1, dtype=dt, repeats=0))
    J.append(job("C_192_p7d3_skimage", "skimage", 2, shape=[192, 192, 192], patch=7, dist=3,
                 h=0.25, repeats=1))
    J.append(job("C_mrhead_f32_p5d6_skimage", "skimage", 1, input="mrhead", dtype="float32",
                 patch=5, dist=6, h=20.0, repeats=0))
    J.append(job("C_mrhead_f64_p5d6_skimage", "skimage", 1, input="mrhead", dtype="float64",
                 patch=5, dist=6, h=20.0, repeats=0))
    for d in (1, 2, 3, 5, 7, 11):
        for p in (3, 5, 7, 9):
            J.append(job(f"C_grid_p{p}_d{d}_skimage", "skimage", 1, shape=[128, 128, 128],
                         patch=p, dist=d, h=0.25, repeats=0))
    for d in (3, 11):
        J.append(job(f"C_grid64_p7_d{d}_skimage", "skimage", 1, shape=[128, 128, 128], patch=7,
                     dist=d, h=0.25, dtype="float64", repeats=0))
    return J


def args_of(kw):
    out = []
    for k, v in kw.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                out.append(flag)
        elif isinstance(v, list):
            out += [flag] + [str(x) for x in v]
        else:
            out += [flag, str(v)]
    return out


TIMEOUT = int(os.environ.get("BENCH_TIMEOUT", "1800"))     # seconds per process


def main():
    suite = sys.argv[1]
    only = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else ""
    methods = None
    for i, a_ in enumerate(sys.argv):
        if a_ == "--methods":
            methods = set(sys.argv[i + 1].split(","))
    jobs = {"gpu": gpu_jobs, "cpu": cpu_jobs, "scale": scale_jobs}[suite]()
    path = os.path.join(common.RESULTS, f"bench_{suite}.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("ok"):
                    done.add((r["tag"], r["proc"]))
    shared_cache = tempfile.mkdtemp(prefix="cupy_cache_shared_", dir=common.RESULTS)
    t_start = time.time()
    for j in jobs:
        if only and not j["tag"].startswith(only):
            continue
        if methods is not None and j["method"] not in methods:
            continue
        for k in range(j["procs"]):
            if (j["tag"], k) in done:
                continue
            env = dict(os.environ)
            env.pop("CUDA_PATH", None)
            env["NLM_CUDA_TUNE_FILE"] = TUNE
            extra = dict(j["env"])
            tmp = None
            if extra.pop("__FRESH_TUNE__", None):
                tmp = tempfile.mkdtemp(prefix="tune_")
                env["NLM_CUDA_TUNE_FILE"] = os.path.join(tmp, "t.json")
            if extra.pop("__FRESH_CACHE__", None):
                tmp = tempfile.mkdtemp(prefix="cold_")
                env["CUPY_CACHE_DIR"] = os.path.join(tmp, "cupy")
                env["NLM_CUDA_TUNE_FILE"] = os.path.join(tmp, "t.json")
            if extra.pop("__SHARED_CACHE__", None):
                env["CUPY_CACHE_DIR"] = shared_cache      # populated by its first process
            env.update(extra)
            cmd = [PY, "-W", "ignore", WORKER, "--method", j["method"]] + args_of(j["kw"])
            t = time.time()
            try:
                p = subprocess.run(cmd, cwd=common.HERE, env=env, capture_output=True, text=True,
                                   timeout=TIMEOUT)
                line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
                if line:
                    r = json.loads(line[-1][7:])
                else:
                    r = dict(ok=False, error=(p.stderr or p.stdout)[-1500:])
            except subprocess.TimeoutExpired:
                r = dict(ok=False, error=f"timeout after {TIMEOUT} s")
            r.update(tag=j["tag"], proc=k, wall_s=time.time() - t, cmd=" ".join(cmd[2:]),
                     cache_state=("fresh" if "__FRESH_CACHE__" in j["env"] else
                                  "shared(first proc populates)" if "__SHARED_CACHE__" in j["env"]
                                  else "default (populated)"))
            with open(path, "a") as f:
                f.write(json.dumps(r, default=common._jsonable) + "\n")
            print(f"[{time.time() - t_start:7.0f}s] {j['tag']} #{k}: "
                  f"{'ok' if r.get('ok') else 'FAIL ' + str(r.get('error'))[:200]} "
                  f"first={r.get('first_call_s', float('nan')):.3f} median={r.get('median_s', float('nan')):.3f}",
                  flush=True)
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
