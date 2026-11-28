"""Shared helpers for the revision experiments.

Every script imports the locked library from REVISION/nlm_cuda.py (never a copy),
writes JSON results to experiments/results and figures to experiments/figures.
"""
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REVISION = os.path.dirname(HERE)
PROJECT = os.path.dirname(REVISION)
RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
LOGS = os.path.join(HERE, "logs")
SEISMIC_NPZ = os.path.join(PROJECT, "Seismic example petro.npz")
MRHEAD_NRRD = os.path.join(REVISION, "data", "MRHead.nrrd")
OLD_LIB_DIR = os.path.join(PROJECT, "files")            # nlm3d_cuda 1.0 (submitted version)
TORCH_NLM_DIR = os.path.join(REVISION, "external", "torch_nlm")

if REVISION not in sys.path:
    sys.path.insert(0, REVISION)

for _d in (RESULTS, FIGURES, LOGS):
    os.makedirs(_d, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_seismic():
    """Seismic volume used for Figure 3: (time, inline, crossline) float32."""
    z = np.load(SEISMIC_NPZ, allow_pickle=True)
    t = z["tensor"]
    meta = z["metadata"].item()
    vol = np.ascontiguousarray(t[..., 0]) if t.ndim == 4 and t.shape[-1] == 1 else t
    return vol, meta


def read_nrrd(path):
    """Minimal NRRD reader (attached header, raw or gzip encoding)."""
    with open(path, "rb") as f:
        raw = f.read()
    sep = raw.find(b"\n\n")
    header = raw[:sep].decode("ascii").splitlines()
    fields = {}
    for line in header[1:]:
        if line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        fields[k.strip()] = v.strip()
    body = raw[sep + 2:]
    if fields.get("encoding") in ("gzip", "gz"):
        body = gzip.decompress(body)
    dt = {"short": "<i2", "int16": "<i2", "ushort": "<u2", "float": "<f4",
          "double": "<f8", "uchar": "u1", "int": "<i4"}[fields["type"]]
    if fields.get("endian", "little") == "big":
        dt = dt.replace("<", ">")
    sizes = [int(s) for s in fields["sizes"].split()]
    # NRRD lists the fastest axis first; C order wants it last
    arr = np.frombuffer(body, dtype=dt).reshape(sizes[::-1]).astype(dt.replace(">", "<"))
    return np.ascontiguousarray(arr), fields


def load_mrhead():
    """3D Slicer 'MRHead' sample: T1-weighted MRI, int16, (130, 256, 256)."""
    vol, fields = read_nrrd(MRHEAD_NRRD)
    return vol, fields


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------
def environment():
    import cupy as cp
    import skimage
    import nlm_cuda
    env = dict(python=platform.python_version(), platform=platform.platform(),
               numpy=np.__version__, skimage=skimage.__version__,
               cupy=cp.__version__, nlm_cuda=nlm_cuda.__version__,
               nlm_cuda_sha256=sha256(os.path.join(REVISION, "nlm_cuda.py")),
               cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
               cuda_driver=cp.cuda.runtime.driverGetVersion())
    try:
        env["nvrtc"] = ".".join(map(str, cp.cuda.nvrtc.getVersion()))
    except Exception as e:  # noqa: BLE001
        env["nvrtc"] = repr(e)
    p = cp.cuda.runtime.getDeviceProperties(0)
    env["gpu"] = p["name"].decode() if isinstance(p["name"], bytes) else p["name"]
    env["compute_capability"] = f"{p['major']}.{p['minor']}"
    env["gpu_memory_GiB"] = round(p["totalGlobalMem"] / 2 ** 30, 2)
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        env["driver_version"] = out
    except Exception:  # noqa: BLE001
        pass
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        env["cpu"] = out
    except Exception:  # noqa: BLE001
        env["cpu"] = platform.processor()
    env["cpu_logical"] = os.cpu_count()
    try:
        import psutil
        env["cpu_physical"] = psutil.cpu_count(logical=False)
        env["ram_GiB"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:  # noqa: BLE001
        pass
    env["cupy_cache_dir"] = os.environ.get("CUPY_CACHE_DIR", "~/.cupy/kernel_cache (default)")
    env["cuda_path_env"] = os.environ.get("CUDA_PATH", "")
    return env


def save_json(name, obj):
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_jsonable)
    return path


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (tuple, set)):
        return list(o)
    return str(o)


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------
def compare(a, b):
    """Bitwise comparison plus scale-aware error measures (a = test, b = reference)."""
    a = np.asarray(a)
    b = np.asarray(b)
    res = dict(shape_equal=a.shape == b.shape, dtype_a=str(a.dtype), dtype_b=str(b.dtype))
    if a.shape != b.shape:
        return res
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    res["nan_positions_equal"] = bool(np.array_equal(nan_a, nan_b))
    if a.dtype == b.dtype:
        ua = a.view(np.uint64 if a.dtype.itemsize == 8 else np.uint32)
        ub = b.view(np.uint64 if b.dtype.itemsize == 8 else np.uint32)
        same = (ua == ub) | (nan_a & nan_b)
        res["bitwise_identical"] = bool(same.all())
        res["n_bit_differences"] = int((~same).sum())
    else:
        res["bitwise_identical"] = False
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    d[nan_a & nan_b] = 0
    scale = float(np.nanmax(np.abs(b.astype(np.float64)))) or 1.0
    res["max_abs_diff"] = float(np.nanmax(d))
    res["mean_abs_diff"] = float(np.nanmean(d))
    res["ref_max_abs"] = scale
    res["max_rel_diff_to_range"] = float(np.nanmax(d) / scale)
    rms_ref = float(np.sqrt(np.nanmean(b.astype(np.float64) ** 2))) or 1.0
    res["rmse_over_rms_ref"] = float(np.sqrt(np.nanmean(d ** 2)) / rms_ref)
    if b.dtype.kind == "f":
        ulp = np.spacing(np.abs(b).astype(b.dtype)).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            res["max_ulp"] = float(np.nanmax(np.where(ulp > 0, d / ulp, 0)))
    return res


def boundary_mask(shape, width):
    """True on voxels within `width` of any face."""
    m = np.zeros(shape, bool)
    for ax, n in enumerate(shape):
        w = min(width, n)
        idx = [slice(None)] * len(shape)
        idx[ax] = slice(0, w)
        m[tuple(idx)] = True
        idx[ax] = slice(n - w, n)
        m[tuple(idx)] = True
    return m


def sync():
    import cupy as cp
    cp.cuda.get_current_stream().synchronize()
    cp.cuda.Device().synchronize()


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.dt = time.perf_counter() - self.t
