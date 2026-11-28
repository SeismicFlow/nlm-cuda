"""E5: run inside the clean venv. Reports where CUDA components come from and
checks a few calls bit for bit against scikit-image."""
import json
import os
import platform
import sys

import numpy as np

res = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
           CUDA_PATH=os.environ.get("CUDA_PATH", ""), nvcc_on_path=any(
               os.path.exists(os.path.join(p, "nvcc.exe")) or os.path.exists(os.path.join(p, "nvcc"))
               for p in os.environ.get("PATH", "").split(os.pathsep)))
import cupy as cp  # noqa: E402
import nlm_cuda  # noqa: E402
res["nlm_cuda_file"] = nlm_cuda.__file__
res["nlm_cuda_version"] = nlm_cuda.__version__
res["cupy"] = cp.__version__
res["cuda_runtime"] = cp.cuda.runtime.runtimeGetVersion()
res["cuda_driver"] = cp.cuda.runtime.driverGetVersion()
res["nvrtc_version"] = cp.cuda.nvrtc.getVersion()
try:
    from cupy.cuda import get_cuda_path
    res["cupy_cuda_path"] = get_cuda_path()
except Exception as e:  # noqa: BLE001
    res["cupy_cuda_path"] = repr(e)
try:
    import cuda.pathfinder as pf
    for lib in ("nvrtc", "cudart"):
        try:
            res[f"pathfinder_{lib}"] = str(pf.load_nvidia_dynamic_lib(lib).abs_path)
        except Exception as e:  # noqa: BLE001
            res[f"pathfinder_{lib}"] = repr(e)
except Exception as e:  # noqa: BLE001
    res["pathfinder"] = repr(e)
# loaded DLLs that belong to CUDA
try:
    import psutil
    p = psutil.Process()
except Exception:  # noqa: BLE001
    p = None

from skimage.restoration import denoise_nl_means as sk  # noqa: E402
rng = np.random.default_rng(1)
checks = []
for shape, dt, kw in [((40, 44, 48), np.float32, dict(patch_size=5, patch_distance=3, h=0.2)),
                      ((32, 32, 32), np.float64, dict(patch_size=7, patch_distance=4, h=0.2, sigma=0.1)),
                      ((200, 220), np.float32, {}),
                      ((30, 31, 33), np.uint16, dict(patch_size=3, patch_distance=2, h=0.05,
                                                     preserve_range=False))]:
    x = rng.random(shape)
    x = (x * 60000).astype(dt) if dt == np.uint16 else x.astype(dt)
    g, c = nlm_cuda.denoise_nl_means(x, **kw), sk(x, **kw)
    checks.append(dict(shape=shape, dtype=np.dtype(dt).name, kw=kw,
                       bitwise=bool(np.array_equal(g.view(np.uint8), c.view(np.uint8)))))
res["checks"] = checks
if p is not None:
    res["cuda_dlls_loaded"] = sorted({m.path for m in p.memory_maps() if any(
        k in os.path.basename(m.path).lower() for k in ("nvrtc", "cudart", "nvcuda", "nvjitlink"))})
print("RESULT " + json.dumps(res, default=str))
