"""E2b: is scikit-image's denoise_nl_means single-threaded?  CPU time vs wall time,
peak thread count, and the BLAS/OpenMP thread pools present in the process."""
import threading
import time

import numpy as np
import psutil
from threadpoolctl import threadpool_info

import common
from bench_worker import make_volume


def main():
    from skimage.restoration import denoise_nl_means
    p = psutil.Process()
    img = make_volume((96, 96, 96), np.float32, 2024)
    peak = [0]
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], p.num_threads())
            time.sleep(0.05)

    threads_before = p.num_threads()
    th = threading.Thread(target=watch, daemon=True)
    th.start()
    c0, w0 = p.cpu_times(), time.perf_counter()
    denoise_nl_means(img, patch_size=7, patch_distance=5, h=0.25, fast_mode=True)
    w = time.perf_counter() - w0
    c1 = p.cpu_times()
    stop.set()
    th.join()
    cpu = (c1.user - c0.user) + (c1.system - c0.system)
    res = dict(wall_s=w, cpu_s=cpu, cpu_over_wall=cpu / w, threads_before=threads_before,
               peak_threads_during_call=peak[0] - 1,  # minus the watcher thread
               threadpools=[{k: v for k, v in t.items() if k in ("user_api", "internal_api", "num_threads")}
                            for t in threadpool_info()],
               cpu=common.environment()["cpu"])
    common.save_json("e2_cpu_threads.json", res)
    print(res)


if __name__ == "__main__":
    main()
