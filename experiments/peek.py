"""Print a one-line summary per measurement of results/bench_<suite>.jsonl."""
import json
import os
import sys

import common

suite = sys.argv[1] if len(sys.argv) > 1 else "gpu"
prefix = sys.argv[2] if len(sys.argv) > 2 else ""
for line in open(os.path.join(common.RESULTS, f"bench_{suite}.jsonl")):
    r = json.loads(line)
    if not r["tag"].startswith(prefix):
        continue
    i = r.get("info", {})
    print(f"{r['tag']:42s}#{r['proc']} ok={r.get('ok')!s:5} first={r.get('first_call_s', 0):8.3f} "
          f"med={r.get('median_s', 0):8.3f} min={r.get('min_s', 0):8.3f} max={r.get('max_s', 0):8.3f} "
          f"h2d={r.get('h2d_s', 0):.3f} d2h={r.get('d2h_s', 0):.3f} "
          f"peakGiB={r.get('peak_device_bytes', 0) / 2 ** 30:.2f} plan={i.get('tile')} "
          f"{str(r.get('error', ''))[:160]}")
