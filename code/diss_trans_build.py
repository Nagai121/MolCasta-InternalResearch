"""Break/formation counts for HB pairs over the past 50 frames.

For every win-cache row, count transitions of the bonded series
(N...O <= 3.5 A) over frames t-49..t: breaks = #(1->0),
forms = #(0->1). Saved aligned to win rows:
diss_trans_{tid}.npz with TR (n,2) float32 [breaks50, forms50].
Rows with origin < 49 do not exist in win caches (origins start
at 49), so all rows are computable.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica
from phenomena import _mic

HB = 3.5


def build(tid):
    cache = Path(f"diss_trans_{tid}.npz")
    if cache.exists():
        return cache
    z = np.load(f"win_hb_{tid}.npz")
    pos, idx, is_pro, box, n = load_replica(tid)
    box = float(box)
    origins = z["origin"]; da = z["d_atom"]; aa = z["a_atom"]
    TR = np.zeros((len(origins), 2), dtype=np.float32)
    for t in sorted(set(origins.tolist())):
        m = np.where(origins == t)[0]
        d = da[m]; a = aa[m]
        series = np.empty((50, len(m)), dtype=bool)
        for k, f in enumerate(range(t - 49, t + 1)):
            dd = np.linalg.norm(_mic(pos[f, d] - pos[f, a], box), axis=1)
            series[k] = dd <= HB
        TR[m, 0] = (series[:-1] & ~series[1:]).sum(axis=0)
        TR[m, 1] = (~series[:-1] & series[1:]).sum(axis=0)
    np.savez_compressed(cache, TR=TR)
    return cache


if __name__ == "__main__":
    for tid in sys.argv[1:]:
        build(tid)
        print(tid, "done", flush=True)
