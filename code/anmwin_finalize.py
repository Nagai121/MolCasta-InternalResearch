"""Phase B: calibrate the ANM series scale on training proteins
(median ratio of true w50 std to sampled std, formation
candidates), rescale each series around its true distance at t,
and compute the 17 window statistics -> anm_hb_{tid}.npz."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from win_build import _series_stats
from window_eval import PROTEINS

TESTS = {"1mix_A", "2qt4_A"}
W50_STD = 10  # W layout: w10 block 0-7, w50 block 8-15, std at +2


def tid_of(p, r):
    return f"atlas-{p}-analysis-R{r}"


def main():
    ratios = []
    for p in PROTEINS:
        if p in TESTS:
            continue
        for r in (1, 2, 3):
            tid = tid_of(p, r)
            s = np.load(f"anmser_{tid}.npz")
            z = np.load(f"win_hb_{tid}.npz")
            wi = s["win_idx"]
            m = ~z["state"][wi]
            sampled_std = s["series"][m].std(axis=1)
            true_std = z["W"][wi][m][:, W50_STD]
            ok = sampled_std > 1e-6
            ratios.append(true_std[ok] / sampled_std[ok])
    factor = float(np.median(np.concatenate(ratios)))
    print(f"calibration factor (train proteins): {factor:.4f}", flush=True)
    for p in PROTEINS:
        for r in (1, 2, 3):
            tid = tid_of(p, r)
            cache = Path(f"anm_hb_{tid}.npz")
            if cache.exists():
                continue
            s = np.load(f"anmser_{tid}.npz")
            z = np.load(f"win_hb_{tid}.npz")
            wi = s["win_idx"]
            ser = s["series"].astype(np.float64)  # (rows, 50)
            d0 = z["X"][wi][:, 0].astype(np.float64)
            ser = d0[:, None] + (ser - ser.mean(axis=1, keepdims=True)) * factor
            s50 = _series_stats(ser.T)      # (8, rows)
            s10 = _series_stats(ser[:, -10:].T)
            W = np.concatenate([s10, s50, (s["caca_std"] * factor)[None, :]], axis=0).T
            np.savez_compressed(cache, W_anm=W.astype(np.float32), win_idx=wi)
            print(tid, "done", flush=True)


if __name__ == "__main__":
    main()
