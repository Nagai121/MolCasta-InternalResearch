"""Battery round 2, trial 3 (eval): short real all-atom MD windows.

Same subset and protocol as subset_eval.py (stride-100 origins), but
restricted to the origins for which md_build.py produced a 100 ps
OpenMM window (MD_ORIGINS below). Arms: base14, base+win (true,
reference), base+mdwin. Recovery vs base14/base+win on the identical
rows. Training rows capped at 40000 per protein (seed 0), as in
subset_eval.py.

Engine note: GROMACS is not installed on this machine; OpenMM 8.6.1
(Amber ff14SB + GBn2 implicit solvent) is used instead. The synthetic
window is generated forward from the origin frame, exactly like the
DESIGN4 CG window.
"""
import gc
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier

from rod_eval import evaluate
from window_eval import PROTEINS, GBM, LAG_IDX

LI = LAG_IDX[10]
# Origins actually covered by MD (decided from the measured per-origin
# cost; see DESIGN5 addendum draft). All 10 stride-100 origins if the
# build completed, otherwise the subset recorded in md_origins.txt.
def md_origins():
    p = Path("md_origins.txt")
    if p.exists():
        return [int(x) for x in p.read_text().split()]
    return list(range(49, 1000, 100))


def load_md(protein):
    """Rows of the stride-100 subset whose origin has an MD window."""
    Xs, Ws, Wm, ys = [], [], [], []
    for r in (1, 2, 3):
        tid = f"atlas-{protein}-analysis-R{r}"
        z = np.load(f"win_hb_{tid}.npz")
        c = np.load(f"cg_hb_{tid}.npz")
        wi = c["win_idx"]
        keep = np.isin(z["origin"][wi], md_origins())
        wi_k = wi[keep]
        # assemble MD windows in win_idx order
        Wm_parts = {}
        for o in md_origins():
            f = Path(f"md_hb_{tid}_o{o}.npz")
            if not f.exists():
                raise FileNotFoundError(f)
            d = np.load(f)
            Wm_parts[o] = (d["win_idx"], d["W_md"])
        pos_in_wi = {int(v): i for i, v in enumerate(wi_k)}
        Wm_all = np.zeros((len(wi_k), 17), dtype=np.float32)
        for o, (owi, W) in Wm_parts.items():
            for j, v in enumerate(owi):
                if int(v) in pos_in_wi:
                    Wm_all[pos_in_wi[int(v)]] = W[j]
        m = (~z["state"][wi_k]) & z["valid"][wi_k, LI]
        Xs.append(z["X"][wi_k][m])
        Ws.append(z["W"][wi_k][m])
        Wm.append(Wm_all[m])
        ys.append(z["Y"][wi_k, LI][m])
    return (np.concatenate(Xs), np.concatenate(Ws),
            np.concatenate(Wm), np.concatenate(ys))


def main():
    out = {"_md_origins": md_origins(),
           "_engine": "OpenMM 8.6.1, Amber ff14SB + GBn2 implicit solvent, "
                      "100 ps, Langevin 300 K, 2 fs (GROMACS not installed)"}
    for test in ["1mix_A", "2qt4_A"]:
        Xtr, Wtr, Wmtr, ytr = [], [], [], []
        for p in PROTEINS:
            if p == test:
                continue
            X, W, Wm, y = load_md(p)
            if len(y) > 40000:
                idx = np.random.default_rng(0).choice(len(y), 40000, replace=False)
                X, W, Wm, y = X[idx], W[idx], Wm[idx], y[idx]
            Xtr.append(X); Wtr.append(W); Wmtr.append(Wm); ytr.append(y)
            del X, W, Wm, y
            gc.collect()
        Xtr = np.concatenate(Xtr); Wtr = np.concatenate(Wtr)
        Wmtr = np.concatenate(Wmtr); ytr = np.concatenate(ytr)
        Xte, Wte, Wmte, yte = load_md(test)
        res = {}
        for tag, A, B in (
            ("base14", Xtr, Xte),
            ("base+win", np.concatenate([Xtr, Wtr], 1),
             np.concatenate([Xte, Wte], 1)),
            ("base+mdwin", np.concatenate([Xtr, Wmtr], 1),
             np.concatenate([Xte, Wmte], 1)),
        ):
            m = HistGradientBoostingClassifier(**GBM).fit(A, ytr)
            res[tag] = evaluate(yte, m.predict_proba(B)[:, 1])
            print(f"{test} {tag:12s} AUC {res[tag]['auc']:.4f} "
                  f"Brier {res[tag]['brier']:.4f} LogLoss {res[tag]['logloss']:.4f}",
                  flush=True)
            del m, A, B
            gc.collect()
        gw = res["base+win"]["auc"] - res["base14"]["auc"]
        for tag in res:
            res[tag]["auc_gain_recovered"] = float(
                (res[tag]["auc"] - res["base14"]["auc"]) / gw)
        out[test] = res
        del Xtr, Wtr, Wmtr, ytr, Xte, Wte, Wmte, yte, res
        gc.collect()
    from battery2_common import save_partial
    save_partial("results_battery2_t3.json", out)


if __name__ == "__main__":
    main()
