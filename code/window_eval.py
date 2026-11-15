"""Experiment A: multi-frame window features vs base features.

HB formation, train 13 proteins / test 1mix_A, identical samples
(win_hb caches, origins t >= 49). Models: base14 vs base14+win17.
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier
from rod_eval import evaluate

GBM = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=0)
PROTEINS = ["1bgf_A", "1ifg_A", "1j8r_A", "1mix_A", "1msc_A", "1qw2_A", "2b0a_A",
            "2cg7_A", "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A"]
TEST = sys.argv[1] if len(sys.argv) > 1 else "1mix_A"
LAG_IDX = {10: 3, 50: 5}


def load(protein, lag_idx):
    Xs, Ws, ys = [], [], []
    for r in (1, 2, 3):
        z = np.load(f"win_hb_atlas-{protein}-analysis-R{r}.npz")
        m = (~z["state"]) & z["valid"][:, lag_idx]
        Xs.append(z["X"][m]); Ws.append(z["W"][m]); ys.append(z["Y"][m, lag_idx])
    return np.concatenate(Xs), np.concatenate(Ws), np.concatenate(ys)


def cap(X, W, y, n, seed=0):
    if len(y) <= n:
        return X, W, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), n, replace=False)
    return X[idx], W[idx], y[idx]


def main():
    out = {"test_protein": TEST, "lags": {}}
    for lag, li in LAG_IDX.items():
        Xtr, Wtr, ytr = [], [], []
        for p in PROTEINS:
            if p == TEST:
                continue
            X, W, y = cap(*load(p, li), 40000)
            Xtr.append(X); Wtr.append(W); ytr.append(y)
        Xtr = np.concatenate(Xtr); Wtr = np.concatenate(Wtr); ytr = np.concatenate(ytr)
        Xte, Wte, yte = load(TEST, li)
        res = {}
        for tag, Atr, Ate in (("base14", Xtr, Xte),
                              ("base+win", np.concatenate([Xtr, Wtr], axis=1),
                               np.concatenate([Xte, Wte], axis=1))):
            m = HistGradientBoostingClassifier(**GBM).fit(Atr, ytr)
            p = m.predict_proba(Ate)[:, 1]
            res[tag] = evaluate(yte, p)
        res["constant"] = evaluate(yte, np.full(len(yte), ytr.mean()))
        res["n_train"], res["n_test"] = int(len(ytr)), int(len(yte))
        res["test_pos_rate"] = float(yte.mean())
        out["lags"][str(lag)] = res
        for tag in ("base14", "base+win", "constant"):
            mm = res[tag]
            print(f"lag {lag:3d} {tag:9s} AUC {mm['auc']:.4f} Brier {mm['brier']:.4f} "
                  f"LogLoss {mm['logloss']:.4f} ECE {mm['ece']:.4f}", flush=True)
    Path(f"results_window_{TEST}.json").write_text(json.dumps(out, indent=1))
    print("saved", f"results_window_{TEST}.json")


if __name__ == "__main__":
    main()
