"""Battery Stage 3 eval: CG variants on the stride-100 subset.
Arms: base14, base+win (reference), base+cgwin (seed1),
base+cgavg (mean of seed1 and seed2 statistics),
base+cgstiff (amplitude-calibrated CG)."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier
from rod_eval import evaluate
from window_eval import PROTEINS, GBM, LAG_IDX

LI = LAG_IDX[10]


def load(protein):
    Xs, Ws, W1, W2, Wst, ys = [], [], [], [], [], []
    for r in (1, 2, 3):
        tid = f"atlas-{protein}-analysis-R{r}"
        z = np.load(f"win_hb_{tid}.npz")
        c1 = np.load(f"cg_hb_{tid}.npz")
        c2 = np.load(f"cgseed2_hb_{tid}.npz")
        cs = np.load(f"cgstiff_hb_{tid}.npz")
        wi = c1["win_idx"]
        m = (~z["state"][wi]) & z["valid"][wi, LI]
        Xs.append(z["X"][wi][m]); Ws.append(z["W"][wi][m])
        W1.append(c1["W_cg"][m]); W2.append(c2["W_cg"][m]); Wst.append(cs["W_cg"][m])
        ys.append(z["Y"][wi, LI][m])
    return (np.concatenate(Xs), np.concatenate(Ws), np.concatenate(W1),
            np.concatenate(W2), np.concatenate(Wst), np.concatenate(ys))


def main():
    out = {}
    for test in ["1mix_A", "2qt4_A"]:
        Xtr, Wtr, Atr, Btr, Str, ytr = [], [], [], [], [], []
        for p in PROTEINS:
            if p == test:
                continue
            X, W, W1, W2, Wst, y = load(p)
            if len(y) > 40000:
                idx = np.random.default_rng(0).choice(len(y), 40000, replace=False)
                X, W, W1, W2, Wst, y = X[idx], W[idx], W1[idx], W2[idx], Wst[idx], y[idx]
            Xtr.append(X); Wtr.append(W); Atr.append(W1); Btr.append(W2)
            Str.append(Wst); ytr.append(y)
        Xtr = np.concatenate(Xtr); Wtr = np.concatenate(Wtr)
        Atr = np.concatenate(Atr); Btr = np.concatenate(Btr)
        Str = np.concatenate(Str); ytr = np.concatenate(ytr)
        Xte, Wte, A, B, S, yte = load(test)
        arms = {
            "base14": (Xtr, Xte),
            "base+win": (np.concatenate([Xtr, Wtr], 1), np.concatenate([Xte, Wte], 1)),
            "base+cgwin": (np.concatenate([Xtr, Atr], 1), np.concatenate([Xte, A], 1)),
            "base+cgavg": (np.concatenate([Xtr, (Atr + Btr) / 2], 1),
                           np.concatenate([Xte, (A + B) / 2], 1)),
            "base+cgstiff": (np.concatenate([Xtr, Str], 1), np.concatenate([Xte, S], 1)),
        }
        res = {}
        for tag, (Aa, Bb) in arms.items():
            m = HistGradientBoostingClassifier(**GBM).fit(Aa, ytr)
            res[tag] = evaluate(yte, m.predict_proba(Bb)[:, 1])
            print(f"{test} {tag:14s} AUC {res[tag]['auc']:.4f} Brier {res[tag]['brier']:.4f} "
                  f"LogLoss {res[tag]['logloss']:.4f}", flush=True)
        gw = res["base+win"]["auc"] - res["base14"]["auc"]
        for tag in res:
            res[tag]["auc_gain_recovered"] = float((res[tag]["auc"] - res["base14"]["auc"]) / gw)
        out[test] = res
    Path("results_subset3.json").write_text(json.dumps(out, indent=1))
    print("saved results_subset3.json")


if __name__ == "__main__":
    main()
