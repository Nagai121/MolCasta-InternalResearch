"""Battery Stage 2/3 eval on the stride-100 subset.

Arms (HB formation, lag 10): base14, base+win (true, reference),
base+cgwin (Go CG, DESIGN4), base+anmwin (ANM-sampled window),
base+enm (ENM extended features, sigma calibrated on the
training proteins). Recovery ratios are computed against the
base+win arm on the identical subset.
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from rod_eval import evaluate
from window_eval import PROTEINS, GBM, LAG_IDX

LI = LAG_IDX[10]
W50_STD = 10


def load(protein):
    Xs, Ws, Wc, Wa, Es, ys = [], [], [], [], [], []
    for r in (1, 2, 3):
        tid = f"atlas-{protein}-analysis-R{r}"
        z = np.load(f"win_hb_{tid}.npz")
        c = np.load(f"cg_hb_{tid}.npz")
        a = np.load(f"anm_hb_{tid}.npz")
        e = np.load(f"enmsub_hb_{tid}.npz")
        wi = c["win_idx"]
        assert np.array_equal(a["win_idx"], wi) and np.array_equal(e["win_idx"], wi)
        m = (~z["state"][wi]) & z["valid"][wi, LI]
        Xs.append(z["X"][wi][m]); Ws.append(z["W"][wi][m]); Wc.append(c["W_cg"][m])
        Wa.append(a["W_anm"][m]); Es.append(e["E"][m]); ys.append(z["Y"][wi, LI][m])
    return (np.concatenate(Xs), np.concatenate(Ws), np.concatenate(Wc),
            np.concatenate(Wa), np.concatenate(Es), np.concatenate(ys))


def main():
    out = {}
    for test in ["1mix_A", "2qt4_A"]:
        pool = {}
        Xtr, Wtr, Wctr, Watr, Etr, ytr = [], [], [], [], [], []
        for p in PROTEINS:
            if p == test:
                continue
            X, W, Wc, Wa, E, y = load(p)
            pool[p] = (X, W, Wc, Wa, E, y)
            if len(y) > 40000:
                idx = np.random.default_rng(0).choice(len(y), 40000, replace=False)
                X, W, Wc, Wa, E, y = X[idx], W[idx], Wc[idx], Wa[idx], E[idx], y[idx]
            Xtr.append(X); Wtr.append(W); Wctr.append(Wc); Watr.append(Wa)
            Etr.append(E); ytr.append(y)
        Xtr = np.concatenate(Xtr); Wtr = np.concatenate(Wtr); Wctr = np.concatenate(Wctr)
        Watr = np.concatenate(Watr); Etr = np.concatenate(Etr); ytr = np.concatenate(ytr)
        Xte, Wte, Wcte, Wate, Ete, yte = load(test)
        # ENM sigma calibration on uncapped training rows
        ratios = []
        for p, (X, W, Wc, Wa, E, y) in pool.items():
            sd = E[:, 0]
            ok = sd > 1e-6
            ratios.append(W[ok][:, W50_STD] / sd[ok])
        fac = float(np.median(np.concatenate(ratios)))

        def enm_feats(X, E):
            s = np.maximum(E[:, 0] * fac, 1e-6)
            d0 = X[:, 0]
            return np.stack([s, norm.cdf((3.5 - d0) / s), norm.cdf((4.5 - d0) / s),
                             E[:, 1] * fac, E[:, 2] * fac, E[:, 3] * fac, E[:, 4]], axis=1)
        arms = {
            "base14": (Xtr, Xte),
            "base+win": (np.concatenate([Xtr, Wtr], 1), np.concatenate([Xte, Wte], 1)),
            "base+cgwin": (np.concatenate([Xtr, Wctr], 1), np.concatenate([Xte, Wcte], 1)),
            "base+anmwin": (np.concatenate([Xtr, Watr], 1), np.concatenate([Xte, Wate], 1)),
            "base+enm": (np.concatenate([Xtr, enm_feats(Xtr, Etr)], 1),
                         np.concatenate([Xte, enm_feats(Xte, Ete)], 1)),
        }
        res = {}
        for tag, (A, B) in arms.items():
            m = HistGradientBoostingClassifier(**GBM).fit(A, ytr)
            res[tag] = evaluate(yte, m.predict_proba(B)[:, 1])
            print(f"{test} {tag:13s} AUC {res[tag]['auc']:.4f} Brier {res[tag]['brier']:.4f} "
                  f"LogLoss {res[tag]['logloss']:.4f}", flush=True)
        gw = res["base+win"]["auc"] - res["base14"]["auc"]
        for tag in res:
            res[tag]["auc_gain_recovered"] = float((res[tag]["auc"] - res["base14"]["auc"]) / gw)
        out[test] = res
    Path("results_subset.json").write_text(json.dumps(out, indent=1))
    print("saved results_subset.json")


if __name__ == "__main__":
    main()
