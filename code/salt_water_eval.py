"""Arm 3 of DESIGN9: salt bridges with water features.

Arms: base12 / base+hist8 / base+water5 / base+hist+water.
Tasks: formation (state==0) and dissociation (state==1).
Rows restricted to origin >= 49 for all arms (history exists).
Per-lag GBM at lags 10/50/200/900; train 13 proteins, tests
1mix_A and 2qt4_A. Win rule (fixed in DESIGN9): +0.01 AUC at
lag 10, same direction on both tests, per task.
Output: results_saltwater.json
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier
from rod_eval import evaluate
from window_eval import PROTEINS, GBM

LAGS = {10: 3, 50: 5, 200: 7, 900: 9}
RNG = np.random.default_rng(0)


def cap(X, y, n):
    if len(y) <= n:
        return X, y
    i = RNG.choice(len(y), n, replace=False)
    return X[i], y[i]


def load(protein):
    Xs, Hs, Ws, Ss, Ys, Vs = [], [], [], [], [], []
    for r in (1, 2, 3):
        tid = f"atlas-{protein}-analysis-R{r}"
        if not Path(f"salt_water_{tid}.npz").exists():
            print("skip replica (no water cache):", tid, flush=True)
            continue
        z = np.load(f"phen_salt_{tid}.npz")
        h = np.load(f"salt_hist_{tid}.npz")
        w = np.load(f"salt_water_{tid}.npz")
        assert np.array_equal(h["origin"], w["origin"])
        m = h["origin"] >= 49
        Xs.append(z["X"][m]); Hs.append(h["H"][m]); Ws.append(w["W"][m])
        Ss.append(z["state"][m]); Ys.append(z["Y"][m]); Vs.append(z["valid"][m])
    return (np.concatenate(Xs), np.concatenate(Hs), np.concatenate(Ws),
            np.concatenate(Ss), np.concatenate(Ys), np.concatenate(Vs))


def run(test):
    X_, H_, W_, S_, Y_, V_ = [], [], [], [], [], []
    for p in PROTEINS:
        if p == test:
            continue
        X, H, W, S, Y, V = load(p)
        X_.append(X); H_.append(H); W_.append(W); S_.append(S); Y_.append(Y); V_.append(V)
    Xtr = np.concatenate(X_); Htr = np.concatenate(H_); Wtr = np.concatenate(W_)
    Str = np.concatenate(S_); Ytr = np.concatenate(Y_); Vtr = np.concatenate(V_)
    del X_, H_, W_, S_, Y_, V_
    Xte, Hte, Wte, Ste, Yte, Vte = load(test)
    arms_tr = {"base": Xtr, "base+hist": np.concatenate([Xtr, Htr], 1),
               "base+water": np.concatenate([Xtr, Wtr], 1),
               "base+hist+water": np.concatenate([Xtr, Htr, Wtr], 1)}
    arms_te = {"base": Xte, "base+hist": np.concatenate([Xte, Hte], 1),
               "base+water": np.concatenate([Xte, Wte], 1),
               "base+hist+water": np.concatenate([Xte, Hte, Wte], 1)}
    out = {}
    for task, want in (("formation", 0), ("dissociation", 1)):
        out[task] = {}
        for arm in arms_tr:
            out[task][arm] = {}
            for lag, li in LAGS.items():
                mtr = (Str == want) & (Vtr[:, li] > 0)
                mte = (Ste == want) & (Vte[:, li] > 0)
                ytr = Ytr[mtr, li] if want == 0 else ~Ytr[mtr, li]
                yte = Yte[mte, li] if want == 0 else ~Yte[mte, li]
                Xf, yf = cap(arms_tr[arm][mtr], ytr, 120_000)
                m = HistGradientBoostingClassifier(**GBM).fit(Xf, yf)
                out[task][arm][lag] = evaluate(yte, m.predict_proba(arms_te[arm][mte])[:, 1])
            print(f"{test} {task} {arm:16s} " +
                  " ".join(f"@{l} {out[task][arm][l]['auc']:.4f}" for l in LAGS), flush=True)
    return out


if __name__ == "__main__":
    f = Path("results_saltwater.json")
    out = json.loads(f.read_text()) if f.exists() else {}
    for test in ["1mix_A", "2qt4_A"]:
        if test in out:
            continue
        out[test] = run(test)
        f.write_text(json.dumps(out, indent=1, default=str))
    print("saved results_saltwater.json", flush=True)
