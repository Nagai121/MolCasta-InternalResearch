"""Trial H of DESIGN11: salt bridges with solvent-competition
configuration features (salt_h_build.py) on top of realised
history.

Arms: base+hist (reference) / base+H6 / base+hist+H6.
Tasks: formation (state==0, control) and dissociation
(state==1, primary). Rows restricted to origin >= 49 for all
arms (history exists). Per-lag GBM at lags 10/50/200/900;
train 13 proteins, tests 1mix_A and 2qt4_A.
SASA stratification (dissociation, lags 10/50): test rows
split at the median pair SASA (sasa_q_p + sasa_q_n from the
salt2 features) within the task/lag subset of the test
protein; AUC reported for the exposed and buried halves.
Verdict (fixed in DESIGN11, 2026-11-18): signal = base+hist+H6
beats base+hist by >= +0.01 AUC at lag 10 on dissociation on
BOTH tests AND the exposed-half gain is positive on both
tests; no signal = lag-10 gain < +0.003 on either test, or
exposed-half gain <= 0 on either test.
Output: results_salth.json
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
    Xs, Hs, Fs, Ss, Ys, Vs, Qs = [], [], [], [], [], [], []
    for r in (1, 2, 3):
        tid = f"atlas-{protein}-analysis-R{r}"
        if not Path(f"salt_h_{tid}.npz").exists():
            print("skip replica (no H cache):", tid, flush=True)
            continue
        z = np.load(f"phen_salt_{tid}.npz")
        h = np.load(f"salt_hist_{tid}.npz")
        f = np.load(f"salt_h_{tid}.npz")
        e = np.load(f"salt2_{tid}.npz")
        assert np.array_equal(h["origin"], f["origin"])
        m = h["origin"] >= 49
        Xs.append(z["X"][m]); Hs.append(h["H"][m]); Fs.append(f["H"][m])
        Ss.append(z["state"][m]); Ys.append(z["Y"][m]); Vs.append(z["valid"][m])
        names = list(e["names_E"])
        q = e["E"][:, names.index("sasa_q_p")] + e["E"][:, names.index("sasa_q_n")]
        Qs.append(q[m])
    return (np.concatenate(Xs), np.concatenate(Hs), np.concatenate(Fs),
            np.concatenate(Ss), np.concatenate(Ys), np.concatenate(Vs),
            np.concatenate(Qs))


def run(test):
    X_, H_, F_, S_, Y_, V_ = [], [], [], [], [], []
    for p in PROTEINS:
        if p == test:
            continue
        X, H, F, S, Y, V, Q = load(p)
        X_.append(X); H_.append(H); F_.append(F); S_.append(S); Y_.append(Y); V_.append(V)
    Xtr = np.concatenate(X_); Htr = np.concatenate(H_); Ftr = np.concatenate(F_)
    Str = np.concatenate(S_); Ytr = np.concatenate(Y_); Vtr = np.concatenate(V_)
    del X_, H_, F_, S_, Y_, V_
    Xte, Hte, Fte, Ste, Yte, Vte, Qte = load(test)
    arms_tr = {"base+hist": np.concatenate([Xtr, Htr], 1),
               "base+H": np.concatenate([Xtr, Ftr], 1),
               "base+hist+H": np.concatenate([Xtr, Htr, Ftr], 1)}
    arms_te = {"base+hist": np.concatenate([Xte, Hte], 1),
               "base+H": np.concatenate([Xte, Fte], 1),
               "base+hist+H": np.concatenate([Xte, Hte, Fte], 1)}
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
                pred = m.predict_proba(arms_te[arm][mte])[:, 1]
                out[task][arm][lag] = evaluate(yte, pred)
                if task == "dissociation" and lag in (10, 50) and arm != "base+H":
                    q = Qte[mte]
                    med = float(np.median(q))
                    strata = {}
                    for name, sm in (("exposed", q >= med), ("buried", q < med)):
                        if sm.sum() > 50 and 0 < yte[sm].sum() < sm.sum():
                            strata[name] = evaluate(yte[sm], pred[sm])
                    out[task][arm][lag]["strata"] = strata
                    out[task][arm][lag]["sasa_median"] = med
            print(f"{test} {task} {arm:12s} " +
                  " ".join(f"@{l} {out[task][arm][l]['auc']:.4f}" for l in LAGS), flush=True)
    return out


if __name__ == "__main__":
    f = Path("results_salth.json")
    out = json.loads(f.read_text()) if f.exists() else {}
    for test in ["1mix_A", "2qt4_A"]:
        if test in out:
            continue
        out[test] = run(test)
        f.write_text(json.dumps(out, indent=1, default=str))
    print("saved results_salth.json", flush=True)
