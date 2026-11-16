"""Arms 1+2 of DESIGN9: history features and survival pooling
for dissociation (HB and salt bridges).

Arm 1 arms:  HB   base14 / base+win17 / base+win17+trans2
             salt base12 / base+hist8   (rows restricted to
             origin >= 49 for both arms, where history exists)
Arm 2:       per-lag GBM vs pooled GBM (log10 lag as a feature,
             one model for all horizons), on base features and
             on the arm-1 full feature set.
Output: results_diss.json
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


def load_hb(protein):
    Xs, Ws, Ts, Ss, Ys, Vs = [], [], [], [], [], []
    for r in (1, 2, 3):
        tid = f"atlas-{protein}-analysis-R{r}"
        z = np.load(f"win_hb_{tid}.npz")
        t = np.load(f"diss_trans_{tid}.npz")
        Xs.append(z["X"]); Ws.append(z["W"]); Ts.append(t["TR"])
        Ss.append(z["state"]); Ys.append(z["Y"]); Vs.append(z["valid"])
    return (np.concatenate(Xs), np.concatenate(Ws), np.concatenate(Ts),
            np.concatenate(Ss), np.concatenate(Ys), np.concatenate(Vs))


def load_salt(protein):
    Xs, Hs, Os, Ss, Ys, Vs = [], [], [], [], [], []
    for r in (1, 2, 3):
        tid = f"atlas-{protein}-analysis-R{r}"
        z = np.load(f"phen_salt_{tid}.npz")
        h = np.load(f"salt_hist_{tid}.npz")
        Xs.append(z["X"]); Hs.append(h["H"]); Os.append(h["origin"])
        Ss.append(z["state"]); Ys.append(z["Y"]); Vs.append(z["valid"])
    return (np.concatenate(Xs), np.concatenate(Hs), np.concatenate(Os),
            np.concatenate(Ss), np.concatenate(Ys), np.concatenate(Vs))


def eval_perlag(Ftr, Str_, Ytr, Vtr, Fte, Ste, Yte, Vte):
    """Ftr/Fte: dict arm -> feature matrix. Returns arm -> lag -> metrics."""
    out = {}
    for arm, (A_tr, A_te) in Ftr.items():
        out[arm] = {}
        for lag, li in LAGS.items():
            mtr = Str_ & Vtr[:, li]; mte = Ste & Vte[:, li]
            Xtr, ytr = cap(A_tr[mtr], ~Ytr[mtr, li], 150000)
            m = HistGradientBoostingClassifier(**GBM).fit(Xtr, ytr)
            out[arm][lag] = evaluate(~Yte[mte, li], m.predict_proba(A_te[mte])[:, 1])
    return out


def eval_pooled(Atr, Str_, Ytr, Vtr, Ate, Ste, Yte, Vte):
    """One GBM on all (sample, lag) rows with log10(lag) appended."""
    rows_tr, rows_te = [], []
    Xtr_l, ytr_l = [], []
    for lag, li in LAGS.items():
        mtr = Str_ & Vtr[:, li]
        Xtr_l.append(np.concatenate([Atr[mtr], np.full((mtr.sum(), 1), np.log10(lag))], 1))
        ytr_l.append(~Ytr[mtr, li])
    Xall = np.concatenate(Xtr_l); yall = np.concatenate(ytr_l)
    Xall, yall = cap(Xall, yall, 400000)
    m = HistGradientBoostingClassifier(**GBM).fit(Xall, yall)
    out = {}
    for lag, li in LAGS.items():
        mte = Ste & Vte[:, li]
        Xq = np.concatenate([Ate[mte], np.full((mte.sum(), 1), np.log10(lag))], 1)
        out[lag] = evaluate(~Yte[mte, li], m.predict_proba(Xq)[:, 1])
    return out


def run_hb(test):
    Xtr_, Wtr_, Ttr_, Str_, Ytr, Vtr = [], [], [], [], [], []
    for p in PROTEINS:
        if p == test:
            continue
        X, W, T, S, Y, V = load_hb(p)
        m = S.astype(bool)  # dissociation rows only: bonded at origin
        Xtr_.append(X[m]); Wtr_.append(W[m]); Ttr_.append(T[m]); Str_.append(S[m]); Ytr.append(Y[m]); Vtr.append(V[m])
    Xtr = np.concatenate(Xtr_); Wtr = np.concatenate(Wtr_); Ttr = np.concatenate(Ttr_)
    Str_ = np.concatenate(Str_); Ytr = np.concatenate(Ytr); Vtr = np.concatenate(Vtr)
    del Xtr_, Wtr_, Ttr_
    Xte, Wte, Tte, Ste, Yte, Vte = load_hb(test)
    m = Ste.astype(bool)
    Xte, Wte, Tte, Ste, Yte, Vte = Xte[m], Wte[m], Tte[m], Ste[m], Yte[m], Vte[m]
    arms_tr = {"base": Xtr, "base+win": np.concatenate([Xtr, Wtr], 1),
               "base+win+trans": np.concatenate([Xtr, Wtr, Ttr], 1)}
    arms_te = {"base": Xte, "base+win": np.concatenate([Xte, Wte], 1),
               "base+win+trans": np.concatenate([Xte, Wte, Tte], 1)}
    res = {"perlag": eval_perlag({k: (arms_tr[k], arms_te[k]) for k in arms_tr},
                                 Str_, Ytr, Vtr, None, Ste, Yte, Vte)}
    res["pooled"] = {"base": eval_pooled(Xtr, Str_, Ytr, Vtr, Xte, Ste, Yte, Vte),
                     "base+win+trans": eval_pooled(arms_tr["base+win+trans"], Str_, Ytr, Vtr,
                                                   arms_te["base+win+trans"], Ste, Yte, Vte)}
    for arm, rr in res["perlag"].items():
        print(f"HB {test} {arm:16s} " + " ".join(f"@{l} {rr[l]['auc']:.4f}" for l in LAGS), flush=True)
    for arm, rr in res["pooled"].items():
        print(f"HB {test} pooled-{arm:10s} " + " ".join(f"@{l} {rr[l]['auc']:.4f}" for l in LAGS), flush=True)
    return res


def run_salt(test):
    Xtr_, Htr_, Str_, Ytr, Vtr = [], [], [], [], []
    for p in PROTEINS:
        if p == test:
            continue
        X, H, O, S, Y, V = load_salt(p)
        m = (O >= 49) & S.astype(bool)  # history exists + bonded at origin
        Xtr_.append(X[m]); Htr_.append(H[m]); Str_.append(S[m]); Ytr.append(Y[m]); Vtr.append(V[m])
    Xtr = np.concatenate(Xtr_); Htr = np.concatenate(Htr_); Str_ = np.concatenate(Str_)
    Ytr = np.concatenate(Ytr); Vtr = np.concatenate(Vtr)
    del Xtr_, Htr_
    X, H, O, Ste, Yte, Vte = load_salt(test)
    m = (O >= 49) & Ste.astype(bool)
    Xte, Hte, Ste, Yte, Vte = X[m], H[m], Ste[m], Yte[m], Vte[m]
    arms_tr = {"base": Xtr, "base+hist": np.concatenate([Xtr, Htr], 1)}
    arms_te = {"base": Xte, "base+hist": np.concatenate([Xte, Hte], 1)}
    res = {"perlag": eval_perlag({k: (arms_tr[k], arms_te[k]) for k in arms_tr},
                                 Str_, Ytr, Vtr, None, Ste, Yte, Vte)}
    res["pooled"] = {"base": eval_pooled(Xtr, Str_, Ytr, Vtr, Xte, Ste, Yte, Vte),
                     "base+hist": eval_pooled(arms_tr["base+hist"], Str_, Ytr, Vtr,
                                              arms_te["base+hist"], Ste, Yte, Vte)}
    for arm, rr in res["perlag"].items():
        print(f"salt {test} {arm:10s} " + " ".join(f"@{l} {rr[l]['auc']:.4f}" for l in LAGS), flush=True)
    for arm, rr in res["pooled"].items():
        print(f"salt {test} pooled-{arm:8s} " + " ".join(f"@{l} {rr[l]['auc']:.4f}" for l in LAGS), flush=True)
    return res


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("hb", "all"):
        out = {}
        for test in ["1mix_A", "2qt4_A"]:
            out[f"hb_{test}"] = run_hb(test)
            Path("results_diss_hb.json").write_text(json.dumps(out, indent=1, default=str))
        print("saved results_diss_hb.json", flush=True)
    if mode in ("salt", "all"):
        out = {}
        for test in ["1mix_A", "2qt4_A"]:
            out[f"salt_{test}"] = run_salt(test)
            Path("results_diss_salt.json").write_text(json.dumps(out, indent=1, default=str))
        print("saved results_diss_salt.json", flush=True)
