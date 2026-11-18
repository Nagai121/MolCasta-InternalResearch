"""Audit tasks 3 and 7 (from interrogation v1). The main
evaluation protocol is NOT changed by these.

Audit 7: per phenomenon x task x lag x test protein, report n,
positive rate, and the constant-prediction Brier / Log Loss
(constant = the evaluated set's own positive rate).

Audit 3: HB label-boundary diagnosis. With the current labels
unchanged (bonded = N...O distance <= 3.5 A at t+lag; our label
has no angle term), take the base+win GBM's misclassified test
rows at lags 10 and 50 and decompose the errors by the row's
distance to the label boundary, |dmin(t+lag) - 3.5 A|, with
dmin recomputed from the MiniTopol coordinates.
Output: results_audit37.json
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier
from window_eval import PROTEINS, GBM
from features_real import load_replica
from phenomena import _pd

LAGS = {10: 3, 50: 5, 200: 7, 900: 9}
TESTS = ["1mix_A", "2qt4_A"]
RNG = np.random.default_rng(0)


def const_scores(y):
    p = float(y.mean())
    brier = float(np.mean((p - y) ** 2))
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    ll = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    return {"n": int(len(y)), "pos_rate": p, "const_brier": brier,
            "const_logloss": ll}


def audit7():
    out = {"hb": {}, "salt": {}}
    for test in TESTS:
        for task, want in (("formation", 0), ("dissociation", 1)):
            # HB (win caches; origins >= 49 by construction)
            Ys, Ss, Vs = [], [], []
            for r in (1, 2, 3):
                z = np.load(f"win_hb_atlas-{test}-analysis-R{r}.npz")
                Ys.append(z["Y"]); Ss.append(z["state"]); Vs.append(z["valid"])
            Y = np.concatenate(Ys); S = np.concatenate(Ss); V = np.concatenate(Vs)
            out["hb"].setdefault(test, {})[task] = {}
            for lag, li in LAGS.items():
                m = (S == want) & (V[:, li] > 0)
                y = Y[m, li] if want == 0 else ~Y[m, li]
                out["hb"][test][task][lag] = const_scores(y)
            # salt (phen caches; no origin restriction, as in the grid)
            Ys, Ss, Vs = [], [], []
            for r in (1, 2, 3):
                z = np.load(f"phen_salt_atlas-{test}-analysis-R{r}.npz")
                Ys.append(z["Y"]); Ss.append(z["state"]); Vs.append(z["valid"])
            Y = np.concatenate(Ys); S = np.concatenate(Ss); V = np.concatenate(Vs)
            out["salt"].setdefault(test, {})[task] = {}
            for lag, li in LAGS.items():
                m = (S == want) & (V[:, li] > 0)
                y = Y[m, li] if want == 0 else ~Y[m, li]
                out["salt"][test][task][lag] = const_scores(y)
    return out


def cap(X, y, n=150_000):
    if len(y) <= n:
        return X, y
    i = RNG.choice(len(y), n, replace=False)
    return X[i], y[i]


def audit3():
    out = {}
    edges = [0, 0.1, 0.3, 0.5, 1.0, np.inf]
    for test in TESTS:
        # training pool (base+win)
        X_, W_, S_, Y_, V_ = [], [], [], [], []
        for p in PROTEINS:
            if p == test:
                continue
            for r in (1, 2, 3):
                z = np.load(f"win_hb_atlas-{p}-analysis-R{r}.npz")
                X_.append(z["X"]); W_.append(z["W"]); S_.append(z["state"])
                Y_.append(z["Y"]); V_.append(z["valid"])
        Xtr = np.concatenate([np.concatenate([a, b], 1) for a, b in zip(X_, W_)])
        Str = np.concatenate(S_); Ytr = np.concatenate(Y_); Vtr = np.concatenate(V_)
        del X_, W_, S_, Y_, V_
        out[test] = {}
        for task, want in (("formation", 0), ("dissociation", 1)):
            out[test][task] = {}
            for lag in (10, 50):
                li = LAGS[lag]
                mtr = (Str == want) & (Vtr[:, li] > 0)
                ytr = Ytr[mtr, li] if want == 0 else ~Ytr[mtr, li]
                Xf, yf = cap(Xtr[mtr], ytr)
                g = HistGradientBoostingClassifier(**GBM).fit(Xf, yf)
                # test rows, per replica (identities needed)
                errs, dists = [], []
                for r in (1, 2, 3):
                    tid = f"atlas-{test}-analysis-R{r}"
                    z = np.load(f"win_hb_{tid}.npz")
                    m = (z["state"] == want) & (z["valid"][:, li] > 0)
                    if m.sum() == 0:
                        continue
                    X = np.concatenate([z["X"], z["W"]], 1)[m]
                    y = z["Y"][m, li] if want == 0 else ~z["Y"][m, li]
                    p = g.predict_proba(X)[:, 1]
                    err = (p >= 0.5) != y
                    pos, idx, is_pro, box, n = load_replica(tid)
                    org = z["origin"][m]; da = z["d_atom"][m]; aa = z["a_atom"][m]
                    fut = np.minimum(org + lag, pos.shape[0] - 1)
                    # paired distances only: _pd would build the full
                    # (m, m) matrix and OOM at m ~ 200k rows
                    delta = pos[fut, da] - pos[fut, aa]
                    delta = delta - float(box) * np.round(delta / float(box))
                    d = np.linalg.norm(delta, axis=1)
                    errs.append(err); dists.append(np.abs(d - 3.5))
                err = np.concatenate(errs); dist = np.concatenate(dists)
                buckets = {}
                for lo, hi in zip(edges[:-1], edges[1:]):
                    bm = (dist >= lo) & (dist < hi)
                    buckets[f"{lo}-{hi}"] = {
                        "n": int(bm.sum()), "errors": int((err & bm).sum()),
                        "error_rate": float(err[bm].mean()) if bm.sum() else None}
                out[test][task][lag] = {
                    "n": int(len(err)), "error_rate": float(err.mean()),
                    "share_errors_within_0.3A": float(
                        (dist[err] < 0.3).mean()) if err.any() else None,
                    "median_dist_errors": float(np.median(dist[err])) if err.any() else None,
                    "median_dist_correct": float(np.median(dist[~err])) if (~err).any() else None,
                    "buckets": buckets}
                print("audit3", test, task, lag, "err", round(float(err.mean()), 4),
                      "share<0.3A", out[test][task][lag]["share_errors_within_0.3A"],
                      flush=True)
    return out


if __name__ == "__main__":
    out = {"audit7": audit7(), "audit3": audit3()}
    Path("results_audit37.json").write_text(json.dumps(out, indent=1, default=str))
    print("saved results_audit37.json", flush=True)
