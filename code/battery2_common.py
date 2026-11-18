"""Shared loader / evaluation helpers for the DESIGN5 battery round 2.

Same task as battery round 1: HB formation, lag 10, tests 1mix_A and
2qt4_A, HistGBM settings from window_eval.py. Training rows are capped
at CAP_TRAIN per protein (seed 0, same rng as window_eval.cap) so that
base arms are comparable across the round-2 trials; each trial script
recomputes base14 / base+win on its own identical samples and reports
recovery against those.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier

from rod_eval import evaluate
from window_eval import PROTEINS, GBM, LAG_IDX

LI = LAG_IDX[10]
REG = dict(max_iter=250, learning_rate=0.08, max_leaf_nodes=63, random_state=0)
CAP_TRAIN = 30000  # rows per training protein (memory cap, cf. battery_eval)


def load(protein):
    """Full (uncapped) rows for one protein: X(14), R(104), W(17), y."""
    Xs, Rs, Ws, ys = [], [], [], []
    for r in (1, 2, 3):
        z = np.load(f"win_hb_atlas-{protein}-analysis-R{r}.npz")
        q = np.load(f"rich_hb_atlas-{protein}-analysis-R{r}.npz")
        m = (~z["state"]) & z["valid"][:, LI]
        Xs.append(z["X"][m])
        Rs.append(q["R"][m])
        Ws.append(z["W"][m])
        ys.append(z["Y"][:, LI][m])
    return (np.concatenate(Xs), np.concatenate(Rs),
            np.concatenate(Ws), np.concatenate(ys))


def cap(arrays, y, nmax=CAP_TRAIN, seed=0):
    if len(y) <= nmax:
        return arrays, y
    idx = np.random.default_rng(seed).choice(len(y), nmax, replace=False)
    return [a[idx] for a in arrays], y[idx]


def train_test(test):
    """Capped training arrays (13 proteins) and full test arrays.

    Returns (Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte, train_prots,
    train_counts) where train_counts is the per-protein capped row
    count in concatenation order.
    """
    Xtr, Rtr, Wtr, ytr = [], [], [], []
    train_prots, train_counts = [], []
    for p in PROTEINS:
        if p == test:
            continue
        X, R, W, y = load(p)
        (Xc, Rc, Wc), yc = cap([X, R, W], y)
        train_prots.append(p)
        train_counts.append(len(yc))
        Xtr.append(Xc)
        Rtr.append(Rc)
        Wtr.append(Wc)
        ytr.append(yc)
        del X, R, W, y
        gc.collect()
    Xte, Rte, Wte, yte = load(test)
    return (np.concatenate(Xtr), np.concatenate(Rtr), np.concatenate(Wtr),
            np.concatenate(ytr), Xte, Rte, Wte, yte,
            train_prots, train_counts)


def fit_eval(Atr, Ate, ytr, yte):
    m = HistGradientBoostingClassifier(**GBM).fit(Atr, ytr)
    res = evaluate(yte, m.predict_proba(Ate)[:, 1])
    del m
    gc.collect()
    return res


def base_arms(Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte):
    """base14 / rich / base+win on the identical samples."""
    out = {}
    out["base14"] = fit_eval(Xtr, Xte, ytr, yte)
    out["rich"] = fit_eval(np.concatenate([Xtr, Rtr], 1),
                           np.concatenate([Xte, Rte], 1), ytr, yte)
    out["base+win"] = fit_eval(np.concatenate([Xtr, Wtr], 1),
                               np.concatenate([Xte, Wte], 1), ytr, yte)
    return out


def add_recovery(res):
    gw = res["base+win"]["auc"] - res["base14"]["auc"]
    for tag in res:
        res[tag]["auc_gain_recovered"] = float(
            (res[tag]["auc"] - res["base14"]["auc"]) / gw)
    return res


def save_partial(path, out):
    Path(path).write_text(json.dumps(out, indent=1))
    print(f"saved {path}", flush=True)


def load_partial(path):
    """Resume helper: return already-finished per-test results ({} if none).

    The VM reboots roughly every ~2 h, so each trial saves after every
    test protein and skips finished ones on restart.
    """
    p = Path(path)
    if not p.exists():
        return {}
    try:
        out = json.loads(p.read_text())
        return {k: v for k, v in out.items() if k in ("1mix_A", "2qt4_A")}
    except Exception:
        return {}
