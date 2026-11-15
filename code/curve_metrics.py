"""Brier / Log Loss (and AUC) vs data volume, both axes.
Axis 1: number of training proteins (60k samples/protein cap).
Axis 2: number of training samples (7 proteins fixed, stride-2 pool).
Model: HistGBM + v2. Test: 1mix_A, lag 10. Metrics: rod_eval standard."""
import sys
import numpy as np
sys.path.insert(0, ".")
from features_real2_fast import build_v2_fast
from rod_eval import evaluate
from sklearn.ensemble import HistGradientBoostingClassifier

def load(p, stride=5, cap=None):
    Xs, ys = [], []
    for r in ("R1", "R2", "R3"):
        X, y, _ = build_v2_fast(f"atlas-{p}-analysis-{r}", 10, stride=stride)
        Xs.append(X); ys.append(y)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    if cap and len(y) > cap:
        idx = np.random.default_rng(0).choice(len(y), cap, replace=False)
        X, y = X[idx], y[idx]
    return X, y

def fit_eval(Xtr, ytr, Xte, yte, tag):
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=0)
    m.fit(Xtr, ytr)
    r = evaluate(yte, m.predict_proba(Xte)[:, 1])
    print(f"{tag:34s} AUC {r['auc']:.4f}  Brier {r['brier']:.4f}  LogLoss {r['logloss']:.4f}", flush=True)

Xte, yte = load("1mix_A")
order = ["2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A", "2qev_A", "2b0a_A", "1j8r_A",
         "2cg7_A", "1qw2_A", "2j6b_A"]
pools = {}
for k in (1, 3, 7, 10):
    X = np.concatenate([load(p, cap=60_000)[0] for p in order[:k]])
    y = np.concatenate([load(p, cap=60_000)[1] for p in order[:k]])
    fit_eval(X, y, Xte, yte, f"proteins {k} ({len(y)} samples)")

X2 = np.concatenate([load(p, stride=2)[0] for p in order[:7]])
y2 = np.concatenate([load(p, stride=2)[1] for p in order[:7]])
for cap in (105_000, 420_000, len(y2)):
    idx = np.random.default_rng(0).choice(len(y2), cap, replace=False)
    fit_eval(X2[idx], y2[idx], Xte, yte, f"samples {cap} (7 proteins)")
print("CURVE_METRICS_DONE")
