import sys
import numpy as np
sys.path.insert(0, ".")
from features_real3_fast import build_v3_fast
from rod_eval import evaluate, format_row
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression

def load(p, cap=None):
    Xs, ys = [], []
    for r in ("R1", "R2", "R3"):
        X, y, _ = build_v3_fast(f"atlas-{p}-analysis-{r}", 10)
        Xs.append(X); ys.append(y)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    if cap and len(y) > cap:
        idx = np.random.default_rng(0).choice(len(y), cap, replace=False)
        X, y = X[idx], y[idx]
    return X, y

P7 = ["2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A", "2qev_A", "2b0a_A", "1j8r_A"]
Xtr = np.concatenate([load(p, 60_000)[0] for p in P7])
ytr = np.concatenate([load(p, 60_000)[1] for p in P7])
Xte, yte = load("1mix_A")
print(f"v3 features: {Xtr.shape[1]}, train {len(ytr)}, test {len(yte)}", flush=True)

# Iter 1: v3 + baseline HistGBM (same hyperparams as v2 best)
m1 = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=0)
m1.fit(Xtr, ytr)
p1 = m1.predict_proba(Xte)[:, 1]
print(format_row("iter1 v3 HistGBM base", evaluate(yte, p1)), flush=True)

# Iter 2a: tuned HistGBM
m2 = HistGradientBoostingClassifier(max_iter=1000, learning_rate=0.03, max_leaf_nodes=127,
                                    min_samples_leaf=40, l2_regularization=1.0, random_state=0)
m2.fit(Xtr, ytr)
p2 = m2.predict_proba(Xte)[:, 1]
print(format_row("iter2a v3 HistGBM tuned", evaluate(yte, p2)), flush=True)

# Iter 2b: isotonic calibration on held-out protein 1j8r (train on other 6)
P6 = [p for p in P7 if p != "1j8r_A"]
X6 = np.concatenate([load(p, 60_000)[0] for p in P6])
y6 = np.concatenate([load(p, 60_000)[1] for p in P6])
Xv, yv = load("1j8r_A", 60_000)
mb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=0)
mb.fit(X6, y6)
pv = mb.predict_proba(Xv)[:, 1]
iso = IsotonicRegression(out_of_bounds="clip").fit(pv, yv)
pte_raw = mb.predict_proba(Xte)[:, 1]
print(format_row("iter2b 6-protein base", evaluate(yte, pte_raw)), flush=True)
print(format_row("iter2b + isotonic calib", evaluate(yte, iso.predict(pte_raw))), flush=True)

# Iter 3: ensemble of tuned GBM and MLP (probability average)
mlp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.1,
                                                    max_iter=60, early_stopping=False, random_state=0))
sub = np.random.default_rng(0).choice(len(ytr), 300_000, replace=False)
mlp.fit(Xtr[sub], ytr[sub])
p3 = mlp.predict_proba(Xte)[:, 1]
print(format_row("iter3 MLP alone (300k)", evaluate(yte, p3)), flush=True)
print(format_row("iter3 GBM+MLP ensemble", evaluate(yte, 0.5 * p2 + 0.5 * p3)), flush=True)
np.save("loop1_preds.npy", np.stack([p1, p2, p3]))
print("LOOP1_DONE")
