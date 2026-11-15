import sys, time
import numpy as np
sys.path.insert(0, ".")
from features_real import build as build_v1
from features_real2 import build_v2
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss

LAG = 10
TEST_PROTEIN = sys.argv[1] if len(sys.argv) > 1 else "1mix_A"
PROTEINS = ("2qt4_A", "2w0g_A", "3hvv_A", "1mix_A", "5ydn_A", "2qev_A", "2b0a_A", "1j8r_A")

def load(builder, suffix):
    data = {}
    for p in PROTEINS:
        for r in ("R1", "R2", "R3"):
            tid = f"atlas-{p}-analysis-{r}"
            out = builder(tid, LAG)
            data[tid] = (out[0], out[1])
    return data

def split(data):
    Xtr = np.concatenate([v[0] for k, v in data.items() if TEST_PROTEIN not in k])
    ytr = np.concatenate([v[1] for k, v in data.items() if TEST_PROTEIN not in k])
    Xte = np.concatenate([v[0] for k, v in data.items() if TEST_PROTEIN in k])
    yte = np.concatenate([v[1] for k, v in data.items() if TEST_PROTEIN in k])
    return Xtr, ytr, Xte, yte

def ev(model, X, y):
    p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return (f"AUC {roc_auc_score(y, p):.4f}  AUPRC {average_precision_score(y, p):.4f} "
            f"logloss {log_loss(y, p):.4f}  brier {brier_score_loss(y, p):.4f}")

for label, builder in (("v1 (9 feats)", build_v1), ("v2 (37 feats)", build_v2)):
    data = load(builder, label)
    Xtr, ytr, Xte, yte = split(data)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ytr), min(400_000, len(ytr)), replace=False)
    Xs, ys = Xtr[idx], ytr[idx]
    print(f"== {label}: train {len(ytr)} (sub {len(ys)}), test {len(yte)}, test pos {yte.mean():.4f}")
    models = [
        ("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
        ("MLP(32,16)", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=60, early_stopping=True, random_state=0))),
        ("HistGBM", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_depth=None, max_leaf_nodes=63, random_state=0)),
    ]
    for name, m in models:
        t0 = time.time()
        m.fit(Xs, ys)
        print(f"  {name:12s} test: {ev(m, Xte, yte)}   ({time.time()-t0:.0f}s)")
