import sys
import numpy as np
sys.path.insert(0, ".")
from features_real import build
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss

LAG = int(sys.argv[1]); TEST_PROTEIN = sys.argv[2]
PROTEINS = ("2qt4_A", "2w0g_A", "3hvv_A", "1mix_A")
data = {}
for p in PROTEINS:
    for r in ("R1", "R2", "R3"):
        tid = f"atlas-{p}-analysis-{r}"
        X, y = build(tid, LAG)
        data[tid] = (X, y)
        print(f"{tid}: {len(y)} samples, pos {y.mean():.4f}")
Xtr = np.concatenate([v[0] for k, v in data.items() if TEST_PROTEIN not in k])
ytr = np.concatenate([v[1] for k, v in data.items() if TEST_PROTEIN not in k])
Xte = np.concatenate([v[0] for k, v in data.items() if TEST_PROTEIN in k])
yte = np.concatenate([v[1] for k, v in data.items() if TEST_PROTEIN in k])
print(f"lag {LAG} (frames, 0.1 ns each) test={TEST_PROTEIN}: train {len(ytr)} pos {ytr.mean():.4f} | test {len(yte)} pos {yte.mean():.4f}")
rng = np.random.default_rng(0)
idx = rng.choice(len(ytr), min(300_000, len(ytr)), replace=False)
Xtr_s, ytr_s = Xtr[idx], ytr[idx]
def ev(model, X, y, label):
    p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    print(f"  {label}: AUC {roc_auc_score(y, p):.4f}  AUPRC {average_precision_score(y, p):.4f} (base {y.mean():.4f})  logloss {log_loss(y, p):.4f}  brier {brier_score_loss(y, p):.4f}")
base = np.full(len(yte), ytr.mean())
print(f"  base rate: logloss {log_loss(yte, np.clip(base,1e-6,1-1e-6)):.4f}")
for name, m, cols in (
    ("logreg distance-only", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), [0]),
    ("logreg all features", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), None),
    ("MLP all features", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=60, early_stopping=True, random_state=0)), None),
):
    Xs = Xtr_s[:, cols] if cols else Xtr_s
    Xt = Xte[:, cols] if cols else Xte
    m.fit(Xs, ytr_s)
    print(name); ev(m, Xt, yte, "test"); ev(m, Xs, ytr_s, "train")
