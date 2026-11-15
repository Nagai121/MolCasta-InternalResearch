"""Learning-curve + reference runs with HistGBM on v2 features.
Usage: curve.py <comma-separated train proteins> <test protein>
Per-protein sample cap keeps the protein axis clean."""
import sys
import numpy as np
sys.path.insert(0, ".")
from features_real2_fast import build_v2_fast
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

def load_protein(p, cap=None, seed=0):
    Xs, ys = [], []
    for r in ("R1", "R2", "R3"):
        X, y, _ = build_v2_fast(f"atlas-{p}-analysis-{r}", 10)
        Xs.append(X); ys.append(y)
    X, y = np.concatenate(Xs), np.concatenate(ys)
    if cap and len(y) > cap:
        idx = np.random.default_rng(seed).choice(len(y), cap, replace=False)
        X, y = X[idx], y[idx]
    return X, y

def run(train_proteins, test_protein, cap=60_000):
    Xtr = np.concatenate([load_protein(p, cap)[0] for p in train_proteins])
    ytr = np.concatenate([load_protein(p, cap)[1] for p in train_proteins])
    Xte, yte = load_protein(test_protein)
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=0)
    m.fit(Xtr, ytr)
    p = np.clip(m.predict_proba(Xte)[:, 1], 1e-6, 1 - 1e-6)
    print(f"train {len(train_proteins)} proteins ({len(ytr)} samples) -> test {test_protein}: "
          f"AUC {roc_auc_score(yte, p):.4f}  AUPRC {average_precision_score(yte, p):.4f}  logloss {log_loss(yte, p):.4f}", flush=True)
    return roc_auc_score(yte, p)

if __name__ == "__main__":
    order = ["2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A", "2qev_A", "2b0a_A", "1j8r_A"]
    for k in (1, 3, 7):
        run(order[:k], "1mix_A")
    # within-protein reference: train on 1mix R1+R2, test on R3
    X12 = np.concatenate([build_v2_fast("atlas-1mix_A-analysis-R1", 10)[0],
                          build_v2_fast("atlas-1mix_A-analysis-R2", 10)[0]])
    y12 = np.concatenate([build_v2_fast("atlas-1mix_A-analysis-R1", 10)[1],
                          build_v2_fast("atlas-1mix_A-analysis-R2", 10)[1]])
    X3, y3, _ = build_v2_fast("atlas-1mix_A-analysis-R3", 10)
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=0)
    m.fit(X12, y12)
    p = np.clip(m.predict_proba(X3)[:, 1], 1e-6, 1 - 1e-6)
    print(f"within-protein (1mix R1+R2 -> R3): AUC {roc_auc_score(y3, p):.4f}  "
          f"AUPRC {average_precision_score(y3, p):.4f}  logloss {log_loss(y3, p):.4f}", flush=True)
