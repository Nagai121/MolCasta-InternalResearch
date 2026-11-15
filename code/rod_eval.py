"""Standard evaluation for ROD/MolCasta probability predictions.

Metric set: AUC, Brier score, Log Loss, ECE. (Accuracy was dropped
2026-11-15 as uninformative at low positive rates. ECE was dropped
the same day but reinstated by Echizen's instruction for the
phenomenon x horizon expansion, with the definition below.)

ECE definition (fixed for comparability across runs):
  - equal-width bins over [0, 1], n_bins = 15
  - bin index = min(int(p * n_bins), n_bins - 1)
  - ECE = sum_b (n_b / N) * |mean_y_b - mean_p_b|, empty bins skipped
ECE measures average calibration only; it must be read together
with AUC / Brier / Log Loss (a constant predictor scores ECE ~ 0).
"""
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

ECE_BINS = 15

def expected_calibration_error(y, p, n_bins=ECE_BINS):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        sel = idx == b
        n = int(sel.sum())
        if n:
            ece += (n / len(y)) * abs(y[sel].mean() - p[sel].mean())
    return float(ece)

def evaluate(y, p):
    """Return the standard metrics as a dict. AUC is NaN for
    constant predictions (no ranking information)."""
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    return {
        "auc": float(roc_auc_score(y, p)) if len(np.unique(p)) > 1 else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "ece": expected_calibration_error(y, p),
    }

def format_row(tag, m):
    auc = f"{m['auc']:.4f}" if m["auc"] == m["auc"] else "  -   "
    return (f"{tag:28s} AUC {auc}  Brier {m['brier']:.4f}  "
            f"LogLoss {m['logloss']:.4f}  ECE {m['ece']:.4f}")
