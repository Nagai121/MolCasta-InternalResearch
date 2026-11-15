"""Standard evaluation for ROD/MolCasta probability predictions.

Standard metric set (fixed 2026-11-15 by Echizen): AUC, Brier score,
Log Loss. Accuracy was dropped (uninformative at low positive rates)
and ECE was dropped the same day (binning-dependent, rewards constant
predictors, and its calibration signal is already covered by the two
proper scoring rules). Calibration is checked with calibration
curves when needed, not with a headline metric.
"""
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

def evaluate(y, p):
    """Return the standard 3 metrics as a dict. AUC is NaN for
    constant predictions (no ranking information)."""
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    return {
        "auc": float(roc_auc_score(y, p)) if len(np.unique(p)) > 1 else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
    }

def format_row(tag, m):
    auc = f"{m['auc']:.4f}" if m["auc"] == m["auc"] else "  -   "
    return f"{tag:28s} AUC {auc}  Brier {m['brier']:.4f}  LogLoss {m['logloss']:.4f}"
