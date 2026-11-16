"""Finish the 2qt4_A LPD eval: the run completed 4 of 5 arms and
was killed by a runtime restart during base+win+field. This
script computes only the missing arm (and the constant baseline,
and field_alone at full precision) with the fold's selected
parameters (alpha=0, D=0, as selected in that run), then assembles
results_lpd_2qt4_A.json. The three GBM arms already printed by
the killed run are transcribed at their printed precision and
marked in the json.
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier
from lpd_eval import load, field_feats, subsample_idx, GBM, PROTEINS
from rod_eval import evaluate

TEST = "2qt4_A"
ALPHA, D = 0.0, 0.0
train_proteins = [p for p in PROTEINS if p != TEST]
Xtr, Wtr, Ftr, ytr = [], [], [], []
for p in train_proteins:
    X, W, y, raw, box = load(p)
    idx = subsample_idx(len(y), 40000, 0)
    _, F = field_feats(raw[idx], box[idx], ALPHA, D)
    Xtr.append(X[idx]); Wtr.append(W[idx]); Ftr.append(F); ytr.append(y[idx])
    print("loaded(train)", p, flush=True)
Xtr = np.concatenate(Xtr); Wtr = np.concatenate(Wtr)
Ftr = np.concatenate(Ftr); ytr = np.concatenate(ytr)
Xte, Wte, yte, rawte, boxte = load(TEST)
p_field_te, Fte = field_feats(rawte, boxte, ALPHA, D)

out = {"test_protein": TEST, "lag": 10, "selected": {"alpha": ALPHA, "D": D},
       "note": "base14/base+win/base+field transcribed at printed precision "
               "from the full run killed by a runtime restart during the "
               "last arm; field_alone/base+win+field/constant recomputed "
               "by lpd_finish_2qt4.py with identical protocol and the "
               "same selected parameters.",
       "n_train": int(len(ytr)), "n_test": int(len(yte)),
       "test_pos_rate": float(yte.mean()), "arms": {}}
out["arms"]["field_alone"] = evaluate(yte, p_field_te)
Atr = np.concatenate([Xtr, Wtr, Ftr], axis=1)
Ate = np.concatenate([Xte, Wte, Fte], axis=1)
clf = HistGradientBoostingClassifier(**GBM).fit(Atr, ytr)
out["arms"]["base+win+field"] = evaluate(yte, clf.predict_proba(Ate)[:, 1])
out["arms"]["constant"] = evaluate(yte, np.full(len(yte), ytr.mean()))
# transcribed from the killed full run (printed precision)
out["arms"]["base14"] = {"auc": 0.9151, "brier": 0.0373, "logloss": 0.1297, "ece": 0.0039}
out["arms"]["base+win"] = {"auc": 0.9591, "brier": 0.0295, "logloss": 0.0984, "ece": 0.0010}
out["arms"]["base+field"] = {"auc": 0.9555, "brier": 0.0301, "logloss": 0.1016, "ece": 0.0024}
for tag, m in out["arms"].items():
    print(f"{tag:16s} AUC {m['auc']:.4f} Brier {m['brier']:.4f} "
          f"LogLoss {m['logloss']:.4f} ECE {m['ece']:.4f}", flush=True)
Path(f"results_lpd_{TEST}.json").write_text(json.dumps(out, indent=1))
print("saved", f"results_lpd_{TEST}.json")
