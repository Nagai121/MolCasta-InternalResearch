"""Ablation for Experiment A at lag 10, test 1mix_A:
base + w10 block only, base + w50 block only (incl. Ca std)."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier
from rod_eval import evaluate
from window_eval import load, cap, PROTEINS, GBM

li = 3
Xtr, Wtr, ytr = [], [], []
for p in PROTEINS:
    if p == "1mix_A":
        continue
    X, W, y = cap(*load(p, li), 40000)
    Xtr.append(X); Wtr.append(W); ytr.append(y)
Xtr = np.concatenate(Xtr); Wtr = np.concatenate(Wtr); ytr = np.concatenate(ytr)
Xte, Wte, yte = load("1mix_A", li)
out = {}
for tag, sl in (("base+w10", slice(0, 8)), ("base+w50", slice(8, 17))):
    m = HistGradientBoostingClassifier(**GBM).fit(
        np.concatenate([Xtr, Wtr[:, sl]], axis=1), ytr)
    p = m.predict_proba(np.concatenate([Xte, Wte[:, sl]], axis=1))[:, 1]
    out[tag] = evaluate(yte, p)
    print(tag, {k: round(v, 4) for k, v in out[tag].items()}, flush=True)
Path("results_window_ablation.json").write_text(json.dumps(out, indent=1))
print("saved results_window_ablation.json")
