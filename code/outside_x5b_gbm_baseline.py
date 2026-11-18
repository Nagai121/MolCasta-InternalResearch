"""X5-B: same-label GBM baseline for X5.

X5's survival model was evaluated on the CUMULATIVE label
(formed at least once by 1 ns, pos rate 0.1333), while the campaign
label is the INSTANTANEOUS state at t+1 ns (pos rate 0.0659).
X5's AUC 0.9428 is therefore not comparable to trial 38's 0.9293.
This script trains the campaign-style HistGBM on the SAME cumulative
label, same capped train (220k rows), and evaluates on 1mix_A, so
the survival mechanism can be judged apples-to-apples.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/hatch/workspace/rod-survival-exp")
from sklearn.ensemble import HistGradientBoostingClassifier

from rod_eval import evaluate
from x5_survival import load, cap_idx, event_targets, PROTEINS, VAL, LAG10

TEST = sys.argv[1] if len(sys.argv) > 1 else "1mix_A"
t0 = time.time()


def stack(prots, cap):
    Fs, ys = [], []
    for p in prots:
        F, Y, V = load(p)
        idx = cap_idx(len(Y), cap, 0)
        F, Y, V = F[idx], Y[idx], V[idx]
        ev = event_targets(Y, V)
        ys.append(((ev >= 0) & (ev <= LAG10)).astype(np.int8))
        Fs.append(F.astype(np.float32))
        print("loaded", p, len(Y), flush=True)
    return np.concatenate(Fs), np.concatenate(ys)


tr = [p for p in PROTEINS if p != TEST and p not in VAL]
Ftr, ytr = stack(tr, 20000)
print(f"train {len(ytr)} pos {ytr.mean():.4f} ({time.time()-t0:.0f}s)",
      flush=True)
clf = HistGradientBoostingClassifier(
    max_iter=500, learning_rate=0.06, max_leaf_nodes=63,
    min_samples_leaf=40, l2_regularization=1.0, random_state=0,
    early_stopping=False)
clf.fit(Ftr, ytr)
Fte, Yte, Vte = load(TEST)
evte = event_targets(Yte, Vte)
yte = ((evte >= 0) & (evte <= LAG10))
pte = np.concatenate([
    clf.predict_proba(Fte[s:s + 65536])[:, 1]
    for s in range(0, len(Fte), 65536)])
m = evaluate(yte, pte)
print(f"GBM-cumulative TEST {TEST} AUC {m['auc']:.4f}  Brier "
      f"{m['brier']:.4f}  LogLoss {m['logloss']:.4f}  ECE {m['ece']:.4f}",
      flush=True)
out = {"trial": "X5-B", "test_protein": TEST, "lag": 10,
       "label": "cumulative formed-by-1ns",
       "n_train": int(len(ytr)), "n_test": int(len(yte)),
       "test_pos_rate": float(yte.mean()), "test": m,
       "x5_survival_same_label": {"auc": 0.9428, "brier": 0.0612,
                                  "logloss": 0.1993},
       "sec": round(time.time() - t0, 1)}
path = Path("/home/hatch/workspace/rod-survival-exp/outside/results/"
            f"results_x5b_{TEST}.json")
path.write_text(json.dumps(out, indent=1))
print("saved", path, flush=True)
print("X5B_DONE", flush=True)
