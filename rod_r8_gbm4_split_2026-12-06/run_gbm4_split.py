"""GBM training-protein-count split for the ROD R8 comparison.

Question (agreed 2026-11-19 in the GPT discussion, criteria fixed here
before running, 2026-12-06): of the AUC gap between campaign GBM
trial 38 (13 training proteins, AUC 0.9293 on 1mix_A) and R8 T3
(4 training proteins 1bgf/1ifg/1j8r/2b0a, AUC 0.9029 on the same
591,546 rows), how much is training-data quantity/variety and how
much is mechanism/features?

Conditions (same config as trial 38: base+rich 118 cols, cap per
protein, seed 0, HistGB max_iter 1500 lr 0.02 leaves 127 min_leaf 60):
  A gbm4:            train on R8's 4 proteins, cap 120000 each (480k rows)
  B gbm13rowmatched: train on all 13 proteins, cap 36923 each (~480k rows)

Reading fixed in advance (gap G = 0.9293 - 0.9029 = 0.0264):
  share = (0.9293 - AUC_A) / G
  share >= 0.70 (AUC_A <= 0.9108): mostly data quantity/variety
  share <= 0.30 (AUC_A >= 0.9214): mostly mechanism/features
  otherwise: mixed, report the share
  AUC_B - AUC_A >= +0.005: protein variety matters beyond row count
  |AUC_B - AUC_A| <= 0.003: row count is the main driver
  AUC_B - AUC_A <= -0.003: per-protein depth matters more
Brier/LogLoss/ECE reported alongside; disagreement with AUC stated.

Construction copied from train_save_trial38.py (same cap_idx, feats,
protein order, seed). Only the protein list / cap and output names
change. Test rows: 1mix_A, identical to the R8 comparison.
"""
import gc, json, os, sys, time
from pathlib import Path
import numpy as np

EXP = Path("/home/hatch/workspace/rod-survival-exp")
sys.path.insert(0, str(EXP))
import campaign095 as C
from rod_eval import evaluate
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

OUT = Path("/home/hatch/workspace/gpt-model-check/gbm4_split")
TEST = "1mix_A"
R8_PROTEINS = ["1bgf_A", "1ifg_A", "1j8r_A", "2b0a_A"]
ALL_TRAIN = [p for p in C.PROTEINS if p != TEST]

PILOT = os.environ.get("GBM4_PILOT") == "1"
CAP_A = 5000 if PILOT else 120000
CAP_B = 1538 if PILOT else 36923  # 480000/13 = 36923.07
MAX_ITER = 30 if PILOT else 1500

CONDITIONS = {
    "gbm4": (R8_PROTEINS, CAP_A),
    "gbm13rowmatched": (ALL_TRAIN, CAP_B),
}

best = json.loads((EXP / "campaign095_best.json").read_text())
cfg = best["cfg"]
assert cfg["kind"] == "base+rich" and cfg["seed"] == 0, cfg

# test set once
Xte = np.load(EXP / f"camp_X_{TEST}.npy"); Rte = np.load(EXP / f"camp_R_{TEST}.npy")
yte = np.load(EXP / f"camp_y_{TEST}.npy")
Fte = C.feats(Xte, Rte, cfg["kind"])
del Xte, Rte; gc.collect()
print(f"test rows: {Fte.shape}, positives: {int(yte.sum())}", flush=True)

for name, (proteins, cap) in CONDITIONS.items():
    t0 = time.monotonic()
    result_path = OUT / f"{name}_result.json"
    pred_path = OUT / f"{name}_pred_1mix_A.npy"
    assert name in result_path.name and name in pred_path.name
    Xtr, ytr = [], []
    for p in proteins:
        X = np.load(EXP / f"camp_X_{p}.npy"); R = np.load(EXP / f"camp_R_{p}.npy")
        y = np.load(EXP / f"camp_y_{p}.npy")
        idx = C.cap_idx(len(y), cap, cfg["seed"])
        Xtr.append(C.feats(X, R, cfg["kind"])[idx]); ytr.append(y[idx])
        del X, R, y; gc.collect()
        print(f"[{name}] capped {p}", flush=True)
    Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr)
    print(f"[{name}] train rows: {Xtr.shape}, positives: {int(ytr.sum())}", flush=True)

    clf = HistGradientBoostingClassifier(
        max_iter=MAX_ITER, learning_rate=cfg["lr"],
        max_leaf_nodes=cfg["leaves"], min_samples_leaf=cfg["min_leaf"],
        l2_regularization=cfg["l2"], random_state=cfg["seed"]).fit(Xtr, ytr)
    print(f"[{name}] trained in {time.monotonic()-t0:.0f}s, n_iter={clf.n_iter_}", flush=True)
    del Xtr, ytr; gc.collect()

    pred = clf.predict_proba(Fte)[:, 1]
    m = evaluate(yte, pred)
    print(f"[{name}] 1mix_A metrics: {m}", flush=True)

    result = {
        "experiment": name,
        "pilot": PILOT,
        "question": "training-protein-count split of GBM38 vs R8 T3 AUC gap",
        "training_proteins": proteins,
        "cap_per_protein": cap,
        "config": {**cfg, "max_iter": MAX_ITER},
        "test_protein": TEST,
        "test_rows": int(len(yte)),
        "test_positives": int(yte.sum()),
        "metrics_1mix_A": m,
        "reference": {
            "GBM_trial38_13proteins": {"auc": 0.9293429187938976, "brier": 0.0441, "logloss": 0.1454},
            "R8_T3_4proteins_endtoend": {"auc": 0.9028791880935766, "brier": 0.04794402514156073, "logloss": 0.16350866650837395},
        },
        "sklearn_version": sklearn.__version__,
        "seconds": round(time.monotonic() - t0, 1),
    }
    # strict JSON: reject NaN/Infinity
    text = json.dumps(result, indent=2, allow_nan=False)
    json.loads(text)
    result_path.write_text(text)
    np.save(pred_path, pred)
    print(f"[{name}] saved {result_path} and {pred_path}", flush=True)
    del clf, pred; gc.collect()

print("ALL DONE", flush=True)
