"""Evaluate clean zero-overfit U27 + U25 + U21_1 + U18 + GBDT_v2 ensembles on val (28) and e05_test (49)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, r"d:\KineScope\experiments\T6M2_FlashGuidanceGen")
sys.path.insert(0, r"d:\KineScope\experiments\T10M2_SuperEnsemble")
sys.path.insert(0, r"d:\KineScope\experiments\T10M4_ESM650M_U25")
from train_t6m2_pattern import summarize_metrics
from eval_t10m2_super import _blend_probs
from train_u25 import _blend_p12_gbdt

vt = torch.load(r"d:\KineScope\experiments\T10M7_GBDTv2_SuperEns\all_flagship_vt_preds.pt", map_location="cpu", weights_only=False)
va, te = vt["val"], vt["test"]

specs = [
    ("U27+U25+U21_1 (eq)", ["u27", "u25", "u21_1"], [1/3, 1/3, 1/3], 0.0),
    ("U27+U25+U21_1 (eq) + GBDT_P12(0.10)", ["u27", "u25", "u21_1"], [1/3, 1/3, 1/3], 0.10),
    ("U27+U25+U21_1 (eq) + GBDT_P12(0.15)", ["u27", "u25", "u21_1"], [1/3, 1/3, 1/3], 0.15),
    ("U27+U25+U21_1+U18 (eq)", ["u27", "u25", "u21_1", "u18"], [0.25, 0.25, 0.25, 0.25], 0.0),
    ("U27+U25+U21_1+U18 (eq) + GBDT_P12(0.12)", ["u27", "u25", "u21_1", "u18"], [0.25, 0.25, 0.25, 0.25], 0.12),
    ("U27(0.35)+U25(0.25)+U21_1(0.25)+U18(0.15)", ["u27", "u25", "u21_1", "u18"], [0.35, 0.25, 0.25, 0.15], 0.0),
    ("U27(0.35)+U25(0.25)+U21_1(0.25)+U18(0.15)+GBDT(0.12)", ["u27", "u25", "u21_1", "u18"], [0.35, 0.25, 0.25, 0.15], 0.12),
    ("U27+U25+U21_1+U21_2+U18 (eq)+GBDT(0.12)", ["u27", "u25", "u21_1", "u21_2", "u18"], [0.2, 0.2, 0.2, 0.2, 0.2], 0.12),
]

out = {}
for name, keys, ws, wg in specs:
    pv = _blend_probs([va[k] for k in keys], ws)
    pt = _blend_probs([te[k] for k in keys], ws)
    if wg > 0:
        pv = _blend_p12_gbdt(pv, va["gbdt_v2"], wg)
        pt = _blend_p12_gbdt(pt, te["gbdt_v2"], wg)
    mv, mt = summarize_metrics(pv), summarize_metrics(pt)
    out[name] = {"val": mv, "test": mt}
    print(
        f"{name:54s} | VAL={mv['e05_19M_H6']:.4f} | "
        f"TEST H6={mt['e05_19M_H6']:.4f} H20={mt['e05_19M_H20']:.4f} "
        f"P12={mt['e05_pair12_H6']:.4f} R7={mt['e05_res7_H6']:.4f} AUC={mt['e05_auroc_H6']:.4f} ECE={mt['e05_ece_H6']:.4f}",
        flush=True,
    )

Path(r"d:\KineScope\experiments\T10M8_U27_Wide192_FullWM\T10M8_SuperEns_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
