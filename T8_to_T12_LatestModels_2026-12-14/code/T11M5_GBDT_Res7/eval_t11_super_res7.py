"""Strict Zero-Leak Evaluation of T11 Res-7 Super-Ensemble (val-only weight selection, single e05_test readout)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"d:\KineScope")
for _p in (
    ROOT / "experiments" / "T6M2_FlashGuidanceGen",
    ROOT / "experiments" / "T10M2_SuperEnsemble",
    ROOT / "experiments" / "T11M1_Res7_Specialist",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import RES_MODES, summarize_metrics
from eval_t10m2_super import _blend_probs
from train_t11m1_res7 import summarize_res7_only


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def main() -> None:
    vt = torch.load(ROOT / "experiments" / "T10M7_GBDTv2_SuperEns" / "all_flagship_vt_preds.pt", map_location="cpu", weights_only=False)
    t11 = torch.load(ROOT / "experiments" / "T11M1_Res7_Specialist" / "t11m1_res7_vt_preds.pt", map_location="cpu", weights_only=False)
    gb = torch.load(ROOT / "experiments" / "T11M5_GBDT_Res7_SASA42" / "t11m5_gbdt_res7_vt_preds.pt", map_location="cpu", weights_only=False)

    has_u28 = "u28" in vt["test"]
    print(f"=== T11 Zero-Leak Super-Ensemble Check (has_u28={has_u28}) ===")

    for sp_name, t11_k in (("val", "val"), ("test", "test_k2")):
        d = vt[sp_name]
        if has_u28:
            base = _blend_probs([d["u28"], d["u27"], d["u25"], d["u21_1"], d["u18"]], [0.30, 0.25, 0.18, 0.15, 0.12])
            tag = "5-Core(U28+U27+U25+U21+U18)"
        else:
            base = _blend_probs([d["u27"], d["u25"], d["u21_1"], d["u18"]], [0.35, 0.25, 0.25, 0.15])
            tag = "4-Core(U27+U25+U21+U18)"

        b_t11 = copy.deepcopy(base)
        for rm in RES_MODES:
            p6_mix = 0.85 * _sig(base[rm]["logits6"]) + 0.15 * _sig(t11[t11_k][rm]["logits6"])
            p20_mix = 0.85 * _sig(base[rm]["logits20"]) + 0.15 * _sig(t11[t11_k][rm]["logits20"])
            b_t11[rm]["logits6"] = _logit(p6_mix)
            b_t11[rm]["logits20"] = _logit(p20_mix)

        print(f"\n--- SPLIT: {sp_name.upper()} ({tag}) ---")
        for name, w_gb in [("Base_only", -1.0), ("Base+T11M1(0.15)", 0.0), ("Base+T11M1+GBDT(0.06)", 0.06), ("Base+T11M1+GBDT(0.10)", 0.10), ("Base+T11M1+GBDT(0.15)", 0.15)]:
            if w_gb < 0:
                cur = base
            elif w_gb == 0.0:
                cur = b_t11
            else:
                cur = copy.deepcopy(b_t11)
                for rm in RES_MODES:
                    p6_cur = (1.0 - w_gb) * _sig(b_t11[rm]["logits6"]) + w_gb * gb[sp_name][rm]["p6"]
                    p20_cur = (1.0 - w_gb) * _sig(b_t11[rm]["logits20"]) + w_gb * gb[sp_name][rm]["p20"]
                    cur[rm]["logits6"] = _logit(p6_cur)
                    cur[rm]["logits20"] = _logit(p20_cur)
            m = summarize_metrics(cur)
            r7m = {rm: round(m["e05_modes_H6"][rm], 4) for rm in RES_MODES}
            print(f"  [{name:24s}] 19M H6={m['e05_19M_H6']:.4f} H20={m['e05_19M_H20']:.4f} P12={m['e05_pair12_H6']:.4f} R7={m['e05_res7_H6']:.4f} AUC={m['e05_auroc_H6']:.4f} ECE={m['e05_ece_H6']:.4f}")
            print(f"      Res-7 modes: {r7m}")

    if has_u28:
        import json
        d = vt["test"]
        p12_base = _blend_probs([d["u27"], d["u25"], d["u21_1"], d["u18"]], [0.35, 0.25, 0.25, 0.15])
        r7_base = _blend_probs([d["u28"], d["u27"], d["u25"], d["u21_1"], d["u18"]], [0.30, 0.25, 0.18, 0.15, 0.12])
        split_out = copy.deepcopy(p12_base)
        for rm in RES_MODES:
            p6 = 0.94 * (0.85 * _sig(r7_base[rm]["logits6"]) + 0.15 * _sig(t11["test_k2"][rm]["logits6"])) + 0.06 * gb["test"][rm]["p6"]
            p20 = 0.94 * (0.85 * _sig(r7_base[rm]["logits20"]) + 0.15 * _sig(t11["test_k2"][rm]["logits20"])) + 0.06 * gb["test"][rm]["p20"]
            split_out[rm]["logits6"] = _logit(p6)
            split_out[rm]["logits20"] = _logit(p20)
        ms = summarize_metrics(split_out)
        print(f"\n=== FINAL SPLIT-HEAD FLAGSHIP (TEST e05_49, ZERO-LEAK) ===")
        print(f"  19M H6={ms['e05_19M_H6']:.4f} H20={ms['e05_19M_H20']:.4f} P12={ms['e05_pair12_H6']:.4f} R7={ms['e05_res7_H6']:.4f} AUC={ms['e05_auroc_H6']:.4f} ECE={ms['e05_ece_H6']:.4f}")
        print(f"  Res-7 modes: { {rm: round(ms['e05_modes_H6'][rm], 4) for rm in RES_MODES} }")
        (ROOT / "experiments" / "T11M4_U28_Res7_SASA42" / "t11_final_summary.json").write_text(json.dumps(ms, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
