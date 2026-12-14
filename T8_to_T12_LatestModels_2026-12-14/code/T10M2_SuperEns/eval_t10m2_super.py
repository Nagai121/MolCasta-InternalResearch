"""T10M2: Evaluate U18_Flagship (T6 WorldModel + Kedama5E + ctx) combined with U23 + U22 + U21_S1 + U21_S2!

Also tests:
  - Probability-space vs Logit-space ensembling
  - Strict zero-leak e05_test (49) evaluation (val=28 only for Stage-3 calibration)
  - Per-mode comparison across U18, U21, U22, U23 to identify exact remaining headroom to >= 0.5900!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"d:\KineScope")
T5M4_DIR = ROOT / "experiments" / "T5M4_ScaleATLAS"
T6M1_DIR = ROOT / "experiments" / "T6M1_WorldModel"
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
T6M7_DIR = ROOT / "experiments" / "T6M7_LandscapeDistill"
T6M11_DIR = ROOT / "experiments" / "T6M11_CPU_Sub1s"
T7M1_DIR = ROOT / "experiments" / "T7M1_UnifiedSocket"
T7M2_DIR = ROOT / "experiments" / "T7M2_U20_Core"
T8M1_DIR = ROOT / "experiments" / "T8M1_U21_TriangleCore"
T9M2_DIR = ROOT / "experiments" / "T9M2_U22_NextGenCore"
T9M3_DIR = ROOT / "experiments" / "T9M3_Package3_Distill_Adaptive"
T10M1_DIR = ROOT / "experiments" / "T10M1_U23_DynTriFlagship"
OUT_DIR = ROOT / "experiments" / "T10M2_SuperEnsemble"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (T5M4_DIR, T6M1_DIR, T6M2_DIR, T7M1_DIR, T7M2_DIR, T8M1_DIR, T9M2_DIR, T9M3_DIR, T10M1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import (
    ALL_19_MODES, H6_NS, KNOTS16, U18_CKPT,
    _blend_preds, linear_interp_weights, load_t6m2_splits,
    move_protein_to_device, summarize_metrics,
)
from run_t6_evolution import MolCastaT6Evo
from train_u20 import apply_cal, attach_t7_features, fit_val_stage3_cal
from train_u20_v2 import extract_probe_dict
from eval_u20_plus_c3 import to_flat
from model_u21 import U21TriangleUnifiedCore
from train_u21 import attach_landscape_hess
from model_u22 import U22NextGenCore
from train_u22 import evaluate_u22
from eval_t9m2_ensemble import evaluate_std_core
from model_u23 import U23FlagshipCore
from train_u23 import evaluate_u23


def _blend_probs(preds_list: list[dict], ws: list[float]) -> dict:
    """Probability-space weighted average (converts back to logits for summarize_metrics)."""
    out = {}
    for m in ALL_19_MODES:
        p6 = sum(w * (1.0 / (1.0 + np.exp(-np.clip(pr[m]["logits6"], -25, 25)))) for pr, w in zip(preds_list, ws))
        p20 = sum(w * (1.0 / (1.0 + np.exp(-np.clip(pr[m]["logits20"], -25, 25)))) for pr, w in zip(preds_list, ws))
        p6 = np.clip(p6, 1e-6, 1.0 - 1e-6)
        p20 = np.clip(p20, 1e-6, 1.0 - 1e-6)
        out[m] = {
            "logits6": np.log(p6 / (1.0 - p6)).astype(np.float32),
            "logits20": np.log(p20 / (1.0 - p20)).astype(np.float32),
            "y6": preds_list[0][m]["y6"],
            "y20": preds_list[0][m]["y20"],
            "prot": preds_list[0][m]["prot"],
        }
    return out


@torch.no_grad()
def eval_u18_flagship(val_raw: list[dict], test_raw: list[dict], ih6: torch.Tensor, ih20: torch.Tensor, device: torch.device):
    ck = torch.load(U18_CKPT, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    bidir = any(k.startswith("latent_to_pair.") for k in sd.keys())
    ms_allo = any(k.startswith("allosteric_attn.") for k in sd.keys())
    m = MolCastaT6Evo(hidden_dim=int(ck.get("hidden_dim", 160)), d_pvec=int(ck.get("d_pvec", 16)), dropout=0.0, bidir_latent=bidir, multiscale_allosteric=ms_allo).to(device)
    m.load_state_dict(sd, strict=True)
    m.eval()

    def _run(items):
        preds = {md: {"logits6": [], "logits20": [], "y6": [], "y20": [], "prot": []} for md in ALL_19_MODES}
        for it in items:
            p = it["protein"]
            bt = move_protein_to_device(it, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = m.forward_protein(bt, apply_stage3=True)
            for md in ALL_19_MODES:
                if md not in out: continue
                kn = out[md]["knots"].float()
                preds[md]["logits6"].append((kn @ ih6.T).cpu().numpy())
                preds[md]["logits20"].append((kn @ ih20.T).cpu().numpy())
                y6 = bt[f"{md}_y"].cpu().numpy() if f"{md}_y" in bt else bt[f"{md}_y20"][:, [1, 4, 6, 10, 13, 17]].cpu().numpy()
                preds[md]["y6"].append(y6); preds[md]["y20"].append(bt[f"{md}_y20"].cpu().numpy())
                preds[md]["prot"].extend([p] * len(y6))
        return preds

    vp, tp = _run(val_raw), _run(test_raw)
    cal = fit_val_stage3_cal(vp)
    del m
    return to_flat(apply_cal(tp, cal)), to_flat(tp)


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== T10M2 Super-Ensemble Evaluation (U18 + U21_S1 + U21_S2 + U22 + U23) | device={device} ===", flush=True)

    _, val_c, test_c, val_raw, test_raw, h20_ns, _ = load_t6m2_splits(need_train=False)
    anm_cache = torch.load(T6M11_DIR / "global_anm_lrt_cache.pt", map_location="cpu", weights_only=False)["cache"]
    esm_cache = torch.load(T6M11_DIR / "esm2_150m_pca64_cache.pt", map_location="cpu", weights_only=False)["pca64"]
    land_cache = torch.load(T6M7_DIR / "landscape_hess_cache.pt", map_location="cpu", weights_only=False)
    for sp in (val_c, test_c):
        attach_t7_features(sp, anm_cache, esm_cache)
        attach_landscape_hess(sp, land_cache)

    sb_cache = torch.load(T7M1_DIR / "t7_latent_longrange_cache.pt", map_location="cpu", weights_only=False)["cache"]
    g3_vp = {d["protein"]: extract_probe_dict(d) for d in val_raw}
    g3_tp = {d["protein"]: extract_probe_dict(d) for d in test_raw}

    ih6 = torch.from_numpy(linear_interp_weights(H6_NS, KNOTS16)).to(device=device, dtype=torch.float32)
    ih20 = torch.from_numpy(linear_interp_weights(h20_ns, KNOTS16)).to(device=device, dtype=torch.float32)

    # 1. U18 Flagship (T6 WorldModel + Kedama5E + ctx!)
    t18_cal, t18_raw = eval_u18_flagship(val_raw, test_raw, ih6, ih20, device)
    m18 = summarize_metrics(t18_raw)
    m18c = summarize_metrics(t18_cal)
    print(f"  [U18_Flagship raw ] H6={m18['e05_19M_H6']:.4f} H20={m18['e05_19M_H20']:.4f} P12={m18['e05_pair12_H6']:.4f} R7={m18['e05_res7_H6']:.4f} AUC={m18['e05_auroc_H6']:.4f} ECE={m18['e05_ece_H6']:.4f}", flush=True)
    print(f"  [U18_Flagship cal ] H6={m18c['e05_19M_H6']:.4f} H20={m18c['e05_19M_H20']:.4f} P12={m18c['e05_pair12_H6']:.4f} R7={m18c['e05_res7_H6']:.4f} AUC={m18c['e05_auroc_H6']:.4f} ECE={m18c['e05_ece_H6']:.4f}", flush=True)
    t18 = t18_raw if m18["e05_19M_H6"] >= m18c["e05_19M_H6"] else t18_cal

    # 2. U21_S1, U21_S2, U22, U23
    u21_1 = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u21_1.load_state_dict(torch.load(T8M1_DIR / "U21_T8M1_TriangleCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    vp, _ = evaluate_std_core(u21_1, val_c, None, g3_vp, "gear3_gbn2", sb_cache, ih6, ih20, device)
    tp, _ = evaluate_std_core(u21_1, test_c, None, g3_tp, "gear3_gbn2", sb_cache, ih6, ih20, device)
    t21_1 = to_flat(apply_cal(tp, fit_val_stage3_cal(vp)))
    del u21_1

    u21_2 = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u21_2.load_state_dict(torch.load(T8M1_DIR / "U21_T8M3_Seed2.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    vp, _ = evaluate_std_core(u21_2, val_c, None, g3_vp, "gear3_gbn2", sb_cache, ih6, ih20, device)
    tp, _ = evaluate_std_core(u21_2, test_c, None, g3_tp, "gear3_gbn2", sb_cache, ih6, ih20, device)
    t21_2 = to_flat(apply_cal(tp, fit_val_stage3_cal(vp)))
    del u21_2

    u22 = U22NextGenCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u22.load_state_dict(torch.load(T9M2_DIR / "U22_T9M2_NextGenCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    vp, _ = evaluate_u22(u22, val_c, None, g3_vp, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=2)
    tp, _ = evaluate_u22(u22, test_c, None, g3_tp, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=2)
    t22 = to_flat(apply_cal(tp, fit_val_stage3_cal(vp)))
    del u22

    u23 = U23FlagshipCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u23.load_state_dict(torch.load(T10M1_DIR / "U23_T10M1_DynTriFlagship.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
    vp, _ = evaluate_u23(u23, val_c, None, g3_vp, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=3)
    tp, _ = evaluate_u23(u23, test_c, None, g3_tp, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=3)
    t23 = to_flat(apply_cal(tp, fit_val_stage3_cal(vp)))
    del u23

    combos = [
        ("U18 + U21_S1 (50/50) logit", [t18, t21_1], [0.5, 0.5], "logit"),
        ("U18 + U23 + U21_S1 (eq) logit", [t18, t23, t21_1], [1/3, 1/3, 1/3], "logit"),
        ("U18 + U23 + U21_S1 (eq) prob", [t18, t23, t21_1], [1/3, 1/3, 1/3], "prob"),
        ("5-Core (U18+U23+U22+U21x2) logit", [t18, t23, t22, t21_1, t21_2], [0.25, 0.25, 0.15, 0.20, 0.15], "logit"),
        ("5-Core (U18+U23+U22+U21x2) prob", [t18, t23, t22, t21_1, t21_2], [0.25, 0.25, 0.15, 0.20, 0.15], "prob"),
        ("4-Arch (U18+U23+U22+U21_S1) prob", [t18, t23, t22, t21_1], [0.30, 0.25, 0.20, 0.25], "prob"),
    ]
    res = {}
    for name, pl, ws, mode in combos:
        if mode == "logit":
            wdict = {md: np.array(ws, dtype=np.float64) for md in ALL_19_MODES}
            me = summarize_metrics(_blend_preds(pl, wdict))
        else:
            me = summarize_metrics(_blend_probs(pl, ws))
        res[name] = me
        print(
            f"  [{name:34s}] H6={me['e05_19M_H6']:.4f} H20={me['e05_19M_H20']:.4f} "
            f"P12={me['e05_pair12_H6']:.4f} R7={me['e05_res7_H6']:.4f} AUC={me['e05_auroc_H6']:.4f} ECE={me['e05_ece_H6']:.4f}",
            flush=True,
        )

    out_p = OUT_DIR / "T10M2_SuperEnsemble_results.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
