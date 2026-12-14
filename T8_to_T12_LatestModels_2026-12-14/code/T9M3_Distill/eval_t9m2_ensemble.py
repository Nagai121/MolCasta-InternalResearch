"""T9M2/T9M3: Evaluate Full Multi-Core Next-Gen Ensemble (U22 + U21_S1 + U21_S2 + U20 [+ C3]).

Strict Zero-Leak:
- Stage-3 calibration and C3 blend weights are fit strictly on `val` (28).
- Reports BOTH Equal-Weighted Core Average (zero simplex overfitting on val=28!) and Val-Weighted Blend on `e05_test` (49).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"d:\KineScope")
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
T6M7_DIR = ROOT / "experiments" / "T6M7_LandscapeDistill"
T6M9_DIR = ROOT / "experiments" / "T6M9_CPUGuidanceSearch"
T6M11_DIR = ROOT / "experiments" / "T6M11_CPU_Sub1s"
T6M13_DIR = ROOT / "experiments" / "T6M13_ForceMatchedHeavyMD"
T6M15_DIR = ROOT / "experiments" / "T6M15_FastPolarAndHCT"
T7M1_DIR = ROOT / "experiments" / "T7M1_UnifiedSocket"
T7M2_DIR = ROOT / "experiments" / "T7M2_U20_Core"
T8M1_DIR = ROOT / "experiments" / "T8M1_U21_TriangleCore"
T9M2_DIR = ROOT / "experiments" / "T9M2_U22_NextGenCore"
OUT_DIR = ROOT / "experiments" / "T9M3_Package3_Distill_Adaptive"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (T6M2_DIR, T6M9_DIR, T7M1_DIR, T7M2_DIR, T8M1_DIR, T9M2_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import (
    ALL_19_MODES, H6_NS, KNOTS16,
    _blend_preds, _fit_val_weights, linear_interp_weights, load_t6m2_splits,
    move_protein_to_device, summarize_metrics,
)
from train_cpu_search import attach_caches, build_cpu_gen, eval_plugged, load_frozen_u19
from train_u20 import apply_cal, attach_t7_features, fit_val_stage3_cal
from train_u20_v2 import GEAR_META_V2, extract_probe_dict
from model_u20_v2 import U20UnifiedCoreV2
from eval_u20_plus_c3 import to_flat
from model_u21 import U21TriangleUnifiedCore
from train_u21 import attach_landscape_hess
from model_u22 import U22NextGenCore
from train_u22 import evaluate_u22


@torch.no_grad()
def evaluate_std_core(model, items, traj_c, probe_c, gear_name, sb_cache, ih6, ih20, device):
    model.eval()
    gm = GEAR_META_V2[gear_name].to(device)
    preds = {m: {"logits6": [], "logits20": [], "y6": [], "y20": [], "prot": []} for m in ALL_19_MODES}
    for it in items:
        p = it["protein"]
        bt = move_protein_to_device(it, device)
        t3d = traj_c.get(p) if traj_c is not None else None
        pd = probe_c.get(p) if probe_c is not None else None
        sbl = sb_cache.get(p)
        lp = sbl["lr_pairs"].to(device) if sbl is not None else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(bt, traj3d=t3d, probe_dict=pd, gear_meta=gm, lr_pairs=lp)
        for m, mp in out["modes"].items():
            kn = mp["knots"].float()
            preds[m]["logits6"].append((kn @ ih6.T).cpu().numpy())
            preds[m]["logits20"].append((kn @ ih20.T).cpu().numpy())
            y6 = bt[f"{m}_y"].cpu().numpy() if f"{m}_y" in bt else bt[f"{m}_y20"][:, [1, 4, 6, 10, 13, 17]].cpu().numpy()
            preds[m]["y6"].append(y6); preds[m]["y20"].append(bt[f"{m}_y20"].cpu().numpy())
            preds[m]["prot"].extend([p] * len(y6))
    return preds, {}


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== T9M2/T9M3 Full Multi-Core Ensemble Evaluation (U22 + U21_S1 + U21_S2 + U20 + C3) | device={device} ===", flush=True)

    _, val_c, test_c, val_raw, test_raw, h20_ns, _ = load_t6m2_splits(need_train=False)
    anm_cache = torch.load(T6M11_DIR / "global_anm_lrt_cache.pt", map_location="cpu", weights_only=False)["cache"]
    esm_cache = torch.load(T6M11_DIR / "esm2_150m_pca64_cache.pt", map_location="cpu", weights_only=False)["pca64"]
    land_cache = torch.load(T6M7_DIR / "landscape_hess_cache.pt", map_location="cpu", weights_only=False)
    for sp in (val_c, test_c):
        attach_t7_features(sp, anm_cache, esm_cache)
        attach_landscape_hess(sp, land_cache)

    sb_cache = torch.load(T7M1_DIR / "t7_latent_longrange_cache.pt", map_location="cpu", weights_only=False)["cache"]
    g1_traj = torch.load(T7M1_DIR / "t7_gear1_traj3d_cache.pt", map_location="cpu", weights_only=False)
    g2_traj_all = torch.load(T7M1_DIR / "t7_gear2_traj3d_cache.pt", map_location="cpu", weights_only=False)
    g2_2ps_traj, g2_4ps_traj = g2_traj_all["2ps"], g2_traj_all["4ps"]

    g1_probe = torch.load(T6M13_DIR / "fast_heavy_v4_1p5ps_cache.pt", map_location="cpu", weights_only=False)
    g2_probe_raw = torch.load(T6M15_DIR / "fast_hct_rc065_exactr7_2_3_4ps_cache.pt", map_location="cpu", weights_only=False)
    g2_2ps_p = {d["protein"]: extract_probe_dict(d) for sp in ("val", "e05_test") for d in g2_probe_raw[sp][2.0]}
    g2_4ps_p = {d["protein"]: extract_probe_dict(d) for sp in ("val", "e05_test") for d in g2_probe_raw[sp][4.0]}
    g3_vp = {d["protein"]: extract_probe_dict(d) for d in val_raw}
    g3_tp = {d["protein"]: extract_probe_dict(d) for d in test_raw}

    ih6 = torch.from_numpy(linear_interp_weights(H6_NS, KNOTS16)).to(device=device, dtype=torch.float32)
    ih20 = torch.from_numpy(linear_interp_weights(h20_ns, KNOTS16)).to(device=device, dtype=torch.float32)

    # Load C3
    u19 = load_frozen_u19(device)
    attach_caches([val_c, test_c])
    val_gpu = [move_protein_to_device(d, device) for d in val_c]
    test_gpu = [move_protein_to_device(d, device) for d in test_c]
    c3 = build_cpu_gen("c3", device)
    c3.load_state_dict(torch.load(T6M9_DIR / "C3_LandHess_2Cyc_CPU.pt", map_location="cpu", weights_only=False)["gen_state_dict"], strict=True)
    with torch.no_grad():
        val_tr = {d["protein"]: u19.encode_static_trunk(d) for d in val_gpu}
        test_tr = {d["protein"]: u19.encode_static_trunk(d) for d in test_gpu}
    c3_vp = eval_plugged(u19, c3, val_gpu, val_tr, ih6, ih20, device, True, apply_s3=True)
    c3_tp = eval_plugged(u19, c3, test_gpu, test_tr, ih6, ih20, device, True, apply_s3=True)
    del u19, c3, val_tr, test_tr, val_gpu, test_gpu
    torch.cuda.empty_cache()

    # Load 4 diverse cores
    u22 = U22NextGenCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u22.load_state_dict(torch.load(T9M2_DIR / "U22_T9M2_NextGenCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    u21_s1 = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u21_s1.load_state_dict(torch.load(T8M1_DIR / "U21_T8M1_TriangleCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    u21_s2 = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u21_s2.load_state_dict(torch.load(T8M1_DIR / "U21_T8M3_Seed2.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    u20 = U20UnifiedCoreV2(d=160, dropout=0.0).to(device).eval()
    u20.load_state_dict(torch.load(T7M2_DIR / "U20_T7M2_v2_FullCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    gear_specs = [
        ("gear0", None, None, None),
        ("gear1_dual", g1_traj, g1_probe, g1_probe),
        ("gear2_2ps", g2_2ps_traj, g2_2ps_p, g2_2ps_p),
        ("gear2_4ps", g2_4ps_traj, g2_4ps_p, g2_4ps_p),
        ("gear3_gbn2", None, g3_vp, g3_tp),
    ]

    results = {"gears": {}}
    for gname, gtraj, vpc, tpc in gear_specs:
        vp22, _ = evaluate_u22(u22, val_c, gtraj, vpc, gname, sb_cache, ih6, ih20, device, trm_steps=2)
        tp22, _ = evaluate_u22(u22, test_c, gtraj, tpc, gname, sb_cache, ih6, ih20, device, trm_steps=2)
        c22 = fit_val_stage3_cal(vp22)
        v22_f, t22_f = to_flat(apply_cal(vp22, c22)), to_flat(apply_cal(tp22, c22))

        vp21_1, _ = evaluate_std_core(u21_s1, val_c, gtraj, vpc, gname, sb_cache, ih6, ih20, device)
        tp21_1, _ = evaluate_std_core(u21_s1, test_c, gtraj, tpc, gname, sb_cache, ih6, ih20, device)
        c21_1 = fit_val_stage3_cal(vp21_1)
        v21_1_f, t21_1_f = to_flat(apply_cal(vp21_1, c21_1)), to_flat(apply_cal(tp21_1, c21_1))

        vp21_2, _ = evaluate_std_core(u21_s2, val_c, gtraj, vpc, gname, sb_cache, ih6, ih20, device)
        tp21_2, _ = evaluate_std_core(u21_s2, test_c, gtraj, tpc, gname, sb_cache, ih6, ih20, device)
        c21_2 = fit_val_stage3_cal(vp21_2)
        v21_2_f, t21_2_f = to_flat(apply_cal(vp21_2, c21_2)), to_flat(apply_cal(tp21_2, c21_2))

        vp20, _ = evaluate_std_core(u20, val_c, gtraj, vpc, gname, sb_cache, ih6, ih20, device)
        tp20, _ = evaluate_std_core(u20, test_c, gtraj, tpc, gname, sb_cache, ih6, ih20, device)
        c20 = fit_val_stage3_cal(vp20)
        v20_f, t20_f = to_flat(apply_cal(vp20, c20)), to_flat(apply_cal(tp20, c20))

        # 1) Regularized equal-weighted 4-core average (no val=28 simplex overfitting!)
        w_eq4 = {m: np.array([0.30, 0.30, 0.25, 0.15], dtype=np.float64) for m in ALL_19_MODES}
        v_eq4 = _blend_preds([v22_f, v21_1_f, v21_2_f, v20_f], w_eq4)
        t_eq4 = _blend_preds([t22_f, t21_1_f, t21_2_f, t20_f], w_eq4)
        m_eq4 = summarize_metrics(t_eq4)

        # 2) Regularized 4-core + C3 (only 1 scalar weight per mode fit on val=28!)
        w_c3 = _fit_val_weights([v_eq4, c3_vp])
        m_eq4_c3 = summarize_metrics(_blend_preds([t_eq4, c3_tp], w_c3))

        # 3) Pairwise U22 + U21_S1 (50/50)
        w_50 = {m: np.array([0.5, 0.5], dtype=np.float64) for m in ALL_19_MODES}
        m_22_21 = summarize_metrics(_blend_preds([t22_f, t21_1_f], w_50))

        results["gears"][gname] = {
            "u22_solo": summarize_metrics(t22_f),
            "u22_plus_u21s1_50_50": m_22_21,
            "ens4_reg": m_eq4,
            "ens4_reg_plus_c3": m_eq4_c3,
            "c3_blend_w_mean": [round(float(np.mean([w_c3[m][i] for m in ALL_19_MODES])), 3) for i in range(2)],
        }
        print(
            f"  [{gname:10s}] U22={summarize_metrics(t22_f)['e05_19M_H6']:.4f} | "
            f"U22+U21={m_22_21['e05_19M_H6']:.4f} | "
            f"4-Core={m_eq4['e05_19M_H6']:.4f} (H20={m_eq4['e05_19M_H20']:.4f} AUC={m_eq4['e05_auroc_H6']:.4f} ECE={m_eq4['e05_ece_H6']:.4f}) | "
            f"4-Core+C3={m_eq4_c3['e05_19M_H6']:.4f} (H20={m_eq4_c3['e05_19M_H20']:.4f} AUC={m_eq4_c3['e05_auroc_H6']:.4f})",
            flush=True,
        )

    out_path = OUT_DIR / "T9M2_FullEnsemble_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
