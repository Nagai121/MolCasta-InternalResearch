"""Read-only ablation: Measure exact e05_test (49) accuracy with esm150_pca64 ON vs OFF (zeroed)
for Plan B candidates:
  1. Flagship: U22 + U21_S1 (50/50) on Gear 3 (400ps GBn2)
  2. Flash/Distill: U22_T9M3_Distill (Adapt35%, K=2) on Gear 0, Gear 1, Gear 2b, Gear 3
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"d:\KineScope")
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
T6M7_DIR = ROOT / "experiments" / "T6M7_LandscapeDistill"
T6M11_DIR = ROOT / "experiments" / "T6M11_CPU_Sub1s"
T6M13_DIR = ROOT / "experiments" / "T6M13_ForceMatchedHeavyMD"
T6M15_DIR = ROOT / "experiments" / "T6M15_FastPolarAndHCT"
T7M1_DIR = ROOT / "experiments" / "T7M1_UnifiedSocket"
T7M2_DIR = ROOT / "experiments" / "T7M2_U20_Core"
T8M1_DIR = ROOT / "experiments" / "T8M1_U21_TriangleCore"
T9M2_DIR = ROOT / "experiments" / "T9M2_U22_NextGenCore"
T9M3_DIR = ROOT / "experiments" / "T9M3_Package3_Distill_Adaptive"

for _p in (T6M2_DIR, T7M1_DIR, T7M2_DIR, T8M1_DIR, T9M2_DIR, T9M3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import (
    ALL_19_MODES, H6_NS, KNOTS16,
    _blend_preds, linear_interp_weights, load_t6m2_splits, summarize_metrics,
)
from train_u20 import apply_cal, attach_t7_features, fit_val_stage3_cal
from train_u20_v2 import extract_probe_dict
from eval_u20_plus_c3 import to_flat
from model_u21 import U21TriangleUnifiedCore
from train_u21 import attach_landscape_hess
from model_u22 import U22NextGenCore
from train_u22 import evaluate_u22
from eval_t9m2_ensemble import evaluate_std_core
from train_t9m3_distill_adaptive import U22AdaptiveCore, evaluate_u22_adaptive


def zero_esm(items: list[dict]) -> list[dict]:
    out = []
    for it in items:
        d = dict(it)
        if "esm150_pca64" in d:
            d["esm150_pca64"] = torch.zeros_like(d["esm150_pca64"])
        out.append(d)
    return out


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ESM-2 ON vs OFF (Zero-Dependency) Ablation on e05_test (49) | device={device} ===", flush=True)

    _, val_c, test_c, val_raw, test_raw, h20_ns, _ = load_t6m2_splits(need_train=False)
    anm_cache = torch.load(T6M11_DIR / "global_anm_lrt_cache.pt", map_location="cpu", weights_only=False)["cache"]
    esm_cache = torch.load(T6M11_DIR / "esm2_150m_pca64_cache.pt", map_location="cpu", weights_only=False)["pca64"]
    land_cache = torch.load(T6M7_DIR / "landscape_hess_cache.pt", map_location="cpu", weights_only=False)
    for sp in (val_c, test_c):
        attach_t7_features(sp, anm_cache, esm_cache)
        attach_landscape_hess(sp, land_cache)

    val_noesm = zero_esm(val_c)
    test_noesm = zero_esm(test_c)

    sb_cache = torch.load(T7M1_DIR / "t7_latent_longrange_cache.pt", map_location="cpu", weights_only=False)["cache"]
    g1_traj = torch.load(T7M1_DIR / "t7_gear1_traj3d_cache.pt", map_location="cpu", weights_only=False)
    g2_4ps_traj = torch.load(T7M1_DIR / "t7_gear2_traj3d_cache.pt", map_location="cpu", weights_only=False)["4ps"]
    g1_probe = torch.load(T6M13_DIR / "fast_heavy_v4_1p5ps_cache.pt", map_location="cpu", weights_only=False)
    g2_probe_raw = torch.load(T6M15_DIR / "fast_hct_rc065_exactr7_2_3_4ps_cache.pt", map_location="cpu", weights_only=False)
    g2_4ps_p = {d["protein"]: extract_probe_dict(d) for sp in ("val", "e05_test") for d in g2_probe_raw[sp][4.0]}
    g3_vp = {d["protein"]: extract_probe_dict(d) for d in val_raw}
    g3_tp = {d["protein"]: extract_probe_dict(d) for d in test_raw}

    ih6 = torch.from_numpy(linear_interp_weights(H6_NS, KNOTS16)).to(device=device, dtype=torch.float32)
    ih20 = torch.from_numpy(linear_interp_weights(h20_ns, KNOTS16)).to(device=device, dtype=torch.float32)

    u21 = U21TriangleUnifiedCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u21.load_state_dict(torch.load(T8M1_DIR / "U21_T8M1_TriangleCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    u22 = U22NextGenCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u22.load_state_dict(torch.load(T9M2_DIR / "U22_T9M2_NextGenCore.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    u22d = U22AdaptiveCore(d=160, d_z=48, dropout=0.0).to(device).eval()
    u22d.load_state_dict(torch.load(T9M3_DIR / "U22_T9M3_Distill.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)

    w50 = {m: np.array([0.5, 0.5], dtype=np.float64) for m in ALL_19_MODES}
    results = {}

    for tag, vc, tc in [("ESM_ON", val_c, test_c), ("ESM_OFF", val_noesm, test_noesm)]:
        res = {}
        # 1. Flagship (Gear 3): U21, U22, U22+U21
        vp21, _ = evaluate_std_core(u21, vc, None, g3_vp, "gear3_gbn2", sb_cache, ih6, ih20, device)
        tp21, _ = evaluate_std_core(u21, tc, None, g3_tp, "gear3_gbn2", sb_cache, ih6, ih20, device)
        c21 = fit_val_stage3_cal(vp21)
        t21_f = to_flat(apply_cal(tp21, c21))

        vp22, _ = evaluate_u22(u22, vc, None, g3_vp, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=2)
        tp22, _ = evaluate_u22(u22, tc, None, g3_tp, "gear3_gbn2", sb_cache, ih6, ih20, device, trm_steps=2)
        c22 = fit_val_stage3_cal(vp22)
        t22_f = to_flat(apply_cal(tp22, c22))

        m_ens = summarize_metrics(_blend_preds([t22_f, t21_f], w50))
        res["flagship_u21"] = summarize_metrics(t21_f)["e05_19M_H6"]
        res["flagship_u22"] = summarize_metrics(t22_f)["e05_19M_H6"]
        res["flagship_u22_u21_H6"] = m_ens["e05_19M_H6"]
        res["flagship_u22_u21_H20"] = m_ens["e05_19M_H20"]
        res["flagship_u22_u21_AUC"] = m_ens["e05_auroc_H6"]

        # 2. Flash/Distill (U22_T9M3_Distill Adapt35% K=2) across G0, G1, G2b, G3
        for gname, gtraj, vpc, tpc in [
            ("gear0", None, None, None),
            ("gear1_dual", g1_traj, g1_probe, g1_probe),
            ("gear2_4ps", g2_4ps_traj, g2_4ps_p, g2_4ps_p),
            ("gear3_gbn2", None, g3_vp, g3_tp),
        ]:
            vp, _ = evaluate_u22_adaptive(u22d, vc, gtraj, vpc, gname, sb_cache, ih6, ih20, device, trm_steps=2, adaptive_ratio=0.35)
            tp, _ = evaluate_u22_adaptive(u22d, tc, gtraj, tpc, gname, sb_cache, ih6, ih20, device, trm_steps=2, adaptive_ratio=0.35)
            cal = fit_val_stage3_cal(vp)
            md = summarize_metrics(to_flat(apply_cal(tp, cal)))
            res[f"distill_{gname}_H6"] = md["e05_19M_H6"]
            res[f"distill_{gname}_H20"] = md["e05_19M_H20"]
            res[f"distill_{gname}_AUC"] = md["e05_auroc_H6"]

        results[tag] = res
        print(f"  [{tag}] {json.dumps(res)}", flush=True)

    print("\n=== DELTA (ESM_OFF - ESM_ON) ===", flush=True)
    for k in results["ESM_ON"]:
        diff = results["ESM_OFF"][k] - results["ESM_ON"][k]
        print(f"  {k:24s}: ON={results['ESM_ON'][k]:.4f} -> OFF={results['ESM_OFF'][k]:.4f} ({diff:+.4f})", flush=True)

    out_p = T9M3_DIR / "esm_ablation_results.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
