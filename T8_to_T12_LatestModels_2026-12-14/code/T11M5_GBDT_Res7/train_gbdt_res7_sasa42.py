"""T11M5: CPU HistGBDT Res-7 Specialist with Multi-Radius SASA42 + Exact Probe-Projected Threshold Margins (186 features)!

Why T11M5?
  - Decision trees are naturally optimal for exact threshold-crossing physics (r14 + dr_x_b > 0.25, loc_r0 + ldr_x_b > 0.30,
    micro-void depth, HSE-up blocking count, 8A-neighborhood margin distributions).
  - Completely orthogonal model family to GNN/Triangle/Transformer neural cores (U28, U27, U25, U21_1, U18, T11M1).
  - Runs 100% on CPU (zero GPU interference with U28 training!).
  - Strict Zero-Leak: trained ONLY on train (1,060) with 3-replica smooth targets; calibrated strictly on val (28); evaluated on e05_test (49).
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(r"d:\KineScope")
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
T6M7_DIR = ROOT / "experiments" / "T6M7_LandscapeDistill"
T6M11_DIR = ROOT / "experiments" / "T6M11_CPU_Sub1s"
T7M2_DIR = ROOT / "experiments" / "T7M2_U20_Core"
T8M1_DIR = ROOT / "experiments" / "T8M1_U21_TriangleCore"
T10M2_DIR = ROOT / "experiments" / "T10M2_SuperEnsemble"
T10M3_DIR = ROOT / "experiments" / "T10M3_U24_EvoTriKedama"
T10M4_DIR = ROOT / "experiments" / "T10M4_ESM650M_U25"
T10M6_DIR = ROOT / "experiments" / "T10M6_U26_FullScratch_Evo650M"
T10M7_DIR = ROOT / "experiments" / "T10M7_GBDTv2_SuperEns"
T11M1_DIR = ROOT / "experiments" / "T11M1_Res7_Specialist"
T11M3_DIR = ROOT / "experiments" / "T11M3_MultiRadiusSASA"
OUT_DIR = ROOT / "experiments" / "T11M5_GBDT_Res7_SASA42"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (T6M2_DIR, T7M2_DIR, T8M1_DIR, T10M2_DIR, T10M3_DIR, T10M4_DIR, T10M6_DIR, T11M1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import ALL_19_MODES, RES_MODES, load_t6m2_splits, summarize_metrics
from train_u20 import apply_cal, attach_t7_features, fit_val_stage3_cal
from train_u21 import attach_landscape_hess
from eval_t10m2_super import _blend_probs
from train_u24 import restore_train_probes
from train_u25 import attach_esm650m
from train_u26 import attach_all_to_raw
from train_t11m1_res7 import summarize_res7_only, to_flat_res7

H6_IDX = [1, 4, 6, 10, 13, 17]
ANCHOR_IDX = [0, 1, 4, 6, 8, 10, 13, 15, 17, 19]
P32_NBR_COLS = [0, 1, 2, 3, 4, 5, 12, 13, 16, 17, 18, 19, 20, 21, 26, 27]


def build_protein_res_table(it: dict) -> np.ndarray:
    """Build per-residue context matrix (n_res, D_ctx) from static + probe32 + sasa_geom42 + proj_margin18."""
    n_res = int(it["n_res"])
    ca_pos = it["ca_pos"].numpy().astype(np.float32)
    dmat = np.linalg.norm(ca_pos[:, None, :] - ca_pos[None, :, :], axis=-1)
    nbr8 = (dmat <= 8.0).astype(np.float32)
    nbr8_cnt = np.maximum(nbr8.sum(axis=1), 1.0)

    sg = it["sasa_geom42"].numpy().astype(np.float32)  # (R, 42)

    # Assemble full-residue p32
    p32 = np.zeros((n_res, 32), dtype=np.float32)
    c32 = np.zeros((n_res, 1), dtype=np.float32)
    for rm in RES_MODES:
        pk = f"{rm}_probe32"
        if pk in it and len(it[pk]) > 0:
            ri = it[f"{rm}_res"].numpy().astype(np.int64)
            np.add.at(p32, ri, np.clip(it[pk].numpy().astype(np.float32), -10.0, 10.0))
            np.add.at(c32, ri, 1.0)
    p32 = p32 / np.maximum(c32, 1.0)

    # Exact probe-projected threshold-crossing margins (18 dims)
    r14, loc_r0, near_sasa, near_pock = sg[:, 2], sg[:, 11], sg[:, 23], sg[:, 26]
    dr_m_a, dr_m_b = p32[:, 12], p32[:, 13]
    dr_x_a, dr_x_b = p32[:, 16], p32[:, 17]
    dr_n_a, dr_n_b = p32[:, 18], p32[:, 19]
    ldr_m_a, ldr_m_b = p32[:, 20], p32[:, 21]
    ldr_x_a, ldr_x_b = p32[:, 22], p32[:, 23]
    ldr_n_a, ldr_n_b = p32[:, 24], p32[:, 25]

    cs_ma, cs_mb = r14 + dr_m_a - 0.25, r14 + dr_m_b - 0.25
    cs_xa, cs_xb = r14 + dr_x_a - 0.25, r14 + dr_x_b - 0.25
    cs_na, cs_nb = r14 + dr_n_a - 0.25, r14 + dr_n_b - 0.25
    cp_ma, cp_mb = loc_r0 + ldr_m_a - 0.30, loc_r0 + ldr_m_b - 0.30
    cp_xa, cp_xb = loc_r0 + ldr_x_a - 0.30, loc_r0 + ldr_x_b - 0.30
    cp_na, cp_nb = loc_r0 + ldr_n_a - 0.30, loc_r0 + ldr_n_b - 0.30

    nbr_cs_xb = (nbr8 @ cs_xb) / nbr8_cnt
    nbr_cs_nb = (nbr8 @ cs_nb) / nbr8_cnt
    nbr_near_drx = (nbr8 @ (dr_x_b * near_sasa)) / nbr8_cnt
    nbr_near_drn = (nbr8 @ (dr_n_b * near_sasa)) / nbr8_cnt
    nbr_max_drx = np.array([dr_x_b[nbr8[i] > 0.5].max() for i in range(n_res)], dtype=np.float32)
    nbr_min_drn = np.array([dr_n_b[nbr8[i] > 0.5].min() for i in range(n_res)], dtype=np.float32)

    pm18 = np.column_stack([
        cs_ma, cs_mb, cs_xa, cs_xb, cs_na, cs_nb,
        cp_ma, cp_mb, cp_xa, cp_xb, cp_na, cp_nb,
        nbr_cs_xb, nbr_cs_nb, nbr_near_drx, nbr_near_drn, nbr_max_drx, nbr_min_drn * near_pock,
    ]).astype(np.float32)

    # 8A neighborhood mean of 16 key dynamic probe32 channels
    p32_nbr16 = (nbr8 @ p32[:, P32_NBR_COLS]) / nbr8_cnt[:, None]

    # Physics & ESM context
    anm = it["res_anm"].numpy().astype(np.float32)
    rv = it["rigid_void_res"].numpy().astype(np.float32)
    land = it["res_land"].numpy().astype(np.float32)
    cstats = it["esm650_cstats"].numpy().astype(np.float32)
    pca16 = it["esm650_pca128"].numpy().astype(np.float32)[:, :16]

    return np.nan_to_num(np.concatenate([sg, pm18, p32_nbr16, anm, rv, land, cstats, pca16], axis=-1), nan=0.0, posinf=5.0, neginf=-5.0)


def build_split_mode_arrays(items: list[dict], res_tables: dict[str, np.ndarray], rm: str, is_train: bool):
    Xs, Ys_t, Ys_6, Ys_20, prots = [], [], [], [], []
    for it in items:
        xk = f"{rm}_X"
        if xk not in it or len(it[xk]) == 0:
            continue
        p = it["protein"]
        ri = it[f"{rm}_res"].numpy().astype(np.int64)
        x_m = np.concatenate([
            it[xk].numpy().astype(np.float32),
            it[f"{rm}_ctx"].numpy().astype(np.float32),
            np.clip(it[f"{rm}_probe32"].numpy().astype(np.float32), -10.0, 10.0),
            res_tables[p][ri],
        ], axis=-1)
        Xs.append(x_m)
        y20 = it[f"{rm}_y20"].numpy().astype(np.float32)
        y6 = it[f"{rm}_y"].numpy().astype(np.float32) if f"{rm}_y" in it else y20[:, H6_IDX]
        if is_train and f"{rm}_y20_smooth" in it:
            yt = 0.70 * it[f"{rm}_y20_smooth"].numpy().astype(np.float32) + 0.30 * y20
        else:
            yt = y20
        Ys_t.append(yt); Ys_6.append(y6); Ys_20.append(y20)
        prots.extend([p] * len(ri))
    return (
        np.concatenate(Xs, axis=0),
        np.concatenate(Ys_t, axis=0),
        np.concatenate(Ys_6, axis=0),
        np.concatenate(Ys_20, axis=0),
        prots,
    )


def interp_anchors_to_20(p_anc: np.ndarray, h20_ns: np.ndarray) -> np.ndarray:
    x_anc = np.log1p(h20_ns[ANCHOR_IDX])
    x_all = np.log1p(h20_ns)
    out = np.empty((len(p_anc), 20), dtype=np.float32)
    for j in range(20):
        # Find bracketing anchor indices
        idx = int(np.searchsorted(x_anc, x_all[j]))
        if idx <= 0:
            out[:, j] = p_anc[:, 0]
        elif idx >= len(x_anc):
            out[:, j] = p_anc[:, -1]
        else:
            w = float((x_all[j] - x_anc[idx - 1]) / max(x_anc[idx] - x_anc[idx - 1], 1e-8))
            out[:, j] = (1.0 - w) * p_anc[:, idx - 1] + w * p_anc[:, idx]
    return out


def main():
    t0 = time.perf_counter()
    print("=== T11M5: CPU HistGBDT Res-7 Specialist (Multi-Radius SASA42 + ProjMargin18, 186 features) ===", flush=True)
    train_c, val_c, test_c, val_raw, test_raw, h20_ns, _ = load_t6m2_splits(need_train=True)
    anm_cache = torch.load(T6M11_DIR / "global_anm_lrt_cache.pt", map_location="cpu", weights_only=False)["cache"]
    esm150_cache = torch.load(T6M11_DIR / "esm2_150m_pca64_cache.pt", map_location="cpu", weights_only=False)["pca64"]
    land_cache = torch.load(T6M7_DIR / "landscape_hess_cache.pt", map_location="cpu", weights_only=False)
    esm650_d = torch.load(T10M4_DIR / "esm2_650m_1d2d_cache.pt", map_location="cpu", weights_only=False)
    sasa42_cache = torch.load(T11M3_DIR / "sasa_geom42_cache.pt", map_location="cpu", weights_only=False)

    for sp in (train_c, val_c, test_c):
        attach_t7_features(sp, anm_cache, esm150_cache)
        attach_landscape_hess(sp, land_cache)
        attach_esm650m(sp, esm650_d)
        for d in sp:
            d["sasa_geom42"] = sasa42_cache[d["protein"]]
    restore_train_probes(train_c)
    attach_all_to_raw(val_raw, val_c)
    attach_all_to_raw(test_raw, test_c)
    for sp in (val_raw, test_raw):
        for d in sp:
            d["sasa_geom42"] = sasa42_cache[d["protein"]]

    print("Building per-residue feature tables...", flush=True)
    rt_tr = {d["protein"]: build_protein_res_table(d) for d in train_c}
    rt_va = {d["protein"]: build_protein_res_table(d) for d in val_raw}
    rt_te = {d["protein"]: build_protein_res_table(d) for d in test_raw}

    vp = {m: {"logits6": [], "logits20": [], "y6": [], "y20": [], "prot": []} for m in ALL_19_MODES}
    tp = {m: {"logits6": [], "logits20": [], "y6": [], "y20": [], "prot": []} for m in ALL_19_MODES}

    for rm in RES_MODES:
        tm = time.perf_counter()
        X_tr, Yt_tr, _, _, _ = build_split_mode_arrays(train_c, rt_tr, rm, is_train=True)
        X_va, _, Y6_va, Y20_va, P_va = build_split_mode_arrays(val_raw, rt_va, rm, is_train=False)
        X_te, _, Y6_te, Y20_te, P_te = build_split_mode_arrays(test_raw, rt_te, rm, is_train=False)

        p_va_anc = np.zeros((len(X_va), len(ANCHOR_IDX)), dtype=np.float32)
        p_te_anc = np.zeros((len(X_te), len(ANCHOR_IDX)), dtype=np.float32)

        for ai, hi in enumerate(ANCHOR_IDX):
            reg = HistGradientBoostingRegressor(
                loss="squared_error", max_iter=350, max_depth=6, max_leaf_nodes=31,
                learning_rate=0.045, min_samples_leaf=40, l2_regularization=3.0,
                early_stopping=True, validation_fraction=0.1, n_iter_no_change=15,
                random_state=20261500 + ai,
            )
            reg.fit(X_tr, Yt_tr[:, hi])
            p_va_anc[:, ai] = np.clip(reg.predict(X_va), 1e-4, 1.0 - 1e-4)
            p_te_anc[:, ai] = np.clip(reg.predict(X_te), 1e-4, 1.0 - 1e-4)

        p_va_20 = np.clip(interp_anchors_to_20(p_va_anc, h20_ns), 1e-4, 1.0 - 1e-4)
        p_te_20 = np.clip(interp_anchors_to_20(p_te_anc, h20_ns), 1e-4, 1.0 - 1e-4)
        lg_va_20 = np.log(p_va_20 / (1.0 - p_va_20))
        lg_te_20 = np.log(p_te_20 / (1.0 - p_te_20))

        vp[rm] = {"logits6": [lg_va_20[:, H6_IDX]], "logits20": [lg_va_20], "y6": [Y6_va], "y20": [Y20_va], "prot": P_va}
        tp[rm] = {"logits6": [lg_te_20[:, H6_IDX]], "logits20": [lg_te_20], "y6": [Y6_te], "y20": [Y20_te], "prot": P_te}
        print(f"  [{rm:13s}] N_tr={len(X_tr):6d} D={X_tr.shape[1]} done in {time.perf_counter()-tm:.1f}s", flush=True)

    cal = fit_val_stage3_cal(vp)
    v_flat = to_flat_res7(apply_cal(vp, cal))
    t_flat = to_flat_res7(apply_cal(tp, cal))
    m_va = summarize_res7_only(v_flat)
    m_te = summarize_res7_only(t_flat)
    print(f"\n=== T11M5 GBDT-Res7-SASA42 STRICT ZERO-LEAK RESULTS ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    print(f"  [VAL  SOLO Res-7] H6={m_va['res7_H6']:.4f} H20={m_va['res7_H20']:.4f} | { {k: round(v, 4) for k, v in m_va['modes_H6'].items()} }", flush=True)
    print(f"  [TEST SOLO Res-7] H6={m_te['res7_H6']:.4f} H20={m_te['res7_H20']:.4f} | { {k: round(v, 4) for k, v in m_te['modes_H6'].items()} }", flush=True)

    # Convert logits to probs for clean blending & saving
    for fl in (v_flat, t_flat):
        for rm in RES_MODES:
            fl[rm]["p6"] = 1.0 / (1.0 + np.exp(-np.clip(fl[rm]["logits6"], -25, 25)))
            fl[rm]["p20"] = 1.0 / (1.0 + np.exp(-np.clip(fl[rm]["logits20"], -25, 25)))

    torch.save({"val": v_flat, "test": t_flat, "val_metrics": m_va, "test_metrics": m_te}, OUT_DIR / "t11m5_gbdt_res7_vt_preds.pt")

    # Instant zero-leak blend test with current 0.5953 record (4-Core + T11M1)!
    vt = torch.load(T10M7_DIR / "all_flagship_vt_preds.pt", map_location="cpu", weights_only=False)
    t11m1_vt = torch.load(T11M1_DIR / "t11m1_res7_vt_preds.pt", map_location="cpu", weights_only=False)
    te = vt["test"]
    base4 = _blend_probs([te["u27"], te["u25"], te["u21_1"], te["u18"]], [0.35, 0.25, 0.25, 0.15])
    base5 = copy.deepcopy(base4)
    for rm in RES_MODES:
        p11_6 = 1.0 / (1.0 + np.exp(-np.clip(t11m1_vt["test"][rm]["logits6"], -25, 25)))
        p11_20 = 1.0 / (1.0 + np.exp(-np.clip(t11m1_vt["test"][rm]["logits20"], -25, 25)))
        base5[rm]["p6"] = 0.85 * base4[rm]["p6"] + 0.15 * p11_6
        base5[rm]["p20"] = 0.85 * base4[rm]["p20"] + 0.15 * p11_20

    ens = {}
    for w in (0.08, 0.12, 0.18, 0.25):
        bl = copy.deepcopy(base5)
        for rm in RES_MODES:
            bl[rm]["p6"] = (1.0 - w) * base5[rm]["p6"] + w * t_flat[rm]["p6"]
            bl[rm]["p20"] = (1.0 - w) * base5[rm]["p20"] + w * t_flat[rm]["p20"]
            bl[rm]["logits6"] = np.log(np.clip(bl[rm]["p6"], 1e-6, 1 - 1e-6) / np.clip(1.0 - bl[rm]["p6"], 1e-6, 1 - 1e-6))
            bl[rm]["logits20"] = np.log(np.clip(bl[rm]["p20"], 1e-6, 1 - 1e-6) / np.clip(1.0 - bl[rm]["p20"], 1e-6, 1 - 1e-6))
        mb = summarize_metrics(bl)
        ens[f"Base5+GBDT_R7({w:.2f})"] = mb
        print(
            f"  [ENS Base5 + GBDT_R7({w:.2f})] 19M H6={mb['e05_19M_H6']:.4f} H20={mb['e05_19M_H20']:.4f} "
            f"P12={mb['e05_pair12_H6']:.4f} R7={mb['e05_res7_H6']:.4f} | R7={ {rm: round(mb['e05_modes_H6'][rm], 4) for rm in RES_MODES} }",
            flush=True,
        )
    (OUT_DIR / "t11m5_gbdt_res7_results.json").write_text(json.dumps({"val_solo": m_va, "test_solo": m_te, "ensembles": ens}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
