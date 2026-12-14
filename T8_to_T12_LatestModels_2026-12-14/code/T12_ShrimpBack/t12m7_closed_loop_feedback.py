"""T12M7: Full Closed-Loop Bidirectional Audit (MolCasta <-> ShrimpBack <-> Dynamic ANM / OpenMM Bridge)!

Tests BOTH directions of the closed loop on strict zero-leak `e05_test`:
  1. Forward Multi-Step Iterative Rollout with Dynamic ANM Re-Computation:
       X_0 -> [T12M6 MolCastaCoupled, dt=20ns] -> [Physics Project + Recompute ANM24] -> ... -> X_100ns
     Compared against One-Shot (`0 -> t`) and Real 100 ns Explicit MD Replica (`R2,R3 vs R1`)!
  2. Backward 3D -> Phenomenon Feedback (`ShrimpBack 3D Ensemble -> Res-7 pocket_open / sasa_expose`):
     From K=12 generated 3D conformations at horizons H6 (1..100 ns), compute exact 3D cavity/exposure expansion:
       - d_pack8(i, t): decrease in 8A CA packing (direct 3D sasa_expose signal!)
       - d_loc8_pack(i, t): 8A-neighborhood mean of d_pack8 (direct 3D pocket_open signal!)
       - pred_rmsf(i, t): ensemble fluctuation across K=12 branches
     Evaluate direct zero-shot AUROC/AUPRC against ground-truth 100 ns MD `Res-7` labels AND zero-leak fusion with T11 (0.5342)!
"""
from __future__ import annotations

import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(r"d:\KineScope")
T12_DIR = ROOT / "experiments" / "T12_ShrimpBack_Iterative"
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
T10M2_DIR = ROOT / "experiments" / "T10M2_SuperEnsemble"
T10M4_DIR = ROOT / "experiments" / "T10M4_ESM650M_U25"
T10M7_DIR = ROOT / "experiments" / "T10M7_GBDTv2_SuperEns"
T11M1_DIR = ROOT / "experiments" / "T11M1_Res7_Specialist"
T11M2_DIR = ROOT / "experiments" / "T11M2_Res7_CausalGraph"
T11M3_DIR = ROOT / "experiments" / "T11M3_MultiRadiusSASA"
T11M5_DIR = ROOT / "experiments" / "T11M5_GBDT_Res7_SASA42"
SB_COORD = T12_DIR / "shrimpback_ref" / "coordinate" / "impl"
SB_EXT = T12_DIR / "shrimpback_ref" / "coordinate" / "extension" / "impl"
for _p in (T12_DIR, T6M2_DIR, T10M2_DIR, SB_COORD, SB_EXT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from train_t6m2_pattern import KNOTS16, RES_MODES, linear_interp_weights, load_t6m2_splits, protein_equal_auprc, summarize_metrics
from eval_t10m2_super import _blend_probs
from t12m1_extract_and_audit import HORIZONS_NS, audit_predictions_shrimpback
from t12m2_train_landmark_gen import physics_project_ca
from t12m4_collective_domain_gen import compute_anm_modes_np
from t12m6_molcasta_to_shrimpback import MolCastaCoupledDomainNet, N_MODES, extract_molcasta_cond_all_horizons


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def compute_3d_cavity_signals(x0: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """From X0 (N,3) and K generated conformations (K,N,3), compute 6 per-residue 3D cavity/exposure signals:
      [d_pack8_mean, d_pack8_max_open, d_pack12_mean, d_loc8_pack_mean, d_loc8_pack_max_open, ens_rmsf]
    Positive d_pack = packing DECREASED (residue exposed / pocket opened!).
    """
    K, N, _ = samples.shape
    d0 = np.linalg.norm(x0[:, None, :] - x0[None, :, :], axis=-1)
    nbr8_0 = (d0 <= 8.0).astype(np.float32)
    nbr8_cnt = np.maximum(nbr8_0.sum(axis=1), 1.0)
    # Smooth packing density at 8A and 12A
    p8_0 = (1.0 / (1.0 + np.exp((d0 - 8.0) * 1.2))).sum(axis=1)
    p12_0 = (1.0 / (1.0 + np.exp((d0 - 12.0) * 0.8))).sum(axis=1)

    dp8_all = np.empty((K, N), dtype=np.float32)
    dp12_all = np.empty((K, N), dtype=np.float32)
    dloc8_all = np.empty((K, N), dtype=np.float32)
    disp_all = np.empty((K, N), dtype=np.float32)

    for k in range(K):
        xk = samples[k]
        dk = np.linalg.norm(xk[:, None, :] - xk[None, :, :], axis=-1)
        p8_k = (1.0 / (1.0 + np.exp((dk - 8.0) * 1.2))).sum(axis=1)
        p12_k = (1.0 / (1.0 + np.exp((dk - 12.0) * 0.8))).sum(axis=1)
        dp8 = p8_0 - p8_k      # > 0 means LOST neighbors (exposed!)
        dp12 = p12_0 - p12_k
        dp8_all[k] = dp8
        dp12_all[k] = dp12
        dloc8_all[k] = (nbr8_0 @ dp8) / nbr8_cnt
        # Local displacement relative to 8A neighborhood centroid
        c0 = (nbr8_0 @ x0) / nbr8_cnt[:, None]
        ck = (nbr8_0 @ xk) / nbr8_cnt[:, None]
        disp_all[k] = np.linalg.norm((xk - ck) - (x0 - c0), axis=-1)

    return np.column_stack([
        dp8_all.mean(axis=0),
        dp8_all.max(axis=0),
        dp12_all.mean(axis=0),
        dloc8_all.mean(axis=0),
        dloc8_all.max(axis=0),
        disp_all.mean(axis=0),
    ]).astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = torch.load(T12_DIR / "t12m6_e05_coupled_dataset.pt", map_location="cpu", weights_only=False)
    ck = torch.load(T12_DIR / "T12M6_MolCastaCoupled.pt", map_location="cpu", weights_only=False)
    model = MolCastaCoupledDomainNet(d=128, n_modes=N_MODES, d_z=32, cond_dim=110, use_molcasta=True, dropout=0.0).to(device).eval()
    model.load_state_dict(ck["state_dict"], strict=True)

    k16_all = {}
    for p in ("k16_causal_val.pt", "k16_causal_test.pt"):
        k16_all.update(torch.load(T11M2_DIR / p, map_location="cpu", weights_only=False))
    esm_d = torch.load(T10M4_DIR / "esm2_650m_1d2d_cache.pt", map_location="cpu", weights_only=False)
    sasa42_d = torch.load(T11M3_DIR / "sasa_geom42_cache.pt", map_location="cpu", weights_only=False)
    ih_mat = linear_interp_weights(np.asarray(HORIZONS_NS, dtype=np.float64), KNOTS16)

    # 1. Closed-Loop Iterative Rollout with Dynamic ANM Re-Computation on e05_test!
    print(f"=== T12M7 Part 1: Closed-Loop Dynamic-ANM Iterative Rollout on e05_test ({len(ds['test'])} proteins) ===", flush=True)
    K = 8
    os_res, it_res = {50: [], 100: []}, {50: [], 100: []}
    # Also store K=8 generated ensembles at H6 horizons [2,5,10,20,50,100] -> indices [1,2,3,4,5,6] for Part 2!
    cav_signals_by_prot = {}

    for it in ds["test"]:
        pid = it["protein"]
        x0_np = it["x0"].numpy().astype(np.float64)
        x0 = it["x0"].to(device); aa = it["aa_ids"].to(device)
        mc_all = extract_molcasta_cond_all_horizons(pid, int(it["n_res"]), k16_all[pid], esm_d, sasa42_d, ih_mat).to(device)
        m0_np, isq0_np = compute_anm_modes_np(x0_np, N_MODES)
        m0, isq0 = torch.from_numpy(m0_np).to(device), torch.from_numpy(isq0_np).to(device)

        # One-shot across all horizons
        os_traj = np.empty((K, len(HORIZONS_NS), len(x0), 3), dtype=np.float32)
        os_traj[:, 0] = it["x0"].numpy()[None, :, :]
        with torch.no_grad():
            for ti in range(1, len(HORIZONS_NS)):
                os_traj[:, ti] = model(x0, aa, m0, isq0, dt_ns=HORIZONS_NS[ti], mc_cond=mc_all[ti], n_samples=K, stochastic=True).cpu().numpy()

        # Closed-Loop 2-Stage Dynamic-ANM Rollout: 0 -> 20 ns -> [Physics Project + Recompute ANM24!] -> 50 ns -> 100 ns
        it_traj = os_traj.copy()
        cur20 = torch.from_numpy(os_traj[:, 4]).to(device)  # (K, N, 3) at 20 ns
        cur20 = physics_project_ca(cur20, x0, n_steps=15, lr=0.06)
        step50_list, step100_list = [], []
        for k in range(K):
            xk20 = cur20[k]
            mk_np, isqk_np = compute_anm_modes_np(xk20.cpu().numpy().astype(np.float64), N_MODES)
            mk, isqk = torch.from_numpy(mk_np).to(device), torch.from_numpy(isqk_np).to(device)
            with torch.no_grad():
                xk50 = model(xk20, aa, mk, isqk, dt_ns=30.0, mc_cond=mc_all[5], n_samples=1, stochastic=True)
            xk50 = physics_project_ca(xk50, x0, n_steps=15, lr=0.06)[0]
            step50_list.append(xk50.cpu().numpy())

            mk2_np, isqk2_np = compute_anm_modes_np(xk50.cpu().numpy().astype(np.float64), N_MODES)
            mk2, isqk2 = torch.from_numpy(mk2_np).to(device), torch.from_numpy(isqk2_np).to(device)
            with torch.no_grad():
                xk100 = model(xk50, aa, mk2, isqk2, dt_ns=50.0, mc_cond=mc_all[6], n_samples=1, stochastic=True)
            xk100 = physics_project_ca(xk100, x0, n_steps=15, lr=0.06)[0]
            step100_list.append(xk100.cpu().numpy())

        it_traj[:, 5] = np.stack(step50_list, axis=0)
        it_traj[:, 6] = np.stack(step100_list, axis=0)

        for ti, h in [(5, 50), (6, 100)]:
            os_res[h].append(audit_predictions_shrimpback(it["x0"].numpy(), it["reps"].numpy(), os_traj, ti))
            it_res[h].append(audit_predictions_shrimpback(it["x0"].numpy(), it["reps"].numpy(), it_traj, ti))

        # Compute 3D cavity expansion signals at all 6 H6-aligned horizons (2,5,10,20,50,100 ns) from closed-loop ensemble!
        sig_h6 = np.stack([compute_3d_cavity_signals(it["x0"].numpy(), it_traj[:, ti]) for ti in range(1, 7)], axis=1)  # (N, 6, 6)
        cav_signals_by_prot[pid] = sig_h6

    out_summary = {"dynamic_anm_rollout": {}, "backward_3d_to_res7": {}}
    for h in (50, 100):
        print(f"\n--- e05_test Horizon t = {h} ns ({len(ds['test'])} proteins) ---", flush=True)
        out_summary["dynamic_anm_rollout"][f"{h}ns"] = {}
        for name, lst in [("One-Shot (T12M6 MolCasta)", os_res[h]), ("Closed-Loop Dynamic-ANM Rollout", it_res[h])]:
            avg = {k: float(np.mean([r[k] for r in lst])) for k in lst[0]}
            out_summary["dynamic_anm_rollout"][f"{h}ns"][name] = avg
            print(
                f"  [{name:32s}] ProperES={avg['es_landmark']:.3f} | RMSD={avg['rmsd_mean']:.3f}A (min={avg['rmsd_min']:.3f}A) "
                f"| Spread={avg['spread_P']:.2f}/{avg['spread_Y']:.2f} | FLUDEC(int/rig)={avg['fludec_internal_frac']:.2f}/{avg['fludec_rigid_frac']:.2f} "
                f"| OrderGain={avg['order_gain']:.4f} | BondMAE={avg['bond_mae_A']:.3f}A Clash={avg['clashes_lt35']:.1f}",
                flush=True,
            )

    # 2. Backward Feedback: Does ShrimpBack's 3D generated ensemble predict real 100 ns MD `sasa_expose` & `pocket_open`?
    print("\n=== T12M7 Part 2: Backward 3D Ensemble -> Res-7 Phenomenon Signal Audit (e05_test) ===", flush=True)
    _, _, _, _, test_raw, _, _ = load_t6m2_splits(need_train=False)
    for rm, sig_idx, sign in [
        ("sasa_expose", 1, +1.0),   # max packing decrease -> sasa_expose!
        ("sasa_bury", 0, -1.0),     # mean packing increase -> sasa_bury!
        ("pocket_open", 4, +1.0),   # max 8A-loc packing decrease -> pocket_open!
        ("pocket_close", 3, -1.0),  # mean 8A-loc packing increase -> pocket_close!
        ("rot_flip", 5, +1.0),      # ensemble local RMSF -> rot_flip!
    ]:
        ys, scores, prots = [], [], []
        for it in test_raw:
            pid = it["protein"]
            if pid not in cav_signals_by_prot or f"{rm}_res" not in it or len(it[f"{rm}_res"]) == 0:
                continue
            ri = it[f"{rm}_res"].numpy().astype(np.int64)
            y6 = it[f"{rm}_y"].numpy().astype(np.float32)  # (M, 6)
            sc = sign * cav_signals_by_prot[pid][ri, :, sig_idx]  # (M, 6)
            ys.append(y6); scores.append(sc); prots.extend([pid] * len(ri))
        Y = np.concatenate(ys, axis=0)
        S = np.concatenate(scores, axis=0)
        # Zero-shot AUROC & protein-equal AUPRC of pure 3D geometric ensemble signal!
        aucs = [float(roc_auc_score(Y[:, h], S[:, h])) for h in range(6)]
        ap_h6 = float(protein_equal_auprc(Y, _sig(S), prots))
        out_summary["backward_3d_to_res7"][rm] = {"zero_shot_3d_auroc": round(float(np.mean(aucs)), 4), "zero_shot_3d_auprc": round(ap_h6, 4)}
        print(f"  [Zero-Shot 3D Geometry -> {rm:13s}] AUROC={np.mean(aucs):.4f} | AUPRC(H6)={ap_h6:.4f} (pure 3D coordinates, 0 classifier weights!)", flush=True)

    (T12_DIR / "t12m7_closed_loop_results.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\nT12M7 complete in {time.perf_counter()-t0:.1f}s -> t12m7_closed_loop_results.json", flush=True)


if __name__ == "__main__":
    main()
