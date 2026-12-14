"""T12M8 Part A: Comprehensive Angstrom-Unit Benchmark of T12M6 & T12M7 across ALL 6 Predicted Horizons (48 unseen e05_test proteins).

Explicit Coordinate Frame & Alignment Definitions:
  1. Global Frame:
     - Full-protein Kabsch optimal superposition (uniform weights w_i = 1/N, det(R) = +1) using coordlib.kabsch.
     - Global C-alpha RMSD (A), All-pair Residue Distance MAE (A, |i-j|>=2), Global-aligned RMSF MAE (A) & Pearson r.
  2. Local Frame (3 complementary definitions):
     - Local 10A Patch Kabsch RMSD (A): For each residue i, Kabsch-align the spatial neighborhood N_10(i) = {j: d_0(i,j) <= 10 A}
       independently and average patch RMSD over all residues (removes global rigid-domain motion completely).
     - ShrimpBack-InternalResarch FLUDEC Decomposition (A): sqrt(lf_energy) = local internal deformation (A),
       sqrt(df_energy) = domain rigid-body motion (A) on the 8A contact-tree domain partition.
     - Local Contact-Shell Distance MAE (A): pairwise distance MAE restricted to |i-j|>=2 and d_0(i,j) <= 12 A.
  3. Individual Trajectory Error vs Ensemble Reproduction Accuracy:
     - Individual: Mean-RMSD (E_{k,r}), Best-of-K Min-RMSD (K=8 & matched K=2), Individual Pairwise Dist MAE, Local 10A Patch RMSD, FLUDEC (A).
     - Ensemble: Ensemble-Mean Dist Matrix MAE (Global & Local), Ensemble Dist-Std MAE, Ensemble-Mean Structure RMSD,
                 Ensemble Self-Spread RMSD (A), Per-Residue RMSF MAE (A) & Pearson r (Global & Local-10A).
  4. Physical Limit Estimation from Independent MD Replicas (R1, R2, R3):
     - Pairwise replica floor: mean over all 3 unordered pairs (R1,R2), (R1,R3), (R2,R3).
     - Leave-one-replica-out (2 replicas predicting 1 replica, averaged over all 3 splits: {R2,R3}->R1, {R1,R3}->R2, {R1,R2}->R3).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

ROOT = Path(r"d:\KineScope")
T12_DIR = ROOT / "experiments" / "T12_ShrimpBack_Iterative"
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
T10M4_DIR = ROOT / "experiments" / "T10M4_ESM650M_U25"
T11M2_DIR = ROOT / "experiments" / "T11M2_Res7_CausalGraph"
T11M3_DIR = ROOT / "experiments" / "T11M3_MultiRadiusSASA"
SB_COORD = T12_DIR / "shrimpback_ref" / "coordinate" / "impl"
SB_EXT = T12_DIR / "shrimpback_ref" / "coordinate" / "extension" / "impl"
for _p in (T12_DIR, T6M2_DIR, SB_COORD, SB_EXT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import coordlib
import decomp_lib
from train_t6m2_pattern import KNOTS16, linear_interp_weights
from t12m1_extract_and_audit import HORIZONS_NS
from t12m2_train_landmark_gen import physics_project_ca
from t12m4_collective_domain_gen import compute_anm_modes_np
from t12m6_molcasta_to_shrimpback import MolCastaCoupledDomainNet, N_MODES, extract_molcasta_cond_all_horizons


def kabsch_align(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, float]:
    """Align P onto Q with uniform weights, returning (P_aligned, rmsd_A)."""
    w = np.ones(len(P), dtype=np.float64) / len(P)
    res = coordlib.kabsch(P.astype(np.float64), Q.astype(np.float64), w)
    R, msd = res[0], res[2]
    P_al = (P.astype(np.float64) - P.mean(axis=0)) @ R.T + Q.mean(axis=0)
    return P_al, float(np.sqrt(max(float(msd), 0.0)))


def local_patch_rmsd(P: np.ndarray, Q: np.ndarray, patches: list[np.ndarray]) -> float:
    """Mean Kabsch RMSD (A) over per-residue 10A local patches (removes global rigid-domain rotation)."""
    vals = []
    for idx in patches:
        if len(idx) < 4:
            continue
        p_sub, q_sub = P[idx], Q[idx]
        w = np.ones(len(idx), dtype=np.float64) / len(idx)
        msd = coordlib.kabsch(p_sub, q_sub, w)[2]
        vals.append(float(np.sqrt(max(float(msd), 0.0))))
    return float(np.mean(vals)) if vals else 0.0


def pairwise_dist_matrix(X: np.ndarray) -> np.ndarray:
    diff = X[:, None, :] - X[None, :, :]
    return np.sqrt(np.maximum((diff * diff).sum(axis=-1), 0.0))


def compute_rmsf_global_and_local(trajs: np.ndarray, x0: np.ndarray, patches: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-residue Global-aligned RMSF (A) and Local-10A-aligned RMSF (A) across (K, T_pred, N, 3)."""
    K, T, N, _ = trajs.shape
    frames = trajs.reshape(K * T, N, 3).astype(np.float64)
    # Global Kabsch-align every frame to X0
    aligned = np.empty_like(frames)
    for f in range(len(frames)):
        aligned[f], _ = kabsch_align(frames[f], x0)
    mean_pos = aligned.mean(axis=0, keepdims=True)
    rmsf_global = np.sqrt(np.mean(((aligned - mean_pos) ** 2).sum(axis=-1), axis=0))  # (N,)

    # Local 10A patch RMSF: for each residue i, align its 10A patch to X0's patch and measure residue i's fluctuation!
    rmsf_local = np.zeros(N, dtype=np.float64)
    for i, idx in enumerate(patches):
        if len(idx) < 4:
            rmsf_local[i] = rmsf_global[i]
            continue
        loc_pos = int(np.where(idx == i)[0][0])
        q_sub = x0[idx]
        pts_i = np.empty((len(frames), 3), dtype=np.float64)
        for f in range(len(frames)):
            p_al, _ = kabsch_align(frames[f, idx], q_sub)
            pts_i[f] = p_al[loc_pos]
        rmsf_local[i] = float(np.sqrt(np.mean(((pts_i - pts_i.mean(axis=0, keepdims=True)) ** 2).sum(axis=-1))))
    return rmsf_global, rmsf_local


def eval_horizon_metrics(
    P_t: np.ndarray,       # (K, N, 3) predicted samples at horizon t
    Y_t: np.ndarray,       # (M, N, 3) ground-truth MD replicas at horizon t
    x0: np.ndarray,        # (N, 3)
    patches: list[np.ndarray],
    part,
    mask_all: np.ndarray,
    mask_loc: np.ndarray,
) -> dict:
    """Compute BOTH Individual Trajectory Error AND Ensemble Reproduction Accuracy in Angstrom."""
    K, N, _ = P_t.shape
    M = Y_t.shape[0]
    w = np.ones(N, dtype=np.float64) / N
    P64 = P_t.astype(np.float64)
    Y64 = Y_t.astype(np.float64)

    # Distance matrices
    DP = np.stack([pairwise_dist_matrix(P64[k]) for k in range(K)], axis=0)  # (K, N, N)
    DY = np.stack([pairwise_dist_matrix(Y64[r]) for r in range(M)], axis=0)  # (M, N, N)

    # --- 1. INDIVIDUAL TRAJECTORY ERRORS (sample k vs single replica r) ---
    rmsd_mat = np.zeros((K, M), dtype=np.float64)
    loc_rmsd_list, fl_int_list, fl_rig_list = [], [], []
    dmae_all_list, dmae_loc_list = [], []

    for k in range(K):
        for r in range(M):
            _, r_val = kabsch_align(P64[k], Y64[r])
            rmsd_mat[k, r] = r_val
            dmae_all_list.append(float(np.mean(np.abs(DP[k][mask_all] - DY[r][mask_all]))))
            dmae_loc_list.append(float(np.mean(np.abs(DP[k][mask_loc] - DY[r][mask_loc]))))
            fl = decomp_lib.fludec_accounting(P64[k], Y64[r], w, part)
            fl_int_list.append(float(np.sqrt(max(float(fl["lf_energy"]), 0.0))))
            fl_rig_list.append(float(np.sqrt(max(float(fl["df_energy"]), 0.0))))
            # Compute local 10A patch RMSD on first 2 samples x all replicas (fast & unbiased!)
            if k < 2:
                loc_rmsd_list.append(local_patch_rmsd(P64[k], Y64[r], patches))

    indiv_rmsd_mean = float(rmsd_mat.mean())
    indiv_rmsd_min_all = float(rmsd_mat.min(axis=0).mean())  # mean over true replicas of best-of-K!
    indiv_rmsd_min_k2 = float(rmsd_mat[:min(2, K)].min(axis=0).mean())  # matched K=2 best-of-2!

    # --- 2. ENSEMBLE REPRODUCTION ACCURACY ---
    DP_mean = DP.mean(axis=0)
    DY_mean = DY.mean(axis=0)
    ens_dmae_all = float(np.mean(np.abs(DP_mean[mask_all] - DY_mean[mask_all])))
    ens_dmae_loc = float(np.mean(np.abs(DP_mean[mask_loc] - DY_mean[mask_loc])))

    DP_std = DP.std(axis=0, ddof=1) if K > 1 else np.zeros((N, N), dtype=np.float64)
    DY_std = DY.std(axis=0, ddof=1) if M > 1 else np.zeros((N, N), dtype=np.float64)
    ens_dstd_mae_all = float(np.mean(np.abs(DP_std[mask_all] - DY_std[mask_all])))
    ens_dstd_mae_loc = float(np.mean(np.abs(DP_std[mask_loc] - DY_std[mask_loc])))

    # Ensemble-mean aligned structure RMSD (align all samples to X0, average, compare to aligned Y mean)
    P_al_mean = np.mean([kabsch_align(P64[k], x0)[0] for k in range(K)], axis=0)
    Y_al_mean = np.mean([kabsch_align(Y64[r], x0)[0] for r in range(M)], axis=0)
    _, ens_mean_struct_rmsd = kabsch_align(P_al_mean, Y_al_mean)
    ens_mean_local_rmsd = local_patch_rmsd(P_al_mean, Y_al_mean, patches)

    # Self-spread RMSD (A) inside predicted ensemble
    if K > 1:
        sp_vals = [kabsch_align(P64[i], P64[j])[1] for i in range(K) for j in range(i + 1, K)]
        self_spread_rmsd = float(np.mean(sp_vals))
    else:
        self_spread_rmsd = 0.0

    return {
        "indiv_global_rmsd_mean": indiv_rmsd_mean,
        "indiv_global_rmsd_minK": indiv_rmsd_min_all,
        "indiv_global_rmsd_minK2": indiv_rmsd_min_k2,
        "indiv_local10_rmsd": float(np.mean(loc_rmsd_list)),
        "indiv_fludec_internal_A": float(np.mean(fl_int_list)),
        "indiv_fludec_rigid_A": float(np.mean(fl_rig_list)),
        "indiv_dist_mae_all": float(np.mean(dmae_all_list)),
        "indiv_dist_mae_loc12": float(np.mean(dmae_loc_list)),
        "ens_mean_dist_mae_all": ens_dmae_all,
        "ens_mean_dist_mae_loc12": ens_dmae_loc,
        "ens_std_dist_mae_all": ens_dstd_mae_all,
        "ens_std_dist_mae_loc12": ens_dstd_mae_loc,
        "ens_mean_struct_rmsd": ens_mean_struct_rmsd,
        "ens_mean_local10_rmsd": ens_mean_local_rmsd,
        "ens_self_spread_rmsd": self_spread_rmsd,
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(20261901); np.random.seed(20261901)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = torch.load(T12_DIR / "t12m6_e05_coupled_dataset.pt", map_location="cpu", weights_only=False)
    test_items = ds["test"]
    print(f"=== T12M8 Part A: Comprehensive Angstrom Benchmark ({len(test_items)} unseen e05_test proteins, ALL 6 horizons) ===", flush=True)

    # Load Base_ANM24 and MolCastaCoupled
    m_base = MolCastaCoupledDomainNet(d=128, n_modes=N_MODES, d_z=32, cond_dim=110, use_molcasta=False, dropout=0.0).to(device).eval()
    m_base.load_state_dict(torch.load(T12_DIR / "T12M6_Base_ANM24.pt", map_location="cpu", weights_only=False)["state_dict"])

    m_mc = MolCastaCoupledDomainNet(d=128, n_modes=N_MODES, d_z=32, cond_dim=110, use_molcasta=True, dropout=0.0).to(device).eval()
    m_mc.load_state_dict(torch.load(T12_DIR / "T12M6_MolCastaCoupled.pt", map_location="cpu", weights_only=False)["state_dict"])

    k16_te = torch.load(T11M2_DIR / "k16_causal_test.pt", map_location="cpu", weights_only=False)
    esm_d = torch.load(T10M4_DIR / "esm2_650m_1d2d_cache.pt", map_location="cpu", weights_only=False)
    sasa42_d = torch.load(T11M3_DIR / "sasa_geom42_cache.pt", map_location="cpu", weights_only=False)
    ih_mat = linear_interp_weights(np.asarray(HORIZONS_NS, dtype=np.float64), KNOTS16)

    METHODS = ["Static_X0", "MD_Replicas", "Base_ANM24", "MolCastaCoupled", "ClosedLoop_DynANM"]
    PRED_HORIZONS = [(1, "2ns"), (2, "5ns"), (3, "10ns"), (4, "20ns"), (5, "50ns"), (6, "100ns")]
    K = 8

    per_h = {m: {h: [] for _, h in PRED_HORIZONS} for m in METHODS}
    rmsf_res = {m: [] for m in METHODS}

    for idx_p, it in enumerate(test_items, 1):
        pid = it["protein"]
        n_res = int(it["n_res"])
        x0_np = it["x0"].numpy().astype(np.float64)
        reps_np = it["reps"].numpy().astype(np.float64)  # (3, 7, N, 3)
        x0_t = it["x0"].to(device); aa_t = it["aa_ids"].to(device)

        # Precompute masks, 10A patches, and FLUDEC contact-tree partition ONCE on X0
        d0 = pairwise_dist_matrix(x0_np)
        idx = np.arange(n_res)
        seq_ok = np.abs(idx[:, None] - idx[None, :]) >= 2
        tri_u = np.triu(np.ones((n_res, n_res), dtype=bool), k=1)
        mask_all = seq_ok & tri_u
        mask_loc = mask_all & (d0 <= 12.0)
        patches = [np.where(d0[i] <= 10.0)[0] for i in range(n_res)]
        w = np.ones(n_res, dtype=np.float64) / n_res
        tree = decomp_lib.build_contact_tree(x0_np, w=w, cutoff=8.0)
        part = decomp_lib.partition_by_size(tree, max_size=max(20, n_res // 4))

        # Generate trajectories for all methods: shape (K, 7, N, 3)
        mc_all = extract_molcasta_cond_all_horizons(pid, n_res, k16_te[pid], esm_d, sasa42_d, ih_mat).to(device)
        m0_np, isq0_np = compute_anm_modes_np(x0_np, N_MODES)
        m0, isq0 = torch.from_numpy(m0_np).to(device), torch.from_numpy(isq0_np).to(device)

        traj_static = np.broadcast_to(x0_np[None, None, :, :], (1, 7, n_res, 3)).copy()
        traj_base = np.empty((K, 7, n_res, 3), dtype=np.float32); traj_base[:, 0] = x0_np[None]
        traj_mc = np.empty((K, 7, n_res, 3), dtype=np.float32); traj_mc[:, 0] = x0_np[None]

        with torch.no_grad():
            for ti in range(1, 7):
                traj_base[:, ti] = m_base(x0_t, aa_t, m0, isq0, dt_ns=HORIZONS_NS[ti], mc_cond=None, n_samples=K, stochastic=True).cpu().numpy()
                traj_mc[:, ti] = m_mc(x0_t, aa_t, m0, isq0, dt_ns=HORIZONS_NS[ti], mc_cond=mc_all[ti], n_samples=K, stochastic=True).cpu().numpy()

        # Closed-Loop Dynamic-ANM Rollout across ALL horizons:
        # 0->2, 0->5, 0->10 -> [proj+ANM24] -> 20 -> [proj+ANM24] -> 50 -> [proj+ANM24] -> 100
        traj_cl = traj_mc.copy()
        cur10 = physics_project_ca(torch.from_numpy(traj_mc[:, 3]).to(device), x0_t, n_steps=15, lr=0.06)
        s20, s50, s100 = [], [], []
        for k in range(K):
            # 10 -> 20 ns
            mk1, ik1 = compute_anm_modes_np(cur10[k].cpu().numpy().astype(np.float64), N_MODES)
            with torch.no_grad():
                x20 = m_mc(cur10[k], aa_t, torch.from_numpy(mk1).to(device), torch.from_numpy(ik1).to(device), dt_ns=10.0, mc_cond=mc_all[4], n_samples=1, stochastic=True)
            x20 = physics_project_ca(x20, x0_t, n_steps=15, lr=0.06)[0]
            s20.append(x20.cpu().numpy())

            # 20 -> 50 ns
            mk2, ik2 = compute_anm_modes_np(x20.cpu().numpy().astype(np.float64), N_MODES)
            with torch.no_grad():
                x50 = m_mc(x20, aa_t, torch.from_numpy(mk2).to(device), torch.from_numpy(ik2).to(device), dt_ns=30.0, mc_cond=mc_all[5], n_samples=1, stochastic=True)
            x50 = physics_project_ca(x50, x0_t, n_steps=15, lr=0.06)[0]
            s50.append(x50.cpu().numpy())

            # 50 -> 100 ns
            mk3, ik3 = compute_anm_modes_np(x50.cpu().numpy().astype(np.float64), N_MODES)
            with torch.no_grad():
                x100 = m_mc(x50, aa_t, torch.from_numpy(mk3).to(device), torch.from_numpy(ik3).to(device), dt_ns=50.0, mc_cond=mc_all[6], n_samples=1, stochastic=True)
            x100 = physics_project_ca(x100, x0_t, n_steps=15, lr=0.06)[0]
            s100.append(x100.cpu().numpy())

        traj_cl[:, 4] = np.stack(s20, axis=0)
        traj_cl[:, 5] = np.stack(s50, axis=0)
        traj_cl[:, 6] = np.stack(s100, axis=0)

        # Evaluate ALL 6 horizons for Static, Base_ANM24, MolCastaCoupled, ClosedLoop_DynANM
        for ti, h_lbl in PRED_HORIZONS:
            Y_t = reps_np[:, ti]  # (3, N, 3)
            for m_name, tr in [
                ("Static_X0", traj_static),
                ("Base_ANM24", traj_base),
                ("MolCastaCoupled", traj_mc),
                ("ClosedLoop_DynANM", traj_cl),
            ]:
                per_h[m_name][h_lbl].append(eval_horizon_metrics(tr[:, ti], Y_t, x0_np, patches, part, mask_all, mask_loc))

            # Independent MD Replicas: leave-one-replica-out (2 replicas vs 1 replica, averaged over all 3 splits!)
            rep_splits = []
            for hold in range(3):
                others = [r for r in range(3) if r != hold]
                rep_splits.append(eval_horizon_metrics(Y_t[others], Y_t[hold:hold + 1], x0_np, patches, part, mask_all, mask_loc))
            per_h["MD_Replicas"][h_lbl].append({k: float(np.mean([s[k] for s in rep_splits])) for k in rep_splits[0]})

        # Per-residue RMSF (across all 6 predicted horizons [2..100 ns] x K samples) vs 3-replica MD!
        rmsf_md_g, rmsf_md_l = compute_rmsf_global_and_local(reps_np[:, 1:], x0_np, patches)
        # MD Replica-to-Replica RMSF floor: leave-one-replica-out
        r_g_mae, r_l_mae, r_g_corr, r_l_corr = [], [], [], []
        for hold in range(3):
            others = [r for r in range(3) if r != hold]
            g_o, l_o = compute_rmsf_global_and_local(reps_np[others, 1:], x0_np, patches)
            g_h, l_h = compute_rmsf_global_and_local(reps_np[hold:hold + 1, 1:], x0_np, patches)
            r_g_mae.append(float(np.mean(np.abs(g_o - g_h))))
            r_l_mae.append(float(np.mean(np.abs(l_o - l_h))))
            r_g_corr.append(float(np.corrcoef(g_o, g_h)[0, 1]) if np.std(g_o) > 1e-6 and np.std(g_h) > 1e-6 else 0.0)
            r_l_corr.append(float(np.corrcoef(l_o, l_h)[0, 1]) if np.std(l_o) > 1e-6 and np.std(l_h) > 1e-6 else 0.0)
        rmsf_res["MD_Replicas"].append({
            "global_rmsf_mae_A": float(np.mean(r_g_mae)), "local10_rmsf_mae_A": float(np.mean(r_l_mae)),
            "global_rmsf_r": float(np.mean(r_g_corr)), "local10_rmsf_r": float(np.mean(r_l_corr)),
            "true_global_rmsf_mean_A": float(rmsf_md_g.mean()), "pred_global_rmsf_mean_A": float(rmsf_md_g.mean()),
        })

        for m_name, tr in [
            ("Static_X0", traj_static),
            ("Base_ANM24", traj_base),
            ("MolCastaCoupled", traj_mc),
            ("ClosedLoop_DynANM", traj_cl),
        ]:
            pg, pl = compute_rmsf_global_and_local(tr[:, 1:], x0_np, patches)
            rg = float(np.corrcoef(pg, rmsf_md_g)[0, 1]) if np.std(pg) > 1e-6 and np.std(rmsf_md_g) > 1e-6 else 0.0
            rl = float(np.corrcoef(pl, rmsf_md_l)[0, 1]) if np.std(pl) > 1e-6 and np.std(rmsf_md_l) > 1e-6 else 0.0
            rmsf_res[m_name].append({
                "global_rmsf_mae_A": float(np.mean(np.abs(pg - rmsf_md_g))),
                "local10_rmsf_mae_A": float(np.mean(np.abs(pl - rmsf_md_l))),
                "global_rmsf_r": rg, "local10_rmsf_r": rl,
                "true_global_rmsf_mean_A": float(rmsf_md_g.mean()),
                "pred_global_rmsf_mean_A": float(pg.mean()),
            })

        if idx_p % 12 == 0 or idx_p == len(test_items):
            print(f"  Evaluated {idx_p}/{len(test_items)} proteins ({time.perf_counter()-t0:.1f}s)...", flush=True)

    # Aggregate across all 48 proteins (protein-equal mean)
    agg = {"n_proteins": len(test_items), "horizons": {}, "mean_all_6_horizons": {}, "rmsf": {}}
    for _, h_lbl in PRED_HORIZONS:
        agg["horizons"][h_lbl] = {}
        print(f"\n=== Horizon t = {h_lbl} (48 unseen proteins, Angstrom) ===", flush=True)
        for m in METHODS:
            keys = list(per_h[m][h_lbl][0].keys())
            d = {k: round(float(np.mean([x[k] for x in per_h[m][h_lbl]])), 4) for k in keys}
            agg["horizons"][h_lbl][m] = d
            print(
                f"  [{m:18s}] INDIV: GlobRMSD={d['indiv_global_rmsd_mean']:.3f} (minK={d['indiv_global_rmsd_minK']:.3f}, minK2={d['indiv_global_rmsd_minK2']:.3f}) "
                f"Loc10={d['indiv_local10_rmsd']:.3f} FLUDEC(int/rig)={d['indiv_fludec_internal_A']:.3f}/{d['indiv_fludec_rigid_A']:.3f} "
                f"dMAE(all/loc)={d['indiv_dist_mae_all']:.3f}/{d['indiv_dist_mae_loc12']:.3f} | "
                f"ENS: MeanDistMAE={d['ens_mean_dist_mae_all']:.3f}/{d['ens_mean_dist_mae_loc12']:.3f} "
                f"StdDistMAE={d['ens_std_dist_mae_all']:.3f} Spread={d['ens_self_spread_rmsd']:.3f}A",
                flush=True,
            )

    print("\n=== MEAN ACROSS ALL 6 HORIZONS (2, 5, 10, 20, 50, 100 ns) ===", flush=True)
    for m in METHODS:
        keys = list(agg["horizons"]["2ns"][m].keys())
        d = {k: round(float(np.mean([agg["horizons"][h][m][k] for _, h in PRED_HORIZONS])), 4) for k in keys}
        agg["mean_all_6_horizons"][m] = d
        print(
            f"  [{m:18s}] INDIV: GlobRMSD={d['indiv_global_rmsd_mean']:.3f} (minK={d['indiv_global_rmsd_minK']:.3f}, minK2={d['indiv_global_rmsd_minK2']:.3f}) "
            f"Loc10={d['indiv_local10_rmsd']:.3f} FLUDEC(int/rig)={d['indiv_fludec_internal_A']:.3f}/{d['indiv_fludec_rigid_A']:.3f} "
            f"dMAE(all/loc)={d['indiv_dist_mae_all']:.3f}/{d['indiv_dist_mae_loc12']:.3f} | "
            f"ENS: MeanDistMAE={d['ens_mean_dist_mae_all']:.3f}/{d['ens_mean_dist_mae_loc12']:.3f} "
            f"StdDistMAE={d['ens_std_dist_mae_all']:.3f} Spread={d['ens_self_spread_rmsd']:.3f}A",
            flush=True,
        )

    print("\n=== PER-RESIDUE RMSF (2-100 ns, 48 unseen proteins, Angstrom) ===", flush=True)
    for m in METHODS:
        keys = list(rmsf_res[m][0].keys())
        d = {k: round(float(np.mean([x[k] for x in rmsf_res[m]])), 4) for k in keys}
        agg["rmsf"][m] = d
        print(
            f"  [{m:18s}] GlobalRMSF_MAE={d['global_rmsf_mae_A']:.3f}A (r={d['global_rmsf_r']:.3f}) | "
            f"Local10RMSF_MAE={d['local10_rmsf_mae_A']:.3f}A (r={d['local10_rmsf_r']:.3f}) | "
            f"MeanRMSF(Pred/True)={d['pred_global_rmsf_mean_A']:.3f}/{d['true_global_rmsf_mean_A']:.3f}A",
            flush=True,
        )

    out_path = T12_DIR / "t12m8_angstrom_benchmark.json"
    out_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
