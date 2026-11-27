"""T3M0002 Step 2: Single-structure self-supplied 100 ps Stage 1 MD + M01 Colab-300 3-Stage EGNN
x Frozen T3 Static + Frozen T3 Copula on ALL 5 external microsecond-scale trajectories:
  - FLuc d4-80  (990 ns, 2 tracks, 1,984 pairs)
  - FLuc d4-110 (990 ns, 2 tracks, 1,691 pairs)
  - FLuc d4-150 (990 ns, 2 tracks, 1,245 pairs)
  - BPTI        (490 ns, 5 tracks, 1,365 pairs)
  - Fs peptide  (490 ns, 28 tracks, 1,463 pairs)

ZERO explicit MD history is used by M01 or T3M — ONLY the single 1 ns origin structure!
ZERO parameters are tuned on any external trajectory (both T3 and M01 and copula w=0.1473 are frozen from ATLAS).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import MDAnalysis as mda
from MDAnalysis.lib.mdamath import triclinic_vectors
import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
import torch

ROOT = Path(r"d:\KineScope")
M01_SRC = ROOT / "experiments" / "M01_system1_3stage"
T3_DF = ROOT / "T3 architecture test" / "dynamic_frontend"
A30 = T3_DF / "autonomous_30m"
OUT_DIR = ROOT / "experiments" / "T3M0002"
CACHE_DIR = OUT_DIR / "stage1_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CKPT_PATH = OUT_DIR / "m01_colab300_full_3stage.pt"

sys.path.insert(0, str(M01_SRC))
sys.path.insert(0, str(T3_DF))

from common_rod import (
    MODES,
    build_heavy_atom_graph_data,
    compute_hb_static20,
    mic_dist,
    parse_topology,
)
from model_3stage import MolCasta3StageModel, build_sparse_radius_graph
from predict_history_component import sequence_probability
from stage1_md import pick_openmm_platform, run_stage1_for_record

T3_FROZEN_W = 0.14730676442618876

SYSTEMS = [
    {
        "name": "fluc_80",
        "kind": "fluc",
        "dir": T3_DF / "fluc_input_80",
        "pdb": T3_DF / "fluc_input_80" / "004_em_protein.pdb",
        "a30_npz": A30 / "fluc_80_predictions.npz",
        "headline_ns": 990,
        "seq_ns": [100, 300, 500, 750, 990],
        "prefix": "",
        "truth_suffix": "truth",
        "track_suffix": "trajectory",
    },
    {
        "name": "fluc_110",
        "kind": "fluc",
        "dir": T3_DF / "fluc_input_110",
        "pdb": T3_DF / "fluc_input_110" / "004_em_protein.pdb",
        "a30_npz": A30 / "fluc_110_predictions.npz",
        "headline_ns": 990,
        "seq_ns": [100, 500, 750, 990],
        "prefix": "",
        "truth_suffix": "truth",
        "track_suffix": "trajectory",
    },
    {
        "name": "fluc_150",
        "kind": "fluc",
        "dir": T3_DF / "fluc_input_150",
        "pdb": T3_DF / "fluc_input_150" / "005_em_protein.pdb",
        "a30_npz": A30 / "fluc_150_predictions.npz",
        "headline_ns": 990,
        "seq_ns": [100, 300, 500, 750, 990],
        "prefix": "",
        "truth_suffix": "truth",
        "track_suffix": "trajectory",
    },
    {
        "name": "bpti",
        "kind": "bpti",
        "dir": T3_DF / "bpti_input",
        "pdb": None,  # per-track run{i}.pdb
        "a30_npz": A30 / "bpti_predictions.npz",
        "headline_ns": 490,
        "seq_ns": [100, 200, 300, 400, 490],
        "prefix": "1_",
        "truth_suffix": "labels",
        "track_suffix": "track",
    },
    {
        "name": "fs",
        "kind": "fs",
        "dir": T3_DF / "fs_input",
        "pdb": T3_DF / "fs_input" / "fs-peptide.pdb",
        "a30_npz": A30 / "fs_predictions.npz",
        "headline_ns": 490,
        "seq_ns": [100, 200, 300, 400, 490],
        "prefix": "1_",
        "truth_suffix": "labels",
        "track_suffix": "track",
    },
]


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += (m.sum() / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def calc_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return {
        "auprc": float(average_precision_score(y, pc)),
        "auc": float(roc_auc_score(y, pc)),
        "logloss": float(log_loss(y, pc, labels=[0, 1])),
        "brier": float(brier_score_loss(y, pc)),
        "ece": ece_score(y, pc),
    }


def build_single_origin_record(
    prot_id: str,
    pdb_path: Path,
    xtc_path: Path,
    headline_ns: int,
) -> tuple[dict, np.ndarray]:
    """Build single-structure M01 hb_form record strictly from the 1 ns origin frame."""
    topo = parse_topology(pdb_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = mda.Universe(str(pdb_path), str(xtc_path))
    times = np.array([ts.time for ts in u.trajectory], dtype=float)
    origin_time = times[0] + 1000.0
    origin_idx = int(np.argmin(np.abs(times - origin_time)))
    assert abs(times[origin_idx] - origin_time) <= 20.0, f"{prot_id}: missing 1ns origin"

    ts0 = u.trajectory[origin_idx]
    p0 = ts0.positions.astype(np.float64).copy()
    b0 = (
        triclinic_vectors(ts0.dimensions).astype(np.float64)
        if (ts0.dimensions is not None and ts0.dimensions[0] > 1.0)
        else None
    )

    g = build_heavy_atom_graph_data(u, p0, topo)
    orig_to_heavy = g["orig_to_heavy"]
    orig_u_res, orig_aname = {}, {}
    for u_ri, res in enumerate(u.residues):
        for a in res.atoms:
            orig_u_res[int(a.index)] = u_ri
            orig_aname[int(a.index)] = a.name.strip()

    da, ac = topo["donors"], topo["acceptors"]
    d_at, d_res = da[:, 0], da[:, 1]
    a_at, a_res = ac[:, 0], ac[:, 1]
    dd0 = mic_dist(p0[d_at[:, None]], p0[a_at[None, :]], b0)
    mask = (dd0 > 3.5) & (dd0 <= 6.0) & (d_res[:, None] != a_res[None, :])
    ii, jj = np.where(mask)
    a, b = d_at[ii], a_at[jj]
    m = len(a)

    X20 = compute_hb_static20(p0, b0, topo, ii, jj, dd0)
    d0_vec = dd0[ii, jj].astype(np.float32)

    # Also read headline truth solely to verify 100.00% alignment with T3's saved labels
    target_time = times[origin_idx] + headline_ns * 1000.0
    t_idx = int(np.argmin(np.abs(times - target_time)))
    assert abs(times[t_idx] - target_time) <= 20.0, f"{prot_id}: missing {headline_ns}ns frame"
    ts_t = u.trajectory[t_idx]
    pt = ts_t.positions.astype(np.float64)
    bt = (
        triclinic_vectors(ts_t.dimensions).astype(np.float64)
        if (ts_t.dimensions is not None and ts_t.dimensions[0] > 1.0)
        else None
    )
    y_check = (mic_dist(pt[a], pt[b], bt) <= 3.5).astype(bool)

    rec = {
        "protein": prot_id,
        "n_res": int(topo["n_res"]),
        "heavy_pos": g["heavy_pos"],
        "heavy_atom_id": g["heavy_atom_id"],
        "heavy_res_id": g["heavy_res_id"],
        "heavy_elem_id": g["heavy_elem_id"],
        "heavy_res_idx": g["heavy_res_idx"],
        "node_scalar": g["node_scalar"],
        "topo_res_to_u": np.asarray(topo["u_res_indices"], dtype=np.int32),
        "resnames": np.asarray(topo["resnames"]),
        "pdb_f10_text": g["pdb_f10_text"],
        "hb_form_X": X20.astype(np.float32),
        "hb_form_pair": np.column_stack([a, b]).astype(np.int32),
        "hb_form_pair_heavy": np.column_stack([[orig_to_heavy[int(x)] for x in a], [orig_to_heavy[int(x)] for x in b]]).astype(np.int32),
        "hb_form_pair_u_res": np.column_stack([[orig_u_res[int(x)] for x in a], [orig_u_res[int(x)] for x in b]]).astype(np.int32),
        "hb_form_pair_aname": np.column_stack([[orig_aname[int(x)] for x in a], [orig_aname[int(x)] for x in b]]),
        "hb_form_series": d0_vec[:, None],  # only d0 is read by stage1_md.py
    }
    # Empty placeholders for unused modes so run_stage1_for_record runs unmodified
    for other in ("hb_diss", "ct_form", "ct_diss", "sb_form", "sb_diss"):
        rec[f"{other}_pair"] = np.zeros((0, 2), dtype=np.int32)
        rec[f"{other}_series"] = np.zeros((0, 1), dtype=np.float32)
        if other == "hb_diss":
            rec[f"{other}_pair_u_res"] = np.zeros((0, 2), dtype=np.int32)
            rec[f"{other}_pair_aname"] = np.zeros((0, 2), dtype="<U4")
    return rec, y_check


def load_m01_model(device: torch.device) -> tuple[MolCasta3StageModel, dict]:
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    args = ck["args"]
    model = MolCasta3StageModel(
        arm=ck["arm"],
        hidden_dim=int(args["hidden_dim"]),
        n_layers=int(args["n_layers"]),
    )
    model.load_state_dict(ck["state_dict"])
    model.to(device)
    model.eval()
    return model, ck["feat_scaler"]


@torch.no_grad()
def infer_m01_hb_form(
    model: MolCasta3StageModel,
    scaler: dict,
    rec: dict,
    s1_feats: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    pos = rec["heavy_pos"].astype(np.float32)
    pos = pos - pos.mean(axis=0, keepdims=True)
    res_idx = rec["heavy_res_idx"].astype(np.int64)
    edge_index, edge_meta = build_sparse_radius_graph(pos, res_idx, r_cut=5.5, max_deg=24)

    X = np.nan_to_num(rec["hb_form_X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    s1 = np.nan_to_num(s1_feats.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mu_x, sd_x = scaler["hb_form"]["X"]
    mu_s, sd_s = scaler["hb_form"]["s1"]
    X_t = torch.from_numpy(((X - mu_x) / sd_x).astype(np.float32)).clamp(-10.0, 10.0)
    s1_t = torch.from_numpy(((s1 - mu_s) / sd_s).astype(np.float32)).clamp(-10.0, 10.0)

    batch = {
        "n_res": rec["n_res"],
        "heavy_pos": torch.from_numpy(pos).to(device),
        "heavy_atom_id": torch.from_numpy(rec["heavy_atom_id"].astype(np.int64)).to(device),
        "heavy_res_id": torch.from_numpy(rec["heavy_res_id"].astype(np.int64)).to(device),
        "heavy_elem_id": torch.from_numpy(rec["heavy_elem_id"].astype(np.int64)).to(device),
        "heavy_res_idx": torch.from_numpy(res_idx).to(device),
        "node_scalar": torch.from_numpy(rec["node_scalar"].astype(np.float32)).to(device),
        "edge_index": torch.from_numpy(edge_index).to(device),
        "edge_meta": torch.from_numpy(edge_meta).to(device),
        "hb_form_X": X_t.to(device),
        "hb_form_s1": s1_t.to(device),
        "hb_form_pair_heavy": torch.from_numpy(rec["hb_form_pair_heavy"].astype(np.int64)).to(device),
    }
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        out = model.forward_protein(batch, apply_stage3=True)
    return out["hb_form"]["logits"].float().cpu().numpy()  # (N, 6)


def main():
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    platform = pick_openmm_platform()
    print(f"Device: {device}, OpenMM Platform: {platform.getName()}", flush=True)

    model, scaler = load_m01_model(device)
    all_results = {}
    saved_preds = {}

    for sys_cfg in SYSTEMS:
        name = sys_cfg["name"]
        h_ns = sys_cfg["headline_ns"]
        pref = sys_cfg["prefix"]
        z = np.load(sys_cfg["a30_npz"], allow_pickle=True)

        trk_arr = z[f"{pref}{h_ns}_{sys_cfg['track_suffix']}"].astype(str)
        y_head = z[f"{pref}{h_ns}_{sys_cfg['truth_suffix']}"].astype(bool)
        p_t3_frozen = z[f"{pref}{h_ns}_frozen_T3"].astype(np.float64)
        p_t3_static = z[f"{pref}{h_ns}_selected_static"].astype(np.float64)
        p_t3_hist = z[f"{pref}{h_ns}_selected_history"].astype(np.float64)

        # Preserve exact unique track order in T3 predictions
        seen = []
        for t in trk_arr:
            if t not in seen:
                seen.append(t)

        print(f"\n=== System: {name} (headline={h_ns}ns, {len(seen)} tracks, N={len(y_head)}) ===", flush=True)
        m01_logits_chunks = []
        s1_times = []
        d0_errs = []

        for trk_name in seen:
            mask_t = trk_arr == trk_name
            xtc_path = sys_cfg["dir"] / trk_name
            pdb_path = sys_cfg["pdb"] if sys_cfg["pdb"] is not None else (sys_cfg["dir"] / f"{Path(trk_name).stem}.pdb")
            prot_id = f"{name}__{Path(trk_name).stem}"

            rec, y_check = build_single_origin_record(prot_id, pdb_path, xtc_path, h_ns)
            assert len(y_check) == int(mask_t.sum()), f"{prot_id}: N mismatch {len(y_check)} vs {mask_t.sum()}"
            match_rate = float((y_check == y_head[mask_t]).mean())
            assert match_rate == 1.0, f"{prot_id}: truth mismatch {match_rate}"

            cache_f = CACHE_DIR / f"{prot_id}_s1.npz"
            if cache_f.exists():
                cz = np.load(cache_f)
                s1_feats = cz["hb_form_s1"]
                s1_sec = float(cz["elapsed_sec"])
                d0_err = float(cz["max_d0_err"])
            else:
                s1_out = run_stage1_for_record(
                    rec, n_seeds=2, sim_ps=100.0, snap_ps=10.0,
                    step_fs=4.0, hmr_amu=3.0, minimize_iters=120,
                    platform=platform,
                )
                s1_feats = s1_out["hb_form_s1"]
                s1_sec = float(s1_out["stage1_elapsed_s"])
                d0_err = float(s1_out["stage1_max_d0_err"])
                np.savez_compressed(
                    cache_f,
                    hb_form_s1=s1_feats,
                    hb_form_s1_valid=s1_out["hb_form_s1_valid"],
                    elapsed_sec=np.float32(s1_sec),
                    max_d0_err=np.float32(d0_err),
                )
            s1_times.append(s1_sec)
            d0_errs.append(d0_err)

            logits_6 = infer_m01_hb_form(model, scaler, rec, s1_feats, device)
            m01_logits_chunks.append(logits_6)
            print(f"  {trk_name:46s} | N={len(y_check):4d} | S1={s1_sec:5.1f}s | d0_err={d0_err:.4f}A", flush=True)

        m01_logits_all = np.concatenate(m01_logits_chunks, axis=0)  # (N, 6) for [1,5,10,30,50,90] ns
        m01_l90 = m01_logits_all[:, 5].astype(np.float64)
        p_m01_90 = expit(m01_l90)

        # Pure single-structure T3M (50:50 logit blend of frozen T3 static + M01 90ns, ZERO external tuning!)
        t3_l = logit(np.clip(p_t3_static, 1e-6, 1.0 - 1e-6))
        t3f_l = logit(np.clip(p_t3_frozen, 1e-6, 1.0 - 1e-6))
        p_t3m_static_50 = expit(0.5 * t3_l + 0.5 * m01_l90)
        p_t3m_frozen_50 = expit(0.5 * t3f_l + 0.5 * m01_l90)

        head_metrics = {
            "T3_static_0ps": calc_metrics(y_head, p_t3_static),
            "T3_obs_1ns_explicit_MD": calc_metrics(y_head, p_t3_hist),
            "M01_3stage_self100ps": calc_metrics(y_head, p_m01_90),
            "T3M_self100ps_50_50": calc_metrics(y_head, p_t3m_static_50),
            "T3M_frozenT3_self100ps_50_50": calc_metrics(y_head, p_t3m_frozen_50),
        }

        # Multi-horizon sequence Log Loss (with T3 frozen copula w=0.1473, zero tuning!)
        seq_horizons = []
        seq_y_list, seq_p_t3s_list, seq_p_t3m_list = [], [], []
        for s_ns in sys_cfg["seq_ns"]:
            k_y = f"{pref}{s_ns}_{sys_cfg['truth_suffix']}"
            k_t = f"{pref}{s_ns}_{sys_cfg['track_suffix']}"
            if k_y not in z.files:
                continue
            if len(z[k_y]) != len(y_head) or not np.array_equal(z[k_t].astype(str), trk_arr):
                continue
            seq_horizons.append(float(s_ns))
            seq_y_list.append(z[k_y].astype(np.uint8))
            p_s = z[f"{pref}{s_ns}_selected_static"].astype(np.float64)
            seq_p_t3s_list.append(p_s)
            seq_p_t3m_list.append(expit(0.5 * logit(np.clip(p_s, 1e-6, 1.0 - 1e-6)) + 0.5 * m01_l90))

        seq_eval = {}
        if len(seq_horizons) >= 2:
            Y_seq = np.column_stack(seq_y_list)
            T_seq = np.array(seq_horizons, dtype=float)
            for tag, P_seq in [("T3_static_0ps", np.column_stack(seq_p_t3s_list)), ("T3M_self100ps_50_50", np.column_stack(seq_p_t3m_list))]:
                Pc = np.clip(P_seq, 1e-6, 1.0 - 1e-6)
                ll_indep = float(-np.mean(np.log(np.clip(sequence_probability(Pc, Y_seq, T_seq, (0.0, 0.0, 1.0)), 1e-12, 1.0))))
                ll_cop = float(-np.mean(np.log(np.clip(sequence_probability(Pc, Y_seq, T_seq, (T3_FROZEN_W, 0.0, 1.0)), 1e-12, 1.0))))
                seq_eval[tag] = {
                    "horizons_ns": [int(x) for x in seq_horizons],
                    "seq_logloss_indep": ll_indep,
                    "seq_logloss_copula_01473": ll_cop,
                    "delta_copula": ll_cop - ll_indep,
                }

        all_results[name] = {
            "headline_ns": h_ns,
            "n_tracks": len(seen),
            "n_pairs": int(len(y_head)),
            "mean_stage1_sec_per_track": float(np.mean(s1_times)),
            "max_d0_err_A": float(np.max(d0_errs)),
            "headline_metrics": head_metrics,
            "sequence_copula_eval": seq_eval,
        }
        saved_preds[f"{name}_y"] = y_head
        saved_preds[f"{name}_track"] = trk_arr
        saved_preds[f"{name}_p_t3_static"] = p_t3_static.astype(np.float32)
        saved_preds[f"{name}_p_t3_obs1ns"] = p_t3_hist.astype(np.float32)
        saved_preds[f"{name}_p_m01_90ns"] = p_m01_90.astype(np.float32)
        saved_preds[f"{name}_p_t3m_50_50"] = p_t3m_static_50.astype(np.float32)

        print(f"  --- Headline {name} ({h_ns} ns) ---", flush=True)
        for mk, mv in head_metrics.items():
            print(f"    {mk:30s} | AP={mv['auprc']:.4f} | LogL={mv['logloss']:.4f} | Brier={mv['brier']:.4f} | ECE={mv['ece']:.4f}", flush=True)
        for sk, sv in seq_eval.items():
            print(f"    SEQ {sk:26s} | indep={sv['seq_logloss_indep']:.4f} -> copula(0.147)={sv['seq_logloss_copula_01473']:.4f} ({sv['delta_copula']:+.4f})", flush=True)

    np.savez_compressed(OUT_DIR / "t3m0002_preds.npz", **saved_preds)
    (OUT_DIR / "t3m0002_results.json").write_text(
        json.dumps(
            {
                "experiment": "T3M0002_Step2_SingleStructure_Self100ps_External_us_Benchmark",
                "elapsed_sec": float(time.perf_counter() - t_all),
                "openmm_platform": platform.getName(),
                "device": str(device),
                "systems": all_results,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"\nAll 5 external us-scale benchmarks completed in {time.perf_counter() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
