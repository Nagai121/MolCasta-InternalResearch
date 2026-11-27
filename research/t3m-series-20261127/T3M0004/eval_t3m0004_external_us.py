"""T3M0004 Part B: Zero-tuning external microsecond rescue test on BPTI (490 ns) & Fs peptide (490 ns).

Tests whether MolCasta's Dedicated Dual-Probe MD (150 mM salt screening + weak CA restraint +
340K low-friction sidechain torsion boost + dynamic competition + H-angle + RMSF) + Adaptive Gate
rescues the exact two external us-scale systems where generic GBn2 struggled in T3M0002!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
import torch

ROOT = Path(r"d:\KineScope")
T3M2_DIR = ROOT / "experiments" / "T3M0002"
T3M4_DIR = ROOT / "experiments" / "T3M0004"
PROBE_EXT_CACHE = T3M4_DIR / "ext_probe40_cache"
PROBE_EXT_CACHE.mkdir(parents=True, exist_ok=True)
T3_DF = ROOT / "T3 architecture test" / "dynamic_frontend"
A30 = T3_DF / "autonomous_30m"

sys.path.insert(0, str(T3M2_DIR))
sys.path.insert(0, str(T3M4_DIR))
sys.path.insert(0, str(T3_DF))

from molcasta_probe_md import pick_openmm_platform, run_dual_probe_md
from predict_history_component import sequence_probability
from run_t3m0002 import SYSTEMS, build_single_origin_record, calc_metrics, infer_m01_hb_form, load_m01_model
from train_and_eval_t3m0004 import T3M0004AdaptiveSmoothROD, build_ctx_features

sys.path.insert(0, str(ROOT / "experiments" / "T3M_dense90"))
from run_t3m_dense90 import H6, T90, build_interp_matrix


@torch.no_grad()
def predict_ensemble(folds: list[dict], interp_mat: np.ndarray, X_feat: np.ndarray, X_ctx: np.ndarray, L_static: np.ndarray, L_dyn_base90: np.ndarray, device: torch.device) -> np.ndarray:
    preds = []
    for f in folds:
        m = T3M0004AdaptiveSmoothROD(X_feat.shape[1], X_ctx.shape[1], interp_mat).to(device)
        m.load_state_dict(f["state_dict"])
        m.eval()
        Xf = torch.from_numpy(np.clip((X_feat - f["mu_f"]) / f["sd_f"], -10, 10).astype(np.float32)).to(device)
        Xc = torch.from_numpy(np.clip((X_ctx - f["mu_c"]) / f["sd_c"], -10, 10).astype(np.float32)).to(device)
        Ls = torch.from_numpy(L_static.astype(np.float32)).to(device)
        Ld = torch.from_numpy(L_dyn_base90.astype(np.float32)).to(device)
        preds.append(expit(m(Xf, Xc, Ls, Ld).cpu().numpy()))
    return np.mean(preds, axis=0)  # (N, 90)


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    platform = pick_openmm_platform()
    ck = torch.load(T3M4_DIR / "t3m0004_ensemble.pt", map_location="cpu", weights_only=False)
    interp_mat = ck["interp_mat"]
    cop_2c = tuple(ck["copula_2comp_mean"])
    M_6to90 = build_interp_matrix(H6, T90)

    m01_model, m01_scaler = load_m01_model(device)
    t3m2_preds = np.load(T3M2_DIR / "t3m0002_preds.npz", allow_pickle=True)

    target_systems = [s for s in SYSTEMS if s["name"] in ("bpti", "fs")]
    results = {}

    for sys_cfg in target_systems:
        name = sys_cfg["name"]
        h_ns = sys_cfg["headline_ns"]
        pref = sys_cfg["prefix"]
        z = np.load(sys_cfg["a30_npz"], allow_pickle=True)

        trk_arr = z[f"{pref}{h_ns}_{sys_cfg['track_suffix']}"].astype(str)
        y_head = z[f"{pref}{h_ns}_{sys_cfg['truth_suffix']}"].astype(bool)
        p_t3_static = z[f"{pref}{h_ns}_selected_static"].astype(np.float64)
        p_t3_frozen = z[f"{pref}{h_ns}_frozen_T3"].astype(np.float64)
        p_t3_hist = z[f"{pref}{h_ns}_selected_history"].astype(np.float64)
        p_t3m2_50 = t3m2_preds[f"{name}_p_t3m_50_50"].astype(np.float64)

        seen = []
        for t in trk_arr:
            if t not in seen:
                seen.append(t)

        print(f"\n=== External Rescue Test: {name} ({h_ns} ns, {len(seen)} tracks, N={len(y_head)}) ===", flush=True)
        p40_list, hcos_list, x20_list, nres_list, m01_l6_list = [], [], [], [], []
        times = []

        for trk_name in seen:
            xtc_path = sys_cfg["dir"] / trk_name
            pdb_path = sys_cfg["pdb"] if sys_cfg["pdb"] is not None else (sys_cfg["dir"] / f"{Path(trk_name).stem}.pdb")
            prot_id = f"{name}__{Path(trk_name).stem}"
            rec, _ = build_single_origin_record(prot_id, pdb_path, xtc_path, h_ns)

            # Reuse T3M0002 Stage 1 cache for M01 6-horizon logits
            s1_old = np.load(T3M2_DIR / "stage1_cache" / f"{prot_id}_s1.npz")["hb_form_s1"]
            m01_l6 = infer_m01_hb_form(m01_model, m01_scaler, rec, s1_old, device)

            cf = PROBE_EXT_CACHE / f"{prot_id}_probe40.npz"
            if cf.exists():
                cz = np.load(cf)
                p40 = cz["probe40"]
                hc = cz["origin_h_cos"]
                sec = float(cz["elapsed_s"])
            else:
                res = run_dual_probe_md(
                    pdb_text=rec["pdb_f10_text"],
                    pair_u_res=rec["hb_form_pair_u_res"],
                    pair_aname=rec["hb_form_pair_aname"],
                    d0_ref=rec["hb_form_series"][:, -1].astype(np.float32),
                    prot=prot_id,
                    platform=platform,
                )
                p40 = res["probe40"]
                hc = res["origin_h_cos"]
                sec = res["elapsed_s"]
                np.savez_compressed(cf, probe40=p40, origin_h_cos=hc, elapsed_s=np.float32(sec), max_d0_err=np.float32(res["max_d0_err"]))
            times.append(sec)
            p40_list.append(np.nan_to_num(p40.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))
            hcos_list.append(np.nan_to_num(hc.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))
            x20_list.append(np.nan_to_num(rec["hb_form_X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))
            nres_list.append(np.full(len(p40), rec["n_res"], dtype=np.float32))
            m01_l6_list.append(m01_l6.astype(np.float32))

        probe40 = np.concatenate(p40_list, axis=0)
        origin_h_cos = np.concatenate(hcos_list, axis=0)
        x20 = np.concatenate(x20_list, axis=0)
        n_res_arr = np.concatenate(nres_list, axis=0)
        m01_l6 = np.concatenate(m01_l6_list, axis=0)
        m01_l90 = (m01_l6 @ M_6to90.T).astype(np.float32)

        L_t3 = logit(np.clip(p_t3_frozen, 1e-6, 1 - 1e-6))[:, None].astype(np.float32)
        L_t3_90 = np.broadcast_to(L_t3, m01_l90.shape).astype(np.float32)
        X_ctx = build_ctx_features(probe40, origin_h_cos, x20, n_res_arr)

        X_probe_only = np.column_stack([L_t3, probe40, origin_h_cos, x20]).astype(np.float32)
        X_full_scr = np.column_stack([L_t3, m01_l6, probe40, origin_h_cos, x20]).astype(np.float32)

        p90_probe_only = predict_ensemble(ck["folds_probe_only"], interp_mat, X_probe_only, X_ctx, L_t3, L_t3_90, device)
        p90_full_scr = predict_ensemble(ck["folds_t3m4_scratch"], interp_mat, X_full_scr, X_ctx, L_t3, m01_l90, device)

        # Freeze horizon at 90 ns (index 89) for 490 ns evaluation (matching T3/T3M0002 contract)
        p_probe_90 = p90_probe_only[:, -1]
        p_full_90 = p90_full_scr[:, -1]

        metrics = {
            "T3_static_0ps": calc_metrics(y_head, p_t3_static),
            "T3_obs_1ns_explicit_MD": calc_metrics(y_head, p_t3_hist),
            "T3M0002_generic_GBn2": calc_metrics(y_head, p_t3m2_50),
            "T3M0004_probe40_only": calc_metrics(y_head, p_probe_90),
            "T3M0004_full_scratch": calc_metrics(y_head, p_full_90),
        }

        # 5-step sequence LogLoss (100, 200, 300, 400, 490 ns)
        Y_seq = np.column_stack([z[f"{pref}{s}_{sys_cfg['truth_suffix']}"].astype(np.uint8) for s in sys_cfg["seq_ns"]])
        T_seq = np.array(sys_cfg["seq_ns"], dtype=float)
        P_seq = np.clip(np.broadcast_to(p_full_90[:, None], Y_seq.shape), 1e-6, 1 - 1e-6)
        ll_indep = float(-np.mean(np.log(np.clip(sequence_probability(P_seq, Y_seq, T_seq, (0.0, 0.0, 1.0)), 1e-12, 1.0))))
        ll_2c = float(-np.mean(np.log(np.clip(sequence_probability(P_seq, Y_seq, T_seq, cop_2c), 1e-12, 1.0))))

        results[name] = {
            "mean_dual_probe_s": float(np.mean(times)),
            "headline_metrics": metrics,
            "seq_5step_indep": ll_indep,
            "seq_5step_copula_2comp": ll_2c,
        }
        for mk, mv in metrics.items():
            print(f"  {mk:28s} | AP={mv['auprc']:.4f} | LogL={mv['logloss']:.4f} | Brier={mv['brier']:.4f} | ECE={mv['ece']:.4f}", flush=True)
        print(f"  SEQ 5-step (T3M0004): indep={ll_indep:.4f} -> 2comp_copula={ll_2c:.4f} ({ll_2c-ll_indep:+.4f})", flush=True)

    (T3M4_DIR / "t3m0004_external_us_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nCompleted external BPTI & Fs rescue test in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
