"""T3M0004: Train & Evaluate Dedicated Dual-Probe MD (Probe-40 + H-Angle + Dynamic Competition + RMSF)
+ Adaptive Context Gate + Smooth-8 Dense-90 ROD + 2-Component Copula.

Evaluates strictly via protein-grouped 5-fold OOF CV on all 49 E05 proteins (32,758 pairs x 90 horizons)
AND on T3's strict unseen 22-protein subset, directly head-to-head against T3M-dense90!
Also saves the 5-fold ensemble checkpoint (t3m0004_probe_ensemble.pt) for zero-tuning transfer
to external microsecond trajectories (BPTI 490 ns & Fs peptide 490 ns).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"d:\KineScope")
E05_PACK = ROOT / "experiments" / "M01_system1_3stage" / "e05_test_pack" / "base" / "e05_test"
T3M1_PREDS = ROOT / "experiments" / "T3M0001" / "t3m0001_hb_form_e05_preds.npz"
DENSE90_CACHE = ROOT / "experiments" / "T3M_dense90" / "e05_49_y90_and_x20.npz"
PROBE_CACHE = ROOT / "experiments" / "T3M0004" / "e05_probe40_cache"
T3_DIR = ROOT / "T3 architecture test"
OUT_DIR = ROOT / "experiments" / "T3M0004"

sys.path.insert(0, str(ROOT / "experiments" / "T3M_dense90"))
sys.path.insert(0, str(T3_DIR))

from run_t3m_dense90 import H6, KNOTS8, T90, build_interp_matrix, eval_90pt_marginals, eval_copula_90, fit_copula_params


class T3M0004AdaptiveSmoothROD(nn.Module):
    """Feature-level fusion of T3 static + Dedicated Dual-Probe-40 + Origin H-angle + M01 EGNN
    with an Uncertainty/Chain-Length/RMSF Adaptive Gate and Smooth-8 Dense-90 ROD output.
    """

    def __init__(self, feat_dim: int, ctx_dim: int, interp_mat: np.ndarray, hidden: int = 96):
        super().__init__()
        n_knots = interp_mat.shape[1]
        self.register_buffer("interp_mat", torch.from_numpy(interp_mat))  # (90, 8)
        self.dyn_net = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(hidden, n_knots),
        )
        # Adaptive gate conditioned on [n_res, d0, seed_std_A/B, rmsf_A/B, comp_margin_A/B, origin_h_cos]
        self.gate_net = nn.Sequential(
            nn.LayerNorm(ctx_dim),
            nn.Linear(ctx_dim, 32),
            nn.SiLU(),
            nn.Linear(32, n_knots),
        )
        # Initialize gate near 0.5 and residual near 0 for rock-solid convergence
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)
        nn.init.zeros_(self.dyn_net[-1].weight)
        nn.init.zeros_(self.dyn_net[-1].bias)

        self.static_scale = nn.Parameter(torch.ones(1))
        self.static_bias = nn.Parameter(torch.zeros(1))
        self.dyn_scale = nn.Parameter(torch.ones(1))

    def forward(self, x_feat: torch.Tensor, x_ctx: torch.Tensor, l_static: torch.Tensor, l_dyn_base90: torch.Tensor) -> torch.Tensor:
        # l_static: (B, 1), l_dyn_base90: (B, 90)
        delta_k = self.dyn_net(x_feat)  # (B, 8)
        delta_90 = delta_k @ self.interp_mat.T  # (B, 90)
        g_k = torch.sigmoid(self.gate_net(x_ctx))  # (B, 8)
        g_90 = g_k @ self.interp_mat.T  # (B, 90)
        static_term = self.static_scale * l_static + self.static_bias
        dyn_term = self.dyn_scale * l_dyn_base90 + delta_90
        return (1.0 - g_90) * static_term + g_90 * dyn_term


def build_ctx_features(probe40: np.ndarray, origin_h_cos: np.ndarray, x20: np.ndarray, n_res_arr: np.ndarray) -> np.ndarray:
    """9-dim adaptive gate context: [log(n_res), d0, seed_std_A, seed_std_B, rmsf_A_sum, rmsf_B_sum, comp_A_margin, comp_B_margin, origin_h_cos]."""
    return np.column_stack([
        np.log1p(n_res_arr) / 5.0,
        x20[:, 0],                     # d0
        probe40[:, 9],                 # seed_std_A
        probe40[:, 20],                # seed_std_B
        probe40[:, 36] + probe40[:, 37],  # rmsf_A sum
        probe40[:, 38] + probe40[:, 39],  # rmsf_B sum
        probe40[:, 28],                # comp_A pair_occ - max_comp
        probe40[:, 31],                # comp_B pair_occ - max_comp
        origin_h_cos,                  # origin cos(D-H...A)
    ]).astype(np.float32)


def train_oof_t3m0004(
    X_feat: np.ndarray,
    X_ctx: np.ndarray,
    L_static: np.ndarray,
    L_dyn_base90: np.ndarray,
    y90: np.ndarray,
    groups: np.ndarray,
    interp_mat: np.ndarray,
    device: torch.device,
    epochs: int = 45,
    lr: float = 1.8e-3,
    wd: float = 2e-3,
    seed: int = 20261127,
) -> tuple[np.ndarray, list[dict]]:
    gkf = GroupKFold(n_splits=5)
    oof_logits = np.zeros_like(L_dyn_base90, dtype=np.float32)
    saved_folds = []

    for fold, (tr, va) in enumerate(gkf.split(X_feat, y90[:, 0], groups)):
        torch.manual_seed(seed + fold)
        mu_f = X_feat[tr].mean(axis=0, keepdims=True)
        sd_f = np.maximum(X_feat[tr].std(axis=0, keepdims=True), 1e-4)
        mu_c = X_ctx[tr].mean(axis=0, keepdims=True)
        sd_c = np.maximum(X_ctx[tr].std(axis=0, keepdims=True), 1e-4)

        Xf_tr = torch.from_numpy(np.clip((X_feat[tr] - mu_f) / sd_f, -10, 10).astype(np.float32)).to(device)
        Xc_tr = torch.from_numpy(np.clip((X_ctx[tr] - mu_c) / sd_c, -10, 10).astype(np.float32)).to(device)
        Ls_tr = torch.from_numpy(L_static[tr].astype(np.float32)).to(device)
        Ld_tr = torch.from_numpy(L_dyn_base90[tr].astype(np.float32)).to(device)
        Y_tr = torch.from_numpy(y90[tr].astype(np.float32)).to(device)

        Xf_va = torch.from_numpy(np.clip((X_feat[va] - mu_f) / sd_f, -10, 10).astype(np.float32)).to(device)
        Xc_va = torch.from_numpy(np.clip((X_ctx[va] - mu_c) / sd_c, -10, 10).astype(np.float32)).to(device)
        Ls_va = torch.from_numpy(L_static[va].astype(np.float32)).to(device)
        Ld_va = torch.from_numpy(L_dyn_base90[va].astype(np.float32)).to(device)

        model = T3M0004AdaptiveSmoothROD(X_feat.shape[1], X_ctx.shape[1], interp_mat).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        n_tr = len(tr)
        bs = 2048
        model.train()
        for ep in range(epochs):
            perm = torch.randperm(n_tr, device=device)
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
                opt.zero_grad(set_to_none=True)
                out = model(Xf_tr[idx], Xc_tr[idx], Ls_tr[idx], Ld_tr[idx])
                loss = F.binary_cross_entropy_with_logits(out, Y_tr[idx])
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            oof_logits[va] = model(Xf_va, Xc_va, Ls_va, Ld_va).cpu().numpy()

        saved_folds.append({
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "mu_f": mu_f.astype(np.float32),
            "sd_f": sd_f.astype(np.float32),
            "mu_c": mu_c.astype(np.float32),
            "sd_c": sd_c.astype(np.float32),
        })
    return oof_logits, saved_folds


def paired_boot_90(y90: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, groups: np.ndarray, n_boot: int = 300, seed: int = 20261127) -> dict:
    """Protein-clustered paired bootstrap on 10-point strided 1..90 ns macro AUPRC (1,10,20,...,90 ns)."""
    rng = np.random.default_rng(seed)
    cols = [0, 4, 9, 19, 29, 49, 69, 89]
    prots = np.unique(groups)
    pidx = [np.where(groups == g)[0] for g in prots]
    n_p = len(prots)
    deltas = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        pick = rng.integers(0, n_p, size=n_p)
        idx = np.concatenate([pidx[j] for j in pick])
        ya, pa, pb = y90[idx], p_a[idx], p_b[idx]
        da = np.mean([average_precision_score(ya[:, c], pa[:, c]) for c in cols])
        db = np.mean([average_precision_score(ya[:, c], pb[:, c]) for c in cols])
        deltas[i] = da - db
    return {
        "mean_delta": float(deltas.mean()),
        "ci95_low": float(np.percentile(deltas, 2.5)),
        "ci95_high": float(np.percentile(deltas, 97.5)),
        "p_positive": float((deltas > 0).mean()),
    }


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== T3M0004 Training & Evaluation (Dedicated Dual-Probe-40 + H-Angle + Adaptive Gate + Smooth-8 Dense-90) on {device} ===", flush=True)

    tz = np.load(T3M1_PREDS, allow_pickle=True)
    prots_arr = tz["prot"].astype(str)
    prots_ordered = []
    for p in prots_arr:
        if p not in prots_ordered:
            prots_ordered.append(p)

    dz = np.load(DENSE90_CACHE)
    y90 = dz["y90"].astype(np.uint8)
    x20 = np.nan_to_num(dz["x20"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # Load Probe-40 + origin_h_cos + n_res in exact protein order
    p40_chunks, hcos_chunks, nres_chunks = [], [], []
    for prot in prots_ordered:
        pz = np.load(PROBE_CACHE / f"{prot}.npz")
        ez = np.load(E05_PACK / f"{prot}.npz")
        n_res = int(ez["n_res"])
        p40 = np.nan_to_num(pz["probe40"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        hc = np.nan_to_num(pz["origin_h_cos"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        p40_chunks.append(p40)
        hcos_chunks.append(hc)
        nres_chunks.append(np.full(len(p40), n_res, dtype=np.float32))
    probe40 = np.concatenate(p40_chunks, axis=0)
    origin_h_cos = np.concatenate(hcos_chunks, axis=0)
    n_res_arr = np.concatenate(nres_chunks, axis=0)
    assert len(probe40) == len(y90), f"Mismatch: {len(probe40)} vs {len(y90)}"

    L_t3_scr = logit(np.clip(tz["p_t3_scratch"].astype(np.float64), 1e-6, 1 - 1e-6))[:, 0:1].astype(np.float32)
    L_t3_mix = logit(np.clip(tz["p_t3_mix"].astype(np.float64), 1e-6, 1 - 1e-6))[:, 0:1].astype(np.float32)
    L_m01_6 = logit(np.clip(tz["p_m01_3stage"].astype(np.float64), 1e-6, 1 - 1e-6)).astype(np.float32)

    M_6to90 = build_interp_matrix(H6, T90)
    M_8to90 = build_interp_matrix(KNOTS8, T90)
    L_m01_90 = (L_m01_6 @ M_6to90.T).astype(np.float32)
    L_t3_scr_90 = np.broadcast_to(L_t3_scr, y90.shape).astype(np.float32)

    X_ctx = build_ctx_features(probe40, origin_h_cos, x20, n_res_arr)

    # Feature sets for clean ablation:
    # 1. T3M-dense90 baseline (old generic GBn2 M01 + T3 + X20, NO Probe-40, NO H-angle, NO Adaptive Gate)
    # 2. T3M0004_probe40_only (T3_scratch + Dedicated Dual-Probe-40 + H-angle + X20, NO old M01 at all!)
    # 3. T3M0004_full_scratch (T3_scratch + M01 EGNN + Dedicated Dual-Probe-40 + H-angle + X20 + Adaptive Gate)
    # 4. T3M0004_full_with2007 (T3_mix + M01 EGNN + Dedicated Dual-Probe-40 + H-angle + X20 + Adaptive Gate)
    X_probe_only = np.column_stack([L_t3_scr, probe40, origin_h_cos, x20]).astype(np.float32)
    X_full_scr = np.column_stack([L_t3_scr, L_m01_6, probe40, origin_h_cos, x20]).astype(np.float32)
    X_full_2007 = np.column_stack([L_t3_mix, L_t3_scr, L_m01_6, probe40, origin_h_cos, x20]).astype(np.float32)

    print("\n--- [Part 1] Training 5-fold Protein-Grouped OOF T3M0004 Models ---", flush=True)
    L_probe_only, folds_probe_only = train_oof_t3m0004(
        X_probe_only, X_ctx, L_t3_scr, L_t3_scr_90, y90, prots_arr, M_8to90, device
    )
    L_t3m4_scr, folds_t3m4_scr = train_oof_t3m0004(
        X_full_scr, X_ctx, L_t3_scr, L_m01_90, y90, prots_arr, M_8to90, device
    )
    L_t3m4_full, folds_t3m4_full = train_oof_t3m0004(
        X_full_2007, X_ctx, L_t3_mix, L_m01_90, y90, prots_arr, M_8to90, device
    )

    # Also reproduce exact T3M-dense90 baseline on identical folds for paired bootstrap
    from run_t3m_dense90 import train_oof_dense90
    base_scr_90 = ((0.5 * L_t3_scr + 0.5 * L_m01_6) @ M_6to90.T).astype(np.float32)
    X_d90 = np.column_stack([L_t3_scr, L_m01_6, x20]).astype(np.float32)
    L_d90_scr = train_oof_dense90(X_d90, base_scr_90, y90, prots_arr, "smooth8", M_8to90, device)

    p_models = {
        "T3_scratch_0ps": np.broadcast_to(expit(L_t3_scr), y90.shape),
        "T3M_dense90_scratch_baseline": expit(L_d90_scr),
        "T3M0004_probe40_only_noM01": expit(L_probe_only),
        "T3M0004_full_scratch_no2007": expit(L_t3m4_scr),
        "T3M0004_full_with2007": expit(L_t3m4_full),
    }

    # Strict unseen 22-protein mask (matching T3 & T3M0001)
    from train_t3i0001 import PRIOR, roster
    prior_dir = PRIOR / "runs/hb_single_structure"
    def pdb_ids(vals): return {p.split("_")[0] for p in vals}
    known_t3 = pdb_ids(
        item
        for file in (*prior_dir.glob("*panel.json"), prior_dir / "validation10.json", prior_dir / "selections/T1I2007/test.json")
        for item in json.loads(file.read_text())["proteins"]
    )
    splits = roster()
    t3_rec = json.loads((T3_DIR / "target_30pct/static_catboost_augmented/results.json").read_text())
    sel_overlap = known_t3 | pdb_ids([*splits["train"], *splits["val"], *t3_rec["blend_panel"], *splits["test"]])
    mask_22 = np.array([p.split("_")[0] not in sel_overlap for p in prots_arr])

    panel_results = {}
    for pname, mask in [("all_49", np.ones(len(y90), dtype=bool)), ("unseen_22_t3_strict", mask_22)]:
        print(f"\n=== Panel: {pname} ({len(np.unique(prots_arr[mask]))} prots, {mask.sum():,} pairs x 90 horizons) ===", flush=True)
        res_m = {}
        for mname, pm in p_models.items():
            mv = eval_90pt_marginals(y90[mask], pm[mask])
            res_m[mname] = mv
            print(
                f"  {mname:30s} | 1-90ns AP={mv['mean_1_90ns_auprc']:.4f} "
                f"(1-30={mv['mean_1_30ns_auprc']:.4f}, 31-90={mv['mean_31_90ns_auprc']:.4f}) | "
                f"LogL={mv['mean_1_90ns_logloss']:.4f} | Brier={mv['mean_1_90ns_brier']:.5f}",
                flush=True,
            )
        boot = {
            "T3M0004_full_scratch_vs_T3M_dense90": paired_boot_90(y90[mask], p_models["T3M0004_full_scratch_no2007"][mask], p_models["T3M_dense90_scratch_baseline"][mask], prots_arr[mask]),
            "T3M0004_probe40_only_vs_T3_scratch": paired_boot_90(y90[mask], p_models["T3M0004_probe40_only_noM01"][mask], p_models["T3_scratch_0ps"][mask], prots_arr[mask]),
            "T3M0004_full_scratch_vs_T3_scratch": paired_boot_90(y90[mask], p_models["T3M0004_full_scratch_no2007"][mask], p_models["T3_scratch_0ps"][mask], prots_arr[mask]),
        }
        for bk, bv in boot.items():
            print(f"  BOOT {bk:38s}: delta={bv['mean_delta']:+.4f} 95% CI=[{bv['ci95_low']:+.4f}, {bv['ci95_high']:+.4f}] (p>0={bv['p_positive']:.3f})", flush=True)
        panel_results[pname] = {"models": res_m, "bootstrap_300x": boot}

    # Part 2: 2-Component Copula on T3M0004_full_scratch
    print("\n--- [Part 2] 2-Component Copula on T3M0004_full_scratch (1..90 ns) ---", flush=True)
    p_best = p_models["T3M0004_full_scratch_no2007"]
    gkf = GroupKFold(n_splits=5)
    oof_2c_params = [None] * len(y90)
    fold_2c = []
    for fold, (tr, va) in enumerate(gkf.split(p_best, y90[:, 0], prots_arr)):
        p2 = fit_copula_params(p_best[tr], y90[tr], two_comp=True)
        fold_2c.append(p2)
        for idx in va:
            oof_2c_params[idx] = p2
    cop_indep = eval_copula_90(p_best, y90, (0.0, 0.0, 1.0))
    cop_2c = eval_copula_90(p_best, y90, oof_2c_params)
    print(
        f"  T3M0004 Indep  | 1ns 4stLL={cop_indep['adjacent_1ns_4state_logloss']:.4f} | "
        f"30-step={cop_indep['exact_30step_1to30ns_seq_logloss']:.3f} | 90-step={cop_indep['exact_90step_1to90ns_seq_logloss']:.3f}",
        flush=True,
    )
    print(
        f"  T3M0004 2-Comp | 1ns 4stLL={cop_2c['adjacent_1ns_4state_logloss']:.4f} (persBrier={cop_2c['adjacent_1ns_persistence_brier']:.4f}) | "
        f"30-step={cop_2c['exact_30step_1to30ns_seq_logloss']:.3f} | 90-step={cop_2c['exact_90step_1to90ns_seq_logloss']:.3f}",
        flush=True,
    )

    # Save 5-fold ensemble checkpoints for zero-tuning external transfer (BPTI & Fs!)
    torch.save(
        {
            "knots_ns": KNOTS8.tolist(),
            "interp_mat": M_8to90,
            "folds_probe_only": folds_probe_only,
            "folds_t3m4_scratch": folds_t3m4_scr,
            "copula_2comp_mean": [
                float(np.mean([x[0] for x in fold_2c])),
                float(np.mean([x[1] for x in fold_2c])),
                float(np.mean([x[2] for x in fold_2c])),
            ],
        },
        OUT_DIR / "t3m0004_ensemble.pt",
    )

    (OUT_DIR / "t3m0004_e05_results.json").write_text(
        json.dumps(
            {
                "experiment": "T3M0004_DedicatedDualProbe_AdaptiveGate_Smooth8Dense90",
                "elapsed_sec": float(time.perf_counter() - t0),
                "panels": panel_results,
                "copula": {
                    "indep": cop_indep,
                    "two_comp_oof": cop_2c,
                    "fold_2c": fold_2c,
                },
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved T3M0004 E05 results & ensemble checkpoint in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
