"""T3M-dense90: 1-90 ns Dense 90-Point Smooth-ROD Learning + 1 ns-Interval 2-Component Copula.

Tests the user's hypothesis on all 49 E05 proteins (32,758 hb_form pairs x 90 horizons 1..90 ns):
  1. Extracting exact 1 ns-spaced binary labels y(1..90 ns) from ATLAS R1 trajectories.
  2. Comparing:
     - T3_static_0ps (constant over 1..90 ns)
     - T3M_6pt_loginterp (6-horizon T3M0001 linearly interpolated on log(t) to 1..90 ns)
     - T3M_dense90_smooth8 (8 log-time knots -> 90 points, trained with 90-point dense BCE, 5-fold protein-OOF)
     - T3M_dense90_indep90 (90 independent heads ablation, 5-fold protein-OOF)
  3. Applying 1 ns-interval copula models on all 89 adjacent transitions (1->2 .. 89->90 ns),
     multi-lag pairs (dt = 1, 5, 10, 30, 89 ns), and exact 90-step sequence likelihood:
     - Independent (w0=0, w1=0)
     - T3 Frozen Constant Copula (w0=0.1473)
     - OOF Fitted Constant Copula (w0)
     - OOF Fitted 2-Component Time-Decay Copula (w0 + w1 * exp(-dt / tau))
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
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"d:\KineScope")
ATLAS_DIR = ROOT / "experiments" / "shared_data" / "atlas"
E05_PACK = ROOT / "experiments" / "M01_system1_3stage" / "e05_test_pack" / "base" / "e05_test"
T3M1_PREDS = ROOT / "experiments" / "T3M0001" / "t3m0001_hb_form_e05_preds.npz"
T3_DF = ROOT / "T3 architecture test" / "dynamic_frontend"
OUT_DIR = ROOT / "experiments" / "T3M_dense90"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "experiments" / "M01_system1_3stage"))
sys.path.insert(0, str(T3_DF))

from common_rod import mic_dist
from predict_history_component import pair_states, sequence_probability

T90 = np.arange(1, 91, dtype=np.float64)
H6 = np.array([1, 5, 10, 30, 50, 90], dtype=np.float64)
KNOTS8 = np.array([1, 2, 5, 10, 20, 40, 65, 90], dtype=np.float64)
T3_FROZEN_W = 0.14730676442618876


def build_interp_matrix(knots: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Piecewise-linear interpolation matrix in log(t) space: (len(targets), len(knots))."""
    lk = np.log(knots)
    lt = np.log(targets)
    M = np.zeros((len(targets), len(knots)), dtype=np.float32)
    for i, x in enumerate(lt):
        if x <= lk[0]:
            M[i, 0] = 1.0
        elif x >= lk[-1]:
            M[i, -1] = 1.0
        else:
            j = int(np.searchsorted(lk, x) - 1)
            alpha = (x - lk[j]) / (lk[j + 1] - lk[j])
            M[i, j] = 1.0 - alpha
            M[i, j + 1] = alpha
    return M


def extract_or_load_y90(prots_ordered: list[str], t3m_prot: np.ndarray, t3m_y6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract exact 1..90 ns binary labels (32758, 90) and static X20 (32758, 20) aligned with T3M0001."""
    cache_f = OUT_DIR / "e05_49_y90_and_x20.npz"
    if cache_f.exists():
        z = np.load(cache_f)
        return z["y90"], z["x20"]

    y90_chunks = []
    x20_chunks = []
    t0 = time.perf_counter()
    for prot in prots_ordered:
        npz_f = E05_PACK / f"{prot}.npz"
        z = np.load(npz_f, allow_pickle=True)
        pairs = z["hb_form_pair"]  # (N, 2) original atom indices
        x20 = z["hb_form_X"].astype(np.float32)
        a, b = pairs[:, 0], pairs[:, 1]

        pdb = ATLAS_DIR / prot / f"{prot}.pdb"
        xtc = ATLAS_DIR / prot / f"{prot}_R1.xtc"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u = mda.Universe(str(pdb), str(xtc))

        # Origin = frame 10 (1 ns), target t ns ahead = frame 10 + 10*t (frames 20..910)
        y_prot = np.empty((len(a), 90), dtype=np.uint8)
        for ti in range(90):
            f_idx = 10 + 10 * (ti + 1)
            ts = u.trajectory[f_idx]
            pos = ts.positions.astype(np.float64)
            box = (
                triclinic_vectors(ts.dimensions).astype(np.float64)
                if (ts.dimensions is not None and ts.dimensions[0] > 1.0)
                else None
            )
            y_prot[:, ti] = (mic_dist(pos[a], pos[b], box) <= 3.5).astype(np.uint8)

        # Verify 100.00% match with T3M0001 y6 at [1, 5, 10, 30, 50, 90] ns
        mask = t3m_prot == prot
        assert len(y_prot) == int(mask.sum()), f"{prot}: count mismatch"
        for hi, h_ns in enumerate([1, 5, 10, 30, 50, 90]):
            mr = float((y_prot[:, h_ns - 1] == t3m_y6[mask, hi]).mean())
            assert mr == 1.0, f"{prot} {h_ns}ns mismatch: {mr}"

        y90_chunks.append(y_prot)
        x20_chunks.append(x20)

    y90 = np.concatenate(y90_chunks, axis=0)
    x20 = np.concatenate(x20_chunks, axis=0)
    np.savez_compressed(cache_f, y90=y90, x20=x20)
    print(f"Extracted and 100%-verified y90 {y90.shape} across 49 E05 proteins in {time.perf_counter()-t0:.1f}s", flush=True)
    return y90, x20


class Dense90ResidualHead(nn.Module):
    """Residual Smooth-ROD (8 log-time knots -> 90 points) or Indep-90 head anchored on T3M_6pt_loginterp."""

    def __init__(self, in_dim: int, mode: str, interp_mat: np.ndarray, hidden: int = 64):
        super().__init__()
        self.mode = mode
        out_dim = interp_mat.shape[1] if mode == "smooth8" else 90
        self.register_buffer("interp_mat", torch.from_numpy(interp_mat))  # (90, K)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, out_dim),
        )
        # Initialize last layer near zero so training starts cleanly from the strong T3M anchor
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, base_90: torch.Tensor) -> torch.Tensor:
        delta = self.net(x)
        if self.mode == "smooth8":
            delta = delta @ self.interp_mat.T  # (B, 90)
        return self.alpha * base_90 + self.beta + delta


def train_oof_dense90(
    X: np.ndarray,
    base_90: np.ndarray,
    y90: np.ndarray,
    groups: np.ndarray,
    mode: str,
    interp_mat: np.ndarray,
    device: torch.device,
    epochs: int = 40,
    lr: float = 2e-3,
    wd: float = 1e-3,
    seed: int = 20261127,
) -> np.ndarray:
    """Strictly protein-grouped 5-fold OOF training with dense 90-point BCE."""
    gkf = GroupKFold(n_splits=5)
    oof_logits = np.zeros_like(base_90, dtype=np.float32)

    for fold, (tr, va) in enumerate(gkf.split(X, y90[:, 0], groups)):
        torch.manual_seed(seed + fold)
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = np.maximum(X[tr].std(axis=0, keepdims=True), 1e-4)
        X_tr = torch.from_numpy(((X[tr] - mu) / sd).astype(np.float32)).to(device)
        B_tr = torch.from_numpy(base_90[tr].astype(np.float32)).to(device)
        Y_tr = torch.from_numpy(y90[tr].astype(np.float32)).to(device)

        X_va = torch.from_numpy(((X[va] - mu) / sd).astype(np.float32)).to(device)
        B_va = torch.from_numpy(base_90[va].astype(np.float32)).to(device)

        model = Dense90ResidualHead(X.shape[1], mode=mode, interp_mat=interp_mat).to(device)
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
                out = model(X_tr[idx], B_tr[idx])
                loss = F.binary_cross_entropy_with_logits(out, Y_tr[idx])
                loss.backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            oof_logits[va] = model(X_va, B_va).cpu().numpy()
    return oof_logits


def eval_90pt_marginals(y90: np.ndarray, p90: np.ndarray) -> dict:
    auprcs = [float(average_precision_score(y90[:, t], p90[:, t])) for t in range(90)]
    lls = [float(log_loss(y90[:, t], np.clip(p90[:, t], 1e-6, 1 - 1e-6), labels=[0, 1])) for t in range(90)]
    briers = [float(brier_score_loss(y90[:, t], np.clip(p90[:, t], 1e-6, 1 - 1e-6))) for t in range(90)]
    return {
        "mean_1_90ns_auprc": float(np.mean(auprcs)),
        "mean_1_30ns_auprc": float(np.mean(auprcs[:30])),
        "mean_31_90ns_auprc": float(np.mean(auprcs[30:])),
        "mean_6pt_auprc": float(np.mean([auprcs[h - 1] for h in [1, 5, 10, 30, 50, 90]])),
        "mean_1_90ns_logloss": float(np.mean(lls)),
        "mean_1_90ns_brier": float(np.mean(briers)),
    }


def fit_copula_params(p90: np.ndarray, y90: np.ndarray, two_comp: bool) -> tuple[float, float, float]:
    """Fast exact composite NLL over 1ns-adjacent + multi-lag pairs (dt=5, 10, 30, 89 ns)."""
    pc = np.clip(p90, 1e-6, 1.0 - 1e-6)
    # Precompute invariant terms once per fold (~50x speedup, mathematically identical)
    pre = []
    for gap, weight in [(1, 2.0), (5, 1.0), (10, 1.0), (30, 1.0), (89, 1.0)]:
        a, b = pc[:, :-gap], pc[:, gap:]
        ya, yb = y90[:, :-gap], y90[:, gap:]
        indep = a * b
        delta = np.minimum(a, b) - indep
        # Chosen-state probability is linear in strength s: p_base + sign * delta * s
        # state 00: (1-a-b+indep) + delta*s; 01: (b-indep) - delta*s; 10: (a-indep) - delta*s; 11: indep + delta*s
        same = (ya == yb)
        p_base = np.where(ya == 1, np.where(yb == 1, indep, a - indep), np.where(yb == 1, b - indep, 1.0 - a - b + indep))
        signed_delta = np.where(same, delta, -delta)
        pre.append((float(gap), float(weight), p_base.ravel(), signed_delta.ravel()))
    total_w = sum(w for _, w, _, _ in pre)

    def fast_nll(w0: float, w1: float, tau: float) -> float:
        if w0 < 0 or w1 < 0 or (w0 + w1) > 0.995 or tau <= 0.1:
            return 1e9
        tot = 0.0
        for gap, weight, pb, sd in pre:
            s = w0 + w1 * np.exp(-gap / tau)
            tot += weight * float(-np.mean(np.log(np.clip(pb + sd * s, 1e-12, 1.0))))
        return tot / total_w

    if not two_comp:
        res = minimize(
            lambda x: fast_nll(float(x[0]), 0.0, 1.0),
            x0=[0.2],
            bounds=[(0.0, 0.98)],
            method="L-BFGS-B",
        )
        return (float(res.x[0]), 0.0, 1.0)
    else:
        def obj(z):
            wt = 0.98 * float(expit(z[0]))
            fr = float(expit(z[1]))
            tau = float(np.exp(np.clip(z[2], -1.0, 5.0)))
            return fast_nll(wt * fr, wt * (1.0 - fr), tau)

        res = minimize(obj, x0=[0.0, -0.5, 1.0], method="Nelder-Mead", options={"maxiter": 180})
        wt = 0.98 * float(expit(res.x[0]))
        fr = float(expit(res.x[1]))
        tau = float(np.exp(np.clip(res.x[2], -1.0, 5.0)))
        return (wt * fr, wt * (1.0 - fr), tau)


def eval_copula_90(p90: np.ndarray, y90: np.ndarray, params_per_row: list[tuple[float, float, float]] | tuple[float, float, float]) -> dict:
    """Evaluate 1 ns adjacent 4-state LL, persistence Brier, multi-lag 4-state LL, and exact 90-step sequence LL."""
    pc = np.clip(p90, 1e-6, 1.0 - 1e-6)
    is_single = isinstance(params_per_row, tuple)

    def eval_lag(gap: int) -> tuple[float, float]:
        a, b = pc[:, :-gap], pc[:, gap:]
        ya, yb = y90[:, :-gap], y90[:, gap:]
        if is_single:
            j = pair_states(a, b, float(gap), params_per_row)
        else:
            j = np.empty((*a.shape, 4), dtype=np.float64)
            unique_p = list(set(params_per_row))
            arr_idx = np.array([unique_p.index(p) for p in params_per_row])
            for ui, prm in enumerate(unique_p):
                m = arr_idx == ui
                j[m] = pair_states(a[m], b[m], float(gap), prm)
        s = ya.astype(int) * 2 + yb.astype(int)
        chosen = np.take_along_axis(j, s[..., None], axis=-1)[..., 0]
        ll = float(-np.mean(np.log(np.clip(chosen, 1e-12, 1.0))))
        # Conditional persistence Brier: P(y_{t+gap}=1 | y_t=1) = p11 / p_a
        pos_mask = ya == 1
        p_cond = np.clip(j[..., 3][pos_mask] / np.clip(a[pos_mask], 1e-6, 1.0), 0.0, 1.0)
        pbrier = float(np.mean((yb[pos_mask].astype(float) - p_cond) ** 2))
        return ll, pbrier

    lag_metrics = {}
    for gap in (1, 5, 10, 30, 89):
        ll, pb = eval_lag(gap)
        lag_metrics[f"dt_{gap}ns"] = {"4state_logloss": ll, "persistence_brier": pb}

    # Exact 90-step sequence likelihood (use 10-step uniform subsample 1,10,20,...,90 AND 1..30 ns exact 30-step AND full 90-step!)
    t_seq0 = time.perf_counter()
    if is_single:
        seq90 = sequence_probability(pc, y90, T90, params_per_row)
        seq30 = sequence_probability(pc[:, :30], y90[:, :30], T90[:30], params_per_row)
    else:
        seq90 = np.empty(len(pc), dtype=np.float64)
        seq30 = np.empty(len(pc), dtype=np.float64)
        unique_p = list(set(params_per_row))
        arr_idx = np.array([unique_p.index(p) for p in params_per_row])
        for ui, prm in enumerate(unique_p):
            m = arr_idx == ui
            seq90[m] = sequence_probability(pc[m], y90[m], T90, prm)
            seq30[m] = sequence_probability(pc[m, :30], y90[m, :30], T90[:30], prm)
    seq_ms = (time.perf_counter() - t_seq0) * 1000.0

    return {
        "adjacent_1ns_4state_logloss": lag_metrics["dt_1ns"]["4state_logloss"],
        "adjacent_1ns_persistence_brier": lag_metrics["dt_1ns"]["persistence_brier"],
        "multi_lag": lag_metrics,
        "exact_30step_1to30ns_seq_logloss": float(-np.mean(np.log(np.clip(seq30, 1e-12, 1.0)))),
        "exact_90step_1to90ns_seq_logloss": float(-np.mean(np.log(np.clip(seq90, 1e-12, 1.0)))),
        "seq_eval_ms": float(seq_ms),
    }


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== T3M-dense90 (1..90 ns Smooth-ROD + 2-Component Copula) on {device} ===", flush=True)

    tz = np.load(T3M1_PREDS, allow_pickle=True)
    prots_arr = tz["prot"].astype(str)
    y6 = tz["y"].astype(np.uint8)
    prots_ordered = []
    for p in prots_arr:
        if p not in prots_ordered:
            prots_ordered.append(p)

    y90, x20 = extract_or_load_y90(prots_ordered, prots_arr, y6)

    # Frozen T3 & M01 logits from T3M0001
    L_t3_scr = logit(np.clip(tz["p_t3_scratch"].astype(np.float64), 1e-6, 1 - 1e-6))[:, 0:1]
    L_t3_mix = logit(np.clip(tz["p_t3_mix"].astype(np.float64), 1e-6, 1 - 1e-6))[:, 0:1]
    L_m01_6 = logit(np.clip(tz["p_m01_3stage"].astype(np.float64), 1e-6, 1 - 1e-6))

    # 6-point log-time interpolation matrix -> 90 points
    M_6to90 = build_interp_matrix(H6, T90)  # (90, 6)
    M_8to90 = build_interp_matrix(KNOTS8, T90)  # (90, 8)

    base_scr_6 = 0.5 * L_t3_scr + 0.5 * L_m01_6
    base_full_6 = 0.5 * L_t3_mix + 0.5 * L_m01_6
    base_scr_90 = (base_scr_6 @ M_6to90.T).astype(np.float32)
    base_full_90 = (base_full_6 @ M_6to90.T).astype(np.float32)

    X_scr = np.column_stack([L_t3_scr, L_m01_6, x20]).astype(np.float32)
    X_full = np.column_stack([L_t3_mix, L_t3_scr, L_m01_6, x20]).astype(np.float32)

    print("\n--- [Part 1] Training 5-fold Protein-Grouped OOF Dense-90 Models ---", flush=True)
    L_smooth8_scr = train_oof_dense90(X_scr, base_scr_90, y90, prots_arr, "smooth8", M_8to90, device)
    L_indep90_scr = train_oof_dense90(X_scr, base_scr_90, y90, prots_arr, "indep90", M_8to90, device)
    L_smooth8_full = train_oof_dense90(X_full, base_full_90, y90, prots_arr, "smooth8", M_8to90, device)

    p_models = {
        "T3_scratch_0ps_const": np.broadcast_to(expit(L_t3_scr), y90.shape),
        "M01_3stage_6pt_loginterp": expit((L_m01_6 @ M_6to90.T)),
        "T3M_scratch_6pt_loginterp": expit(base_scr_90),
        "T3M_dense90_smooth8_scratch": expit(L_smooth8_scr),
        "T3M_dense90_indep90_scratch": expit(L_indep90_scr),
        "T3M_dense90_smooth8_full": expit(L_smooth8_full),
    }

    part1_metrics = {}
    for mname, pm in p_models.items():
        mv = eval_90pt_marginals(y90, pm)
        part1_metrics[mname] = mv
        print(
            f"  {mname:30s} | 1-90ns AP={mv['mean_1_90ns_auprc']:.4f} "
            f"(1-30={mv['mean_1_30ns_auprc']:.4f}, 31-90={mv['mean_31_90ns_auprc']:.4f}) | "
            f"LogL={mv['mean_1_90ns_logloss']:.4f} | Brier={mv['mean_1_90ns_brier']:.5f}",
            flush=True,
        )

    print("\n--- [Part 2] 1 ns-Interval Copula Showdown on 1..90 ns Dense Grid ---", flush=True)
    p_best = p_models["T3M_dense90_smooth8_scratch"]
    gkf = GroupKFold(n_splits=5)

    const_oof_params = [None] * len(y90)
    twocomp_oof_params = [None] * len(y90)
    fold_const, fold_2c = [], []

    for fold, (tr, va) in enumerate(gkf.split(p_best, y90[:, 0], prots_arr)):
        pc_fit = fit_copula_params(p_best[tr], y90[tr], two_comp=False)
        p2_fit = fit_copula_params(p_best[tr], y90[tr], two_comp=True)
        fold_const.append(pc_fit)
        fold_2c.append(p2_fit)
        for idx in va:
            const_oof_params[idx] = pc_fit
            twocomp_oof_params[idx] = p2_fit
        print(
            f"  Fold {fold}: const w0={pc_fit[0]:.4f} | "
            f"2-comp w0={p2_fit[0]:.4f}, w1={p2_fit[1]:.4f}, tau={p2_fit[2]:.2f} ns",
            flush=True,
        )

    copula_evals = {
        "independent_w0": eval_copula_90(p_best, y90, (0.0, 0.0, 1.0)),
        "t3_frozen_const_01473": eval_copula_90(p_best, y90, (T3_FROZEN_W, 0.0, 1.0)),
        "oof_const_copula": eval_copula_90(p_best, y90, const_oof_params),
        "oof_2comp_decay_copula": eval_copula_90(p_best, y90, twocomp_oof_params),
    }

    for cname, cv in copula_evals.items():
        ml = cv["multi_lag"]
        print(
            f"  {cname:24s} | 1ns 4stLL={cv['adjacent_1ns_4state_logloss']:.4f} "
            f"(persBrier={cv['adjacent_1ns_persistence_brier']:.4f}) | "
            f"dt=5:{ml['dt_5ns']['4state_logloss']:.4f} dt=30:{ml['dt_30ns']['4state_logloss']:.4f} dt=89:{ml['dt_89ns']['4state_logloss']:.4f} | "
            f"30-step SeqLL={cv['exact_30step_1to30ns_seq_logloss']:.3f} | "
            f"90-step SeqLL={cv['exact_90step_1to90ns_seq_logloss']:.3f}",
            flush=True,
        )

    mean_2c = {
        "w0_persistent": float(np.mean([x[0] for x in fold_2c])),
        "w1_decay": float(np.mean([x[1] for x in fold_2c])),
        "tau_ns": float(np.mean([x[2] for x in fold_2c])),
    }
    mean_const = {"w0_const": float(np.mean([x[0] for x in fold_const]))}
    print(f"\nMean OOF 2-component copula: w0={mean_2c['w0_persistent']:.4f}, w1={mean_2c['w1_decay']:.4f}, tau={mean_2c['tau_ns']:.2f} ns", flush=True)

    summary = {
        "experiment": "T3M_dense90_1to90ns_SmoothROD_and_2CompCopula",
        "elapsed_sec": float(time.perf_counter() - t0),
        "n_proteins": len(prots_ordered),
        "n_pairs": int(len(y90)),
        "knots_ns": [int(x) for x in KNOTS8],
        "part1_marginals_1to90ns": part1_metrics,
        "part2_copula_1to90ns": copula_evals,
        "fitted_copula_summary": {
            "mean_const": mean_const,
            "mean_2comp": mean_2c,
            "fold_const": fold_const,
            "fold_2comp": fold_2c,
        },
    }
    (OUT_DIR / "t3m_dense90_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {OUT_DIR / 't3m_dense90_results.json'} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
