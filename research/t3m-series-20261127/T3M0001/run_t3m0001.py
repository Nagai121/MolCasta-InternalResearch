"""T3M0001 Step 1: Zero-leak integration of frozen T3 (708-feature static) x M01 (Colab 300 3-stage)
and shared-uniform copula extension to all 6 M01 phenomena x 6 horizons (1-90 ns).

Runs using the prior venv (which has xgboost + catboost + scipy + sklearn + numpy).
Does NOT touch T3's sealed confirmation_roster_v2.json!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
import xgboost as xgb

ROOT = Path(r"d:\KineScope")
T3_DIR = ROOT / "T3 architecture test"
M01_DIR = ROOT / "experiments" / "M01_system1_3stage"
M01_COLAB_DIR = ROOT / "workdir" / "MolCasta-InternalResearch" / "research" / "m01-system1-3stage-20261126" / "colab300" / "full_3stage_nall"
OUT_DIR = ROOT / "experiments" / "T3M0001"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(T3_DIR))
sys.path.insert(0, str(T3_DIR / "dynamic_frontend"))

from predict_history_component import pair_states, sequence_probability
from train_t3i0001 import M01, PRIOR, roster
from train_target_anchored import frozen_score
from train_target_backbone_blend import inputs
from train_target_boosted import OUT as T3_OUT
from train_target_static_gating import CatHybrid

HORIZONS = np.array([1, 5, 10, 30, 50, 90], dtype=float)
PHENOMENA = ["hb_form", "hb_diss", "ct_form", "ct_diss", "sb_form", "sb_diss"]
T3_FROZEN_W = 0.14730676442618876


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += (m.sum() / n) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def review_at_80(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> int:
    """Exact T3 definition: sum over proteins of candidates reviewed to recover 80% of positives (with ties)."""
    total = 0
    for g in np.unique(groups):
        m = groups == g
        yg = y[m]
        pg = p[m]
        pos = int(yg.sum())
        if pos == 0:
            continue
        target = int(np.ceil(0.8 * pos))
        order = np.argsort(-pg, kind="mergesort")
        csum = np.cumsum(yg[order])
        k = int(np.searchsorted(csum, target, side="left"))
        thresh = pg[order[k]]
        total += int((pg >= thresh).sum())
    return int(total)


def paired_bootstrap_all(
    y: np.ndarray,
    models: dict[str, np.ndarray],
    pairs_to_compare: list[tuple[str, str, str]],
    groups: np.ndarray,
    n_boot: int = 500,
    seed: int = 20261127,
) -> dict:
    """Protein-clustered paired bootstrap sharing the exact same protein draws across all model pairs."""
    rng = np.random.default_rng(seed)
    prots = np.unique(groups)
    prot_idx = [np.where(groups == g)[0] for g in prots]
    n_p = len(prots)
    needed = sorted({a for _, a, b in pairs_to_compare} | {b for _, a, b in pairs_to_compare})
    scores = {k: np.empty(n_boot, dtype=float) for k in needed}
    for i in range(n_boot):
        pick = rng.integers(0, n_p, size=n_p)
        idx = np.concatenate([prot_idx[j] for j in pick])
        ya = y[idx]
        for k in needed:
            pk = models[k][idx]
            scores[k][i] = np.mean([average_precision_score(ya[:, h], pk[:, h]) for h in range(ya.shape[1])])
    out = {}
    for label, a, b in pairs_to_compare:
        d = scores[a] - scores[b]
        out[label] = {
            "mean_delta": float(d.mean()),
            "ci95_low": float(np.percentile(d, 2.5)),
            "ci95_high": float(np.percentile(d, 97.5)),
            "p_positive": float((d > 0).mean()),
        }
    return out


def eval_panel_models(y: np.ndarray, groups: np.ndarray, models: dict[str, np.ndarray]) -> dict:
    out = {}
    for name, p in models.items():
        per_h = {}
        auprcs, briers, lls, eces, revs = [], [], [], [], []
        for hi, h in enumerate([1, 5, 10, 30, 50, 90]):
            yh = y[:, hi]
            ph = np.clip(p[:, hi], 1e-6, 1.0 - 1e-6)
            ap = float(average_precision_score(yh, ph))
            auc = float(roc_auc_score(yh, ph))
            br = float(brier_score_loss(yh, ph))
            ll = float(log_loss(yh, ph))
            ec = ece_score(yh, ph)
            rv = review_at_80(yh, ph, groups)
            per_h[f"{h}ns"] = {
                "auprc": ap,
                "auc": auc,
                "brier": br,
                "logloss": ll,
                "ece": ec,
                "review_at_80": rv,
            }
            auprcs.append(ap)
            briers.append(br)
            lls.append(ll)
            eces.append(ec)
            revs.append(rv)
        out[name] = {
            "macro_auprc": float(np.mean(auprcs)),
            "macro_auprc_30_90ns": float(np.mean(auprcs[3:])),
            "macro_brier": float(np.mean(briers)),
            "macro_logloss": float(np.mean(lls)),
            "macro_ece": float(np.mean(eces)),
            "mean_review_at_80": float(np.mean(revs)),
            "per_horizon": per_h,
        }
    return out


def oof_logit_blend(
    logits_list: list[np.ndarray],
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> tuple[np.ndarray, list[dict]]:
    """Strictly protein-grouped OOF logistic blend (per horizon) with L2 regularization."""
    from sklearn.linear_model import LogisticRegression

    n, n_h = y.shape
    oof_p = np.zeros((n, n_h), dtype=np.float64)
    gkf = GroupKFold(n_splits=n_splits)
    coefs = []
    for hi in range(n_h):
        X = np.column_stack([L[:, hi] for L in logits_list])
        yh = y[:, hi]
        fold_w = []
        for tr, va in gkf.split(X, yh, groups):
            clf = LogisticRegression(C=0.1, max_iter=1000)
            clf.fit(X[tr], yh[tr])
            oof_p[va, hi] = clf.predict_proba(X[va])[:, 1]
            fold_w.append([float(c) for c in clf.coef_[0]] + [float(clf.intercept_[0])])
        coefs.append({"horizon_ns": int(HORIZONS[hi]), "mean_coef_and_intercept": np.mean(fold_w, axis=0).tolist()})
    return oof_p, coefs


def fit_copula_w(p: np.ndarray, y: np.ndarray) -> float:
    """Fit single shared-uniform copula parameter w in [0, 1] by minimizing 6-horizon sequence NLL."""
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    def nll(w: float) -> float:
        seq_p = sequence_probability(p_c, y, HORIZONS, (w, 0.0, 1.0))
        return float(-np.mean(np.log(np.clip(seq_p, 1e-12, 1.0))))
    res = minimize_scalar(nll, bounds=(0.0, 0.99), method="bounded")
    return float(res.x)


def eval_copula_metrics(p: np.ndarray, y: np.ndarray, w: float | np.ndarray) -> dict:
    """Evaluate exact 4-state adjacent joint log-loss & 6-horizon sequence log-loss."""
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    gaps = np.diff(HORIZONS)
    if np.isscalar(w):
        j = pair_states(p_c[:, :-1], p_c[:, 1:], gaps, (float(w), 0.0, 1.0))
        seq_p = sequence_probability(p_c, y, HORIZONS, (float(w), 0.0, 1.0))
    else:
        # Per-sample OOF w
        j = np.zeros((len(p_c), len(gaps), 4), dtype=np.float64)
        seq_p = np.zeros(len(p_c), dtype=np.float64)
        for u in np.unique(w):
            m = w == u
            j[m] = pair_states(p_c[m, :-1], p_c[m, 1:], gaps, (float(u), 0.0, 1.0))
            seq_p[m] = sequence_probability(p_c[m], y[m], HORIZONS, (float(u), 0.0, 1.0))

    # Exact marginal consistency verification
    sum_err = float(np.max(np.abs(j.sum(axis=-1) - 1.0)))
    left_err = float(np.max(np.abs((j[..., 2] + j[..., 3]) - p_c[:, :-1])))
    right_err = float(np.max(np.abs((j[..., 1] + j[..., 3]) - p_c[:, 1:])))
    assert sum_err < 1e-6 and left_err < 1e-6 and right_err < 1e-6, (sum_err, left_err, right_err)

    state_idx = y[:, :-1].astype(int) * 2 + y[:, 1:].astype(int)
    n_idx = np.arange(len(y))[:, None]
    t_idx = np.arange(len(gaps))[None, :]
    chosen = np.clip(j[n_idx, t_idx, state_idx], 1e-12, 1.0)
    joint_ll_per_gap = (-np.log(chosen)).mean(axis=0)
    seq_ll = float(-np.mean(np.log(np.clip(seq_p, 1e-12, 1.0))))
    return {
        "mean_adjacent_4state_logloss": float(joint_ll_per_gap.mean()),
        "per_gap_4state_logloss": {
            f"{int(HORIZONS[i])}->{int(HORIZONS[i+1])}ns": float(joint_ll_per_gap[i])
            for i in range(len(gaps))
        },
        "full_6horizon_sequence_logloss": seq_ll,
        "marginal_max_err": max(sum_err, left_err, right_err),
    }


def main():
    t0 = time.perf_counter()
    print("=== [Part 1] Loading frozen T3 (static_catboost_augmented) & M01 (Colab 300 full_3stage) ===")

    # 1. Load M01 Colab 300 test predictions
    m01_npz = np.load(M01_COLAB_DIR / "test_preds.npz", allow_pickle=True)
    m01_hb_logits = m01_npz["hb_form_logits"].astype(np.float64)
    m01_hb_y = m01_npz["hb_form_y"].astype(np.uint8)
    m01_hb_prot = m01_npz["hb_form_prot"].astype(str)

    # 2. Load T3 static_catboost_augmented & T1I2007 on exact same 49 E05 proteins
    directory = T3_OUT / "static_catboost_augmented"
    record = json.loads((directory / "results.json").read_text())
    booster = xgb.Booster()
    booster.load_model(T3_OUT / record["reference_model"])
    booster.set_param({"device": "cpu"})
    model = CatHybrid(booster, directory)

    with np.load(M01 / "runs_t1i2007_e05/t1i2007_e05_preds.npz") as archive:
        proteins = sorted(k.removesuffix("_p2007") for k in archive.files if k.endswith("_p2007"))

    x_t3, y_t3_30, groups_t3 = inputs(proteins, include_network=True)
    groups_t3 = np.asarray(groups_t3, dtype=str)
    base_2007_logit = logit(frozen_score(groups_t3).clip(1e-6, 1 - 1e-6))
    t3_scratch_logit = model.inplace_predict(x_t3, predict_type="margin").astype(np.float64)
    w_t3 = float(record["weight_scratch"])
    t3_mix_logit = (1.0 - w_t3) * base_2007_logit + w_t3 * t3_scratch_logit

    # 3. Verify 100% row-by-row alignment between T3 and M01
    if not np.array_equal(groups_t3, m01_hb_prot):
        # Reorder M01 to match T3 protein order (within each protein pair order is identical E05 order)
        order = []
        for p in proteins:
            order.append(np.where(m01_hb_prot == p)[0])
        order = np.concatenate(order)
        m01_hb_logits = m01_hb_logits[order]
        m01_hb_y = m01_hb_y[order]
        m01_hb_prot = m01_hb_prot[order]
    assert np.array_equal(groups_t3, m01_hb_prot), "Protein alignment mismatch!"
    for hi, t3_col in [(0, 0), (1, 4), (2, 9), (3, 29)]:
        match_rate = float((y_t3_30[:, t3_col] == m01_hb_y[:, hi]).mean())
        assert match_rate == 1.0, f"Label mismatch at horizon idx {hi}: {match_rate}"
    print(f"Verified 100.00% alignment across {len(m01_hb_y):,} hb_form pairs (49 E05 proteins) on 1, 5, 10, 30 ns!")

    # Broadcast 1D static logits to (N, 6)
    L_2007 = np.broadcast_to(base_2007_logit[:, None], m01_hb_logits.shape)
    L_t3_scratch = np.broadcast_to(t3_scratch_logit[:, None], m01_hb_logits.shape)
    L_t3_mix = np.broadcast_to(t3_mix_logit[:, None], m01_hb_logits.shape)
    L_m01 = m01_hb_logits

    # Fixed, prior-free 50:50 blends (ZERO test fitting!)
    P_2007 = expit(L_2007)
    P_t3_scratch = expit(L_t3_scratch)
    P_t3_mix = expit(L_t3_mix)
    P_m01 = expit(L_m01)
    P_t3m_scratch_50 = expit(0.5 * L_t3_scratch + 0.5 * L_m01)
    P_t3m_full_50 = expit(0.5 * L_t3_mix + 0.5 * L_m01)

    # Strictly protein-grouped 5-fold OOF calibrated blend (zero leakage)
    P_t3m_scratch_oof, coef_scratch_oof = oof_logit_blend([L_t3_scratch, L_m01], m01_hb_y, groups_t3)
    P_t3m_full_oof, coef_full_oof = oof_logit_blend([L_t3_scratch, L_2007, L_m01], m01_hb_y, groups_t3)

    # 4. Build strict zero-leak panel masks (matching both T3 and M01 audit definitions)
    prior_dir = PRIOR / "runs/hb_single_structure"
    def pdb_ids(vals):
        return {p.split("_")[0] for p in vals}

    known_t3 = pdb_ids(
        item
        for file in (*prior_dir.glob("*panel.json"), prior_dir / "validation10.json", prior_dir / "selections/T1I2007/test.json")
        for item in json.loads(file.read_text())["proteins"]
    )
    splits = roster()
    sel_overlap = known_t3 | pdb_ids([*splits["train"], *splits["val"], *record["blend_panel"]])

    # Ironclad 36: exclude every PDB mentioned anywhere in prior_dir/*.json
    all_prior_mentions = set()
    for jf in prior_dir.rglob("*.json"):
        txt = jf.read_text(encoding="utf-8", errors="ignore")
        for p in proteins:
            if p.split("_")[0] in txt:
                all_prior_mentions.add(p.split("_")[0])

    panels = {
        "all_49": np.ones(len(m01_hb_y), dtype=bool),
        "unseen_31_t3_rule": np.array([p.split("_")[0] not in sel_overlap for p in groups_t3]),
        "unseen_22_t3_strict": np.array([p.split("_")[0] not in (sel_overlap | pdb_ids(splits["test"])) for p in groups_t3]),
        "ironclad_36_prior_rule": np.array([p.split("_")[0] not in all_prior_mentions for p in groups_t3]),
    }

    models_dict = {
        "T1I2007_0ps": P_2007,
        "T3_scratch_0ps": P_t3_scratch,
        "T3_mix_0ps": P_t3_mix,
        "M01_3stage_100ps": P_m01,
        "T3M_scratch_50_50": P_t3m_scratch_50,
        "T3M_full_50_50": P_t3m_full_50,
        "T3M_scratch_oof": P_t3m_scratch_oof,
        "T3M_full_oof": P_t3m_full_oof,
    }

    part1_results = {}
    for pname, mask in panels.items():
        ym = m01_hb_y[mask]
        gm = groups_t3[mask]
        sub_models = {k: v[mask] for k, v in models_dict.items()}
        metrics = eval_panel_models(ym, gm, sub_models)
        boot = paired_bootstrap_all(
            ym,
            sub_models,
            [
                ("T3M_scratch_50_50_vs_M01", "T3M_scratch_50_50", "M01_3stage_100ps"),
                ("T3M_scratch_50_50_vs_T3_scratch", "T3M_scratch_50_50", "T3_scratch_0ps"),
                ("T3M_full_50_50_vs_M01", "T3M_full_50_50", "M01_3stage_100ps"),
                ("T3M_full_50_50_vs_T3_mix", "T3M_full_50_50", "T3_mix_0ps"),
                ("T3M_full_oof_vs_T3_mix", "T3M_full_oof", "T3_mix_0ps"),
                ("T3M_full_oof_vs_M01", "T3M_full_oof", "M01_3stage_100ps"),
            ],
            gm,
            n_boot=500,
        )
        part1_results[pname] = {
            "n_proteins": int(len(np.unique(gm))),
            "n_pairs": int(mask.sum()),
            "models": metrics,
            "bootstrap_500x": boot,
        }
        print(f"\n--- Panel: {pname} ({len(np.unique(gm))} prots, {mask.sum():,} pairs) ---")
        for mname, mv in metrics.items():
            print(
                f"  {mname:20s} | macro AUPRC={mv['macro_auprc']:.4f} "
                f"(30-90ns={mv['macro_auprc_30_90ns']:.4f}) | "
                f"LogL={mv['macro_logloss']:.4f} | ECE={mv['macro_ece']:.4f} | "
                f"Rev@80={mv['mean_review_at_80']:.1f}"
            )
        for bname, bv in boot.items():
            print(
                f"  BOOT {bname:34s}: delta={bv['mean_delta']:+.4f} "
                f"95% CI=[{bv['ci95_low']:+.4f}, {bv['ci95_high']:+.4f}] (p>0={bv['p_positive']:.3f})"
            )

    # 5. Part 2: Apply T3 Shared-Uniform Copula to ALL 6 M01 Phenomena x 6 Horizons
    print("\n=== [Part 2] T3 Shared-Uniform Copula on All 6 M01 Phenomena (117,803 pairs x 6 horizons) ===")
    part2_results = {}
    t_cop_start = time.perf_counter()
    total_pairs = 0
    for phen in PHENOMENA:
        p_phen = expit(m01_npz[f"{phen}_logits"].astype(np.float64))
        y_phen = m01_npz[f"{phen}_y"].astype(np.uint8)
        g_phen = m01_npz[f"{phen}_prot"].astype(str)
        total_pairs += len(y_phen)

        m_indep = eval_copula_metrics(p_phen, y_phen, 0.0)
        m_t3_zero = eval_copula_metrics(p_phen, y_phen, T3_FROZEN_W)

        # Strictly protein-grouped 5-fold OOF phenomenon-specific w_c
        gkf = GroupKFold(n_splits=5)
        oof_w = np.zeros(len(y_phen), dtype=np.float64)
        fold_ws = []
        for tr, va in gkf.split(p_phen, y_phen[:, 0], g_phen):
            w_hat = fit_copula_w(p_phen[tr], y_phen[tr])
            oof_w[va] = w_hat
            fold_ws.append(w_hat)
        m_oof = eval_copula_metrics(p_phen, y_phen, oof_w)

        part2_results[phen] = {
            "n_pairs": int(len(y_phen)),
            "n_proteins": int(len(np.unique(g_phen))),
            "independent_w0": m_indep,
            "t3_frozen_w_01473": m_t3_zero,
            "phenomenon_oof_cv": {
                "mean_w": float(np.mean(fold_ws)),
                "std_w": float(np.std(fold_ws)),
                "fold_ws": [float(x) for x in fold_ws],
                **m_oof,
            },
        }
        print(
            f"  {phen:8s} (N={len(y_phen):6d}) | "
            f"4-state LL: {m_indep['mean_adjacent_4state_logloss']:.4f} -> "
            f"T3(0.147) {m_t3_zero['mean_adjacent_4state_logloss']:.4f} -> "
            f"OOF(w={np.mean(fold_ws):.3f}) {m_oof['mean_adjacent_4state_logloss']:.4f} | "
            f"6-step Seq LL: {m_indep['full_6horizon_sequence_logloss']:.4f} -> "
            f"{m_t3_zero['full_6horizon_sequence_logloss']:.4f} -> "
            f"{m_oof['full_6horizon_sequence_logloss']:.4f}"
        )

    # Also measure pure CPU inference speed of T3 copula on all 117,803 pairs x 6 horizons
    t_bench0 = time.perf_counter()
    for phen in PHENOMENA:
        p_phen = expit(m01_npz[f"{phen}_logits"].astype(np.float64))
        w_c = part2_results[phen]["phenomenon_oof_cv"]["mean_w"]
        _ = pair_states(p_phen[:, :-1], p_phen[:, 1:], np.diff(HORIZONS), (w_c, 0.0, 1.0))
    copula_ms = (time.perf_counter() - t_bench0) * 1000.0
    print(f"Pure CPU copula inference for all {total_pairs:,} pairs x 5 transitions: {copula_ms:.1f} ms")

    # Save T3M0001 predictions for hb_form + copula parameters + full results JSON
    np.savez_compressed(
        OUT_DIR / "t3m0001_hb_form_e05_preds.npz",
        prot=groups_t3,
        y=m01_hb_y,
        horizons=HORIZONS,
        p_2007=P_2007.astype(np.float32),
        p_t3_scratch=P_t3_scratch.astype(np.float32),
        p_t3_mix=P_t3_mix.astype(np.float32),
        p_m01_3stage=P_m01.astype(np.float32),
        p_t3m_scratch_50_50=P_t3m_scratch_50.astype(np.float32),
        p_t3m_full_50_50=P_t3m_full_50.astype(np.float32),
        p_t3m_scratch_oof=P_t3m_scratch_oof.astype(np.float32),
        p_t3m_full_oof=P_t3m_full_oof.astype(np.float32),
    )

    copula_model = {
        "model": "T3M0001 6-phenomena shared-uniform copula parameters (5-fold protein-CV mean)",
        "horizons_ns": [1, 5, 10, 30, 50, 90],
        "t3_frozen_w": T3_FROZEN_W,
        "phenomenon_w": {phen: part2_results[phen]["phenomenon_oof_cv"]["mean_w"] for phen in PHENOMENA},
        "hb_form_oof_blend_scratch_m01": coef_scratch_oof,
        "hb_form_oof_blend_full_t3_2007_m01": coef_full_oof,
    }
    (OUT_DIR / "t3m0001_model_config.json").write_text(json.dumps(copula_model, indent=2) + "\n", encoding="utf-8")

    summary = {
        "experiment": "T3M0001_Step1_Integration_and_6Phenomena_Copula",
        "elapsed_sec": float(time.perf_counter() - t0),
        "copula_cpu_ms_all_117803_pairs": float(copula_ms),
        "part1_hb_form_integration": part1_results,
        "part2_all_6_phenomena_copula": part2_results,
    }
    (OUT_DIR / "t3m0001_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved T3M0001 results to {OUT_DIR} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
