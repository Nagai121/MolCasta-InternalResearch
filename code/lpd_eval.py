"""LPD proof of concept evaluation (DESIGN7).

HB formation, lag 10 (1 ns), train 13 proteins / test 1mix_A
(2qt4_A as confirmation). Arms: field alone (analytic noncentral
chi-square probability), base GBM, base+window GBM, base+field
GBM, base+window+field GBM. Field evolution parameters (drift
damping alpha, diffusion D) are selected on the training
proteins only, on a pooled subsample, by field-alone AUC.

Memory: proteins are loaded one at a time and reduced to the
needed subsample / capped training rows before the next load.
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from scipy.stats import ncx2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from rod_eval import evaluate

GBM = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=0)
PROTEINS = ["1bgf_A", "1ifg_A", "1j8r_A", "1mix_A", "1msc_A", "1qw2_A", "2b0a_A",
            "2cg7_A", "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A"]
TEST = sys.argv[1] if len(sys.argv) > 1 else "1mix_A"
LAG = 10
CENTRE = 24.5          # window centre, frames before t
HB_R = 3.5
ALPHAS = (0.0, 0.5, 1.0)
DIFFS = (0.0, 0.05, 0.15, 0.45)   # A^2 / ns
FIELD_NAMES = ["p_field", "logit_p_field", "future_dist", "dist_t",
               "sigma_diff", "spread_t", "closing_speed", "rel_speed"]


def load(protein):
    Xs, Ws, ys, raws, boxs = [], [], [], [], []
    for r in (1, 2, 3):
        z = np.load(f"win_hb_atlas-{protein}-analysis-R{r}.npz")
        f = np.load(f"lpd_hb_atlas-{protein}-analysis-R{r}.npz")
        assert np.array_equal(z["d_atom"], f["d_atom"])
        assert np.array_equal(z["a_atom"], f["a_atom"])
        assert np.array_equal(z["origin"], f["origin"])
        li = int(np.where(z["lags"] == LAG)[0][0])
        m = (~z["state"]) & z["valid"][:, li]
        Xs.append(z["X"][m]); Ws.append(z["W"][m]); ys.append(z["Y"][m, li])
        raw = np.concatenate([f["mu_d"][m], f["cov_d"][m], f["vel_d"][m],
                              f["mu_a"][m], f["cov_a"][m], f["vel_a"][m]], axis=1)
        raws.append(raw)
        boxs.append(np.full(int(m.sum()), float(f["box"]), dtype=np.float32))
    return (np.concatenate(Xs), np.concatenate(Ws), np.concatenate(ys),
            np.concatenate(raws), np.concatenate(boxs))


def _mic(d, box):
    b = box[:, None].astype(np.float64)
    return d - b * np.round(d / b)


def field_feats(raw, box, alpha, D):
    """raw columns: mu_d(3) cov_d(6) vel_d(3) mu_a(3) cov_a(6) vel_a(3).
    Returns (p_field, F) with F the 8 GBM field features."""
    raw = raw.astype(np.float64)
    mu_d, cov_d, vel_d = raw[:, 0:3], raw[:, 3:9], raw[:, 9:12]
    mu_a, cov_a, vel_a = raw[:, 12:15], raw[:, 15:21], raw[:, 21:24]
    lag_ns = LAG / 10.0
    mu_d_t = mu_d + vel_d * CENTRE
    mu_a_t = mu_a + vel_a * CENTRE
    mu_d_f = mu_d + vel_d * (CENTRE + alpha * LAG)
    mu_a_f = mu_a + vel_a * (CENTRE + alpha * LAG)
    diff_t = _mic(mu_d_t - mu_a_t, box)
    diff_f = _mic(mu_d_f - mu_a_f, box)
    dist_t = np.linalg.norm(diff_t, axis=1)
    dist_f = np.linalg.norm(diff_f, axis=1)
    tr_d = cov_d[:, 0] + cov_d[:, 3] + cov_d[:, 5]
    tr_a = cov_a[:, 0] + cov_a[:, 3] + cov_a[:, 5]
    # Sigma' = Sigma + 2 D tau I per atom; the difference of the
    # two fields adds both diffusion terms.
    sigma2 = (tr_d + tr_a) / 3.0 + 4.0 * D * lag_ns
    sigma2 = np.maximum(sigma2, 1e-9)
    nc = (dist_f * dist_f) / sigma2
    p = ncx2.cdf(HB_R * HB_R / sigma2, 3, nc)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    axis = -diff_t / np.maximum(dist_t, 1e-9)[:, None]   # D -> A direction
    rel_vel = vel_d - vel_a
    closing = (rel_vel * axis).sum(axis=1)
    F = np.stack([p, np.log(p / (1 - p)), dist_f, dist_t, np.sqrt(sigma2),
                  np.sqrt(np.maximum(tr_d, 0)) + np.sqrt(np.maximum(tr_a, 0)),
                  closing, np.linalg.norm(rel_vel, axis=1)], axis=1)
    return p, F.astype(np.float32)


def subsample_idx(n, k, seed):
    if n <= k:
        return np.arange(n)
    return np.random.default_rng(seed).choice(n, k, replace=False)


def main():
    train_proteins = [p for p in PROTEINS if p != TEST]

    # --- selection subsamples (15k per training protein) ---
    sel = []
    for i, p in enumerate(train_proteins):
        X, W, y, raw, box = load(p)
        idx = subsample_idx(len(y), 15000, 1000 + i)
        sel.append((y[idx], raw[idx], box[idx]))
        print("loaded(sel)", p, len(y), flush=True)
    grid = {}
    for alpha in ALPHAS:
        for D in DIFFS:
            aucs = []
            for y_s, raw_s, box_s in sel:
                pp, _ = field_feats(raw_s, box_s, alpha, D)
                aucs.append(roc_auc_score(y_s, pp))
            grid[f"a{alpha}_D{D}"] = float(np.mean(aucs))
            print(f"select alpha {alpha} D {D}: mean AUC {np.mean(aucs):.4f}", flush=True)
    cand = sorted(grid.items(), key=lambda kv: -kv[1])[:3]
    pooled = {}
    for key, _ in cand:
        a_s, D_s = key[1:].split("_D")
        alpha_c, D_c = float(a_s), float(D_s)
        ys = np.concatenate([s[0] for s in sel])
        ps = np.concatenate([field_feats(s[1], s[2], alpha_c, D_c)[0] for s in sel])
        pooled[key] = float(roc_auc_score(ys, ps))
        print(f"pooled {key}: AUC {pooled[key]:.4f}", flush=True)
    best_key = max(pooled, key=pooled.get)
    a_s, D_s = best_key[1:].split("_D")
    alpha, D = float(a_s), float(D_s)
    print("selected", best_key, flush=True)
    del sel

    # --- training arrays (cap 40k per protein, as window_eval) ---
    Xtr, Wtr, Ftr, ytr = [], [], [], []
    for p in train_proteins:
        X, W, y, raw, box = load(p)
        idx = subsample_idx(len(y), 40000, 0)
        _, F = field_feats(raw[idx], box[idx], alpha, D)
        Xtr.append(X[idx]); Wtr.append(W[idx]); Ftr.append(F); ytr.append(y[idx])
        print("loaded(train)", p, flush=True)
    Xtr = np.concatenate(Xtr); Wtr = np.concatenate(Wtr)
    Ftr = np.concatenate(Ftr); ytr = np.concatenate(ytr)

    Xte, Wte, yte, rawte, boxte = load(TEST)
    p_field_te, Fte = field_feats(rawte, boxte, alpha, D)
    print("loaded(test)", TEST, len(yte), flush=True)

    out = {"test_protein": TEST, "lag": LAG, "selected": {"alpha": alpha, "D": D},
           "selection_grid_mean_auc": grid, "selection_pooled_auc": pooled,
           "field_names": FIELD_NAMES,
           "n_train": int(len(ytr)), "n_test": int(len(yte)),
           "test_pos_rate": float(yte.mean()), "arms": {}}
    arms = {"base14": (Xtr, Xte),
            "base+win": (np.concatenate([Xtr, Wtr], axis=1), np.concatenate([Xte, Wte], axis=1)),
            "base+field": (np.concatenate([Xtr, Ftr], axis=1), np.concatenate([Xte, Fte], axis=1)),
            "base+win+field": (np.concatenate([Xtr, Wtr, Ftr], axis=1),
                               np.concatenate([Xte, Wte, Fte], axis=1))}
    out["arms"]["field_alone"] = evaluate(yte, p_field_te)
    m = out["arms"]["field_alone"]
    print(f"field_alone      AUC {m['auc']:.4f} Brier {m['brier']:.4f} "
          f"LogLoss {m['logloss']:.4f} ECE {m['ece']:.4f}", flush=True)
    for tag, (Atr, Ate) in arms.items():
        clf = HistGradientBoostingClassifier(**GBM).fit(Atr, ytr)
        m = evaluate(yte, clf.predict_proba(Ate)[:, 1])
        out["arms"][tag] = m
        print(f"{tag:16s} AUC {m['auc']:.4f} Brier {m['brier']:.4f} "
              f"LogLoss {m['logloss']:.4f} ECE {m['ece']:.4f}", flush=True)
    out["arms"]["constant"] = evaluate(yte, np.full(len(yte), ytr.mean()))
    Path(f"results_lpd_{TEST}.json").write_text(json.dumps(out, indent=1))
    print("saved", f"results_lpd_{TEST}.json")


if __name__ == "__main__":
    main()
