"""X1: learned probability-field model (single-structure LPD, learned version).

Pre-registered in outside/CANDIDATES.md (X1) before any run.

Model form (NOT a free classifier): for a candidate pair with donor-acceptor
distance d at time t, the future relative position is Gaussian with isotropic
variance sigma^2, so
    p(form by 1 ns) = ncx2.cdf(3.5^2 / sigma^2, df=3, nc=d^2 / sigma^2),
    sigma^2 = scale * spread_pred / 3 + 4 * D * tau,  tau = 1 ns, drift = 0
(following the LPD selection result alpha=0).

spread_pred: HistGradientBoostingRegressor from single-structure features
(base14 + rich104) to log(tr cov_d + tr cov_a), where the target covariances
are measured from the 50 frames ending at t (lpd cache). Trajectory data is
used ONLY as the regression target during training; inference uses the
predicted spread from the single structure alone.

scale and D are fitted on the training proteins only, by pooled Log Loss
grid search. Arms:
  const_field   : sigma^2 = single constant fitted on train (distance-only form)
  learned_field : main arm, predicted spread
  oracle_field  : DIAGNOSTIC ONLY (uses measured spread at test time, i.e.
                  trajectory input; not a candidate model). Separates
                  "spread not predictable from structure" from "form wrong".

Criteria (fixed in CANDIDATES.md):
  hit    : learned_field AUC >= 0.9343 on 1mix_A -> confirm on 2qt4_A
  fail   : learned_field AUC < 0.9200 and LogLoss >= 0.1454 -> form closed

Supervision (long-running-experiment skill): three checkpointed stages,
each skipped when its marker exists, so a VM restart loses at most one stage.
  stage A: outside/cache/x1_cache_{TEST}.npz   (capped train + full test rows)
  stage B: outside/cache/x1_pred_{TEST}.npz    (spread predictions + fitted
                                                scale/D/const, JSON marker)
  stage C: outside/results/results_x1_{TEST}.json  (final)
Entry point for the watchdog: outside/run_x1.sh (loops until stage C exists).

Impl notes: v1 (cap 40000, 500 iters) died in the regressor fit on this
throttled VM (~17 min CPU, no result); v2 (cap 30000, 300 iters) was killed
by a runtime restart during the fit. v3 keeps the form, arms and criteria,
uses checkpointed stages and trains the spread regressor on a
12000-rows/protein subset (156k rows) of the capped cache.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/hatch/workspace/rod-survival-exp")
from scipy.stats import ncx2
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

from rod_eval import evaluate

BASE = Path("/home/hatch/workspace/rod-survival-exp")
CACHE = BASE / "outside" / "cache"
RESULTS = BASE / "outside" / "results"
PROTEINS = ["1bgf_A", "1ifg_A", "1j8r_A", "1mix_A", "1msc_A", "1qw2_A", "2b0a_A",
            "2cg7_A", "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A"]
LAG = 10
HB_R = 3.5
CAP = 30000          # rows/protein kept in the stage-A cache
REG_CAP = 12000      # rows/protein used to fit the spread regressor
TEST = sys.argv[1] if len(sys.argv) > 1 else "1mix_A"


def load(protein):
    Xs, Rs, ys, sps = [], [], [], []
    for r in (1, 2, 3):
        z = np.load(BASE / f"win_hb_atlas-{protein}-analysis-R{r}.npz")
        f = np.load(BASE / f"rich_hb_atlas-{protein}-analysis-R{r}.npz")
        lp = np.load(BASE / f"lpd_hb_atlas-{protein}-analysis-R{r}.npz")
        assert np.array_equal(z["d_atom"], lp["d_atom"])
        li = int(np.where(z["lags"] == LAG)[0][0])
        m = (~z["state"]) & z["valid"][:, li]
        Xs.append(z["X"][m]); Rs.append(f["R"][m]); ys.append(z["Y"][m, li])
        cov_d = lp["cov_d"][m].astype(np.float64)
        cov_a = lp["cov_a"][m].astype(np.float64)
        tr = (cov_d[:, 0] + cov_d[:, 3] + cov_d[:, 5]
              + cov_a[:, 0] + cov_a[:, 3] + cov_a[:, 5])
        sps.append(tr)
    return (np.concatenate(Xs), np.concatenate(Rs),
            np.concatenate(ys), np.concatenate(sps))


def cap_idx(n, k, seed):
    if n <= k:
        return np.arange(n)
    return np.random.default_rng(seed).choice(n, k, replace=False)


def field_p(dist, sigma2):
    sigma2 = np.maximum(sigma2, 1e-9)
    p = ncx2.cdf(HB_R * HB_R / sigma2, 3, (dist * dist) / sigma2)
    return np.clip(p, 1e-6, 1 - 1e-6)


def stage_a():
    path = CACHE / f"x1_cache_{TEST}.npz"
    if path.exists():
        print("stage A: cache exists, skip", flush=True)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    Ftr, ytr, dtr, lsp_tr, pid_tr = [], [], [], [], []
    for i, p in enumerate([q for q in PROTEINS if q != TEST]):
        X, R, y, sp = load(p)
        idx = cap_idx(len(y), CAP, 0)
        Ftr.append(np.concatenate([X, R], axis=1)[idx])
        ytr.append(y[idx]); dtr.append(X[idx, 0])
        lsp_tr.append(np.log(np.maximum(sp[idx], 1e-9)))
        pid_tr.append(np.full(len(idx), i, dtype=np.int32))
        print("A: loaded(train)", p, len(y), flush=True)
    X, R, yte, sp_te = load(TEST)
    np.savez_compressed(
        path, Ftr=np.concatenate(Ftr), ytr=np.concatenate(ytr),
        dtr=np.concatenate(dtr), lsp_tr=np.concatenate(lsp_tr),
        pid_tr=np.concatenate(pid_tr),
        Fte=np.concatenate([X, R], axis=1), yte=yte, dte=X[:, 0],
        sp_te=sp_te)
    print("A: saved", path, flush=True)


def stage_b():
    pred_path = CACHE / f"x1_pred_{TEST}.npz"
    meta_path = CACHE / f"x1_fit_{TEST}.json"
    if pred_path.exists() and meta_path.exists():
        print("stage B: predictions exist, skip", flush=True)
        return
    z = np.load(CACHE / f"x1_cache_{TEST}.npz")
    Ftr, lsp_tr, pid = z["Ftr"], z["lsp_tr"], z["pid_tr"]
    # regression subset: REG_CAP rows per protein
    sel = []
    for i in np.unique(pid):
        rows = np.where(pid == i)[0]
        sel.append(rows[cap_idx(len(rows), REG_CAP, 3)])
    sel = np.concatenate(sel)
    reg = HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.08, max_leaf_nodes=63,
        min_samples_leaf=40, random_state=0, early_stopping=True,
        n_iter_no_change=25).fit(Ftr[sel], lsp_tr[sel])
    lsp_tr_pred = reg.predict(Ftr)
    r2_tr = float(r2_score(lsp_tr[sel], reg.predict(Ftr[sel])))
    print(f"B: regressor fitted on {len(sel)} rows, R2(log spread, fit subset) "
          f"{r2_tr:.4f}, n_iter {reg.n_iter_}", flush=True)
    # fit scale & D on a train subsample by Log Loss
    ytr, dtr = z["ytr"], z["dtr"]
    sub = cap_idx(len(ytr), 150000, 1)
    ys_, ds_, sps_ = ytr[sub], dtr[sub], np.exp(lsp_tr_pred[sub])
    best = None
    for scale in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        for D in (0.0, 0.05, 0.15, 0.45, 1.0):
            ll = evaluate(ys_, field_p(ds_, scale * sps_ / 3.0 + 4.0 * D))["logloss"]
            if best is None or ll < best[0]:
                best = (ll, scale, D)
    _, scale, D = best
    best_c = None
    for c in np.exp(np.linspace(np.log(0.05), np.log(20.0), 25)):
        ll = evaluate(ys_, field_p(ds_, np.full(len(ys_), c)))["logloss"]
        if best_c is None or ll < best_c[0]:
            best_c = (ll, float(c))
    print(f"B: fitted scale {scale}  D {D}  const_sigma2 {best_c[1]:.4f}", flush=True)
    lsp_te_pred = reg.predict(z["Fte"])
    r2_te = float(r2_score(np.log(np.maximum(z["sp_te"], 1e-9)), lsp_te_pred))
    print(f"B: spread R2 on test {r2_te:.4f}", flush=True)
    np.savez_compressed(pred_path, lsp_tr_pred=lsp_tr_pred,
                        lsp_te_pred=lsp_te_pred)
    meta_path.write_text(json.dumps(
        {"scale": scale, "D": D, "const_sigma2": best_c[1],
         "spread_r2_fit_subset": r2_tr, "spread_r2_test": r2_te,
         "n_reg_rows": int(len(sel)), "n_iter": int(reg.n_iter_)}, indent=1))
    print("B: saved", pred_path, flush=True)


def stage_c():
    out_path = RESULTS / f"results_x1_{TEST}.json"
    if out_path.exists():
        print("stage C: results exist, skip", flush=True)
        return
    z = np.load(CACHE / f"x1_cache_{TEST}.npz")
    pr = np.load(CACHE / f"x1_pred_{TEST}.npz")
    meta = json.loads((CACHE / f"x1_fit_{TEST}.json").read_text())
    yte, dte, sp_te = z["yte"], z["dte"].astype(np.float64), z["sp_te"]
    scale, D, c_const = meta["scale"], meta["D"], meta["const_sigma2"]
    arms = {}
    arms["const_field"] = evaluate(
        yte, field_p(dte, np.full(len(yte), c_const)))
    arms["learned_field"] = evaluate(
        yte, field_p(dte, scale * np.exp(pr["lsp_te_pred"]) / 3.0 + 4.0 * D))
    arms["oracle_field_DIAGNOSTIC"] = evaluate(
        yte, field_p(dte, scale * sp_te / 3.0 + 4.0 * D))
    arms["constant"] = evaluate(yte, np.full(len(yte), float(z["ytr"].mean())))
    for tag, m in arms.items():
        print(f"{tag:26s} AUC {m['auc']:.4f}  Brier {m['brier']:.4f}  "
              f"LogLoss {m['logloss']:.4f}  ECE {m['ece']:.4f}", flush=True)
    out = {"trial": "X1", "test_protein": TEST, "lag": LAG, "fitted": meta,
           "n_train_cache": int(len(z["ytr"])), "n_test": int(len(yte)),
           "test_pos_rate": float(yte.mean()), "arms": arms,
           "reference_trial38_1mix": {"auc": 0.9293, "brier": 0.0441,
                                      "logloss": 0.1454}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    print("C: saved", out_path, flush=True)


def main():
    t0 = time.time()
    stage_a(); print(f"stage A done ({time.time()-t0:.0f}s)", flush=True)
    stage_b(); print(f"stage B done ({time.time()-t0:.0f}s)", flush=True)
    stage_c(); print(f"stage C done ({time.time()-t0:.0f}s)", flush=True)
    print("X1_DONE", flush=True)


if __name__ == "__main__":
    main()
