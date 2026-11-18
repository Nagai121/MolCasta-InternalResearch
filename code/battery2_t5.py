"""Battery round 2, trial 5: field-style distillation.

Idea (from the DESIGN7 field experiment): an atom's future position is
a Gaussian field with mean = its position at t and a spread learned
from history. Here the spread is not taken from the ENM Hessian but
learned from the structure: GBM regressors predict the pair-distance
spread sigma_da (w50 std, W col 10), the short-window spread sigma_w10
(W col 2) and the C-alpha spread sigma_caca (W col 16) from [X|R].
Assuming the D-A distance is Gaussian with mean d0 (known from X) and
the predicted spread, the probability that the distance is below a
threshold is analytic: Phi((thr - d0)/sigma). Those probabilities plus
the predicted spreads are the field features.

This differs from trial 1 (which predicts all 17 window statistics
directly) and from ENM (whose sigma comes from the Hessian, not from
learning). What is NOT done here: predicting a per-atom spread for
every atom (the pair-level caches hold no per-atom fluctuation target),
so the field is realised at pair level; that limitation is recorded.

Regressors: same settings as battery_eval (REG, 200k-row fit sample).
Arms: base14, rich, base+win (reference), field ([X|R|7 field
features]). Recovery vs base14/base+win.
"""
import gc
import sys

import numpy as np

sys.path.insert(0, ".")
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor

from battery2_common import (PROTEINS, load, cap, train_test, base_arms,
                             add_recovery, save_partial, load_partial, REG)

# W columns: 2 = w10 std, 10 = w50 std, 16 = C-alpha std
SIGMA_COLS = (2, 10, 16)
FIT_ROWS = 200000


def field_feats(X, sig_w10, sig_w50, sig_caca):
    d0 = X[:, 0].astype(np.float64)
    dca = X[:, 1].astype(np.float64)
    s10 = np.maximum(sig_w10, 1e-3)
    s50 = np.maximum(sig_w50, 1e-3)
    sca = np.maximum(sig_caca, 1e-3)
    return np.stack([
        sig_w50,
        norm.cdf((3.5 - d0) / s50),
        norm.cdf((4.5 - d0) / s50),
        sig_caca,
        norm.cdf((3.5 - dca) / sca),
        sig_w10,
        norm.cdf((3.5 - d0) / s10),
    ], axis=1).astype(np.float32)


def main():
    out = load_partial("results_battery2_t5.json")
    for test in ["1mix_A", "2qt4_A"]:
        if test in out:
            print(f"{test} already done, skipping", flush=True)
            continue
        (Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte,
         train_prots, train_counts) = train_test(test)
        import json
        from pathlib import Path as _P
        ck = _P(f"ckpt_t5_{test}.json")
        res = json.loads(ck.read_text()) if ck.exists() else {}

        def save_ck():
            ck.write_text(json.dumps(res, indent=1))

        if not all(k in res for k in ("base14", "rich", "base+win")):
            res.update(base_arms(Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte))
            save_ck()

        # ---- field features, cached as npz ----
        fpath = _P(f"field_t5_{test}.npz")
        if fpath.exists():
            z = np.load(fpath)
            Ftr, Fte = z["Ftr"], z["Fte"]
            print(f"{test} field features loaded from cache", flush=True)
        else:
            P = []
            for p in train_prots:
                X, R, W, y = load(p)
                (Xc, Rc, Wc), yc = cap([X, R, W], y, nmax=30000, seed=2)
                P.append(np.concatenate([Xc, Rc, Wc], axis=1))
                del X, R, W, y
                gc.collect()
            P = np.concatenate(P, axis=0)
            n_feat = Xtr.shape[1] + Rtr.shape[1]
            idx = np.random.default_rng(1).choice(len(P), min(FIT_ROWS, len(P)),
                                                  replace=False)
            S_fit = P[idx, :n_feat]
            PW_sub = P[idx, n_feat:]
            del P
            gc.collect()
            regs = []
            for k in SIGMA_COLS:
                g = HistGradientBoostingRegressor(**REG).fit(S_fit, PW_sub[:, k])
                regs.append(g)
                print(f"{test} sigma regressor col {k} done", flush=True)
            del S_fit, PW_sub
            gc.collect()

            def predict_sigma(X, R):
                S = np.concatenate([X, R], axis=1)
                return [g.predict(S).astype(np.float32) for g in regs]

            s10_tr, s50_tr, sca_tr = predict_sigma(Xtr, Rtr)
            s10_te, s50_te, sca_te = predict_sigma(Xte, Rte)
            del regs
            gc.collect()
            Ftr = field_feats(Xtr, s10_tr, s50_tr, sca_tr)
            Fte = field_feats(Xte, s10_te, s50_te, sca_te)
            np.savez(fpath, Ftr=Ftr, Fte=Fte)
            print(f"{test} field features cached", flush=True)

        from battery2_common import fit_eval
        if "field" not in res:
            res["field"] = fit_eval(
                np.concatenate([Xtr, Rtr, Ftr], 1),
                np.concatenate([Xte, Rte, Fte], 1), ytr, yte)
            print(f"{test} field AUC {res['field']['auc']:.4f}", flush=True)
            save_ck()
        out[test] = add_recovery(res)
        ck.unlink(missing_ok=True)
        save_partial("results_battery2_t5.json", out)
        del Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte, Ftr, Fte, res
        gc.collect()


if __name__ == "__main__":
    main()
