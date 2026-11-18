"""Battery round 2, trial 4: quantile distillation.

Round-1 distillation predicted only the conditional mean of each of the
17 window statistics. Here each statistic is predicted at three
quantiles (q10 / q50 / q90) with HistGBM quantile loss, so the student
also sees the predicted spread (q90 - q10 is inside the 51 features).

Regressors are fitted on a 60k-row sample of the per-protein-capped
distillation pool (same construction as battery_eval: 30k rows per
training protein, seed 2; subsample seed 1), max_iter=120.
Arms: base14, rich, base+win (reference), quantile_distill
([X|R|51 quantile predictions]). Recovery vs base14/base+win.
"""
import gc
import sys

import numpy as np

sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingRegressor

from battery2_common import (PROTEINS, load, cap, train_test, base_arms,
                             add_recovery, save_partial, load_partial, REG)

REG_Q = dict(max_iter=120, learning_rate=0.08, max_leaf_nodes=63,
             random_state=0)
QUANTILES = (0.10, 0.50, 0.90)
FIT_ROWS = 60000


def main():
    out = load_partial("results_battery2_t4.json")
    for test in ["1mix_A", "2qt4_A"]:
        if test in out:
            print(f"{test} already done, skipping", flush=True)
            continue
        (Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte,
         train_prots, train_counts) = train_test(test)
        import json
        from pathlib import Path as _P
        ck = _P(f"ckpt_t4_{test}.json")
        res = json.loads(ck.read_text()) if ck.exists() else {}

        def save_ck():
            ck.write_text(json.dumps(res, indent=1))

        if not all(k in res for k in ("base14", "rich", "base+win")):
            res.update(base_arms(Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte))
            save_ck()

        # ---- quantile predictions, cached as npz (51 fits are the cost) ----
        qpath = _P(f"quant_t4_{test}.npz")
        if qpath.exists():
            z = np.load(qpath)
            Qtr, Qte = z["Qtr"], z["Qte"]
            print(f"{test} quantile predictions loaded from cache", flush=True)
        else:
            # distillation pool (same construction as battery_eval)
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
            models = []
            for k in range(PW_sub.shape[1]):
                for q in QUANTILES:
                    g = HistGradientBoostingRegressor(
                        loss="quantile", quantile=q, **REG_Q).fit(S_fit, PW_sub[:, k])
                    models.append(g)
                gc.collect()
                print(f"{test} quantile stat {k}/17 fitted", flush=True)

            def predict_q(X, R):
                S = np.concatenate([X, R], axis=1)
                return np.stack([g.predict(S).astype(np.float32)
                                 for g in models], axis=1)

            Qtr = predict_q(Xtr, Rtr)
            Qte = predict_q(Xte, Rte)
            del models, S_fit, PW_sub
            gc.collect()
            np.savez(qpath, Qtr=Qtr, Qte=Qte)
            print(f"{test} quantile predictions cached", flush=True)

        from battery2_common import fit_eval
        if "quantile_distill" not in res:
            res["quantile_distill"] = fit_eval(
                np.concatenate([Xtr, Rtr, Qtr], 1),
                np.concatenate([Xte, Rte, Qte], 1), ytr, yte)
            print(f"{test} quantile_distill AUC {res['quantile_distill']['auc']:.4f}",
                  flush=True)
            save_ck()
        out[test] = add_recovery(res)
        ck.unlink(missing_ok=True)
        save_partial("results_battery2_t4.json", out)
        del Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte, Qtr, Qte, res
        gc.collect()


if __name__ == "__main__":
    main()
