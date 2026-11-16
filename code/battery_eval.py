"""Battery Stage 1: static enrichment + distillation arms.

HB formation, lag 10, tests 1mix_A and 2qt4_A. Arms:
  base14        win-cache X
  base+win      X + true window W (reference)
  rich          X + rich statics R
  rich_notype   X + R without type_ columns
  rich+win      X + R + W (key control)
  base+distill  X + window predicted from statics (GBM regressors)
  rich+distill  X + R + predicted window
Recovery = (AUC_arm - AUC_base) / (AUC_base+win - AUC_base).

Memory note (2026-11-16): the 22:38 UTC run was SIGKILLed after the
6th arm of 1mix_A, minutes after campaign095.py started and loaded
~2.5 GB of camp_R data on the same 7.7 GB machine. This version keeps
the exact same data, caps, seeds, models and arm order, but no longer
holds all seven arm matrices at once and frees the distillation pool
and regressors before the arm fits, roughly halving peak memory.
"""

import gc
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from rod_eval import evaluate
from window_eval import PROTEINS, GBM, LAG_IDX

LI = LAG_IDX[10]
REG = dict(max_iter=250, learning_rate=0.08, max_leaf_nodes=63, random_state=0)


def load(protein):
    Xs, Rs, Ws, ys = [], [], [], []
    for r in (1, 2, 3):
        z = np.load(f"win_hb_atlas-{protein}-analysis-R{r}.npz")
        q = np.load(f"rich_hb_atlas-{protein}-analysis-R{r}.npz")
        m = (~z["state"]) & z["valid"][:, LI]
        Xs.append(z["X"][m])
        Rs.append(q["R"][m])
        Ws.append(z["W"][m])
        ys.append(z["Y"][:, LI][m])
    names = np.load(f"rich_hb_atlas-{protein}-analysis-R1.npz")["names_R"]
    return (
        np.concatenate(Xs),
        np.concatenate(Rs),
        np.concatenate(Ws),
        np.concatenate(ys),
        names,
    )


def cap(arrays, y, nmax=40000):
    if len(y) <= nmax:
        return arrays, y
    idx = np.random.default_rng(0).choice(len(y), nmax, replace=False)
    return [a[idx] for a in arrays], y[idx]


def main():
    out = {}
    for test in ["1mix_A", "2qt4_A"]:
        Xtr, Rtr, Wtr, ytr = [], [], [], []
        reg_pool = []
        for p in PROTEINS:
            if p == test:
                continue
            X, R, W, y, names = load(p)
            # cap the distillation pool per protein: the uncapped
            # pool OOM-killed the first two runs (13 x ~870k rows)
            if len(y) > 30000:
                pi = np.random.default_rng(2).choice(len(y), 30000, replace=False)
                reg_pool.append((X[pi], R[pi], W[pi]))
            else:
                reg_pool.append((X, R, W))
            (Xc, Rc, Wc), yc = cap([X, R, W], y)
            Xtr.append(Xc)
            Rtr.append(Rc)
            Wtr.append(Wc)
            ytr.append(yc)
        Xtr = np.concatenate(Xtr)
        Rtr = np.concatenate(Rtr)
        Wtr = np.concatenate(Wtr)
        ytr = np.concatenate(ytr)
        Xte, Rte, Wte, yte, names = load(test)
        notype = np.array([not n.startswith("type_") for n in names])
        # distillation: predict each window feature from statics.
        # Single concatenated pool [X|R|W] instead of three separate
        # copies (PX/PR/PW); the row sample below is identical to
        # the old code (same rng seed, same pool length).
        P = np.concatenate(
            [np.concatenate([x, r, w], axis=1) for x, r, w in reg_pool], axis=0
        )
        del reg_pool
        n_feat = Xtr.shape[1] + Rtr.shape[1]
        idx = np.random.default_rng(1).choice(len(P), min(200000, len(P)), replace=False)
        S_fit = P[idx, :n_feat]
        PW_sub = P[idx, n_feat:]
        del P
        gc.collect()
        regs = []
        for k in range(PW_sub.shape[1]):
            g = HistGradientBoostingRegressor(**REG).fit(S_fit, PW_sub[:, k])
            regs.append(g)
        del S_fit, PW_sub
        gc.collect()

        def distill(X, R):
            S = np.concatenate([X, R], axis=1)
            return np.stack([g.predict(S) for g in regs], axis=1).astype(np.float32)

        Wtr_hat = distill(Xtr, Rtr)
        Wte_hat = distill(Xte, Rte)
        del regs
        gc.collect()
        # Fit one arm at a time instead of materialising all seven
        # arm matrices up front; same arms, same order, same models.
        arm_defs = [
            ("base14", lambda: (Xtr, Xte)),
            (
                "base+win",
                lambda: (
                    np.concatenate([Xtr, Wtr], 1),
                    np.concatenate([Xte, Wte], 1),
                ),
            ),
            (
                "rich",
                lambda: (
                    np.concatenate([Xtr, Rtr], 1),
                    np.concatenate([Xte, Rte], 1),
                ),
            ),
            (
                "rich_notype",
                lambda: (
                    np.concatenate([Xtr, Rtr[:, notype]], 1),
                    np.concatenate([Xte, Rte[:, notype]], 1),
                ),
            ),
            (
                "rich+win",
                lambda: (
                    np.concatenate([Xtr, Rtr, Wtr], 1),
                    np.concatenate([Xte, Rte, Wte], 1),
                ),
            ),
            (
                "base+distill",
                lambda: (
                    np.concatenate([Xtr, Wtr_hat], 1),
                    np.concatenate([Xte, Wte_hat], 1),
                ),
            ),
            (
                "rich+distill",
                lambda: (
                    np.concatenate([Xtr, Rtr, Wtr_hat], 1),
                    np.concatenate([Xte, Rte, Wte_hat], 1),
                ),
            ),
        ]
        res = {}
        for tag, build in arm_defs:
            A, B = build()
            m = HistGradientBoostingClassifier(**GBM).fit(A, ytr)
            res[tag] = evaluate(yte, m.predict_proba(B)[:, 1])
            print(
                f"{test} {tag:14s} AUC {res[tag]['auc']:.4f} Brier {res[tag]['brier']:.4f} "
                f"LogLoss {res[tag]['logloss']:.4f}",
                flush=True,
            )
            del A, B, m
            gc.collect()
        gw = res["base+win"]["auc"] - res["base14"]["auc"]
        for tag in res:
            res[tag]["auc_gain_recovered"] = float(
                (res[tag]["auc"] - res["base14"]["auc"]) / gw
            )
        out[test] = res
        del Xtr, Rtr, Wtr, Wtr_hat, Xte, Rte, Wte, Wte_hat, res
        gc.collect()
    Path("results_battery1.json").write_text(json.dumps(out, indent=1))
    print("saved results_battery1.json")


if __name__ == "__main__":
    main()
