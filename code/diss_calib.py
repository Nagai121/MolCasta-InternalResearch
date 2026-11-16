"""Trial G (from interrogation v1): separate calibration from
discrimination for the dissociation models via temperature
scaling. No new feature learning.

Models: per-lag GBM, HB dissociation (base14, base+win17) and
salt dissociation (base12, base+hist8), train 13 proteins,
tests 1mix_A / 2qt4_A, lags 10/50/200/900.
Temperature variants, all fitted on protein-level cross-fitted
(out-of-fold) predictions over the training proteins:
  global   one T for all lags
  perlag   one T per lag
  lagmodel T(lag) = exp(a + b * log10(lag))
Applied unchanged to the test proteins (transfer test). An
oracle T fitted on the test set itself is reported only as a
diagnostic upper bound. AUC must not move (T > 0 is monotone).
Output: results_calib.json
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from scipy.optimize import minimize_scalar, minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from rod_eval import evaluate
from window_eval import PROTEINS, GBM
from diss_eval import load_hb, load_salt

LAGS = {10: 3, 50: 5, 200: 7, 900: 9}
RNG = np.random.default_rng(0)
TESTS = ["1mix_A", "2qt4_A"]


def cap(X, y, n=150_000):
    if len(y) <= n:
        return X, y
    i = RNG.choice(len(y), n, replace=False)
    return X[i], y[i]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def nll_of(z, y, T):
    q = np.clip(1 / (1 + np.exp(-z / T)), 1e-7, 1 - 1e-7)
    return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))


def fit_T(z, y):
    r = minimize_scalar(lambda T: nll_of(z, y, T), bounds=(0.05, 20),
                        method="bounded")
    return float(r.x)


def apply_T(p, T):
    return 1 / (1 + np.exp(-logit(p) / T))


def load_all(kind):
    """-> {protein: {arm: (X, Ybond, V)}} dissociation rows only."""
    data = {}
    for p in PROTEINS:
        if kind == "hb":
            X, W, T, S, Y, V = load_hb(p)
            m = S.astype(bool)
            X, W, Y, V = X[m], W[m], Y[m], V[m]
            data[p] = {"base": (X, Y, V),
                       "base+win": (np.concatenate([X, W], 1), Y, V)}
        else:
            X, H, O, S, Y, V = load_salt(p)
            m = (O >= 49) & S.astype(bool)
            X, H, Y, V = X[m], H[m], Y[m], V[m]
            data[p] = {"base": (X, Y, V),
                       "base+hist": (np.concatenate([X, H], 1), Y, V)}
    return data


def run(kind):
    data = load_all(kind)
    out = {}
    for arm in next(iter(data.values())).keys():
        out[arm] = {}
        for test in TESTS:
            train = [p for p in PROTEINS if p != test]
            oof = {lag: ([], []) for lag in LAGS}
            test_pred = {}
            for lag, li in LAGS.items():
                for p in train:  # cross-fitted OOF on train proteins
                    Xo = np.concatenate([data[q][arm][0] for q in train if q != p])
                    Yo = np.concatenate([data[q][arm][1] for q in train if q != p])
                    Vo = np.concatenate([data[q][arm][2] for q in train if q != p])
                    mtr = Vo[:, li] > 0
                    Xf, yf = cap(Xo[mtr], ~Yo[mtr, li])
                    g = HistGradientBoostingClassifier(**GBM).fit(Xf, yf)
                    Xp, Yp, Vp = data[p][arm]
                    mp = Vp[:, li] > 0
                    oof[lag][0].append(g.predict_proba(Xp[mp])[:, 1])
                    oof[lag][1].append(~Yp[mp, li])
                Xa = np.concatenate([data[q][arm][0] for q in train])
                Ya = np.concatenate([data[q][arm][1] for q in train])
                Va = np.concatenate([data[q][arm][2] for q in train])
                mtr = Va[:, li] > 0
                Xf, yf = cap(Xa[mtr], ~Ya[mtr, li])
                g = HistGradientBoostingClassifier(**GBM).fit(Xf, yf)
                Xt, Yt, Vt = data[test][arm]
                mte = Vt[:, li] > 0
                test_pred[lag] = (g.predict_proba(Xt[mte])[:, 1], ~Yt[mte, li])
            zl = np.concatenate([logit(np.concatenate(oof[l][0])) for l in LAGS])
            yl = np.concatenate([np.concatenate(oof[l][1]) for l in LAGS]).astype(float)
            Tg = fit_T(zl, yl)
            Tpl = {lag: fit_T(logit(np.concatenate(oof[lag][0])),
                              np.concatenate(oof[lag][1]).astype(float))
                   for lag in LAGS}

            def nll_ab(ab):
                a, b = ab
                tot, cnt = 0.0, 0
                for lag in LAGS:
                    T = np.exp(a + b * np.log10(lag))
                    z = logit(np.concatenate(oof[lag][0]))
                    yy = np.concatenate(oof[lag][1]).astype(float)
                    tot += nll_of(z, yy, T) * len(yy)
                    cnt += len(yy)
                return tot / cnt
            r = minimize(nll_ab, x0=np.array([0.0, 0.0]), method="Nelder-Mead")
            a_, b_ = float(r.x[0]), float(r.x[1])
            res = {"T_global": Tg,
                   "T_perlag": {str(k): v for k, v in Tpl.items()},
                   "lagmodel_ab": [a_, b_], "lags": {}}
            for lag in LAGS:
                p, y = test_pred[lag]
                Tlm = float(np.exp(a_ + b_ * np.log10(lag)))
                To = fit_T(logit(p), y.astype(float))
                ev_o = evaluate(y, apply_T(p, To))
                res["lags"][lag] = {
                    "raw": evaluate(y, p),
                    "global": evaluate(y, apply_T(p, Tg)),
                    "perlag": evaluate(y, apply_T(p, Tpl[lag])),
                    "lagmodel": evaluate(y, apply_T(p, Tlm)),
                    "oracle": {"brier": ev_o["brier"], "logloss": ev_o["logloss"],
                               "T": To},
                }
            out[arm][test] = res
            print(kind, arm, test, "Tg", round(Tg, 3),
                  "Tpl", {k: round(v, 2) for k, v in Tpl.items()},
                  "ab", [round(a_, 2), round(b_, 2)], flush=True)
    return out


if __name__ == "__main__":
    out = {"hb": run("hb"), "salt": run("salt")}
    Path("results_calib.json").write_text(json.dumps(out, indent=1, default=str))
    print("saved results_calib.json", flush=True)
