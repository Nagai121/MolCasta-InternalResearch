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


OUT_PATH = Path("results_calib.json")


def save_all(all_out):
    tmp = OUT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(all_out, indent=1, default=str))
    tmp.replace(OUT_PATH)


PARTIAL_DIR = Path("calib_partials")


def partial_file(kind, arm, test, lag):
    return PARTIAL_DIR / f"{kind}_{arm}_{test}_lag{lag}.npz"


def run(kind, all_out):
    data = load_all(kind)
    out = all_out.setdefault(kind, {})
    for arm in next(iter(data.values())).keys():
        out.setdefault(arm, {})
        for test in TESTS:
            if test in out[arm]:
                print(kind, arm, test, "already done, skip", flush=True)
                continue
            train = [p for p in PROTEINS if p != test]
            oof = {}
            test_pred = {}
            for lag, li in LAGS.items():
                pf = partial_file(kind, arm, test, lag)
                if pf.exists():
                    e = np.load(pf)
                    oof[lag] = ([e["oof_p"]], [e["oof_y"]])
                    test_pred[lag] = (e["test_p"], e["test_y"])
                    print(kind, arm, test, "lag", lag,
                          "loaded from partial cache", flush=True)
                    continue
                op, oy = [], []
                for p in train:  # cross-fitted OOF on train proteins
                    Xo = np.concatenate([data[q][arm][0] for q in train if q != p])
                    Yo = np.concatenate([data[q][arm][1] for q in train if q != p])
                    Vo = np.concatenate([data[q][arm][2] for q in train if q != p])
                    mtr = Vo[:, li] > 0
                    Xf, yf = cap(Xo[mtr], ~Yo[mtr, li])
                    g = HistGradientBoostingClassifier(**GBM).fit(Xf, yf)
                    Xp, Yp, Vp = data[p][arm]
                    mp = Vp[:, li] > 0
                    op.append(g.predict_proba(Xp[mp])[:, 1])
                    oy.append(~Yp[mp, li])
                Xa = np.concatenate([data[q][arm][0] for q in train])
                Ya = np.concatenate([data[q][arm][1] for q in train])
                Va = np.concatenate([data[q][arm][2] for q in train])
                mtr = Va[:, li] > 0
                Xf, yf = cap(Xa[mtr], ~Ya[mtr, li])
                g = HistGradientBoostingClassifier(**GBM).fit(Xf, yf)
                Xt, Yt, Vt = data[test][arm]
                mte = Vt[:, li] > 0
                tp = g.predict_proba(Xt[mte])[:, 1]
                ty = ~Yt[mte, li]
                oof[lag] = (op, oy)
                test_pred[lag] = (tp, ty)
                PARTIAL_DIR.mkdir(exist_ok=True)
                tmpf = PARTIAL_DIR / "tmp_partial.npz"
                np.savez(tmpf, oof_p=np.concatenate(op),
                         oof_y=np.concatenate(oy), test_p=tp, test_y=ty)
                tmpf.replace(pf)
                print(kind, arm, test, "lag", lag, "cached", flush=True)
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
            save_all(all_out)
            for lag in LAGS:
                pf = partial_file(kind, arm, test, lag)
                if pf.exists():
                    pf.unlink()
            print(kind, arm, test, "Tg", round(Tg, 3),
                  "Tpl", {k: round(v, 2) for k, v in Tpl.items()},
                  "ab", [round(a_, 2), round(b_, 2)], flush=True)
    return out


if __name__ == "__main__":
    # Resumable: blocks already present in results_calib.json are
    # skipped and the file is rewritten after every block. Within
    # a block, each lag's OOF and test predictions are cached in
    # calib_partials/ as soon as the lag finishes, so a restart
    # loses at most one lag of one block. Note: resuming shifts
    # the shared RNG stream, so capped subsamples can differ in
    # the last digits from an uninterrupted run; the protocol
    # (data, caps, model, criteria) is unchanged.
    all_out = {}
    if OUT_PATH.exists():
        all_out = json.loads(OUT_PATH.read_text())
    # Salt first: its blocks carry the trial's decisive comparison
    # (calculation order only; every block is independent and the
    # per-block protocol is unchanged).
    run("salt", all_out)
    run("hb", all_out)
    save_all(all_out)
    print("saved results_calib.json", flush=True)
