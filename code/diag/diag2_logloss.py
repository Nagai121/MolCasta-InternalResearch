"""DESIGN13 D2: Log Loss decomposition over the grid range.

Retrains every grid cell with a protocol identical to grid_run.py
(importing TRAIN / GBM / load_all / cap_mask from grid_run so the
protocol cannot drift), saves test predictions per cell, and
decomposes each cell's Log Loss into

    LL_raw = LL_oracle_temp + calibration_loss
    LL_const = LL_oracle_temp + discrimination_gain

where LL_oracle_temp is the Log Loss after fitting a single
temperature on the test set's own logits (an oracle lower bound on
the calibration shortfall), and LL_const is the Log Loss of the
constant predictor at the test set's own positive rate.

Sanity: recomputed AUC / Brier / Log Loss must match
results/grid_results.csv within +/-0.002 per cell; mismatches are
flagged void.

Outputs: diag/results_diag2.json, diag/d2_preds/<cell>.npz
"""
import sys, csv, json, os
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "diag")
from phenomena import LAGS
from rod_eval import evaluate
import grid_run
from grid_run import TRAIN, TEST, GBM, load_all, cap_mask
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.optimize import minimize_scalar

CLIP = 1e-7
OUT_DIR = "diag"
PRED_DIR = os.path.join(OUT_DIR, "d2_preds")
os.makedirs(PRED_DIR, exist_ok=True)


def logloss_clip(y, p, clip=CLIP):
    p = np.clip(np.asarray(p, dtype=float), clip, 1 - clip)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(y, p):
    """Fit a single temperature T>0 on the logits of p, minimising
    Log Loss (clip [1e-7, 1-1e-7]). Returns (T, LL_at_T)."""
    pc = np.clip(np.asarray(p, dtype=float), CLIP, 1 - CLIP)
    z = np.log(pc / (1 - pc))
    yf = np.asarray(y, dtype=float)

    def nll(logT):
        zz = z / np.exp(logT)
        # stable mean log loss from logits: log(1+exp(zz)) - y*zz
        return float(np.mean(np.logaddexp(0.0, zz) - yf * zz))

    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)),
                          method="bounded", options={"xatol": 1e-4})
    T = float(np.exp(res.x))
    zz = z / T
    pT = 1.0 / (1.0 + np.exp(-zz))
    return T, logloss_clip(yf, pT)


def decompose(y, p):
    """Full decomposition for one cell's (y, p)."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    met = evaluate(y, p)
    rate = float(y.mean())
    ll_raw = float(met["logloss"])
    ll_const = logloss_clip(y, np.full(len(y), rate))
    T, ll_or = fit_temperature(y, p)
    return {
        "n": int(len(y)),
        "pos_rate": rate,
        "auc": float(met["auc"]),
        "brier": float(met["brier"]),
        "logloss": ll_raw,
        "ece": float(met["ece"]),
        "ll_const": ll_const,
        "T_oracle": T,
        "ll_oracle_temp": ll_or,
        "calibration_loss": ll_raw - ll_or,
        "discrimination_gain": ll_const - ll_or,
    }


def load_grid_csv():
    ref = {}
    with open("results/grid_results.csv", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["phenomenon"], row["task"], int(row["lag_frames"]))
            ref[key] = {"auc": float(row["auc"]), "brier": float(row["brier"]),
                        "logloss": float(row["logloss"])}
    return ref


def write_results(cells, skipped, ref):
    produced = set(cells.keys())
    missing = [f"{a}|{b}|{c}" for (a, b, c) in ref if f"{a}|{b}|{c}" not in produced]
    agg = {}
    for d in cells.values():
        if d["sanity"]["void"]:
            continue
        k = f"{d['phenomenon']}|{d['task']}"
        agg.setdefault(k, []).append(d)
    aggregates = {}
    for k, ds in agg.items():
        aggregates[k] = {
            "n_lags": len(ds),
            "mean_calibration_loss": float(np.mean([d["calibration_loss"] for d in ds])),
            "mean_discrimination_gain": float(np.mean([d["discrimination_gain"] for d in ds])),
            "mean_logloss": float(np.mean([d["logloss"] for d in ds])),
            "mean_ll_oracle_temp": float(np.mean([d["ll_oracle_temp"] for d in ds])),
            "mean_ll_const": float(np.mean([d["ll_const"] for d in ds])),
        }
    out = {"cells": cells, "skipped": skipped,
           "void_cells": [k for k, d in cells.items() if d["sanity"]["void"]],
           "grid_csv_cells_not_produced": missing,
           "aggregates": aggregates,
           "hb_formation_lag10": cells.get("hb|formation|10")}
    with open(os.path.join(OUT_DIR, "results_diag2.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def main():
    ref = load_grid_csv()
    cells = {}
    skipped = []
    for phen in ("hb", "salt", "contact"):
        Xtr, Str, Ytr, Vtr, pidtr = load_all(phen, TRAIN)
        Xte, Ste, Yte, Vte, _ = load_all(phen, TEST)
        for group in ("form", "bond"):
            for li in range(len(LAGS)):
                lag = int(LAGS[li])
                if group == "form":
                    mtr = Vtr[:, li] & ~Str; mte = Vte[:, li] & ~Ste
                    ytr = Ytr[:, li]; yte = Yte[:, li]
                    task_names = ["formation"]
                else:
                    mtr = Vtr[:, li] & Str; mte = Vte[:, li] & Ste
                    ytr = ~Ytr[:, li]; yte = ~Yte[:, li]
                    task_names = ["dissociation", "persistence"]
                # identical skip rule to grid_run.run_cell
                if ytr[mtr].sum() < 50 or (~ytr[mtr]).sum() < 50 or mte.sum() < 100:
                    for tname in task_names:
                        skipped.append({"phenomenon": phen, "task": tname,
                                        "lag_frames": lag})
                    print(f"skip {phen} {group} lag{lag}: too few samples",
                          flush=True)
                    continue
                sel = cap_mask(pidtr, mtr)
                # Resume support: if this group's primary predictions
                # were already saved by an earlier (interrupted) run of
                # this identical protocol, reuse them instead of
                # refitting. The saved y must equal the freshly computed
                # test labels exactly, otherwise fall back to fitting.
                primary = "formation" if group == "form" else "dissociation"
                pred_path = os.path.join(
                    PRED_DIR, f"{phen}_{primary}_lag{lag}.npz")
                p = None
                if os.path.exists(pred_path):
                    z = np.load(pred_path)
                    if len(z["y"]) == int(mte.sum()) and bool(
                            (z["y"] == yte[mte]).all()):
                        p = z["p"]
                        print(f"resume {phen} {group} lag{lag}: loaded "
                              f"saved predictions", flush=True)
                if p is None:
                    m = HistGradientBoostingClassifier(**GBM)
                    m.fit(Xtr[sel], ytr[sel])
                    p = m.predict_proba(Xte[mte])[:, 1]
                y = yte[mte]
                variants = [("formation" if group == "form" else "dissociation", y, p)]
                if group == "bond":
                    variants.append(("persistence", ~y, 1 - p))
                for tname, yy, pp in variants:
                    key = (phen, tname, lag)
                    d = decompose(yy, pp)
                    d.update({"phenomenon": phen, "task": tname,
                              "lag_frames": lag, "lag_ns": lag / 10,
                              "n_train": int(len(sel))})
                    # sanity vs grid CSV
                    r = ref.get(key)
                    if r is None:
                        d["sanity"] = {"in_grid_csv": False, "void": True,
                                       "reason": "cell missing from grid_results.csv"}
                    else:
                        diffs = {k: abs(d[k] - r[k]) for k in ("auc", "brier", "logloss")}
                        d["sanity"] = {"in_grid_csv": True, "csv": r,
                                       "abs_diff": diffs,
                                       "max_abs_diff": max(diffs.values()),
                                       "void": bool(max(diffs.values()) > 0.002)}
                    cells[f"{phen}|{tname}|{lag}"] = d
                    np.savez_compressed(
                        os.path.join(PRED_DIR, f"{phen}_{tname}_lag{lag}.npz"),
                        y=np.asarray(yy), p=np.asarray(pp, dtype=float))
                    print(f"{phen:8s} {tname:12s} lag {lag/10:5.1f} ns  "
                          f"AUC {d['auc']:.4f}  LL {d['logloss']:.4f}  "
                          f"cal {d['calibration_loss']:.4f}  "
                          f"disc {d['discrimination_gain']:.4f}  "
                          f"T {d['T_oracle']:.3f}  void {d['sanity']['void']}",
                          flush=True)
                    write_results(cells, skipped, ref)
        del Xtr, Str, Ytr, Vtr, pidtr, Xte, Ste, Yte, Vte
    out = write_results(cells, skipped, ref)
    print("DIAG2_DONE", flush=True)
    print(json.dumps(out["aggregates"], indent=1), flush=True)
    print("void:", out["void_cells"], flush=True)
    print("missing:", out["grid_csv_cells_not_produced"], flush=True)


if __name__ == "__main__":
    main()
