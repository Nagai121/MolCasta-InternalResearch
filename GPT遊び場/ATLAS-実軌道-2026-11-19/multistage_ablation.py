"""A/B/C study on 18 *real* ATLAS MD trajectories already converted by MiniTopol.

A: binary HGB classifier (current static baseline).
B: physical multi-horizon latent representation -> direct classifier.
C: cross-fitted baseline score + physical latent -> probability correction.

Also includes one-scalar latent ablation, latent-only B, linear and nonlinear C.
Training labels for first stage are continuous distances and temporal variability,
never future binary HB labels; second-stage models use binary distance event.
No future coordinate is used as an input at inference time.

Protein-level out-of-fold fits prevent in-sample future distance predictions
from leaking into the second stage. 1mix_A and 2qt4_A are entirely held out.
No modifications to original MolCasta/MiniTopol repositories.
"""
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import atlas_minitopol_models as exp

# Repair non-deterministic set iteration in the original exploration code.
for container in (exp.DONOR_N, exp.DONOR_O, exp.ACCEPTOR_O):
    for key, value in container.items():
        container[key] = tuple(sorted(value))

OUT = Path(os.environ.get("ATLAS_EXPERIMENT_DIR", "atlas_experiment")).resolve()
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261119
rng = np.random.default_rng(SEED)
TRAIN_PROTEINS = [x for x in exp.DATASETS if x not in exp.TESTS]
TEST_PROTEINS = list(exp.TESTS)
FRAME_OFFSETS = (2, 5, 10, 15)
TARGET_NAMES = ("distance_0.2ns", "distance_0.5ns", "distance_1.0ns",
                "distance_1.5ns", "distance_fluctuation_0.8to1.2ns")
MAX_SAMPLES = 90000
MAX_FUTURE_DISTANCE = 12.0


def build(tid):
    manifest = exp.REG.manifest(tid)
    blocks = list(exp.REG.blocks(tid, chunk_frames=128))
    p = np.concatenate([x.positions for x in blocks], axis=0)
    box_all = np.concatenate([x.box for x in blocks], axis=0)
    time_axis = np.concatenate([x.time for x in blocks], axis=0)
    assert np.isfinite(p).all()
    dt = float(np.median(np.diff(time_axis)))
    if not np.isclose(dt, 100, rtol=0.01):
        raise ValueError(f"{tid}: expected 100ps between ATLAS analysis frames, got {dt}")

    maps, donors, acceptors = exp.atom_layout(tid)
    d_at, d_res, d_kind, d_anchor = np.asarray(donors, dtype=np.int64).T
    a_at, a_res, a_kind, a_anchor = np.asarray(acceptors, dtype=np.int64).T
    ca = np.asarray([r["CA"] for r in maps], dtype=np.int64)
    residue_count = len(maps)
    sep = np.abs(np.subtract.outer(np.arange(residue_count), np.arange(residue_count)))
    differ = d_res[:, None] != a_res[None, :]
    xs, labels, physical, future_d = [], [], [], []
    origin_frames = []

    # t+15 is the farthest teacher time. No input feature accesses t+n.
    for t in range(49, len(p) - max(FRAME_OFFSETS), 5):
        coords, box = p[t], box_all[t]
        d_current = exp.distance(coords[d_at, None, :] - coords[None, a_at, :], box)
        ii, jj = np.where((d_current > exp.D0) & (d_current <= exp.REACH) & differ)
        if not len(ii):
            continue
        rd, ra = d_res[ii], a_res[jj]
        ca_d = exp.distance(coords[ca, None, :] - coords[None, ca, :], box)
        local_density = ((ca_d <= 8.0) & (sep >= 1)).sum(axis=1)

        def wrapped(v):
            if not np.isfinite(box).all() or abs(np.linalg.det(box)) < 1e-9:
                return v
            fractional = v @ np.linalg.inv(box)
            return (fractional - np.rint(fractional)) @ box

        def cosine(u, v):
            return np.einsum("ij,ij->i", u, v) / np.maximum(
                1e-9, np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))

        a_dir = wrapped(coords[a_anchor[jj]] - coords[a_at[jj]])
        da_dir = wrapped(coords[d_at[ii]] - coords[a_at[jj]])
        d_dir = wrapped(coords[d_anchor[ii]] - coords[d_at[ii]])
        nearby = (d_current <= 4.0) & differ
        bonded = (d_current <= exp.D0) & differ

        x = np.stack((
            d_current[ii, jj], ca_d[rd, ra], np.log(np.maximum(sep[rd, ra], 1)),
            (d_kind[ii] == 0).astype(float), (d_kind[ii] == 2).astype(float),
            (a_kind[jj] == 0).astype(float),
            cosine(a_dir, da_dir), cosine(d_dir, -da_dir),
            nearby.sum(axis=1)[ii] - 1, nearby.sum(axis=0)[jj] - 1,
            bonded.any(axis=1)[ii].astype(float),
            bonded.any(axis=0)[jj].astype(float),
            local_density[rd], local_density[ra],
        ), axis=1).astype(np.float32)

        def distance_at(offset):
            return exp.distance(
                p[t + offset, d_at[ii], :] - p[t + offset, a_at[jj], :],
                box_all[t + offset]).astype(np.float32)

        d_02, d_05, d_10, d_15 = (distance_at(o) for o in FRAME_OFFSETS)
        d_08, d_12 = distance_at(8), distance_at(12)
        spread = np.std(np.stack((d_08, d_10, d_12), axis=1),
                        axis=1, ddof=0)
        latent_target = np.stack((
            np.minimum(d_02, MAX_FUTURE_DISTANCE),
            np.minimum(d_05, MAX_FUTURE_DISTANCE),
            np.minimum(d_10, MAX_FUTURE_DISTANCE),
            np.minimum(d_15, MAX_FUTURE_DISTANCE),
            np.minimum(spread, 5.0)), axis=1).astype(np.float32)

        xs.append(x)
        physical.append(latent_target)
        future_d.append(d_10)
        labels.append((d_10 <= exp.D0).astype(np.uint8))
        origin_frames.append(np.full(len(ii), t, dtype=np.int16))

    if not xs:
        raise ValueError(f"No qualifying pairs: {tid}")
    x = np.concatenate(xs)
    y = np.concatenate(labels)
    h = np.concatenate(physical)
    d = np.concatenate(future_d)
    t = np.concatenate(origin_frames)
    assert np.array_equal(y, (d <= exp.D0).astype(np.uint8)), "binary label/teacher mismatch"
    assert h.shape == (len(y), len(TARGET_NAMES))
    return x, y, h, d, t, {"tid": tid, "frames": len(p),
                          "atoms": manifest["atoms"], "rows": len(y),
                          "positives": int(y.sum()), "median_dt_ps": dt}


def load_rows():
    rows = {}
    info = {}
    for protein in exp.DATASETS:
        data = [build(f"atlas-{protein}-analysis-R{r}") for r in (1, 2, 3)]
        x, y, h, d, t = [np.concatenate([z[i] for z in data]) for i in range(5)]
        if len(y) > MAX_SAMPLES:
            chosen = rng.choice(len(y), size=MAX_SAMPLES, replace=False)
            x, y, h, d, t = (a[chosen] for a in (x, y, h, d, t))
        rows[protein] = (x, y, h, d)
        info[protein] = {"samples": len(y), "positives": int(y.sum()),
                         "replicas": [z[-1] for z in data]}
        print("READY", protein, "samples", len(y), "pos", int(y.sum()),
              "native", [a[-1]["rows"] for a in data], flush=True)
    return rows, info


def make_hbc():
    return HistGradientBoostingClassifier(max_iter=220, learning_rate=0.075,
                 max_leaf_nodes=31, l2_regularization=0.01, random_state=0)


def make_hbr():
    return HistGradientBoostingRegressor(max_iter=130, learning_rate=0.075,
                 max_leaf_nodes=25, l2_regularization=0.01, random_state=0)


def fit_physical_targets(x, target):
    return [make_hbr().fit(x, target[:, j]) for j in range(target.shape[1])]


def predict_physical(models, x):
    return np.column_stack([m.predict(x) for m in models]).astype(np.float32)


def score(y, probability, distance):
    pp = np.clip(probability, 1e-7, 1 - 1e-7)
    mask03 = np.abs(distance - exp.D0) <= 0.3
    mask01 = np.abs(distance - exp.D0) <= 0.1
    result = {
        "auc": float(roc_auc_score(y, pp)),
        "brier": float(brier_score_loss(y, pp)),
        "logloss": float(log_loss(y, pp, labels=[0, 1])),
        "binary_error_rate": float(np.mean((pp >= 0.5) != y)),
        "mean_predicted_event_probability": float(np.mean(pp)),
    }
    for name, mask in [("boundary_0.3A", mask03), ("boundary_0.1A", mask01)]:
        result[name] = {"n": int(mask.sum()),
                        "binary_error_rate": float(np.mean((pp[mask] >= 0.5) != y[mask])) if mask.any() else None,
                        "brier": float(np.mean((pp[mask] - y[mask])**2)) if mask.any() else None}
    return result


def main():
    wall = time.perf_counter()
    rows, info = load_rows()
    xtr = np.concatenate([rows[p][0] for p in TRAIN_PROTEINS])
    ytr = np.concatenate([rows[p][1] for p in TRAIN_PROTEINS])
    physical_tr = np.concatenate([rows[p][2] for p in TRAIN_PROTEINS])
    groups = np.concatenate([np.full(len(rows[p][1]), i, dtype=np.int8)
                             for i, p in enumerate(TRAIN_PROTEINS)])
    xt = {p: rows[p][0] for p in TEST_PROTEINS}
    print("Training", len(ytr), "samples from", TRAIN_PROTEINS, flush=True)

    durations = {}
    t0 = time.perf_counter()
    base = make_hbc().fit(xtr, ytr)
    pbase = {p: base.predict_proba(xt[p])[:, 1] for p in TEST_PROTEINS}
    durations["A_baseline_fit_and_heldout_predict_s"] = round(time.perf_counter()-t0, 3)

    # Cross-fit BOTH first-stage physical predictions AND baseline probabilities,
    # leaving one whole training protein unseen in each fold.
    t0 = time.perf_counter()
    latent_oof = np.empty((len(ytr), len(TARGET_NAMES)), np.float32)
    base_oof = np.empty(len(ytr), np.float32)
    for train, valid in GroupKFold(n_splits=len(TRAIN_PROTEINS)).split(xtr, ytr, groups):
        print("OOF fold heldout train protein", TRAIN_PROTEINS[int(groups[valid[0]])],
              "fit", len(train), "valid", len(valid), flush=True)
        regressors = fit_physical_targets(xtr[train], physical_tr[train])
        latent_oof[valid] = predict_physical(regressors, xtr[valid])
        fold_base = make_hbc().fit(xtr[train], ytr[train])
        base_oof[valid] = fold_base.predict_proba(xtr[valid])[:, 1]
    regressors = fit_physical_targets(xtr, physical_tr)
    latent_test = {p: predict_physical(regressors, xt[p]) for p in TEST_PROTEINS}
    durations["OOF_and_full_physics_pretraining_s"] = round(time.perf_counter()-t0, 3)

    t0 = time.perf_counter()
    B = make_hbc().fit(np.column_stack([xtr, latent_oof]), ytr)
    durations["B_direct_fit_s"] = round(time.perf_counter()-t0, 3)

    t0 = time.perf_counter()
    B_lonly = make_hbc().fit(latent_oof, ytr)
    durations["B_latent_only_fit_s"] = round(time.perf_counter()-t0, 3)

    t0 = time.perf_counter()
    scalar = make_hbc().fit(np.column_stack([xtr, latent_oof[:, 2]]), ytr)
    durations["scalar_future_distance_fit_s"] = round(time.perf_counter()-t0, 3)

    # Probability correction #1: a regularized logit stacker.
    # Its training probabilities are strictly OOF by protein.
    def correction_features(x, latent, p):
        base_log_odds = logit(np.clip(p, 1e-5, 1-1e-5))
        return np.column_stack((base_log_odds, latent, x[:, 0],
                                x[:, 6:10], x[:, 12:14])).astype(np.float32)

    t0 = time.perf_counter()
    C_linear = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=250, C=0.5, random_state=0))
    C_linear.fit(correction_features(xtr, latent_oof, base_oof), ytr)
    durations["C_linear_probability_correction_fit_s"] = round(time.perf_counter()-t0, 3)

    t0 = time.perf_counter()
    C_nonlinear = HistGradientBoostingClassifier(
        max_iter=130, learning_rate=0.055, max_leaf_nodes=15,
        l2_regularization=0.1, random_state=0).fit(
            correction_features(xtr, latent_oof, base_oof), ytr)
    durations["C_nonlinear_probability_correction_fit_s"] = round(time.perf_counter()-t0, 3)

    # Residual correction leaves the baseline untouched when residual==0.
    t0 = time.perf_counter()
    residual_fit = HistGradientBoostingRegressor(
        max_iter=115, learning_rate=0.045, max_leaf_nodes=15,
        l2_regularization=0.1, random_state=0).fit(
            correction_features(xtr, latent_oof, base_oof),
            ytr.astype(float) - base_oof)
    durations["C_residual_fit_s"] = round(time.perf_counter()-t0, 3)

    results = {}
    predictions = {}
    for name in TEST_PROTEINS:
        xx, yy, physical_test, dd = rows[name]
        pp = pbase[name]
        zz = latent_test[name]
        cf = correction_features(xx, zz, pp)
        preds = {
            "A_binary_HGB": pp,
            "B_multidimensional_direct": B.predict_proba(np.column_stack([xx, zz]))[:, 1],
            "B_latent_only": B_lonly.predict_proba(zz)[:, 1],
            "scalar_distance_latent_control": scalar.predict_proba(np.column_stack([xx, zz[:, 2]]))[:, 1],
            "C_logistic_probability_correction": C_linear.predict_proba(cf)[:, 1],
            "C_nonlinear_probability_correction": C_nonlinear.predict_proba(cf)[:, 1],
            "C_residual_additive_0.5": np.clip(pp + 0.5 * residual_fit.predict(cf), 1e-7, 1-1e-7),
            "C_residual_additive_1.0": np.clip(pp + residual_fit.predict(cf), 1e-7, 1-1e-7),
        }
        results[name] = {
            "n": len(yy), "positives": int(yy.sum()),
            "models": {k: score(yy, v, dd) for k,v in preds.items()}}
        predictions[name] = {
            "y": yy, "future_distance_A": dd, "origin_distance_A": xx[:, 0],
            **{k:np.asarray(v,dtype=np.float32) for k,v in preds.items()}}
        for k,v in results[name]["models"].items():
            print("RESULT", name, k,
                  "AUC", round(v["auc"], 6),
                  "Brier", round(v["brier"], 6),
                  "LogLoss", round(v["logloss"], 6),
                  flush=True)
        np.savez_compressed(OUT / f"predictions_{name}.npz", **predictions[name])

    # Execution contract: state what was held out and validate every stage.
    report = {
        "name": "GPT遊び場 real ATLAS ABC multistage study",
        "data": "MiniTopol A, ATLAS analysis, 6 proteins x 3 replicas x 1001 frames",
        "teacher_time_offsets_frames": list(FRAME_OFFSETS),
        "offset_dt_ps": 100,
        "first_stage_continuous_target_names": list(TARGET_NAMES),
        "first_stage_target_distance_cap_A": MAX_FUTURE_DISTANCE,
        "first_stage_trained_only_on_four_train_proteins": True,
        "first_stage_cross_fitting": "four folds, leave one entire training protein out",
        "binary_label": "future donor-acceptor distance at 1ns <=3.5 A",
        "candidate_condition": "origin distance >3.5 A and <=6 A; atoms in different residues",
        "original_feature_count": int(xtr.shape[1]),
        "no_MD_history_as_input": True,
        "train_proteins": TRAIN_PROTEINS,
        "test_proteins": TEST_PROTEINS,
        "seed": SEED, "pythonhashseed":os.environ.get("PYTHONHASHSEED"),
        "sets":info, "training_seconds":durations,
        "test_metrics":results,
        "total_wall_seconds":round(time.perf_counter()-wall, 2),
        "limitations": [
            "Donor-acceptor heavy atom distance only (no angle/hydrogens).",
            "Not a trained neural latent representation; continuous targets are five trained regressors.",
            "Near-identical frames/pairs occur within each protein; whole protein held out.",
            "No ATLAS data outside the six named proteins, so generalization to other systems untested.",
            "Input topology and label semantics follow the existing GPT playground baseline.",
        ],
    }
    (OUT / "ABC_multistage_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUT / "ABC_multistage_metrics.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["protein","model","n","positives","auc","brier",
                         "logloss","binary_error_rate","boundary_0.3A_brier",
                         "boundary_0.3A_error"])
        for protein,v in results.items():
            for model,m in v["models"].items():
                writer.writerow([protein, model, v["n"],v["positives"],
                    m["auc"],m["brier"],m["logloss"],m["binary_error_rate"],
                    m["boundary_0.3A"]["brier"],m["boundary_0.3A"]["binary_error_rate"]])
    print("FINAL ABC REPORT:", json.dumps({
       "wall_s": report["total_wall_seconds"],
       "times": durations, "scores": {k:{m:round(v["auc"],6)
       for m,v in x["models"].items()} for k,x in results.items()}},
       ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
