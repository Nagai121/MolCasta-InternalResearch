"""Exploratory family-held-out test of a learned probability curve above 90 ns."""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from predict_history_component import marginal

DEST = Path(__file__).resolve().parent / "autonomous_30m"
COHORTS = {
    "fluc_80": ("FLuc", "80"),
    "fluc_110": ("FLuc", "110"),
    "fluc_150": ("FLuc", "150"),
    "fs": ("Fs", "fs"),
    "bpti": ("BPTI", "bpti"),
}


def read_cohort(case, model):
    with np.load(DEST / "history_ablation" / f"evidence_{case}.npz") as data:
        score, d0, hist, labels, times = (data[key] for key in
                                        ("score", "d0", "history", "y", "horizons"))
    predicted = marginal(score, d0, np.array([90]), model["history"], hist)[:,0]
    static = marginal(score, d0, np.array([90]), model["static"])[:,0]
    delta = logit(predicted) - logit(static)
    descriptor = np.column_stack((d0, delta, (hist-d0[:,None]).std(axis=1)))
    parts = []
    for time, y in zip(times, labels.T):
        if time < 100:
            continue
        mask = np.isfinite(y)
        parts.append((predicted[mask], y[mask], np.full(mask.sum(), time), descriptor[mask]))
    return tuple(np.concatenate(x) for x in zip(*parts))


def logit(p):
    p = p.clip(1e-7, 1-1e-7)
    return np.log(p)-np.log1p(-p)


def design(p, t, descriptors, variant):
    score = logit(p)
    time = np.log(t/100)
    if variant == "constant_recalibrated":
        return score[:, None]
    if variant == "log_time_curve":
        return np.column_stack((score, time, score*time))
    template = np.column_stack((score, descriptors))
    if variant == "static_descriptors":
        return template
    if variant == "time_varying_rank":
        return np.column_stack((template, time, template*time[:, None]))
    raise ValueError(f"Unknown variant {variant}")


def metrics(y, p):
    return {"AP": float(average_precision_score(y, p)),
            "log_loss": float(log_loss(y, p, labels=[0, 1]))}


def main():
    model = json.loads((DEST / "component_model.json").read_text())
    all_data = {name: read_cohort(case, model)
                for name, (_, case) in COHORTS.items()}
    families = sorted({family for family, _ in COHORTS.values()})
    result = {}
    for family in families:
        train = [k for k in all_data if COHORTS[k][0] != family]
        sizes = {f: sum(len(all_data[k][0]) for k in train if COHORTS[k][0] == f)
                 for f in families if f != family}
        p, y, t, desc = (np.concatenate(col) for col in zip(*(all_data[k] for k in train)))
        weight = np.concatenate([np.full(len(all_data[k][0]), len(p)/(2*sizes[COHORTS[k][0]]))
                                 for k in train])
        variants = ("constant_recalibrated", "log_time_curve", "static_descriptors",
                    "time_varying_rank")
        models = {
            label: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=200)).fit(
                design(p, t, desc, label), y, logisticregression__sample_weight=weight
            )
            for label in variants
        }
        holdout = {}
        for name, (p, y, t, desc) in all_data.items():
            if COHORTS[name][0] != family:
                continue
            chosen = {"frozen_90ns_cap": p}
            for label, detector in models.items():
                chosen[label] = detector.predict_proba(design(p, t, desc, label))[:, 1]
            holdout[name] = {
                str(int(horizon)): {label: metrics(y[t == horizon], pred[t == horizon])
                                   for label, pred in chosen.items()}
                for horizon in np.unique(t)
            }
            winning_horizons = sum(
                a["time_varying_rank"]["log_loss"] < a["static_descriptors"]["log_loss"]
                for a in holdout[name].values()
            )
            last = str(int(max(t)))
            print(name, last, holdout[name][last], "curve wins", winning_horizons)
        result[family] = {
            "training_cohorts": train,
            "models": {key: {
                "mean": fit["standardscaler"].mean_.tolist(),
                "scale": fit["standardscaler"].scale_.tolist(),
                "intercept": float(fit["logisticregression"].intercept_[0]),
                "coef": fit["logisticregression"].coef_[0].tolist()}
                for key, fit in models.items()},
            "holdout_metrics": holdout,
        }
    data = {"protocol": "Exploratory; no selection/adoption. Fixed C=0.1; "
                        "fit using two other protein families with equal family weight. "
                        "All truncations grouped in FLuc. No new MD. Origin 1 ns.", "heldout": result}
    (DEST / "heldout_long_time_calibration.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
