"""Test reliance on candidate-matched history with within-trajectory shuffles."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, log_loss
from threadpoolctl import threadpool_limits

from predict_history_component import marginal

ROOT = Path(__file__).resolve().parent / "autonomous_30m"


def blocks(groups, score, origin_distance):
    result = []
    for group in np.unique(groups):
        index = np.flatnonzero(groups == group)
        ordered = index[np.argsort(origin_distance[index], kind="stable")]
        for distance_band in np.array_split(ordered, min(6, max(1, len(ordered)//12))):
            ordered_band = distance_band[np.argsort(score[distance_band], kind="stable")]
            result.extend(np.array_split(ordered_band, min(4, max(1, len(ordered_band)//8))))
    return result


def evaluate(y, p):
    return [float(average_precision_score(y, p)),
            float(log_loss(y, p, labels=[0, 1]))]


def assess(case, horizon, model, rng):
    with np.load(ROOT / "history_ablation" / f"evidence_{case}.npz") as data:
        horizon_index = np.flatnonzero(data["horizons"] == horizon).item()
        labels = data["y"][:, horizon_index]
        valid = np.isfinite(labels)
        y = labels[valid].astype(int)
        score, d0, history, groups = (data[k][valid] for k in ("score", "d0", "history", "g"))
    time = np.array([horizon])
    static = marginal(score, d0, time, model["static"])[:, 0]
    history_fit = marginal(score, d0, time, model["history"], history)[:, 0]
    parts = blocks(groups, score, d0)
    offsets = history - d0[:, None]
    surrogate = []
    for _ in range(200):
        index = np.arange(len(y))
        for block in parts:
            index[block] = rng.permutation(block)
        synthetic = np.maximum(.01, d0[:, None] + offsets[index])
        p = marginal(score, d0, time, model["history"], synthetic)[:,0]
        surrogate.append(evaluate(y, p))
    hist_scores = evaluate(y, history_fit)
    quantiles = np.quantile(surrogate, [0.05, 0.50, 0.95], axis=0)
    return {"horizon_ns": horizon, "rows": len(y), "trajectories": len(np.unique(groups)),
            "metric_order": ["AP", "log_loss"], "static": evaluate(y, static),
            "history": hist_scores, "shuffled_q05_q50_q95": quantiles.tolist()}


def main():
    model = json.loads((ROOT / "component_model.json").read_text())
    result = {}
    rng = np.random.default_rng(73412)
    with threadpool_limits(limits=1):
        for case, horizon in (("80", 990), ("110", 990), ("150", 990), ("bpti", 490), ("fs", 490)):
            result[case] = assess(case, horizon, model, rng)
            print(case, result[case])
    protocol = "200 candidate-history perturbations within trajectory and distance/score " \
               "strata. Keep the observed initial score and origin distance; exchange " \
               "past-minus-origin distance vectors. These are sensitivity ranges, not inferential intervals."
    (ROOT / "matched_history_shuffle.json").write_text(
        json.dumps({"protocol": protocol, "cohorts": result}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
