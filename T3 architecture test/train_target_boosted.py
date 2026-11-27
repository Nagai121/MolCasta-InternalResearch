"""Static boosted T3 selectors, validated before scoring the fixed E05 comparison panel."""
from pathlib import Path
import json

import numpy as np
import torch
import xgboost as xgb
from scipy.special import expit, logit

from run_1_to_30ns import evaluate
from train_t3i0001 import HERE, roster

OUT = HERE / "target_30pct"
RICH = HERE / "T3I0001_rich/data"
CONFIGS = (
    ("static20_depth4", 20, 4),
    ("rich_depth3", 290, 3),
    ("rich_depth5", 290, 5),
    ("rich_depth7", 290, 7),
)
CENTERS = np.array([1, 3, 7, 13, 20, 28])


def read(names, split):
    xs, ys, groups = [], [], []
    for name in names:
        with np.load(RICH / split / f"{name}.npz") as z:
            xs.append(z["x"])
            ys.append(z["y"])
            groups.extend([name] * len(z["y"]))
    return np.concatenate(xs), np.concatenate(ys), np.array(groups)


def fit(x, y, depth, device, save_as):
    config = {
        "objective": "binary:logistic", "tree_method": "hist", "device": device,
        "eta": 0.06, "max_depth": depth, "min_child_weight": 8, "subsample": 0.8,
        "colsample_bytree": 0.8, "lambda": 5, "nthread": 4,
    }
    model = xgb.train(config, xgb.QuantileDMatrix(x, y), num_boost_round=300)
    model.save_model(OUT / f"{save_as}.json")
    return model


def curve(pts, times):
    lo = np.searchsorted(CENTERS, times, side="right").clip(1, len(CENTERS) - 1) - 1
    hi = lo + 1
    weight = ((times - CENTERS[lo]) / (CENTERS[hi] - CENTERS[lo])).clip(0, 1)
    logits = logit(pts.clip(1e-6, 1 - 1e-6))
    return expit(logits[:, lo] * (1 - weight) + logits[:, hi] * weight)


def joint_with_marginals(p, both):
    left, right = p[:, :-1], p[:, 1:]
    both = np.clip(both, np.maximum(0, left + right - 1), np.minimum(left, right))
    return np.stack((1-left-right+both, right-both, left-both, both), axis=-1)


def main():
    split = roster()
    train, val, test = (read(split[s], s) for s in ("train", "val", "test"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    validation = {}
    test_prob = {}
    for name, cols, depth in CONFIGS:
        for mode in ("pooled", "time"):
            name_mode = name + "_" + mode
            models = []
            targets = [train[1].mean(axis=1)] if mode == "pooled" else [
                train[1][:, max(0, ns-3):ns+2].mean(axis=1) for ns in CENTERS
            ]
            for i, target in enumerate(targets):
                models.append(fit(train[0][:, :cols], target, depth, device, f"{name_mode}_{i}"))
            for data, is_val in ((val, True), (test, False)):
                raw = np.column_stack([m.inplace_predict(data[0][:, :cols]) for m in models])
                p = np.broadcast_to(raw, data[1].shape) if mode == "pooled" else curve(raw, np.arange(1, 31))
                if is_val:
                    validation[name_mode] = evaluate(data[1], p, data[2])
                    print(name_mode, validation[name_mode]["mean"], flush=True)
                else:
                    test_prob[name_mode] = p
    best = max(validation, key=lambda key: validation[key]["mean"]["auprc"])
    relations = [
        fit(train[0], (train[1][:, :-1] & train[1][:, 1:])[:, max(0, ns-3):ns+2].mean(axis=1),
            3, device, f"joint_{i}")
        for i, ns in enumerate(CENTERS)
    ]
    p = test_prob[best]
    both = curve(np.column_stack([m.inplace_predict(test[0]) for m in relations]), np.arange(1, 30))
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    report = {
        "device": device, "chosen": best, "validation": validation,
        "test": evaluate(test[1], p, test[2], j),
        "test_diagnostics": {name: evaluate(test[1], x, test[2])["mean"] for name,x in test_prob.items()},
    }
    (OUT / "boosted_results.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(OUT / "boosted_predictions.npz", p_formed=p, p_states=j, groups=test[2])
    print(best, report["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
