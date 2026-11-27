"""Share a single time-dependent residual across ROD prediction horizons."""
import json

import numpy as np
from scipy.special import expit, logit
import torch
import xgboost as xgb

from run_1_to_30ns import evaluate
from train_t3i0001 import roster
from train_target_anchored import frozen_score
from train_target_boosted import CENTERS, OUT, curve, joint_with_marginals
from train_target_contact_network import dataset
from train_target_dense_blend import load_heads

DEST = OUT / "shared_time"
TIME = (2, 6, 10, 15, 21, 28)


def time_matrix(x, horizon):
    if np.isscalar(horizon):
        horizon = np.full(len(x), horizon, dtype=np.float32)
    return np.column_stack((x, np.asarray(horizon, dtype=np.float32)/30))


def train(x, y, columns, depth, model_path, device):
    static = np.ascontiguousarray(x[:, columns])
    rate = y.mean(axis=1)
    effect = []
    for ns in TIME:
        # Subtract each candidate's pooled rate so the residual learns temporal
        # differences separately from the already fitted global propensity.
        start, end = max(0, ns-3), min(y.shape[1], ns+2)
        effect.append(y[:, start:end].mean(axis=1) - rate)
    temporal = np.concatenate([time_matrix(static, ns) for ns in TIME])
    target = np.concatenate(effect).astype(np.float32)
    m = xgb.train({
        "objective": "reg:squarederror", "tree_method": "hist", "device": device,
        "max_depth": depth, "eta": 0.04, "lambda": 8, "min_child_weight": 12,
        "subsample": 0.8, "colsample_bytree": 0.9, "nthread": 4,
    }, xgb.QuantileDMatrix(temporal, target), num_boost_round=200)
    m.set_param({"device": "cpu"})
    m.save_model(model_path)
    return m


def predict(model, data, columns):
    x = np.ascontiguousarray(data[:, columns])
    values = np.column_stack([model.inplace_predict(time_matrix(x, ns)) for ns in range(1, 31)])
    return values - values.mean(axis=1, keepdims=True)


def relation_probability(p, both):
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    return j


def main():
    DEST.mkdir(exist_ok=True)
    split = roster()
    data = {split_name: dataset(split_name, split[split_name]) for split_name in ("train", "val", "test")}
    train_x, train_y, _ = data["train"]
    baseline = xgb.Booster()
    baseline.load_model(OUT / "network_full8.json")
    baseline.set_param({"device": "cpu"})
    columns = sorted(baseline.get_score(importance_type="total_gain"),
                     key=baseline.get_score(importance_type="total_gain").get, reverse=True)
    columns = np.array([int(name[1:]) for name in columns], dtype=int)
    baseline_va, baseline_te = [baseline.inplace_predict(data[s][0]) for s in ("val", "test")]
    base_va = np.broadcast_to(baseline_va[:, None], data["val"][1].shape)
    base_te = np.broadcast_to(baseline_te[:, None], data["test"][1].shape)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    va_x, va_y, va_groups = data["val"]
    te_x, te_y, te_groups = data["test"]
    trials = {"base": evaluate(va_y, base_va, va_groups)["mean"]}
    variants = {}
    for n, depth in ((64, 4), (128, 5), (128, 7)):
        select = columns[:n]
        name = f"n{n}_d{depth}"
        model = train(train_x, train_y, select, depth, DEST / f"{name}.json", device)
        delta = predict(model, va_x, select)
        for strength in (0.15, 0.3, 0.6, 1.0):
            label = f"{name}_{strength}"
            p = (base_va + strength*delta).clip(1e-6, 1-1e-6)
            trials[label] = evaluate(va_y, p, va_groups)["mean"]
            variants[label] = (name, select, strength, model)
        print(name, max(trials[k]["auprc"] for k in trials if k.startswith(name)), flush=True)
    selected = max(trials, key=lambda k: trials[k]["auprc"])
    if selected == "base":
        corrected = base_te
        model_info = None
    else:
        name, select, strength, model = variants[selected]
        corrected = (base_te + strength*predict(model, te_x, select)).clip(1e-6, 1-1e-6)
        model_info = {"file": name + ".json", "columns": select.tolist(), "strength": strength}
    frozen = logit(frozen_score(te_groups).clip(1e-6, 1-1e-6))[:, None]
    blend = expit(0.65*frozen + 0.35*logit(corrected.clip(1e-6, 1-1e-6)))
    legacy = expit(0.65*frozen + 0.35*logit(base_te.clip(1e-6, 1-1e-6)))
    rel = load_heads("dense_static_relation", len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(te_x[:, :290]) for m in rel]), np.arange(1, 30))
    joint = relation_probability(blend, both)
    result = {
        "selected": selected, "validation": trials, "residual": model_info,
        "scratch": evaluate(te_y, corrected, te_groups),
        "fixed_mix_reference": evaluate(te_y, legacy, te_groups),
        "test": evaluate(te_y, blend, te_groups, joint),
    }
    (DEST / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(DEST / "predictions.npz", groups=te_groups, p_formed=blend, p_states=joint)
    print(selected, trials[selected], result["scratch"]["mean"], result["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
