"""Directly optimize static candidate order within each training origin."""
import json

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
import torch
import xgboost as xgb

from run_1_to_30ns import evaluate
from train_t3i0001 import roster
from train_target_backbone_blend import inputs
from train_target_anchored import frozen_score
from train_target_boosted import OUT, CENTERS, curve, joint_with_marginals
from train_target_dense_blend import load_heads
from train_target_graph_static import load_groups
from train_target_local_packing import dataset

DEST = OUT / "dense_origin_rank"


def fit_rank(x, y, counts, name, depth, device):
    training = xgb.DMatrix(x, label=np.rint(30*y))
    training.set_group(counts)
    model = xgb.train({
        "objective": "rank:ndcg", "ndcg_exp_gain": False,
        "lambdarank_pair_method": "mean", "lambdarank_num_pair_per_sample": 8,
        "tree_method": "hist", "device": device, "max_depth": depth, "eta": 0.04,
        "min_child_weight": 0.001, "lambda": 0.1, "subsample": 0.85,
        "colsample_bytree": 0.8, "nthread": 4,
    }, training, num_boost_round=260)
    model.set_param({"device": "cpu"})
    model.save_model(DEST / f"{name}.json")
    values = model.inplace_predict(x)
    if values.std() < 1e-6:
        raise ValueError(f"Constant rank output for {name}")
    return model, values


def main():
    DEST.mkdir(exist_ok=True)
    split = roster()
    train, val, test = (dataset(s, split[s]) for s in ("train", "val", "test"))
    snapshots = load_groups("train", split["train"])
    counts = [len(row[1]) for row in snapshots]
    np.testing.assert_array_equal(train[2], np.concatenate([
        np.repeat(row[3], len(row[1])) for row in snapshots
    ]))
    np.testing.assert_array_equal(train[1], np.concatenate([row[1] for row in snapshots]))
    reference = xgb.Booster()
    reference.load_model(OUT / "packing_all8.json")
    reference.set_param({"device": "cpu"})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    heads, calibration = {}, {}
    for name, target, depth in (
        ("pooled_depth4", train[1].mean(axis=1), 4),
        ("pooled_depth7", train[1].mean(axis=1), 7),
        ("early", train[1][:, :10].mean(axis=1), 6),
        ("middle", train[1][:, 10:20].mean(axis=1), 6),
        ("late", train[1][:, 20:].mean(axis=1), 6),
    ):
        model, value = fit_rank(train[0], target, counts, name, depth, device)
        # Convert scores to a global probability scale using training labels only.
        time_col = {"early": 4, "middle": 14, "late": 24}.get(name, 14)
        calibrator = LogisticRegression(C=1).fit(value[:, None], train[1][:, time_col])
        heads[name] = model
        calibration[name] = (float(calibrator.coef_[0, 0]), float(calibrator.intercept_[0]))
        print(name, "ranking tree ready", flush=True)

    def components(data):
        x = data[0]
        original = np.broadcast_to(reference.inplace_predict(x)[:, None], data[1].shape)
        p = {}
        for name, model in heads.items():
            scale, bias = calibration[name]
            p[name] = expit(model.inplace_predict(x)*scale + bias)
        top = {name: np.broadcast_to(p[name][:, None], original.shape)
               for name in ("pooled_depth4", "pooled_depth7")}
        t = np.arange(30)
        anchors = (4, 14, 24)
        left = np.searchsorted(anchors, t, side="right").clip(1,2) - 1
        w = ((t-np.asarray(anchors)[left])/10).clip(0,1)
        temporal = np.column_stack([p["early"], p["middle"], p["late"]])
        top["period_rank"] = temporal[:, left]*(1-w) + temporal[:, left+1]*w
        return original, top

    ref, ranks = components(val)
    validation = {"reference": evaluate(val[1], ref, val[2])["mean"]}
    options = {"reference": ("reference", 0)}
    for name, p in ranks.items():
        for weight in (0.2, 0.4, 0.6, 1):
            key = f"{name}_{weight}"
            delta = (1-weight)*ref + weight*p
            validation[key] = evaluate(val[1], delta, val[2])["mean"]
            options[key] = (name, weight)
    chosen = max(validation, key=lambda key: validation[key]["auprc"])
    kind, weight = options[chosen]

    def score(data):
        original, p = components(data)
        return original if not weight else (1-weight)*original + weight*p[kind]

    test_score = score(test)
    development = json.loads((OUT / "physical_results.json").read_text())["split"]["validation"]
    seen = {p.split("_")[0] for names in split.values() for p in names}
    blend_panel = [p for p in development if p.split("_")[0] not in seen]
    blend_data = inputs(blend_panel, include_packing=True)
    v = score(blend_data)
    base = frozen_score(blend_data[2])
    mix = {}
    for m in (0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1):
        mix[m] = evaluate(blend_data[1], blend(v, base, m), blend_data[2])["mean"]
    ratio = max(mix, key=lambda r: mix[r]["auprc"])
    final = blend(test_score, frozen_score(test[2]), ratio)
    relation = load_heads("dense_static_relation", len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(test[0][:, :290]) for m in relation]), np.arange(1, 30))
    j = joint_with_marginals(final, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), final[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], final[:, 1:], atol=1e-6)
    record = {
        "validation": validation, "selected": chosen, "calibration": calibration,
        "blend_panel": blend_panel, "blend_validation": mix, "scratch_weight": ratio,
        "scratch_test": evaluate(test[1], test_score, test[2])["mean"],
        "test": evaluate(test[1], final, test[2], j),
    }
    (DEST / "results.json").write_text(json.dumps(record, indent=2) + "\n")
    np.savez_compressed(DEST / "predictions.npz", groups=test[2], p_formed=final, p_states=j)
    print(chosen, validation[chosen], ratio, record["scratch_test"], record["test"]["mean"], flush=True)


def blend(p, base, weight):
    return expit((1-weight)*logit(np.clip(base[:, None], 1e-6, 1-1e-6))
                 + weight*logit(np.clip(p, 1e-6, 1-1e-6)))


if __name__ == "__main__":
    main()
