"""Compare PDB-balanced and PDB-bagged static selectors."""
import json

import numpy as np
from scipy.special import expit, logit
import torch
import xgboost as xgb

from run_1_to_30ns import evaluate
from train_t3i0001 import roster
from train_target_anchored import frozen_score
from train_target_backbone_blend import inputs
from train_target_backbone_static import cache_group
from train_target_boosted import CENTERS, OUT, curve, joint_with_marginals
from train_target_dense_blend import load_heads

DEST = OUT / "pdb_balanced"


def pooled(data, p):
    return evaluate(data[1], np.broadcast_to(p[:, None], data[1].shape), data[2])["mean"]


def train_model(x, y, weights, name, seed, device):
    model = xgb.train({
        "objective": "binary:logistic", "tree_method": "hist", "device": device,
        "eta": 0.06, "max_depth": 8, "min_child_weight": 8, "subsample": 0.8,
        "colsample_bytree": 0.8, "lambda": 5, "nthread": 4, "seed": seed,
    }, xgb.QuantileDMatrix(x, y, weight=weights), num_boost_round=300)
    model.set_param({"device": "cpu"})
    model.save_model(DEST / f"{name}.json")
    return model


def main():
    DEST.mkdir(exist_ok=True)
    split = roster()
    train, val, test = (cache_group(s, split[s]) for s in ("train", "val", "test"))
    pids, inverse, size = np.unique(train[2], return_inverse=True, return_counts=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    y = train[1].mean(axis=1)
    reference = xgb.Booster()
    reference.load_model(OUT / "backbone_full8.json")
    reference.set_param({"device": "cpu"})
    models = {"backbone": [reference]}
    for alpha in (0.5, 1.0):
        weights = size[inverse] ** -alpha
        weights /= weights.mean()
        name = f"equal_pdb_{alpha}"
        models[name] = [train_model(train[0], y, weights, name, 0, device)]
        print(name, pooled(val, models[name][0].inplace_predict(val[0])), flush=True)
    models["pdb_bag"] = []
    rng = np.random.default_rng(17)
    for seed in range(4):
        # Sample complete PDB groups; validation and test rows are excluded by construction.
        chosen = rng.choice(len(pids), size=int(0.8 * len(pids)), replace=False)
        mask = np.isin(inverse, chosen)
        w = size[inverse[mask]] ** -0.5
        w /= w.mean()
        models["pdb_bag"].append(train_model(
            train[0][mask], y[mask], w, f"pdb_bag_{seed}", seed, device
        ))
    def predict(name, data):
        return np.mean([model.inplace_predict(data[0]) for model in models[name]], axis=0)

    validation = {name: pooled(val, predict(name, val)) for name in models}
    chosen = max(validation, key=lambda name: validation[name]["auprc"])
    seen = {p.split("_")[0] for names in split.values() for p in names}
    discovery = json.loads((OUT / "physical_results.json").read_text())["split"]["validation"]
    blend_panel = [p for p in discovery if p.split("_")[0] not in seen]
    blend = inputs(blend_panel)
    scratch = predict(chosen, blend)
    base = frozen_score(blend[2])
    mix = {}
    for w in (0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1):
        mix[w] = pooled(blend, combine(scratch, base, w))
    weight = max(mix, key=lambda w: mix[w]["auprc"])
    direct = predict(chosen, test)
    p = np.broadcast_to(combine(direct, frozen_score(test[2]), weight)[:, None], test[1].shape)
    relation = load_heads("dense_static_relation", len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(test[0][:, :290]) for m in relation]), np.arange(1, 30))
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    output = {"validation": validation, "selected": chosen, "blend_panel": blend_panel,
              "blend_validation": mix, "scratch_weight": weight,
              "scratch_test": pooled(test, direct), "test": evaluate(test[1], p, test[2], j)}
    (DEST / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    np.savez_compressed(DEST / "predictions.npz", p_formed=p, p_states=j, groups=test[2])
    print(chosen, validation, weight, output["test"]["mean"], flush=True)


def combine(scratch, base, weight):
    a = logit(np.clip(scratch, 1e-6, 1-1e-6))
    b = logit(np.clip(base, 1e-6, 1-1e-6))
    return expit(weight*a + (1-weight)*b)


if __name__ == "__main__":
    main()
