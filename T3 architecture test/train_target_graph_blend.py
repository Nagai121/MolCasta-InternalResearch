"""Validate a frozen-2007 blend of the static graph selector on a separate PDB panel."""
import json

import numpy as np
from scipy.special import expit, logit
from sklearn.preprocessing import StandardScaler
import torch

from run_1_to_30ns import evaluate
from train_t3i0001 import roster
from train_target_anchored import frozen_score
from train_target_boosted import OUT, joint_with_marginals
from train_target_graph_static import DEST, Selector, pack
from train_target_rich_physics import read


def graph_output(data, model, scaler):
    x, y, groups = data
    features = x[:, np.r_[0:20, 45:315]]
    from train_target_rich_physics import EXPERIMENT, RICH
    samples = []
    for protein in dict.fromkeys(groups):
        filename = f"{protein}.npz"
        path = RICH / "data/test" / filename
        if not path.exists():
            path = EXPERIMENT / "data/test" / filename
        keep = groups == protein
        with np.load(path) as cache:
            pairs = cache["pairs"]
            np.testing.assert_array_equal(cache["x"], features[keep])
        samples.append((features[keep], y[keep], pairs, protein))
    x, _, pairs, packed, nodes = pack(samples, scaler, torch.device("cpu"))
    np.testing.assert_array_equal(packed, groups)
    with torch.no_grad():
        logits, joint = model(x, pairs, nodes)
    return logits.numpy(), joint.numpy()


def relation_from_graph(logits, joint, probability):
    original = expit(logits)
    a, b = original[:, :-1], original[:, 1:]
    independent = a * b
    drift = joint[..., 3] - independent
    old_range = np.where(drift >= 0, np.minimum(a, b) - independent,
                         independent - np.maximum(0, a + b - 1))
    strength = np.clip(drift / np.maximum(old_range, 1e-8), -1, 1)
    a, b = probability[:, :-1], probability[:, 1:]
    independent = a * b
    new_range = np.where(strength >= 0, np.minimum(a, b) - independent,
                         independent - np.maximum(0, a + b - 1))
    return joint_with_marginals(probability, independent + strength * new_range)


def main():
    torch.set_num_threads(1)
    record = torch.load(DEST / "selector.pt", map_location="cpu", weights_only=True)
    model = Selector(record["features"], record["width"], record["graph_depth"], record["temporal"])
    model.load_state_dict(record["weights"])
    model.eval()
    scaler = StandardScaler()
    scaler.mean_, scaler.scale_ = np.asarray(record["mean"]), np.asarray(record["scale"])
    scaler.n_features_in_ = record["features"]
    split = roster()
    exclude = {p.split("_")[0] for panel in split.values() for p in panel}
    external = json.loads((OUT / "physical_results.json").read_text())["split"]["validation"]
    val_names = [p for p in external if p.split("_")[0] not in exclude]
    val, test = read(val_names), read(split["test"])
    vl, _ = graph_output(val, model, scaler)
    tl, tj = graph_output(test, model, scaler)
    vb, tb = [logit(frozen_score(data[2]).clip(1e-6, 1-1e-6))[:, None] for data in (val, test)]
    table = {}
    for w in (0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1):
        table[w] = evaluate(val[1], expit((1-w)*vb + w*vl), val[2])["mean"]
    chosen = max(table, key=lambda w: table[w]["auprc"])
    p = expit((1-chosen)*tb + chosen*tl)
    j = relation_from_graph(tl, tj, p)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    result = {"validation_pdb": val_names, "weight_graph": chosen,
              "validation": table, "test": evaluate(test[1], p, test[2], j)}
    (DEST / "blend_results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(DEST / "blend_predictions.npz", groups=test[2], p_formed=p, p_states=j)
    print(chosen, table[chosen], result["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
