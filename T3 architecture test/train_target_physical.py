"""Compare cached snapshot-conditioned physics backends on disjoint E05 PDB groups."""
import hashlib
import json

import MDAnalysis as mda
import numpy as np
import torch

from train_target_boosted import CENTERS, OUT, curve, fit, joint_with_marginals
from train_t3i0001 import E05, HERE, roster, score_frames, trajectory_paths
from run_1_to_30ns import evaluate

FEATURES = {
    "static20": (0, 20),
    "gbn2": (0, 27),
    "generated_hybrid": (0, 39),
}
TARGET = 0.49466521826139326 * 1.30


def load(protein):
    name = f"{protein}.npz"
    with (
        np.load(E05 / "cache_real" / name) as r,
        np.load(E05 / "cache_gbn2" / name) as g,
        np.load(E05 / "cache_mdgen" / name) as m,
    ):
        mask = g["hb_form_valid"].astype(bool) & m["hb_form_valid"].astype(bool)
        x = np.column_stack((r["hb_form_X"][mask], g["hb_form_stats7"][mask],
                             m["hb_form_short"][mask], m["hb_form_full"][mask]))
        pairs = r["hb_form_pair"][mask]
        hist = r["hb_form_series"][mask]
        expected = r["hb_form_y"][mask, 0]
    pdb, trajectory = trajectory_paths(protein)
    universe = mda.Universe(str(pdb), str(trajectory))
    y = score_frames(universe, 10, pairs)
    np.testing.assert_array_equal(y[:, 0], expected)
    return x, y, np.repeat(protein, len(y)), hist


def join(names):
    return tuple(np.concatenate(comp) for comp in zip(*(load(name) for name in names)))


def main():
    test_names = roster()["test"]
    test_pdb = {name.split("_")[0] for name in test_names}
    pool = {}
    for path in sorted((E05 / "cache_real").glob("*.npz")):
        pdb = path.stem.split("_")[0]
        if pdb not in test_pdb and all(
            (E05 / sub / path.name).exists() for sub in ("cache_gbn2", "cache_mdgen")
        ):
            pool.setdefault(pdb, path.stem)
    order = sorted(pool.values(), key=lambda n: hashlib.sha256(n.encode()).digest())
    names = {
        "train": [n for i, n in enumerate(order) if i % 4 != 0],
        "validation": [n for i, n in enumerate(order) if i % 4 == 0],
        "test": test_names,
    }
    train, val, test = (join(names[split]) for split in names)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    metrics = {}
    candidate_models = {}
    for mode, (lo, hi) in FEATURES.items():
        for depth in (3, 5):
            label = f"{mode}_d{depth}"
            arms = []
            for i, ns in enumerate(CENTERS):
                target = train[1][:, max(0, ns-3):ns+2].mean(axis=1)
                m = fit(train[0][:, lo:hi], target, depth, device, f"physical_{label}_{i}")
                m.set_param({"device": "cpu"})
                arms.append(m)
            p = curve(np.column_stack([m.inplace_predict(val[0][:, lo:hi]) for m in arms]), np.arange(1, 31))
            metrics[label] = evaluate(val[1], p, val[2])
            candidate_models[label] = (lo, hi, arms)
            print(label, metrics[label]["mean"], flush=True)
    chosen = max(metrics, key=lambda k: metrics[k]["mean"]["auprc"])
    lo, hi, arms = candidate_models[chosen]
    relation_models = []
    formed_both = train[1][:, :-1] & train[1][:, 1:]
    for i, ns in enumerate(CENTERS):
        target = formed_both[:, max(0, ns-3):ns+2].mean(axis=1)
        model = fit(train[0][:, lo:hi], target, 3, device, f"physical_selected_joint_{i}")
        model.set_param({"device": "cpu"})
        relation_models.append(model)
    p = curve(np.column_stack([m.inplace_predict(test[0][:, lo:hi]) for m in arms]), np.arange(1, 31))
    both = curve(np.column_stack([m.inplace_predict(test[0][:, lo:hi]) for m in relation_models]), np.arange(1, 30))
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    # Real history preceding the prediction origin is a separate diagnostic.
    history = -test[3].mean(axis=1)
    from sklearn.metrics import average_precision_score
    diagnostic = float(np.mean([average_precision_score(y, history) for y in test[1].T]))
    result = {
        "target": TARGET, "split": names, "counts": dict(zip(names, (len(train[1]), len(val[1]), len(test[1])))),
        "chosen": chosen, "validation": metrics, "test": evaluate(test[1], p, test[2], j),
        "past_real_mean_distance_only_auprc": diagnostic,
    }
    (OUT / "physical_results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(OUT / "physical_predictions.npz", p_formed=p, p_states=j, groups=test[2])
    print(chosen, result["test"]["mean"], "history diagnostic", diagnostic, flush=True)


if __name__ == "__main__":
    main()
