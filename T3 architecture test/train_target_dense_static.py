"""Train static T3 on more origins from the same training PDBs."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from run_1_to_30ns import evaluate
from train_t3i0001 import HERE, extract, roster
from train_t3i0001_rich import rich_features
from train_target_boosted import CENTERS, OUT as TARGET, curve, fit, joint_with_marginals, read

DEST = TARGET / "dense_static"
ORIGINS = (10, 100, 200, 300, 450, 600)


def prepare(protein):
    extract(protein, "train", output=DEST / "public", origins=ORIGINS)
    rich_features(protein, "train", previous=DEST / "public", destination=DEST, origins=ORIGINS)
    with np.load(DEST / "data/train" / f"{protein}.npz") as data:
        if len(data["y"]) != int(data["original_count"]):
            raise ValueError(f"Dense candidates do not completely align for {protein}")


def train_data(proteins):
    x, y = [], []
    for protein in proteins:
        with np.load(DEST / "data/train" / f"{protein}.npz") as data:
            x.append(data["x"])
            y.append(data["y"])
    return np.concatenate(x), np.concatenate(y)


def main():
    split = roster()
    (DEST / "public/data/train").mkdir(parents=True, exist_ok=True)
    (DEST / "data/train").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(prepare, split["train"]))
    train_x, train_y = train_data(split["train"])
    val, test = (read(split[k], k) for k in ("val", "test"))
    print("Static candidates", train_x.shape, len(val[1]), len(test[1]), flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    validation, models = {}, {}
    for label, depth, mode in (
        ("pooled4", 4, "pooled"),
        ("pooled7", 7, "pooled"),
        ("time5", 5, "time"),
        ("time7", 7, "time"),
    ):
        targets = [train_y.mean(1)] if mode == "pooled" else [
            train_y[:, max(0, ns-4):ns+3].mean(1) for ns in CENTERS
        ]
        heads = []
        for i, y in enumerate(targets):
            model = fit(train_x, y, depth, device, f"dense_static_{label}_{i}")
            model.set_param({"device": "cpu"})
            heads.append(model)
        models[label] = heads
        pred = predict(heads, val[0])
        validation[label] = evaluate(val[1], pred, val[2])
        print(label, validation[label]["mean"], flush=True)
    chosen = max(validation, key=lambda name: validation[name]["mean"]["auprc"])
    p = predict(models[chosen], test[0])
    relations = train_y[:, :-1] & train_y[:, 1:]
    heads = []
    for i, ns in enumerate(CENTERS):
        both = relations[:, max(0, ns-4):ns+3].mean(1)
        model = fit(train_x, both, 5, device, f"dense_static_relation_{i}")
        model.set_param({"device": "cpu"})
        heads.append(model)
    p11 = curve(np.column_stack([m.inplace_predict(test[0]) for m in heads]), np.arange(1, 30))
    j = joint_with_marginals(p, p11)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    report = {
        "train_origins_frames": ORIGINS, "split": split,
        "train_candidates": len(train_y), "selected": chosen, "validation": validation,
        "test": evaluate(test[1], p, test[2], j),
    }
    (TARGET / "dense_static_results.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(TARGET / "dense_static_predictions.npz", groups=test[2], p_formed=p, p_states=j)
    print(chosen, report["test"]["mean"], flush=True)


def predict(models, x):
    raw = np.column_stack([m.inplace_predict(x) for m in models])
    return np.broadcast_to(raw, (len(x), 30)) if len(models) == 1 else curve(raw, np.arange(1, 31))


if __name__ == "__main__":
    main()
