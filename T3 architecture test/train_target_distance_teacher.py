"""Learn smooth distance-distribution targets from training trajectories only."""
import json
from concurrent.futures import ThreadPoolExecutor

import MDAnalysis as mda
import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
import torch

from run_1_to_30ns import evaluate
from train_t3i0001 import frame, mic_dist, roster, trajectory_paths
from train_target_boosted import OUT, CENTERS, curve, fit, joint_with_marginals, read
from train_target_dense_static import ORIGINS
from train_target_graph_static import load_groups
from train_target_dense_blend import load_heads

DEST = OUT / "distance_teacher"


def targets(protein, snapshots):
    path = DEST / f"{protein}.npz"
    if path.exists():
        with np.load(path) as cached:
            return cached["targets"]
    pdb, xtc = trajectory_paths(protein)
    track = mda.Universe(str(pdb), str(xtc))
    batches = []
    for origin, (_, truth, pairs, _) in zip(ORIGINS, snapshots, strict=True):
        a, b = pairs.T
        samples = []
        for ns in range(1, 31):
            _, pos, box = frame(track, origin + ns * 10)
            samples.append(mic_dist(pos[a], pos[b], box))
        distance = np.column_stack(samples)
        np.testing.assert_array_equal(distance <= 3.5, truth)
        batches.append(np.column_stack((
            np.exp(-np.maximum(distance-3.1, 0)/0.9).mean(axis=1),
            expit((3.5-distance)/0.45).mean(axis=1),
            expit((3.75-distance)/0.18).mean(axis=1),
            np.maximum(0, 1-np.clip(distance-2.7, 0, 4)/4).mean(axis=1),
            expit((3.5-distance[:, 20:])/0.45).mean(axis=1),
        )))
    out = np.concatenate(batches).astype(np.float32)
    np.savez_compressed(path, targets=out)
    return out


def main():
    DEST.mkdir(exist_ok=True)
    split = roster()
    rows = load_groups("train", split["train"])
    by_protein = {name: [row for row in rows if row[3] == name] for name in split["train"]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        teacher = np.concatenate(list(pool.map(lambda p: targets(p, by_protein[p]), split["train"])))
    train = np.concatenate([part[0] for part in rows])
    labels = np.concatenate([part[1] for part in rows])
    assert len(teacher) == len(train)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Distance teachers ready", teacher.shape, flush=True)
    dense = load_heads("dense_static_pooled7", 1)[0]
    predicted_train = [dense.inplace_predict(train)]
    models = []
    for i in range(teacher.shape[1]):
        model = fit(train, teacher[:, i], 7, device, f"distance_teacher_{i}")
        model.set_param({"device": "cpu"})
        predicted_train.append(model.inplace_predict(train))
        models.append(model)
        print("teacher head", i, flush=True)
    # Fit only an affine level correction per head on training predictions.
    calibrated = [
        LogisticRegression(C=1).fit(logit(np.clip(v, 1e-6, 1-1e-6))[:, None],
                                    labels[:, 14].astype(int))
        for v in predicted_train[1:]
    ]
    def candidate_scores(data):
        base = dense.inplace_predict(data[0])
        predicted = [
            model_cal.predict_proba(logit(np.clip(model.inplace_predict(data[0]), 1e-6, 1-1e-6))[:, None])[:, 1]
            for model, model_cal in zip(models, calibrated)
        ]
        return base, np.column_stack(predicted)

    val = read(split["val"], "val")
    test = read(split["test"], "test")
    val_base, val_teachers = candidate_scores(val)
    test_base, test_teachers = candidate_scores(test)
    scores = {"dense": (val_base, test_base)}
    for anchor in range(teacher.shape[1]+1):
        vt = val_teachers[:, anchor] if anchor < teacher.shape[1] else val_teachers.mean(axis=1)
        tt = test_teachers[:, anchor] if anchor < teacher.shape[1] else test_teachers.mean(axis=1)
        for weight in (0.25, 0.5, 0.75, 1):
            scores[f"head{anchor}_w{weight}"] = (val_base*(1-weight)+vt*weight, test_base*(1-weight)+tt*weight)
    validation = {
        name: evaluate(val[1], np.broadcast_to(v[:, None], val[1].shape), val[2])["mean"]
        for name, (v, _) in scores.items()
    }
    chosen = max(validation, key=lambda name: validation[name]["auprc"])
    value = scores[chosen][1]
    p = np.broadcast_to(value[:, None], test[1].shape)
    # Reuse the static dense relation head trained on the identical training panel.
    heads = load_heads("dense_static_relation", len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(test[0]) for m in heads]), np.arange(1, 30))
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    report = {"validation": validation, "selected": chosen, "test": evaluate(test[1], p, test[2], j)}
    (DEST / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(DEST / "predictions.npz", p_formed=p, p_states=j, groups=test[2])
    (DEST / "calibration.json").write_text(json.dumps([
        {"coefficient": float(m.coef_[0, 0]), "intercept": float(m.intercept_[0])} for m in calibrated
    ], indent=2) + "\n")
    print(chosen, validation[chosen], report["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
