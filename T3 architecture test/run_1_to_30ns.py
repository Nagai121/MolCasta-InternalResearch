"""Compare four T3 readouts on a shared 1–30 ns ROD candidate panel."""
import argparse
import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from run_probe import HERE, load_panel

ARMS = ("edge_rod", "independent", "smooth_edge_rod", "frozen_residual_edge_rod")
HORIZONS = tuple(range(1, 31))


class Readout(nn.Module):
    def __init__(self, features, arm):
        super().__init__()
        self.arm = arm
        self.encoder = nn.Sequential(nn.Linear(features, 24), nn.SiLU())
        points = 6 if arm == "smooth_edge_rod" else 30
        self.times = nn.Linear(24, points)
        if arm != "independent":
            self.edges = nn.Linear(24, 6 if points == 6 else 29)

    def forward(self, features, base_logits):
        encoded = self.encoder(features)
        logits = self.times(encoded)
        if self.arm == "smooth_edge_rod":
            logits = self.interpolate(logits, 30)
        if self.arm == "frozen_residual_edge_rod":
            logits = base_logits[:, None] + 0.5 * logits.tanh()
        probability = logits.sigmoid()
        left, right = probability[:, :-1], probability[:, 1:]
        lower = (left + right - 1).clamp_min(0)
        upper = torch.minimum(left, right)
        both = left * right
        if self.arm != "independent":
            edge = self.edges(encoded)
            if self.arm == "smooth_edge_rod":
                edge = self.interpolate(edge, 29)
            shift = edge.tanh()
            both = both + shift * torch.where(shift >= 0, upper - both, both - lower)
        joint = torch.stack([1 - left - right + both, right - both, left - both, both], dim=-1)
        return logits, joint

    @staticmethod
    def interpolate(values, length):
        return F.interpolate(values[:, None], size=length, mode="linear", align_corners=True)[:, 0]


def fit(x, y, train, test, arm, seed):
    torch.manual_seed(seed)
    scaler = StandardScaler().fit(x[train])
    a = torch.tensor(scaler.transform(x[train]), dtype=torch.float32)
    b = torch.tensor(y[train], dtype=torch.float32)
    train_base = torch.tensor(x[train, -1], dtype=torch.float32)
    test_base = torch.tensor(x[test, -1], dtype=torch.float32)
    states = (2 * b[:, :-1] + b[:, 1:]).long()
    model = Readout(x.shape[1], arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(125):
        optimizer.zero_grad()
        logits, joint = model(a, train_base)
        loss = F.binary_cross_entropy_with_logits(logits, b)
        if arm != "independent":
            observed = joint.gather(-1, states[..., None])[..., 0]
            loss = loss - 0.5 * observed.clamp_min(1e-7).log().mean()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        v = torch.tensor(scaler.transform(x[test]), dtype=torch.float32)
        logits, joint = model(v, test_base)
        probabilities = logits.sigmoid()
        assert torch.isfinite(joint).all() and joint.min() >= -1e-6
        torch.testing.assert_close(joint.sum(-1), torch.ones_like(joint[..., 0]))
        torch.testing.assert_close(joint[..., 2:].sum(-1), probabilities[:, :-1])
        torch.testing.assert_close(joint[..., 1] + joint[..., 3], probabilities[:, 1:])
        return probabilities.numpy(), joint.numpy()


def candidates_at_recall(labels, scores, groups):
    """Count candidate inspections for 80% recall within each PDB, including ties."""
    total = 0
    for group in np.unique(groups):
        match = groups == group
        positive_scores = scores[match][labels[match].astype(bool)]
        target = int(np.ceil(0.8 * len(positive_scores)))
        if target:
            threshold = np.sort(positive_scores)[-target]
            total += int((scores[match] >= threshold).sum())
    return total


def evaluate(y, p, groups, joint=None):
    times = []
    for i, horizon in enumerate(HORIZONS):
        times.append({
            "ns": horizon,
            "auprc": float(average_precision_score(y[:, i], p[:, i])),
            "brier": float(np.mean((p[:, i] - y[:, i]) ** 2)),
            "review_at_80": candidates_at_recall(y[:, i], p[:, i], groups),
        })
    result = {"times": times, "mean": {
        key: float(np.mean([row[key] for row in times]))
        for key in ("auprc", "brier", "review_at_80")
    }}
    if joint is not None:
        states = (2 * y[:, :-1] + y[:, 1:]).astype(int)
        joint = joint.clip(0)
        joint /= joint.sum(axis=-1, keepdims=True)
        observed = np.take_along_axis(joint, states[..., None], axis=-1)[..., 0]
        losses = -np.log(observed.clip(1e-7))
        formed = y[:, :-1].astype(bool)
        persistence = joint[..., 3] / joint[..., 2:].sum(axis=-1).clip(1e-7)
        result["edges"] = [
            {
                "from_ns": i + 1,
                "to_ns": i + 2,
                "joint_log_loss": float(losses[:, i].mean()),
                "persistence_brier": float(np.mean(
                    (persistence[formed[:, i], i] - y[formed[:, i], i + 1]) ** 2
                )),
                "state_counts_00_01_10_11": np.bincount(states[:, i], minlength=4).tolist(),
            }
            for i in range(29)
        ]
        for key in ("joint_log_loss", "persistence_brier"):
            result["mean"][key] = float(np.mean([row[key] for row in result["edges"]]))
    return result


def export_selection(output, arm, groups, probabilities, joints):
    """Export each time's top ten ROD pairs and their next-step state probabilities."""
    pack = HERE.parent / "experiments/M01_system1_3stage/local_260_cache/base/e05_test"
    selection = {}
    for protein in np.unique(groups):
        with np.load(pack / f"{protein}.npz") as source:
            pairs = source["hb_form_pair"]
        local = probabilities[groups == protein]
        edges = joints[groups == protein]
        assert len(pairs) == len(local)
        selection[protein] = {}
        for i, horizon in enumerate(HORIZONS):
            top = np.argsort(-local[:, i], kind="stable")[:10]
            selection[protein][horizon] = [
                {
                    "atom_pair": pairs[j].tolist(),
                    "p_formed": float(local[j, i]),
                    "p_00_01_10_11_to_next_ns": edges[j, i].clip(0).tolist() if i < 29 else None,
                }
                for j in top
            ]
    output[arm] = selection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    panel = list(load_panel(HORIZONS))
    x, y, score, _ = (np.concatenate(parts) for parts in zip(*(row[1:] for row in panel)))
    groups = np.repeat([row[0] for row in panel], [len(row[2]) for row in panel])
    folds = list(GroupKFold(n_splits=5).split(x, groups=groups))
    result = {
        "panel": {row[0]: len(row[2]) for row in panel},
        "folds": [np.unique(groups[test]).tolist() for _, test in folds],
        "frozen_t1i2007": evaluate(y, np.broadcast_to(score[:, None], y.shape), groups),
        "runs": {},
    }
    selections = {}
    for seed in ((17,) if args.selection_only else (17, 31, 47)):
        result["runs"][seed] = {}
        for arm in ARMS:
            p = np.empty_like(y)
            joint = np.empty((len(y), 29, 4))
            for train, test in folds:
                p[test], joint[test] = fit(x, y, train, test, arm, seed)
            result["runs"][seed][arm] = evaluate(y, p, groups, joint)
            if seed == 17:
                export_selection(selections, arm, groups, p, joint)
            print(seed, arm, result["runs"][seed][arm]["mean"], flush=True)
        if seed == 17:
            (HERE / "selected_candidates_1_to_30ns.json").write_text(
                json.dumps(selections) + "\n", encoding="utf-8"
            )
    if not args.selection_only:
        (HERE / "results_1_to_30ns.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
