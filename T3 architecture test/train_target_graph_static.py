"""Test endpoint message passing with only static ROD features at inference."""
import json
from concurrent.futures import ThreadPoolExecutor

import MDAnalysis as mda
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from run_1_to_30ns import evaluate
from train_t3i0001 import HERE, frame, mic_dist, parse_topology, roster, trajectory_paths
from train_target_boosted import OUT
from train_target_dense_static import DEST as DENSE, ORIGINS

DEST = OUT / "static_graph"
RICH = HERE / "T3I0001_rich"
N_TIME = 30


def load_groups(group, proteins):
    root = DENSE if group == "train" else RICH
    def load_protein(protein):
        with np.load(root / "data" / group / f"{protein}.npz") as data:
            x, y, pairs = (data[k] for k in ("x", "y", "pairs"))
        if group == "test":
            return [(x, y, pairs, protein)]
        pdb, trajectory = trajectory_paths(protein)
        topology = parse_topology(pdb)
        donors, dr = topology["donors"][:, :2].T
        acceptors, ar = topology["acceptors"][:, :2].T
        universe = mda.Universe(str(pdb), str(trajectory))
        start = 0
        samples = []
        for origin in ORIGINS if group == "train" else (10, 300):
            _, pos, box = frame(universe, origin)
            distance = mic_dist(pos[donors[:, None]], pos[acceptors[None, :]], box)
            i, j = np.where((distance > 3.5) & (distance <= 6) & (dr[:, None] != ar[None, :]))
            end = start + len(i)
            np.testing.assert_array_equal(pairs[start:end], np.column_stack((donors[i], acceptors[j])))
            samples.append((x[start:end], y[start:end], pairs[start:end], protein))
            start = end
        assert start == len(pairs)
        return samples
    with ThreadPoolExecutor(max_workers=4) as pool:
        return [sample for rows in pool.map(load_protein, proteins) for sample in rows]


def pack(samples, scaler, device):
    features, labels, pair_parts, names = [], [], [], []
    offset = 0
    for x, y, pairs, protein in samples:
        _, inverse = np.unique(pairs, return_inverse=True)
        endpoints = inverse.reshape(pairs.shape) + offset
        offset = int(endpoints.max()) + 1
        features.append(scaler.transform(x))
        labels.append(y)
        pair_parts.append(endpoints)
        names.extend([protein] * len(y))
    x, y, pairs = [np.concatenate(parts) for parts in (features, labels, pair_parts)]
    return (
        torch.as_tensor(x, dtype=torch.float32, device=device),
        torch.as_tensor(y, dtype=torch.float32, device=device),
        torch.as_tensor(pairs, dtype=torch.long, device=device),
        np.asarray(names),
        offset,
    )


class Selector(nn.Module):
    def __init__(self, features, width, graph, temporal):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(features, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.message = nn.ModuleList(
            nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, width))
            for _ in range(graph)
        )
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(graph))
        self.marginal = nn.Linear(width, 6 if temporal else 1)
        self.dependence = nn.Linear(width, 6)

    def forward(self, x, pair, nodes):
        z = self.encode(x)
        for block, norm in zip(self.message, self.norm):
            context = []
            for endpoint in pair.T:
                total = z.new_zeros(nodes, z.shape[1]).index_add_(0, endpoint, z)
                count = torch.bincount(endpoint, minlength=nodes)[endpoint, None]
                context.append((total[endpoint] - z) / (count - 1).clamp_min(1))
            z = norm(z + block(torch.cat((z, *context), dim=1)))
        logits = interpolate(self.marginal(z), N_TIME)
        p = logits.sigmoid()
        a, b = p[:, :-1], p[:, 1:]
        independent = a * b
        low, high = (a + b - 1).clamp_min(0), torch.minimum(a, b)
        shift = interpolate(self.dependence(z), N_TIME - 1).tanh()
        both = independent + shift * torch.where(shift >= 0, high - independent, independent - low)
        j = torch.stack((1-a-b+both, b-both, a-both, both), dim=-1)
        return logits, j


def interpolate(values, length):
    if values.shape[1] == 1:
        return values.expand(-1, length)
    return F.interpolate(values[:, None], size=length, mode="linear", align_corners=True)[:, 0]


def score(model, batch):
    x, y, pair, groups, nodes = batch
    model.eval()
    with torch.no_grad():
        logits, joint = model(x, pair, nodes)
        p = logits.sigmoid()
        torch.testing.assert_close(joint.sum(-1), torch.ones_like(joint[..., 0]))
        torch.testing.assert_close(joint[..., 2:].sum(-1), p[:, :-1])
        torch.testing.assert_close(joint[..., 1] + joint[..., 3], p[:, 1:])
    return evaluate(y.cpu().numpy(), p.cpu().numpy(), groups, joint.cpu().numpy())


def train(model, train_packs, val, seed):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.004)
    best = None
    for epoch in range(1, 19):
        model.train()
        for index in rng.permutation(len(train_packs)):
            x, y, pairs, _, nodes = train_packs[index]
            opt.zero_grad()
            logits, joint = model(x, pairs, nodes)
            states = (2 * y[:, :-1] + y[:, 1:]).long()
            nll = -joint.gather(-1, states[..., None]).clamp_min(1e-7).log().mean()
            loss = F.binary_cross_entropy_with_logits(logits, y) + 0.15 * nll
            loss.backward()
            opt.step()
        if epoch in (6, 12, 18):
            report = score(model, val)
            current = report["mean"]["auprc"]
            if best is None or current > best[0]:
                best = (current, epoch, report, {k: w.detach().cpu().clone() for k, w in model.state_dict().items()})
    return best


def main():
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    split = roster()
    train_rows, val_rows, test_rows = (load_groups(s, split[s]) for s in ("train", "val", "test"))
    scaler = StandardScaler().fit(np.concatenate([r[0] for r in train_rows]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    indices = np.random.default_rng(17).permutation(len(train_rows))
    train_packs = [pack([train_rows[i] for i in indices[k:k+6]], scaler, device)
                   for k in range(0, len(indices), 6)]
    val = pack(val_rows, scaler, device)
    configurations = {
        "individual_pooled": (0, False), "individual_time": (0, True),
        "graph_pooled": (2, False), "graph_time": (2, True),
    }
    validation, checkpoints = {}, {}
    for name, (graph, temporal) in configurations.items():
        torch.manual_seed(17)
        model = Selector(scaler.n_features_in_, 64, graph, temporal).to(device)
        _, epoch, report, weights = train(model, train_packs, val, seed=17)
        validation[name] = {"epoch": epoch, "report": report}
        checkpoints[name] = weights
        print(name, epoch, report["mean"], flush=True)
    winner = max(validation, key=lambda k: validation[k]["report"]["mean"]["auprc"])
    graph, temporal = configurations[winner]
    torch.save({
        "weights": checkpoints[winner], "graph_depth": graph, "temporal": temporal, "width": 64,
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "features": scaler.n_features_in_,
    }, DEST / "selector.pt")
    checkpoint = torch.load(DEST / "selector.pt", weights_only=True)
    model = Selector(checkpoint["features"], checkpoint["width"], checkpoint["graph_depth"],
                     checkpoint["temporal"]).to(device)
    model.load_state_dict(checkpoint["weights"])
    final = score(model, pack(test_rows, scaler, device))
    output = {"split": split, "validation": validation, "selected": winner, "test": final}
    (DEST / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    print(winner, final["mean"], flush=True)


if __name__ == "__main__":
    main()
