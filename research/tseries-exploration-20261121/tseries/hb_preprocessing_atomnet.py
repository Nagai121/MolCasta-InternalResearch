"""Learn a point-cloud representation of atom neighborhoods around ROD candidates."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from .data import HISTORICAL, TEST, TRAIN, cell, registry, topology, trajectory
from .features import _mic
from .hb_preprocessing_pocket import unit
from .hb_preprocessing_search import prepare as prepare_static
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, load, validation_report
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump, view

STATIC = ("xgb", 166, "hb-origin-stacked-explicit_context", False, 8, 1.)


def neighborhoods(position, box, pair, atomtype, anchors, owner):
    a, b = pair[:, :2].astype(np.intp).T
    coords = position.astype(np.float64)
    if box.ndim == 1:
        period = box.astype(np.float64)
        coords = coords % period
    else:
        period = 1.
        coords = (coords @ np.linalg.inv(box.astype(np.float64))) % 1.
    coords = np.minimum(coords, np.nextafter(period, 0.))
    tree = cKDTree(coords, boxsize=period)
    axis = unit(_mic(position[b]-position[a], box))
    channels = []
    for index, target, u, anchor in ((a, b, axis, anchors[0]), (b, a, -axis, anchors[1])):
        width = min(22, len(position))
        _, neighbors = tree.query(coords[index], k=width)
        delta = _mic(position[neighbors]-position[index, None], box)
        radius = np.linalg.norm(delta, axis=-1)
        v = _mic(position[anchor[index]]-position[index], box)
        v -= (u*v).sum(axis=1, keepdims=True)*u
        min_axis = np.eye(3)[np.argmin(abs(u), axis=1)]
        default = min_axis-(min_axis*u).sum(axis=1, keepdims=True)*u
        v = unit(np.where(np.linalg.norm(v, axis=1, keepdims=True) > 1e-6, v, default))
        w = np.cross(u, v)
        d = np.stack([(t[:, None]*delta).sum(axis=-1) for t in (u, v, w)], axis=-1)
        chemistry = np.eye(4)[atomtype[neighbors]]
        member = (owner[neighbors] == owner[index, None]).astype(float)
        competing = (owner[neighbors] == owner[target, None]).astype(float)
        active = (neighbors != index[:, None]) & (neighbors != target[:, None])
        x = np.concatenate((d/4., radius[:, :, None]/4., chemistry,
                            member[:, :, None], competing[:, :, None],
                            active[:, :, None]), axis=2)
        channels.append(np.pad(x, ((0, 0), (0, 22-width), (0, 0))))
    return np.stack(channels, axis=1).astype(np.float16)


def prepare(part, stride):
    prepare_static(part, stride)
    reg = registry(ROOT, part["protein"])
    tid = trajectory(part["protein"], part["replica"])
    folder = ROOT/part["protein"]/"trajectories"/tid/"hb-directed-atom-neighborhood"
    folder.mkdir(exist_ok=True)
    runtime = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    cache = folder/f"{stride}-{runtime}.npz"
    if cache.exists():
        with np.load(cache) as data:
            if np.array_equal(data["pair"], part["pair"]) and np.array_equal(data["origin"], part["origin"]):
                part["neighborhood"] = data["neighborhood"]
                return
    atoms = reg.atoms(tid).to_pydict()
    ctx = topology(atoms)[2]
    atomtype = np.select([np.asarray(atoms["element"]) == e for e in ("O", "N", "S")], [1, 2, 3])
    anchor = np.tile(np.arange(len(atomtype)), (2, 1))
    anchor[0, ctx[5]] = ctx[8]
    anchor[1, ctx[9]] = ctx[12]
    rows = []
    for start, end in zip(np.r_[0, part["ends"][:-1]], part["ends"]):
        if start == end:
            continue
        origin = int(part["origin"][start])
        snap = next(reg.blocks(tid, start=origin, stop=origin+1))
        rows.append(neighborhoods(snap.positions[0], cell(snap.box[0]), part["pair"][start:end],
                                  atomtype, anchor, ctx[1]))
    part["neighborhood"] = np.concatenate(rows)
    with NamedTemporaryFile(dir=folder, delete=False) as file:
        np.savez(file, pair=part["pair"], origin=part["origin"], neighborhood=part["neighborhood"])
    Path(file.name).replace(cache)


def network(width):
    import torch
    from torch import nn

    class AtomNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.point = nn.Sequential(nn.Linear(10, 40), nn.SiLU(), nn.Linear(40, 48), nn.SiLU())
            self.gate = nn.Linear(48, 1)
            self.summary = nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.SiLU())
            self.head = nn.Sequential(nn.Linear(128+4*48, 144), nn.LayerNorm(144), nn.SiLU(),
                                      nn.Linear(144, 64), nn.SiLU(), nn.Linear(64, 2))

        def forward(self, flat, atoms):
            valid = atoms[:, :, :, -1:].bool()
            h = self.point(atoms[:, :, :, :-1])
            g = self.gate(h).masked_fill(~valid, -1e4).softmax(dim=2)
            mean = (h*g*valid).sum(dim=2)
            maximum = h.masked_fill(~valid, -1e4).amax(dim=2)
            maximum = torch.where(valid.any(dim=2), maximum, 0.)
            return self.head(torch.cat((self.summary(flat), mean.flatten(1), maximum.flatten(1)), dim=1))

    return AtomNet()


def train(train_parts, output, auxiliary, seed):
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    started = perf_counter()
    torch.manual_seed(seed)
    raw = np.concatenate([view(p, STATIC) for p in train_parts])
    center = raw.mean(axis=0)
    scale = np.maximum(raw.std(axis=0), 1e-5)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = torch.as_tensor(np.clip((raw-center)/scale, -12., 12.), device="cuda")
    del raw
    atoms = torch.as_tensor(np.concatenate([p["neighborhood"] for p in train_parts]), device="cuda")
    label = torch.as_tensor(np.concatenate([p["y"] for p in train_parts]), device="cuda").float()
    delta = np.concatenate([p["future_distance"]-p["pair"][:, 2] for p in train_parts])
    delta = torch.as_tensor(np.clip(delta, -3., 3.), device="cuda")
    model = network(x.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.015)
    for epoch in range(15):
        for ids in torch.randperm(len(x), device="cuda").split(2048):
            logits = model(x[ids], atoms[ids].float())
            loss = (F.binary_cross_entropy_with_logits(logits[:, 0], label[ids]) +
                    auxiliary*F.smooth_l1_loss(logits[:, 1], delta[ids], beta=.5))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if (epoch+1) % 5 == 0:
            print("ATOMNET CUDA", epoch+1, loss.detach().item(), flush=True)
    torch.cuda.synchronize()
    torch.save(dict(model=model.cpu().state_dict(), center=torch.from_numpy(center),
                    scale=torch.from_numpy(scale)), output)
    return dict(checkpoint=output.name, sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                cuda="cuda:0", updater="AdamW", train_rows=len(label), auxiliary=auxiliary, seed=seed,
                fit_seconds=perf_counter()-started, cuda_allocated_peak_bytes=torch.cuda.max_memory_allocated())


def read_and_predict(parts, folder, row):
    import torch

    path = folder/row["fit"]["checkpoint"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["fit"]["sha256"]:
        raise ValueError("AtomNet checkpoint changed")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model = network(len(weights["center"]))
    model.load_state_dict(weights["model"])
    model.eval()
    scores = []
    with torch.inference_mode():
        for part in parts:
            x = (torch.from_numpy(view(part, STATIC))-weights["center"])/weights["scale"]
            chunks = []
            for ids in torch.arange(len(x)).split(2048):
                atoms = torch.from_numpy(part["neighborhood"][ids.numpy()]).float()
                chunks.append(model(x[ids].clamp(-12., 12.), atoms)[:, 0].sigmoid().numpy())
            scores.append(np.concatenate(chunks))
    return scores


def main():
    extra = tuple(json.loads((OUT/"diverse_training_panel.json").read_bytes())["proteins"])
    training, panel = TRAIN+ADDITIONAL_TRAINING+EXTRA_TRAINING+extra, panel10()
    if set(training) & set(panel + TEST + HISTORICAL):
        raise ValueError("Training overlaps reserved panels")
    train_parts = load(training, 100, targets=True, geometry=True)
    valid = load(panel, 100, geometry=True)
    with ThreadPoolExecutor(3) as pool:
        for part, _ in zip(train_parts+valid, pool.map(lambda p: prepare(p, 100), train_parts+valid), strict=True):
            print("ATOMNET INPUTS", part["protein"], part["replica"], flush=True)
    for number, aux in ((2221, 0.), (2222, .25)):
        name = f"T1I{number}"
        folder = OUT/"ap15_preprocessing"/name
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder/"selection.json").exists():
            fit = train(train_parts, folder/f"{name}.pt", aux, 73898)
            row = dict(name=name, fit=fit, config=("hb-pocket-net",), training=training,
                       validation_proteins=panel)
            row["validation"] = validation_report(valid, read_and_predict(valid, folder, row))
            dump(folder/"selection.json", row)
            print(name, row["validation"]["candidate"], flush=True)


if __name__ == "__main__":
    main()
