"""Explore causal trajectory features for 1 ns hydrogen-bond formation."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
from tempfile import NamedTemporaryFile

import numpy as np

from .compare_hb_review import summarize
from .compare_horizons import trial38
from .data import TRAIN, VALIDATION, TEST, REPLICAS, cell, inputs, registry, shard, topology, trajectory
from .features import _mic
from .models import load_cpu
from .search_events import bench, cpu_predict, dump, fit, view
from .trial38_features import historical_hb_features

RUNS = Path("runs")
ROOT = Path("atlas-workspace")
OUT = RUNS / "hb_history"
SHORT = np.array([1, 2, 3, 5, 8, 10, 13, 17, 20, 26, 32, 40, 49])
CONFIGS = (
    ("xgb", 118, "hb-static", False, 5, 1.0),
    ("xgb", 118, "hb-motion", False, 4, 1.0),
    ("xgb", 118, "hb-occupancy", False, 4, 1.0),
    ("xgb", 118, "hb-dynamics", False, 4, 1.0),
    ("xgb", 118, "hb-dynamics", True, 3, 1.0),
    ("xgb", 118, "hb-dynamics", True, 5, 1.0),
    ("xgb", 142, "hb-dynamics", False, 5, 1.0),
    ("xgb", 166, "hb-dynamics", True, 5, 1.0),
    ("xgb", 118, "hb-dynamics", True, 7, 1.5),
    ("mlp", 118, "hb-dynamics", True, 64, 1.0),
    ("mlp-tail", 118, "hb-dynamics", True, 64, 1.0),
    ("xgb", 118, "hb-dynamics", True, 4, .75),
)


def read_distances(positions, boxes, indices, a, b):
    if all(boxes[t].ndim == 1 for t in indices):
        delta = positions[indices[:, None], b] - positions[indices[:, None], a]
        lengths = np.stack([boxes[t] for t in indices])[:, None]
        delta -= lengths*np.rint(delta/lengths)
        return np.linalg.norm(delta, axis=2).T
    return np.column_stack([
        np.linalg.norm(_mic(positions[t,b]-positions[t,a], boxes[t]), axis=1) for t in indices
    ])


def history(positions, boxes, t, pair):
    a, b = pair[:, :2].astype(np.int32).T
    current = pair[:, 2]
    short = read_distances(positions, boxes, t-SHORT, a, b)
    delta = current[:, None] - short
    near = short <= 3.5
    motion = np.column_stack((
        delta[:,0], delta[:,3], delta[:,5], delta[:,8], delta[:,-1],
        short.std(1), np.abs(np.diff(short, axis=1)).mean(1),
        (delta*SHORT).sum(1)/(SHORT**2).sum(),
    ))
    past = read_distances(positions, boxes, np.arange(t-5, -1, -5)[::-1], a, b)
    formed = past <= 3.5
    eligible = ~formed[:,:-2]
    target = formed[:,2:]
    related = eligible & (np.abs(past[:,:-2]-current[:,None]) <= .5)
    occupancy = np.column_stack((
        short.min(1), short.mean(1), near.mean(1), near[:,:6].mean(1),
        formed.mean(1), (eligible & target).sum(1)/(1+eligible.sum(1)),
        (related & target).sum(1)/(2+related.sum(1)),
        np.log1p(related.sum(1)),
    ))
    return np.column_stack((motion, occupancy)).astype(np.float32)


def prepare(protein, replica, stride):
    original = shard(ROOT, protein, replica, stride, 8.0)
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    path = original.with_name(f"hb-history-{original.stem}-{version}.npz")
    if path.exists():
        return path
    reg = registry(ROOT, protein)
    tid = trajectory(protein, replica)
    blocks = list(reg.blocks(tid))
    positions = np.concatenate([b.positions for b in blocks])
    boxes = [cell(b) for block in blocks for b in block.box]
    time = np.concatenate([b.time for b in blocks])
    if not np.allclose(np.diff(time), 100, rtol=0, atol=.01):
        raise ValueError(f"Invalid time grid: {tid}")
    with np.load(original) as source:
        pair, base, y, origins = (source[k] for k in ("pair", "features", "y", "origin"))
    selected = pair[:,2] <= 6.0
    pair, base, y, origins = (a[selected] for a in (pair, base, y, origins))
    bounds = np.r_[0, np.flatnonzero(np.diff(origins)) + 1, len(y)]
    past = np.concatenate([history(positions, boxes, int(origins[start]), pair[start:end])
                           for start, end in zip(bounds[:-1], bounds[1:])])
    meta, static = load_cpu("T1I14", RUNS / "confirmation")
    scores = static(inputs(pair, base, meta["width"], meta["representation"]))
    previous = scores
    if protein == "1mix_A":
        trial = trial38(RUNS / "legacy/trial38.pkl")
        coords = topology(reg.atoms(tid).to_pydict())
        old_length = float(np.asarray(blocks[0].box[0]).reshape(-1)[0])
        all_old = []
        n = len(positions[0])
        for start, end in zip(bounds[:-1], bounds[1:]):
            old_pairs, x = historical_hb_features(positions[origins[start]], old_length, coords)
            old_key = old_pairs[:,0]*n+old_pairs[:,1]
            modern = pair[start:end,:2].astype(np.int64)
            order = np.argsort(old_key)
            index = np.searchsorted(old_key[order], modern[:,0]*n+modern[:,1])
            if np.any(index == len(order)) or not np.array_equal(old_pairs[order[index]], modern):
                raise ValueError("Historical candidates differ")
            all_old.append(trial.predict_proba(x[order[index]])[:,1])
        previous = np.concatenate(all_old)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            np.savez(tmp, pair=pair, base=base, history=past, y=y, old=scores,
                     trial38=previous, ends=bounds[1:])
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return path


def load(proteins, stride):
    items = [(protein, replica) for protein in proteins for replica in REPLICAS]
    with ThreadPoolExecutor(3) as pool:
        paths = list(pool.map(lambda item:prepare(*item, stride), items))
    result = []
    for (protein, _), path in zip(items, paths):
        with np.load(path) as f:
            result.append(dict(**{k:f[k] for k in f.files}, protein=protein))
    return result


def score(parts, probabilities):
    return bench(parts, probabilities, ((None, None),))


def predict(parts, folder, record):
    model = cpu_predict(folder / record["fit"]["checkpoint"], record["config"])
    return [model(view(part, record["config"])) for part in parts]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    folder = OUT / ("refine" if args.refine else "initial")
    folder.mkdir(parents=True, exist_ok=True)
    train = load(TRAIN, 25)
    valid = load(VALIDATION, 100)
    print("DATA_READY", sum(len(p["y"]) for p in train), sum(len(p["y"]) for p in valid), flush=True)
    records = {}
    configs = CONFIGS
    if args.refine:
        configs = tuple(("xgb", width, "hb-dynamics", True, depth, weight)
                        for width in (118,166) for depth in (3,5,7) for weight in (.75,1.5))
    for index, cfg in enumerate(configs, start=481 if args.refine else 451):
        name = f"T1I{index}"
        fitted = fit(name, folder, train, cfg)
        row = dict(config=cfg, fit=fitted)
        row["validation"] = score(valid, predict(valid, folder, row))
        records[name] = row
        dump(folder/"validation.json", records)
        validation = row["validation"]
        print(name, validation["candidate"]["auprc"], validation["screens"][0]["reduction"],
              validation["passes_accuracy"], flush=True)
    winner = max(records, key=lambda k: (records[k]["validation"]["passes_accuracy"],
                                         records[k]["validation"]["screens"][0]["reduction"]))
    record = records[winner]
    dump(folder/"selection.json", dict(name=winner, **record))
    historical = load(("1mix_A",), 25)
    predictions = predict(historical, folder, record)
    labels = np.concatenate([p["y"] for p in historical])
    old = np.concatenate([p["trial38"] for p in historical])
    new = np.concatenate(predictions)
    comparison = score([dict(part, old=part["trial38"]) for part in historical], predictions)
    dump(folder/"historical.json", dict(name=winner, trial38=summarize(labels, old, new),
                                        metrics=comparison))
    if record["validation"]["passes_accuracy"] and record["validation"]["screens"][0]["passes_work"]:
        test = load(TEST, 100)
        dump(folder/"final.json", score(test, predict(test, folder, record)))


if __name__ == "__main__":
    main()
