"""Compare origin-only harmonic trial paths as preprocessor features."""
import argparse
import hashlib
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, log_loss

from .data import TRAIN, TEST, cell, registry, topology, trajectory
from .features import _mic
from .hb_ap_replay import replay
from .hb_cloud import add_cloud
from .hb_directional import add_directional
from .hb_explicit_context import add_explicit_context
from .hb_explicit_hydrogen import add_explicit
from .hb_occupied import add_occupied
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load, predict, validation_report
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING, dump


def trial_paths(position, box, pair, topo, rng):
    a, b = pair[:, :2].astype(np.intp).T
    ca = np.array([res["CA"] for res in topo[0]])
    owner = np.full(len(position), -1, dtype=int)
    for i, res in enumerate(topo[0]):
        owner[list(res.values())] = i
    if np.any(owner[pair[:, :2].astype(np.intp)] < 0):
        raise ValueError("Candidate atom without a residue anchor")
    anchors = position[ca]
    sep = _mic(anchors[:, None] - anchors[None, :], box)
    d = np.linalg.norm(sep, axis=-1)
    contact = ((d > 0) & (d < 9.)).astype(np.float32)
    degree = np.maximum(contact.sum(1), 1)
    offset = _mic(position - anchors[np.maximum(owner, 0)], box)
    # Opposite initial velocities reduce sampling imbalance across trial paths.
    velocities = rng.normal(0., .30, (len(ca), 3, 3)).astype(np.float32)
    velocities = np.concatenate((velocities, -velocities), axis=1)
    angular = rng.normal(0., .20, (len(ca), 3, 3)).astype(np.float32)
    angular = np.concatenate((angular, -angular), axis=1)
    shift = np.zeros_like(velocities)
    delta = _mic(position[b] - position[a], box)
    angles = np.cross(angular[owner[b]], offset[b, None]) - np.cross(angular[owner[a]], offset[a, None])
    tracks = [[], []]
    for step in range(1, 9):
        neighbor = (contact @ shift.reshape(len(ca), -1)).reshape(shift.shape)
        acceleration = .35 * (neighbor / degree[:, None, None] - shift) - .18 * shift
        velocities = .91 * velocities + .25 * acceleration
        shift += .25 * velocities
        moved = delta[:, None, :] + shift[owner[b]] - shift[owner[a]]
        tracks[0].append(np.linalg.norm(moved, axis=-1))
        # Small, damped local rotational displacement, superposed on residue motion.
        tracks[1].append(np.linalg.norm(moved + (step / 8.) * np.exp(-step / 10.) * angles, axis=-1))
    blocks = []
    for track in tracks:
        d = np.stack(track, axis=1)
        change = d - pair[:, 2, None, None]
        blocks.append(np.column_stack((change.mean((1, 2)), change.std((1, 2)),
            change.min((1, 2)), change.max((1, 2)), (d <= 3.5).mean((1, 2)),
            (d <= 4.).mean((1, 2)), (change[:, -1] < -.25).mean(1),
            (np.diff(d, axis=1) < 0).mean((1, 2)))).astype(np.float32))
    return np.column_stack(blocks)


def prepare(part, stride):
    add_cloud(part, stride)
    add_directional(part, stride)
    add_occupied(part, stride)
    reg = registry(ROOT, part["protein"])
    tid = trajectory(part["protein"], part["replica"])
    key = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    folder = ROOT / part["protein"] / "trajectories" / tid / "hb-pseudotrajectory"
    folder.mkdir(exist_ok=True)
    path = folder / f"{stride}-{key}.npz"
    values = None
    if path.is_file():
        with np.load(path) as data:
            if np.array_equal(data["pair"], part["pair"]) and np.array_equal(data["origin"], part["origin"]):
                values = data["values"]
    if values is None:
        topo = topology(reg.atoms(tid).to_pydict())
        rows = []
        for start, end in zip(np.r_[0, part["ends"][:-1]], part["ends"]):
            if start == end:
                continue
            origin = int(part["origin"][start])
            block = next(reg.blocks(tid, start=origin, stop=origin+1))
            rows.append(trial_paths(block.positions[0], cell(block.box[0]), part["pair"][start:end],
                                    topo, np.random.default_rng(27182 + origin)))
        values = np.concatenate(rows)
        with NamedTemporaryFile(dir=folder, delete=False) as temporary:
            np.savez(temporary, values=values, pair=part["pair"], origin=part["origin"])
        Path(temporary.name).replace(path)
    part["harmonic"] = values[:, :8]
    part["rotational"] = values[:, 8:]


def prepare_local(part, stride):
    from .hb_peptide_motion import add_peptide_motion
    from .hb_torsional import add_torsional

    add_cloud(part, stride)
    add_directional(part, stride)
    add_occupied(part, stride)
    add_peptide_motion(part, stride)
    add_torsional(part, stride)


def compare_bands(panel):
    valid = load(panel, 100, geometry=True)
    for part in valid:
        prepare(part, 100)
        prepare_local(part, 100)
        add_explicit(part, 100)
        add_explicit_context(part)
    frozen = json.loads((OUT / "selections/T1I2007/ap_recipe.json").read_bytes())
    _, original = replay(valid, frozen)
    baseline = validation_report(valid, original)
    p = np.concatenate(original)
    y = np.concatenate([part["y"] for part in valid])
    region = np.digitize(np.concatenate([part["pair"][:, 2] for part in valid]), [4., 4.75])
    breaks = np.cumsum([len(part["y"]) for part in valid])[:-1]
    guard = baseline["candidate"]["logloss"]
    result = {}
    for stage in ("ap10_pseudotrajectory", "ap10_pseudotrajectory_local"):
        records = json.loads((OUT / stage / "validation.json").read_bytes())
        for name, record in records.items():
            change = np.concatenate(predict(valid, OUT / stage, record)).astype(np.float64) - p
            best = p
            best_ap = baseline["candidate"]["auprc"]
            chosen = (0., 0., 0.)
            tried = []
            for weights in itertools.product((0., .0625, .125, .25), repeat=3):
                q = p + np.take(weights, region) * change
                ap, loss = float(average_precision_score(y, q)), float(log_loss(y, q))
                tried.append(dict(weights=weights, auprc=ap, logloss=loss))
                if loss <= guard and ap > best_ap:
                    best, best_ap, chosen = q, ap, weights
            result[name] = dict(weights=chosen, validation=validation_report(valid, np.split(best, breaks)),
                                trials=tried)
            print(name, chosen, result[name]["validation"]["candidate"], flush=True)
    dump(OUT / "ap10_pseudotrajectory_bands.json", dict(proteins=panel, baseline=baseline, models=result))


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--local", action="store_true")
    modes.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    panel = panel10()
    if args.compare:
        compare_bands(panel)
        return
    prepare_features = prepare_local if args.local else prepare
    middle = EXTRA_TRAINING + ADDITIONAL_TRAINING
    extra = tuple(json.loads((OUT / "diverse_training_panel.json").read_bytes())["proteins"])
    training = TRAIN + middle + extra
    if set(training) & set(panel + TEST):
        raise ValueError("Training and evaluation proteins overlap")
    groups = [(load(names, stride, geometry=True), stride)
              for names, stride in ((TRAIN, 25), (middle, 50), (extra, 100))]
    valid = load(panel, 100, geometry=True)
    started = time.perf_counter()
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(prepare_features, part, stride)
                for parts, stride in [*groups, (valid, 100)] for part in parts]
        for job in jobs:
            job.result()
    print("Pseudotrajectory features ready", flush=True)
    elapsed = time.perf_counter() - started
    train = [part for parts, _ in groups for part in parts]
    stage = "ap10_pseudotrajectory_local" if args.local else "ap10_pseudotrajectory"
    kinds = ("peptide", "torsional") if args.local else ("directional", "harmonic", "rotational")
    choices = tuple(("xgb", 118, f"hb-origin-stacked-{name}", False, 6, 1.) for name in kinds)
    explore(stage, choices, 1884 if args.local else 1881, train, valid)
    for part in valid:
        add_explicit(part, 100)
        add_explicit_context(part)
    frozen = json.loads((OUT / "selections/T1I2007/ap_recipe.json").read_bytes())
    _, original = replay(valid, frozen)
    baseline = validation_report(valid, original)
    p = np.concatenate(original)
    y = np.concatenate([part["y"] for part in valid])
    records = json.loads((OUT / stage / "validation.json").read_bytes())
    trials = {}
    for name, record in records.items():
        q = np.concatenate(predict(valid, OUT / stage, record))
        trials[name] = [{"weight": w, "auprc": float(average_precision_score(y, p + w*(q-p))),
                         "logloss": float(log_loss(y, p + w*(q-p)))}
                        for w in (0., .0625, .125, .25, .5)]
    dump(OUT / stage / "comparison.json", dict(validation=panel, training=training,
         cpu_feature_wall_seconds=elapsed, baseline=baseline, mixtures=trials))
    print(json.dumps(trials), flush=True)


if __name__ == "__main__":
    main()
