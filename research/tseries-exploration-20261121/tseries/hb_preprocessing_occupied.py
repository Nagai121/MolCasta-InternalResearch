"""Use actual origin-frame hydrogens to characterize already occupied partners."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .data import HISTORICAL, TEST, TRAIN, cell, registry, topology, trajectory
from .features import _mic, _pd
from .hb_explicit_hydrogen import open_explicit
from .hb_preprocessing_search import prepare as prepare_static
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING


def frame(origin, snap, pair, context, explicit, reader):
    pos = snap.positions[0]
    n = len(pos)
    box = cell(snap.box[0])
    donors, acceptors, cross = (context[i] for i in (5, 9, 13))
    distance = _pd(pos[donors], pos[acceptors], box)
    x, y = np.where((distance <= 3.5) & cross)
    oi, oj = donors[x], acceptors[y]
    a, b = pair[:, :2].astype(np.intp).T
    _, _, _, quality, _, _, ha, aligned = reader(origin, snap, np.column_stack((oi, oj))).T
    vectors = _mic(pos[oj]-pos[oi], box) / np.maximum(distance[x, y][:, None], 1e-8)
    query = _mic(pos[b]-pos[a], box) / pair[:, 2, None]
    out = []
    for endpoint, related, opposite in ((a, oi, oj), (b, oj, oi)):
        cnt = np.bincount(related, minlength=n)
        strong = np.zeros(n)
        np.maximum.at(strong, related, quality)
        mass = np.bincount(related, weights=quality, minlength=n)
        sign = np.bincount(related, weights=aligned > 0, minlength=n)
        ha_min = np.full(n, 9.)
        np.minimum.at(ha_min, related, ha)
        aggregate = np.zeros((n, 3))
        np.add.at(aggregate, related, quality[:, None]*vectors)
        alignment = (query*aggregate[endpoint]).sum(axis=1) / np.maximum(mass[endpoint], 1e-7)
        adjacent_mass = np.bincount(opposite, weights=quality, minlength=n)
        second = np.bincount(related, weights=quality*adjacent_mass[opposite], minlength=n)
        out += [cnt[endpoint], strong[endpoint], mass[endpoint], sign[endpoint], ha_min[endpoint],
                alignment, second[endpoint], explicit[:, 3] / np.maximum(mass[endpoint]+explicit[:, 3], 1e-7)]
    return np.column_stack(out).astype(np.float32)


def prepare(part, stride):
    prepare_static(part, stride)
    reg = registry(ROOT, part["protein"])
    tid = trajectory(part["protein"], part["replica"])
    folder = ROOT / part["protein"] / "trajectories" / tid / "hb-explicit-occupied"
    folder.mkdir(exist_ok=True)
    stamp = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    path = folder / f"{stride}-{stamp}.npz"
    values = None
    if path.is_file():
        with np.load(path) as data:
            if np.array_equal(data["pair"], part["pair"]) and np.array_equal(data["origin"], part["origin"]):
                values = data["values"]
    if values is None:
        context = topology(reg.atoms(tid).to_pydict())[2]
        rows = []
        with open_explicit(reg, part["protein"], part["replica"]) as reader:
            for begin, end in zip(np.r_[0, part["ends"][:-1]], part["ends"]):
                if begin == end:
                    continue
                origin = int(part["origin"][begin])
                snap = next(reg.blocks(tid, start=origin, stop=origin+1))
                rows.append(frame(origin, snap, part["pair"][begin:end], context,
                                  part["explicit"][begin:end], reader))
        values = np.concatenate(rows)
        with NamedTemporaryFile(dir=folder, delete=False) as file:
            np.savez(file, values=values, pair=part["pair"], origin=part["origin"])
        Path(file.name).replace(path)
    part["explicit_occupied"] = np.column_stack((values, part["explicit_context"]))
    part["occupied_matching"] = np.column_stack((values, part["matching"]))


def main():
    training = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    training += tuple(json.loads((OUT/"diverse_training_panel.json").read_bytes())["proteins"])
    panel = panel10()
    if len(set(training)) != len(training) or set(training) & set(panel+TEST+HISTORICAL):
        raise ValueError("Training overlaps reserved panels")
    train, valid = (load(group, 100, geometry=True) for group in (training, panel))
    with ThreadPoolExecutor(3) as pool:
        for part, _ in zip(train+valid, pool.map(lambda p: prepare(p, 100), train+valid), strict=True):
            print("OCCUPIED INPUTS", part["protein"], part["replica"], flush=True)
    for name, block in ((2161, "explicit_occupied"), (2162, "occupied_matching")):
        stage = f"ap15_preprocessing/T1I{name}"
        if not (OUT/stage/"selection.json").exists():
            explore(stage, (("xgb-rounds-420", 166, f"hb-origin-stacked-{block}", False, 8, 1.),),
                    name, train, valid)


if __name__ == "__main__":
    main()
