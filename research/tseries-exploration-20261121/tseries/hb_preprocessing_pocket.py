"""Compare atom-typed angular occupancy in aligned donor–acceptor pockets."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial import cKDTree

from .data import HISTORICAL, TEST, TRAIN, cell, registry, topology, trajectory
from .features import _mic
from .hb_preprocessing_search import prepare as prepare_static
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def pockets(position, box, pair, polar, anchors):
    a, b = pair[:, :2].astype(np.intp).T
    if box.ndim == 1:
        box_coords, period = position % box, box
    else:
        box_coords, period = (position @ np.linalg.inv(box)) % 1., 1.
    tree = cKDTree(box_coords, boxsize=period)
    axis = unit(_mic(position[b]-position[a], box))
    out = []
    for endpoint, opposite, sign, anchor in ((a, b, 1., anchors[0]), (b, a, -1., anchors[1])):
        _, near = tree.query(box_coords[endpoint], k=min(len(position), 42))
        d = _mic(position[near]-position[endpoint, None], box)
        u = sign*axis
        v = _mic(position[anchor[endpoint]]-position[endpoint], box)
        v -= (v*u).sum(axis=1, keepdims=True)*u
        v = unit(v)
        w = np.cross(u, v)
        rotated = np.stack([np.einsum("nki,ni->nk", d, z) for z in (u, v, w)], axis=2)
        radius = np.linalg.norm(rotated, axis=2)
        selected = (near != endpoint[:, None]) & (near != opposite[:, None])
        direction = rotated / np.maximum(radius[:, :, None], 1e-8)
        for chemical in range(3):
            mask = selected & (polar[near] == chemical)
            for extent in (2.8, 4.8):
                kernel = np.exp(-.5*((radius-extent)/.75)**2)*mask
                front = np.maximum(direction[:, :, 0], 0.)
                behind = np.maximum(-direction[:, :, 0], 0.)
                out += [kernel.sum(axis=1), (kernel*front**2).sum(axis=1),
                        (kernel*behind**2).sum(axis=1), (kernel*direction[:, :, 1]).sum(axis=1),
                        (kernel*direction[:, :, 2]**2).sum(axis=1)]
    return np.column_stack(out).astype(np.float32)


def prepare(part, stride):
    prepare_static(part, stride)
    reg = registry(ROOT, part["protein"])
    tid = trajectory(part["protein"], part["replica"])
    folder = ROOT / part["protein"] / "trajectories" / tid / "hb-pocket-moments"
    folder.mkdir(exist_ok=True)
    key = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    path = folder / f"{stride}-{key}.npz"
    values = None
    if path.is_file():
        with np.load(path) as data:
            if np.array_equal(data["pair"], part["pair"]) and np.array_equal(data["origin"], part["origin"]):
                values = data["values"]
    if values is None:
        atoms = reg.atoms(tid).to_pydict()
        context = topology(atoms)[2]
        anchor = np.tile(np.arange(len(atoms["name"])), (2, 1))
        anchor[0, context[5]] = context[8]
        anchor[1, context[9]] = context[12]
        elements = np.asarray(atoms["element"])
        polar = np.where(elements == "O", 1, np.where(np.isin(elements, ("N", "S")), 2, 0))
        rows = []
        for start, end in zip(np.r_[0, part["ends"][:-1]], part["ends"]):
            if start == end:
                continue
            origin = int(part["origin"][start])
            block = next(reg.blocks(tid, start=origin, stop=origin+1))
            rows.append(pockets(block.positions[0], cell(block.box[0]), part["pair"][start:end], polar, anchor))
        values = np.concatenate(rows)
        with NamedTemporaryFile(dir=folder, delete=False) as file:
            np.savez(file, pair=part["pair"], origin=part["origin"], values=values)
        Path(file.name).replace(path)
    part["pocket"] = np.column_stack((values, part["explicit_context"]))
    part["pocket_graph"] = np.column_stack((values, part["matching"]))


def main():
    training = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    for source in ("diverse_training_panel", "volume_training_panel"):
        training += tuple(json.loads((OUT/f"{source}.json").read_bytes())["proteins"])
    panel = panel10()
    if len(set(training)) != len(training) or set(training) & set(panel+TEST+HISTORICAL):
        raise ValueError("Training overlaps reserved panels")
    train, valid = (load(names, 100, geometry=True) for names in (training, panel))
    with ThreadPoolExecutor(2) as pool:
        for part, _ in zip(train+valid, pool.map(lambda p: prepare(p, 100), train+valid), strict=True):
            print("POCKET INPUTS", part["protein"], part["replica"], flush=True)
    for i, block in ((2151, "pocket"), (2152, "pocket_graph")):
        stage = f"ap15_preprocessing/T1I{i}"
        if not (OUT/stage/"selection.json").exists():
            explore(stage, (("xgb-rounds-420", 166, f"hb-origin-stacked-{block}", False, 8, 1.),),
                    i, train, valid)


if __name__ == "__main__":
    main()
