"""Extract alternate contact routes and effective resistance around a candidate."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from .data import HISTORICAL, TEST, TRAIN, cell, registry, topology, trajectory
from .features import _mic
from .hb_preprocessing_mechanics import prepare as prepare_mechanics
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load
from .hb_validation10 import panel10
from .search_events import EXTRA_TRAINING


def features(position, box, pair, atoms):
    maps, _, context, _ = topology(atoms)
    ca_idx = np.asarray([r["CA"] for r in maps])
    xyz = position[ca_idx]
    n = len(xyz)
    delta = _mic(xyz[:, None] - xyz[None, :], box)
    d = np.linalg.norm(delta, axis=-1)
    chain = np.abs(np.arange(n)[:, None]-np.arange(n)[None, :])
    a, b = pair[:, :2].astype(np.intp).T
    i, j = context[1][a], context[1][b]
    if np.any((i < 0) | (j < 0)):
        raise ValueError("ROD endpoints lack a residue map")
    result = []
    for cutoff in (7.5, 10.):
        contact = (d < cutoff) & (d > 0.)
        weight = np.where(contact, np.exp(-(d/6.5)**2), 0.)
        weight[(chain == 1) & (d < 4.5)] += 1.
        cut = weight.astype(bool)
        shared = weight @ weight
        routes = np.where(cut, 1./np.maximum(weight, .05), 0.)
        path = shortest_path(csr_matrix(routes), directed=False, method="D")
        near = np.minimum(path[i, j], 50.)
        degree = weight.sum(axis=1)
        laplace = np.diag(degree+.05)-weight
        inverse = cho_solve(cho_factor(laplace), np.eye(n))
        resist = inverse[i, i]+inverse[j, j]-2.*inverse[i, j]
        # The rank-one removal identity estimates the resistance of alternate routes.
        bypass = np.minimum(resist/np.maximum(1.-weight[i, j]*resist, .015), 40.)
        reach = (weight / np.maximum(degree[:, None], 1e-6))
        first = reach@reach
        third = first@reach
        result.extend((degree[i], degree[j], shared[i, j], near, resist, bypass,
                       first[i, j], first[j, i], third[i, j], third[j, i],
                       inverse[i, i], inverse[j, j]))
    return np.column_stack(result).astype(np.float32)


def prepare(part, stride):
    prepare_mechanics(part, stride)
    reg = registry(ROOT, part["protein"])
    tid = trajectory(part["protein"], part["replica"])
    folder = ROOT / part["protein"] / "trajectories" / tid / "hb-topological-routes"
    folder.mkdir(exist_ok=True)
    stamp = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    path = folder / f"{stride}-{stamp}.npz"
    values = None
    if path.is_file():
        with np.load(path) as cache:
            if np.array_equal(cache["pair"], part["pair"]) and np.array_equal(cache["origin"], part["origin"]):
                values = cache["values"]
    if values is None:
        atoms = reg.atoms(tid).to_pydict()
        rows = []
        for start, end in zip(np.r_[0, part["ends"][:-1]], part["ends"]):
            if start == end:
                continue
            origin = int(part["origin"][start])
            snapshot = next(reg.blocks(tid, start=origin, stop=origin+1))
            rows.append(features(snapshot.positions[0], cell(snapshot.box[0]), part["pair"][start:end], atoms))
        values = np.concatenate(rows)
        with NamedTemporaryFile(dir=folder, delete=False) as temp:
            np.savez(temp, pair=part["pair"], origin=part["origin"], values=values)
        Path(temp.name).replace(path)
    part["topological_routes"] = np.column_stack((values, part["explicit_context"]))
    part["topology_compliance"] = np.column_stack((values, part["compliance_union"]))


def main():
    training = TRAIN + ADDITIONAL_TRAINING + EXTRA_TRAINING
    for source in ("diverse_training_panel", "volume_training_panel"):
        training += tuple(json.loads((OUT/f"{source}.json").read_bytes())["proteins"])
    panel = panel10()
    if len(set(training)) != len(training) or set(training) & set(panel+TEST+HISTORICAL):
        raise ValueError("Training overlaps reserved panels")
    train, valid = (load(group, 100, geometry=True) for group in (training, panel))
    with ThreadPoolExecutor(3) as pool:
        for part, _ in zip(train+valid, pool.map(lambda p: prepare(p, 100), train+valid), strict=True):
            print("TOPOLOGICAL INPUTS", part["protein"], part["replica"], flush=True)
    for name, block in ((2251, "topological_routes"), (2252, "topology_compliance")):
        stage = f"ap15_preprocessing/T1I{name}"
        if not (OUT/stage/"selection.json").exists():
            explore(stage, (("xgb-rounds-420", 166, f"hb-origin-stacked-{block}", False, 8, 1.),),
                    name, train, valid)


if __name__ == "__main__":
    main()
