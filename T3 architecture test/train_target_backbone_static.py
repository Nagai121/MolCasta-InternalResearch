"""Static backbone geometry for a paired T3 feature ablation."""
import json
from concurrent.futures import ThreadPoolExecutor

import MDAnalysis as mda
from MDAnalysis.lib.distances import calc_dihedrals, minimize_vectors
import numpy as np
import torch

from run_1_to_30ns import evaluate
from train_t3i0001 import roster, trajectory_paths
from train_target_boosted import CENTERS, OUT, curve, fit, joint_with_marginals
from train_target_dense_blend import load_heads
from train_target_dense_static import ORIGINS
from train_target_graph_static import load_groups

DEST = OUT / "backbone_static"
AA = tuple("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())


def residue_index_table(universe):
    maps = [{atom.name: atom.index for atom in residue.atoms} for residue in universe.residues]
    ids = np.array([[m.get(name, -1) for name in ("N", "CA", "C", "O")] for m in maps])
    residues = np.array([r.resname for r in universe.residues])
    return ids, residues


def reduce(vectors, box):
    vectors = np.ascontiguousarray(vectors, dtype=float)
    return minimize_vectors(vectors, box) if box is not None and box[0] > 1 else vectors


def features(universe, origin, indices, residues, pairs):
    timestep = universe.trajectory[origin]
    position = timestep.positions
    box = timestep.dimensions
    n, ca, c, o = indices.T
    r = np.arange(len(n))
    valid_res = (indices >= 0).all(axis=1)

    def distance(a, b):
        return np.linalg.norm(reduce(position[np.maximum(a, 0)] - position[np.maximum(b, 0)], box), axis=1)

    def shifted(offset):
        j = np.clip(r + offset, 0, len(r)-1)
        valid = valid_res & valid_res[j] & (j == r + offset)
        # Neighboring residue indices must represent a bonded peptide chain.
        for step in range(min(0, offset), max(0, offset)):
            a = np.clip(r + step, 0, len(r)-1)
            b = np.clip(r + step + 1, 0, len(r)-1)
            valid &= (c[a] >= 0) & (n[b] >= 0) & (distance(c[a], n[b]) < 1.9)
        return j, valid

    prior, prev_valid = shifted(-1)
    after, next_valid = shifted(1)
    backbone = []
    for atoms, mask in (([c[prior], n, ca, c], prev_valid),
                        ([n, ca, c, n[after]], next_valid),
                        ([ca[prior], c[prior], n, ca], prev_valid)):
        xyz = [position[np.maximum(atom, 0)] for atom in atoms]
        angle = calc_dihedrals(*xyz, box=box)
        supported = mask & np.isfinite(angle)
        backbone.extend((np.where(supported, np.sin(angle), 0),
                         np.where(supported, np.cos(angle), 0), supported))
    for gap in (-5,-4,-3,-2,-1,1,2,3,4,5):
        j, valid = shifted(gap)
        backbone.extend((
            np.where(valid, distance(ca, ca[j]), 0),
            np.where(valid, distance(o, n[j]), 0),
            np.where(valid, distance(n, o[j]), 0),
        ))
    for gap in (-2,-1,0,1,2):
        j, valid = shifted(gap)
        sequence = (residues[j, None] == np.asarray(AA)) & valid[:, None]
        backbone.extend(sequence.T)
    matrix = np.column_stack(backbone)
    ra, rb = universe.atoms.resindices[pairs].T
    a, b = pairs.T
    dab = reduce(position[b] - position[a], box)
    axis = dab / np.linalg.norm(dab, axis=1, keepdims=True).clip(1e-8)
    frames = []
    for index in (ra, rb):
        for origin_atoms, target_atoms in ((ca, n), (ca, c), (c, o)):
            d = reduce(position[np.maximum(target_atoms[index], 0)]
                       - position[np.maximum(origin_atoms[index], 0)], box)
            d /= np.linalg.norm(d, axis=1, keepdims=True).clip(1e-8)
            frames.append(np.where(valid_res[index, None], d, 0))
    coupling = [(axis * x).sum(axis=1) for x in frames]
    coupling += [(left * right).sum(axis=1) for left in frames[:3] for right in frames[3:]]
    extra = np.column_stack((matrix[ra], matrix[rb], *coupling)).astype(np.float32)
    assert np.isfinite(extra).all()
    return extra


def cache_group(group, proteins):
    snapshots = load_groups(group, proteins)
    records = {p: [row for row in snapshots if row[3] == p] for p in proteins}
    origins = ORIGINS if group == "train" else ((10, 300) if group == "val" else (10,))

    def one(protein):
        path = DEST / f"{protein}_{group}.npz"
        rows = records[protein]
        if path.exists():
            with np.load(path) as z:
                aux = z["x"]
        else:
            pdb, xtc = trajectory_paths(protein)
            universe = mda.Universe(str(pdb), str(xtc))
            indices, residues = residue_index_table(universe)
            aux = np.concatenate([
                features(universe, frame, indices, residues, row[2])
                for frame, row in zip(origins, rows, strict=True)
            ])
            np.savez_compressed(path, x=aux)
        x = np.concatenate([r[0] for r in rows])
        y = np.concatenate([r[1] for r in rows])
        assert len(x) == len(y) == len(aux)
        return np.column_stack((x, aux)), y, np.repeat(protein, len(y))

    with ThreadPoolExecutor(max_workers=4) as pool:
        return tuple(np.concatenate(parts) for parts in zip(*pool.map(one, proteins)))


def main():
    DEST.mkdir(exist_ok=True)
    split = roster()
    train, val, test = (cache_group(s, split[s]) for s in ("train", "val", "test"))
    print("shape", train[0].shape, val[0].shape, test[0].shape, flush=True)
    baseline = load_heads("dense_static_pooled7", 1)[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    configs = (("public_plus_backbone", np.r_[0:20, 290:train[0].shape[1]], 5),
               ("full6", slice(None), 6), ("full8", slice(None), 8))
    trials = {"dense": evaluate(val[1], broadcast(baseline.inplace_predict(val[0][:, :290])), val[2])["mean"]}
    models = {}
    for name, columns, depth in configs:
        model = fit(train[0][:, columns], train[1].mean(axis=1), depth, device, f"backbone_{name}")
        model.set_param({"device": "cpu"})
        models[name] = (model, columns)
        trials[name] = evaluate(val[1], broadcast(model.inplace_predict(val[0][:, columns])), val[2])["mean"]
        print(name, trials[name], flush=True)
    chosen = max(trials, key=lambda k: trials[k]["auprc"])
    model, columns = models.get(chosen, (baseline, slice(0, 290)))
    p = broadcast(model.inplace_predict(test[0][:, columns]))
    rel = load_heads("dense_static_relation", len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(test[0][:, :290]) for m in rel]), np.arange(1, 30))
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    result = {"selected": chosen, "validation": trials, "test": evaluate(test[1], p, test[2], j)}
    (DEST / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(DEST / "predictions.npz", p_formed=p, p_states=j, groups=test[2])
    print(chosen, result["test"]["mean"], flush=True)


def broadcast(p):
    return np.broadcast_to(p[:, None], (len(p), 30))


if __name__ == "__main__":
    main()
