"""Blend the static backbone selector with frozen 2007 using separate PDBs."""
import argparse
import json

import MDAnalysis as mda
import numpy as np
from scipy.special import expit, logit

from run_1_to_30ns import evaluate
from train_t3i0001 import roster, trajectory_paths
from train_target_anchored import frozen_score
from train_target_backbone_static import DEST, features, residue_index_table
from train_target_boosted import OUT, CENTERS, curve, joint_with_marginals
from train_target_dense_blend import load_heads
from train_target_rich_physics import read, RICH, EXPERIMENT


def inputs(proteins, include_packing=False, include_network=False):
    data = read(proteins)
    base = data[0][:, np.r_[0:20, 45:315]]
    aux = []
    for protein in proteins:
        path = RICH / "data/test" / f"{protein}.npz"
        if not path.exists():
            path = EXPERIMENT / "data/test" / f"{protein}.npz"
        with np.load(path) as z:
            pairs = z["pairs"]
            np.testing.assert_array_equal(z["x"], base[data[2] == protein])
        pdb, xtc = trajectory_paths(protein)
        stream = mda.Universe(str(pdb), str(xtc))
        descriptor = features(stream, 10, *residue_index_table(stream), pairs)
        if include_packing or include_network:
            from train_target_local_packing import packing
            descriptor = np.column_stack((descriptor, packing(
                stream, 10, pairs, stream.atoms.elements, stream.atoms.resindices
            )))
        if include_network:
            from train_target_contact_network import descriptors
            descriptor = np.column_stack((descriptor, descriptors(
                stream, 10, residue_index_table(stream)[0], pairs
            )))
        aux.append(descriptor)
    return np.column_stack((base, np.concatenate(aux))), *data[1:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--packing", action="store_true")
    parser.add_argument("--network", action="store_true")
    args = parser.parse_args()
    if args.network:
        output, filename = OUT / "contact_network", "network_full8.json"
    elif args.packing:
        output, filename = OUT / "local_packing", "packing_all8.json"
    else:
        output, filename = DEST, "backbone_full8.json"
    split = roster()
    prior = {p.split("_")[0] for names in split.values() for p in names}
    discovery = json.loads((OUT / "physical_results.json").read_text())["split"]["validation"]
    blend_panel = [p for p in discovery if p.split("_")[0] not in prior]
    import xgboost as xgb
    model = xgb.Booster()
    model.load_model(OUT / filename)
    model.set_param({"device": "cpu"})
    val, test = (inputs(names, args.packing, args.network) for names in (blend_panel, split["test"]))
    v_base, t_base = [logit(frozen_score(data[2]).clip(1e-6, 1-1e-6))[:, None] for data in (val, test)]
    v_scratch, t_scratch = [model.inplace_predict(data[0], predict_type="margin")[:, None] for data in (val, test)]
    choices = {}
    for weight in (0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 1):
        p = np.broadcast_to(expit((1-weight)*v_base+weight*v_scratch), val[1].shape)
        choices[weight] = evaluate(val[1], p, val[2])["mean"]
    chosen = max(choices, key=lambda w: choices[w]["auprc"])
    p = np.broadcast_to(expit((1-chosen)*t_base+chosen*t_scratch), test[1].shape)
    rel = load_heads("dense_static_relation", len(CENTERS))
    both = curve(np.column_stack([m.inplace_predict(test[0][:, :290]) for m in rel]), np.arange(1, 30))
    j = joint_with_marginals(p, both)
    np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
    np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
    report = {"blend_pdb": blend_panel, "selected_weight": chosen, "validation": choices,
              "test": evaluate(test[1], p, test[2], j)}
    (output / "blend_results.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(output / "blend_predictions.npz", p_formed=p, p_states=j, groups=test[2])
    print(chosen, choices[chosen], report["test"]["mean"], flush=True)


if __name__ == "__main__":
    main()
