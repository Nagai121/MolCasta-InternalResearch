"""Replay frozen 2007 from origin coordinates with no evaluation-label access."""
import json
import sys

import numpy as np

from train_t3i0001 import HERE, M01, PRIOR

sys.path.insert(0, str(M01))
from score_t1i2007_e05 import InMemoryRegistry, load_frame10_for_tseries, patch_tseries

CACHE = HERE / "target_30pct" / "origin_2007_cache"


def score(proteins):
    info = {p: load_frame10_for_tseries(p) for p in proteins}
    registries = {p: InMemoryRegistry(data) for p, data in info.items()}
    for p in proteins:
        (CACHE / p / "trajectories" / f"atlas-{p}-analysis-R1").mkdir(parents=True, exist_ok=True)
    patch_tseries(registries, info, CACHE)

    from tseries.data import cell, frame, inputs, topology
    from tseries.hb_ap_replay import replay
    from tseries.hb_local_geometry import add_geometry
    from tseries.hb_preprocessing_mechanics import prepare
    from tseries.models import load_cpu

    config, classifier = load_cpu("T1I14", PRIOR / "runs/confirmation")
    recipe = json.loads((PRIOR / "runs/hb_single_structure/selections/T1I2007/ap_recipe.json").read_bytes())
    parts, raw_pairs = [], []
    for protein in proteins:
        data = info[protein]
        atoms = data["atoms_dict"]
        pairs, x, _, _ = frame(data["pos"], cell(data["box"]), topology(atoms), 6.0)
        old = classifier(inputs(pairs, x, config["width"], config["representation"]))
        part = {
            "pair": pairs, "base": x, "y": np.zeros(len(pairs), dtype=np.uint8), "old": old,
            "origin": np.full(len(pairs), 10, dtype=np.int32), "ends": np.array([len(pairs)]),
            "protein": protein, "replica": 1,
        }
        add_geometry(part, 100)
        prepare(part, 100)
        parts.append(part)
        raw_pairs.append(atoms["source_atom"][pairs[:, :2].astype(np.intp)])
    _, latest = replay(parts, recipe)
    return {p: (pairs, values) for p, pairs, values in zip(proteins, raw_pairs, latest, strict=True)}


def demo():
    protein = "6d7y_A"
    pairs, values = score([protein])[protein]
    with np.load(HERE / "T3I0001_rich/data/test" / f"{protein}.npz") as pack:
        target = pack["pairs"]
    lookup = {tuple(pair): value for pair, value in zip(pairs, values, strict=True)}
    aligned = np.array([lookup[tuple(pair)] for pair in target])
    with np.load(M01 / "runs_t1i2007_e05/t1i2007_e05_preds.npz") as archive:
        expected = archive[f"{protein}_p2007"]
    np.testing.assert_allclose(aligned, expected, atol=1e-6)
    print("Coordinate-only 2007 replay matches", len(expected), "stored predictions.")


if __name__ == "__main__":
    demo()
