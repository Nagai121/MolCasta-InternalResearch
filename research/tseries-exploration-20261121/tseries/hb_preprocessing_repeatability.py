"""Diagnose 1 ns label variability from the common ATLAS replica origin."""
from collections import Counter

import numpy as np
from sklearn.metrics import average_precision_score

from .data import REPLICAS, cell, frame, registry, topology, trajectory
from .features import _mic
from .hb_explicit_hydrogen import open_explicit
from .hb_single_structure import OUT, ROOT
from .hb_validation10 import panel10
from .search_events import dump


def main():
    panel = panel10()
    groups = []
    rows = []
    skipped = {}
    for protein in panel:
        reg = registry(ROOT, protein)
        ids = [trajectory(protein, replica) for replica in REPLICAS]
        raw = [next(reg.blocks(tid, start=0, stop=11, chunk_frames=11)) for tid in ids]
        same = all(np.array_equal(x.positions[0], raw[0].positions[0]) and
                   np.array_equal(x.box[0], raw[0].box[0]) for x in raw)
        atoms = [reg.atoms(tid).to_pydict() for tid in ids]
        keys = ("name", "residue_index", "residue_name", "element")
        same_order = all(all(table[key] == atoms[0][key] for key in keys) for table in atoms[1:])
        if not same or not same_order:
            skipped[protein] = "heavy-atom positions, periodic cell or atom order differ"
            continue
        pair, _, _, _ = frame(raw[0].positions[0], cell(raw[0].box[0]), topology(atoms[0]), 8.)
        pair = pair[pair[:, 2] <= 6.]
        geometry = []
        for replica, block in zip(REPLICAS, raw, strict=True):
            with open_explicit(reg, protein, replica) as reader:
                geometry.append(reader(0, block, pair))
        if not all(np.array_equal(x, geometry[0]) for x in geometry[1:]):
            skipped[protein] = "hydrogen geometry differs"
            continue
        a, b = pair[:, :2].astype(np.intp).T
        labels = []
        for block in raw:
            if abs(float(block.time[10]-block.time[0])-1000.) > .01:
                raise ValueError("Expected 1 ns reference time")
            delta = _mic(block.positions[10, b]-block.positions[10, a], cell(block.box[10]))
            labels.append(np.linalg.norm(delta, axis=1) <= 3.5)
        y = np.vstack(labels).astype(np.int8)
        counts = Counter(map(int, y.sum(axis=0)))
        rows.append(dict(protein=protein, candidates=y.shape[1], positives=int(y.sum()),
                         triple_counts=[counts[k] for k in range(4)]))
        groups.append(y)
    if not groups:
        raise ValueError("No common exact-origin replicas to audit")
    y = np.column_stack(groups)
    triple = y.sum(axis=0)
    # Label-derived references used only to diagnose stochastic disagreement.
    independent_seed_score = (triple-y)/2.
    empirical_shared_origin = np.broadcast_to(triple/3., y.shape)
    report = dict(panel=panel, verified_proteins=len(rows), same_origin_rows=y.size, skipped=skipped,
                  positive_rows=int(y.sum()), discordant_candidates=int(np.sum((triple > 0) & (triple < 3))),
                  positive_candidates=int(np.sum(triple > 0)), other_two_seed_ap=float(
                      average_precision_score(y.ravel(), independent_seed_score.ravel())),
                  empirical_label_oracle_ap=float(
                      average_precision_score(y.ravel(), empirical_shared_origin.ravel())), per_protein=rows)
    dump(OUT/"ap15_preprocessing/repeatability.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
