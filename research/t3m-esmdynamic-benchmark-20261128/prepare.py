"""Extract observed starting structures and matched labels without fitting either model."""
import argparse
import json
from pathlib import Path

import MDAnalysis as mda
from MDAnalysis.lib.distances import calc_bonds, distance_array
import numpy as np
from Bio.SeqUtils import seq1

TIMES = np.array([1, 5, 10, 30, 50, 90, 100, 200, 300, 400, 490])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("topology", type=Path)
    cli.add_argument("trajectory", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--times", nargs="+", type=int, default=TIMES.tolist())
    args = cli.parse_args()
    horizons = np.asarray(args.times)
    if horizons[0] < 1 or np.any(np.diff(horizons) <= 0):
        raise ValueError("Times must be positive and increasing")
    u = mda.Universe(str(args.topology), str(args.trajectory))
    times = np.array([frame.time for frame in u.trajectory], dtype=float)
    if np.any(np.diff(times) <= 0):
        raise ValueError("Nonmonotone trajectory timestamps")
    ca = u.select_atoms("protein and name CA")
    protein = u.select_atoms("byres (protein and name CA)")
    if not len(ca) or len(ca) != len(protein.residues) or not np.array_equal(ca.resindices, protein.residues.resindices):
        raise ValueError("Expected one ordered CA per protein residue")
    sequence = "".join(seq1(n, custom_map={"HSD":"H","HSE":"H","HSP":"H"}) for n in ca.resnames)
    if "X" in sequence:
        raise ValueError("Unknown residue")
    heavy = protein.select_atoms("not name H* and not name 1H* and not name 2H* and not name 3H*")
    res_index = np.searchsorted(ca.resindices, heavy.resindices)
    ij = np.triu_indices(len(ca), k=2)
    pair_ids = res_index[:,None]*len(ca) + res_index[None,:]
    origin = times[0]+1000
    targets = origin + 1000*np.r_[0,horizons]
    chosen = np.searchsorted(times, targets)
    chosen = np.minimum(chosen, len(times)-1)
    previous = np.maximum(chosen-1,0)
    chosen = np.where(np.abs(times[previous]-targets) < np.abs(times[chosen]-targets), previous, chosen)
    if np.any(np.abs(times[chosen]-targets)>51):
        raise ValueError(f"Unavailable exact timeframe: {times[chosen]-targets}")
    args.out.mkdir(parents=True, exist_ok=True)
    u.trajectory[chosen[0]]
    structure = u.select_atoms('byres (protein and name CA) or resname ACE NME NMA')
    with mda.Writer(str(args.out/"origin.pdb"), len(structure), reindex=True) as writer:
        writer.write(structure)
    ca_labels, heavy_labels = [], []
    for k in chosen:
        ts=u.trajectory[k]
        ca_labels.append(calc_bonds(ca.positions[ij[0]], ca.positions[ij[1]], box=ts.dimensions))
        d = np.full(len(ca)**2, np.inf)
        np.minimum.at(d, pair_ids.ravel(), distance_array(heavy.positions, heavy.positions, box=ts.dimensions).ravel())
        heavy_labels.append(d.reshape(len(ca),len(ca))[ij])
    md = np.stack([calc_bonds(ca.positions[ij[0]],ca.positions[ij[1]],box=ts.dimensions)
                   for ts in u.trajectory[chosen[0]:chosen[-1]+1]])
    window_90 = np.searchsorted(times[chosen[0]:chosen[-1]+1], origin+90_000.0, side="right")
    dense_90 = md[:window_90]
    np.savez_compressed(args.out/"truth.npz",
                        dynamic_90=(dense_90.min(0)<7.5)&(dense_90.max(0)>8.5),
                        occupancy_90=(dense_90<8).mean(0), pairs=np.column_stack(ij), times_ns=horizons,
                        ca_distance=np.stack(ca_labels,axis=1), heavy_distance=np.stack(heavy_labels,axis=1),
                        dynamic=(md.min(0)<7.5)&(md.max(0)>8.5), occupancy=(md<8).mean(0))
    (args.out/"source.json").write_text(json.dumps({"sequence":sequence,"topology":args.topology.name,
        "trajectory":args.trajectory.name,"origin_after_first_frame_ns":1,"actual_ps":times[chosen].tolist(),
        "frames_for_native_metrics":len(md)},indent=2)+"\n")
    (args.out/"sequence.fasta").write_text(f">{args.out.name}\n{sequence}\n")


if __name__ == "__main__":
    main()
