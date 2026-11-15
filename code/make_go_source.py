"""Decorate the Go-model Calpha trajectory (N=384) to backbone heavy atoms
(N, CA, C, O per ALA residue), wrap into the box, and write GRO + XTC as
MiniTopol convert input."""
import json, sys, warnings
from pathlib import Path
import numpy as np
import MDAnalysis as mda
sys.path.insert(0, ".")
from measure_hbond import decorate

src = Path("traj_go384_s1")
traj = np.load(src / "ca.npy").astype(np.float64)
box = json.loads((src / "manifest.json").read_text())["box"]
frames, n = traj.shape[0], traj.shape[1]
atoms_n = 4 * n
dec = np.stack([decorate(traj[t], box)[0] for t in range(frames)])
dec = np.mod(dec, box).astype(np.float32)
resindex = np.repeat(np.arange(n), 4)
u = mda.Universe.empty(atoms_n, n_residues=n, atom_resindex=resindex, trajectory=True)
u.add_TopologyAttr("names", [["N", "CA", "C", "O"][i % 4] for i in range(atoms_n)])
u.add_TopologyAttr("resnames", ["ALA"] * n)
u.add_TopologyAttr("resids", list(range(1, n + 1)))
u.dimensions = [box, box, box, 90, 90, 90]
u.atoms.positions = dec[0]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    u.atoms.write("go.gro")
with mda.Writer("go.xtc", n_atoms=atoms_n, precision=4) as w:
    for f in range(frames):
        u.atoms.positions = dec[f]
        u.trajectory.ts.time = f * 100.0
        w.write(u.atoms)
np.save("go_decorated.npy", dec)
print("wrote go.gro / go.xtc:", frames, "frames,", atoms_n, "atoms, box", round(box, 2))
