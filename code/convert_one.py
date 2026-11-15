"""Decorate one Go trajectory, convert it with MiniTopol, read it back,
and store atoms.npy + manifest in <traj>_conv/. Usage: convert_one.py traj_go128_s1"""
import json, sys, warnings
from pathlib import Path
import numpy as np
import MDAnalysis as mda
sys.path.insert(0, ".")
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
from measure_hbond import decorate

name = sys.argv[1]
src = Path(name)
out = Path(name + "_conv")
if (out / "atoms.npy").exists():
    print("skip", name); raise SystemExit
traj = np.load(src / "ca.npy").astype(np.float64)
box = json.loads((src / "manifest.json").read_text())["box"]
frames, n = traj.shape[0], traj.shape[1]
dec = np.stack([decorate(traj[t], box)[0] for t in range(frames)])
dec = np.mod(dec, box).astype(np.float32)
work = Path("conv_work") / name
work.mkdir(parents=True, exist_ok=True)
resindex = np.repeat(np.arange(n), 4)
u = mda.Universe.empty(4 * n, n_residues=n, atom_resindex=resindex, trajectory=True)
u.add_TopologyAttr("names", [["N", "CA", "C", "O"][i % 4] for i in range(4 * n)])
u.add_TopologyAttr("resnames", ["ALA"] * n)
u.add_TopologyAttr("resids", list(range(1, n + 1)))
u.dimensions = [box, box, box, 90, 90, 90]
u.atoms.positions = dec[0]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    u.atoms.write(str(work / "in.gro"))
with mda.Writer(str(work / "in.xtc"), n_atoms=4 * n, precision=4) as w:
    for f in range(frames):
        u.atoms.positions = dec[f]
        u.trajectory.ts.time = f * 100.0
        w.write(u.atoms)
from minitopol import Workspace, convert
from minitopol.registry import Registry
ws = Workspace(work / "storage")
tid = convert(ws, work / "in.gro", work / "in.xtc", solvent_resnames=["SOL"], chunk_frames=64)
reg = Registry(Workspace(work / "storage"))
blocks = list(reg.blocks(tid))
pos = np.concatenate([b.positions for b in blocks], axis=0).astype(np.float32)
out.mkdir(exist_ok=True)
np.save(out / "atoms.npy", pos)
man = {"n_residues": n, "box": box, "frames": int(pos.shape[0]), "tid": tid, "source": name}
(out / "manifest.json").write_text(json.dumps(man, indent=1))
print("converted", name, pos.shape)
