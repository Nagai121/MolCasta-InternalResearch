"""Read the converted trajectory back through MiniTopol's Registry and
save it in the measurement layout; report roundtrip error vs the source."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
from minitopol import Workspace
from minitopol.registry import Registry

reg = Registry(Workspace(Path("go-ws/storage")))
tid = reg.workspace.list_trajectories()[0][0]
blocks = list(reg.blocks(tid))
pos = np.concatenate([b.positions for b in blocks], axis=0).astype(np.float64)
box = float(np.asarray(blocks[0].box).reshape(-1)[0])
orig = np.load("go_decorated.npy").astype(np.float64)
assert pos.shape == orig.shape, (pos.shape, orig.shape)
d = pos - orig
d -= box * np.round(d / box)
err = np.linalg.norm(d, axis=2)
print(f"roundtrip: frames {pos.shape[0]}, atoms {pos.shape[1]}, box {box:.3f}")
print(f"position error vs source: mean {err.mean():.4f} A, p99 {np.quantile(err, 0.99):.4f} A, max {err.max():.4f} A")
out = Path("traj_go384_converted"); out.mkdir(exist_ok=True)
np.save(out / "atoms.npy", pos.astype(np.float32))
np.save(out / "ca.npy", pos[:, 1::4, :].astype(np.float32))
man = {"n_residues": pos.shape[1] // 4, "box": box, "frames": int(pos.shape[0]),
       "disp_by_lag_frames": json.loads(Path("traj_go384_s1/manifest.json").read_text())["disp_by_lag_frames"]}
(out / "manifest.json").write_text(json.dumps(man, indent=1))
print("saved traj_go384_converted/")
