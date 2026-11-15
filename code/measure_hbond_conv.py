"""H-bond filter on the converted trajectory's own atoms (no re-decoration),
plus a CSR pair-list build with real byte counts."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from measure import EQUIL

HB = 3.5
d = Path("traj_go384_converted")
atoms = np.load(d / "atoms.npy").astype(np.float64)[EQUIL:]
box = json.loads((d / "manifest.json").read_text())["box"]
frames, na = atoms.shape[0], atoms.shape[1]
n = na // 4
types = np.tile([0, 1, 2, 3], n)
res_of = np.repeat(np.arange(n), 4)
n_idx, o_idx = np.where(types == 0)[0], np.where(types == 3)[0]
cross = res_of[n_idx][:, None] != res_of[o_idx][None, :]
diff = atoms[:, n_idx][:, :, None, :] - atoms[:, o_idx][:, None, :, :]
diff -= box * np.round(diff / box)
d_no = np.where(cross[None], np.linalg.norm(diff, axis=3), np.inf)
hb = d_no <= HB
print("H-bond on converted atoms:")
for lag in (5, 25, 100):
    formed = (~hb[:-lag]) & hb[lag:]
    for r in (5.0, 6.0):
        cand = d_no[:-lag] <= r
        fn = int((formed & ~cand).sum())
        print(f"  lag{lag:4d} R{r}: surv/atom {cand.sum(axis=(1,2)).mean()/na:.3f} "
              f"(per residue {cand.sum(axis=(1,2)).mean()/n:.2f})  fn {fn}/{int(formed.sum())} = {fn/max(1,int(formed.sum())):.4f}")

# CSR build: residue-level candidates at R=14/16 from converted Calpha,
# one frame and full-trajectory totals; atom-level N-O CSR at R=6.
ca = atoms[:, 1::4, :]
def csr_pairs(frame_pos, radius, box):
    dd = frame_pos[:, None, :] - frame_pos[None, :, :]
    dd -= box * np.round(dd / box)
    dist = np.linalg.norm(dd, axis=2)
    iu = np.triu_indices(len(frame_pos), k=2)
    mask = dist[iu] <= radius
    ii, jj = iu[0][mask], iu[1][mask]
    counts = np.bincount(ii, minlength=len(frame_pos))
    offsets = np.zeros(len(frame_pos) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return offsets.astype(np.int32), jj.astype(np.int32)
for r in (14.0, 16.0):
    off, idx = csr_pairs(ca[0], r, box)
    total_bytes = off.nbytes + idx.nbytes
    print(f"CSR residue pairs R{r}: {len(idx)} pairs, {total_bytes} bytes "
          f"({total_bytes/max(1,len(idx)):.2f} B/pair incl. offsets) -> 30M pairs = {30_000_000 * idx.dtype.itemsize / 1e6:.0f} MB indices")
off, idx = csr_pairs(atoms[0][n_idx], 6.0, box)  # placeholder shape only
# atom-level N-O CSR at R=6 for frame 0
sel = d_no[0] <= 6.0
ii, jj = np.where(sel)
counts = np.bincount(ii, minlength=n)
offsets = np.zeros(n + 1, dtype=np.int32); np.cumsum(counts, out=offsets[1:])
idx32 = jj.astype(np.int32)
print(f"CSR N-O pairs R6: {len(idx32)} pairs, {offsets.nbytes + idx32.nbytes} bytes total")
