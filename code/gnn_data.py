"""Dataset for the coordinate-input GNN experiment.

Task (identical to the v1/v2 backbone H-bond study): among ROD
survivors (backbone N donor, non-PRO, |i-j| >= 2, d_NO(t) <= 6 A)
not H-bonded at t (d_NO > 3.5 A), predict d_NO(t+10) <= 3.5 A.
Origins: stride 5 from frame 20. For every origin we store the
residue graph at t (edges: C-alpha <= 12 A; features: RBF of
CA-CA / N-O / O-N distances) and the candidate pairs with their
raw pair geometry, so a GNN can learn residue context from
coordinates instead of hand-crafted features.

Correctness anchor: candidate counts and label sums per replica
must equal the v1 caches (samples_real_{tid}_lag10.npz).
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from features_real import load_replica, pair_dist, HB, REACH
from minitopol import Workspace
from minitopol.registry import Registry

AA = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
      "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
AA_IDX = {a: i for i, a in enumerate(AA)}
LAG = 10
CENT_CA = np.linspace(2.0, 12.0, 12)
CENT_NO = np.linspace(2.0, 8.0, 6)

def rbf(d, centers, width=1.0):
    return np.exp(-((d[..., None] - centers) ** 2) / (2 * width ** 2)).astype(np.float32)

def build_gnn(tid):
    cache = Path(f"gnn_{tid}.npz")
    if cache.exists():
        return np.load(cache)
    pos, idx, is_pro, box, n = load_replica(tid)
    top = Registry(Workspace(Path("atlas-ws/storage"))).atoms(tid).to_pydict()
    res_idx = np.asarray(top["residue_index"]); res_names = top["residue_name"]; names = top["name"]
    keep_names = []
    for r in sorted(set(res_idx.tolist())):
        sel = np.where(res_idx == r)[0]
        m = {names[i]: i for i in sel}
        if all(m.get(k) is not None for k in ("N", "CA", "C", "O")):
            keep_names.append(res_names[sel[0]])
    aa = np.array([AA_IDX.get(x, 20) for x in keep_names], dtype=np.int64)
    frames = pos.shape[0]
    seq = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    cross = (seq >= 2) & (~is_pro[:, None])
    E_I, E_A, C_P, PG, Y = [], [], [], [], []
    e_ptr, c_ptr = [0], [0]
    for t in range(20, frames - LAG, 5):
        N = pos[t, idx["N"]]; CA = pos[t, idx["CA"]]; O = pos[t, idx["O"]]
        d_caca = pair_dist(CA, CA, box)
        d_no = pair_dist(N, O, box)
        d_on = pair_dist(O, N, box)
        ei, ej = np.where((d_caca <= 12.0) & (seq >= 1))
        E_I.append(np.stack([ei, ej]).astype(np.int32))
        E_A.append(np.concatenate([rbf(d_caca[ei, ej], CENT_CA), rbf(d_no[ei, ej], CENT_NO),
                                   rbf(d_on[ei, ej], CENT_NO)], axis=1))
        cand = cross & (d_no <= REACH) & (d_no > HB)
        ii, jj = np.where(cand)
        d_f = pair_dist(pos[t + LAG, idx["N"]], pos[t + LAG, idx["O"]], box)
        C_P.append(np.stack([ii, jj]).astype(np.int32))
        PG.append(np.stack([d_no[ii, jj], d_caca[ii, jj],
                            np.log(seq[ii, jj].astype(np.float64))], axis=1).astype(np.float32))
        Y.append((d_f[ii, jj] <= HB).astype(np.int64))
        e_ptr.append(e_ptr[-1] + len(ei))
        c_ptr.append(c_ptr[-1] + len(ii))
    out = {"aa": aa, "n_res": np.int64(n),
           "edge_index": np.concatenate(E_I, axis=1), "edge_attr": np.concatenate(E_A, axis=0),
           "edge_ptr": np.array(e_ptr), "cand": np.concatenate(C_P, axis=1),
           "pair_geom": np.concatenate(PG, axis=0), "y": np.concatenate(Y),
           "cand_ptr": np.array(c_ptr)}
    np.savez_compressed(cache, **out)
    return np.load(cache)

if __name__ == "__main__":
    tid = "atlas-2qt4_A-analysis-R1"
    z = build_gnn(tid)
    v1 = np.load(f"samples_real_{tid}_lag{LAG}.npz")
    print("gnn candidates:", len(z["y"]), " v1 samples:", len(v1["y"]))
    print("gnn positives:", int(z["y"].sum()), " v1 positives:", int(v1["y"].sum()))
    print("frames:", len(z["edge_ptr"]) - 1, "edges/frame ~", int(np.diff(z["edge_ptr"]).mean()),
          "cand/frame ~", int(np.diff(z["cand_ptr"]).mean()))
