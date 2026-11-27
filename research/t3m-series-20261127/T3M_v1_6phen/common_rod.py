"""MolCasta M01 — Shared ROD enumeration, 3D heavy-atom graph builder, and 0-100 ns target extractor.

100% compatible with KineScope E05 candidate definitions across all 6 phenomena x 6 horizons:
  - hb_form : donor-acceptor heavy atoms (diff res), 3.5 < d(f10) <= 6.0 A  -> d(f10+h) <= 3.5 A
  - hb_diss : donor-acceptor heavy atoms (diff res), d(f10) <= 3.5 A        -> d(f10+h) >  3.5 A
  - ct_form : residue pairs |i-j| >= 2, CA <= 12.0 & heavy_min > 4.5 A      -> heavy_min <= 4.5 A
  - ct_diss : residue pairs |i-j| >= 2, heavy_min <= 4.5 A                  -> heavy_min >  4.5 A
  - sb_form : charged sidechain pairs |i-j| >= 2, 4.0 < d <= 10.0 A         -> d <= 4.0 A
  - sb_diss : charged sidechain pairs |i-j| >= 2, d <= 4.0 A                -> d >  4.0 A

Additionally extracts:
  - Full-atom 3D coordinates + atom/residue/element/charge/role metadata at origin frame 10
  - Noise-free continuous 0-100 ns equilibrium targets per ROD pair:
      [d_mean_all - d0, d_mean_long - d0, occ_all, d_std_all, d_mean_1ns - d0]
  - Compact PDB text of frame 10 heavy atoms so Stage 1 MD (or future modified MD engines)
    can run directly from the .npz cache without ever needing the raw ATLAS .xtc again.
"""
from __future__ import annotations

import tempfile
import warnings
from pathlib import Path
import MDAnalysis as mda
from MDAnalysis.lib.mdamath import triclinic_vectors
import numpy as np
from scipy.spatial import cKDTree

MODES = ("hb_form", "hb_diss", "ct_form", "ct_diss", "sb_form", "sb_diss")
HORIZONS = (10, 50, 100, 300, 500, 900)  # +1, +5, +10, +30, +50, +90 ns (100 ps/frame)
HORIZON_NS = (1, 5, 10, 30, 50, 90)
THRESH = {
    "hb_form": 3.5, "hb_diss": 3.5,
    "ct_form": 4.5, "ct_diss": 4.5,
    "sb_form": 4.0, "sb_diss": 4.0,
}

# Standard vocabularies for 3D heavy-atom GNN
RES_VOCAB = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "UNK",
]
RES_TO_ID = {r: i for i, r in enumerate(RES_VOCAB)}
for alias in ("HSD", "HSE", "HSP", "HID", "HIE", "HIP"):
    RES_TO_ID[alias] = RES_TO_ID["HIS"]
RES_TO_ID["CYX"] = RES_TO_ID["CYS"]

ATOM_VOCAB = [
    "N", "CA", "C", "O", "CB", "CG", "CG1", "CG2", "CD", "CD1", "CD2",
    "CE", "CE1", "CE2", "CE3", "CZ", "CZ2", "CZ3", "CH2",
    "ND1", "ND2", "NE", "NE1", "NE2", "NH1", "NH2", "NZ",
    "OD1", "OD2", "OE1", "OE2", "OG", "OG1", "OH", "OXT",
    "SD", "SG", "UNK",
]
ATOM_TO_ID = {a: i for i, a in enumerate(ATOM_VOCAB)}
ATOM_TO_ID["OT1"] = ATOM_TO_ID["O"]
ATOM_TO_ID["OT2"] = ATOM_TO_ID["OXT"]

ELEM_TO_ID = {"C": 0, "N": 1, "O": 2, "S": 3}

DONOR_N = {
    "LYS": {"NZ"}, "ARG": {"NE", "NH1", "NH2"}, "ASN": {"ND2"},
    "GLN": {"NE2"}, "HIS": {"ND1", "NE2"}, "HSD": {"ND1", "NE2"},
    "HSE": {"ND1", "NE2"}, "HSP": {"ND1", "NE2"}, "TRP": {"NE1"},
}
DONOR_O = {"SER": {"OG"}, "THR": {"OG1"}, "TYR": {"OH"}}
ACCEPTOR_O = {
    "ASP": {"OD1", "OD2"}, "GLU": {"OE1", "OE2"},
    "ASN": {"OD1"}, "GLN": {"OE1"}, "SER": {"OG"},
    "THR": {"OG1"}, "TYR": {"OH"},
}
ANCHOR = {
    ("LYS", "NZ"): "CE", ("ARG", "NE"): "CZ",
    ("ARG", "NH1"): "CZ", ("ARG", "NH2"): "CZ",
    ("ASN", "ND2"): "CG", ("GLN", "NE2"): "CD",
    ("HIS", "ND1"): "CG", ("HIS", "NE2"): "CE1",
    ("HSD", "ND1"): "CG", ("HSD", "NE2"): "CE1",
    ("HSE", "ND1"): "CG", ("HSE", "NE2"): "CE1",
    ("HSP", "ND1"): "CG", ("HSP", "NE2"): "CE1",
    ("TRP", "NE1"): "CE2", ("SER", "OG"): "CB",
    ("THR", "OG1"): "CB", ("TYR", "OH"): "CZ",
    ("ASP", "OD1"): "CG", ("ASP", "OD2"): "CG",
    ("GLU", "OE1"): "CD", ("GLU", "OE2"): "CD",
    ("ASN", "OD1"): "CG", ("GLN", "OE1"): "CD",
}
POS_RES = {"LYS": {"NZ"}, "ARG": {"NE", "NH1", "NH2"}}
NEG_RES = {"ASP": {"OD1", "OD2"}, "GLU": {"OE1", "OE2"}}
CHARGED_RES = {"LYS", "ARG", "ASP", "GLU"}


def mic_vec(v: np.ndarray, box_mat: np.ndarray | None) -> np.ndarray:
    if box_mat is None or np.linalg.norm(box_mat[0]) < 1.0:
        return v
    if np.allclose(box_mat, np.diag(np.diag(box_mat)), atol=1e-4):
        L = np.diag(box_mat)
        return v - L * np.rint(v / L)
    inv = np.linalg.inv(box_mat)
    fr = v @ inv
    fr -= np.rint(fr)
    return fr @ box_mat


def mic_dist(pos_a: np.ndarray, pos_b: np.ndarray, box_mat: np.ndarray | None) -> np.ndarray:
    return np.linalg.norm(mic_vec(pos_a - pos_b, box_mat), axis=-1)


def parse_topology(pdb_path: Path | str) -> dict:
    """Parse protein topology identically to E05 extract_e01_e02.parse_topology."""
    u = mda.Universe(str(pdb_path))
    maps = []
    resnames = []
    heavy_by_res = []
    all_heavy = []
    u_res_indices = []
    for u_ri, res in enumerate(u.residues):
        nm = {}
        h_idx = []
        for a in res.atoms:
            aname = a.name.strip()
            nm[aname] = int(a.index)
            if not aname.startswith("H") and not aname[0].isdigit():
                h_idx.append(int(a.index))
                all_heavy.append(int(a.index))
        if not {"N", "CA", "C", "O"}.issubset(nm):
            continue
        maps.append(nm)
        resnames.append(res.resname.strip().upper())
        heavy_by_res.append(np.array(h_idx, dtype=np.int32))
        u_res_indices.append(u_ri)
    all_heavy = np.array(all_heavy, dtype=np.int32)

    donors = []
    acceptors = []
    pos_groups = []
    neg_groups = []
    for k, (m, r) in enumerate(zip(maps, resnames)):
        if r != "PRO":
            donors.append((m["N"], k, 0, m["CA"]))
        for name in sorted(DONOR_N.get(r, ())):
            if name in m:
                donors.append((m[name], k, 1, m.get(ANCHOR.get((r, name)), m["CA"])))
        for name in sorted(DONOR_O.get(r, ())):
            if name in m:
                donors.append((m[name], k, 2, m.get(ANCHOR.get((r, name)), m["CA"])))
        acceptors.append((m["O"], k, 0, m["C"]))
        if "OXT" in m:
            acceptors.append((m["OXT"], k, 0, m["C"]))
        for name in sorted(ACCEPTOR_O.get(r, ())):
            if name in m:
                acceptors.append((m[name], k, 1, m.get(ANCHOR.get((r, name)), m["CA"])))
        if r in POS_RES:
            idxs = [m[nm] for nm in sorted(POS_RES[r]) if nm in m]
            if idxs:
                pos_groups.append((k, np.array(idxs, dtype=np.int32)))
        if r in NEG_RES:
            idxs = [m[nm] for nm in sorted(NEG_RES[r]) if nm in m]
            if idxs:
                neg_groups.append((k, np.array(idxs, dtype=np.int32)))

    ca_idx = np.array([m["CA"] for m in maps], dtype=np.int32)
    cb_idx = np.array([m.get("CB", m["CA"]) for m in maps], dtype=np.int32)
    is_charged = np.array([1.0 if r in CHARGED_RES else 0.0 for r in resnames], dtype=np.float32)

    return {
        "n_res": len(maps),
        "resnames": resnames,
        "maps": maps,
        "u_res_indices": u_res_indices,
        "ca_idx": ca_idx,
        "cb_idx": cb_idx,
        "is_charged": is_charged,
        "heavy_by_res": heavy_by_res,
        "all_heavy": all_heavy,
        "donors": np.asarray(donors, dtype=np.int32).reshape(-1, 4),
        "acceptors": np.asarray(acceptors, dtype=np.int32).reshape(-1, 4),
        "pos_groups": pos_groups,
        "neg_groups": neg_groups,
    }


def compute_hb_static20(pos_f: np.ndarray, box_f, topo: dict,
                        ii: np.ndarray, jj: np.ndarray, dd_all: np.ndarray) -> np.ndarray:
    """Exact 20 public structural features for HB pairs (identical to E05)."""
    if len(ii) == 0:
        return np.zeros((0, 20), dtype=np.float32)
    da, ac = topo["donors"], topo["acceptors"]
    d_at, d_res, d_kind, d_anc = da[:, 0], da[:, 1], da[:, 2], da[:, 3]
    a_at, a_res, a_kind, a_anc = ac[:, 0], ac[:, 1], ac[:, 2], ac[:, 3]

    a, b = d_at[ii], a_at[jj]
    dri, arj = d_res[ii], a_res[jj]
    d0 = dd_all[ii, jj]
    ca_d = mic_dist(pos_f[topo["ca_idx"][dri]], pos_f[topo["ca_idx"][arj]], box_f)
    cb_d = mic_dist(pos_f[topo["cb_idx"][dri]], pos_f[topo["cb_idx"][arj]], box_f)
    sep = np.abs(dri - arj).astype(np.float64)

    v_da = mic_vec(pos_f[b] - pos_f[a], box_f)
    v_danc = mic_vec(pos_f[d_anc[ii]] - pos_f[a], box_f)
    v_aanc = mic_vec(pos_f[a_anc[jj]] - pos_f[b], box_f)
    n_da = np.maximum(np.linalg.norm(v_da, axis=-1), 1e-8)
    n_danc = np.maximum(np.linalg.norm(v_danc, axis=-1), 1e-8)
    n_aanc = np.maximum(np.linalg.norm(v_aanc, axis=-1), 1e-8)
    cos_d = np.sum(v_da * v_danc, axis=-1) / (n_da * n_danc)
    cos_a = np.sum((-v_da) * v_aanc, axis=-1) / (n_da * n_aanc)

    heavy_pos = pos_f[topo["all_heavy"]]
    tree = cKDTree(heavy_pos)
    pos_d, pos_a = pos_f[a], pos_f[b]
    pos_mid = pos_d + 0.5 * v_da
    pack_d6 = np.array([len(x) for x in tree.query_ball_point(pos_d, 6.0)], dtype=np.float32)
    pack_d8 = np.array([len(x) for x in tree.query_ball_point(pos_d, 8.0)], dtype=np.float32)
    pack_a6 = np.array([len(x) for x in tree.query_ball_point(pos_a, 6.0)], dtype=np.float32)
    pack_a8 = np.array([len(x) for x in tree.query_ball_point(pos_a, 8.0)], dtype=np.float32)
    pack_m6 = np.array([len(x) for x in tree.query_ball_point(pos_mid, 6.0)], dtype=np.float32)
    pack_m8 = np.array([len(x) for x in tree.query_ball_point(pos_mid, 8.0)], dtype=np.float32)

    return np.column_stack([
        d0, ca_d, cb_d, np.log1p(sep), (sep <= 4).astype(np.float32), (sep <= 2).astype(np.float32),
        (d_kind[ii] == 0).astype(np.float32), (a_kind[jj] == 0).astype(np.float32),
        (d_kind[ii] == 2).astype(np.float32), (a_kind[jj] == 1).astype(np.float32),
        topo["is_charged"][dri], topo["is_charged"][arj],
        cos_d, cos_a,
        pack_d6, pack_d8, pack_a6, pack_a8, pack_m6, pack_m8,
    ]).astype(np.float32)


def compute_res_static10(p10: np.ndarray, b10, topo: dict,
                         pairs: list, d0_arr: np.ndarray, mode: str) -> np.ndarray:
    """Exact 10 public structural features for CT and SB pairs (identical to E05)."""
    n = len(pairs)
    if n == 0:
        return np.zeros((0, 10), dtype=np.float32)
    ca_idx, cb_idx = topo["ca_idx"], topo["cb_idx"]
    heavy_by_res, resnames, is_charged = topo["heavy_by_res"], topo["resnames"], topo["is_charged"]

    tree = cKDTree(p10[topo["all_heavy"]])
    ca_pos = p10[ca_idx]
    ca_pack6 = np.array([len(x) for x in tree.query_ball_point(ca_pos, 6.0)], dtype=np.float32)
    ca_pack8 = np.array([len(x) for x in tree.query_ball_point(ca_pos, 8.0)], dtype=np.float32)

    X = np.empty((n, 10), dtype=np.float32)
    for idx, (r1, r2) in enumerate(pairs):
        ca_d = float(mic_dist(p10[ca_idx[r1]], p10[ca_idx[r2]], b10))
        cb_d = float(mic_dist(p10[cb_idx[r1]], p10[cb_idx[r2]], b10))
        sep = abs(r2 - r1)
        if mode.startswith("ct"):
            X[idx] = [
                d0_arr[idx], ca_d, cb_d, np.log1p(sep), float(sep <= 4),
                float(len(heavy_by_res[r1])), float(len(heavy_by_res[r2])),
                ca_pack6[r1] + ca_pack6[r2], ca_pack8[r1] + ca_pack8[r2],
                is_charged[r1] + is_charged[r2],
            ]
        else:
            X[idx] = [
                d0_arr[idx], ca_d, cb_d, np.log1p(sep), float(sep <= 4),
                1.0 if resnames[r1] == "ARG" else 0.0,
                1.0 if resnames[r2] == "GLU" else 0.0,
                ca_pack6[r1], ca_pack6[r2], ca_pack8[r1] + ca_pack8[r2],
            ]
    return X


def build_heavy_atom_graph_data(u: mda.Universe, p10: np.ndarray, topo: dict) -> dict:
    """Build compact full-atom 3D representation + index maps for EGNN and ROD pair readout."""
    n_res = topo["n_res"]
    donor_atoms = set(int(x) for x in topo["donors"][:, 0]) if len(topo["donors"]) else set()
    acceptor_atoms = set(int(x) for x in topo["acceptors"][:, 0]) if len(topo["acceptors"]) else set()

    # Keep only heavy atoms belonging to the n_res canonical residues
    orig_to_heavy = {}
    heavy_orig_idx = []
    heavy_pos = []
    heavy_atom_id = []
    heavy_res_id = []
    heavy_elem_id = []
    heavy_res_idx = []
    heavy_is_bb = []
    heavy_charge = []
    heavy_is_donor = []
    heavy_is_acceptor = []
    heavy_is_charged_sc = []

    res_heavy_ptr = [0]
    pos_sc_atoms_by_res = {}
    neg_sc_atoms_by_res = {}

    for topo_ri, (m, rname) in enumerate(zip(topo["maps"], topo["resnames"])):
        r_id = RES_TO_ID.get(rname, RES_TO_ID["UNK"])
        pos_names = POS_RES.get(rname, set())
        neg_names = NEG_RES.get(rname, set())
        p_hidx, n_hidx = [], []
        for orig_idx in topo["heavy_by_res"][topo_ri]:
            oi = int(orig_idx)
            a = u.atoms[oi]
            aname = a.name.strip()
            hi = len(heavy_orig_idx)
            orig_to_heavy[oi] = hi
            heavy_orig_idx.append(oi)
            heavy_pos.append(p10[oi])
            heavy_atom_id.append(ATOM_TO_ID.get(aname, ATOM_TO_ID["UNK"]))
            heavy_res_id.append(r_id)
            heavy_elem_id.append(ELEM_TO_ID.get(aname[0], 0))
            heavy_res_idx.append(topo_ri)
            heavy_is_bb.append(1.0 if aname in ("N", "CA", "C", "O", "OXT", "OT1", "OT2") else 0.0)
            q = 0.0
            if aname in pos_names:
                q = 1.0 / len(pos_names)
                p_hidx.append(hi)
            elif aname in neg_names:
                q = -1.0 / len(neg_names)
                n_hidx.append(hi)
            heavy_charge.append(q)
            heavy_is_donor.append(1.0 if oi in donor_atoms else 0.0)
            heavy_is_acceptor.append(1.0 if oi in acceptor_atoms else 0.0)
            heavy_is_charged_sc.append(1.0 if (aname in pos_names or aname in neg_names) else 0.0)
        res_heavy_ptr.append(len(heavy_orig_idx))
        if p_hidx:
            pos_sc_atoms_by_res[topo_ri] = np.array(p_hidx, dtype=np.int32)
        if n_hidx:
            neg_sc_atoms_by_res[topo_ri] = np.array(n_hidx, dtype=np.int32)

    heavy_pos = np.asarray(heavy_pos, dtype=np.float32)
    # Center coordinates for numerical stability
    heavy_pos_centered = heavy_pos - heavy_pos.mean(axis=0, keepdims=True)
    tree = cKDTree(heavy_pos)
    pack6 = np.array([len(x) for x in tree.query_ball_point(heavy_pos, 6.0)], dtype=np.float32)
    pack8 = np.array([len(x) for x in tree.query_ball_point(heavy_pos, 8.0)], dtype=np.float32)

    # Scalar continuous node features (N_heavy, 8)
    rel_seq = np.asarray(heavy_res_idx, dtype=np.float32) / max(n_res - 1, 1)
    node_scalar = np.column_stack([
        heavy_is_bb,
        heavy_charge,
        heavy_is_donor,
        heavy_is_acceptor,
        heavy_is_charged_sc,
        rel_seq,
        pack6 / 30.0,
        pack8 / 60.0,
    ]).astype(np.float32)

    # Export frame-10 protein heavy-atom PDB text for self-contained Stage 1 OpenMM MD
    # (includes all heavy atoms of u so C-terminal OT1/OT2 are preserved cleanly for OpenMM)
    sel = u.select_atoms("not name H* and not name [0-9]H*")
    with tempfile.TemporaryDirectory() as td:
        tmp_pdb = Path(td) / "f10.pdb"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sel.write(str(tmp_pdb))
        pdb_f10_text = tmp_pdb.read_text(encoding="utf-8")

    # Map original atom index -> (u_res_idx, atom_name) for exact OpenMM matching
    orig_atom_u_res = np.array([int(a.resid) for a in u.atoms], dtype=np.int32)
    del orig_atom_u_res  # we store per-heavy-atom (u_res_idx, atom_name) instead

    return {
        "orig_to_heavy": orig_to_heavy,
        "heavy_orig_idx": np.asarray(heavy_orig_idx, dtype=np.int32),
        "heavy_pos": heavy_pos,
        "heavy_pos_centered": heavy_pos_centered,
        "heavy_atom_id": np.asarray(heavy_atom_id, dtype=np.int16),
        "heavy_res_id": np.asarray(heavy_res_id, dtype=np.int16),
        "heavy_elem_id": np.asarray(heavy_elem_id, dtype=np.int8),
        "heavy_res_idx": np.asarray(heavy_res_idx, dtype=np.int32),
        "node_scalar": node_scalar,
        "res_heavy_ptr": np.asarray(res_heavy_ptr, dtype=np.int32),
        "pos_sc_atoms_by_res": pos_sc_atoms_by_res,
        "neg_sc_atoms_by_res": neg_sc_atoms_by_res,
        "pdb_f10_text": pdb_f10_text,
    }


def extract_protein_record(prot: str, pdb_path: Path, xtc_path: Path,
                           origin_frame: int = 10, eq_stride: int = 10) -> dict:
    """Extract a complete, compact, E05-compatible training/eval record for one ATLAS protein.

    Reads frames:
      - real 0-1 ns history: frames [0..10] (for real_1ns baseline parity)
      - 6 exact E05 horizons: 10 + {10, 50, 100, 300, 500, 900}
      - continuous 0-100 ns equilibrium grid: frames [10, 20, 30, ..., 1000] (100 samples at 1 ns spacing)
    """
    topo = parse_topology(pdb_path)
    u = mda.Universe(str(pdb_path), str(xtc_path))
    n_frames = len(u.trajectory)
    assert n_frames >= origin_frame + 901, f"{prot}: only {n_frames} frames"

    eq_frames = list(range(origin_frame, min(n_frames, origin_frame + 991), eq_stride))
    needed_set = set(range(origin_frame + 1)) | {origin_frame + h for h in HORIZONS} | set(eq_frames)
    needed_sorted = sorted(needed_set)

    pos_map, box_map = {}, {}
    for f in needed_sorted:
        ts = u.trajectory[f]
        pos_map[f] = ts.positions.astype(np.float64)
        box_map[f] = (
            triclinic_vectors(ts.dimensions).astype(np.float64)
            if (ts.dimensions is not None and ts.dimensions[0] > 1.0)
            else None
        )

    # Set universe to origin frame for PDB writing & graph construction
    u.trajectory[origin_frame]
    p0, b0 = pos_map[origin_frame], box_map[origin_frame]
    g = build_heavy_atom_graph_data(u, p0, topo)
    orig_to_heavy = g["orig_to_heavy"]

    # Also store (u_res_idx, atom_name) for every original atom used in HB pairs
    orig_u_res = {}
    orig_aname = {}
    for u_ri, res in enumerate(u.residues):
        for a in res.atoms:
            orig_u_res[int(a.index)] = u_ri
            orig_aname[int(a.index)] = a.name.strip()

    bundle = {
        "protein": np.array(prot),
        "n_res": np.int32(topo["n_res"]),
        "origin_frame": np.int32(origin_frame),
        "heavy_pos": g["heavy_pos"],
        "heavy_atom_id": g["heavy_atom_id"],
        "heavy_res_id": g["heavy_res_id"],
        "heavy_elem_id": g["heavy_elem_id"],
        "heavy_res_idx": g["heavy_res_idx"],
        "node_scalar": g["node_scalar"],
        "res_heavy_ptr": g["res_heavy_ptr"],
        "topo_res_to_u": np.asarray(topo["u_res_indices"], dtype=np.int32),
        "resnames": np.asarray(topo["resnames"]),
        "pdb_f10_text": np.array(g["pdb_f10_text"]),
    }

    # --- 1 & 2. HB Formation & Dissociation ---
    da, ac = topo["donors"], topo["acceptors"]
    d_at, d_res = da[:, 0], da[:, 1]
    a_at, a_res = ac[:, 0], ac[:, 1]
    dd0 = mic_dist(p0[d_at[:, None]], p0[a_at[None, :]], b0)
    diff_res = d_res[:, None] != a_res[None, :]

    # Long-horizon subset of eq_frames (>= 10 ns ahead = frame >= origin + 100)
    eq_long_idx = [i for i, f in enumerate(eq_frames) if f >= origin_frame + 100]

    for mode, mask in (
        ("hb_form", (dd0 > 3.5) & (dd0 <= 6.0) & diff_res),
        ("hb_diss", (dd0 <= 3.5) & diff_res),
    ):
        ii, jj = np.where(mask)
        a, b = d_at[ii], a_at[jj]
        m = len(a)
        X20 = compute_hb_static20(p0, b0, topo, ii, jj, dd0)
        if m:
            ser_hist = np.column_stack([mic_dist(pos_map[f][a], pos_map[f][b], box_map[f]) for f in range(origin_frame + 1)]).astype(np.float32)
            eq_mat = np.column_stack([mic_dist(pos_map[f][a], pos_map[f][b], box_map[f]) for f in eq_frames]).astype(np.float32)
            d0_arr = ser_hist[:, -1]
            eq_cont = np.column_stack([
                eq_mat.mean(axis=1) - d0_arr,
                eq_mat[:, eq_long_idx].mean(axis=1) - d0_arr,
                (eq_mat <= 3.5).mean(axis=1),
                eq_mat.std(axis=1),
                ser_hist.mean(axis=1) - d0_arr,
            ]).astype(np.float32)
            y = np.column_stack([
                (mic_dist(pos_map[origin_frame + h][a], pos_map[origin_frame + h][b], box_map[origin_frame + h]) <= 3.5)
                if mode == "hb_form"
                else (mic_dist(pos_map[origin_frame + h][a], pos_map[origin_frame + h][b], box_map[origin_frame + h]) > 3.5)
                for h in HORIZONS
            ]).astype(np.uint8)
            pair_heavy = np.column_stack([
                [orig_to_heavy[int(x)] for x in a],
                [orig_to_heavy[int(x)] for x in b],
            ]).astype(np.int32)
            pair_u_res = np.column_stack([
                [orig_u_res[int(x)] for x in a],
                [orig_u_res[int(x)] for x in b],
            ]).astype(np.int32)
            pair_aname = np.column_stack([
                [orig_aname[int(x)] for x in a],
                [orig_aname[int(x)] for x in b],
            ])
            pair_orig = np.column_stack([a, b]).astype(np.int32)
        else:
            ser_hist = np.zeros((0, origin_frame + 1), dtype=np.float32)
            eq_cont = np.zeros((0, 5), dtype=np.float32)
            y = np.zeros((0, 6), dtype=np.uint8)
            pair_heavy = np.zeros((0, 2), dtype=np.int32)
            pair_u_res = np.zeros((0, 2), dtype=np.int32)
            pair_aname = np.empty((0, 2), dtype="<U4")
            pair_orig = np.zeros((0, 2), dtype=np.int32)

        bundle[f"{mode}_X"] = X20
        bundle[f"{mode}_series"] = ser_hist
        bundle[f"{mode}_eq_cont"] = eq_cont
        bundle[f"{mode}_y"] = y
        bundle[f"{mode}_pair_heavy"] = pair_heavy
        bundle[f"{mode}_pair_u_res"] = pair_u_res
        bundle[f"{mode}_pair_aname"] = pair_aname
        bundle[f"{mode}_pair"] = pair_orig

    # --- 3 & 4. Contact Formation & Dissociation ---
    ca_idx = topo["ca_idx"]
    n_res = topo["n_res"]
    heavy_by_res = topo["heavy_by_res"]
    ca_mat = mic_dist(p0[ca_idx[:, None]], p0[ca_idx[None, :]], b0)
    ci, cj = np.where((ca_mat <= 12.0) & (np.subtract.outer(np.arange(n_res), np.arange(n_res)) <= -2))
    ct_f_pairs, ct_f_d0, ct_f_atoms = [], [], []
    ct_d_pairs, ct_d_d0, ct_d_atoms = [], [], []
    for r1, r2 in zip(ci, cj):
        h1, h2 = heavy_by_res[r1], heavy_by_res[r2]
        dmat = mic_dist(p0[h1[:, None]], p0[h2[None, :]], b0)
        flat_argmin = int(np.argmin(dmat))
        a1_i, a2_i = divmod(flat_argmin, len(h2))
        d_min = float(dmat[a1_i, a2_i])
        closest_pair = (orig_to_heavy[int(h1[a1_i])], orig_to_heavy[int(h2[a2_i])])
        if d_min > 4.5:
            ct_f_pairs.append((int(r1), int(r2)))
            ct_f_d0.append(d_min)
            ct_f_atoms.append(closest_pair)
        else:
            ct_d_pairs.append((int(r1), int(r2)))
            ct_d_d0.append(d_min)
            ct_d_atoms.append(closest_pair)

    for mode, plist, d0list, alist in (("ct_form", ct_f_pairs, ct_f_d0, ct_f_atoms), ("ct_diss", ct_d_pairs, ct_d_d0, ct_d_atoms)):
        m = len(plist)
        d0_arr = np.asarray(d0list, dtype=np.float32)
        X = compute_res_static10(p0, b0, topo, plist, d0_arr, mode)
        ser_hist = np.empty((m, origin_frame + 1), dtype=np.float32)
        eq_mat = np.empty((m, len(eq_frames)), dtype=np.float32)
        y = np.empty((m, 6), dtype=np.uint8)
        for idx_p, (r1, r2) in enumerate(plist):
            h1, h2 = heavy_by_res[r1], heavy_by_res[r2]
            for f in range(origin_frame + 1):
                ser_hist[idx_p, f] = mic_dist(pos_map[f][h1[:, None]], pos_map[f][h2[None, :]], box_map[f]).min()
            for ei, f in enumerate(eq_frames):
                eq_mat[idx_p, ei] = mic_dist(pos_map[f][h1[:, None]], pos_map[f][h2[None, :]], box_map[f]).min()
            for hi, h in enumerate(HORIZONS):
                df = mic_dist(pos_map[origin_frame + h][h1[:, None]], pos_map[origin_frame + h][h2[None, :]], box_map[origin_frame + h]).min()
                y[idx_p, hi] = int(df <= 4.5) if mode == "ct_form" else int(df > 4.5)
        if m:
            eq_cont = np.column_stack([
                eq_mat.mean(axis=1) - d0_arr,
                eq_mat[:, eq_long_idx].mean(axis=1) - d0_arr,
                (eq_mat <= 4.5).mean(axis=1),
                eq_mat.std(axis=1),
                ser_hist.mean(axis=1) - d0_arr,
            ]).astype(np.float32)
        else:
            eq_cont = np.zeros((0, 5), dtype=np.float32)
        bundle[f"{mode}_X"] = X
        bundle[f"{mode}_series"] = ser_hist
        bundle[f"{mode}_eq_cont"] = eq_cont
        bundle[f"{mode}_y"] = y
        bundle[f"{mode}_pair"] = np.asarray(plist, dtype=np.int32).reshape(m, 2)
        bundle[f"{mode}_pair_heavy"] = np.asarray(alist, dtype=np.int32).reshape(m, 2)

    # --- 5 & 6. Salt-Bridge Formation & Dissociation ---
    pos_g = dict(topo["pos_groups"])
    neg_g = dict(topo["neg_groups"])
    sb_f_pairs, sb_f_d0 = [], []
    sb_d_pairs, sb_d_d0 = [], []
    for rk_p, idx_p in topo["pos_groups"]:
        for rk_n, idx_n in topo["neg_groups"]:
            if abs(rk_p - rk_n) < 2:
                continue
            d_val = float(mic_dist(p0[idx_p[:, None]], p0[idx_n[None, :]], b0).min())
            if 4.0 < d_val <= 10.0:
                sb_f_pairs.append((int(rk_p), int(rk_n)))
                sb_f_d0.append(d_val)
            elif d_val <= 4.0:
                sb_d_pairs.append((int(rk_p), int(rk_n)))
                sb_d_d0.append(d_val)

    for mode, plist, d0list in (("sb_form", sb_f_pairs, sb_f_d0), ("sb_diss", sb_d_pairs, sb_d_d0)):
        m = len(plist)
        d0_arr = np.asarray(d0list, dtype=np.float32)
        X = compute_res_static10(p0, b0, topo, plist, d0_arr, mode)
        ser_hist = np.empty((m, origin_frame + 1), dtype=np.float32)
        eq_mat = np.empty((m, len(eq_frames)), dtype=np.float32)
        y = np.empty((m, 6), dtype=np.uint8)
        for idx_p, (r1, r2) in enumerate(plist):
            idx_a, idx_b = pos_g[r1], neg_g[r2]
            for f in range(origin_frame + 1):
                ser_hist[idx_p, f] = mic_dist(pos_map[f][idx_a[:, None]], pos_map[f][idx_b[None, :]], box_map[f]).min()
            for ei, f in enumerate(eq_frames):
                eq_mat[idx_p, ei] = mic_dist(pos_map[f][idx_a[:, None]], pos_map[f][idx_b[None, :]], box_map[f]).min()
            for hi, h in enumerate(HORIZONS):
                df = mic_dist(pos_map[origin_frame + h][idx_a[:, None]], pos_map[origin_frame + h][idx_b[None, :]], box_map[origin_frame + h]).min()
                y[idx_p, hi] = int(df <= 4.0) if mode == "sb_form" else int(df > 4.0)
        if m:
            eq_cont = np.column_stack([
                eq_mat.mean(axis=1) - d0_arr,
                eq_mat[:, eq_long_idx].mean(axis=1) - d0_arr,
                (eq_mat <= 4.0).mean(axis=1),
                eq_mat.std(axis=1),
                ser_hist.mean(axis=1) - d0_arr,
            ]).astype(np.float32)
        else:
            eq_cont = np.zeros((0, 5), dtype=np.float32)
        bundle[f"{mode}_X"] = X
        bundle[f"{mode}_series"] = ser_hist
        bundle[f"{mode}_eq_cont"] = eq_cont
        bundle[f"{mode}_y"] = y
        bundle[f"{mode}_pair"] = np.asarray(plist, dtype=np.int32).reshape(m, 2)

    return bundle
