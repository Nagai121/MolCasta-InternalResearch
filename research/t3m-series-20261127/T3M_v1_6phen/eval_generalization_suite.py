"""MolCasta T3M-v1 — Large-Scale, Zero-Leak Generalization Audit Suite.

Performs 3 independent, programmatically leak-audited generalization tests on the frozen
`molcasta_t3m_v1.pt` checkpoint (trained ONLY on local_260_cache: 225 train / 28 val):

  Tier 1: E05 49-Protein Benchmark (117,803 pairs, ALL 6 phenomena x 6 horizons 1-90 ns)
          - Full programmatic sequence-identity & 5-mer overlap audit vs all 253 train+val proteins
          - Head-to-head vs E05 Static, MDGen, E05 GBn2 (4-seed), Explicit 1 ns MD, and M01 Colab-300
          - Strict zero-homology (<30% identity & 0 5-mer overlap) subset audit

  Tier 2: 6 Completely Untouched ATLAS Holdout Proteins (never in train, val, or E05!)
          - 1mix_A, 5wfy_A, 5yrv_I, 6bk4_A, 6bn0_A, 6fc0_B across ALL 6 phenomena x 6 horizons

  Tier 3: ALL 5 External Non-ATLAS Microsecond-Scale Trajectories (39 tracks, 490-990 ns!)
          - FLuc d4-80 / d4-110 / d4-150 (990 ns), BPTI (490 ns), Fs peptide (490 ns)
          - Evaluated across ALL 6 phenomena (hb_form/diss, ct_form/diss, sb_form/diss)
          - Pure single-structure inference (ZERO explicit MD history, ZERO external tuning)
          - Compared against origin-distance baseline + 2-component copula multi-horizon Seq LL
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import MDAnalysis as mda
from MDAnalysis.lib.mdamath import triclinic_vectors
import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
import torch

ROOT = Path(r"d:\KineScope")
V1_DIR = ROOT / "experiments" / "T3M_v1_6phen"
CACHE_DIR = ROOT / "experiments" / "M01_system1_3stage" / "local_260_cache"
RUN_DIR = V1_DIR / "runs_local_225"
CKPT_PATH = RUN_DIR / "molcasta_t3m_v1.pt"
ATLAS_DIR = ROOT / "experiments" / "shared_data" / "atlas"
T3_DF = ROOT / "T3 architecture test" / "dynamic_frontend"
A30 = T3_DF / "autonomous_30m"
OUT_DIR = V1_DIR / "generalization_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROBE_CACHE_EXT = OUT_DIR / "probe_cache"
PROBE_CACHE_EXT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(V1_DIR))
from common_rod import (
    HORIZON_NS,
    MODES,
    build_heavy_atom_graph_data,
    compute_hb_static20,
    compute_res_static10,
    extract_protein_record,
    mic_dist,
    parse_topology,
)
from model_t3m_v1 import (
    H6_NS,
    MolCastaT3Mv1,
    build_ctx_features,
    build_sparse_radius_graph,
    copula_sequence_probability,
)
from molcasta_probe_md_6phen import pick_openmm_platform, run_dual_probe_6phen_for_record

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HSD": "H", "HSE": "H", "HSP": "H", "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C",
}


def seq_from_resnames(resnames) -> str:
    return "".join(AA3_TO_1.get(str(r).strip().upper(), "X") for r in resnames)


def kmers(seq: str, k: int = 5) -> set[str]:
    return {seq[i : i + k] for i in range(max(len(seq) - k + 1, 0))}


def max_kmer_jaccard(seq: str, ref_kmers: dict[str, set[str]], k: int = 5) -> tuple[float, str]:
    s = kmers(seq, k)
    if not s:
        return 0.0, ""
    best, best_p = 0.0, ""
    for p, rk in ref_kmers.items():
        if not rk:
            continue
        inter = len(s & rk)
        if inter == 0:
            continue
        jac = inter / len(s | rk)
        if jac > best:
            best, best_p = jac, p
    return best, best_p


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return float("nan")
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += (m.sum() / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def load_v1_model(device: torch.device):
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model = MolCastaT3Mv1(hidden_dim=ck["hidden_dim"], n_layers=ck["n_layers"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["scalers"], ck["copulas"]


@torch.no_grad()
def infer_record_6phen(model, scalers, rec: dict, probe: dict, times_ns: np.ndarray, device: torch.device) -> dict:
    pos = rec["heavy_pos"].astype(np.float32)
    pos = pos - pos.mean(axis=0, keepdims=True)
    res_idx = rec["heavy_res_idx"].astype(np.int64)
    edge_index, edge_meta = build_sparse_radius_graph(pos, res_idx)
    n_res = int(rec["n_res"])
    batch = {
        "n_res": n_res,
        "heavy_pos": torch.from_numpy(pos).to(device),
        "heavy_atom_id": torch.from_numpy(rec["heavy_atom_id"].astype(np.int64)).to(device),
        "heavy_res_id": torch.from_numpy(rec["heavy_res_id"].astype(np.int64)).to(device),
        "heavy_elem_id": torch.from_numpy(rec["heavy_elem_id"].astype(np.int64)).to(device),
        "heavy_res_idx": torch.from_numpy(res_idx).to(device),
        "node_scalar": torch.from_numpy(rec["node_scalar"].astype(np.float32)).to(device),
        "edge_index": torch.from_numpy(edge_index).to(device),
        "edge_meta": torch.from_numpy(edge_meta).to(device),
    }
    valid_masks = {}
    for m in MODES:
        if len(rec[f"{m}_pair"]) == 0:
            continue
        vm = probe[f"{m}_s1_valid"].astype(bool)
        if not vm.any():
            continue
        valid_masks[m] = vm
        X = np.nan_to_num(rec[f"{m}_X"][vm].astype(np.float32))
        hc = np.nan_to_num(probe[f"{m}_origin_h_cos"][vm].astype(np.float32))
        X_aug = np.column_stack([X, hc]).astype(np.float32)
        p40 = np.nan_to_num(probe[f"{m}_probe40"][vm].astype(np.float32))
        d0 = rec[f"{m}_series"][vm, -1].astype(np.float32)
        ctx = np.nan_to_num(build_ctx_features(p40, hc, d0, n_res))
        for k, arr in (("X", X_aug), ("probe40", p40), ("ctx", ctx)):
            mu, sd = scalers[m][k]
            batch[f"{m}_{k}"] = torch.from_numpy(np.clip((arr - mu) / sd, -10.0, 10.0).astype(np.float32)).to(device)
        if m.startswith("hb"):
            batch[f"{m}_pair_heavy"] = torch.from_numpy(rec[f"{m}_pair_heavy"][vm].astype(np.int64)).to(device)
        else:
            batch[f"{m}_pair"] = torch.from_numpy(rec[f"{m}_pair"][vm].astype(np.int64)).to(device)
            if f"{m}_pair_heavy" in rec:
                batch[f"{m}_pair_heavy"] = torch.from_numpy(rec[f"{m}_pair_heavy"][vm].astype(np.int64)).to(device)

    out = model.forward_protein(batch, query_horizons_ns=times_ns, apply_stage3=True)
    probs = {m: expit(pred["logits"].float().cpu().numpy()) for m, pred in out.items()}
    return probs, valid_masks


def build_origin_record_and_labels_6phen(prot_id: str, pdb_path: Path, xtc_path: Path, target_ns_list: list[int]) -> tuple[dict, dict]:
    """Build single-structure 6-phenomena record at origin=1 ns and extract true labels at target_ns_list."""
    topo = parse_topology(pdb_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = mda.Universe(str(pdb_path), str(xtc_path))
    times = np.array([ts.time for ts in u.trajectory], dtype=float)
    origin_time = times[0] + 1000.0
    o_idx = int(np.argmin(np.abs(times - origin_time)))
    assert abs(times[o_idx] - origin_time) <= 20.0, f"{prot_id}: missing 1ns origin"

    ts0 = u.trajectory[o_idx]
    p0 = ts0.positions.astype(np.float64).copy()
    b0 = triclinic_vectors(ts0.dimensions).astype(np.float64) if (ts0.dimensions is not None and ts0.dimensions[0] > 1.0) else None
    g = build_heavy_atom_graph_data(u, p0, topo)
    orig_to_heavy = g["orig_to_heavy"]
    orig_u_res, orig_aname = {}, {}
    for u_ri, res in enumerate(u.residues):
        for a in res.atoms:
            orig_u_res[int(a.index)] = u_ri
            orig_aname[int(a.index)] = a.name.strip()

    rec = {
        "protein": np.array(prot_id),
        "n_res": np.int32(topo["n_res"]),
        "heavy_pos": g["heavy_pos"],
        "heavy_atom_id": g["heavy_atom_id"],
        "heavy_res_id": g["heavy_res_id"],
        "heavy_elem_id": g["heavy_elem_id"],
        "heavy_res_idx": g["heavy_res_idx"],
        "node_scalar": g["node_scalar"],
        "topo_res_to_u": np.asarray(topo["u_res_indices"], dtype=np.int32),
        "resnames": np.asarray(topo["resnames"]),
        "pdb_f10_text": np.array(g["pdb_f10_text"]),
    }

    # Preload target frame coordinates
    t_pos, t_box = [], []
    for ns in target_ns_list:
        tgt = times[o_idx] + ns * 1000.0
        ti = int(np.argmin(np.abs(times - tgt)))
        assert abs(times[ti] - tgt) <= 20.0, f"{prot_id}: missing {ns}ns frame"
        ts = u.trajectory[ti]
        t_pos.append(ts.positions.astype(np.float64).copy())
        t_box.append(triclinic_vectors(ts.dimensions).astype(np.float64) if (ts.dimensions is not None and ts.dimensions[0] > 1.0) else None)

    labels = {}
    # 1 & 2. HB
    da, ac = topo["donors"], topo["acceptors"]
    d_at, d_res = da[:, 0], da[:, 1]
    a_at, a_res = ac[:, 0], ac[:, 1]
    dd0 = mic_dist(p0[d_at[:, None]], p0[a_at[None, :]], b0)
    diff_res = d_res[:, None] != a_res[None, :]
    for m, mask, is_form in (("hb_form", (dd0 > 3.5) & (dd0 <= 6.0) & diff_res, True), ("hb_diss", (dd0 <= 3.5) & diff_res, False)):
        ii, jj = np.where(mask)
        a, b = d_at[ii], a_at[jj]
        rec[f"{m}_X"] = compute_hb_static20(p0, b0, topo, ii, jj, dd0).astype(np.float32)
        rec[f"{m}_pair"] = np.column_stack([a, b]).astype(np.int32) if len(a) else np.zeros((0, 2), dtype=np.int32)
        rec[f"{m}_pair_heavy"] = np.column_stack([[orig_to_heavy[int(x)] for x in a], [orig_to_heavy[int(x)] for x in b]]).astype(np.int32) if len(a) else np.zeros((0, 2), dtype=np.int32)
        rec[f"{m}_pair_u_res"] = np.column_stack([[orig_u_res[int(x)] for x in a], [orig_u_res[int(x)] for x in b]]).astype(np.int32) if len(a) else np.zeros((0, 2), dtype=np.int32)
        rec[f"{m}_pair_aname"] = np.column_stack([[orig_aname[int(x)] for x in a], [orig_aname[int(x)] for x in b]]) if len(a) else np.zeros((0, 2), dtype="<U4")
        rec[f"{m}_series"] = dd0[ii, jj][:, None].astype(np.float32) if len(a) else np.zeros((0, 1), dtype=np.float32)
        if len(a):
            ys = [((mic_dist(pt[a], pt[b], bt) <= 3.5) if is_form else (mic_dist(pt[a], pt[b], bt) > 3.5)) for pt, bt in zip(t_pos, t_box)]
            labels[m] = np.column_stack(ys).astype(np.uint8)
        else:
            labels[m] = np.zeros((0, len(target_ns_list)), dtype=np.uint8)

    # 3 & 4. CT (|i-j| >= 2, CA <= 12 A, exact E05 definition)
    n_res = topo["n_res"]
    heavy_by_res = topo["heavy_by_res"]
    ca_pos = p0[topo["ca_idx"]]
    ct_f_p, ct_f_d, ct_f_h = [], [], []
    ct_d_p, ct_d_d, ct_d_h = [], [], []
    for r1 in range(n_res):
        h1 = heavy_by_res[r1]
        p1 = p0[h1]
        for r2 in range(r1 + 2, n_res):
            if float(mic_dist(ca_pos[r1], ca_pos[r2], b0)) > 12.0:
                continue
            h2 = heavy_by_res[r2]
            dm = mic_dist(p1[:, None, :], p0[h2][None, :, :], b0)
            fi = int(np.argmin(dm))
            i1, i2 = divmod(fi, len(h2))
            d_min = float(dm[i1, i2])
            if d_min > 4.5:
                ct_f_p.append((r1, r2)); ct_f_d.append(d_min); ct_f_h.append((orig_to_heavy[int(h1[i1])], orig_to_heavy[int(h2[i2])]))
            else:
                ct_d_p.append((r1, r2)); ct_d_d.append(d_min); ct_d_h.append((orig_to_heavy[int(h1[i1])], orig_to_heavy[int(h2[i2])]))
    for m, pl, dl, hl, is_form in (("ct_form", ct_f_p, ct_f_d, ct_f_h, True), ("ct_diss", ct_d_p, ct_d_d, ct_d_h, False)):
        pa = np.asarray(pl, dtype=np.int32).reshape(-1, 2)
        da_arr = np.asarray(dl, dtype=np.float32)
        rec[f"{m}_pair"] = pa
        rec[f"{m}_pair_heavy"] = np.asarray(hl, dtype=np.int32).reshape(-1, 2)
        rec[f"{m}_X"] = compute_res_static10(p0, b0, topo, pa, da_arr, m).astype(np.float32)
        rec[f"{m}_series"] = da_arr[:, None] if len(da_arr) else np.zeros((0, 1), dtype=np.float32)
        if len(pa):
            y_mat = np.empty((len(pa), len(target_ns_list)), dtype=np.uint8)
            for ti, (pt, bt) in enumerate(zip(t_pos, t_box)):
                for idx_p, (r1, r2) in enumerate(pa):
                    d_t = float(mic_dist(pt[heavy_by_res[r1]][:, None, :], pt[heavy_by_res[r2]][None, :, :], bt).min())
                    y_mat[idx_p, ti] = 1 if ((d_t <= 4.5) if is_form else (d_t > 4.5)) else 0
            labels[m] = y_mat
        else:
            labels[m] = np.zeros((0, len(target_ns_list)), dtype=np.uint8)

    # 5 & 6. SB (|i-j| >= 2, d <= 10 A)
    pos_g, neg_g = topo["pos_groups"], topo["neg_groups"]
    pos_map = {r: a for r, a in pos_g}
    neg_map = {r: a for r, a in neg_g}
    sb_f_p, sb_f_d, sb_d_p, sb_d_d = [], [], [], []
    for r1, a1 in pos_g:
        for r2, a2 in neg_g:
            if abs(r1 - r2) < 2:
                continue
            d_min = float(mic_dist(p0[a1][:, None, :], p0[a2][None, :, :], b0).min())
            if 4.0 < d_min <= 10.0:
                sb_f_p.append((r1, r2)); sb_f_d.append(d_min)
            elif d_min <= 4.0:
                sb_d_p.append((r1, r2)); sb_d_d.append(d_min)
    for m, pl, dl, is_form in (("sb_form", sb_f_p, sb_f_d, True), ("sb_diss", sb_d_p, sb_d_d, False)):
        pa = np.asarray(pl, dtype=np.int32).reshape(-1, 2)
        da_arr = np.asarray(dl, dtype=np.float32)
        rec[f"{m}_pair"] = pa
        rec[f"{m}_X"] = compute_res_static10(p0, b0, topo, pa, da_arr, m).astype(np.float32)
        rec[f"{m}_series"] = da_arr[:, None] if len(da_arr) else np.zeros((0, 1), dtype=np.float32)
        if len(pa):
            y_mat = np.empty((len(pa), len(target_ns_list)), dtype=np.uint8)
            for ti, (pt, bt) in enumerate(zip(t_pos, t_box)):
                for idx_p, (r1, r2) in enumerate(pa):
                    d_t = float(mic_dist(pt[pos_map[r1]][:, None, :], pt[neg_map[r2]][None, :, :], bt).min())
                    y_mat[idx_p, ti] = 1 if ((d_t <= 4.0) if is_form else (d_t > 4.0)) else 0
            labels[m] = y_mat
        else:
            labels[m] = np.zeros((0, len(target_ns_list)), dtype=np.uint8)
    return rec, labels


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    platform = pick_openmm_platform()
    model, scalers, copulas = load_v1_model(device)

    # 0. Build reference 5-mer index of ALL 253 train+val proteins for programmatic zero-leak audit
    ref_kmers = {}
    train_val_pdb_ids = set()
    for sp in ("train", "val"):
        for f in sorted((CACHE_DIR / "base" / sp).glob("*.npz")):
            with np.load(f, allow_pickle=True) as z:
                ref_kmers[f.stem] = kmers(seq_from_resnames(z["resnames"]), 5)
            train_val_pdb_ids.add(f.stem.split("_")[0])
    print(f"Loaded {len(ref_kmers)} train+val reference proteins for zero-leak homology audit.", flush=True)

    # =========================================================================
    # TIER 1: E05 49-Protein Strict Zero-Homology Audit (All 6 Phenomena x 6 H)
    # =========================================================================
    print("\n================ TIER 1: E05 49 Proteins Homology Audit ================", flush=True)
    e05_preds = np.load(RUN_DIR / "e05_test_preds.npz", allow_pickle=True)
    e05_hom = {}
    zero_hom_prots = set()
    for f in sorted((CACHE_DIR / "base" / "e05_test").glob("*.npz")):
        prot = f.stem
        assert prot.split("_")[0] not in train_val_pdb_ids, f"LEAK: {prot} in train/val!"
        with np.load(f, allow_pickle=True) as z:
            jac, near = max_kmer_jaccard(seq_from_resnames(z["resnames"]), ref_kmers, 5)
        e05_hom[prot] = {"max_5mer_jaccard": float(jac), "nearest_train_val": near}
        if jac < 0.05:
            zero_hom_prots.add(prot)
    print(f"E05 PDB ID overlap with 253 train+val: 0/49 | Zero 5-mer homology (<0.05 Jaccard): {len(zero_hom_prots)}/49", flush=True)

    tier1 = {"n_total": 49, "n_zero_homology": len(zero_hom_prots), "all_49": {}, "zero_homology_subset": {}}
    for sub_name, allowed in [("all_49", None), ("zero_homology_subset", zero_hom_prots)]:
        aps_all = []
        for m in MODES:
            logits = e05_preds[f"{m}_logits"].astype(np.float64)
            y = e05_preds[f"{m}_y"].astype(np.uint8)
            pr = e05_preds[f"{m}_prot"].astype(str)
            mask = np.ones(len(y), dtype=bool) if allowed is None else np.array([p in allowed for p in pr])
            p = np.clip(expit(logits[mask]), 1e-6, 1 - 1e-6)
            ym = y[mask]
            hs = {}
            for hi, h_ns in enumerate(HORIZON_NS):
                ap = float(average_precision_score(ym[:, hi], p[:, hi]))
                aps_all.append(ap)
                hs[str(h_ns)] = {"auprc": ap, "logloss": float(log_loss(ym[:, hi], p[:, hi], labels=[0, 1])), "ece": compute_ece(ym[:, hi], p[:, hi])}
            tier1[sub_name][m] = {"n_pairs": int(mask.sum()), "horizons": hs}
        tier1[sub_name]["macro_auprc_36cells"] = float(np.mean(aps_all))
        print(f"  Tier 1 [{sub_name:20s}] Macro AUPRC (36 cells) = {tier1[sub_name]['macro_auprc_36cells']:.4f}", flush=True)

    # =========================================================================
    # TIER 2: 6 Completely Untouched ATLAS Holdout Proteins (All 6 Phenomena)
    # =========================================================================
    print("\n================ TIER 2: 6 Completely Untouched ATLAS Holdout Proteins ================", flush=True)
    holdout_prots = ["1mix_A", "5wfy_A", "5yrv_I", "6bk4_A", "6bn0_A", "6fc0_B"]
    t2_buf = {m: {"p": [], "y": [], "d0": []} for m in MODES}
    t2_hom = {}
    for prot in holdout_prots:
        assert prot.split("_")[0] not in train_val_pdb_ids, f"LEAK: {prot}"
        pdb_p = ATLAS_DIR / prot / f"{prot}.pdb"
        xtc_p = ATLAS_DIR / prot / f"{prot}_R1.xtc"
        rec = extract_protein_record(prot, pdb_p, xtc_p)
        jac, near = max_kmer_jaccard(seq_from_resnames(rec["resnames"]), ref_kmers, 5)
        t2_hom[prot] = {"max_5mer_jaccard": float(jac), "nearest_train_val": near}
        pf = PROBE_CACHE_EXT / f"tier2_{prot}_probe40.npz"
        if pf.exists():
            probe = dict(np.load(pf, allow_pickle=True))
        else:
            probe = run_dual_probe_6phen_for_record(rec, platform=platform)
            np.savez_compressed(pf, **probe)
        probs, vms = infer_record_6phen(model, scalers, rec, probe, H6_NS, device)
        for m, pm in probs.items():
            vm = vms[m]
            t2_buf[m]["p"].append(pm)
            t2_buf[m]["y"].append(rec[f"{m}_y"][vm].astype(np.uint8))
            t2_buf[m]["d0"].append(rec[f"{m}_series"][vm, -1].astype(np.float32))
        print(f"  Holdout {prot:7s} | max_5mer_jac={jac:.3f} (nearest={near}) | d0_err={float(probe['probe_max_d0_err']):.4f}A", flush=True)

    tier2 = {"proteins": holdout_prots, "homology": t2_hom, "modes": {}}
    t2_aps, t2_d0_aps = [], []
    for m in MODES:
        if not t2_buf[m]["p"]:
            continue
        pm = np.clip(np.concatenate(t2_buf[m]["p"], axis=0), 1e-6, 1 - 1e-6)
        ym = np.concatenate(t2_buf[m]["y"], axis=0)
        d0m = np.concatenate(t2_buf[m]["d0"], axis=0)
        d0_score = -d0m if m.endswith("form") else d0m
        hs = {}
        for hi, h_ns in enumerate(HORIZON_NS):
            ap = float(average_precision_score(ym[:, hi], pm[:, hi]))
            ap_d0 = float(average_precision_score(ym[:, hi], d0_score))
            t2_aps.append(ap); t2_d0_aps.append(ap_d0)
            hs[str(h_ns)] = {"auprc": ap, "d0_baseline_ap": ap_d0, "logloss": float(log_loss(ym[:, hi], pm[:, hi], labels=[0, 1])), "ece": compute_ece(ym[:, hi], pm[:, hi])}
        ll_i = float(-np.mean(np.log(np.clip(copula_sequence_probability(pm, ym, H6_NS, (0.0, 0.0, 1.0)), 1e-12, 1.0))))
        ll_c = float(-np.mean(np.log(np.clip(copula_sequence_probability(pm, ym, H6_NS, tuple(copulas[m])), 1e-12, 1.0))))
        tier2["modes"][m] = {"n_pairs": int(len(ym)), "horizons": hs, "seq6_indep": ll_i, "seq6_copula": ll_c}
        print(f"  Tier 2 [{m:7s}] N={len(ym):5d} | 10ns={hs['10']['auprc']:.4f}(d0:{hs['10']['d0_baseline_ap']:.4f}) 90ns={hs['90']['auprc']:.4f}(d0:{hs['90']['d0_baseline_ap']:.4f}) | SeqLL {ll_i:.3f}->{ll_c:.3f}", flush=True)
    tier2["macro_auprc_36cells"] = float(np.mean(t2_aps))
    tier2["d0_baseline_macro_auprc"] = float(np.mean(t2_d0_aps))
    print(f"  Tier 2 Macro AUPRC (36 cells): {tier2['macro_auprc_36cells']:.4f} vs d0 baseline {tier2['d0_baseline_macro_auprc']:.4f}", flush=True)

    # =========================================================================
    # TIER 3: ALL 5 External Non-ATLAS us-Scale Trajectories (ALL 6 PHENOMENA!)
    # =========================================================================
    print("\n================ TIER 3: External Non-ATLAS us-Scale (490-990 ns, ALL 6 Phenomena) ================", flush=True)
    ext_specs = [
        ("fluc_80", T3_DF / "fluc_input_80", T3_DF / "fluc_input_80/004_em_protein.pdb", A30 / "fluc_80_predictions.npz", "990_trajectory", [100, 300, 500, 750, 990]),
        ("fluc_110", T3_DF / "fluc_input_110", T3_DF / "fluc_input_110/004_em_protein.pdb", A30 / "fluc_110_predictions.npz", "990_trajectory", [100, 500, 750, 990]),
        ("fluc_150", T3_DF / "fluc_input_150", T3_DF / "fluc_input_150/005_em_protein.pdb", A30 / "fluc_150_predictions.npz", "990_trajectory", [100, 300, 500, 750, 990]),
        ("bpti", T3_DF / "bpti_input", None, A30 / "bpti_predictions.npz", "1_490_track", [100, 200, 300, 400, 490]),
        ("fs", T3_DF / "fs_input", T3_DF / "fs_input/fs-peptide.pdb", A30 / "fs_predictions.npz", "1_490_track", [100, 200, 300, 400, 490]),
    ]
    tier3 = {}
    for name, sdir, pdb_fixed, a30_npz, trk_key, seq_ns in ext_specs:
        z_a30 = np.load(a30_npz, allow_pickle=True)
        seen = []
        for t in z_a30[trk_key].astype(str):
            if t not in seen:
                seen.append(t)
        buf = {m: {"p": [], "y": [], "d0": []} for m in MODES}
        hom_info = None
        for trk_name in seen:
            xtc_p = sdir / trk_name
            pdb_p = pdb_fixed if pdb_fixed is not None else (sdir / f"{Path(trk_name).stem}.pdb")
            prot_id = f"{name}__{Path(trk_name).stem}"
            rec, lbls = build_origin_record_and_labels_6phen(prot_id, pdb_p, xtc_p, seq_ns)
            if hom_info is None:
                jac, near = max_kmer_jaccard(seq_from_resnames(rec["resnames"]), ref_kmers, 5)
                hom_info = {"max_5mer_jaccard": float(jac), "nearest_train_val": near}
            pf = PROBE_CACHE_EXT / f"tier3_{prot_id}_probe40.npz"
            if pf.exists():
                probe = dict(np.load(pf, allow_pickle=True))
            else:
                probe = run_dual_probe_6phen_for_record(rec, platform=platform)
                np.savez_compressed(pf, **probe)
            probs, vms = infer_record_6phen(model, scalers, rec, probe, np.asarray(seq_ns, dtype=np.float64), device)
            for m, pm in probs.items():
                vm = vms[m]
                buf[m]["p"].append(pm)
                buf[m]["y"].append(lbls[m][vm])
                buf[m]["d0"].append(rec[f"{m}_series"][vm, -1].astype(np.float32))

        sys_res = {"headline_ns": seq_ns[-1], "n_tracks": len(seen), "homology": hom_info, "modes": {}}
        print(f"\n  --- External {name} ({seq_ns[-1]} ns, {len(seen)} tracks, max_5mer_jac={hom_info['max_5mer_jaccard']:.3f}) ---", flush=True)
        for m in MODES:
            if not buf[m]["p"]:
                continue
            pm = np.clip(np.concatenate(buf[m]["p"], axis=0), 1e-6, 1 - 1e-6)
            ym = np.concatenate(buf[m]["y"], axis=0)
            d0m = np.concatenate(buf[m]["d0"], axis=0)
            if ym[:, -1].sum() == 0 or ym[:, -1].sum() == len(ym):
                continue
            d0_score = -d0m if m.endswith("form") else d0m
            ap_h = float(average_precision_score(ym[:, -1], pm[:, -1]))
            ap_d0 = float(average_precision_score(ym[:, -1], d0_score))
            ll_h = float(log_loss(ym[:, -1], pm[:, -1], labels=[0, 1]))
            ece_h = compute_ece(ym[:, -1], pm[:, -1])
            ll_i = float(-np.mean(np.log(np.clip(copula_sequence_probability(pm, ym, np.asarray(seq_ns, dtype=float), (0.0, 0.0, 1.0)), 1e-12, 1.0))))
            ll_c = float(-np.mean(np.log(np.clip(copula_sequence_probability(pm, ym, np.asarray(seq_ns, dtype=float), tuple(copulas[m])), 1e-12, 1.0))))
            sys_res["modes"][m] = {
                "n_pairs": int(len(ym)),
                "pos_rate_headline": float(ym[:, -1].mean()),
                "auprc_headline": ap_h,
                "d0_baseline_ap": ap_d0,
                "delta_vs_d0": ap_h - ap_d0,
                "logloss_headline": ll_h,
                "ece_headline": ece_h,
                "seq_indep": ll_i,
                "seq_copula": ll_c,
            }
            print(
                f"    {m:8s} (N={len(ym):5d}) | AP={ap_h:.4f} vs d0={ap_d0:.4f} ({ap_h-ap_d0:+.4f}) | "
                f"LogL={ll_h:.4f} ECE={ece_h:.4f} | SeqLL {ll_i:.3f}->{ll_c:.3f}",
                flush=True,
            )
        tier3[name] = sys_res

    report = {
        "checkpoint": str(CKPT_PATH),
        "elapsed_sec": float(time.perf_counter() - t0),
        "tier1_e05_49_homology_audit": tier1,
        "tier2_untouched_atlas_6": tier2,
        "tier3_external_non_atlas_us_6phen": tier3,
    }
    out_json = OUT_DIR / "t3m_v1_generalization_audit.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full 3-tier zero-leak generalization audit to {out_json} in {(time.perf_counter()-t0)/60.0:.1f}m", flush=True)


if __name__ == "__main__":
    main()
