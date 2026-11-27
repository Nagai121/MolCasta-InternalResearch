"""MolCasta T3M-v1 — Standalone Single-PDB CLI Predictor for ALL 6 Phenomena.

Usage:
  python predict_pdb.py input.pdb --ckpt molcasta_t3m_v1.pt --times 1 10 30 90 500 --out pred.npz

Takes ANY single protein PDB structure, runs the Dedicated Dual-Probe MD Engine,
predicts calibrated formation/dissociation probabilities for all 6 phenomena
(hb_form, hb_diss, ct_form, ct_diss, sb_form, sb_diss) at any requested horizon(s),
and outputs exact 4-state adjacent transition distributions via the phenomenon-specific
2-component time-decay copula.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from scipy.special import expit
import torch

from common_rod import (
    MODES,
    build_heavy_atom_graph_data,
    compute_hb_static20,
    compute_res_static10,
    mic_dist,
    parse_topology,
)
from model_t3m_v1 import MolCastaT3Mv1, build_ctx_features, build_sparse_radius_graph, copula_pair_states
from molcasta_probe_md_6phen import pick_openmm_platform, run_dual_probe_6phen_for_record


def build_single_pdb_record(pdb_path: Path) -> dict:
    topo = parse_topology(pdb_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u = mda.Universe(str(pdb_path))
    p0 = u.atoms.positions.astype(np.float64)
    g = build_heavy_atom_graph_data(u, p0, topo)
    orig_to_heavy = g["orig_to_heavy"]
    orig_u_res, orig_aname = {}, {}
    for u_ri, res in enumerate(u.residues):
        for a in res.atoms:
            orig_u_res[int(a.index)] = u_ri
            orig_aname[int(a.index)] = a.name.strip()

    rec = {
        "protein": np.array(pdb_path.stem),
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

    # HB form & diss
    da, ac = topo["donors"], topo["acceptors"]
    d_at, d_res = da[:, 0], da[:, 1]
    a_at, a_res = ac[:, 0], ac[:, 1]
    dd0 = mic_dist(p0[d_at[:, None]], p0[a_at[None, :]], None)
    diff_res = d_res[:, None] != a_res[None, :]
    for m, mask in (("hb_form", (dd0 > 3.5) & (dd0 <= 6.0) & diff_res), ("hb_diss", (dd0 <= 3.5) & diff_res)):
        ii, jj = np.where(mask)
        a, b = d_at[ii], a_at[jj]
        rec[f"{m}_X"] = compute_hb_static20(p0, None, topo, ii, jj, dd0).astype(np.float32)
        rec[f"{m}_pair"] = np.column_stack([a, b]).astype(np.int32) if len(a) else np.zeros((0, 2), dtype=np.int32)
        rec[f"{m}_pair_heavy"] = np.column_stack([[orig_to_heavy[int(x)] for x in a], [orig_to_heavy[int(x)] for x in b]]).astype(np.int32) if len(a) else np.zeros((0, 2), dtype=np.int32)
        rec[f"{m}_pair_u_res"] = np.column_stack([[orig_u_res[int(x)] for x in a], [orig_u_res[int(x)] for x in b]]).astype(np.int32) if len(a) else np.zeros((0, 2), dtype=np.int32)
        rec[f"{m}_pair_aname"] = np.column_stack([[orig_aname[int(x)] for x in a], [orig_aname[int(x)] for x in b]]) if len(a) else np.zeros((0, 2), dtype="<U4")
        rec[f"{m}_series"] = dd0[ii, jj][:, None].astype(np.float32) if len(a) else np.zeros((0, 1), dtype=np.float32)

    # CT form & diss (|i-j| >= 6)
    n_res = topo["n_res"]
    heavy_by_res = topo["heavy_by_res"]
    ct_f_p, ct_f_d, ct_f_h = [], [], []
    ct_d_p, ct_d_d, ct_d_h = [], [], []
    for r1 in range(n_res):
        h1 = heavy_by_res[r1]
        p1 = p0[h1]
        for r2 in range(r1 + 6, n_res):
            h2 = heavy_by_res[r2]
            diff = p1[:, None, :] - p0[h2][None, :, :]
            dm = np.sqrt((diff * diff).sum(axis=-1))
            fi = int(np.argmin(dm))
            i1, i2 = divmod(fi, len(h2))
            d_min = float(dm[i1, i2])
            if 4.5 < d_min <= 7.0:
                ct_f_p.append((r1, r2))
                ct_f_d.append(d_min)
                ct_f_h.append((orig_to_heavy[int(h1[i1])], orig_to_heavy[int(h2[i2])]))
            elif d_min <= 4.5:
                ct_d_p.append((r1, r2))
                ct_d_d.append(d_min)
                ct_d_h.append((orig_to_heavy[int(h1[i1])], orig_to_heavy[int(h2[i2])]))
    for m, pl, dl, hl in (("ct_form", ct_f_p, ct_f_d, ct_f_h), ("ct_diss", ct_d_p, ct_d_d, ct_d_h)):
        pa = np.asarray(pl, dtype=np.int32).reshape(-1, 2)
        da_arr = np.asarray(dl, dtype=np.float32)
        rec[f"{m}_pair"] = pa
        rec[f"{m}_pair_heavy"] = np.asarray(hl, dtype=np.int32).reshape(-1, 2)
        rec[f"{m}_X"] = compute_res_static10(p0, None, topo, pa, da_arr, m).astype(np.float32)
        rec[f"{m}_series"] = da_arr[:, None] if len(da_arr) else np.zeros((0, 1), dtype=np.float32)

    # SB form & diss
    pos_g, neg_g = topo["pos_groups"], topo["neg_groups"]
    sb_f_p, sb_f_d, sb_d_p, sb_d_d = [], [], [], []
    for r1, a1 in pos_g:
        for r2, a2 in neg_g:
            if r1 == r2:
                continue
            diff = p0[a1][:, None, :] - p0[a2][None, :, :]
            d_min = float(np.sqrt((diff * diff).sum(axis=-1)).min())
            if 4.0 < d_min <= 7.5:
                sb_f_p.append((r1, r2))
                sb_f_d.append(d_min)
            elif d_min <= 4.0:
                sb_d_p.append((r1, r2))
                sb_d_d.append(d_min)
    for m, pl, dl in (("sb_form", sb_f_p, sb_f_d), ("sb_diss", sb_d_p, sb_d_d)):
        pa = np.asarray(pl, dtype=np.int32).reshape(-1, 2)
        da_arr = np.asarray(dl, dtype=np.float32)
        rec[f"{m}_pair"] = pa
        rec[f"{m}_X"] = compute_res_static10(p0, None, topo, pa, da_arr, m).astype(np.float32)
        rec[f"{m}_series"] = da_arr[:, None] if len(da_arr) else np.zeros((0, 1), dtype=np.float32)
    return rec


@torch.no_grad()
def predict_pdb(pdb_path: Path, ckpt_path: Path, times_ns: list[float], out_path: Path):
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    platform = pick_openmm_platform()

    rec = build_single_pdb_record(pdb_path)
    probe = run_dual_probe_6phen_for_record(rec, platform=platform)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = MolCastaT3Mv1(hidden_dim=ck["hidden_dim"], n_layers=ck["n_layers"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    scalers = ck["scalers"]
    copulas = ck["copulas"]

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

    for m in MODES:
        if len(rec[f"{m}_pair"]) == 0:
            continue
        vm = probe[f"{m}_s1_valid"].astype(bool)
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

    times_arr = np.asarray(times_ns, dtype=np.float64)
    out = model.forward_protein(batch, query_horizons_ns=times_arr, apply_stage3=True)

    dump = {"horizons_ns": times_arr, "protein": np.array(pdb_path.stem)}
    summary = {"protein": pdb_path.stem, "n_res": n_res, "horizons_ns": times_ns, "elapsed_s": float(time.perf_counter() - t0), "modes": {}}
    for m, pred in out.items():
        probs = expit(pred["logits"].float().cpu().numpy())
        dump[f"{m}_probs"] = probs.astype(np.float32)
        dump[f"{m}_pair"] = rec[f"{m}_pair"][probe[f"{m}_s1_valid"].astype(bool)]
        if len(times_arr) >= 2:
            dump[f"{m}_transitions"] = copula_pair_states(probs[:, :-1], probs[:, 1:], np.diff(times_arr), tuple(copulas[m])).astype(np.float32)
        summary["modes"][m] = {"n_candidates": int(len(probs)), "mean_prob_by_horizon": [float(x) for x in probs.mean(axis=0)]}

    np.savez_compressed(out_path, **dump)
    out_path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Predicted all 6 phenomena for {pdb_path.name} in {summary['elapsed_s']:.1f}s -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdb", type=Path)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--times", type=float, nargs="+", default=[1, 5, 10, 30, 50, 90])
    ap.add_argument("--out", type=Path, default=Path("molcasta_pred.npz"))
    args = ap.parse_args()
    predict_pdb(args.pdb, args.ckpt, args.times, args.out)


if __name__ == "__main__":
    main()
