"""T11M3: Compute Multi-Radius 3D SASA (0.6, 1.0, 1.4, 2.2, 3.5 A) + HSE-up/down + Exact Threshold Margins.

100% static 3D geometry from initial heavy-atom coordinates (ZERO MD, ZERO test leakage!).
Computes a 42-dim per-residue tensor `sasa_geom42` for every protein in train (1,060) + val (28) + e05_test (49).
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(r"d:\KineScope")
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
OUT_DIR = ROOT / "experiments" / "T11M3_MultiRadiusSASA"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = OUT_DIR / "sasa_geom42_cache.pt"

if str(T6M2_DIR) not in sys.path:
    sys.path.insert(0, str(T6M2_DIR))

from train_t6m2_pattern import load_t6m2_splits

# Standard 20 AA alphabetical order (matches heavy_res_id 0..19)
MAX_ASA_ARR = np.array([
    129.0, 274.0, 195.0, 193.0, 167.0,  # ALA, ARG, ASN, ASP, CYS
    225.0, 223.0, 104.0, 224.0, 197.0,  # GLN, GLU, GLY, HIS, ILE
    201.0, 236.0, 224.0, 240.0, 159.0,  # LEU, LYS, MET, PHE, PRO
    155.0, 172.0, 285.0, 263.0, 174.0,  # SER, THR, TRP, TYR, VAL
], dtype=np.float64)
VDW_BY_ELEM = np.array([1.70, 1.55, 1.52, 1.80, 1.80], dtype=np.float64)  # C, N, O, S, P
PROBE_RADII = (0.6, 1.0, 1.4, 2.2, 3.5)


def _fibonacci_sphere(n: int = 42) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


SPHERE_PTS = _fibonacci_sphere(42)


def compute_atom_sasa_multi_cuda(pos_np: np.ndarray, radii_np: np.ndarray, sphere_t: torch.Tensor, device: torch.device, probe_radii=PROBE_RADII) -> np.ndarray:
    """Fast CUDA-vectorized multi-radius Shrake-Rupley SASA. Returns (M, N_atoms) float64 numpy."""
    n_atoms = len(pos_np)
    pos = torch.from_numpy(pos_np.astype(np.float32)).to(device)        # (N, 3)
    rad = torch.from_numpy(radii_np.astype(np.float32)).to(device)      # (N,)
    out = torch.zeros((len(probe_radii), n_atoms), device=device, dtype=torch.float32)

    # Full pairwise distance matrix (N, N) — for N <= 5000 this is <= 100 MB
    dmat = torch.cdist(pos, pos)  # (N, N)
    dmat.fill_diagonal_(1e6)
    max_pr = max(probe_radii)
    r_max_sum = rad[:, None] + rad[None, :] + 2.0 * max_pr

    chunk = 128
    for s in range(0, n_atoms, chunk):
        e = min(s + chunk, n_atoms)
        p_c = pos[s:e]          # (B, 3)
        r_c = rad[s:e]          # (B,)
        # Find union of neighbor columns needed by this chunk
        any_nb = (dmat[s:e] < r_max_sum[s:e]).any(dim=0)
        nb_idx = torch.nonzero(any_nb, as_tuple=False).squeeze(-1)
        if nb_idx.numel() == 0:
            for k, pr in enumerate(probe_radii):
                out[k, s:e] = 4.0 * np.pi * ((r_c + pr) ** 2)
            continue
        p_nb = pos[nb_idx]      # (K, 3)
        r_nb = rad[nb_idx]      # (K,)
        self_mask = (torch.arange(s, e, device=device)[:, None] == nb_idx[None, :])  # (B, K)

        for k, pr in enumerate(probe_radii):
            r_c_ext = r_c + pr                                          # (B,)
            r_nb_ext = r_nb + pr                                        # (K,)
            pts = p_c[:, None, :] + r_c_ext[:, None, None] * sphere_t[None, :, :]  # (B, 42, 3)
            # Squared dist from each (B, 42) point to each (K) neighbor: (B, 42, K)
            # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
            pts_sq = (pts * pts).sum(dim=-1, keepdim=True)              # (B, 42, 1)
            nb_sq = (p_nb * p_nb).sum(dim=-1)[None, None, :]            # (1, 1, K)
            dist_sq = pts_sq + nb_sq - 2.0 * torch.matmul(pts, p_nb.T)  # (B, 42, K)
            occ = (dist_sq < (r_nb_ext * r_nb_ext)[None, None, :]) & (~self_mask[:, None, :])
            frac_exp = 1.0 - occ.any(dim=-1).float().mean(dim=-1)       # (B,)
            out[k, s:e] = 4.0 * np.pi * (r_c_ext ** 2) * frac_exp
    return out.cpu().numpy().astype(np.float64)


def compute_protein_sasa_geom42(item: dict, sphere_t: torch.Tensor, device: torch.device) -> tuple[str, torch.Tensor, float]:
    prot = item["protein"]
    n_res = int(item["n_res"])
    pos = item["heavy_pos"].numpy().astype(np.float64)
    elem = item["heavy_elem_id"].numpy().astype(np.int64).clip(0, 4)
    res_idx = item["heavy_res_idx"].numpy().astype(np.int64).clip(0, n_res - 1)
    res_id_atom = item["heavy_res_id"].numpy().astype(np.int64).clip(0, 19)
    ca_pos = item["ca_pos"].numpy().astype(np.float64)

    # Per-residue MAX_ASA
    res_aa = np.zeros(n_res, dtype=np.int64)
    res_aa[res_idx] = res_id_atom
    max_asa = np.maximum(MAX_ASA_ARR[res_aa], 1.0)
    radii = VDW_BY_ELEM[elem]

    # 1. Multi-radius SASA (5, N_atoms) -> per-residue rSASA (5, R)
    atom_sasa = compute_atom_sasa_multi_cuda(pos, radii, sphere_t, device, PROBE_RADII)
    rsasa_m = np.zeros((len(PROBE_RADII), n_res), dtype=np.float64)
    for k in range(len(PROBE_RADII)):
        rsasa_m[k] = np.bincount(res_idx, weights=atom_sasa[k], minlength=n_res) / max_asa

    r06, r10, r14, r22, r35 = rsasa_m[0], rsasa_m[1], rsasa_m[2], rsasa_m[3], rsasa_m[4]
    diff_micro = r06 - r14
    diff_neck = r14 - r22
    diff_cave = r14 - r35
    ratio_cave = r35 / (r14 + 0.05)

    # Verify accuracy of r14 against sasa_expose_res (< 0.25)
    exp_res = item["sasa_expose_res"].numpy() if "sasa_expose_res" in item else np.zeros(0, np.int64)
    match_acc = float((r14[exp_res] < 0.26).mean()) if len(exp_res) > 0 else 1.0

    # 2. CA distance matrices for 8A & 12A neighborhoods
    ca_d = np.linalg.norm(ca_pos[:, None, :] - ca_pos[None, :, :], axis=-1)
    nbr8 = (ca_d <= 8.0).astype(np.float64)
    nbr8_cnt = np.maximum(nbr8.sum(axis=1), 1.0)
    nbr12 = (ca_d <= 12.0).astype(np.float64)
    nbr12_cnt = np.maximum(nbr12.sum(axis=1), 1.0)

    loc8_m = (rsasa_m @ nbr8.T) / nbr8_cnt[None, :]  # (5, R)
    loc8_diff_micro = loc8_m[0] - loc8_m[2]
    loc8_diff_neck = loc8_m[2] - loc8_m[3]
    loc8_diff_cave = loc8_m[2] - loc8_m[4]

    loc12_14 = (r14 @ nbr12.T) / nbr12_cnt
    # 8A neighborhood std, min, max of r14
    r14_sq_loc8 = ((r14 ** 2) @ nbr8.T) / nbr8_cnt
    loc8_std = np.sqrt(np.maximum(r14_sq_loc8 - loc8_m[2] ** 2, 0.0))
    loc8_min = np.array([r14[nbr8[i] > 0.5].min() for i in range(n_res)], dtype=np.float64)
    loc8_max = np.array([r14[nbr8[i] > 0.5].max() for i in range(n_res)], dtype=np.float64)

    # 3. Exact Physical Threshold-Crossing Geometry
    loc_r0 = loc8_m[2]
    m_sasa = r14 - 0.25
    abs_m_sasa = np.abs(m_sasa)
    near_sasa = np.exp(-((abs_m_sasa / 0.08) ** 2))

    m_pock = loc_r0 - 0.30
    abs_m_pock = np.abs(m_pock)
    near_pock = np.exp(-((abs_m_pock / 0.08) ** 2))

    nbr_near_sasa = ((abs_m_sasa < 0.08).astype(np.float64) @ nbr8.T) / nbr8_cnt
    nbr_buried_frac = ((r14 < 0.25).astype(np.float64) @ nbr8.T) / nbr8_cnt
    nbr_mean_msasa = (m_sasa @ nbr8.T) / nbr8_cnt

    # 4. Half-Sphere Exposure (HSE-up / HSE-down) along CA -> residue centroid
    cnt_atom = np.maximum(np.bincount(res_idx, minlength=n_res).astype(np.float64), 1.0)
    res_com = np.column_stack([
        np.bincount(res_idx, weights=pos[:, c], minlength=n_res) / cnt_atom for c in range(3)
    ])
    u_vec = res_com - ca_pos
    u_norm = np.linalg.norm(u_vec, axis=-1, keepdims=True)
    u_vec = np.where(u_norm > 1e-3, u_vec / np.maximum(u_norm, 1e-6), 0.0)

    rel_ca = ca_pos[None, :, :] - ca_pos[:, None, :]  # (R, R, 3) vector i -> j
    dot_u = (rel_ca * u_vec[:, None, :]).sum(axis=-1)  # (R, R)
    m8_excl = (ca_d <= 8.0) & (ca_d > 1e-3)
    m12_excl = (ca_d <= 12.0) & (ca_d > 1e-3)
    hse8_up = (m8_excl & (dot_u > 0.0)).sum(axis=1).astype(np.float64) / 10.0
    hse8_dn = (m8_excl & (dot_u <= 0.0)).sum(axis=1).astype(np.float64) / 10.0
    hse12_up = (m12_excl & (dot_u > 0.0)).sum(axis=1).astype(np.float64) / 25.0
    hse12_dn = (m12_excl & (dot_u <= 0.0)).sum(axis=1).astype(np.float64) / 25.0
    hse8_ratio = hse8_up / (hse8_up + hse8_dn + 0.1)
    hse12_ratio = hse12_up / (hse12_up + hse12_dn + 0.1)

    # 5. Sidechain-tip vs backbone SASA & heavy-atom packing density
    atom_d_ca = np.linalg.norm(pos - ca_pos[res_idx], axis=-1)
    is_sc = (atom_d_ca > 2.0).astype(np.float64)
    is_bb = 1.0 - is_sc
    a14_norm = atom_sasa[2] / (4.0 * np.pi * ((radii + 1.4) ** 2))  # per-atom fractional exposure [0, 1]
    sc_cnt = np.maximum(np.bincount(res_idx, weights=is_sc, minlength=n_res), 1.0)
    bb_cnt = np.maximum(np.bincount(res_idx, weights=is_bb, minlength=n_res), 1.0)
    sc_sasa_mean = np.bincount(res_idx, weights=a14_norm * is_sc, minlength=n_res) / sc_cnt
    bb_sasa_mean = np.bincount(res_idx, weights=a14_norm * is_bb, minlength=n_res) / bb_cnt
    sc_sasa_max = np.zeros(n_res, dtype=np.float64)
    np.maximum.at(sc_sasa_max, res_idx, a14_norm * is_sc)

    # Heavy-atom packing density around res_com at 5A, 8A, 12A (excluding own residue)
    tree_h = cKDTree(pos)
    pack5 = np.array([len(nb) for nb in tree_h.query_ball_point(res_com, 5.0)], dtype=np.float64)
    pack8 = np.array([len(nb) for nb in tree_h.query_ball_point(res_com, 8.0)], dtype=np.float64)
    pack12 = np.array([len(nb) for nb in tree_h.query_ball_point(res_com, 12.0)], dtype=np.float64)
    pack5 = np.maximum(pack5 - cnt_atom, 0.0) / 20.0
    pack8 = np.maximum(pack8 - cnt_atom, 0.0) / 80.0
    pack12 = np.maximum(pack12 - cnt_atom, 0.0) / 250.0

    feat = np.column_stack([
        r06, r10, r14, r22, r35,                         # 5
        diff_micro, diff_neck, diff_cave, ratio_cave,    # 4 -> 9
        loc8_m[0], loc8_m[1], loc8_m[2], loc8_m[3], loc8_m[4],  # 5 -> 14
        loc8_diff_micro, loc8_diff_neck, loc8_diff_cave,  # 3 -> 17
        loc12_14, loc8_std, loc8_min, loc8_max,          # 4 -> 21
        m_sasa, abs_m_sasa, near_sasa,                   # 3 -> 24
        m_pock, abs_m_pock, near_pock,                   # 3 -> 27
        nbr_near_sasa, nbr_buried_frac, nbr_mean_msasa,  # 3 -> 30
        hse8_up, hse8_dn, hse12_up, hse12_dn, hse8_ratio, hse12_ratio,  # 6 -> 36
        sc_sasa_mean, sc_sasa_max, bb_sasa_mean,         # 3 -> 39
        pack5, pack8, pack12,                            # 3 -> 42
    ]).astype(np.float32)
    assert feat.shape == (n_res, 42)
    return prot, torch.from_numpy(np.nan_to_num(feat, nan=0.0, posinf=2.0, neginf=-2.0)), match_acc


def main() -> None:
    if CACHE_PATH.exists():
        print(f"Cache already exists: {CACHE_PATH}")
        return
    t0 = time.perf_counter()
    print("=== T11M3: Building Multi-Radius 3D SASA + HSE + Threshold-Margin Cache (42-dim) ===", flush=True)
    train_raw, _, val_raw, _, test_raw, _, _ = load_t6m2_splits(need_train=True)
    all_items = train_raw + val_raw + test_raw
    print(f"Total proteins: {len(all_items)} (train={len(train_raw)}, val={len(val_raw)}, test={len(test_raw)})", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sphere_t = torch.from_numpy(SPHERE_PTS.astype(np.float32)).to(device)
    cache = {}
    accs = []
    with torch.no_grad():
        for idx, it in enumerate(all_items, 1):
            prot, feat, acc = compute_protein_sasa_geom42(it, sphere_t, device)
            cache[prot] = feat
            accs.append(acc)
            if idx % 200 == 0 or idx == len(all_items):
                print(f"  [{idx}/{len(all_items)}] elapsed={time.perf_counter()-t0:.1f}s mean_r14_match={np.mean(accs):.4f}", flush=True)

    torch.save(cache, CACHE_PATH)
    mb = CACHE_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved {CACHE_PATH} ({mb:.1f} MB) in {time.perf_counter()-t0:.1f}s! Mean r14 threshold match={np.mean(accs):.4f}", flush=True)


if __name__ == "__main__":
    main()
