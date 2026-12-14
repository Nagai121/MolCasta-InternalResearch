"""T12M9: Local Coordinate Frame Full Heavy-Atom RMSD Benchmark (8 T7M5 proteins, 10/50/100 ns, 3 MD replicas).

Explicit Local Coordinate Frame Definitions for All Heavy Atoms:
  1. Local 10A Spatial-Neighborhood Heavy-Atom Patch Frame (`Local10_Heavy_RMSD`):
     - For each residue i, collect all heavy atoms belonging to residues j with d_0(CA_i, CA_j) <= 10.0 A.
     - Apply uniform-weight Kabsch superposition (det R = +1) on the heavy atoms of that 10A patch.
     - Measure:
         (a) `Local10_Patch_Heavy_RMSD` (A): RMSD over all heavy atoms in the 10A patch.
         (b) `Local10_Center_Heavy_RMSD` (A): RMSD of residue i's own heavy atoms inside its aligned 10A neighborhood.
         (c) `Local10_Center_SC_RMSD` (A): RMSD of residue i's sidechain heavy atoms inside its aligned 10A neighborhood.
  2. Intra-Residue Backbone (N-CA-C) Local Frame (`IntraRes_SC_RMSD`, A):
     - Align residue i's own backbone (N, CA, C) to ground truth -> pure internal sidechain rotamer RMSD (A).
  3. Local 8A Heavy-Atom Pairwise Distance MAE (`Local8_Heavy_DistMAE`, A):
     - MAE of heavy-atom distances for atom pairs in different residues (|res_a - res_b| >= 2) with d_0 <= 8.0 A.
  4. FLUDEC All-Heavy-Atom Domain Decomposition (`FLUDEC_Heavy_Internal_A`, `FLUDEC_Heavy_Rigid_A`):
     - Contact-tree domain partition projected onto all heavy atoms via `decomp_lib.fludec_accounting`.

Compares: Static_X0, MD_Replicas (physical limit), T12M6_RawLifted, T12M6_OpenMM_Mean, T12M6_OpenMM_MinK3.
"""
from __future__ import annotations

import glob
import json
import sys
import time
import warnings
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import torch

warnings.filterwarnings("ignore")

ROOT = Path(r"d:\KineScope")
T12_DIR = ROOT / "experiments" / "T12_ShrimpBack_Iterative"
T6M2_DIR = ROOT / "experiments" / "T6M2_FlashGuidanceGen"
T10M4_DIR = ROOT / "experiments" / "T10M4_ESM650M_U25"
T11M2_DIR = ROOT / "experiments" / "T11M2_Res7_CausalGraph"
T11M3_DIR = ROOT / "experiments" / "T11M3_MultiRadiusSASA"
SB_COORD = T12_DIR / "shrimpback_ref" / "coordinate" / "impl"
SB_EXT = T12_DIR / "shrimpback_ref" / "coordinate" / "extension" / "impl"
for _p in (T12_DIR, T6M2_DIR, SB_COORD, SB_EXT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import coordlib
import decomp_lib
from train_t6m2_pattern import KNOTS16, linear_interp_weights
from t12m1_extract_and_audit import HORIZONS_NS
from t12m4_collective_domain_gen import compute_anm_modes_np
from t12m6_molcasta_to_shrimpback import MolCastaCoupledDomainNet, N_MODES, extract_molcasta_cond_all_horizons
from t12m8_angstrom_benchmark import kabsch_align, pairwise_dist_matrix

T7M5_PROTS = ["6h49_A", "6in7_A", "6gus_A", "6h86_A", "6e7e_A", "6d7y_A", "6jpt_A", "6kty_A"]
EVAL_H_IDX = [(3, "10ns", 10.0), (5, "50ns", 50.0), (6, "100ns", 100.0)]


def extract_heavy_full(pdir: Path, pid: str) -> dict:
    pdb = pdir / f"{pid}.pdb"
    sel_str = "protein and not name H* and not name 1H* and not name 2H* and not name 3H*"
    u0 = mda.Universe(str(pdb))
    hv0 = u0.select_atoms(sel_str)
    names = np.array([a.name for a in hv0])
    res_idx = np.array([a.resindex for a in hv0], dtype=np.int64)
    # Normalize res_idx to 0..R-1
    uniq_r, res_idx = np.unique(res_idx, return_inverse=True)
    n_res = len(uniq_r)
    ca_mask = (names == "CA")
    bb_mask = np.isin(names, ["N", "CA", "C", "O"])
    sc_mask = ~bb_mask
    x0_hv = hv0.positions.astype(np.float64).copy()

    # Precompute per-residue N, CA, C indices & sidechain indices
    res_bb3, res_sc, res_all = [], [], []
    for r in range(n_res):
        rm = np.where(res_idx == r)[0]
        res_all.append(rm)
        r_names = names[rm]
        idx_n = rm[r_names == "N"]
        idx_ca = rm[r_names == "CA"]
        idx_c = rm[r_names == "C"]
        if len(idx_n) == 1 and len(idx_ca) == 1 and len(idx_c) == 1:
            res_bb3.append(np.array([idx_n[0], idx_ca[0], idx_c[0]], dtype=np.int64))
        else:
            res_bb3.append(None)
        res_sc.append(rm[sc_mask[rm]])

    reps = []
    for r in (1, 2, 3):
        u = mda.Universe(str(pdb), str(pdir / f"{pid}_R{r}.xtc"))
        hv = u.select_atoms(sel_str)
        n_f = len(u.trajectory)
        coords = []
        for _, _, h_ns in EVAL_H_IDX:
            fi = min(n_f - 1, int(round((h_ns / 100.0) * (n_f - 1))))
            u.trajectory[fi]
            coords.append(hv.positions.astype(np.float64).copy())
        reps.append(np.stack(coords, axis=0))

    return {
        "x0_hv": x0_hv, "n_res": n_res, "res_idx": res_idx,
        "ca_mask": ca_mask, "sc_mask": sc_mask,
        "res_bb3": res_bb3, "res_sc": res_sc, "res_all": res_all,
        "reps_hv": np.stack(reps, axis=0),  # (3_rep, 3_h, N_hv, 3)
        "pdb_path": str(pdb),
    }


def lift_raw_and_openmm(pdb_path: str, ca_pred_list: list[np.ndarray], ff, pname: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return BOTH raw rigid-residue lifted heavy atoms AND 100-iter OpenMM minimized heavy atoms."""
    pdb = app.PDBFile(pdb_path)
    mod = app.Modeller(pdb.topology, pdb.positions)
    mod.delete([a for a in mod.topology.atoms() if a.element == app.element.hydrogen])
    mod.addHydrogens(ff, pH=7.0)

    pos_nm = np.array([[p.x, p.y, p.z] for p in mod.positions.value_in_unit(unit.nanometer)], dtype=np.float64)
    hv_atoms = [a for a in mod.topology.atoms() if a.element != app.element.hydrogen]
    hv_idx = [a.index for a in hv_atoms]
    ca_atoms = [a for a in mod.topology.atoms() if a.name == "CA"]
    ca0_A = pos_nm[[a.index for a in ca_atoms]] * 10.0
    w = np.ones(len(ca0_A), dtype=np.float64) / len(ca0_A)

    sys_mm = ff.createSystem(mod.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
    sim = app.Simulation(mod.topology, sys_mm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName(pname))

    raw_list, min_list = [], []
    for ca_pred in ca_pred_list:
        R = coordlib.kabsch(ca_pred.astype(np.float64), ca0_A, w)[0]
        ca_al = (ca_pred.astype(np.float64) - ca_pred.mean(0)) @ R.T + ca0_A.mean(0)
        d_nm = (ca_al - ca0_A) / 10.0
        p_sh = pos_nm.copy()
        for ri, res in enumerate(mod.topology.residues()):
            if ri < len(d_nm):
                for a in res.atoms():
                    p_sh[a.index] += d_nm[ri]
        raw_list.append((p_sh[hv_idx] * 10.0).copy())

        sim.context.setPositions([mm.Vec3(*p) for p in p_sh] * unit.nanometer)
        sim.minimizeEnergy(maxIterations=100)
        pos_rel = np.array([[p.x, p.y, p.z] for p in sim.context.getState(getPositions=True).getPositions().value_in_unit(unit.nanometer)]) * 10.0
        min_list.append(pos_rel[hv_idx])
    return raw_list, min_list


def eval_local_heavy_pair(
    P_hv: np.ndarray,
    Y_hv: np.ndarray,
    hv_patches: list[np.ndarray],
    hv_center_in_patch: list[np.ndarray],
    hv_sc_in_patch: list[np.ndarray],
    res_bb3: list,
    res_sc: list[np.ndarray],
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    hv_part,
) -> dict:
    """Compute Global & Local-Frame Full Heavy-Atom RMSD (A) + Local 8A Heavy Dist MAE + FLUDEC Heavy (A)."""
    N_hv = len(P_hv)
    w_hv = np.ones(N_hv, dtype=np.float64) / N_hv

    # 0. Global All-Heavy-Atom Kabsch RMSD (reference)
    _, glob_hv_rmsd = kabsch_align(P_hv, Y_hv)

    # 1. Local 10A Spatial-Neighborhood Heavy-Atom Patch RMSD
    p_hv_vals, c_hv_vals, c_sc_vals = [], [], []
    for r_i, idx in enumerate(hv_patches):
        if len(idx) < 8:
            continue
        p_sub, y_sub = P_hv[idx], Y_hv[idx]
        p_al, patch_rmsd = kabsch_align(p_sub, y_sub)
        p_hv_vals.append(patch_rmsd)
        c_pos = hv_center_in_patch[r_i]
        c_hv_vals.append(float(np.sqrt(np.mean(((p_al[c_pos] - y_sub[c_pos]) ** 2).sum(axis=-1)))))
        sc_pos = hv_sc_in_patch[r_i]
        if len(sc_pos) > 0:
            c_sc_vals.append(float(np.sqrt(np.mean(((p_al[sc_pos] - y_sub[sc_pos]) ** 2).sum(axis=-1)))))

    # 2. Intra-Residue Backbone (N-CA-C) Frame Sidechain RMSD (pure rotamer!)
    intra_sc_vals = []
    for bb3, sc_idx in zip(res_bb3, res_sc):
        if bb3 is None or len(sc_idx) == 0:
            continue
        w3 = np.ones(3, dtype=np.float64) / 3.0
        R = coordlib.kabsch(P_hv[bb3], Y_hv[bb3], w3)[0]
        p_c = P_hv[bb3].mean(axis=0)
        y_c = Y_hv[bb3].mean(axis=0)
        p_sc_al = (P_hv[sc_idx] - p_c) @ R.T + y_c
        intra_sc_vals.append(float(np.sqrt(np.mean(((p_sc_al - Y_hv[sc_idx]) ** 2).sum(axis=-1)))))

    # 3. Local 8A Heavy-Atom Pairwise Distance MAE (inter-residue |ri-rj|>=2, d0<=8A)
    dP = np.linalg.norm(P_hv[pair_i] - P_hv[pair_j], axis=-1)
    dY = np.linalg.norm(Y_hv[pair_i] - Y_hv[pair_j], axis=-1)
    loc8_dmae = float(np.mean(np.abs(dP - dY))) if len(pair_i) > 0 else 0.0

    # 4. FLUDEC All-Heavy-Atom Decomposition (internal vs rigid domain, A)
    fl = decomp_lib.fludec_accounting(P_hv, Y_hv, w_hv, hv_part)
    fl_int = float(np.sqrt(max(float(fl["lf_energy"]), 0.0)))
    fl_rig = float(np.sqrt(max(float(fl["df_energy"]), 0.0)))

    return {
        "global_heavy_rmsd_A": glob_hv_rmsd,
        "local10_patch_heavy_rmsd_A": float(np.mean(p_hv_vals)),
        "local10_center_heavy_rmsd_A": float(np.mean(c_hv_vals)),
        "local10_center_sc_rmsd_A": float(np.mean(c_sc_vals)) if c_sc_vals else 0.0,
        "intra_res_bb_sc_rmsd_A": float(np.mean(intra_sc_vals)) if intra_sc_vals else 0.0,
        "local8_heavy_dist_mae_A": loc8_dmae,
        "fludec_heavy_internal_A": fl_int,
        "fludec_heavy_rigid_A": fl_rig,
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(20261903); np.random.seed(20261903)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = torch.load(T12_DIR / "t12m6_e05_coupled_dataset.pt", map_location="cpu", weights_only=False)
    test_map = {it["protein"]: it for it in ds["test"]}
    xtc_dirs = {Path(p).parent.name: Path(p).parent for p in glob.glob(r"d:\KineScope\experiments\shared_data\**\*.xtc", recursive=True)}

    m_mc = MolCastaCoupledDomainNet(d=128, n_modes=N_MODES, d_z=32, cond_dim=110, use_molcasta=True, dropout=0.0).to(dev).eval()
    m_mc.load_state_dict(torch.load(T12_DIR / "T12M6_MolCastaCoupled.pt", map_location="cpu", weights_only=False)["state_dict"])

    k16_te = torch.load(T11M2_DIR / "k16_causal_test.pt", map_location="cpu", weights_only=False)
    esm_d = torch.load(T10M4_DIR / "esm2_650m_1d2d_cache.pt", map_location="cpu", weights_only=False)
    sasa42_d = torch.load(T11M3_DIR / "sasa_geom42_cache.pt", map_location="cpu", weights_only=False)
    ih_mat = linear_interp_weights(np.asarray(HORIZONS_NS, dtype=np.float64), KNOTS16)

    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    plats = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    pname = "CUDA" if "CUDA" in plats else ("OpenCL" if "OpenCL" in plats else "CPU")
    print(f"=== T12M9: Local Coordinate Frame Full Heavy-Atom RMSD Benchmark (8 T7M5 proteins, OpenMM={pname}) ===", flush=True)

    METHODS = ["Static_X0", "MD_Replicas", "T12M6_RawLifted_Mean", "T12M6_OpenMM_Mean", "T12M6_OpenMM_MinK3"]
    per_h = {m: {lbl: [] for _, lbl, _ in EVAL_H_IDX} for m in METHODS}
    K = 3

    for pid in T7M5_PROTS:
        tp = time.perf_counter()
        hv = extract_heavy_full(xtc_dirs[pid], pid)
        it = test_map[pid]
        n_res = hv["n_res"]
        x0_hv = hv["x0_hv"]
        x0_ca = x0_hv[hv["ca_mask"]]
        d0_ca = pairwise_dist_matrix(x0_ca)

        # Build 10A heavy-atom patches per residue
        hv_patches, hv_c_in_p, hv_sc_in_p = [], [], []
        for r in range(n_res):
            nbr_res = np.where(d0_ca[r] <= 10.0)[0]
            p_atoms = np.concatenate([hv["res_all"][nr] for nr in nbr_res])
            hv_patches.append(p_atoms)
            # Find indices of central residue r's heavy atoms & sidechain atoms inside p_atoms
            c_mask = (hv["res_idx"][p_atoms] == r)
            hv_c_in_p.append(np.where(c_mask)[0])
            hv_sc_in_p.append(np.where(c_mask & hv["sc_mask"][p_atoms])[0])

        # Local 8A inter-residue heavy-atom pairs (|ri-rj|>=2, d0<=8A)
        d0_hv = pairwise_dist_matrix(x0_hv)
        r_diff = np.abs(hv["res_idx"][:, None] - hv["res_idx"][None, :])
        tri_u = np.triu(np.ones((len(x0_hv), len(x0_hv)), dtype=bool), k=1)
        pair_i, pair_j = np.where(tri_u & (r_diff >= 2) & (d0_hv <= 8.0))

        # FLUDEC heavy-atom domain partition (lift CA contact-tree partition to heavy atoms!)
        w_ca = np.ones(n_res, dtype=np.float64) / n_res
        tree_ca = decomp_lib.build_contact_tree(x0_ca, w=w_ca, cutoff=8.0)
        part_ca = decomp_lib.partition_by_size(tree_ca, max_size=max(20, n_res // 4))
        # Map each domain's residue indices -> heavy atom indices
        hv_part = [np.concatenate([hv["res_all"][r] for r in dom]).astype(np.int64) for dom in part_ca]

        # Predict K=3 CA samples at 10, 50, 100 ns -> lift Raw + OpenMM Minimize
        mc_all = extract_molcasta_cond_all_horizons(pid, int(it["n_res"]), k16_te[pid], esm_d, sasa42_d, ih_mat).to(dev)
        m0_np, isq0_np = compute_anm_modes_np(it["x0"].numpy().astype(np.float64), N_MODES)
        m0, isq0 = torch.from_numpy(m0_np).to(dev), torch.from_numpy(isq0_np).to(dev)

        ca_preds_flat = []
        with torch.no_grad():
            for ti, _, _ in EVAL_H_IDX:
                px = m_mc(it["x0"].to(dev), it["aa_ids"].to(dev), m0, isq0, dt_ns=HORIZONS_NS[ti], mc_cond=mc_all[ti], n_samples=K, stochastic=True).cpu().numpy()
                for k in range(K):
                    ca_preds_flat.append(px[k])

        raw_flat, min_flat = lift_raw_and_openmm(hv["pdb_path"], ca_preds_flat, ff, pname)
        raw_hv = np.stack(raw_flat, axis=0).reshape(3, K, len(x0_hv), 3)
        min_hv = np.stack(min_flat, axis=0).reshape(3, K, len(x0_hv), 3)

        def _md(lst):
            return {k: float(np.mean([x[k] for x in lst])) for k in lst[0]}

        for hi, (_, lbl, _) in enumerate(EVAL_H_IDX):
            Y_h = hv["reps_hv"][:, hi]  # (3, N_hv, 3)
            st_l = [eval_local_heavy_pair(x0_hv, Y_h[r], hv_patches, hv_c_in_p, hv_sc_in_p, hv["res_bb3"], hv["res_sc"], pair_i, pair_j, hv_part) for r in range(3)]
            md_l = [eval_local_heavy_pair(Y_h[i], Y_h[j], hv_patches, hv_c_in_p, hv_sc_in_p, hv["res_bb3"], hv["res_sc"], pair_i, pair_j, hv_part) for i in range(3) for j in range(i + 1, 3)]
            raw_l, min_l, min_best = [], [], []
            for r in range(3):
                for k in range(K):
                    raw_l.append(eval_local_heavy_pair(raw_hv[hi, k], Y_h[r], hv_patches, hv_c_in_p, hv_sc_in_p, hv["res_bb3"], hv["res_sc"], pair_i, pair_j, hv_part))
                cands = [eval_local_heavy_pair(min_hv[hi, k], Y_h[r], hv_patches, hv_c_in_p, hv_sc_in_p, hv["res_bb3"], hv["res_sc"], pair_i, pair_j, hv_part) for k in range(K)]
                min_l.extend(cands)
                min_best.append(min(cands, key=lambda d: d["local10_patch_heavy_rmsd_A"]))

            per_h["Static_X0"][lbl].append(_md(st_l))
            per_h["MD_Replicas"][lbl].append(_md(md_l))
            per_h["T12M6_RawLifted_Mean"][lbl].append(_md(raw_l))
            per_h["T12M6_OpenMM_Mean"][lbl].append(_md(min_l))
            per_h["T12M6_OpenMM_MinK3"][lbl].append(_md(min_best))

        print(f"  [{pid}] done in {time.perf_counter()-tp:.1f}s (N_hv={len(x0_hv)})", flush=True)

    out = {"horizons": {}, "mean_all_3_horizons": {}}
    for _, lbl, _ in EVAL_H_IDX:
        out["horizons"][lbl] = {}
        print(f"\n=== Horizon t = {lbl} (8 T7M5 proteins, All-Heavy-Atom Local & Global, Angstrom) ===", flush=True)
        for m in METHODS:
            keys = list(per_h[m][lbl][0].keys())
            d = {k: round(float(np.mean([x[k] for x in per_h[m][lbl]])), 4) for k in keys}
            out["horizons"][lbl][m] = d
            print(
                f"  [{m:22s}] GlobHv={d['global_heavy_rmsd_A']:.3f} | Loc10_PatchHv={d['local10_patch_heavy_rmsd_A']:.3f} "
                f"Loc10_CenHv={d['local10_center_heavy_rmsd_A']:.3f} Loc10_CenSC={d['local10_center_sc_rmsd_A']:.3f} "
                f"| IntraBB_SC={d['intra_res_bb_sc_rmsd_A']:.3f} | Loc8_HvDistMAE={d['local8_heavy_dist_mae_A']:.3f} "
                f"| FLUDEC_Hv(int/rig)={d['fludec_heavy_internal_A']:.3f}/{d['fludec_heavy_rigid_A']:.3f}",
                flush=True,
            )

    print("\n=== MEAN ACROSS 10, 50, 100 ns (8 T7M5 proteins, All-Heavy-Atom, Angstrom) ===", flush=True)
    for m in METHODS:
        keys = list(out["horizons"]["10ns"][m].keys())
        d = {k: round(float(np.mean([out["horizons"][lbl][m][k] for _, lbl, _ in EVAL_H_IDX])), 4) for k in keys}
        out["mean_all_3_horizons"][m] = d
        print(
            f"  [{m:22s}] GlobHv={d['global_heavy_rmsd_A']:.3f} | Loc10_PatchHv={d['local10_patch_heavy_rmsd_A']:.3f} "
            f"Loc10_CenHv={d['local10_center_heavy_rmsd_A']:.3f} Loc10_CenSC={d['local10_center_sc_rmsd_A']:.3f} "
            f"| IntraBB_SC={d['intra_res_bb_sc_rmsd_A']:.3f} | Loc8_HvDistMAE={d['local8_heavy_dist_mae_A']:.3f} "
            f"| FLUDEC_Hv(int/rig)={d['fludec_heavy_internal_A']:.3f}/{d['fludec_heavy_rigid_A']:.3f}",
            flush=True,
        )

    out_path = T12_DIR / "t12m9_local_heavy_rmsd.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
