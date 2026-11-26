"""MolCasta M01 — Stage 1: Fast candidate-independent implicit-solvent preprocessing MD.

Runs AMBER14 + GBn2 with 4 fs Hydrogen Mass Repartitioning (3 amu), 100 ps x 2 seeds,
directly from the self-contained frame-10 PDB stored inside each M01 .npz cache.
Extracts 11 rich dynamics + physical-uncertainty features per ROD pair across all 6 phenomena
in ONE pass per protein (~8-15 s/protein on Colab L4 / ~15-25 s on RTX 4060 Ti).

Features (11 dims per pair):
  0: mean_d - d0          (equilibrium distance offset)
  1: std_d                (temporal distance fluctuation SD)
  2: min_d - d0           (closest approach offset)
  3: max_d - d0           (widest opening offset)
  4: early_mean - d0      (0-50 ps mean offset)
  5: late_mean - d0       (50-100 ps mean offset)
  6: late_mean - early    (opening/closing drift trend)
  7: occ_thresh           (fraction d <= thresh)
  8: occ_margin           (fraction d <= thresh + 1.0 A)
  9: seed_std             (cross-seed mean disagreement — Stage 3 physical uncertainty!)
 10: min_post_em - d0     (instantaneous energy-minimization relaxation shift)
"""
from __future__ import annotations

import io
import time
from pathlib import Path
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

from common_rod import MODES, POS_RES, NEG_RES, THRESH

N_STAGE1_FEATS = 11


def pick_openmm_platform() -> mm.Platform:
    for name in ("CUDA", "OpenCL", "CPU"):
        try:
            return mm.Platform.getPlatformByName(name)
        except Exception:
            continue
    return mm.Platform.getPlatformByName("Reference")


def compute_min_pair_dists(pos: np.ndarray, pair_idx: np.ndarray,
                           groups_a, groups_b) -> np.ndarray:
    n = len(pair_idx)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        ia = groups_a[int(pair_idx[i, 0])]
        ib = groups_b[int(pair_idx[i, 1])]
        diff = pos[ia][:, None, :] - pos[ib][None, :, :]
        out[i] = float(np.sqrt((diff * diff).sum(axis=-1)).min())
    return out


def summarize_stage1_11(all_dists: np.ndarray, d0_ref: np.ndarray,
                        thresh: float) -> np.ndarray:
    """all_dists: (n_seeds, n_snaps+1, N) where idx 0 is post-EM, 1..n_snaps are MD snaps."""
    n = all_dists.shape[2]
    if n == 0:
        return np.zeros((0, N_STAGE1_FEATS), dtype=np.float32)
    n_snaps = all_dists.shape[1] - 1
    half = max(n_snaps // 2, 1)

    post_em = all_dists[0, 0, :]
    post = all_dists[:, 1:, :]  # (S, T, N)
    flat = post.reshape(-1, n)
    early = post[:, :half, :].reshape(-1, n).mean(axis=0)
    late = post[:, half:, :].reshape(-1, n).mean(axis=0)
    seed_means = post.mean(axis=1)  # (S, N)
    seed_std = seed_means.std(axis=0) if all_dists.shape[0] > 1 else np.zeros(n, dtype=np.float32)

    feats = np.column_stack([
        flat.mean(axis=0) - d0_ref,
        flat.std(axis=0),
        flat.min(axis=0) - d0_ref,
        flat.max(axis=0) - d0_ref,
        early - d0_ref,
        late - d0_ref,
        late - early,
        (flat <= thresh).mean(axis=0),
        (flat <= thresh + 1.0).mean(axis=0),
        seed_std,
        post_em - d0_ref,
    ]).astype(np.float32)
    return feats


def run_stage1_for_record(rec: dict | np.lib.npyio.NpzFile,
                          n_seeds: int = 2,
                          sim_ps: float = 100.0,
                          snap_ps: float = 10.0,
                          step_fs: float = 4.0,
                          hmr_amu: float = 3.0,
                          minimize_iters: int = 120,
                          seed_base: int = 20261126,
                          platform: mm.Platform | None = None) -> dict:
    """Run fast Stage 1 AMBER14+GBn2 4fs HMR MD directly from rec['pdb_f10_text']."""
    t0 = time.time()
    prot = str(rec["protein"])
    pdb_text = str(rec["pdb_f10_text"])
    topo_res_to_u = rec["topo_res_to_u"]
    resnames = [str(r) for r in rec["resnames"]]

    pdb_omm = app.PDBFile(io.StringIO(pdb_text))
    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    modeller = app.Modeller(pdb_omm.topology, pdb_omm.positions)
    modeller.delete([a for a in modeller.topology.atoms() if a.element == app.element.hydrogen])
    modeller.addHydrogens(ff, pH=7.0)

    omm_map = {}
    omm_heavy_by_u = {}
    omm_atoms_by_u = {}
    for res_i, res in enumerate(modeller.topology.residues()):
        h_list = []
        an_map = {}
        for a in res.atoms():
            an = a.name.strip()
            omm_map[(res_i, an)] = a.index
            an_map[an] = a.index
            if a.element != app.element.hydrogen:
                h_list.append(a.index)
        omm_heavy_by_u[res_i] = np.array(h_list, dtype=np.int32)
        omm_atoms_by_u[res_i] = an_map

    omm_heavy_by_res = []
    omm_pos_by_res = {}
    omm_neg_by_res = {}
    for topo_ri, u_ri in enumerate(topo_res_to_u):
        u_ri = int(u_ri)
        omm_heavy_by_res.append(omm_heavy_by_u[u_ri])
        rname = resnames[topo_ri]
        an_map = omm_atoms_by_u[u_ri]
        p_list = [an_map[nm] for nm in sorted(POS_RES.get(rname, ())) if nm in an_map]
        n_list = [an_map[nm] for nm in sorted(NEG_RES.get(rname, ())) if nm in an_map]
        if p_list:
            omm_pos_by_res[topo_ri] = np.array(p_list, dtype=np.int32)
        if n_list:
            omm_neg_by_res[topo_ri] = np.array(n_list, dtype=np.int32)

    init_pos_A = np.array(
        [[p.x, p.y, p.z] for p in modeller.positions.value_in_unit(unit.angstrom)],
        dtype=np.float64,
    )

    # Map HB pairs via (u_res_idx, atom_name)
    hb_maps = {}
    max_err_all = 0.0
    for mode in ("hb_form", "hb_diss"):
        u_res_p = rec[f"{mode}_pair_u_res"]
        aname_p = rec[f"{mode}_pair_aname"]
        n = len(u_res_p)
        oa = np.zeros(n, dtype=np.int32)
        ob = np.zeros(n, dtype=np.int32)
        vm = np.ones(n, dtype=bool)
        for i in range(n):
            ka = (int(u_res_p[i, 0]), str(aname_p[i, 0]).strip())
            kb = (int(u_res_p[i, 1]), str(aname_p[i, 1]).strip())
            ia = omm_map.get(ka)
            ib = omm_map.get(kb)
            if ib is None and kb[1] in ("OT1", "OT2", "O", "OXT"):
                for alt in ("O", "OXT", "OT1", "OT2"):
                    if (kb[0], alt) in omm_map:
                        ib = omm_map[(kb[0], alt)]
                        break
            if ia is None or ib is None:
                vm[i] = False
            else:
                oa[i], ob[i] = ia, ib
        if vm.any():
            d0_omm = np.linalg.norm(init_pos_A[oa[vm]] - init_pos_A[ob[vm]], axis=1)
            d0_ref = rec[f"{mode}_series"][vm, -1].astype(np.float64)
            err = float(np.abs(d0_omm - d0_ref).max())
            max_err_all = max(max_err_all, err)
            assert err < 0.10, f"{prot} {mode}: origin mismatch {err:.4f}A"
        hb_maps[mode] = (oa, ob, vm)

    ct_pairs = {m: rec[f"{m}_pair"] for m in ("ct_form", "ct_diss")}
    sb_pairs = {m: rec[f"{m}_pair"] for m in ("sb_form", "sb_diss")}
    for mode in ("ct_form", "ct_diss"):
        p = ct_pairs[mode]
        if len(p):
            d0_omm = compute_min_pair_dists(init_pos_A, p, omm_heavy_by_res, omm_heavy_by_res)
            d0_ref = rec[f"{mode}_series"][:, -1].astype(np.float64)
            err = float(np.abs(d0_omm - d0_ref).max())
            max_err_all = max(max_err_all, err)
            assert err < 0.10, f"{prot} {mode}: origin mismatch {err:.4f}A"
    for mode in ("sb_form", "sb_diss"):
        p = sb_pairs[mode]
        if len(p):
            d0_omm = compute_min_pair_dists(init_pos_A, p, omm_pos_by_res, omm_neg_by_res)
            d0_ref = rec[f"{mode}_series"][:, -1].astype(np.float64)
            err = float(np.abs(d0_omm - d0_ref).max())
            max_err_all = max(max_err_all, err)
            assert err < 0.10, f"{prot} {mode}: origin mismatch {err:.4f}A"

    if platform is None:
        platform = pick_openmm_platform()

    def run_sim(dt_fs: float):
        sys_kw = dict(nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
        if dt_fs >= 3.0:
            sys_kw["hydrogenMass"] = hmr_amu * unit.amu
        system = ff.createSystem(modeller.topology, **sys_kw)
        integrator = mm.LangevinMiddleIntegrator(
            300.0 * unit.kelvin, 1.0 / unit.picosecond, (dt_fs / 1000.0) * unit.picoseconds
        )
        sim = app.Simulation(modeller.topology, system, integrator, platform)

        n_snaps = int(round(sim_ps / snap_ps))
        steps_per_snap = int(round(snap_ps / (dt_fs / 1000.0)))
        dists = {
            m: np.empty((n_seeds, n_snaps + 1, len(rec[f"{m}_pair"])), dtype=np.float32)
            for m in MODES
        }

        sim.context.setPositions(modeller.positions)
        sim.minimizeEnergy(maxIterations=minimize_iters)
        min_pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)

        def record_frame(pos_A, s_i, t_i):
            for m in ("hb_form", "hb_diss"):
                oa, ob, _ = hb_maps[m]
                if len(oa):
                    dists[m][s_i, t_i] = np.linalg.norm(pos_A[oa] - pos_A[ob], axis=1)
            for m in ("ct_form", "ct_diss"):
                dists[m][s_i, t_i] = compute_min_pair_dists(pos_A, ct_pairs[m], omm_heavy_by_res, omm_heavy_by_res)
            for m in ("sb_form", "sb_diss"):
                dists[m][s_i, t_i] = compute_min_pair_dists(pos_A, sb_pairs[m], omm_pos_by_res, omm_neg_by_res)

        for s_i in range(n_seeds):
            sim.context.setPositions(min_pos * unit.angstrom)
            sim.context.setVelocitiesToTemperature(300.0 * unit.kelvin, seed_base + s_i * 997)
            record_frame(min_pos, s_i, 0)
            for t_i in range(1, n_snaps + 1):
                sim.step(steps_per_snap)
                pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
                if not np.isfinite(pos).all():
                    raise mm.OpenMMException("NaN coordinates encountered")
                record_frame(pos, s_i, t_i)
        return dists

    # Automatic fallback 4 fs -> 2 fs if HMR blows up on a strained crystal/MD frame
    used_dt = step_fs
    try:
        dists = run_sim(step_fs)
    except Exception as exc:
        if step_fs > 2.0:
            used_dt = 2.0
            dists = run_sim(2.0)
        else:
            raise exc

    out = {
        "protein": np.array(prot),
        "stage1_max_d0_err": np.float32(max_err_all),
        "stage1_elapsed_s": np.float32(time.time() - t0),
        "stage1_dt_fs": np.float32(used_dt),
        "stage1_platform": np.array(platform.getName()),
    }
    for m in MODES:
        d0_ref = rec[f"{m}_series"][:, -1].astype(np.float32) if len(rec[f"{m}_series"]) else np.zeros(0, dtype=np.float32)
        out[f"{m}_s1"] = summarize_stage1_11(dists[m], d0_ref, THRESH[m])
        out[f"{m}_s1_valid"] = hb_maps[m][2] if m in hb_maps else np.ones(len(rec[f"{m}_pair"]), dtype=bool)
    return out
