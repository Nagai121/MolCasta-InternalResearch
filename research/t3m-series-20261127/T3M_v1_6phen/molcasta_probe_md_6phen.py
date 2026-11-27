"""MolCasta T3M-v1 — Dedicated Dual-Probe Stage-1 MD Engine for ALL 6 Phenomena.

Extracts unified 40-dim physical probe features (`probe40`) across all 6 interaction modes
in ONE Dual-Probe MD pass per protein (ZERO extra MD cost over single-mode T3M0004):
  - hb_form / hb_diss : H-bond formation & dissociation (thresh = 3.5 A)
  - ct_form / ct_diss : Heavy-atom contact formation & dissociation (thresh = 4.5 A)
  - sb_form / sb_diss : Salt-bridge formation & dissociation (thresh = 4.0 A)

Dedicated Probe Mechanics:
  - Physiological 150 mM Debye-Huckel salt screening in GBn2 (kappa = 1.27 / nm)
  - Channel A (Structure-Preserving): 300 K, CA restraint k=0.35 kcal/mol/A^2, gamma=1.0 ps^-1, 100 ps x 2 seeds
  - Channel B (Accelerated Barrier):  340 K, CA restraint k=0.15, gamma=0.15 ps^-1, sidechain torsion 0.75x, 100 ps x 2 seeds

Unified 40-dim `probe40` layout for every mode:
  [0..10]  Channel A 11-dim distance stats
  [11..21] Channel B 11-dim distance stats
  [22..25] Dual-Probe Response Delta (B - A: mean_d, occ_thresh, occ_margin, std_d)
  [26..31] Dynamic Competition (A & B: partner-A best-other occ, partner-B best-other occ, pair_occ - max_comp)
  [32..35] Mode-specific 4-dim physics:
             - HB: Dynamic H-bond alignment cos(D-H...A) (A mean/max, B mean/max)
             - CT: Tight-contact occupancy (<= 3.8 A A/B) & loose-contact occupancy (<= 5.5 A A/B)
             - SB: Tight-ion-pair occupancy (<= 3.2 A A/B) & solvent-separated occupancy (<= 5.0 A A/B)
  [36..39] Local Residue CA RMSF (A: r1, r2; B: r1, r2)
"""
from __future__ import annotations

import io
import time
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

from common_rod import MODES, NEG_RES, POS_RES, THRESH

N_PROBE_FEATS = 40
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT", "OT1", "OT2", "H", "HA", "HA2", "HA3", "H1", "H2", "H3"}


def pick_openmm_platform() -> mm.Platform:
    for name in ("CUDA", "OpenCL", "CPU"):
        try:
            return mm.Platform.getPlatformByName(name)
        except Exception:
            continue
    return mm.Platform.getPlatformByName("Reference")


def compute_min_pair_dists(pos: np.ndarray, pair_idx: np.ndarray, groups_a, groups_b) -> np.ndarray:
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


def _summarize_11(all_dists: np.ndarray, d0_ref: np.ndarray, thresh: float) -> np.ndarray:
    n = all_dists.shape[2]
    if n == 0:
        return np.zeros((0, 11), dtype=np.float32)
    n_snaps = all_dists.shape[1] - 1
    half = max(n_snaps // 2, 1)
    post_em = all_dists[0, 0, :]
    post = all_dists[:, 1:, :]
    flat = post.reshape(-1, n)
    early = post[:, :half, :].reshape(-1, n).mean(axis=0)
    late = post[:, half:, :].reshape(-1, n).mean(axis=0)
    seed_means = post.mean(axis=1)
    seed_std = seed_means.std(axis=0) if all_dists.shape[0] > 1 else np.zeros(n, dtype=np.float32)
    return np.column_stack([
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


def _dynamic_competition(all_dists: np.ndarray, id_a: np.ndarray, id_b: np.ndarray, thresh: float) -> np.ndarray:
    n = len(id_a)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    post = all_dists[:, 1:, :].reshape(-1, n)
    occ = (post <= thresh).mean(axis=0).astype(np.float32)
    best_a = np.zeros(n, dtype=np.float32)
    best_b = np.zeros(n, dtype=np.float32)
    for arr, out_arr in ((id_a, best_a), (id_b, best_b)):
        groups: dict[int, list[int]] = {}
        for idx, key in enumerate(arr):
            groups.setdefault(int(key), []).append(idx)
        for idxs in groups.values():
            if len(idxs) <= 1:
                continue
            vals = occ[idxs]
            top1_i = int(np.argmax(vals))
            top1_v = float(vals[top1_i])
            top2_v = float(vals[1 - top1_i]) if len(idxs) == 2 else float(np.partition(vals, -2)[-2])
            for pos_i, g_idx in enumerate(idxs):
                out_arr[g_idx] = top2_v if pos_i == top1_i else top1_v
    max_comp = np.maximum(best_a, best_b)
    return np.column_stack([best_a, best_b, occ - max_comp]).astype(np.float32)


def _compute_h_cos(pos_A: np.ndarray, oa: np.ndarray, ob: np.ndarray, donor_h_lists: list[list[int]]) -> np.ndarray:
    n = len(oa)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    da_vec = pos_A[ob] - pos_A[oa]
    da_u = da_vec / np.maximum(np.linalg.norm(da_vec, axis=1, keepdims=True), 1e-6)
    out = np.zeros(n, dtype=np.float32)
    for i in range(n):
        hs = donor_h_lists[i]
        if not hs:
            continue
        dh = pos_A[hs] - pos_A[oa[i]]
        dh_u = dh / np.maximum(np.linalg.norm(dh, axis=1, keepdims=True), 1e-6)
        out[i] = float((dh_u @ da_u[i]).max())
    return out


def _add_ca_restraint(system: mm.System, ca_indices: list[int], ref_pos_nm: np.ndarray, k_kcal: float):
    if k_kcal <= 0.0 or not ca_indices:
        return
    force = mm.CustomExternalForce("0.5 * k * ((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
    force.addGlobalParameter("k", k_kcal * 418.4)
    for p in ("x0", "y0", "z0"):
        force.addPerParticleParameter(p)
    for idx in ca_indices:
        x0, y0, z0 = ref_pos_nm[idx]
        force.addParticle(int(idx), [float(x0), float(y0), float(z0)])
    system.addForce(force)


def _scale_sidechain_torsions(system: mm.System, topology: app.Topology, scale: float):
    if abs(scale - 1.0) < 1e-6:
        return
    atom_names = [a.name.strip() for a in topology.atoms()]
    for f in system.getForces():
        if isinstance(f, mm.PeriodicTorsionForce):
            for i in range(f.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k = f.getTorsionParameters(i)
                if not ({atom_names[p1], atom_names[p2], atom_names[p3], atom_names[p4]} <= BACKBONE_ATOMS):
                    f.setTorsionParameters(i, p1, p2, p3, p4, per, phase, k * scale)


def run_dual_probe_6phen_for_record(
    rec: dict | np.lib.npyio.NpzFile,
    n_seeds_a: int = 2,
    n_seeds_b: int = 2,
    sim_ps: float = 100.0,
    snap_ps: float = 10.0,
    step_fs: float = 4.0,
    hmr_amu: float = 3.0,
    minimize_iters: int = 120,
    seed_base: int = 20261127,
    platform: mm.Platform | None = None,
) -> dict:
    """Run MolCasta T3M-v1 Dedicated Dual-Probe MD for ALL 6 phenomena from rec['pdb_f10_text']."""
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

    omm_map: dict[tuple[int, str], int] = {}
    omm_heavy_by_u: dict[int, np.ndarray] = {}
    omm_atoms_by_u: dict[int, dict[str, int]] = {}
    ca_by_u_res: dict[int, int] = {}
    ca_indices: list[int] = []
    for res_i, res in enumerate(modeller.topology.residues()):
        h_list = []
        an_map = {}
        for a in res.atoms():
            an = a.name.strip()
            omm_map[(res_i, an)] = a.index
            an_map[an] = a.index
            if an == "CA":
                ca_by_u_res[res_i] = a.index
                ca_indices.append(a.index)
            if a.element != app.element.hydrogen:
                h_list.append(a.index)
        omm_heavy_by_u[res_i] = np.array(h_list, dtype=np.int32)
        omm_atoms_by_u[res_i] = an_map

    bonded_h: dict[int, list[int]] = {}
    for a1, a2 in modeller.topology.bonds():
        if a1.element == app.element.hydrogen and a2.element != app.element.hydrogen:
            bonded_h.setdefault(a2.index, []).append(a1.index)
        elif a2.element == app.element.hydrogen and a1.element != app.element.hydrogen:
            bonded_h.setdefault(a1.index, []).append(a2.index)

    omm_heavy_by_res = []
    omm_pos_by_res = {}
    omm_neg_by_res = {}
    topo_ca_local = []
    ca_pos_idx = {idx: pos_i for pos_i, idx in enumerate(ca_indices)}
    for topo_ri, u_ri in enumerate(topo_res_to_u):
        u_ri = int(u_ri)
        omm_heavy_by_res.append(omm_heavy_by_u[u_ri])
        topo_ca_local.append(ca_pos_idx.get(ca_by_u_res.get(u_ri, -1), 0))
        rname = resnames[topo_ri]
        an_map = omm_atoms_by_u[u_ri]
        p_list = [an_map[nm] for nm in sorted(POS_RES.get(rname, ())) if nm in an_map]
        n_list = [an_map[nm] for nm in sorted(NEG_RES.get(rname, ())) if nm in an_map]
        if p_list:
            omm_pos_by_res[topo_ri] = np.array(p_list, dtype=np.int32)
        if n_list:
            omm_neg_by_res[topo_ri] = np.array(n_list, dtype=np.int32)
    topo_ca_local = np.array(topo_ca_local, dtype=np.int32)

    init_pos_nm = np.array(
        [[p.x, p.y, p.z] for p in modeller.positions.value_in_unit(unit.nanometer)],
        dtype=np.float64,
    )
    init_pos_A = init_pos_nm * 10.0

    max_err_all = 0.0
    hb_maps = {}
    hb_h_lists = {}
    hb_ca_local = {}
    hb_origin_h_cos = {}

    for mode in ("hb_form", "hb_diss"):
        u_res_p = rec[f"{mode}_pair_u_res"]
        aname_p = rec[f"{mode}_pair_aname"]
        n = len(u_res_p)
        oa = np.zeros(n, dtype=np.int32)
        ob = np.zeros(n, dtype=np.int32)
        ca_a = np.zeros(n, dtype=np.int32)
        ca_b = np.zeros(n, dtype=np.int32)
        vm = np.ones(n, dtype=bool)
        h_lists: list[list[int]] = []
        for i in range(n):
            ra, rb = int(u_res_p[i, 0]), int(u_res_p[i, 1])
            ka = (ra, str(aname_p[i, 0]).strip())
            kb = (rb, str(aname_p[i, 1]).strip())
            ia = omm_map.get(ka)
            ib = omm_map.get(kb)
            if ib is None and kb[1] in ("OT1", "OT2", "O", "OXT"):
                for alt in ("O", "OXT", "OT1", "OT2"):
                    if (kb[0], alt) in omm_map:
                        ib = omm_map[(kb[0], alt)]
                        break
            if ia is None or ib is None or ra not in ca_by_u_res or rb not in ca_by_u_res:
                vm[i] = False
                h_lists.append([])
            else:
                oa[i], ob[i] = ia, ib
                ca_a[i], ca_b[i] = ca_pos_idx[ca_by_u_res[ra]], ca_pos_idx[ca_by_u_res[rb]]
                h_lists.append(bonded_h.get(ia, []))
        if vm.any():
            d0_omm = np.linalg.norm(init_pos_A[oa[vm]] - init_pos_A[ob[vm]], axis=1)
            d0_ref = rec[f"{mode}_series"][vm, -1].astype(np.float64)
            err = float(np.abs(d0_omm - d0_ref).max())
            max_err_all = max(max_err_all, err)
            assert err < 0.10, f"{prot} {mode}: origin mismatch {err:.4f}A"
        hb_maps[mode] = (oa, ob, vm)
        hb_h_lists[mode] = h_lists
        hb_ca_local[mode] = (ca_a, ca_b)
        hb_origin_h_cos[mode] = _compute_h_cos(init_pos_A, oa, ob, h_lists)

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
    ca_idx_arr = np.array(ca_indices, dtype=np.int32)

    def run_channel(temp_K, friction_ps, ca_k_kcal, torsion_scale, n_seeds, seed_offset, dt_fs):
        sys_kw = dict(nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
        if dt_fs >= 3.0:
            sys_kw["hydrogenMass"] = hmr_amu * unit.amu
        system = ff.createSystem(modeller.topology, **sys_kw)
        for f in system.getForces():
            if isinstance(f, mm.CustomGBForce):
                for gi in range(f.getNumGlobalParameters()):
                    if f.getGlobalParameterName(gi) == "kappa":
                        f.setGlobalParameterDefaultValue(gi, 1.27)
        _add_ca_restraint(system, ca_indices, init_pos_nm, ca_k_kcal)
        _scale_sidechain_torsions(system, modeller.topology, torsion_scale)

        integrator = mm.LangevinMiddleIntegrator(
            temp_K * unit.kelvin, friction_ps / unit.picosecond, (dt_fs / 1000.0) * unit.picoseconds
        )
        sim = app.Simulation(modeller.topology, system, integrator, platform)

        n_snaps = int(round(sim_ps / snap_ps))
        steps_per_snap = int(round(snap_ps / (dt_fs / 1000.0)))
        dists = {m: np.empty((n_seeds, n_snaps + 1, len(rec[f"{m}_pair"])), dtype=np.float32) for m in MODES}
        hcos = {m: np.empty((n_seeds, n_snaps, len(rec[f"{m}_pair"])), dtype=np.float32) for m in ("hb_form", "hb_diss")}
        ca_traj = np.empty((n_seeds, n_snaps, len(ca_idx_arr), 3), dtype=np.float32)

        sim.context.setPositions(modeller.positions)
        sim.minimizeEnergy(maxIterations=minimize_iters)
        min_pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        min_pos_nm = sim.context.getState(getPositions=True).getPositions()

        def record_dists(pos_A, s_i, t_i):
            for m in ("hb_form", "hb_diss"):
                oa, ob, _ = hb_maps[m]
                if len(oa):
                    dists[m][s_i, t_i] = np.linalg.norm(pos_A[oa] - pos_A[ob], axis=1)
            for m in ("ct_form", "ct_diss"):
                dists[m][s_i, t_i] = compute_min_pair_dists(pos_A, ct_pairs[m], omm_heavy_by_res, omm_heavy_by_res)
            for m in ("sb_form", "sb_diss"):
                dists[m][s_i, t_i] = compute_min_pair_dists(pos_A, sb_pairs[m], omm_pos_by_res, omm_neg_by_res)

        for s_i in range(n_seeds):
            sim.context.setPositions(min_pos_nm)
            integrator.setRandomNumberSeed(seed_base + seed_offset + s_i * 101)
            sim.context.setVelocitiesToTemperature(temp_K * unit.kelvin, seed_base + seed_offset + s_i * 101 + 7)
            record_dists(min_pos, s_i, 0)
            for t_i in range(1, n_snaps + 1):
                sim.step(steps_per_snap)
                pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
                if not np.isfinite(pos).all():
                    raise mm.OpenMMException("NaN coordinates encountered")
                record_dists(pos, s_i, t_i)
                for m in ("hb_form", "hb_diss"):
                    oa, ob, _ = hb_maps[m]
                    if len(oa):
                        hcos[m][s_i, t_i - 1] = _compute_h_cos(pos, oa, ob, hb_h_lists[m])
                ca_traj[s_i, t_i - 1] = pos[ca_idx_arr]
        return dists, hcos, ca_traj

    def safe_channel(*args):
        try:
            return run_channel(*args, step_fs)
        except Exception:
            return run_channel(*args, 2.0)

    dists_a, hcos_a, ca_a_traj = safe_channel(300.0, 1.0, 0.35, 1.00, n_seeds_a, 0)
    dists_b, hcos_b, ca_b_traj = safe_channel(340.0, 0.15, 0.15, 0.75, n_seeds_b, 5000)

    def ca_rmsf(traj: np.ndarray) -> np.ndarray:
        mean_r = traj.mean(axis=1, keepdims=True)
        sq = ((traj - mean_r) ** 2).sum(axis=-1).mean(axis=1)
        return np.sqrt(sq).mean(axis=0).astype(np.float32)

    rmsf_a = ca_rmsf(ca_a_traj)
    rmsf_b = ca_rmsf(ca_b_traj)

    out = {
        "protein": np.array(prot),
        "probe_max_d0_err": np.float32(max_err_all),
        "probe_elapsed_s": np.float32(time.time() - t0),
        "probe_platform": np.array(platform.getName()),
    }

    for m in MODES:
        n = len(rec[f"{m}_pair"])
        d0_ref = rec[f"{m}_series"][:, -1].astype(np.float32) if n else np.zeros(0, dtype=np.float32)
        if n == 0:
            out[f"{m}_probe40"] = np.zeros((0, N_PROBE_FEATS), dtype=np.float32)
            out[f"{m}_s1_valid"] = np.zeros(0, dtype=bool)
            out[f"{m}_origin_h_cos"] = np.zeros(0, dtype=np.float32)
            continue

        s1_a = _summarize_11(dists_a[m], d0_ref, THRESH[m])
        s1_b = _summarize_11(dists_b[m], d0_ref, THRESH[m])
        resp_delta = np.column_stack([
            s1_b[:, 0] - s1_a[:, 0],
            s1_b[:, 7] - s1_a[:, 7],
            s1_b[:, 8] - s1_a[:, 8],
            s1_b[:, 1] - s1_a[:, 1],
        ]).astype(np.float32)

        if m.startswith("hb"):
            oa, ob, vm = hb_maps[m]
            comp_a = _dynamic_competition(dists_a[m], oa, ob, THRESH[m])
            comp_b = _dynamic_competition(dists_b[m], oa, ob, THRESH[m])
            hc_a = hcos_a[m].reshape(-1, n)
            hc_b = hcos_b[m].reshape(-1, n)
            spec4 = np.column_stack([hc_a.mean(axis=0), hc_a.max(axis=0), hc_b.mean(axis=0), hc_b.max(axis=0)]).astype(np.float32)
            ca_a, ca_b = hb_ca_local[m]
            rmsf4 = np.column_stack([rmsf_a[ca_a], rmsf_a[ca_b], rmsf_b[ca_a], rmsf_b[ca_b]]).astype(np.float32)
            orig_hc = hb_origin_h_cos[m].astype(np.float32)
        else:
            p = rec[f"{m}_pair"]
            vm = np.ones(n, dtype=bool)
            comp_a = _dynamic_competition(dists_a[m], p[:, 0], p[:, 1], THRESH[m])
            comp_b = _dynamic_competition(dists_b[m], p[:, 0], p[:, 1], THRESH[m])
            flat_a = dists_a[m][:, 1:, :].reshape(-1, n)
            flat_b = dists_b[m][:, 1:, :].reshape(-1, n)
            if m.startswith("ct"):
                t_tight, t_loose = 3.8, 5.5
            else:
                t_tight, t_loose = 3.2, 5.0
            spec4 = np.column_stack([
                (flat_a <= t_tight).mean(axis=0),
                (flat_a <= t_loose).mean(axis=0),
                (flat_b <= t_tight).mean(axis=0),
                (flat_b <= t_loose).mean(axis=0),
            ]).astype(np.float32)
            ca_a, ca_b = topo_ca_local[p[:, 0]], topo_ca_local[p[:, 1]]
            rmsf4 = np.column_stack([rmsf_a[ca_a], rmsf_a[ca_b], rmsf_b[ca_a], rmsf_b[ca_b]]).astype(np.float32)
            orig_hc = np.zeros(n, dtype=np.float32)

        probe40 = np.concatenate([s1_a, s1_b, resp_delta, comp_a, comp_b, spec4, rmsf4], axis=1).astype(np.float32)
        assert probe40.shape == (n, N_PROBE_FEATS)
        out[f"{m}_probe40"] = probe40
        out[f"{m}_s1_valid"] = vm
        out[f"{m}_origin_h_cos"] = orig_hc

    return out
