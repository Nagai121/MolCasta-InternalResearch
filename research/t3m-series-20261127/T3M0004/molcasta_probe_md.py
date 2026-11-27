"""MolCasta T3M0004 — Dedicated Stage-1 Dual-Probe MD Engine.

Specialized for MolCasta's neural readout (NOT generic equilibrium MD):
  1. Physiological 150 mM salt screening in GBn2 (implicitSolventKappa = 1.27 / nm)
     to prevent GBn2's exposed polar/salt-bridge over-stabilization.
  2. Dual-Probe Mechanics from the SAME minimized structure:
     - Channel A (Structure-Preserving Probe):
         300 K, weak CA harmonic restraint (k = 0.35 kcal/mol/A^2), gamma = 1.0 ps^-1,
         100 ps x 2 seeds -> suppresses implicit-solvent global drift (Fs / BPTI),
         isolates local sidechain + H-bond relaxation.
     - Channel B (Accelerated Barrier-Response Probe):
         340 K, ultra-low friction (gamma = 0.15 ps^-1), sidechain torsion barrier
         scaled by 0.75x (REST2/aMD-style boost), ultra-weak CA restraint (k = 0.15),
         100 ps x 2 seeds -> accelerates local barrier crossing 3-5x within 100 ps.
  3. Rich 40-dim Physical Probe Features per hb_form candidate pair:
     - [0..10]  Channel A 11-dim distance stats (mean, std, min, max, early, late, drift, occ3.5, occ4.5, seed_std, post_em)
     - [11..21] Channel B 11-dim distance stats
     - [22..25] Dual-Probe Response Delta (B - A: mean_d, occ3.5, occ4.5, std_d)
     - [26..31] Dynamic Competition (A & B: donor best-other occ3.5, acceptor best-other occ3.5, pair_occ - max_competitor_occ)
     - [32..35] Dynamic H-bond Alignment cos(angle D-H...A) (A mean/max, B mean/max)
     - [36..39] Local Residue CA RMSF (A: r1, r2; B: r1, r2)
  4. Also extracts Origin Explicit Hydrogen Unit Vectors (D->H) and origin cos(D-H...A)
     for Stage-2 H-Vector 3D EGNN!
"""
from __future__ import annotations

import io
import time
from pathlib import Path
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

N_PROBE_FEATS = 40
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT", "OT1", "OT2", "H", "HA", "HA2", "HA3", "H1", "H2", "H3"}


def pick_openmm_platform() -> mm.Platform:
    for name in ("CUDA", "OpenCL", "CPU"):
        try:
            return mm.Platform.getPlatformByName(name)
        except Exception:
            continue
    return mm.Platform.getPlatformByName("Reference")


def _summarize_11(all_dists: np.ndarray, d0_ref: np.ndarray, thresh: float = 3.5) -> np.ndarray:
    """all_dists: (S, T+1, N) where idx 0 is post-EM, 1..T are MD snapshots."""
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


def _dynamic_competition(all_dists: np.ndarray, oa: np.ndarray, ob: np.ndarray, thresh: float = 3.5) -> np.ndarray:
    """Compute 3 dynamic competition features per pair:
    [donor_best_other_occ, acceptor_best_other_occ, pair_occ - max_competitor_occ].
    """
    n = len(oa)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    post = all_dists[:, 1:, :].reshape(-1, n)
    occ = (post <= thresh).mean(axis=0).astype(np.float32)

    donor_best = np.zeros(n, dtype=np.float32)
    acc_best = np.zeros(n, dtype=np.float32)

    # Group by donor atom index
    for atom_arr, out_arr in ((oa, donor_best), (ob, acc_best)):
        groups: dict[int, list[int]] = {}
        for idx, at in enumerate(atom_arr):
            groups.setdefault(int(at), []).append(idx)
        for idxs in groups.values():
            if len(idxs) <= 1:
                continue
            vals = occ[idxs]
            top1_i = int(np.argmax(vals))
            top1_v = float(vals[top1_i])
            if len(idxs) == 2:
                top2_v = float(vals[1 - top1_i])
            else:
                part = np.partition(vals, -2)
                top2_v = float(part[-2])
            for pos_i, g_idx in enumerate(idxs):
                out_arr[g_idx] = top2_v if pos_i == top1_i else top1_v

    max_comp = np.maximum(donor_best, acc_best)
    return np.column_stack([donor_best, acc_best, occ - max_comp]).astype(np.float32)


def _compute_h_cos(pos_A: np.ndarray, oa: np.ndarray, ob: np.ndarray, donor_h_lists: list[list[int]]) -> np.ndarray:
    """For each pair (D, A), compute max_{H bonded to D} cos(angle(D->H, D->A)).
    Positive (+1) means H points straight at acceptor A; negative (-1) means H points away.
    """
    n = len(oa)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    da_vec = pos_A[ob] - pos_A[oa]
    da_norm = np.maximum(np.linalg.norm(da_vec, axis=1, keepdims=True), 1e-6)
    da_u = da_vec / da_norm

    out = np.zeros(n, dtype=np.float32)
    for i in range(n):
        hs = donor_h_lists[i]
        if not hs:
            continue
        dh = pos_A[hs] - pos_A[oa[i]]
        dh_n = np.maximum(np.linalg.norm(dh, axis=1, keepdims=True), 1e-6)
        dh_u = dh / dh_n
        dots = dh_u @ da_u[i]
        out[i] = float(dots.max())
    return out


def _add_ca_restraint(system: mm.System, ca_indices: list[int], ref_pos_nm: np.ndarray, k_kcal: float):
    if k_kcal <= 0.0 or not ca_indices:
        return
    # 1 kcal/mol/A^2 = 418.4 kJ/mol/nm^2
    k_kj_nm2 = k_kcal * 418.4
    force = mm.CustomExternalForce("0.5 * k * ((x-x0)^2 + (y-y0)^2 + (z-z0)^2)")
    force.addGlobalParameter("k", k_kj_nm2)
    force.addPerParticleParameter("x0")
    force.addPerParticleParameter("y0")
    force.addPerParticleParameter("z0")
    for idx in ca_indices:
        x0, y0, z0 = ref_pos_nm[idx]
        force.addParticle(int(idx), [float(x0), float(y0), float(z0)])
    system.addForce(force)


def _scale_sidechain_torsions(system: mm.System, topology: app.Topology, scale: float):
    """REST2/aMD-style boost: scale PeriodicTorsionForce barriers for non-backbone torsions."""
    if abs(scale - 1.0) < 1e-6:
        return
    atom_names = [a.name.strip() for a in topology.atoms()]
    for f in system.getForces():
        if isinstance(f, mm.PeriodicTorsionForce):
            for i in range(f.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k = f.getTorsionParameters(i)
                # Keep backbone phi/psi/omega intact; scale sidechain chi barriers
                if not ({atom_names[p1], atom_names[p2], atom_names[p3], atom_names[p4]} <= BACKBONE_ATOMS):
                    f.setTorsionParameters(i, p1, p2, p3, p4, per, phase, k * scale)


def run_dual_probe_md(
    pdb_text: str,
    pair_u_res: np.ndarray,
    pair_aname: np.ndarray,
    d0_ref: np.ndarray,
    prot: str = "prot",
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
    """Run MolCasta T3M0004 Dedicated Dual-Probe MD on a single protein structure."""
    t0 = time.time()
    pdb_omm = app.PDBFile(io.StringIO(pdb_text))
    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    modeller = app.Modeller(pdb_omm.topology, pdb_omm.positions)
    modeller.delete([a for a in modeller.topology.atoms() if a.element == app.element.hydrogen])
    modeller.addHydrogens(ff, pH=7.0)

    # Map (u_res_idx, atom_name) -> omm atom idx & CA per residue
    omm_map: dict[tuple[int, str], int] = {}
    ca_by_u_res: dict[int, int] = {}
    ca_indices: list[int] = []
    for res_i, res in enumerate(modeller.topology.residues()):
        for a in res.atoms():
            an = a.name.strip()
            omm_map[(res_i, an)] = a.index
            if an == "CA":
                ca_by_u_res[res_i] = a.index
                ca_indices.append(a.index)

    # Build bonded hydrogen list for every heavy atom (for exact D-H...A angle!)
    bonded_h: dict[int, list[int]] = {}
    for a1, a2 in modeller.topology.bonds():
        if a1.element == app.element.hydrogen and a2.element != app.element.hydrogen:
            bonded_h.setdefault(a2.index, []).append(a1.index)
        elif a2.element == app.element.hydrogen and a1.element != app.element.hydrogen:
            bonded_h.setdefault(a1.index, []).append(a2.index)

    n = len(pair_u_res)
    oa = np.zeros(n, dtype=np.int32)
    ob = np.zeros(n, dtype=np.int32)
    ca_a = np.zeros(n, dtype=np.int32)
    ca_b = np.zeros(n, dtype=np.int32)
    vm = np.ones(n, dtype=bool)
    donor_h_lists: list[list[int]] = []

    for i in range(n):
        ra, rb = int(pair_u_res[i, 0]), int(pair_u_res[i, 1])
        ka = (ra, str(pair_aname[i, 0]).strip())
        kb = (rb, str(pair_aname[i, 1]).strip())
        ia = omm_map.get(ka)
        ib = omm_map.get(kb)
        if ib is None and kb[1] in ("OT1", "OT2", "O", "OXT"):
            for alt in ("O", "OXT", "OT1", "OT2"):
                if (kb[0], alt) in omm_map:
                    ib = omm_map[(kb[0], alt)]
                    break
        if ia is None or ib is None or ra not in ca_by_u_res or rb not in ca_by_u_res:
            vm[i] = False
            donor_h_lists.append([])
        else:
            oa[i], ob[i] = ia, ib
            ca_a[i], ca_b[i] = ca_by_u_res[ra], ca_by_u_res[rb]
            donor_h_lists.append(bonded_h.get(ia, []))

    init_pos_nm = np.array(
        [[p.x, p.y, p.z] for p in modeller.positions.value_in_unit(unit.nanometer)],
        dtype=np.float64,
    )
    init_pos_A = init_pos_nm * 10.0
    max_d0_err = 0.0
    if vm.any():
        d0_omm = np.linalg.norm(init_pos_A[oa[vm]] - init_pos_A[ob[vm]], axis=1)
        max_d0_err = float(np.abs(d0_omm - d0_ref[vm].astype(np.float64)).max())
        assert max_d0_err < 0.10, f"{prot}: origin mismatch {max_d0_err:.4f}A"

    # Origin explicit H alignment cos(D-H...A) & mean D->H unit vector per donor
    origin_h_cos = _compute_h_cos(init_pos_A, oa, ob, donor_h_lists)
    # Build per-atom (N_omm, 3) mean D->H unit vector (for heavy atoms in graph)
    dh_unit_map: dict[tuple[int, str], np.ndarray] = {}
    for res_i, res in enumerate(modeller.topology.residues()):
        for a in res.atoms():
            hs = bonded_h.get(a.index, [])
            if hs:
                vecs = init_pos_A[hs] - init_pos_A[a.index]
                norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
                mean_u = (vecs / norms).mean(axis=0)
                mn = float(np.linalg.norm(mean_u))
                dh_unit_map[(res_i, a.name.strip())] = (mean_u / max(mn, 1e-6)).astype(np.float32)

    if platform is None:
        platform = pick_openmm_platform()

    ca_idx_arr = np.array(ca_indices, dtype=np.int32)
    ca_pos_idx = {idx: pos_i for pos_i, idx in enumerate(ca_indices)}
    ca_a_local = np.array([ca_pos_idx.get(int(x), 0) for x in ca_a], dtype=np.int32)
    ca_b_local = np.array([ca_pos_idx.get(int(x), 0) for x in ca_b], dtype=np.int32)

    def run_channel(
        temp_K: float,
        friction_ps: float,
        ca_k_kcal: float,
        torsion_scale: float,
        n_seeds: int,
        seed_offset: int,
        dt_fs: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sys_kw = dict(
            nonbondedMethod=app.NoCutoff,
            constraints=app.HBonds,
        )
        if dt_fs >= 3.0:
            sys_kw["hydrogenMass"] = hmr_amu * unit.amu
        system = ff.createSystem(modeller.topology, **sys_kw)
        # Apply physiological 150 mM Debye-Huckel salt screening (kappa = 1.27 / nm) to GBn2 CustomGBForce
        for f in system.getForces():
            if isinstance(f, mm.CustomGBForce):
                for gi in range(f.getNumGlobalParameters()):
                    if f.getGlobalParameterName(gi) == "kappa":
                        f.setGlobalParameterDefaultValue(gi, 1.27)
        _add_ca_restraint(system, ca_indices, init_pos_nm, ca_k_kcal)
        _scale_sidechain_torsions(system, modeller.topology, torsion_scale)

        integrator = mm.LangevinMiddleIntegrator(
            temp_K * unit.kelvin,
            friction_ps / unit.picosecond,
            (dt_fs / 1000.0) * unit.picoseconds,
        )
        sim = app.Simulation(modeller.topology, system, integrator, platform)

        n_snaps = int(round(sim_ps / snap_ps))
        steps_per_snap = int(round(snap_ps / (dt_fs / 1000.0)))
        dists = np.empty((n_seeds, n_snaps + 1, n), dtype=np.float32)
        hcos = np.empty((n_seeds, n_snaps, n), dtype=np.float32)
        ca_traj = np.empty((n_seeds, n_snaps, len(ca_idx_arr), 3), dtype=np.float32)

        sim.context.setPositions(modeller.positions)
        sim.minimizeEnergy(maxIterations=minimize_iters)
        min_pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        min_pos_nm = sim.context.getState(getPositions=True).getPositions()
        d_em = np.linalg.norm(min_pos[oa] - min_pos[ob], axis=1).astype(np.float32) if n else np.zeros(0, dtype=np.float32)

        for s_i in range(n_seeds):
            sim.context.setPositions(min_pos_nm)
            integrator.setRandomNumberSeed(seed_base + seed_offset + s_i * 101)
            sim.context.setVelocitiesToTemperature(temp_K * unit.kelvin, seed_base + seed_offset + s_i * 101 + 7)
            dists[s_i, 0] = d_em
            for t_i in range(1, n_snaps + 1):
                sim.step(steps_per_snap)
                pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
                if not np.isfinite(pos).all():
                    raise mm.OpenMMException("NaN coordinates encountered")
                if n:
                    dists[s_i, t_i] = np.linalg.norm(pos[oa] - pos[ob], axis=1)
                    hcos[s_i, t_i - 1] = _compute_h_cos(pos, oa, ob, donor_h_lists)
                ca_traj[s_i, t_i - 1] = pos[ca_idx_arr]
        return dists, hcos, ca_traj

    def safe_channel(*args):
        try:
            return run_channel(*args, step_fs)
        except Exception:
            return run_channel(*args, 2.0)

    # Channel A: Structure-Preserving Probe (300 K, weak CA restraint 0.35, gamma=1.0, torsion=1.0)
    dists_a, hcos_a, ca_a_traj = safe_channel(300.0, 1.0, 0.35, 1.00, n_seeds_a, 0)
    # Channel B: Accelerated Barrier-Response Probe (340 K, ultra-weak CA 0.15, low friction 0.15, sidechain torsion 0.75x)
    dists_b, hcos_b, ca_b_traj = safe_channel(340.0, 0.15, 0.15, 0.75, n_seeds_b, 5000)

    s1_a = _summarize_11(dists_a, d0_ref.astype(np.float32))
    s1_b = _summarize_11(dists_b, d0_ref.astype(np.float32))

    # Dual-Probe Response Delta (B - A): [mean_d, occ3.5, occ4.5, std_d]
    resp_delta = np.column_stack([
        s1_b[:, 0] - s1_a[:, 0],
        s1_b[:, 7] - s1_a[:, 7],
        s1_b[:, 8] - s1_a[:, 8],
        s1_b[:, 1] - s1_a[:, 1],
    ]).astype(np.float32) if n else np.zeros((0, 4), dtype=np.float32)

    # Dynamic Competition (3 dims for A, 3 dims for B)
    comp_a = _dynamic_competition(dists_a, oa, ob)
    comp_b = _dynamic_competition(dists_b, oa, ob)

    # Dynamic H-bond Alignment cos(D-H...A) (A mean/max, B mean/max)
    if n:
        hc_a_flat = hcos_a.reshape(-1, n)
        hc_b_flat = hcos_b.reshape(-1, n)
        hcos_feats = np.column_stack([
            hc_a_flat.mean(axis=0),
            hc_a_flat.max(axis=0),
            hc_b_flat.mean(axis=0),
            hc_b_flat.max(axis=0),
        ]).astype(np.float32)
    else:
        hcos_feats = np.zeros((0, 4), dtype=np.float32)

    # Local CA RMSF per residue (A & B)
    def ca_rmsf(traj: np.ndarray) -> np.ndarray:
        # traj: (S, T, R, 3) -> mean per-seed RMSF (R,)
        # Since CA is weakly restrained to init_pos_A, RMSF around mean position captures true local flexibility
        mean_r = traj.mean(axis=1, keepdims=True)
        sq = ((traj - mean_r) ** 2).sum(axis=-1).mean(axis=1)  # (S, R)
        return np.sqrt(sq).mean(axis=0).astype(np.float32)

    rmsf_a = ca_rmsf(ca_a_traj)
    rmsf_b = ca_rmsf(ca_b_traj)
    rmsf_feats = np.column_stack([
        rmsf_a[ca_a_local],
        rmsf_a[ca_b_local],
        rmsf_b[ca_a_local],
        rmsf_b[ca_b_local],
    ]).astype(np.float32) if n else np.zeros((0, 4), dtype=np.float32)

    probe40 = np.concatenate([s1_a, s1_b, resp_delta, comp_a, comp_b, hcos_feats, rmsf_feats], axis=1).astype(np.float32)
    assert probe40.shape == (n, N_PROBE_FEATS)

    return {
        "protein": prot,
        "probe40": probe40,
        "origin_h_cos": origin_h_cos.astype(np.float32),
        "dh_unit_map": dh_unit_map,
        "valid": vm,
        "max_d0_err": float(max_d0_err),
        "elapsed_s": float(time.time() - t0),
        "platform": platform.getName(),
    }
