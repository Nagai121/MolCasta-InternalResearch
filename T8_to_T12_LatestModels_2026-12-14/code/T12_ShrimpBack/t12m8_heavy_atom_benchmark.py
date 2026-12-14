"""T12M8 Part B: Full Heavy-Atom Angstrom Benchmark on the EXACT 8 T7M5 ShrimpBack Benchmark Proteins!

Proteins (all in unseen e05_test): ["6h49_A", "6in7_A", "6gus_A", "6h86_A", "6e7e_A", "6d7y_A", "6jpt_A", "6kty_A"]
Horizons: 10 ns, 50 ns, 100 ns (directly comparable to T7M5_U20_Shrimpback_3DRecon_results.json!)

Compares:
  1. Static X0 (all heavy atoms)
  2. Independent MD Replicas (R1, R2, R3 leave-one-out — exact full-heavy-atom physical limit!)
  3. Existing T7M5 U20 Heavy-Atom ShrimpBack (loaded from T7M5_U20_Shrimpback_3DRecon_results.json)
  4. T12M6 MolCastaCoupled + OpenMM AMBER14+GBn2 100-iter Minimization Bridge (K=3 samples!)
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
T7M5_DIR = ROOT / "experiments" / "T7M5_Shrimpback_3DRecon"
T10M4_DIR = ROOT / "experiments" / "T10M4_ESM650M_U25"
T11M2_DIR = ROOT / "experiments" / "T11M2_Res7_CausalGraph"
T11M3_DIR = ROOT / "experiments" / "T11M3_MultiRadiusSASA"
SB_COORD = T12_DIR / "shrimpback_ref" / "coordinate" / "impl"
for _p in (T12_DIR, T6M2_DIR, SB_COORD):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import coordlib
from train_t6m2_pattern import KNOTS16, linear_interp_weights
from t12m1_extract_and_audit import HORIZONS_NS
from t12m4_collective_domain_gen import compute_anm_modes_np
from t12m6_molcasta_to_shrimpback import MolCastaCoupledDomainNet, N_MODES, extract_molcasta_cond_all_horizons
from t12m8_angstrom_benchmark import kabsch_align, local_patch_rmsd, pairwise_dist_matrix

T7M5_PROTS = ["6h49_A", "6in7_A", "6gus_A", "6h86_A", "6e7e_A", "6d7y_A", "6jpt_A", "6kty_A"]
EVAL_H_IDX = [(3, 10.0), (5, 50.0), (6, 100.0)]


def extract_heavy_replicas(pdir: Path, pid: str) -> dict:
    pdb = pdir / f"{pid}.pdb"
    u0 = mda.Universe(str(pdb))
    hv0 = u0.select_atoms("protein and not name H* and not name 1H* and not name 2H* and not name 3H*")
    ca_mask = np.array([a.name == "CA" for a in hv0], dtype=bool)
    bb_mask = np.array([a.name in ("N", "CA", "C", "O") for a in hv0], dtype=bool)
    sc_mask = ~bb_mask
    res_ids = np.array([a.resindex for a in hv0], dtype=np.int64)
    x0_hv = hv0.positions.astype(np.float64).copy()

    reps = []
    for r in (1, 2, 3):
        u = mda.Universe(str(pdb), str(pdir / f"{pid}_R{r}.xtc"))
        hv = u.select_atoms("protein and not name H* and not name 1H* and not name 2H* and not name 3H*")
        n_f = len(u.trajectory)
        coords = []
        for _, h_ns in EVAL_H_IDX:
            fi = min(n_f - 1, int(round((h_ns / 100.0) * (n_f - 1))))
            u.trajectory[fi]
            coords.append(hv.positions.astype(np.float64).copy())
        reps.append(np.stack(coords, axis=0))  # (3_h, N_hv, 3)
    return {
        "x0_hv": x0_hv, "ca_mask": ca_mask, "sc_mask": sc_mask, "res_ids": res_ids,
        "reps_hv": np.stack(reps, axis=0),  # (3_rep, 3_h, N_hv, 3)
        "pdb_path": str(pdb),
    }


def lift_and_openmm_minimize(pdb_path: str, ca_pred_list: list[np.ndarray], ff, pname: str) -> list[np.ndarray]:
    """Lift each CA prediction to full heavy atoms via rigid-residue shift + 100-iter OpenMM AMBER14+GBn2 minimization."""
    pdb = app.PDBFile(pdb_path)
    mod = app.Modeller(pdb.topology, pdb.positions)
    mod.delete([a for a in mod.topology.atoms() if a.element == app.element.hydrogen])
    mod.addHydrogens(ff, pH=7.0)

    pos_nm = np.array([[p.x, p.y, p.z] for p in mod.positions.value_in_unit(unit.nanometer)], dtype=np.float64)
    hv_atoms = [a for a in mod.topology.atoms() if a.element != app.element.hydrogen]
    ca_atoms = [a for a in mod.topology.atoms() if a.name == "CA"]
    ca0_A = pos_nm[[a.index for a in ca_atoms]] * 10.0
    w = np.ones(len(ca0_A), dtype=np.float64) / len(ca0_A)

    sys_mm = ff.createSystem(mod.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
    sim = app.Simulation(mod.topology, sys_mm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName(pname))

    out_hv_list = []
    for ca_pred in ca_pred_list:
        R = coordlib.kabsch(ca_pred.astype(np.float64), ca0_A, w)[0]
        ca_al = (ca_pred.astype(np.float64) - ca_pred.mean(0)) @ R.T + ca0_A.mean(0)
        d_nm = (ca_al - ca0_A) / 10.0
        p_sh = pos_nm.copy()
        for ri, res in enumerate(mod.topology.residues()):
            if ri < len(d_nm):
                for a in res.atoms():
                    p_sh[a.index] += d_nm[ri]
        sim.context.setPositions([mm.Vec3(*p) for p in p_sh] * unit.nanometer)
        sim.minimizeEnergy(maxIterations=100)
        pos_rel = np.array([[p.x, p.y, p.z] for p in sim.context.getState(getPositions=True).getPositions().value_in_unit(unit.nanometer)]) * 10.0
        out_hv_list.append(pos_rel[[a.index for a in hv_atoms]])
    return out_hv_list


def eval_heavy_pair(P_hv: np.ndarray, Y_hv: np.ndarray, ca_mask: np.ndarray, sc_mask: np.ndarray, ca_patches: list[np.ndarray]) -> dict:
    # Global Kabsch on all heavy atoms
    P_al, hv_rmsd = kabsch_align(P_hv, Y_hv)
    _, ca_rmsd = kabsch_align(P_hv[ca_mask], Y_hv[ca_mask])
    # Sidechain RMSD in global heavy-atom frame
    sc_rmsd = float(np.sqrt(np.mean(((P_al[sc_mask] - Y_hv[sc_mask]) ** 2).sum(axis=-1)))) if sc_mask.any() else 0.0
    loc_ca = local_patch_rmsd(P_hv[ca_mask], Y_hv[ca_mask], ca_patches)
    # Pairwise CA distance MAE
    dP = pairwise_dist_matrix(P_hv[ca_mask])
    dY = pairwise_dist_matrix(Y_hv[ca_mask])
    iu = np.triu_indices(len(dP), k=2)
    dmae_ca = float(np.mean(np.abs(dP[iu] - dY[iu])))
    return {"heavy_rmsd_A": hv_rmsd, "ca_rmsd_A": ca_rmsd, "sc_rmsd_A": sc_rmsd, "local10_ca_rmsd_A": loc_ca, "ca_dist_mae_A": dmae_ca}


def main() -> None:
    t0 = time.perf_counter()
    torch.manual_seed(20261902); np.random.seed(20261902)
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
    print(f"=== T12M8 Part B: Full Heavy-Atom Angstrom Benchmark on 8 T7M5 Proteins (OpenMM={pname}) ===", flush=True)

    K = 3
    agg_rows = {"Static_X0": [], "MD_Replicas": [], "T12M6_OpenMM_Mean": [], "T12M6_OpenMM_MinK3": []}
    per_prot = {}

    for pid in T7M5_PROTS:
        if pid not in test_map or pid not in xtc_dirs:
            print(f"  Skipping {pid} (missing)", flush=True)
            continue
        tp = time.perf_counter()
        hv = extract_heavy_replicas(xtc_dirs[pid], pid)
        it = test_map[pid]
        x0_ca = hv["x0_hv"][hv["ca_mask"]]
        d0_ca = pairwise_dist_matrix(x0_ca)
        ca_patches = [np.where(d0_ca[i] <= 10.0)[0] for i in range(len(x0_ca))]

        # Predict K=3 CA samples at 10, 50, 100 ns -> OpenMM full-atom minimize
        mc_all = extract_molcasta_cond_all_horizons(pid, int(it["n_res"]), k16_te[pid], esm_d, sasa42_d, ih_mat).to(dev)
        m0_np, isq0_np = compute_anm_modes_np(it["x0"].numpy().astype(np.float64), N_MODES)
        m0, isq0 = torch.from_numpy(m0_np).to(dev), torch.from_numpy(isq0_np).to(dev)

        ca_preds_flat = []
        with torch.no_grad():
            for ti, _ in EVAL_H_IDX:
                px = m_mc(it["x0"].to(dev), it["aa_ids"].to(dev), m0, isq0, dt_ns=HORIZONS_NS[ti], mc_cond=mc_all[ti], n_samples=K, stochastic=True).cpu().numpy()
                for k in range(K):
                    ca_preds_flat.append(px[k])

        hv_preds_flat = lift_and_openmm_minimize(hv["pdb_path"], ca_preds_flat, ff, pname)
        if len(hv_preds_flat[0]) != len(hv["x0_hv"]):
            print(f"  Skipping {pid} (heavy atom count mismatch {len(hv_preds_flat[0])} vs {len(hv['x0_hv'])})", flush=True)
            continue

        # Reshape (3_h, K, N_hv, 3)
        hv_preds = np.stack(hv_preds_flat, axis=0).reshape(3, K, len(hv["x0_hv"]), 3)

        p_st, p_md, p_t12m, p_t12min = [], [], [], []
        for hi in range(3):
            Y_h = hv["reps_hv"][:, hi]  # (3, N_hv, 3)
            # Static X0 vs 3 replicas
            for r in range(3):
                p_st.append(eval_heavy_pair(hv["x0_hv"], Y_h[r], hv["ca_mask"], hv["sc_mask"], ca_patches))
            # Independent MD Replicas (3 unordered pairs)
            for i in range(3):
                for j in range(i + 1, 3):
                    p_md.append(eval_heavy_pair(Y_h[i], Y_h[j], hv["ca_mask"], hv["sc_mask"], ca_patches))
            # T12M6 + OpenMM: mean across K x 3 and best-of-K per replica
            for r in range(3):
                cand = [eval_heavy_pair(hv_preds[hi, k], Y_h[r], hv["ca_mask"], hv["sc_mask"], ca_patches) for k in range(K)]
                p_t12m.extend(cand)
                best_k = min(cand, key=lambda d: d["heavy_rmsd_A"])
                p_t12min.append(best_k)

        def _mean_d(lst):
            return {k: round(float(np.mean([x[k] for x in lst])), 4) for k in lst[0]}

        per_prot[pid] = {
            "Static_X0": _mean_d(p_st),
            "MD_Replicas": _mean_d(p_md),
            "T12M6_OpenMM_Mean": _mean_d(p_t12m),
            "T12M6_OpenMM_MinK3": _mean_d(p_t12min),
        }
        agg_rows["Static_X0"].append(per_prot[pid]["Static_X0"])
        agg_rows["MD_Replicas"].append(per_prot[pid]["MD_Replicas"])
        agg_rows["T12M6_OpenMM_Mean"].append(per_prot[pid]["T12M6_OpenMM_Mean"])
        agg_rows["T12M6_OpenMM_MinK3"].append(per_prot[pid]["T12M6_OpenMM_MinK3"])
        print(
            f"  [{pid}] ({time.perf_counter()-tp:.1f}s) HeavyRMSD: Static={per_prot[pid]['Static_X0']['heavy_rmsd_A']:.3f}A | "
            f"MD_Rep={per_prot[pid]['MD_Replicas']['heavy_rmsd_A']:.3f}A | "
            f"T12M6+OpenMM Mean={per_prot[pid]['T12M6_OpenMM_Mean']['heavy_rmsd_A']:.3f}A MinK3={per_prot[pid]['T12M6_OpenMM_MinK3']['heavy_rmsd_A']:.3f}A",
            flush=True,
        )

    # Load existing T7M5 U20 Heavy-Atom ShrimpBack summary for direct side-by-side comparison
    t7m5_json = json.loads((T7M5_DIR / "T7M5_U20_Shrimpback_3DRecon_results.json").read_text(encoding="utf-8"))
    summary = {k: {m: round(float(np.mean([x[m] for x in v])), 4) for m in v[0]} for k, v in agg_rows.items() if v}
    summary["T7M5_Existing_Ref"] = t7m5_json["summary"]

    print(f"\n=== SUMMARY ACROSS {len(per_prot)} T7M5 HEAVY-ATOM PROTEINS (10, 50, 100 ns, Angstrom) ===", flush=True)
    for k in ("Static_X0", "MD_Replicas", "T12M6_OpenMM_Mean", "T12M6_OpenMM_MinK3"):
        d = summary[k]
        print(f"  [{k:20s}] HeavyRMSD={d['heavy_rmsd_A']:.3f}A | CA_RMSD={d['ca_rmsd_A']:.3f}A | SidechainRMSD={d['sc_rmsd_A']:.3f}A | Loc10_CA={d['local10_ca_rmsd_A']:.3f}A | CA_DistMAE={d['ca_dist_mae_A']:.3f}A", flush=True)
    print(f"  [T7M5 Ref (1-rep R1) ] Static={t7m5_json['summary']['static_t0']['mean_heavy_rmsd_A']:.3f}A | U20_G2={t7m5_json['summary']['u20_gear2_4ps']['mean_heavy_rmsd_A']:.3f}A | Oracle_LR={t7m5_json['summary']['oracle_lr']['mean_heavy_rmsd_A']:.3f}A", flush=True)

    out_path = T12_DIR / "t12m8_heavy_atom_benchmark.json"
    out_path.write_text(json.dumps({"summary": summary, "per_protein": per_prot}, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
