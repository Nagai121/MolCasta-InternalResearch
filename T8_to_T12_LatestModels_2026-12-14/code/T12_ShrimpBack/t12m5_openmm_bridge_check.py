"""T12M5: Fast OpenMM AMBER14+GBn2 Full-Atom Energy & Stereochemical Bridge Verification on T12M4 Outputs."""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import torch

warnings.filterwarnings("ignore")

ROOT = Path(r"d:\KineScope")
T12_DIR = ROOT / "experiments" / "T12_ShrimpBack_Iterative"
sys.path.insert(0, str(T12_DIR))
sys.path.insert(0, str(T12_DIR / "shrimpback_ref" / "coordinate" / "impl"))

import coordlib
from t12m1_extract_and_audit import geom_validity
from t12m4_collective_domain_gen import CollectiveDomainEnergyNet, compute_anm_modes_np


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = torch.load(T12_DIR / "t12_ca_dataset.pt", map_location="cpu", weights_only=False)
    ck = torch.load(T12_DIR / "T12M4_CollectiveDomain.pt", map_location="cpu", weights_only=False)
    model = CollectiveDomainEnergyNet(d=128, n_modes=16, d_z=32, dropout=0.0).to(dev).eval()
    model.load_state_dict(ck["state_dict"])

    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    plats = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    pname = "CUDA" if "CUDA" in plats else ("OpenCL" if "OpenCL" in plats else "CPU")
    print(f"=== T12M5: OpenMM Full-Atom AMBER14+GBn2 Energy Bridge Check (platform={pname}) ===", flush=True)

    results = {}
    for it in ds["test"][:4]:
        t0 = time.perf_counter()
        pid = it["protein"]
        x0_np = it["x0"].numpy().astype(np.float64)
        m_np, isq_np = compute_anm_modes_np(x0_np, 16)
        with torch.no_grad():
            pred = model(
                it["x0"].to(dev), it["aa_ids"].to(dev),
                torch.from_numpy(m_np).to(dev), torch.from_numpy(isq_np).to(dev),
                dt_ns=50.0, n_samples=1, stochastic=True,
            )[0].cpu().numpy().astype(np.float64)

        pdb = app.PDBFile(it["pdb_path"])
        mod = app.Modeller(pdb.topology, pdb.positions)
        mod.delete([a for a in mod.topology.atoms() if a.element == app.element.hydrogen])
        mod.addHydrogens(ff, pH=7.0)
        pos_nm = np.array([[p.x, p.y, p.z] for p in mod.positions.value_in_unit(unit.nanometer)])
        ca_a = [a for a in mod.topology.atoms() if a.name == "CA"]
        if len(ca_a) != len(pred):
            continue
        ca0 = pos_nm[[a.index for a in ca_a]] * 10.0
        w = np.ones(len(ca0)) / len(ca0)
        R = coordlib.kabsch(pred, ca0, w)[0]
        ca_al = (pred - pred.mean(0)) @ R.T + ca0.mean(0)
        d_nm = (ca_al - ca0) / 10.0
        p_sh = pos_nm.copy()
        for ri, res in enumerate(mod.topology.residues()):
            for a in res.atoms():
                p_sh[a.index] += d_nm[ri]

        sys_mm = ff.createSystem(mod.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
        sim = app.Simulation(mod.topology, sys_mm, mm.VerletIntegrator(0.002 * unit.picosecond), mm.Platform.getPlatformByName(pname))

        sim.context.setPositions(mod.positions)
        sim.minimizeEnergy(maxIterations=80)
        e_nat = float(sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))

        sim.context.setPositions([mm.Vec3(*p) for p in p_sh] * unit.nanometer)
        e_raw = float(sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))

        sim.minimizeEnergy(maxIterations=100)
        st = sim.context.getState(getPositions=True, getEnergy=True)
        e_min = float(st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        ca_rel = np.array([[p.x, p.y, p.z] for p in st.getPositions().value_in_unit(unit.nanometer)])[[a.index for a in ca_a]] * 10.0

        shift_a = float(np.sqrt(coordlib.kabsch(ca_al, ca_rel, w)[2]))
        rmsd_x0 = float(np.sqrt(coordlib.kabsch(ca0, ca_rel, w)[2]))
        gv = geom_validity(ca_rel)
        dt_s = time.perf_counter() - t0
        results[pid] = {
            "time_s": round(dt_s, 1),
            "E_nat_kJ": round(e_nat, 0),
            "E_raw_lifted_kJ": round(e_raw, 0),
            "E_min_kJ": round(e_min, 0),
            "dE_raw_kJ": round(e_raw - e_nat, 0),
            "dE_min_kJ": round(e_min - e_nat, 0),
            "ca_shift_by_min_A": round(shift_a, 3),
            "ca_rmsd_from_X0_A": round(rmsd_x0, 3),
            "bond_mae_after_A": round(gv["bond_mae_A"], 4),
            "clashes_after": gv["clashes_lt35"],
        }
        print(
            f"  [{pid}] ({dt_s:.1f}s) | E_nat={e_nat:.0f} -> E_raw={e_raw:.0f} (dE={e_raw-e_nat:+.0f}) "
            f"-> E_min={e_min:.0f} kJ/mol (dE={e_min-e_nat:+.0f}) | min_shift={shift_a:.3f}A | RMSD_from_X0={rmsd_x0:.3f}A | BondMAE={gv['bond_mae_A']:.4f}A Clash={gv['clashes_lt35']}",
            flush=True,
        )

    (T12_DIR / "t12m5_openmm_bridge_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
