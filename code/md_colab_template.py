"""Colab T4 worker: short real all-atom MD from single structures (t3).

Payload: one replica's md_inputs npz, base64-embedded by the generator.
Per origin: Amber ff14SB + GBn2 implicit solvent, Langevin 300 K,
2 fs, minimize 200 iters, velocities seeded per origin, 100 ps with
frames every 2 ps (50 frames). Computes the same 17 window statistics
as win_build._series_stats on the donor-acceptor distance series
(w10 block from the last 10 frames, w50 block from all 50, plus the
Ca-Ca std), following the CG trial's forward-series convention.
Output: W_md + win_idx printed as base64 between markers.
"""
import base64
import io
import subprocess
import sys
import time
import zlib

try:
    import openmm  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openmm"],
                   check=True)
    import openmm  # noqa: F401

import numpy as np
import openmm as mm
from openmm import app, unit

PAYLOAD = "__PAYLOAD__"
TID = "__TID__"
HB_DIST = 3.5
RENAME = {"CD": "CD1", "OT1": "O", "OT2": "OXT"}
ELEM = {"C": app.element.carbon, "N": app.element.nitrogen,
        "O": app.element.oxygen, "S": app.element.sulfur}


def series_stats(series):
    W = series.shape[0]
    mean = series.mean(axis=0)
    mn = series.min(axis=0)
    std = series.std(axis=0)
    tt = np.linspace(0.0, 1.0, W)
    tc = tt - tt.mean()
    slope = (tc[:, None] * (series - mean)).sum(axis=0) / (tc * tc).sum()
    bonded = series <= HB_DIST
    frac35 = bonded.mean(axis=0)
    frac45 = (series <= 4.5).mean(axis=0)
    maxrun = np.zeros(series.shape[1])
    run = np.zeros(series.shape[1])
    for f in range(W):
        run = np.where(bonded[f], run + 1, 0)
        maxrun = np.maximum(maxrun, run)
    runlen = run
    return np.stack([mean, mn, std, slope, frac35, frac45, runlen, maxrun])


def build_topology(names, res_idx, res_names):
    top = app.Topology()
    chain = top.addChain()
    cur_i = None
    cur = None
    for nm, ri, rn in zip(names, res_idx, res_names):
        if cur_i is None or int(ri) != cur_i:
            cur = top.addResidue(str(rn), chain)
            cur_i = int(ri)
        nm = str(nm)
        if rn == "ILE" or nm in ("OT1", "OT2"):
            nm = RENAME.get(nm, nm)
        top.addAtom(nm, ELEM[nm[0]], cur)
    top.createStandardBonds()
    return top


def main():
    raw = base64.b64decode(PAYLOAD)
    d = np.load(io.BytesIO(raw))
    pos = d["pos"]                      # (10, natoms, 3) Angstrom
    origins = d["origins"]
    names = [str(x) for x in d["names"]]
    res_idx = d["res_idx"]
    res_names = [str(x) for x in d["res_names"]]
    ca_idx = d["ca_idx"]
    win_idx = d["win_idx"]
    d_atom, a_atom = d["d_atom"], d["a_atom"]
    d_res, a_res = d["d_res"], d["a_res"]
    row_origin = d["row_origin"]

    plats = [mm.Platform.getPlatform(i).getName()
             for i in range(mm.Platform.getNumPlatforms())]
    print("platforms:", plats, flush=True)
    plat_name = "CUDA" if "CUDA" in plats else ("OpenCL" if "OpenCL" in plats else "CPU")
    print("using platform:", plat_name, flush=True)

    top = build_topology(names, res_idx, res_names)
    ff = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
    seed0 = zlib.crc32(TID.encode())
    W = np.zeros((len(win_idx), 17), dtype=np.float32)

    for oi, t in enumerate(origins):
        t00 = time.time()
        xyz = pos[oi].astype(np.float64) / 10.0
        modeller = app.Modeller(top, xyz * unit.nanometer)
        modeller.addHydrogens(ff)
        # map (residue order, atom name) -> modeller atom index
        amap = {}
        for atom in modeller.topology.atoms():
            amap[(atom.residue.index, atom.name)] = atom.index
        res_of_atom = res_idx  # original atom -> residue ordinal position
        # residue ordinal for original atoms: rank of res_idx values
        uniq = np.unique(res_idx)
        rank = {int(v): i for i, v in enumerate(uniq)}

        def midx(atom_i):
            ri = rank[int(res_of_atom[atom_i])]
            nm = names[atom_i]
            rn = res_names[atom_i]
            if rn == "ILE" or nm in ("OT1", "OT2"):
                nm = RENAME.get(nm, nm)
            return amap[(ri, nm)]

        rows = np.where(row_origin == t)[0]
        md_d = np.array([midx(int(d_atom[r])) for r in rows])
        md_a = np.array([midx(int(a_atom[r])) for r in rows])
        md_cd = np.array([midx(int(ca_idx[int(d_res[r])])) for r in rows])
        md_ca = np.array([midx(int(ca_idx[int(a_res[r])])) for r in rows])

        system = ff.createSystem(modeller.topology,
                                 nonbondedMethod=app.NoCutoff,
                                 constraints=app.HBonds)
        integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin,
                                            1 / unit.picosecond,
                                            0.002 * unit.picoseconds)
        sim = app.Simulation(modeller.topology, system, integ,
                             mm.Platform.getPlatformByName(plat_name))
        sim.context.setPositions(modeller.positions)
        sim.minimizeEnergy(maxIterations=200)
        sim.context.setVelocitiesToTemperature(300 * unit.kelvin,
                                               seed0 + int(t))
        frames = []
        for _ in range(50):
            integ.step(1000)
            st = sim.context.getState(getPositions=True)
            frames.append(st.getPositions(asNumpy=True)
                          .value_in_unit(unit.nanometer))
        F = np.stack(frames) * 10.0  # (50, natoms_all, 3) Angstrom
        ser = np.linalg.norm(F[:, md_d] - F[:, md_a], axis=2).T  # (rows, 50)
        cser = np.linalg.norm(F[:, md_cd] - F[:, md_ca], axis=2).T
        s50 = series_stats(ser.T)
        s10 = series_stats(ser[:, -10:].T)
        W[rows] = np.concatenate(
            [s10, s50, cser.std(axis=1, keepdims=True).T], axis=0).T
        del sim, system, integ, modeller
        print(f"origin {t} done {time.time() - t00:.1f}s rows {len(rows)}",
              flush=True)

    buf = io.BytesIO()
    np.savez_compressed(buf, W_md=W, win_idx=win_idx)
    b64 = base64.b64encode(buf.getvalue()).decode()
    print("RESULT_B64_BEGIN")
    for i in range(0, len(b64), 60000):
        print(b64[i:i + 60000])
    print("RESULT_B64_END")


if __name__ == "__main__":
    main()
