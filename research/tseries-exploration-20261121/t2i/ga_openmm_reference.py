"""Measure a standard implicit-solvent OpenMM reference, independent of rankings."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import openmm as mm
from openmm import app,unit

from .explore import record


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--protein",default="1yu5_X")
    parser.add_argument("--frames",type=int,default=10)
    parser.add_argument("--ps-per-frame",type=int,default=10)
    args=parser.parse_args()
    os.environ["OPENMM_CPU_THREADS"]="4"
    path=next((Path("atlas-workspace")/args.protein/"sources").rglob(f"{args.protein}.pdb"))
    t=time.perf_counter()
    pdb=app.PDBFile(str(path))
    model=app.Modeller(pdb.topology,pdb.positions)
    field=app.ForceField("amber14-all.xml","implicit/obc2.xml")
    model.delete([a for a in model.topology.atoms() if a.element==app.element.hydrogen])
    cpu=mm.Platform.getPlatformByName("CPU")
    model.addHydrogens(field,platform=cpu)
    system=field.createSystem(model.topology,nonbondedMethod=app.CutoffNonPeriodic,
                              nonbondedCutoff=1.6*unit.nanometers,constraints=app.HBonds,
                              hydrogenMass=3*unit.amu)
    preparation=time.perf_counter()-t
    errors={}
    t=time.perf_counter()
    for name in ("OpenCL","CPU"):
        integ=mm.LangevinMiddleIntegrator(300*unit.kelvin,1/unit.picosecond,.004*unit.picoseconds)
        integ.setRandomNumberSeed(588)
        try:
            sim=app.Simulation(model.topology,system,integ,mm.Platform.getPlatformByName(name))
            sim.context.setPositions(model.positions)
            break
        except Exception as e:
            errors[name]=str(e)
    else:
        raise RuntimeError(errors)
    startup=time.perf_counter()-t
    t=time.perf_counter()
    sim.minimizeEnergy(maxIterations=50)
    sim.context.setVelocitiesToTemperature(300*unit.kelvin,588)
    sim.step(250)
    warmup=time.perf_counter()-t
    elapsed=[]
    energies=[]
    chunk=args.ps_per_frame*250
    for i in range(args.frames):
        start=time.perf_counter()
        sim.step(chunk)
        state=sim.context.getState(energy=True,positions=True)
        pos=state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        energy=state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        if not np.isfinite(pos).all() or not np.isfinite(energy):
            raise RuntimeError("OpenMM integration was non-finite")
        elapsed.append(time.perf_counter()-start)
        energies.append(energy)
        print(i+1,elapsed[-1],energy,flush=True)
    seconds=sum(elapsed)
    dest=Path("runs/ga_hybrid300")
    dest.mkdir(parents=True,exist_ok=True)
    record(dest/"openmm_reference.json",dict(protein=args.protein,atoms=system.getNumParticles(),
        version=mm.version.version,platform=name,platform_failures=errors,preparation_seconds=preparation,
        context_seconds=startup,warmup_seconds=warmup,elapsed_seconds=seconds,
        integrated_ps=args.frames*args.ps_per_frame,step_fs=4,
        projected_seconds_per_ns=seconds*1000/(args.frames*args.ps_per_frame),energies=energies))


if __name__=="__main__":
    main()
