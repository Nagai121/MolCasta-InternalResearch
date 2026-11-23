"""Paired wall time for OpenMM driver calls at the same physical integration."""
import random
import time
import numpy as np
import openmm as mm
from openmm import app,unit
from tseries.data import cell,shard
from tseries.hb_single_structure import ROOT
from .explore import record
from .ga_native240 import SAMPLES
from .ga_openmm_pilot import build
from .t2i_budget300 import DEST


def test(protein):
    raw,heavy,src,topo,indices,force,sim,reg,tid=build(protein,1)
    with np.load(shard(ROOT,protein,1,100,8.)) as data:
        origin=int(data["origin"][0])
        pair=data["pair"][(data["origin"]==origin)&(data["pair"][:,2]<=6.)]
    start=time.perf_counter()
    random.seed(1010+origin)
    prepared=app.Modeller(topo,raw.trajectory[origin].positions[heavy]*unit.angstrom)
    prepared.addHydrogens(force,platform=mm.Platform.getPlatformByName("CPU"))
    sim.context.setPositions(prepared.positions)
    sim.minimizeEnergy(maxIterations=25)
    initial=sim.context.getState(positions=True).getPositions()
    setup=time.perf_counter()-start
    a,b=indices[pair[:,:2].astype(np.intp)].T
    records=[]; saved={}
    for seed in (1428,1431):
        options=("simulation","integrator") if seed==1428 else ("integrator","simulation")
        for name in options:
            t=time.perf_counter()
            sim.integrator.setRandomNumberSeed(seed)
            sim.context.reinitialize(preserveState=False)
            sim.context.setPositions(initial)
            sim.context.setVelocitiesToTemperature(300*unit.kelvin,seed)
            context=time.perf_counter()-t
            step=sim.step if name=="simulation" else sim.integrator.step
            start=time.perf_counter()
            last=0
            series=[]
            for p in SAMPLES:
                step((p-last)*250)
                x=sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
                series.append(np.linalg.norm(x[a]-x[b],axis=1))
                last=p
            records.append(dict(name=name,seed=seed,seconds=time.perf_counter()-start,context=context))
            saved[(seed,name)]=np.array(series)
    differences=[]
    for seed in (1428,1431):
        a,b=[saved[(seed,n)] for n in ("simulation","integrator")]
        differences.append(dict(seed=seed,max_abs_difference=float(np.abs(a-b).max()),
                                rms=float(np.sqrt(np.mean((a-b)**2))),
                                occupancy_agreement=float(((a<=3.5)==(b<=3.5)).mean())))
    return dict(protein=protein,origin=origin,setup=setup,pairs=len(pair),runs=records,differences=differences)


def main():
    rows=[]
    for protein in ("1yu5_X","3msw_A"):
        rows.append(test(protein))
        record(DEST/"driver.json",dict(rows=rows))
        print("Driver benchmark",protein,flush=True)


if __name__=="__main__":
    main()
