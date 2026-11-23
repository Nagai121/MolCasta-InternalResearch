"""Test whether the native-MD effect can be obtained by minimization alone."""
import random
import time

import numpy as np
import openmm as mm
from openmm import app,unit
from scipy.special import expit,logit

from tseries.data import TEST
from .explore import record,score
from .frontends import data
from .ga_native240 import CONFIRM,DEST,DEV
from .ga_openmm_pilot import build


def control(names):
    parts,_,base=data(names)
    offsets=np.cumsum([0,*[len(p["y"]) for p in parts]])
    rows=[]
    priors=[]
    displacement=[]
    runtimes=[]
    for i,p in enumerate(parts):
        if p["replica"]!=1:
            continue
        raw,heavy,src,topo,indices,force,sim,reg,tid=build(p["protein"],1)
        for a,b in list(zip(np.r_[0,p["ends"][:-1]],p["ends"]))[:3]:
            origin=int(p["origin"][a])
            xyz=raw.trajectory[origin].positions
            block=next(reg.blocks(tid,start=origin,stop=origin+1))
            if not np.allclose(xyz[src],block.positions[0],atol=.002,rtol=0):
                raise RuntimeError("Source alignment changed")
            started=time.perf_counter()
            random.seed(1010+origin)
            model=app.Modeller(topo,xyz[heavy]*unit.angstrom)
            model.addHydrogens(force,platform=mm.Platform.getPlatformByName("CPU"))
            sim.context.setPositions(model.positions)
            sim.minimizeEnergy(maxIterations=25)
            p_min=sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
            runtimes.append(time.perf_counter()-started)
            pair=p["pair"][a:b]
            left,right=indices[pair[:,:2].astype(np.intp)].T
            d_min=np.linalg.norm(p_min[right]-p_min[left],axis=1)
            displacement.append(np.tanh((pair[:,2]-d_min)/.25))
            rows.append(dict(protein=p["protein"],y=p["y"][a:b],pair=pair))
            priors.append(base[offsets[i]+a:offsets[i]+b])
    probability=np.concatenate(priors)
    shift=np.concatenate(displacement)
    lp=logit(probability.clip(1e-6,1-1e-6))
    return dict(proteins=names,baseline=score(rows,probability),
                corrections={str(c):score(rows,expit(lp+c*shift)) for c in (.25,.5)},
                median_seconds=float(np.median(runtimes)))


def main():
    result={}
    for names,label in ((DEV,"development"),(CONFIRM,"first_native"),(TEST,"previous_pilot")):
        result[label]=control(names)
        record(DEST/"minimization_control.json",result)
        print("Minimization control",label,flush=True)


if __name__=="__main__":
    main()
