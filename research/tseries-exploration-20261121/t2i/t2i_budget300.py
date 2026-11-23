"""Fixed-budget native-MD branching and 300 readouts."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import openmm as mm
from openmm import app, unit
from scipy.special import expit
import torch

from tseries.data import TEST
from .explore import record, score
from .ga_evidence300 import arrays as t2_arrays, fit, infer
from .ga_native240 import CONFIRM, DEV, SAMPLES, simulate
from .ga_openmm_pilot import build
from .t2i0001_speed300 import old_model
from .t2i0001_speed_fresh import PROTEINS

DEST=Path("runs/t2i_budget300")
SCHEDULES=((100,1),(50,2),(25,4),(100,2),(25,2))
RECIPES=("logloss","brier_joint","rank_joint","temperature","gated","shrink")


def branch(rows,timing):
    aligned={}
    complete=[]; costs_kept=[]
    for row, measured in zip(rows,timing):
        protein,origin=row["protein"],row["origin"]
        path=DEST/f"{protein}-{origin}.npz"
        failed=path.with_suffix(".failed.json")
        if failed.exists():
            continue
        pair=row["pair"]
        if not path.exists():
            if protein not in aligned:
                aligned[protein]=build(protein,1)
            raw,heavy,src,topo,indices,force,sim,reg,tid=aligned[protein]
            xyz=raw.trajectory[origin].positions
            snapshot=next(reg.blocks(tid,start=origin,stop=origin+1))
            if not np.allclose(xyz[src],snapshot.positions[0],atol=.002,rtol=0):
                raise ValueError("Origin alignment changed")
            start=time.perf_counter()
            random.seed(1010+origin)
            mod=app.Modeller(topo,xyz[heavy]*unit.angstrom)
            mod.addHydrogens(force,platform=mm.Platform.getPlatformByName("CPU"))
            sim.context.setPositions(mod.positions)
            sim.minimizeEnergy(maxIterations=25)
            initial=sim.context.getState(positions=True).getPositions()
            setup_seconds=time.perf_counter()-start
            left,right=indices[pair[:,:2].astype(np.intp)].T
            all_d=[]; context=[]; production=[]; retries=[]
            for branch_id in (2,3):
                dt,dp=0.,0.
                for retry in range(5):
                    seed=40000+origin*4+branch_id+retry*100000
                    t=time.perf_counter()
                    sim.integrator.setRandomNumberSeed(seed)
                    sim.context.reinitialize(preserveState=False)
                    sim.context.setPositions(initial)
                    sim.context.setVelocitiesToTemperature(300*unit.kelvin,seed)
                    dt+=time.perf_counter()-t
                    t=time.perf_counter()
                    ds=[]; start=0
                    try:
                        for stop in (s for s in SAMPLES if s<=25):
                            sim.step((stop-start)*250)
                            coords=sim.context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
                            ds.append(np.linalg.norm(coords[right]-coords[left],axis=1))
                            start=stop
                        if not np.isfinite(ds).all():
                            raise ValueError("Nonfinite coordinates")
                    except (mm.OpenMMException,ValueError):
                        dp+=time.perf_counter()-t
                        print("retry",protein,origin,branch_id,seed,flush=True)
                        if retry==4:
                            record(failed,dict(protein=protein,origin=origin,failed_branch=branch_id,
                                               last_seed=seed,attempts=5,attempt_seconds=dt+dp))
                            break
                        continue
                    dp+=time.perf_counter()-t
                    retries.append(retry)
                    break
                if failed.exists():
                    break
                context.append(dt)
                production.append(dp)
                all_d.append(ds)
            if failed.exists():
                continue
            all_d=np.asarray(all_d,dtype=np.float32)
            if not np.isfinite(all_d).all():
                raise ValueError(f"Nonfinite trajectory for {protein}/{origin}")
            with path.with_suffix(".tmp").open("wb") as output:
                np.savez(output,pair=pair,tracks=all_d,prep=setup_seconds,context=context,production=production,retries=retries)
            path.with_suffix(".tmp").replace(path)
            print("extra branches",protein,origin,round(sum(production),2),flush=True)
        with np.load(path) as data:
            if not np.array_equal(data["pair"],pair):
                raise RuntimeError("Candidate order changed")
            row["extra"]=data["tracks"]
            row["extra_seconds"]=float(data["context"].sum()+data["production"].sum())
        complete.append(row)
        costs_kept.append(measured)
    return complete,costs_kept


def raw(row,w,n):
    original=row["tracks"][:n,np.asarray(SAMPLES)<=w]
    return np.concatenate((original,row["extra"]),axis=0) if n==4 else original


def features(row,w,n):
    d=row["pair"][:,2]
    t=raw(row,w,n)
    z=t-d
    close=np.tanh(-z.mean(1)/.25)
    soft=expit((3.5-t)/.2).mean(1)
    occ=(t<=3.5).mean(1)
    b=np.c_[close.mean(0),occ.mean(0),soft.mean(0)]
    agree=np.c_[close.std(0),occ.std(0),close.min(0),occ.min(0),
                (close>0).mean(0),((t<=3.5).any(1)).mean(0)]
    tail=np.c_[np.median(z,axis=(0,1)),np.quantile(z,.25,axis=(0,1)),z.min((0,1))]
    endpoints=np.c_[z[:,-1].mean(0),z[:,-1].std(0),(z[:,-1]-z[:,0]).mean(0)]
    reliability=np.exp(-close.std(0)-occ.std(0))
    e=soft.mean(0)+.01
    contest=[]
    for a in row["pair"][:,:2].astype(np.intp).T:
        shares=np.bincount(a,weights=e)[a]
        contest.extend((e/(.05+shares),e-(shares-e)/np.maximum(np.bincount(a)[a]-1,1)))
    c=np.column_stack(contest)
    context=np.c_[d,close.mean(0)*np.exp(-((d-4.2)/1.2)**2)]
    return dict(basic=b, mean=b[:,:1], occupancy=b[:,1:], agreement=np.c_[b,agree],
                weighted=np.c_[b,b*reliability[:,None]],tail=np.c_[b,tail],
                endpoint=np.c_[b,endpoints],context=np.c_[b,context],competition=np.c_[b,c],
                combined=np.c_[b,agree,tail,endpoints,c,context])


def matrix(rows,w,n):
    entries=[features(row,w,n) for row in rows]
    return {k:np.concatenate([entry[k] for entry in entries]).astype(np.float32) for k in entries[0]}


def costs(rows,timing,w,n):
    k=SAMPLES.index(w)
    count=min(n,2)
    core=[np.asarray(t["integrated_seconds"])[:count,k].sum() for t in timing]
    total=[t["prep"]+sum(t["contexts"][:count])+c for t,c in zip(timing,core)]
    if n==4:
        total=[c+row["extra_seconds"] for c,row in zip(total,rows)]
    return float(np.mean(total))


def acquire(names):
    rows,timing=simulate(names)
    return branch(rows,timing)


def train():
    torch.set_num_threads(3)
    DEST.mkdir(parents=True,exist_ok=True)
    rows,timing=acquire(DEV)
    base=np.concatenate([r["frozen"] for r in rows])
    y=np.concatenate([r["y"] for r in rows])
    group=np.concatenate([np.full(len(r["y"]),r["protein"]) for r in rows])
    trial={}
    for w,n in SCHEDULES:
        for name,x in matrix(rows,w,n).items():
            for mode in RECIPES:
                p=np.empty(len(y),np.float32)
                for protein in DEV:
                    held=group==protein
                    state=fit(x[~held],base[~held],y[~held],mode)
                    p[held]=infer(x[held],base[held],state)
                state=fit(x,base,y,mode)
                k=f"{w}/{n}/{name}/{mode}"
                file=k.replace("/","-")+".pt"
                torch.save(state,DEST/file)
                trial[k]=dict(metrics=score(rows,p),seconds=costs(rows,timing,w,n),checkpoint=file)
        record(DEST/"development.json",dict(baseline=score(rows,base),trial=trial))
        print(w,n,len(trial),flush=True)
    locked=[max((k for k in trial if k.startswith(f"{w}/{n}/")),
                key=lambda k:(trial[k]["metrics"]["auprc"],-trial[k]["metrics"]["r80"]))
                for w,n in SCHEDULES]
    record(DEST/"locked.json",dict(selected=locked))
    return trial,locked


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--confirmation-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(3)
    if args.confirmation_only:
        trial=json.loads((DEST/"development.json").read_bytes())["trial"]
        if len(trial)!=300:
            raise ValueError("Checkpoints incomplete")
        locked=json.loads((DEST/"locked.json").read_bytes())["selected"]
    else:
        trial,locked=train()
    original=old_model()
    for names,label in ((CONFIRM,"earlier3"),(TEST,"earlier4"),(PROTEINS,"earlier2")):
        rows,timing=acquire(names)
        base=np.concatenate([r["frozen"] for r in rows])
        p0=infer(t2_arrays(rows,100)["basic"],base,original)
        results={}
        for k in locked:
            w,n,name,mode=k.split("/")
            w,n=int(w),int(n)
            state=torch.load(DEST/trial[k]["checkpoint"],map_location="cpu",weights_only=True)
            p=infer(matrix(rows,w,n)[name],base,state)
            results[k]=dict(metrics=score(rows,p),seconds=costs(rows,timing,w,n))
        # Matched readout architecture/recipe across the three equal budgets.
        fixed={}
        for w,n in SCHEDULES[:3]:
            key=f"{w}/{n}/basic/temperature"
            state=torch.load(DEST/trial[key]["checkpoint"],map_location="cpu",weights_only=True)
            fixed[key]=dict(metrics=score(rows,infer(matrix(rows,w,n)["basic"],base,state)),
                            seconds=costs(rows,timing,w,n))
        record(DEST/f"{label}.json",dict(proteins=names,frozen=score(rows,base),
                                       t2i0001=score(rows,p0),t2i_seconds=costs(rows,timing,100,2),
                                       selected=results,matched=fixed))
        print("Confirmed",label,flush=True)


if __name__=="__main__":
    main()
