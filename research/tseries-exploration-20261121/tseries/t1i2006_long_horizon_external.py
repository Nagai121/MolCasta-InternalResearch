"""Frozen T1I2006 / 90ns-trained sidecars extrapolated to 100-990ns.

A genuine out-of-domain evaluation: sidecars are trained ONLY on the original
eight ATLAS calibration proteins (90ns endpoint); no external trajectories
are used in fitting or selecting the model. All observed input is 0..1ns.
External datasets: Fs peptide (500ns) and FLuc fragment (1 microsecond).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import traceback
from pathlib import Path

import mdtraj as md
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss

from .t1i2006_initial_history_100 import (
    select_pool, prepare_model, get_protein, predict_snapshot, learner,
    HORIZONS,
)
from .data import cell
from .features import _mic

DEST=Path(os.environ.get("LONG_HORIZON_OUT","long_horizon_out"))
DEST.mkdir(parents=True,exist_ok=True)
ROOT=Path(os.environ.get("LONG_DATA_ROOT","long_md"))
# Horizon always measured relative to 1ns; target absolute time is horizon+1 ns
HORIZONS_EXTERNAL={
    "fs": (30,50,90,100,200,300,400,490),
    "fluc": (30,50,90,100,200,300,500,750,990),
}

def report_metric(y,p):
    y=np.asarray(y,dtype=np.uint8)
    p=np.clip(np.asarray(p,dtype=np.float64),1e-7,1-1e-7)
    n=len(y); k=int(y.sum())
    return {"n":n,"positive":k,"prevalence":float(y.mean()),
        "auc":float(roc_auc_score(y,p)) if 0<k<n else None,
        "auprc":float(average_precision_score(y,p)) if 0<k<n else None,
        "brier":float(brier_score_loss(y,p)), "logloss":float(log_loss(y,p,labels=[0,1]))}

def make_calibration():
    selected,_=select_pool(160)
    proteins=selected[:8]
    print("CALIBRATION_PROTEINS",proteins,flush=True)
    model=prepare_model()
    replicas=[]
    for prot in proteins:
        replicas+=get_protein(prot,model)
    # The original 100-protein study learned matched static vs history
    # calibrators separately at each horizon. Here freeze the 90ns versions.
    y=np.concatenate([r["label"][:,5] for r in replicas])
    sx=np.concatenate([r["static"] for r in replicas])
    hx=np.concatenate([r["enriched"] for r in replicas])
    s=learner(sx,y); h=learner(hx,y)
    return model,s,h,proteins

def box_for(traj,k):
    if traj.unitcell_vectors is not None:
        matrix=traj.unitcell_vectors[k].astype(np.float32)*10
        if np.isfinite(matrix).all() and np.linalg.det(matrix)>0:
            return cell(matrix)
    return np.asarray([1000.,1000.,1000.],dtype=np.float32)

def choose_topology(xtc,pdbs):
    # The PDB should contain the same atom indexing as the XTC. Probe
    # only the first frame to identify the correct topology, never assume.
    with md.formats.XTCTrajectoryFile(str(xtc),"r") as stream:
        xyz,_,_,_=stream.read(n_frames=1)
    n=xyz.shape[1]
    matches=[]
    for p in pdbs:
        try:
            top=md.load_pdb(str(p))
            if top.n_atoms==n:
                common=len(os.path.commonprefix([str(xtc),str(p)]))
                matches.append((common,p,top))
        except Exception as e:
            print("PDB_PROBE_FAILURE",p,str(e)[:150],flush=True)
    if not matches:raise RuntimeError(f"no topology matching {xtc}: XTC atoms {n}, PDBs {len(pdbs)}")
    matches.sort(key=lambda a:a[0],reverse=True)
    return matches[0][2],matches[0][1]

def protein_topology(full):
    source=full.topology
    idx=np.asarray([a.index for a in source.atoms
        if a.residue.is_protein and (a.element is None or a.element.symbol!="H")],dtype=np.intp)
    assert len(idx)>15, "no suitable protein heavy atoms"
    atoms=[source.atom(int(i)) for i in idx]
    from .data import topology
    topo=topology({"residue_index":[a.residue.index for a in atoms],
       "residue_name":[a.residue.name for a in atoms],
       "name":[a.name for a in atoms],
       "element":[a.element.symbol if a.element else "C" for a in atoms]})
    if len(topo[0])<2:raise RuntimeError("no complete backbone residues")
    return idx,topo

def find_index(times,ns,tol_ps=12):
    requested=ns*1000.
    k=int(np.argmin(np.abs(times-requested)))
    if abs(float(times[k]-requested))>tol_ps:
        return None
    return k

def make_history(d):
    return np.column_stack((
        d[0],d.mean(0),d.std(0),d.min(0),d.max(0),
        d[-1]-d[0],d[-1]-d[-2],
        (d<=3.5).mean(0),(d<=4.5).mean(0),(np.diff(d,axis=0)>0).mean(0)
    )).astype(np.float32)

def evaluate_one(xtc,topology_md,dataset,model,static_model,history_model):
    step=2 if dataset=="fs" else 1
    # XTC: 50ps for Fs, 100ps for FLuc. Subsample Fs to 100ps
    traj=md.load_xtc(str(xtc),top=topology_md.topology,stride=step)
    times=np.asarray(traj.time-traj.time[0],dtype=np.float64)
    assert np.all(np.diff(times)>0),f"Non-monotone timestamps: {xtc}"
    indices=[find_index(times,i*.1,tol_ps=12) for i in range(11)]
    if any(i is None for i in indices):
        raise RuntimeError(f"Missing 0-1ns input history: {xtc} first timestamps={times[:15]}")
    assert len(set(indices))==11
    ids,topo=protein_topology(traj)
    pos=traj.xyz[:,ids,:]*10.
    origin=indices[-1]
    pbox=box_for(traj,origin)
    pair,base,frozen,counts=predict_snapshot(pos[origin],pbox,topo,*model)
    a,b=pair[:,:2].astype(np.intp).T
    dist=np.stack([np.linalg.norm(
        _mic(pos[k,b]-pos[k,a],box_for(traj,k)),axis=1) for k in indices],axis=0)
    np.testing.assert_allclose(dist[-1],pair[:,2],atol=3e-4,rtol=0)
    features_static=np.column_stack((frozen,pair[:,2],base[:,1],base[:,3],base[:,5])).astype(np.float32)
    features_history=np.column_stack((features_static,make_history(dist))).astype(np.float32)
    s=static_model.predict_proba(features_static)[:,1]
    h=history_model.predict_proba(features_history)[:,1]
    # All predictors are frozen and used at all future horizons without retraining.
    results={}
    labels={}
    for horizon in HORIZONS_EXTERNAL[dataset]:
        k=find_index(times,1+horizon,tol_ps=20)
        if k is None:continue
        future=pos[k]
        y=(np.linalg.norm(_mic(future[b]-future[a],box_for(traj,k)),axis=1)<=3.5)
        labels[horizon]=y
        results[str(horizon)]={
           "target_absolute_ns":horizon+1,
           "frozen_T1I2006":report_metric(y,frozen),
           "static_90ns_sidecar":report_metric(y,s),
           "history_90ns_sidecar":report_metric(y,h)
        }
    return {"name":xtc.name,"frames":len(traj),"observed_ns":[0,1],
        "last_observed_ps":float(times[origin]),
        "max_available_ns":float(times[-1]/1000),
        "protein_atoms":int(len(ids)),"backbone_residues":len(topo[0]),
        "candidates":len(pair),"results":results,
        "labels":labels,"pred_frozen":frozen,"pred_static":s,"pred_history":h}

def test_dataset(dataset,calibration):
    model,s,h,train_proteins=calibration
    pdbs=sorted(ROOT.rglob("*.pdb"))
    xtcs=sorted(ROOT.rglob("*.xtc"))
    print("DATA",dataset,"XTC",len(xtcs),"PDB",len(pdbs),flush=True)
    if not xtcs:raise RuntimeError("No XTC found in downloaded archive")
    limit=int(os.environ.get("LONG_MD_LIMIT","8" if dataset=="fs" else "3"))
    completed=[];failures=[]
    for f in xtcs:
        if len(completed)>=limit:break
        try:
            top,pdb=choose_topology(f,pdbs)
            r=evaluate_one(f,top,dataset,model,s,h)
            if not any(int(x)>=200 for x in r["results"]):
                raise RuntimeError("trajectory does not reach a 200ns-ahead label")
            completed.append(r)
            print("EVALUATED_REAL_MD",f.name,"using",pdb.name,
                "candidates",r["candidates"],"horizons",list(r["results"]),
                "maxns",r["max_available_ns"],flush=True)
        except Exception as e:
            print("FAILED_TRAJECTORY",f.name,repr(e),flush=True)
            failures.append({"filename":f.name,"error":repr(e),"traceback":traceback.format_exc()})
    if not completed:raise RuntimeError("No long trajectories evaluated; failures: "+str(failures))
    horizons=HORIZONS_EXTERNAL[dataset]
    metrics={}
    for horizon in horizons:
        eligible=[x for x in completed if horizon in x["labels"]]
        if not eligible:continue
        y=np.concatenate([x["labels"][horizon] for x in eligible])
        pp={name:np.concatenate([x[key] for x in eligible]) for name,key in
            (("T1I2006","pred_frozen"),("static90","pred_static"),("history90","pred_history"))}
        per={x["name"]:{name:report_metric(x["labels"][horizon],x[key])
                         for name,key in (("T1I2006","pred_frozen"),("static90","pred_static"),("history90","pred_history"))}
             for x in eligible}
        metrics[str(horizon)]={
          "trajectory_count":len(eligible),"pooled":{
              name:report_metric(y,p) for name,p in pp.items()},
          "by_trajectory":per}
        print("FINAL",dataset,horizon,"ns",len(eligible),"replicas",
              {k:(v["auc"],v["auprc"],v["positive"],v["n"])
               for k,v in metrics[str(horizon)]["pooled"].items()},flush=True)
    numeric={str(i):{"source":x["name"],"probs":x["pred_history"],"raw":x["pred_frozen"]}
             for i,x in enumerate(completed)}
    np.savez_compressed(DEST/"predictions.npz",**{
        f"{i}_{kind}":v for i,x in enumerate(completed)
        for kind,v in ([("frozen",x["pred_frozen"]),("static",x["pred_static"]),
                       ("history",x["pred_history"])]+
                       [(f"label_{k}",y) for k,y in x["labels"].items()])})
    results=dict(dataset=dataset,source_URL=("https://figshare.com/articles/1030363"
                    if dataset=="fs" else "https://zenodo.org/records/20836784"),
        model="T1I2006",
        frozen_calibration_horizon_ns=90,
        calibration_proteins=train_proteins,
        calibration_protein_count=8,
        input_history_ns=[0,1],
        all_proteins_in_test_unique=1,
        trajectory_count=len(completed),
        trajectories=[{k:v for k,v in x.items() if k not in ("labels","pred_frozen","pred_static","pred_history")}
                      for x in completed],
        failures=failures,by_horizon=metrics)
    (DEST/"results.json").write_text(json.dumps(results,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    return results

if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--dataset",required=True,choices=("fs","fluc"))
    dataset=args.parse_args().dataset
    print("EXPERIMENT 100..990ns fixed 0..1ns history and frozen 90ns-trained sidecar",flush=True)
    calibration=make_calibration()
    outcome=test_dataset(dataset,calibration)
    print("SUCCESS_LONG_HORIZON",dataset,"TRAJECTORIES",outcome["trajectory_count"],flush=True)
