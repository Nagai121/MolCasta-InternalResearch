"""Evaluate the frozen static T3 propagator on Zenodo FLuc microsecond trajectories."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import zipfile

import MDAnalysis as mda
import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import xgboost as xgb
from train_t3i0001 import frame, mic_dist, parse_topology
from extract_e01_e02 import compute_public_features
from train_t3i0001_rich import rich_features
from train_target_backbone_static import features, residue_index_table
from train_target_local_packing import packing
from train_target_contact_network import descriptors
from train_target_boosted import OUT, CENTERS, curve, joint_with_marginals
from train_target_dense_blend import load_heads
from train_target_static_gating import CatHybrid
from train_target_shared_time import DEST as SHARED_TIME, predict as time_offset
from propagate import fit, propagate

ROOT = Path(__file__).resolve().parent
NS = [100, 200, 300, 500, 750, 990]


def unpack(archive, target):
    target.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for index, file in enumerate(z.infolist()):
            name = Path(file.filename).name
            if Path(name).suffix.lower() not in (".pdb", ".xtc") or file.is_dir():
                continue
            output = target / f"{index:03d}_{name}"
            if output.exists() and output.stat().st_size == file.file_size:
                continue
            with z.open(file) as src, output.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return sorted(target.glob("*.pdb")), sorted(target.glob("*.xtc"))


def find_topology(pdbs, track):
    with mda.coordinates.XTC.XTCReader(str(track)) as reader:
        n_atoms = reader.n_atoms
    for path in pdbs:
        if len(mda.Universe(str(path)).atoms) == n_atoms:
            return path
    raise ValueError(f"No PDB with {n_atoms} atoms")


def static_input(name, pdb, track, stream, origin):
    top = parse_topology(pdb)
    don, dr = top["donors"][:, :2].T
    acc, ar = top["acceptors"][:, :2].T
    stamp, pos, box = frame(stream, origin)
    matrix = mic_dist(pos[don[:, None]], pos[acc[None,:]], box)
    i,j = np.where((matrix > 3.5)&(matrix <= 6)&(dr[:,None] != ar[None,:]))
    pairs = np.column_stack((don[i],acc[j]))
    first = ROOT / "us_cache/public"
    second = ROOT / "us_cache/rich"
    for directory in (first,second):
        (directory/"data/test").mkdir(parents=True,exist_ok=True)
    public = compute_public_features(pos,box,top,i,j,matrix,include_k302=False)
    np.savez_compressed(first/"data/test"/f"{name}.npz",x=public,pairs=pairs,
                        y=np.zeros((len(pairs),1),dtype=bool))
    rich_features(name,"test",previous=first,destination=second,
                  source=(pdb,track),test_origin=origin)
    with np.load(second/"data/test"/f"{name}.npz") as z:
        static, pairs = z["x"], z["pairs"]
    if len(pairs) != len(public):
        raise ValueError(f"Static feature alignment dropped {len(public)-len(pairs)} candidates")
    ids,res = residue_index_table(stream)
    x = np.column_stack((static, features(stream,origin,ids,res,pairs),
                         packing(stream,origin,pairs,stream.atoms.elements,stream.atoms.resindices),
                         descriptors(stream,origin,ids,pairs))).astype(np.float32)
    if x.shape[1] != 708 or not np.isfinite(x).all():
        raise ValueError("Invalid T3 input")
    return x,pairs,stamp


def evaluate_one(pdb, track, model, heads, temporal):
    stream=mda.Universe(str(pdb),str(track))
    times=np.array([ts.time for ts in stream.trajectory],dtype=float)
    if np.any(np.diff(times)<=0):
        return {"filename":track.name,"reason":"non-monotone timestamps"}
    origin_time=times[0]+1000
    origin=int(np.argmin(np.abs(times-origin_time)))
    if origin != 10 or abs(times[origin]-origin_time)>20:
        raise ValueError(f"Missing 1 ns origin: {track.name}")
    name=track.stem
    x,pairs,stamp=static_input(name,pdb,track,stream,origin)
    p=expit(model.inplace_predict(x,predict_type="margin"))
    original=np.broadcast_to(p[:,None],(len(p),30))
    both=curve(np.column_stack([m.inplace_predict(x[:,:290]) for m in heads]),np.arange(1,30))
    joint=joint_with_marginals(original,both)
    form,diss=fit(joint,14)
    forecast=propagate(p,form,diss,np.asarray(NS)-15)
    residual, columns, strength = temporal
    varying = (original + strength*time_offset(residual, x, columns)).clip(1e-6,1-1e-6)
    relation = joint_with_marginals(varying,both)
    form,diss = fit(relation,14)
    timed = propagate(varying[:,14],form,diss,np.asarray(NS)-15)
    score={"origin_distance":-x[:,0], "T3_static":p, "T3_15ns_frozen":varying[:,14]}
    held={}
    a,b=pairs.T
    for index, ns in enumerate(NS):
        target=stamp+ns*1000
        k=int(np.argmin(np.abs(times-target)))
        if abs(times[k]-target)>20:
            continue
        _,pos,box=frame(stream,k)
        y=mic_dist(pos[a],pos[b],box)<=3.5
        held[ns]=(y,{**score,"T3_propagated":forecast[:,index],
                     "T3_varying_propagated":timed[:,index]})
    return {"filename":track.name,"topology":pdb.name,"candidates":len(pairs),
            "origin_ns":1,"held":held}


def metric(y,p):
    result={"auprc":float(average_precision_score(y,p))}
    if (p>=0).all() and (p<=1).all():
        result.update(brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p,labels=[0,1])))
    return result


def main():
    args=argparse.ArgumentParser()
    args.add_argument("archive",type=Path)
    args=args.parse_args()
    pdbs,tracks=unpack(args.archive,ROOT/"fluc_input")
    path=OUT/"static_catboost_augmented"
    recipe=json.loads((path/"results.json").read_text())
    tree=xgb.Booster()
    tree.load_model(OUT/recipe["reference_model"])
    tree.set_param({"device":"cpu"})
    model=CatHybrid(tree,path)
    heads=load_heads("dense_static_relation",len(CENTERS))
    config=json.loads((SHARED_TIME/"results.json").read_text())["residual"]
    residual=xgb.Booster()
    residual.load_model(SHARED_TIME/config["file"])
    residual.set_param({"device":"cpu"})
    temporal=(residual,config["columns"],config["strength"])
    attempts=[]
    for track in tracks:
        result=evaluate_one(find_topology(pdbs,track),track,model,heads,temporal)
        attempts.append(result)
        print(track.name, result.get("reason",list(result.get("held",{}))),flush=True)
    items={}
    recorded={}
    for ns in NS:
        valid=[r for r in attempts if ns in r.get("held",{})]
        if not valid:
            continue
        truth=np.concatenate([r["held"][ns][0] for r in valid])
        pred={name:np.concatenate([r["held"][ns][1][name] for r in valid])
              for name in valid[0]["held"][ns][1]}
        items[ns]={"trajectories":len(valid),"candidates":len(truth),"formation_fraction":float(truth.mean()),
                   "metrics":{key:metric(truth,p) for key,p in pred.items()}}
        recorded.update({f"{ns}_{key}":p for key,p in pred.items()})
        recorded[f"{ns}_labels"]=truth
        print(ns,items[ns],flush=True)
    if not items:
        raise ValueError("No eligible forecast timestamps")
    result={"cohort":"FLuc d4-110","source":"https://zenodo.org/records/20836784",
            "replicas":[{k:v for k,v in r.items() if k!="held"} for r in attempts],"horizons":items,
            "phase":"frozen T3 from a single origin; no fit on FLuc labels"}
    (ROOT/"fluc_results.json").write_text(json.dumps(result,indent=2)+"\n")
    np.savez_compressed(ROOT/"fluc_predictions.npz",**recorded)


if __name__=="__main__":
    main()
