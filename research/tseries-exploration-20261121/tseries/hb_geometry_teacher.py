"""Supervise an origin-only model with future explicit-H geometry in training."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .data import TRAIN, VALIDATION, registry, trajectory
from .hb_cloud import add_cloud
from .hb_directional import add_directional
from .hb_explicit_hydrogen import open_explicit
from .hb_occupied import add_occupied
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, key, load, validation_report
from .hb_transition import train_network, transition_predict
from .search_events import EXTRA_TRAINING, dump


def future_geometry(part,stride):
    if "future_distance" not in part:
        raise ValueError("Explicit future geometry is a training-only target")
    protein,replica=part["protein"],part["replica"]
    reg=registry(ROOT,protein)
    tid=trajectory(protein,replica)
    directory=ROOT/protein/"trajectories"/tid/"hb-geometry-teacher"
    directory.mkdir(exist_ok=True)
    version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    path=directory/f"{stride}-{version}.npz"
    if path.is_file():
        with np.load(path) as data:
            if np.array_equal(data["pair"],part["pair"]) and np.array_equal(data["origin"],part["origin"]):
                part["aux"]=data["targets"]
                return
    labels=[]
    with open_explicit(reg,protein,replica) as read:
        for start,end in zip(np.r_[0,part["ends"][:-1]],part["ends"]):
            origin=int(part["origin"][start])
            first=next(reg.blocks(tid,start=origin,stop=origin+1))
            target=next(reg.blocks(tid,start=origin+10,stop=origin+11))
            if not np.isclose(target.time[0]-first.time[0],1000,atol=.01,rtol=0):
                raise ValueError("Teacher coordinates must be exactly 1 ns after origin")
            explicit=read(origin+10,target,part["pair"][start:end])
            exact=part["y"][start:end]
            strict=exact&(explicit[:,1]>=np.cos(np.deg2rad(30)))&(explicit[:,6]<=2.7)
            directional=exact&(explicit[:,7]>0)
            nearby=(explicit[:,0]<=2.65)&(explicit[:,4]>0)
            labels.append(np.column_stack((np.where(strict,2.,5.),np.where(directional,2.,5.),
                                           np.where(nearby,2.,5.),part["future_distance"][start:end])))
    part["aux"]=np.concatenate(labels).astype(np.float32)
    temp=NamedTemporaryFile(dir=directory,delete=False)
    try:
        with temp:
            np.savez(temp,targets=part["aux"],pair=part["pair"],origin=part["origin"])
        os.replace(temp.name,path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def main():
    panel=json.loads((OUT/"diverse_training_panel.json").read_text(encoding="utf-8"))["proteins"]
    early=load(TRAIN,25,targets=True,geometry=True)
    middle=load(EXTRA_TRAINING+ADDITIONAL_TRAINING,50,targets=True,geometry=True)
    late=load(panel,100,targets=True,geometry=True)
    valid=load(VALIDATION,100,geometry=True)
    train=early+middle+late

    def prepare(part,stride,training):
        add_cloud(part,stride)
        add_directional(part,stride)
        add_occupied(part,stride)
        if training:
            future_geometry(part,stride)

    with ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(prepare,part,stride,training) for parts,stride,training in
              ((early,25,True),(middle,50,True),(late,100,True),(valid,100,False)) for part in parts]
        for job in jobs:
            job.result()
    folder=OUT/"geometry_teacher"
    folder.mkdir(exist_ok=True)
    counts=np.sum([np.count_nonzero(part["aux"]<=3.5,axis=0) for part in train],axis=0)
    dump(folder/"auxiliary_counts.json",dict(labels=["strict_geometry","looser_orientation","hydrogen_proximity",
                                                     "exact_distance"],positives=counts.tolist()))
    rows={}
    for index,(width,rep,weight,tail) in enumerate(((118,"stacked-directional",.12,.012),
                                                  (166,"stacked-occupied",.28,.025),
                                                  (118,"directional",.30,0.)),1481):
        name=f"T1I{index}"
        config=("hb-transition",width,"hb-origin-"+rep,False,128,1.)
        result=dict(config=config,fit=train_network(name,folder,train,config,weight,tail))
        result["validation"]=validation_report(valid,transition_predict(valid,folder,result))
        rows[name]=result
        dump(folder/"validation.json",rows)
        print(name,result["validation"]["candidate"]["auprc"],key(result),flush=True)
    best=max(rows,key=lambda name:key(rows[name]))
    dump(folder/"selection.json",dict(name=best,**rows[best]))


if __name__=="__main__":
    main()
