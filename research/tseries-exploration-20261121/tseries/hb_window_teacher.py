"""Use a narrow teacher time window while keeping the exact 1 ns evaluation."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .data import TEST, TRAIN, VALIDATION, cell, registry, trajectory
from .features import _mic
from .hb_directional import add_directional
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load
from .search_events import EXTRA_TRAINING, dump


def teacher(part,stride):
    protein=part["protein"]
    if protein in VALIDATION + TEST + ("1mix_A", "2qt4_A"):
        raise ValueError("Teacher uses only the training side")
    replica=part["replica"]
    reg=registry(ROOT,protein)
    tid=trajectory(protein,replica)
    directory=ROOT/protein/"trajectories"/tid/"hb-teacher-window"
    directory.mkdir(exist_ok=True)
    version=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    cache=directory/f"{stride}-{version}.npz"
    if cache.is_file():
        with np.load(cache) as z:
            if np.array_equal(z["pair"],part["pair"]) and np.array_equal(z["origin"],part["origin"]):
                part["window"]=z["features"]
                return
    maximum=reg.manifest(tid)["frames"]
    result=[]
    for start,end in zip(np.r_[0,part["ends"][:-1]],part["ends"]):
        t=int(part["origin"][start])
        block=next(reg.blocks(tid,start=t+8,stop=min(t+13,maximum),chunk_frames=5))
        a,b=part["pair"][start:end,:2].astype(np.int64).T
        distance=np.column_stack([np.linalg.norm(_mic(p[b]-p[a],cell(box)),axis=1)
                                  for p,box in zip(block.positions,block.box)])
        active=distance<=3.5
        assert np.array_equal(active[:,2],part["y"][start:end])
        soft=np.mean(1/(1+np.exp(np.clip((distance-3.5)/.18,-30,30))),axis=1)
        result.append(np.column_stack((active.mean(1),active[:,1:4].mean(1),soft)))
    values=np.concatenate(result).astype(np.float32)
    part["window"]=values
    temp=NamedTemporaryFile(dir=directory,delete=False)
    try:
        with temp:
            np.savez(temp,features=values,pair=part["pair"],origin=part["origin"])
        os.replace(temp.name,cache)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def main():
    additional=json.loads((OUT/"diverse_training_panel.json").read_text())["proteins"]
    early=load(TRAIN,25,True,True)
    mid=load(EXTRA_TRAINING+ADDITIONAL_TRAINING,50,True,True)
    late=load(additional,100,True,True)
    valid=load(VALIDATION,100,geometry=True)
    all_parts=((early,25),(mid,50),(late,100))
    with ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(teacher,p,stride) for parts,stride in all_parts for p in parts]
        for job in jobs:job.result()
    for parts,stride in (*all_parts,(valid,100)):
        for part in parts: add_directional(part,stride)
    train=early+mid+late
    labels=np.concatenate([p["y"] for p in train])
    window=np.concatenate([p["window"] for p in train])
    dump(OUT/"teacher_window_stats.json",dict(rows=len(labels),positives=int(labels.sum()),
         transient_positive_fraction=float((window[labels,0]<1).mean()),
         intermit_negative_fraction=float((window[~labels,0]>0).mean())))
    variants=(
        (0,.20,"environment",118,6),(0,.35,"directional",118,6),
        (1,.25,"directional",166,5),(2,.30,"directional",118,5),
        (2,.50,"environment",166,6),(0,.55,"directional",118,6),
    )
    result={}
    for index,(column,weight,rep,width,depth) in enumerate(variants,1001):
        for part in train:
            part["training_soft_label"]=(1-weight)*part["y"]+weight*part["window"][:,column]
        stage=f"window_{index}"
        explore(stage,(("xgb",width,"hb-origin-"+rep,False,depth,1.),),index,train,valid)
        with (OUT/stage/"validation.json").open() as stream:
            row=json.load(stream)[f"T1I{index}"]
        row["teacher"]=dict(column=column,weight=weight)
        result[f"T1I{index}"]=row
    dump(OUT/"teacher_window_comparison.json",result)


if __name__=="__main__":
    main()
