"""Measure conflicting future labels for exactly identical origin frames."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .data import REPLICAS, TRAIN, VALIDATION, cell, frame, inputs, registry, topology, trajectory
from .features import _mic
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT
from .models import load_cpu
from .search_events import EXTRA_TRAINING, count_to_recall, dump


def oracle_review(multiplicity):
    required=math.ceil(.8*multiplicity.sum())
    if not required:
        return required,None
    optimal=np.sort(multiplicity)[::-1]
    return required,len(REPLICAS)*(1+int(np.searchsorted(np.cumsum(optimal),required)))


def measure(panel=VALIDATION):
    meta,predict=load_cpu("T1I14",Path("runs/confirmation"))
    proteins={}
    labels=[]
    scores=[]
    oracle=[]
    for protein in panel:
        reg=registry(ROOT,protein)
        ids=[trajectory(protein,i) for i in REPLICAS]
        blocks=[next(reg.blocks(i,start=0,stop=11,chunk_frames=11)) for i in ids]
        atoms=[reg.atoms(i).to_pydict() for i in ids]
        layout=all(all(a[k]==atoms[0][k] for k in ("name","residue_index","residue_name","element"))
                   for a in atoms[1:])
        same=layout and all(np.array_equal(blocks[0].positions[0],b.positions[0]) and
                            np.array_equal(blocks[0].box[0],b.box[0]) for b in blocks[1:])
        if not same:
            proteins[protein]=dict(exact=False)
            continue
        topo=topology(atoms[0])
        pair,x,_,_=frame(blocks[0].positions[0],cell(blocks[0].box[0]),topo,8)
        keep=pair[:,2]<=6
        pair,x=pair[keep],x[keep]
        a,b=pair[:,:2].astype(np.int64).T
        p=predict(inputs(pair,x,meta["width"],meta["representation"]))
        rows=[]
        for block in blocks:
            if not np.isclose(block.time[10]-block.time[0],1000,rtol=0,atol=.01):
                raise ValueError("First replicate frame is outside 1 ns label grid")
            delta=block.positions[10,b]-block.positions[10,a]
            rows.append(np.linalg.norm(_mic(delta,cell(block.box[10])),axis=1)<=3.5)
        outcomes=np.asarray(rows)
        multiplicity=outcomes.sum(0)
        y=outcomes.ravel()
        current=np.tile(p,len(REPLICAS))
        _,best=oracle_review(multiplicity)
        baseline=count_to_recall(y,current,np.ones(len(y),dtype=bool))
        proteins[protein]=dict(exact=True,candidates=len(pair),
            n_by_positive_replicas=np.bincount(multiplicity,minlength=4).tolist(),
            baseline_review=baseline,oracle_review=best,max_reduction=baseline/best if best else None)
        labels.append(y)
        scores.append(current)
        oracle.append(multiplicity)
    result=dict(proteins=proteins,origin_frame=0,horizon_ns=1)
    if labels:
        y=np.concatenate(labels)
        required,best=oracle_review(np.concatenate(oracle))
        base=count_to_recall(y,np.concatenate(scores),np.ones(len(y),dtype=bool))
        result["combined"]=dict(target=required,baseline_review=base,oracle_review=best,
                                max_reduction=base/best if best else None)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--training",action="store_true")
    args=parser.parse_args()
    panel=VALIDATION
    filename="exact_replica_disagreement.json"
    if args.training:
        files=("diverse_training_panel","volume_training_panel","volume_96_training_panel")
        panel=TRAIN+EXTRA_TRAINING+ADDITIONAL_TRAINING+tuple(
            p for name in files for p in json.loads((OUT/(name+".json")).read_text(encoding="utf-8"))["proteins"])
        filename="exact_replica_disagreement_training.json"
    out=measure(panel)
    dump(OUT/filename,out)
    print(out.get("combined"))
