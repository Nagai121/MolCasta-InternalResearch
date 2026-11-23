"""Verify the uncached front-end and score validation-locked models on the test proteins."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from tseries.data import TEST, cell, registry, shard, trajectory
from tseries.hb_single_structure import ROOT
from .explore import record
from .g2i_shared50 import (DEST, atomic_environment, build, candidates_from_structure,
                           evaluate, predict, project, view)


def verify_entry(protein):
    replica=1
    tid=trajectory(protein,replica)
    reg=registry(ROOT,protein)
    atoms=reg.atoms(tid).to_pydict()
    with np.load(shard(ROOT,protein,replica,100,8.)) as z:
        at=int(z["origin"][0])
        keep=z["origin"]==at
        expected=z["pair"][keep]
        structural=z["features"][keep]
    block=next(reg.blocks(tid,start=at,stop=at+1,chunk_frames=1))
    p,box=block.positions[0],cell(block.box[0])
    started=time.perf_counter()
    candidate,x,counts=candidates_from_structure(p,box,atoms)
    seconds=time.perf_counter()-started
    ref=project(expected,structural,atomic_environment(p,box,atoms))
    if not np.array_equal(candidate,expected) or not np.allclose(x,ref,atol=1e-6,rtol=1e-6):
        raise ValueError("Uncached front-end differs from experiment cache")
    return dict(protein=protein,replica=replica,origin=at,pairs=len(p) * (len(p)-1)//2,
                rows=len(expected),expansion=counts,seconds=seconds)


def main():
    torch.set_num_threads(3)
    result=json.loads((DEST/"results.json").read_bytes())
    rows=result["trials"]
    if len(rows)!=50:
        raise ValueError("Validation roster is incomplete")
    primary=max(rows,key=lambda k:(rows[k]["selection"]["retained_positives"],
                                   rows[k]["fixed_6a"]["auprc"]))
    secondary=max(rows,key=lambda k:rows[k]["fixed_6a"]["auprc"])
    verify=verify_entry(result["validation"][0])
    record(DEST/"static_entry.json",verify)
    print("Uncached entry verified",verify,flush=True)
    x,y,d,lengths,meta=build(TEST)
    out=dict(proteins=TEST,rows_8a=len(y),positive_8a=int(y.sum()),rod=meta,
             baseline_6a_candidates=int((d<=6).sum()),baseline_6a_positive=int(y[d<=6].sum()),
             primary=primary,secondary=secondary,results={})
    for name in dict.fromkeys((primary,secondary)):
        path=DEST/rows[name]["checkpoint"]
        f=name.split("-")[0]
        out["results"][name]=evaluate(y,d,lengths,meta,predict(view(x,f),path))
    record(DEST/"test.json",out)
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    main()
