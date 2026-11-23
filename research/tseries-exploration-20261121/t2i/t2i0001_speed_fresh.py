"""Evaluate locked speed candidates on two proteins new to the native-md experiments."""
import json
from pathlib import Path
import time

import numpy as np
import torch

from .explore import record,score
from .ga_evidence300 import arrays as original_arrays,infer as original_infer
from .ga_native240 import simulate
from .t2i0001_speed300 import DEST,base,matrix,native_cost,old_model,predict

PROTEINS=("4ftf_A","3msw_A")


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(3)
    rows,timing=simulate(PROTEINS)
    if args.prepare:
        print("Fresh native trajectories completed",len(rows),flush=True)
        return
    p=base(rows)
    log=json.loads((DEST/"development.json").read_bytes())
    locked=json.loads((DEST/"locked.json").read_bytes())["keys"]
    t=time.perf_counter()
    ref=original_infer(original_arrays(rows,100)["basic"],p,old_model())
    rt=time.perf_counter()-t
    result=dict(proteins=PROTEINS,origins=len(rows),frozen=score(rows,p),
                t2i0001=dict(metrics=score(rows,ref),md_seconds=native_cost(timing,100,2),cpu_seconds=rt),
                candidates={})
    for key in locked:
        w,n,f,_=key.split("/")
        w,n=int(w),int(n)
        checkpoint=DEST/log["trials"][key]["checkpoint"]
        s=torch.load(checkpoint,map_location="cpu",weights_only=True)
        t=time.perf_counter()
        z=predict(matrix(rows,w,n)[f],p,s)
        elapsed=time.perf_counter()-t
        result["candidates"][key]=dict(metrics=score(rows,z),md_seconds=native_cost(timing,w,n),
                                       cpu_seconds=elapsed)
    record(DEST/"fresh.json",result)
    print("Fresh panel compared",flush=True)


if __name__=="__main__":
    main()
