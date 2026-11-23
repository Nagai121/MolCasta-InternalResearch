"""Paired audit of the robust GA candidate against frozen T1I2007."""
import json

import numpy as np
import torch

from tseries.data import TEST
from .audit import paired_ap
from .explore import record,score
from .ga_evidence300 import DEST, arrays, infer
from .ga_native240 import CONFIRM,SAMPLES,simulate

KEY="100/basic/temperature"


def select(rows,probability,name):
    keep=np.concatenate([np.full(len(p["y"]),p["protein"]==name) for p in rows])
    return [p for p in rows if p["protein"]==name],probability[keep]


def calibration(y,p):
    groups=np.digitize(p,[.02,.05,.10,.20,.4,.6,.8])
    return [dict(n=int((groups==i).sum()),predicted=float(p[groups==i].mean()),
                 actual=float(y[groups==i].mean())) for i in np.unique(groups)]


def compare(rows,timing,model):
    p=np.concatenate([r["frozen"] for r in rows])
    y=np.concatenate([r["y"] for r in rows])
    q=infer(arrays(rows,100)["basic"],p,model)
    baseline,corrected=score(rows,p),score(rows,q)
    def top(v,k):
        ix=np.argsort(-v,kind="stable")[:k]
        return int(y[ix].sum())
    counts={str(k): {"frozen_tp":top(p,k),"corrected_tp":top(q,k)}
            for k in sorted({min(len(y),k) for k in (100,250,500,baseline["r80"],corrected["r80"])})}
    names=tuple(dict.fromkeys(r["protein"] for r in rows))
    per={}
    for name in names:
        a,x=select(rows,p,name)
        _,z=select(rows,q,name)
        per[name]=dict(frozen=score(a,x),corrected=score(a,z))
    loo={}
    for omit in names:
        keep=np.concatenate([np.full(len(r["y"]),r["protein"]!=omit) for r in rows])
        subset=[r for r in rows if r["protein"]!=omit]
        loo[omit]=score(subset,q[keep])["auprc"]-score(subset,p[keep])["auprc"]
    times=[r["prep"]+sum(r["contexts"])+np.asarray(r["integrated_seconds"])[:,SAMPLES.index(100)].sum()
           for r in timing]
    return dict(frozen=baseline,corrected=corrected,delta_ci95=paired_ap(rows,q,{"frozen":p}),
                per_protein=per,leave_one_out_delta=loo,fixed_review=counts,
                calibration=dict(frozen=calibration(y,p),corrected=calibration(y,q)),
                median_md_seconds=float(np.median(times)),origins=len(rows))


def main():
    torch.set_num_threads(3)
    j=json.loads((DEST/"development.json").read_bytes())
    path=DEST/j["trials"][KEY]["checkpoint"]
    model=torch.load(path,map_location="cpu",weights_only=True)
    results={}
    for names,label in ((CONFIRM,"new_native"),(TEST,"previous")):
        rows,timing=simulate(names)
        m=compare(rows,timing,model)
        frozen,corrected=m["frozen"],m["corrected"]
        if not np.isclose(corrected["auprc"],json.loads((DEST/f"{label}.json").read_bytes())
                          ["selected"][KEY]["auprc"],atol=1e-12,rtol=0):
            raise RuntimeError("Archived validation result differs")
        results[label]=m
    record(DEST/"frozen_comparison.json",dict(model=KEY,panels=results))
    print("Paired audit complete",flush=True)


if __name__=="__main__":
    main()
