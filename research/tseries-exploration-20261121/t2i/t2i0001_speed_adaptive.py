"""Learn when a first native trajectory justifies a second one."""
import json

import numpy as np
import torch

from tseries.data import TEST
from .explore import record,score
from .ga_evidence300 import arrays as long_arrays,fit as long_fit,infer as long_infer
from .ga_native240 import CONFIRM,DEV,SAMPLES,simulate
from .t2i0001_speed_fresh import PROTEINS
from .t2i0001_speed300 import DEST,base,fit,matrix,old_model,predict


def uncertainty(rows,w):
    out=[]
    for r in rows:
        x=r["tracks"][0,np.asarray(SAMPLES)<=w]
        prior=r["frozen"]
        idx=np.argsort(-prior)[:max(10,len(prior)//6)]
        close=np.tanh((r["pair"][:,2]-x.mean(0))/.25)
        occupancy=(x<=3.5).mean(0)
        out.append((np.std(close[idx]),np.mean(4*occupancy[idx]*(1-occupancy[idx])),
                    np.mean(np.std(x[:,idx],axis=0)),np.mean(np.abs(close[idx])<.20)))
    return np.array(out)


def timing(costs,w,n):
    return np.array([r["prep"]+sum(r["contexts"][:n])+
                     np.array(r["integrated_seconds"])[:n,SAMPLES.index(w)].sum() for r in costs])


def predict_all(rows,keys,report,oof=False):
    p=base(rows)
    q={}
    for key in keys:
        w,_,family,recipe=key.split("/")
        w=int(w)
        x=matrix(rows,w,1)[family]
        if oof:
            y=np.concatenate([r["y"] for r in rows])
            names=np.concatenate([np.full(len(r["y"]),r["protein"]) for r in rows])
            a=np.empty(len(p))
            for name in DEV:
                keep=names==name
                s=fit(x[~keep],p[~keep],y[~keep],recipe)
                a[keep]=predict(x[keep],p[keep],s)
            q[w]=a
        else:
            s=torch.load(DEST/report["trials"][key]["checkpoint"],map_location="cpu",weights_only=True)
            q[w]=predict(x,p,s)
    v=long_arrays(rows,100)["basic"]
    if not oof:
        return q,long_infer(v,p,old_model())
    a=np.empty(len(p))
    for name in DEV:
        keep=names==name
        s=long_fit(v[~keep],p[~keep],y[~keep],"temperature")
        a[keep]=long_infer(v[keep],p[keep],s)
    return q,a


def evaluate(rows,times,q,long,w,field,cut,u):
    choose=u[w][:,field]>cut
    mask=np.repeat(choose,[len(r["y"]) for r in rows])
    p=np.where(mask,long,q[w])
    seconds=np.where(choose,timing(times,100,2),timing(times,w,1))
    return dict(metrics=score(rows,p),mean_seconds=float(seconds.mean()),extended=int(choose.sum()),
                window=w,field=field,cut=cut)


def main():
    torch.set_num_threads(3)
    report=json.loads((DEST/"development.json").read_bytes())
    keys=[max((k for k in report["trials"] if k.startswith(f"{w}/1/")),
              key=lambda k:report["trials"][k]["metrics"]["auprc"]) for w in (25,50,100)]
    rows,times=simulate(DEV)
    q,long=predict_all(rows,keys,report,oof=True)
    u={w:uncertainty(rows,w) for w in q}
    trials=[]
    for w in q:
        for field in range(4):
            for quantile in (.25,.5,.7,.85):
                cut=float(np.quantile(u[w][:,field],quantile))
                trials.append(evaluate(rows,times,q,long,w,field,cut,u))
    budget=.7*float(timing(times,100,2).mean())
    selected=min((r for r in trials if r["mean_seconds"]<=budget),
                 key=lambda r:(r["metrics"]["r80"],-r["metrics"]["auprc"]))
    w,field,cut=selected["window"],selected["field"],selected["cut"]
    tests={}
    for names,label in ((CONFIRM,"new_native"),(TEST,"previous"),(PROTEINS,"fresh")):
        rows,times=simulate(names)
        q,long=predict_all(rows,keys,report)
        u={w:uncertainty(rows,w)}
        tests[label]=dict(policy=evaluate(rows,times,q,long,w,field,cut,u),
                          short=score(rows,q[w]),t2i0001=score(rows,long),
                          t2i0001_seconds=float(timing(times,100,2).mean()),origins=len(rows))
    record(DEST/"adaptive.json",dict(trials=trials,selected=selected,models=keys,tests=tests))
    print("48 budget policies replayed",flush=True)


if __name__=="__main__":
    main()
