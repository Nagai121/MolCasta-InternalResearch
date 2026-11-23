"""Lock a small accuracy ensemble using only held-out development predictions."""
import json
import numpy as np
import torch

from tseries.data import TEST
from .explore import record,score
from .ga_evidence300 import arrays,fit as old_fit,infer
from .ga_native240 import CONFIRM,DEV,simulate
from .t2i0001_speed_fresh import PROTEINS
from .t2i0001_speed300 import old_model
from .t2i_accuracy300 import DEST,fit,inputs,predict


def main():
    torch.set_num_threads(3)
    source=json.loads((DEST/"development.json").read_bytes())["trials"]
    if len(source)!=300:
        raise RuntimeError("Accuracy grid incomplete")
    order=sorted(source,key=lambda k:source[k]["metrics"]["auprc"],reverse=True)
    different=list(dict.fromkeys(k.split("/")[0] for k in order))
    set1=[next(k for k in order if k.startswith(name+"/")) for name in different]
    review=sorted(source,key=lambda k:(source[k]["metrics"]["r80"],-source[k]["metrics"]["auprc"]))
    groups={"top3":order[:3],"top5":order[:5],"different3":set1[:3],"different5":set1[:5],
            "review3":review[:3],"review5":review[:5]}
    rows,_=simulate(DEV)
    x=inputs(rows)
    p=np.concatenate([r["frozen"] for r in rows])
    y=np.concatenate([r["y"] for r in rows])
    names=np.concatenate([np.full(len(r["y"]),r["protein"]) for r in rows])
    previous=arrays(rows,100)["basic"]
    old=np.zeros(len(p))
    series={k:np.zeros(len(p)) for k in dict.fromkeys(k for g in groups.values() for k in g)}
    for protein in DEV:
        hold=names==protein
        s=old_fit(previous[~hold],p[~hold],y[~hold],"temperature")
        old[hold]=infer(previous[hold],p[hold],s)
        for k,z in series.items():
            f,a,o=k.split("/")
            s=fit(x[f][~hold],p[~hold],y[~hold],a,o)
            z[hold]=predict(x[f][hold],p[hold],s)
    trials={}
    for name,members in groups.items():
        blend=np.mean([series[k] for k in members],axis=0)
        for weight in (.15,.25,.35,.5,.65,.8,1.):
            k=f"{name}/{weight}"
            trials[k]=score(rows,old+weight*(blend-old))
    best=max(trials,key=lambda k:trials[k]["auprc"])
    best_review=min(trials,key=lambda k:(trials[k]["r80"],-trials[k]["auprc"]))
    selected=list(dict.fromkeys((best,best_review)))
    result=dict(development_t2i0001=score(rows,old),trials=trials,selected=selected,
                groups=groups,confirmation={})
    for proteins,label in ((CONFIRM,"earlier3"),(TEST,"earlier4"),(PROTEINS,"earlier2")):
        rows,_=simulate(proteins)
        p=np.concatenate([r["frozen"] for r in rows])
        x=inputs(rows)
        old=infer(arrays(rows,100)["basic"],p,old_model())
        panel=dict(t2i0001=score(rows,old),selected={})
        for k in selected:
            name,w=k.split("/")
            estimated=[]
            for member in groups[name]:
                f=member.split("/")[0]
                model=torch.load(DEST/source[member]["checkpoint"],map_location="cpu",weights_only=True)
                estimated.append(predict(x[f],p,model))
            new=old+float(w)*(np.mean(estimated,axis=0)-old)
            panel["selected"][k]=score(rows,new)
        result["confirmation"][label]=panel
    record(DEST/"ensembles.json",result)
    print("42 ensembles complete",selected,flush=True)


if __name__=="__main__":
    main()
