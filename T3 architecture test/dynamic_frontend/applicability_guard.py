"""Test a training-distribution gate on optional history corrections."""
import json

from joblib import load
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

from eval_fluc import metric
from research_history import DEST,columns
from train_history_correction import HORIZONS

DIR=DEST/"history_ablation"


def group_features(p,d,h):
    deviation=h.mean(1)-d
    return np.r_[np.log(len(p)),np.quantile(p,[.25,.5,.75,.9]),
                 np.quantile(d,[.25,.5,.75]),np.quantile(deviation,[.1,.5,.9]),
                 np.quantile(h.std(1),[.25,.5,.75]),(h<=3.5).mean()]


def summarize(p,d,h,g):
    labels,back=np.unique(g,return_inverse=True)
    return labels,back,np.stack([group_features(p[back==i],d[back==i],h[back==i])
                                 for i in range(len(labels))])


def load_atlas(split):
    with np.load(DEST/f"atlas_{split}.npz") as z:
        data=tuple(z[f"a{i}"] for i in range(5))
    return data


def report(y,p):
    mask=np.isfinite(y)
    return metric(y[mask],p[mask])


def infer(data,ts,spec,static,history):
    p,d,h,y,g=data
    p0=np.column_stack([static.predict_proba(columns(p,d,h,t,0,"core"))[:,1] for t in ts])
    p1=np.column_stack([history.predict_proba(columns(p,d,h,t,spec["lookback_steps"],spec["summary"]))[:,1] for t in ts])
    return p0,p1


def main():
    spec=json.loads((DEST/"frozen_selection.json").read_text())["chosen"]["history"]
    static,history=[load(DEST/f"{i}.joblib") for i in ("static","history")]
    train,val,test=[load_atlas(split) for split in ("train","validation","test")]
    _,_,x=summarize(*train[:3],train[-1])
    centre=StandardScaler().fit(x)
    ref=LedoitWolf().fit(centre.transform(x))
    base=ref.mahalanobis(centre.transform(x))
    cutoffs=[float(np.quantile(base,p)) for p in (.65,.8,.9)]
    lower=float(np.min(x[:,0]))
    def info(data,ts):
        labels,groups,z=summarize(*data[:3],data[-1])
        relative=ref.mahalanobis(centre.transform(z))
        return infer(data,ts,spec,static,history),data[3],groups,labels,z,relative

    tune=info(val,HORIZONS)
    def conditional(data,config):
        (a,b),y,groups,names,x,d=data
        kind,value=config
        if kind=="full":
            probability=np.ones(len(names))*value
        elif kind=="count_floor":
            probability=(x[:,0]>=lower).astype(float)
        elif kind=="mahalanobis":
            probability=np.exp(-np.maximum(0,d/value-1))
        elif kind=="both":
            probability=(x[:,0]>=lower)*np.exp(-np.maximum(0,d/value-1))
        else:
            raise ValueError(kind)
        return a+(b-a)*probability[groups,None],dict(zip(names,probability.tolist(),strict=True))
    candidates={"history_control":("full",1),"static_control":("full",0),
                "count_floor":("count_floor",0)}
    candidates.update({f"{name}_{index}":(name,value) for name in ("mahalanobis","both")
                       for index,value in enumerate(cutoffs)})
    results={name:report(tune[1],conditional(tune,config)[0]) for name,config in candidates.items()}
    picked=min(results,key=lambda k:results[k]["log_loss"])
    hold=info(test,HORIZONS)
    outcome={"selected":picked,"validation":results,
             "atlas_test":{k:report(hold[1],conditional(hold,candidates[k])[0])
                           for k in ("static_control","history_control",picked)},
             "calibrator_min_atlas_candidates":round(np.exp(lower)),
             "distance_thresholds":cutoffs,"external":{}}
    for case in ("80","110","150","fs","bpti"):
        with np.load(DIR/f"evidence_{case}.npz") as z:
            ts=z["horizons"]
            data=tuple(z[k] for k in ("score","d0","history","y","g"))
        held=info(data,ts)
        index=len(ts)-1
        keyset=set(("static_control","history_control",picked,"count_floor"))
        result={}
        for key in sorted(keyset):
            p,weights=conditional(held,candidates[key])
            result[key]={"scores":report(held[1][:,index],p[:,index]),"weights":weights}
        outcome["external"][case]={"ns":int(ts[index]),"models":result}
    (DEST/"applicability_guard.json").write_text(json.dumps(outcome,indent=2)+"\n")
    print(picked,results[picked],outcome["atlas_test"],flush=True)
    for case,value in outcome["external"].items():
        print(case, value["ns"], {k:v["scores"] for k,v in value["models"].items()},flush=True)


if __name__=="__main__":
    main()
