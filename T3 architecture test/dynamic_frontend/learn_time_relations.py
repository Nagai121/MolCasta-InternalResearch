"""Learn cross-time ROD dependence while exactly preserving time-specific marginals."""
import argparse
import itertools
import json

from joblib import load
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from research_history import DEST, columns, collect_atlas, eligible
from train_history_correction import HORIZONS

FEATURES=("bias","log_gap","mean_propensity","propensity_difference","earlier_time")


def dependence_features(a,b,t0,t1):
    a,b=np.broadcast_arrays(a,b)
    g=np.broadcast_to(np.log1p(t1-t0)/np.log(91),a.shape)
    t=np.broadcast_to(np.log1p(np.minimum(t0,90))/np.log(91),a.shape)
    return np.column_stack((np.ones(a.size), g.ravel(), ((a+b)/2).ravel(),
                            np.abs(a-b).ravel(), t.ravel()))


def joint(a,b,shift):
    a,b,shift=np.broadcast_arrays(a,b,shift)
    minimum=np.maximum(0,a+b-1)
    maximum=np.minimum(a,b)
    independent=a*b
    margin=np.where(shift>=0, maximum-independent, independent-minimum)
    p=independent+shift*margin
    states=np.stack((1-a-b+p,b-p,a-p,p),axis=-1)
    np.testing.assert_allclose(states.sum(-1),1,atol=1e-6)
    np.testing.assert_allclose(states[...,2:].sum(-1), a, atol=1e-6)
    np.testing.assert_allclose(states[...,1]+states[...,3], b, atol=1e-6)
    if states.min() < -1e-7:
        raise ArithmeticError("Invalid joint")
    return states.clip(0,1)


def assemble(p,y,times):
    examples=[]
    for i,j in itertools.combinations(range(len(times)),2):
        a,b=p[:,i],p[:,j]
        feature=dependence_features(a,b,times[i],times[j])
        state=2*y[:,i].astype(int)+y[:,j].astype(int)
        examples.append((a,b,feature,state,np.full(len(a),times[j]-times[i])))
    return tuple(np.concatenate(parts) for parts in zip(*examples))


def atlas_dataset(names, key, model, settings):
    # The cache was frozen by research_history.py, before the FLuc evaluations.
    data=collect_atlas(names,None,key)
    p=np.column_stack([model.predict_proba(columns(*data[:3],t,
        settings["lookback_steps"],settings["summary"]))[:,1] for t in HORIZONS])
    return assemble(p,data[3],HORIZONS)


def run_fit(data, mode, penalty):
    a,b,x,y,_=data
    if mode=="constant":
        x=x[:,:1]
    if mode=="gap":
        x=x[:,:2]
    ind=a*b
    base=np.choose(y,[1-a-b+ind,b-ind,a-ind,ind])
    sign=np.where(np.isin(y,[0,3]),1,-1)
    margin_up=np.minimum(a,b)-ind
    margin_down=ind-np.maximum(0,a+b-1)

    def objective(w):
        raw=x@w
        shift=np.tanh(raw)
        slope=np.where(shift>=0,margin_up,margin_down)
        p=(base+sign*shift*slope).clip(1e-10)
        gradient=-(sign*slope*(1-shift**2))/p
        return (-np.log(p).mean()+penalty*(w@w),
                x.T@gradient/len(p)+2*penalty*w)

    fit=minimize(objective,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True)
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def metrics(data, weights, exponential=False):
    a,b,x,y,gap=data
    if weights is None:
        shift=np.zeros(len(y))
    else:
        shift=np.tanh(x[:,:len(weights)]@weights)
        if exponential:
            shift=shift*np.exp(-np.maximum(0,gap-89)/89)
    p=joint(a,b,shift)
    logloss=float(-np.log(p[np.arange(len(y)),y].clip(1e-8)).mean())
    return {"joint_log_loss":logloss,"rows":len(y),
            "by_gap":{
                label:float(-np.log(p[np.arange(len(y)),y][m].clip(1e-8)).mean())
                for label,m in (("1_to_10",gap<=10),("11_to_90",(gap>10)&(gap<=90)),
                                ("over90",gap>90)) if m.any()}}


def pairs_in_file(path,quasi_origin=None):
    with np.load(path) as z:
        if quasi_origin is None:
            keys=sorted(int(k.split("_")[0]) for k in z.files if k.endswith("_truth"))
            def token(ns):return f"{ns}_"
            suffix="truth"; group="group"
        else:
            keys=sorted(int(k.split("_")[1]) for k in z.files
                        if k.startswith(f"{quasi_origin}_") and k.endswith("_labels"))
            def token(ns):return f"{quasi_origin}_{ns}_"
            suffix="labels"; group="track"
        outputs=[]
        for s,t in itertools.combinations(keys,2):
            left,right=token(s),token(t)
            ga,gb=z[left+group],z[right+group]
            for g in np.intersect1d(ga,gb):
                ma,mb=(ga==g),(gb==g)
                # Equal scores for the two copies of the same static origin verify row order.
                np.testing.assert_array_equal(z[left+"frozen_T3"][ma],z[right+"frozen_T3"][mb])
                a,b=z[left+"selected_history"][ma],z[right+"selected_history"][mb]
                y=z[left+suffix][ma].astype(int)*2+z[right+suffix][mb].astype(int)
                outputs.append((a,b,dependence_features(a,b,s,t),y,np.full(len(y),t-s)))
    return tuple(np.concatenate(parts) for parts in zip(*outputs))


def main():
    metadata=json.loads((DEST/"frozen_selection.json").read_text())
    spec=metadata["chosen"]["history"]
    classifier=load(DEST/"history.joblib")
    train,val,test=(atlas_dataset(ids,key,classifier,spec) for key,ids in eligible().items())
    trials={"independent":metrics(val,None)}
    models={"independent":None}
    with threadpool_limits(limits=3):
        for mode in ("constant","gap","full"):
            for penalty in (1e-5,0.001,0.03):
                ident=f"{mode}_{penalty}"
                w=run_fit(train,mode,penalty)
                trials[ident]=metrics(val,w)
                models[ident]=w
    best=min(trials,key=lambda name:trials[name]["joint_log_loss"])
    weights=models[best]
    fixed={"selected":best,"feature_names":FEATURES,
           "weights":None if weights is None else weights.tolist()}
    (DEST/"time_relation_model.json").write_text(json.dumps(fixed,indent=2)+"\n")
    out={"model":fixed,"atlas_validation":trials,
         "atlas_test":{"independent":metrics(test,None),"conditioned":metrics(test,weights)}}
    out["external"]={}
    for case in ("80","110","150","fs","bpti"):
        path=DEST/(f"{case}_predictions.npz" if case in ("fs","bpti")
                   else f"multi_origin_{case}_predictions.npz")
        data=pairs_in_file(path,1 if case in ("fs","bpti") else None)
        out["external"][case]={"independent":metrics(data,None),
                               "conditioned":metrics(data,weights),
                               "conditioned_with_unsupported_gap_decay":metrics(data,weights,True)}
    (DEST/"time_relation_results.json").write_text(json.dumps(out,indent=2)+"\n")
    print("ATLAS",best,out["atlas_test"],flush=True)
    for k,v in out["external"].items():
        print(k,{name:m["joint_log_loss"] for name,m in v.items()},flush=True)


if __name__=="__main__":
    main()
