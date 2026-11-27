"""Globally coherent time coupling with fixed single-time probabilities."""
import json

from joblib import load
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from learn_time_relations import atlas_dataset, joint, pairs_in_file
from research_history import DEST, eligible


def decode(mode, values):
    if mode=="constant":
        return np.array([expit(values[0]),0.,1.])
    if mode=="reset":
        return np.array([0.,expit(values[0]),np.exp(values[1])])
    fixed=expit(values[0])
    return np.array([fixed,(1-fixed)*expit(values[1]),np.exp(values[2])])


def dependence(gap, parameters):
    fixed, reset, period = parameters
    return fixed+reset*np.exp(-np.asarray(gap)/period)


def score(data, parameters):
    a,b,_,truth,gap=data
    prob=joint(a,b,dependence(gap,parameters))
    observed=prob[np.arange(len(truth)),truth].clip(1e-8)
    return {"joint_log_loss":float(-np.log(observed).mean()),"rows":len(truth),
            "greater_than_90ns":float(-np.log(observed[gap>90]).mean()) if (gap>90).any() else None}


def train(data, mode):
    a,b,_,y,gap=data
    base=a*b
    floor=np.choose(y,[1-a-b+base,b-base,a-base,base])
    delta=np.where(np.isin(y,[0,3]),1,-1)*(np.minimum(a,b)-base)
    def objective(raw):
        strength=dependence(gap,decode(mode,raw))
        p=np.maximum(1e-9,floor+strength*delta)
        return float(-np.log(p).mean()+1e-5*(raw@raw))
    initial={"constant":[-2.],"reset":[-1.,3.],"mixture":[-2.,-1.,3.]}[mode]
    bounds=[(-10,10)]*len(initial)
    if mode!="constant":bounds[-1]=(-1.4,9.2)
    fitted=minimize(objective,initial,bounds=bounds,method="L-BFGS-B")
    if not fitted.success:raise RuntimeError(fitted.message)
    return decode(mode,fitted.x)


def draw(marginal,times,params,n,seed=17):
    """Sample an actual joint trajectory on an arbitrary query grid."""
    p=np.asarray(marginal,dtype=float)
    t=np.asarray(times,dtype=float)
    if p.ndim!=1 or p.shape!=t.shape or not len(t) or not np.isfinite(p).all() or (
        (p<0).any() or (p>1).any() or not np.isfinite(t).all() or (np.diff(t)<=0).any()
    ):
        raise ValueError("Expected aligned marginals and strictly increasing query times")
    fixed, reset, period = params
    if not (fixed>=0 and reset>=0 and fixed+reset<=1 and period>0):
        raise ValueError("Invalid latent regimes")
    rng=np.random.default_rng(seed)
    regime=rng.random(n)
    linked=regime<fixed
    periodic=(regime>=fixed)&(regime<fixed+reset)
    independent=~(linked|periodic)
    current=rng.random(n)
    out=np.empty((n,len(t)),dtype=bool)
    out[:,0]=current<p[0]
    for j,dt in enumerate(np.diff(t),start=1):
        switch=independent | (periodic & (rng.random(n)<-np.expm1(-dt/period)))
        current[switch]=rng.random(switch.sum())
        out[:,j]=current<p[j]
    return out


def main():
    meta=json.loads((DEST/"frozen_selection.json").read_text())["chosen"]["history"]
    classifier=load(DEST/"history.joblib")
    train_set,valid,test=(atlas_dataset(ids,key,classifier,meta) for key,ids in eligible().items())
    baseline=np.array([0.,0.,1.])
    models={"independent":baseline,**{name:train(train_set,name)
            for name in ("constant","reset","mixture")}}
    trials={name:score(valid,p) for name,p in models.items()}
    best=min(trials,key=lambda name:trials[name]["joint_log_loss"])
    p=models[best]
    record={"selected":best,"parameters":p.tolist(),
            "parameter_names":["shared_all_times","shared_until_reset","reset_time_ns"],
            "all_candidate_parameters":{name:values.tolist() for name,values in models.items()},
            "atlas_validation":trials,"atlas_test":{name:score(test,v) for name,v in models.items()}}
    external={}
    gap_comparison={}
    for case in ("80","110","150","fs","bpti"):
        path=DEST/(f"{case}_predictions.npz" if case in ("fs","bpti")
                  else f"multi_origin_{case}_predictions.npz")
        data=pairs_in_file(path,1 if case in ("fs","bpti") else None)
        external[case]={"independent":score(data,baseline),"coherent":score(data,p)}
        masks = {"all": np.ones(len(data[-1]), dtype=bool),
                 "gap_100_to_250ns": (data[-1] >= 100) & (data[-1] <= 250),
                 "gap_251ns_or_more": data[-1] > 250}
        gap_comparison[case] = {
            label: {name: score(tuple(column[mask] for column in data), parameters)
                    for name, parameters in models.items()}
            for label, mask in masks.items() if mask.any()
        }
        print(case,external[case],flush=True)
    record["external"]=external
    record["frozen_comparison_by_gap"]=gap_comparison
    q=np.array([.2,.5,.35,.4])
    times=np.array([1.,100.,750.,1000.])
    simulated=draw(q,times,p,160_000)
    marg=simulated.mean(0)
    np.testing.assert_allclose(marg,q,atol=.006)
    for left,right in ((0,1),(0,3),(2,3)):
        seen=np.bincount((2*simulated[:,left].astype(int)+simulated[:,right]).astype(int),
                         minlength=4)/len(simulated)
        expected=joint(q[left],q[right],dependence(times[right]-times[left],p))
        np.testing.assert_allclose(seen,expected,atol=.006)
    record["trajectory_sampling_smoke_check"]={"outputs":len(times),"samples":len(simulated),"marginals":marg.tolist()}
    (DEST/"coherent_relations.json").write_text(json.dumps(record,indent=2)+"\n")
    print("Selected",best,p.tolist(),"ATLAS held",record["atlas_test"][best],flush=True)


if __name__=="__main__":
    main()
