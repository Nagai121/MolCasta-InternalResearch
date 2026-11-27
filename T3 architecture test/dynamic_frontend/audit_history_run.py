"""Paired trajectory-resampling and calibration diagnostics for the fixed research model."""
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from predict_history_component import marginal, pair_states

ROOT=Path(__file__).resolve().parent/"autonomous_30m"


def compare(y,static,dynamic,cluster,rng,draws=400):
    loss=lambda p: -(y*np.log(p.clip(1e-10,1-1e-10))
                     +(1-y)*np.log1p(-p.clip(1e-10,1-1e-10)))
    difference=loss(dynamic)-loss(static)
    groups=[np.flatnonzero(cluster==name) for name in np.unique(cluster)]
    effects=[]
    for sample in rng.integers(len(groups),size=(draws,len(groups))):
        i=np.concatenate([groups[p] for p in sample])
        if not y[i].any():continue
        effects.append((average_precision_score(y[i],dynamic[i])-average_precision_score(y[i],static[i]),
                        difference[i].mean()))
    effects=np.asarray(effects)
    def bins(p):
        cuts=(0,.01,.03,.05,.1,.2,.35,.6,1)
        summary=[]
        for lower,upper in zip(cuts[:-1],cuts[1:]):
            keep=(p>=lower)&((p<upper) if upper!=1 else (p<=upper))
            if keep.any():summary.append({"interval":[lower,upper],"rows":int(keep.sum()),
                 "mean_prediction":float(p[keep].mean()),"formation_fraction":float(y[keep].mean())})
        return summary
    return {
        "rows":len(y),"track_clusters":len(groups),"draws":len(effects),
        "paired_auprc_delta":float(average_precision_score(y,dynamic)-average_precision_score(y,static)),
        "paired_log_loss_delta":float(difference.mean()),
        "auprc_delta_resampling_interval":np.quantile(effects[:,0],[.025,.975]).tolist(),
        "log_loss_delta_resampling_interval":np.quantile(effects[:,1],[.025,.975]).tolist(),
        "bins":{"static":bins(static),"history":bins(dynamic)},
    }


def main():
    rng=np.random.default_rng(1729)
    result={"boundary":"Tracks are resampled within each system; FLuc constructs are related and no interval represents across-protein generalization.","cohorts":{}}
    for case in ("80","110","150","fs","bpti"):
        non_fluc=case in ("fs","bpti")
        path=ROOT/(f"{case}_predictions.npz" if non_fluc else f"fluc_{case}_predictions.npz")
        with np.load(path) as z:
            pre="1_490_" if non_fluc else "990_"
            y=z[pre+("labels" if non_fluc else "truth")]
            p0,p1=z[pre+"selected_static"],z[pre+"selected_history"]
            group=z[pre+("track" if non_fluc else "trajectory")]
            result["cohorts"][case]=compare(y,p0,p1,group,rng)
        scores=result["cohorts"][case]
        print(case,scores["paired_auprc_delta"],scores["paired_log_loss_delta"],
              scores["auprc_delta_resampling_interval"],flush=True)
    model=json.loads((ROOT/"component_model.json").read_text())
    with np.load(ROOT/"atlas_test.npz") as z:
        score,d0,h=z["a0"],z["a1"],z["a2"]
    result["latency_ms"]={}
    for name,t in (("single_990",[990]),("30_queries",list(range(1,31)))):
        runtime=[]
        for _ in range(20):
            begin=time.perf_counter()
            p=marginal(score,d0,t,model["history"],h)
            j=pair_states(p[:,:-1],p[:,1:],np.diff(t),model["coupling"]["parameters"])
            runtime.append(1000*(time.perf_counter()-begin))
        result["latency_ms"][name]={"candidates":len(score),"median":float(np.median(runtime))}
    (ROOT/"uncertainty_and_calibration.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["latency_ms"],flush=True)


if __name__=="__main__":
    main()
