"""Exact probability for a discrete trajectory under the shared-uniform coupling."""
import json

import numpy as np

from predict_history_component import sequence_probability
from research_history import DEST


def read(path,origin=None):
    with np.load(path) as z:
        if origin is None:
            times=sorted(int(k.split("_")[0]) for k in z.files if k.endswith("_truth"))
            token=lambda t:f"{t}_"
            group,truth="group","truth"
        else:
            times=sorted(int(k.split("_")[1]) for k in z.files
                         if k.startswith(f"{origin}_") and k.endswith("_labels"))
            token=lambda t:f"{origin}_{t}_"
            group,truth="track","labels"
        common=set.intersection(*(set(z[token(t)+group]) for t in times))
        arrays=[]
        for name in sorted(common):
            masks=[z[token(t)+group]==name for t in times]
            static=[z[token(t)+"frozen_T3"][m] for t,m in zip(times,masks)]
            for other in static[1:]:
                np.testing.assert_array_equal(static[0],other)
            p=np.column_stack([z[token(t)+"selected_history"][m] for t,m in zip(times,masks)])
            y=np.column_stack([z[token(t)+truth][m] for t,m in zip(times,masks)])
            arrays.append((p,y))
    return np.concatenate([p for p,_ in arrays]),np.concatenate([y for _,y in arrays]),times,len(common)


def main():
    model=json.loads((DEST/"coherent_relations.json").read_text())
    param=model["parameters"]
    # Enumerate all signal paths to verify the joint is normalized.
    time=np.array([1.,10.,250.,1000.])
    p=np.broadcast_to([.15,.25,.55,.65],(16,4))
    y=(np.arange(16)[:,None]>>np.arange(4))&1
    for synthetic in (param,(0.13,0.42,250.)):
        full=sequence_probability(p,y,time,synthetic)
        np.testing.assert_allclose(full.sum(),1,atol=1e-12)
        np.testing.assert_allclose(y.T@full,p[0],atol=1e-12)
    output={}
    for case in ("80","110","150","fs","bpti"):
        nongen=case in ("fs","bpti")
        path=DEST/(f"{case}_predictions.npz" if nongen else f"multi_origin_{case}_predictions.npz")
        p,y,t,groups=read(path,1 if nongen else None)
        measures={}
        for label,weights in (("independent",(0,0,1)),("coherent",param)):
            q=sequence_probability(p,y,t,weights)
            measures[label]=float(-np.log(q.clip(1e-12)).mean())
        output[case]={"candidate_paths":len(y),"groups":groups,"horizons_ns":t,"path_log_loss":measures}
        print(case,output[case],flush=True)
    (DEST/"sequence_likelihood.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()
