"""Train the history calibrator on multiple origins without changing validation or test."""
import json

from joblib import dump,load
import MDAnalysis as mda
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from eval_fluc import ROOT,NS,find_topology,metric,static_input,unpack
from eval_fluc_multi_origin import nearest
from eval_fs import bpti_files
from research_history import DEST,collect_atlas,columns,eligible,frozen,stacked
from train_history_correction import HORIZONS
from train_t3i0001 import frame,mic_dist,trajectory_paths

EXP=DEST/"dense_history"
ORIGINS=(11,31,61)


def evidence(name,pdb,track,model,origins,horizons):
    u=mda.Universe(str(pdb),str(track))
    times=np.array([t.time for t in u.trajectory],dtype=float)
    if np.any(np.diff(times)<=0):
        return None
    evidence_rows=[]
    for origin in origins:
        time=times[0]+origin*1000
        prefix=[nearest(times,time-1000+i*100) for i in range(11)]
        if None in prefix or len(set(prefix))!=11:
            continue
        query=[nearest(times,time+t*1000) for t in horizons]
        if all(v is None for v in query): continue
        x,pairs,_=static_input(f"{name}_{track.stem}_origin{origin}",pdb,track,u,prefix[-1])
        score=expit(model.inplace_predict(x,predict_type="margin"))
        a,b=pairs.T
        def distance(idx):
            _,p,box=frame(u,idx)
            return mic_dist(p[a],p[b],box)
        history=np.column_stack([distance(i) for i in prefix])
        np.testing.assert_allclose(history[:,-1],x[:,0],atol=1e-5)
        y=np.column_stack([
            (distance(k)<=3.5).astype(float) if k is not None else np.full(len(x),np.nan)
            for k in query])
        evidence_rows.append((score,x[:,0],history,y,np.repeat(origin,len(x))))
    if not evidence_rows: return None
    return tuple(np.concatenate(items) for items in zip(*evidence_rows))


def dataset(data, horizons, settings):
    y=data[3].T.ravel()
    valid=np.isfinite(y)
    x=np.concatenate([columns(*data[:3],t,settings["lookback_steps"],settings["summary"])
                      for t in horizons])
    return x[valid],y[valid].astype(int)


def train(model):
    EXP.mkdir(exist_ok=True)
    spec=json.loads((DEST/"frozen_selection.json").read_text())["chosen"]["history"]
    control=load(DEST/"history.joblib")
    split=eligible()
    basis,val,test=(collect_atlas(ids,model,key) for key,ids in split.items())
    x,y=dataset(basis,HORIZONS,spec)
    valid_x,valid_y=dataset(val,HORIZONS,spec)
    test_x,test_y=dataset(test,HORIZONS,spec)
    source=[]
    for protein in split["train"]:
        file=EXP/f"atlas_{protein}.npz"
        if file.exists():
            with np.load(file) as z:out=tuple(z[f"a{i}"] for i in range(5))
        else:
            pdb,track=trajectory_paths(protein)
            out=evidence("dense_"+protein,pdb,track,model,ORIGINS,HORIZONS)
            if out is not None: np.savez_compressed(file,**{f"a{i}":p for i,p in enumerate(out)})
        if out is not None: source.append(out)
    augmented=tuple(np.concatenate(parts) for parts in zip(*source))
    extra_x,extra_y=dataset(augmented,HORIZONS,spec)
    print("training sidecar",len(x),"additional observations",len(extra_x),flush=True)
    validation={"one_origin":metric(valid_y,control.predict_proba(valid_x)[:,1])}
    mixtures={"one_origin":control}
    full_x=np.concatenate((x,extra_x))
    full_y=np.concatenate((y,extra_y))
    with threadpool_limits(limits=3):
        for factor in (.15,.4,1):
            for regularization in (.01,.03):
                name=f"dense_{factor}_{regularization}"
                weights=np.r_[np.ones(len(x)),np.full(len(extra_x),factor)]
                pipe=make_pipeline(StandardScaler(),LogisticRegression(C=regularization,max_iter=500))
                pipe.fit(full_x,full_y,standardscaler__sample_weight=weights,
                         logisticregression__sample_weight=weights)
                mixtures[name]=pipe
                validation[name]=metric(valid_y,pipe.predict_proba(valid_x)[:,1])
    selected=min(validation,key=lambda k:validation[k]["log_loss"])
    retained=mixtures[selected]
    dump(retained,EXP/"selected.joblib")
    results={"selected":selected,"settings":spec,"validation":validation,"augmented":len(extra_y),
             "test":{"selected":metric(test_y,retained.predict_proba(test_x)[:,1]),
                     "one_origin":metric(test_y,control.predict_proba(test_x)[:,1])}}
    (EXP/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    print(selected,validation[selected],results["test"],flush=True)
    return selected


def external(model):
    record=json.loads((EXP/"results.json").read_text())
    spec=record["settings"]
    trained=load(EXP/"selected.joblib")
    original=load(DEST/"history.joblib")
    static=load(DEST/"static.joblib")
    result={}
    for label in ("80","110","150","fs","bpti"):
        hz=NS if label not in ("fs","bpti") else [100,200,300,400,490]
        if label in ("80","110","150"):
            pdbs,tracks=unpack(ROOT/f"FLuc_d4-{label}.zip", ROOT/f"fluc_input_{label}")
            files=[(find_topology(pdbs,t),t) for t in tracks]
        elif label=="bpti":
            files=bpti_files()
        else:
            root=ROOT/"fs_input"
            files=[(root/"fs-peptide.pdb",t) for t in sorted(root.glob("*.xtc"))]
        examples=[evidence(label,pdb,track,model,(1,),hz) for pdb,track in files]
        data=tuple(np.concatenate(parts) for parts in zip(*(e for e in examples if e is not None)))
        result[label]={}
        for i,t in enumerate(hz):
            valid=np.isfinite(data[3][:,i])
            a=columns(*data[:3],t,spec["lookback_steps"],spec["summary"])[valid]
            b=columns(*data[:3],t,0,"core")[valid]
            y=data[3][valid,i]
            if not len(y): continue
            result[label][t]={"rows":len(y),"static":metric(y,static.predict_proba(b)[:,1]),
                "one_origin":metric(y,original.predict_proba(a)[:,1]),
                "selected":metric(y,trained.predict_proba(a)[:,1])}
        print(label,max(result[label]),result[label][max(result[label])],flush=True)
    (EXP/"external.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    model=frozen()
    train(model)
    external(model)
