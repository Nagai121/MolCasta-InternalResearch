"""Test which part of the observed 1 ns history carries portable information."""
import json

from joblib import dump
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dense_history_training import evidence
from eval_fluc import ROOT, NS, find_topology, metric, unpack
from eval_fs import bpti_files
from research_history import DEST,collect_atlas,eligible,frozen
from train_history_correction import HORIZONS

DIR = DEST/"history_ablation"
VARIANTS = ("static","mean_01","mean_05","mean_10","shape","order","unordered","full")


def features(data,t,mode):
    score,d0,hist,*_=data
    lg=logit(np.clip(score,1e-6,1-1e-6))
    time=np.full(len(lg),np.log(min(t,90))/np.log(90))
    fields=[lg,d0,time,lg*time]
    if mode=="static":
        return np.column_stack(fields)
    if mode.startswith("mean_"):
        steps=int(mode.split("_")[1])
        mean=(hist[:,-1-steps:]-d0[:,None]).mean(axis=1)
        fields.extend((mean,mean*time,mean*lg))
    else:
        offset=hist-d0[:,None]
        avg=offset.mean(axis=1)
        delta=np.diff(hist,axis=1)
        if mode in ("shape","unordered","full"):
            fields.extend((offset.std(1),offset.max(1),offset.min(1),(hist<=3.5).mean(1),(hist<=4.5).mean(1)))
        if mode in ("order","full"):
            fields.extend((offset[:,0], (delta>0).mean(1),np.abs(delta).mean(1),
                           np.minimum(delta,0).mean(1)))
        if mode in ("unordered","full"):
            fields.extend((avg,avg*time,avg*lg))
    return np.column_stack(fields)


def flatten(data,mode):
    return np.concatenate([features(data,t,mode) for t in HORIZONS]),data[3].T.ravel()


def datasets():
    model=frozen()
    paths={}
    for case in ("80","110","150","fs","bpti"):
        path=DIR/f"evidence_{case}.npz"
        t=NS if case not in ("fs","bpti") else (100,200,300,400,490)
        if not path.exists():
            if case=="fs":
                root=ROOT/"fs_input"
                inputs=[(root/"fs-peptide.pdb",track) for track in sorted(root.glob("*.xtc"))]
            elif case=="bpti":
                inputs=bpti_files()
            else:
                pdbs,tracks=unpack(ROOT/f"FLuc_d4-{case}.zip",ROOT/f"fluc_input_{case}")
                inputs=[(find_topology(pdbs,track),track) for track in tracks]
            records=[]
            for pdb,track in inputs:
                item=evidence(case,pdb,track,model,(1,),t)
                if item is not None:records.append((*item[:4],np.repeat(track.name,len(item[0]))))
            p,d,h,y,g=(np.concatenate(parts) for parts in zip(*records))
            np.savez_compressed(path,score=p,d0=d,history=h,y=y,g=g,horizons=t)
        paths[case]=path
    return paths


def main():
    DIR.mkdir(exist_ok=True)
    model=frozen()
    train,val,test=(collect_atlas(names,model,key) for key,names in eligible().items())
    fits={}
    report={}
    with threadpool_limits(limits=3):
        for mode in VARIANTS:
            x,y=flatten(train,mode)
            v,vy=flatten(val,mode)
            tx,ty=flatten(test,mode)
            trial={}
            for c in (.003,.03,.3):
                fit=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=400))
                fit.fit(x,y)
                trial[c]=metric(vy,fit.predict_proba(v)[:,1]),fit
            c=min(trial,key=lambda key:trial[key][0]["log_loss"])
            valid,fit=trial[c]
            fits[mode]=fit
            dump(fit,DIR/f"{mode}.joblib")
            report[mode]={"C":c,"atlas_validation":valid,"atlas_test":metric(ty,fit.predict_proba(tx)[:,1])}
            print(mode,report[mode],flush=True)
    # Freeze all variants before scoring any external labels.
    (DIR/"frozen_fits.json").write_text(json.dumps(report,indent=2)+"\n")
    external={}
    for case,path in datasets().items():
        with np.load(path) as z:
            data=(z["score"],z["d0"],z["history"])
            y=z["y"]
            result={}
            for i,t in enumerate(z["horizons"]):
                valid=np.isfinite(y[:,i])
                result[int(t)]={mode:metric(y[valid,i],fit.predict_proba(
                    features(data,t,mode)[valid])[:,1]) for mode,fit in fits.items()}
        external[case]=result
        print(case,t,{k:round(v["auprc"],4) for k,v in result[int(t)].items()},flush=True)
    (DIR/"external.json").write_text(json.dumps(external,indent=2)+"\n")


if __name__=="__main__":
    main()
