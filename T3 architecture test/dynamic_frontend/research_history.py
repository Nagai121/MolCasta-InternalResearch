"""Freeze ATLAS-selected history algorithms before replay on FLuc constructs."""
import argparse
from pathlib import Path
import json

from joblib import dump, load
import MDAnalysis as mda
import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import xgboost as xgb

from eval_fluc import ROOT, NS, find_topology, static_input, metric, unpack
from train_history_correction import HORIZONS, atlas, design as original_design, predict as original_predict
from train_t3i0001 import frame, mic_dist, roster
from train_target_boosted import OUT
from train_target_static_gating import CatHybrid

DEST = ROOT / "autonomous_30m"


def frozen():
    root = OUT / "static_catboost_augmented"
    recipe = json.loads((root/"results.json").read_text())
    tree = xgb.Booster()
    tree.load_model(OUT/recipe["reference_model"])
    tree.set_param({"device":"cpu"})
    return CatHybrid(tree,root)


def columns(score, d0, history, time, lookback, mode):
    log_time = np.log(np.minimum(time, 90)) / np.log(90)
    log_time = np.broadcast_to(log_time, d0.shape)
    lp = logit(score.clip(1e-6,1-1e-6))
    parts = [lp,d0,log_time,lp*log_time]
    if lookback:
        series = history[:, -1-lookback:]
        offset = series-d0[:,None]
        change = series[:,1:]-series[:,:-1]
        average = offset.mean(1)
        parts.extend((average, offset.std(1),(series<=3.5).mean(1),offset.min(1),
                      series[:,0]-d0, average*log_time))
        if mode == "extended":
            parts.extend((offset.max(1),np.abs(change).mean(1),(change>0).mean(1),
                          (series<=4.5).mean(1),np.minimum(0,change).mean(1),
                          average*lp))
    return np.column_stack(parts)


def stacked(data, lookback, mode):
    s,d,h,y,_=data
    return np.concatenate([columns(s,d,h,t,lookback,mode) for t in HORIZONS]), y.T.ravel()


def eligible():
    physical=json.loads((OUT/"physical_results.json").read_text())["split"]
    stages=roster()
    known={p.split("_")[0] for p in (*stages["train"],*stages["val"],*stages["test"])}
    return {"train":[p for p in physical["train"] if p.split("_")[0] not in known],
            "validation":[p for p in physical["validation"] if p.split("_")[0] not in known],
            "test":stages["test"]}


def collect_atlas(names,model,key):
    file = DEST/f"atlas_{key}.npz"
    if file.exists():
        with np.load(file) as z:
            if z["proteins"].tolist()!=names:
                raise ValueError("Cached split roster changed")
            return tuple(z[f"a{i}"] for i in range(5))
    values=atlas(names,model)
    np.savez_compressed(file,proteins=names,**{f"a{i}":v for i,v in enumerate(values)})
    return values


def train_atlas():
    DEST.mkdir(exist_ok=True)
    split=eligible()
    model=frozen()
    train,val,test=(collect_atlas(names,model,key) for key,names in split.items())
    configs=[]
    for length in (0,1,2,5,10):
        for summary in (("core","extended") if length>=2 else ("core",)):
            for kind, hp in (("logistic",0.03),("logistic",0.3),("trees",7),("trees",15)):
                configs.append((length,summary,kind,hp))
    scored={}
    estimators={}
    with threadpool_limits(limits=3):
        for length,summary,kind,hp in configs:
            name=f"{length}_{summary}_{kind}_{hp}"
            a,y=stacked(train,length,summary)
            b,v=stacked(val,length,summary)
            if kind=="logistic":
                clf=make_pipeline(StandardScaler(),LogisticRegression(C=hp,max_iter=400))
            else:
                clf=HistGradientBoostingClassifier(max_leaf_nodes=hp,learning_rate=.08,max_iter=160,
                                                   l2_regularization=10,min_samples_leaf=60,
                                                   random_state=17,early_stopping=False)
            clf.fit(a,y)
            p=clf.predict_proba(b)[:,1]
            scored[name]=metric(v,p)
            estimators[name]=(length,summary,clf)
    choices={}
    held={}
    # Both static and dynamic controls are selected from the same estimator families.
    for arm in ("static","history"):
        pool=[key for key in estimators if (estimators[key][0]>0)==(arm=="history")]
        selected=min(pool,key=lambda name:scored[name]["log_loss"])
        length,summary,clf=estimators[selected]
        dump(clf,DEST/f"{arm}.joblib")
        choices[arm]={"selected":selected,"lookback_steps":length,"summary":summary}
        x,y=stacked(test,length,summary)
        held[arm]={"pooled":metric(y,clf.predict_proba(x)[:,1]),"per_time":{
            ns:metric(test[3][:,index],clf.predict_proba(columns(*test[:3],ns,length,summary))[:,1])
            for index,ns in enumerate(HORIZONS)}}
        print(arm,selected,scored[selected],held[arm]["pooled"],flush=True)
    report={"split":split,"criteria":"minimum ATLAS validation log loss","trials":scored,
            "chosen":choices,"atlas_fixed_exploratory_test":held}
    (DEST/"frozen_selection.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


def predict_frames(archive,case):
    model=frozen()
    selected=json.loads((DEST/"frozen_selection.json").read_text())["chosen"]
    weights=json.loads((ROOT/"history_correction_results.json").read_text())["arms"]
    estimators={name:load(DEST/f"{name}.joblib") for name in selected}
    pdbs,tracks=unpack(archive,ROOT/f"fluc_input_{case}")
    rows={ns:[] for ns in NS}
    trial=[]
    for track in tracks:
        pdb=find_topology(pdbs,track)
        u=mda.Universe(str(pdb),str(track))
        times=np.array([ts.time for ts in u.trajectory])
        if np.any(np.diff(times)<=0):
            trial.append({"track":track.name,"omitted":"non-monotone timestamps"})
            continue
        np.testing.assert_allclose(times[:11]-times[0],np.arange(11)*100,atol=20)
        x,pairs,t0=static_input(f"{case}_{track.stem}",pdb,track,u,10)
        score=expit(model.inplace_predict(x,predict_type="margin"))
        a,b=pairs.T
        past=[]
        for idx in range(11):
            _,pos,box=frame(u,idx)
            past.append(mic_dist(pos[a],pos[b],box))
        past=np.column_stack(past)
        np.testing.assert_allclose(past[:,-1],x[:,0],atol=1e-5)
        valid=[]
        for ns in NS:
            t=t0+ns*1000
            idx=int(np.argmin(np.abs(times-t)))
            if abs(times[idx]-t)>20:
                continue
            _,pos,box=frame(u,idx)
            y=mic_dist(pos[a],pos[b],box)<=3.5
            outputs={"frozen_T3":score}
            for dynamic in (False,True):
                name="history" if dynamic else "static"
                outputs[f"original_{name}"]=original_predict(
                    original_design(score,x[:,0],past,ns,dynamic),weights[name]["model"])
                cfg=selected[name]
                outputs[f"selected_{name}"]=estimators[name].predict_proba(
                    columns(score,x[:,0],past,ns,cfg["lookback_steps"],cfg["summary"]))[:,1]
            rows[ns].append((y,outputs,track.name))
            valid.append(ns)
        trial.append({"track":track.name,"candidates":len(pairs),"horizons":valid})
    metrics={}
    saved={}
    for ns,horizon in rows.items():
        if not horizon: continue
        y=np.concatenate([r[0] for r in horizon])
        p={name:np.concatenate([r[1][name] for r in horizon]) for name in horizon[0][1]}
        metrics[ns]={"candidate_rows":len(y),"trajectories":len(horizon),
                     "formation_fraction":float(y.mean()),
                     "metrics":{name:metric(y,value) for name,value in p.items()}}
        saved.update({f"{ns}_{name}":value for name,value in p.items()})
        saved[f"{ns}_truth"]=y
        saved[f"{ns}_trajectory"]=np.concatenate([np.repeat(track,len(labels)) for labels,_,track in horizon])
    (DEST/f"fluc_{case}_results.json").write_text(json.dumps(
        {"construct":case,"tracks":trial,"frozen_selection":selected,"horizons":metrics},indent=2)+"\n")
    np.savez_compressed(DEST/f"fluc_{case}_predictions.npz",**saved)
    for ns,entry in metrics.items():
        print(case,ns,{k:round(v["auprc"],4) for k,v in entry["metrics"].items()},flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--construct",choices=("80","110","150"),nargs="+")
    args=parser.parse_args()
    if args.train:
        train_atlas()
    for case in args.construct or []:
        predict_frames(ROOT/f"FLuc_d4-{case}.zip",case)


if __name__=="__main__":
    main()
