"""Test history of competition between candidates sharing an atom."""
import argparse
import json
from pathlib import Path

from joblib import dump, load
import MDAnalysis as mda
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from eval_fluc import ROOT, NS, find_topology, static_input, metric, unpack
from research_history import DEST, columns, collect_atlas, eligible, frozen
from train_history_correction import HORIZONS
from train_t3i0001 import E05, frame, mic_dist


def competitive(history, pairs):
    if len(history) != len(pairs):
        raise ValueError("Candidate and history counts differ")
    affinity = np.exp(-np.clip(history-3.5, -3, 5))
    output = []
    for endpoint in range(2):
        _, group = np.unique(pairs[:,endpoint],return_inverse=True)
        width = int(group.max()) + 1
        mass = np.zeros((width,history.shape[1]))
        np.add.at(mass,group,affinity)
        n = np.bincount(group)[group]
        peer = np.maximum(0,mass[group]-affinity)
        share = affinity/np.maximum(1e-8,affinity+peer)
        output.extend((
            np.log1p(n), share.mean(1), share[:,-1], share.std(1),
            share[:,-1]-share[:,0], np.log1p(peer.mean(1)),
            np.log1p(peer[:,-1])-np.log1p(peer[:,0]),
        ))
    return np.column_stack(output)


def descriptor(score,d0,h,pairs,horizon,mode,extra=None):
    src=columns(score,d0,h,horizon,10,"extended")
    if mode=="baseline":
        return src
    extra=competitive(h,pairs) if extra is None else extra
    if mode=="relation":
        return np.column_stack((src,extra))
    time=np.log(np.minimum(horizon,90))/np.log(90)
    return np.column_stack((src,extra,extra[:,[1,4,8,11]]*time))


def atlas_input(data,names):
    p,d0,h,y,group=data
    arrays=[]
    for protein in names:
        path=protein+".npz"
        with (np.load(E05/"cache_real"/path) as r,np.load(E05/"cache_gbn2"/path) as g,
              np.load(E05/"cache_mdgen"/path) as m):
            keep=g["hb_form_valid"].astype(bool)&m["hb_form_valid"].astype(bool)
            np.testing.assert_allclose(r["hb_form_series"][keep], h[group==protein],atol=1e-6)
            arrays.append(r["hb_form_pair"][keep])
    return p,d0,h,y,group,arrays


def matrix(data,mode):
    p,d0,h,y,g,pairs=data
    if mode=="baseline":
        extra=None
    else:
        borders=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1,len(g)]
        extra=np.concatenate([competitive(h[a:b],q) for a,b,q in zip(borders[:-1],borders[1:],pairs,strict=True)])
    x=np.concatenate([descriptor(p,d0,h,None,ns,mode,extra) for ns in HORIZONS])
    return x,y.T.ravel()


def train():
    model=frozen()
    split=eligible()
    datasets=[atlas_input(collect_atlas(names,model,stage),names) for stage,names in split.items()]
    results={}
    estimators={}
    with threadpool_limits(limits=3):
        for mode in ("baseline","relation","relation_time"):
            x,y=matrix(datasets[0],mode)
            v,vy=matrix(datasets[1],mode)
            for regularization in (0.003,0.03,0.3):
                clf=make_pipeline(StandardScaler(),LogisticRegression(C=regularization,max_iter=500))
                clf.fit(x,y)
                name=f"{mode}_{regularization}"
                estimators[name]=(mode,clf)
                results[name]=metric(vy,clf.predict_proba(v)[:,1])
    choices={}
    for category in ("baseline","relation"):
        keys=[name for name in results if name.startswith(category)]
        chosen=min(keys,key=lambda k:results[k]["log_loss"])
        mode,clf=estimators[chosen]
        dump(clf,DEST/f"competition_{category}.joblib")
        held,y=matrix(datasets[-1],mode)
        choices[category]={"selected":chosen,"mode":mode,"fixed_atlas_test":metric(y,clf.predict_proba(held)[:,1])}
        print(category,chosen,results[chosen],choices[category]["fixed_atlas_test"],flush=True)
    (DEST/"competition_selection.json").write_text(json.dumps({"selected":choices,"validation":results,"split":split},indent=2)+"\n")


def external(case):
    selected=json.loads((DEST/"competition_selection.json").read_text())["selected"]
    estimators={key:load(DEST/f"competition_{key}.joblib") for key in selected}
    model=frozen()
    pdbs,tracks=unpack(ROOT/f"FLuc_d4-{case}.zip",ROOT/f"fluc_input_{case}")
    pools={ns:[] for ns in NS}
    for track in tracks:
        pdb=find_topology(pdbs,track)
        stream=mda.Universe(str(pdb),str(track))
        times=np.array([frame.time for frame in stream.trajectory])
        if np.any(np.diff(times)<=0):
            continue
        np.testing.assert_allclose(times[:11]-times[0],np.arange(11)*100,atol=20)
        x,pairs,t0=static_input(f"{case}_{track.stem}",pdb,track,stream,10)
        score=expit(model.inplace_predict(x,predict_type="margin"))
        a,b=pairs.T

        def distance(f):
            _,pos,box=frame(stream,f)
            return mic_dist(pos[a],pos[b],box)

        hist=np.column_stack([distance(f) for f in range(11)])
        aux=competitive(hist,pairs)
        for ns in NS:
            t=t0+ns*1000
            k=int(np.argmin(np.abs(times-t)))
            if abs(times[k]-t)>20: continue
            label=distance(k)<=3.5
            predictions={name:clf.predict_proba(
                descriptor(score,x[:,0],hist,pairs,ns,selected[name]["mode"],aux))[:,1]
                for name,clf in estimators.items()}
            pools[ns].append((label,predictions))
    report={}
    for ns,rows in pools.items():
        if not rows: continue
        y=np.concatenate([row[0] for row in rows])
        report[ns]={key:metric(y,np.concatenate([r[1][key] for r in rows])) for key in estimators}
        print(case,ns,{k:round(v["auprc"],5) for k,v in report[ns].items()},flush=True)
    (DEST/f"competition_fluc_{case}.json").write_text(json.dumps(report,indent=2)+"\n")


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--train",action="store_true")
    cli.add_argument("--construct",nargs="+",choices=("80","110","150"))
    args=cli.parse_args()
    if args.train: train()
    for case in args.construct or []: external(case)


if __name__=="__main__":
    main()
