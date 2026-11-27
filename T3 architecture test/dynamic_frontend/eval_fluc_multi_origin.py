"""Test held-fixed algorithms at multiple origins of the public FLuc trajectories."""
import json
from pathlib import Path

from joblib import load
import MDAnalysis as mda
import numpy as np
from scipy.special import expit

from eval_fluc import ROOT, find_topology, metric, static_input, unpack
from research_history import DEST, columns, frozen
from research_competition import descriptor
from train_history_correction import design as original_design, predict as original_predict
from train_t3i0001 import frame, mic_dist

ORIGINS = (1, 31, 61, 91)
TARGETS = (100, 300, 500, 750, 900)
CONSTRUCTS = ("80", "110", "150")


def nearest(times, time):
    i = int(np.argmin(np.abs(times-time)))
    return i if abs(float(times[i]-time)) <= 20 else None


def evaluate_track(case, pdb, track, t3, models, settings, old, origins=ORIGINS, horizons=TARGETS):
    stream = mda.Universe(str(pdb), str(track))
    times = np.array([ts.time for ts in stream.trajectory], dtype=float)
    if np.any(np.diff(times) <= 0):
        return [], {"track": track.name, "omitted": "non-monotone timestamps"}
    mark = []
    data = []
    for origin_ns in origins:
        origin_time = times[0]+origin_ns*1000
        indices = [nearest(times, origin_time-1000+step*100) for step in range(11)]
        if None in indices or len(set(indices)) != 11:
            mark.append({"origin_ns":origin_ns,"omitted":"history gaps"})
            continue
        targets={ns:nearest(times,origin_time+ns*1000) for ns in horizons}
        if all(i is None for i in targets.values()):
            mark.append({"origin_ns":origin_ns,"omitted":"no target timestamp"})
            continue
        x,pairs,_=static_input(f"{case}_{track.stem}_origin{origin_ns}",pdb,track,stream,indices[-1])
        s=expit(t3.inplace_predict(x,predict_type="margin"))
        a,b=pairs.T
        def distance(index):
            _,pos,box=frame(stream,index)
            return mic_dist(pos[a],pos[b],box)
        h=np.column_stack([distance(idx) for idx in indices])
        np.testing.assert_allclose(h[:,-1],x[:,0],atol=1e-5)
        valid=[]
        for ns,idx in targets.items():
            if idx is None: continue
            label=distance(idx)<=3.5
            pred={"frozen_T3":s}
            for dynamic in (False,True):
                key="history" if dynamic else "static"
                config=settings[key]
                pred[f"original_{key}"]=original_predict(
                    original_design(s,x[:,0],h,ns,dynamic),old[key]["model"])
                pred[f"selected_{key}"]=models[key].predict_proba(
                    columns(s,x[:,0],h,ns,config["lookback_steps"],config["summary"]))[:,1]
            pred["competition"]=models["competition"].predict_proba(
                descriptor(s,x[:,0],h,pairs,ns,settings["competition"]["mode"]))[:,1]
            data.append((origin_ns,ns,label,pred))
            valid.append(ns)
        mark.append({"origin_ns":origin_ns,"candidates":len(pairs),"targets":valid})
        print(case,track.name,origin_ns,len(pairs),len(valid),flush=True)
    return data, {"track":track.name,"origins":mark}


def main():
    t3=frozen()
    base=json.loads((DEST/"frozen_selection.json").read_text())["chosen"]
    old=json.loads((ROOT/"history_correction_results.json").read_text())["arms"]
    relation=json.loads((DEST/"competition_selection.json").read_text())["selected"]["relation"]
    settings={**base,"competition":relation}
    models={name:load(DEST/f"{name}.joblib") for name in base}
    models["competition"]=load(DEST/"competition_relation.joblib")
    summary={}
    for case in CONSTRUCTS:
        pdbs,tracks=unpack(ROOT/f"FLuc_d4-{case}.zip",ROOT/f"fluc_input_{case}")
        packed,metadata=[],[]
        for track in tracks:
            rows,entry=evaluate_track(case,find_topology(pdbs,track),track,t3,models,settings,old)
            metadata.append(entry)
            packed.extend((track.name,*row) for row in rows)
        scores={}
        saved={}
        for ns in TARGETS:
            rows=[r for r in packed if r[2]==ns]
            if not rows: continue
            y=np.concatenate([r[3] for r in rows])
            values={k:np.concatenate([r[4][k] for r in rows]) for k in rows[0][4]}
            scores[ns]={
                "candidates":len(y), "trajectory_origin_groups":len(rows),
                "metrics":{k:metric(y,p) for k,p in values.items()},
                "by_origin_track":[{"track":r[0],"origin_ns":r[1],"n":len(r[3]),
                                     "metrics":{k:metric(r[3],p) for k,p in r[4].items()}}
                                   for r in rows],
            }
            saved[f"{ns}_truth"]=y
            saved[f"{ns}_group"]=np.concatenate([np.repeat(f"{r[0]}:{r[1]}",len(r[3])) for r in rows])
            saved.update({f"{ns}_{key}":p for key,p in values.items()})
        summary[case]={"traces":metadata,"scores":scores}
        np.savez_compressed(DEST/f"multi_origin_{case}_predictions.npz",**saved)
        (DEST/f"multi_origin_{case}.json").write_text(json.dumps(summary[case],indent=2)+"\n")
    (DEST/"multi_origin_summary.json").write_text(json.dumps({
        "contract":{"origins_ns":ORIGINS,"horizons_ns":TARGETS,
                    "origin_groups_share_trajectories":True,"algorithms_held_fixed":True},
        "constructs":summary,
    },indent=2)+"\n")


if __name__=="__main__":
    main()
