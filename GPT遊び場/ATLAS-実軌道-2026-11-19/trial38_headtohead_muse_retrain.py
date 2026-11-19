"""Re-run original frozen R8 versus Muse's exactly documented iteration 9 on SAME candidate rows.
IMPORTANT: Muse iteration 38 checkpoint and complete hyperparameters were not found;
this deliberately does NOT claim to run trial 38. Its AUC .9293 is a reference only.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, average_precision_score
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"code"))
import win_build,rich_build
from minitopol import Workspace
from minitopol.registry import Registry

PROTEINS=("1bgf_A","1ifg_A","1j8r_A","1mix_A","1msc_A","1qw2_A",
          "2b0a_A","2cg7_A","2j6b_A","2qev_A","2qt4_A","2w0g_A","3hvv_A","5ydn_A")
TRAIN=tuple(p for p in PROTEINS if p!="1mix_A")
ITER9={"kind":"base+rich","max_iter":2146,"lr":0.040671407048945535,
       "leaves":31,"min_leaf":97,"l2":0.36318733227681754,
       "cap":120000,"seed":30327,"ntrain":13}
TRIAL38_REPORTED={"auc":0.9293,"brier":0.0441,"logloss":0.1454,"executed":False,
                  "note":"Exact iteration 38 checkpoint and hyperparameters were absent."}

def metrics(y,p):
    y=np.asarray(y,np.uint8);p=np.clip(p,1e-15,1-1e-15)
    idx=np.minimum((p*15).astype(int),14)
    ece=sum(float((idx==b).mean())*abs(float(y[idx==b].mean()-p[idx==b].mean()))
            for b in range(15) if (idx==b).any())
    return {"auc":float(roc_auc_score(y,p)),
            "auprc":float(average_precision_score(y,p)),
            "brier":float(brier_score_loss(y,p)),
            "logloss":float(log_loss(y,p,labels=[0,1])),
            "ece":ece,"rows":len(y),"positives":int(y.sum())}

def load_protein(p):
    reg=Registry(Workspace(Path("atlas-ws/storage")))
    Xparts=[];Yparts=[];rr=[];tt=[];kk=[]
    for replica in (1,2,3):
        tid=f"atlas-{p}-analysis-R{replica}"
        wc=win_build.build_win(tid)
        rc=rich_build.build_rich(tid)
        with np.load(wc) as w,np.load(rc) as rich:
            lag=int(np.flatnonzero(w["lags"]==10)[0])
            mask=(~w["state"]) & w["valid"][:,lag]
            Xparts.append(np.concatenate([w["X"][mask],rich["R"][mask]],axis=1).astype(np.float32))
            Yparts.append(w["Y"][mask,lag].astype(np.uint8))
            if p=="1mix_A":
                n=len(reg.atoms(tid).to_pydict()["name"])
                d=w["d_atom"][mask];a=w["a_atom"][mask]
                rr.append(np.full(mask.sum(),replica,np.int8))
                tt.append(w["origin"][mask].astype(np.int16))
                kk.append(np.minimum(d,a).astype(np.int64)*n+np.maximum(d,a).astype(np.int64))
        print("LOADED",p,replica,len(Yparts[-1]),int(Yparts[-1].sum()),flush=True)
    out={"X":np.concatenate(Xparts),"y":np.concatenate(Yparts)}
    if p=="1mix_A":
        out.update(replica=np.concatenate(rr),origin=np.concatenate(tt),key=np.concatenate(kk))
    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--r8",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    t0=time.monotonic()
    data={p:load_protein(p) for p in PROTEINS}
    test=data["1mix_A"]
    assert test["X"].shape[1]==118
    assert len(test["y"])==591546 and int(test["y"].sum())==38993
    with np.load(a.r8) as r:
        r8={k:r[k] for k in r.files}
    ia=np.lexsort((test["key"],test["origin"],test["replica"]))
    ib=np.lexsort((r8["key"],r8["origin"],r8["replica"]))
    match={
        "replica":bool(np.array_equal(test["replica"][ia],r8["replica"][ib])),
        "origin":bool(np.array_equal(test["origin"][ia],r8["origin"][ib])),
        "pairkey":bool(np.array_equal(test["key"][ia],r8["key"][ib])),
        "labels":bool(np.array_equal(test["y"][ia],r8["label"][ib]))}
    print("PAIRED_SAMPLE_IDENTITY",match,flush=True)
    if not all(match.values()):raise ValueError("Individual evaluation rows differ")
    XX=[];YY=[];counts={}
    for p in TRAIN:
        d=data[p]
        n=len(d["y"])
        ids=(np.arange(n) if n<=ITER9["cap"] else
             np.random.default_rng(ITER9["seed"]).choice(n,ITER9["cap"],replace=False))
        counts[p]=len(ids)
        XX.append(d["X"][ids]);YY.append(d["y"][ids])
    X=np.concatenate(XX);y=np.concatenate(YY)
    print("TRAIN_MUSE_ITER9",len(y),int(y.sum()),json.dumps(ITER9),flush=True)
    model=HistGradientBoostingClassifier(
        max_iter=ITER9["max_iter"],learning_rate=ITER9["lr"],
        max_leaf_nodes=ITER9["leaves"],min_samples_leaf=ITER9["min_leaf"],
        l2_regularization=ITER9["l2"],random_state=ITER9["seed"])
    start=time.monotonic()
    model.fit(X,y)
    print("MUSE_ITER9_TRAINED",model.n_iter_,time.monotonic()-start,flush=True)
    muse_prob=model.predict_proba(test["X"])[:,1].astype(np.float32)
    yy=test["y"][ia]
    preds={"Muse_iteration9_RETRAINED":muse_prob[ia],
           "Original_R8_T3":r8["r8_t3"][ib],
           "Original_R8_T0":r8["r8_t0"][ib]}
    scores={name:metrics(yy,prob) for name,prob in preds.items()}
    assert abs(scores["Original_R8_T3"]["auc"]-0.9028791880935766)<1e-6
    np.savez_compressed(a.out/"matched_predictions.npz",label=yy,
        replica=test["replica"][ia],origin=test["origin"][ia],
        pairkey=test["key"][ia],Muse_iter9=preds["Muse_iteration9_RETRAINED"],
        R8_T3=preds["Original_R8_T3"],R8_T0=preds["Original_R8_T0"])
    comparison={"completed":True,
        "true_muse_trial38_executed":False,
        "muse_trial38_historical_reference_only":TRIAL38_REPORTED,
        "muse_retrained_model":"iteration9 exact documented settings, 13 proteins",
        "muse_configuration":ITER9,
        "muse_training_per_protein_counts":counts,
        "muse_train_rows":int(len(y)),
        "muse_train_positives":int(y.sum()),
        "muse_actual_boosting_iterations":int(model.n_iter_),
        "same_591546_candidate_rows_verified":match,
        "measured_scores":scores,
        "muse_iter9_minus_R8_T3":{
            k:scores["Muse_iteration9_RETRAINED"][k]-scores["Original_R8_T3"][k]
            for k in ("auc","brier","logloss","ece")},
        "published_muse_iter9_auc":0.9287,
        "published_muse_trial38_auc":0.9293,
        "elapsed_seconds":round(time.monotonic()-t0,2),
        "restrictions":[
            "Trial38 cannot be executed as-is from this GitHub repository: the exact config and estimator are missing.",
            "Do not rename or pass off Muse iteration9 as trial38.",
            "Training is on 13 other proteins; evaluation 1mix_A is matched exactly by replica, origin and atom identity.",
            "Development protein previously used to tune experiments; not a blind independent evaluation.",
            "Historical scalar x-box distance/label semantics retained.",
            "Library versions and Colab hardware differ from the historical training runtime."
        ]}
    (a.out/"headtohead.json").write_text(json.dumps(comparison,indent=2)+"\n")
    lines=["# Direct model executions: Muse iteration9 vs original R8",
          "","The exact Muse trial38 model was unavailable. Do not mistake this for a trial38 execution.",
          "All individual evaluation rows and labels matched by atom pair, replica and time.",
          "","| Model | AUC | Brier | Log Loss | ECE |","|---|---:|---:|---:|---:|"]
    for name,s in scores.items():
        lines.append(f"| {name} | {s['auc']:.6f} | {s['brier']:.6f} | {s['logloss']:.6f} | {s['ece']:.6f} |")
    lines.extend(["","Historical trial38: AUC .9293, Brier .0441, Log Loss .1454 (NOT executed).",
                  "","The fully specified Muse iteration9 hyperparameters were obtained from code/colab_campaign/supervisor3.py."])
    (a.out/"headtohead.md").write_text("\n".join(lines)+"\n")
    print("DONE_HEAD_TO_HEAD",json.dumps(scores),flush=True)

if __name__=="__main__":main()
