"""AUC 0.93 trial: independently increase ATLAS training protein diversity.

Baseline: original 4 source proteins. Expansion adds 5 distinct ATLAS proteins
that are converted through MiniTopol's own ATLAS client/importer. Model target
and both heldout proteins remain unchanged. All learned features come from
one static source frame only, never past or future observed motion.
"""
import json,os,time,traceback
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,brier_score_loss,log_loss

from minitopol.atlas import AtlasClient,import_atlas
import atlas_minitopol_models as exp
import sweep_093_round2_rich as rich

SEED=20261119
rng=np.random.default_rng(SEED)
OUT=Path(os.environ.get("ATLAS_EXPERIMENT_DIR","atlas_experiment"))
OUT.mkdir(exist_ok=True,parents=True)
ORIGINAL=["1bgf_A","1ifg_A","1j8r_A","2b0a_A"]
NEW=["1k5n_A","2au7_A","3hvv_A","5ydn_A","6sup_A"]
VALID="2b0a_A"
TEST=["1mix_A","2qt4_A"]

def extract(protein):
    parts=[]
    for r in (1,2,3):
        tid=f"atlas-{protein}-analysis-R{r}"
        try:
            parts.append(rich.rich_build(tid))
        except Exception as e:
            print("EXTRACT_FAILED",tid,repr(e),flush=True)
    if not parts:
        raise RuntimeError(f"No converted A in {protein}")
    x=np.concatenate([p[0] for p in parts]);y=np.concatenate([p[1] for p in parts]);d=np.concatenate([p[2] for p in parts])
    if len(y)>90000:
        ix=rng.choice(len(y),size=90000,replace=False)
        x,y,d=x[ix],y[ix],d[ix]
    print("READY",protein,x.shape,int(y.sum()),"replicas",len(parts),flush=True)
    return x,y,d

def fitdata(rows,names):
    return np.concatenate([rows[n][0] for n in names]),np.concatenate([rows[n][1] for n in names])

def auc(y,p):
    q=np.clip(p,1e-7,1-1e-7)
    return {"auc":float(roc_auc_score(y,q)), "brier":float(brier_score_loss(y,q)),
            "logloss":float(log_loss(y,q,labels=[0,1]))}

def models():
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    return {
        "CatBoost8":lambda: CatBoostClassifier(iterations=650,depth=8,learning_rate=.037,
                 l2_leaf_reg=10,thread_count=2,random_seed=0,verbose=False),
        "CatBoost6":lambda: CatBoostClassifier(iterations=650,depth=6,learning_rate=.045,
                 l2_leaf_reg=7,thread_count=2,random_seed=0,verbose=False),
        "CatBoost8_weight2":lambda: CatBoostClassifier(iterations=650,depth=8,learning_rate=.037,
                 l2_leaf_reg=10,thread_count=2,random_seed=0,verbose=False,class_weights=[1,2]),
        "LGBM63":lambda: LGBMClassifier(n_estimators=520,learning_rate=.027,num_leaves=63,
                 min_child_samples=110,reg_lambda=6,verbosity=-1,n_jobs=2,random_state=0),
        "XGB5":lambda: XGBClassifier(n_estimators=520,max_depth=5,learning_rate=.03,
                 min_child_weight=14,subsample=.9,colsample_bytree=.85,reg_lambda=5,
                 tree_method="hist",n_jobs=2,random_state=0)
    }

def main():
    tic=time.monotonic()
    client=AtlasClient(timeout=180)
    downloaded={}
    problems={}
    for protein in NEW:
        try:
            print("ATLAS DOWNLOAD",protein,flush=True)
            info=client.download(exp.WS,protein,"analysis")
            downloaded[protein]={"sha256":info["sha256"],"zip":info["archive"]}
            imported=import_atlas(exp.WS,protein,"analysis",hydrogen_bonds=False)
            good=[r for r in imported["replicas"] if r["A"]=="complete"]
            if len(good)<2:
                raise RuntimeError(f"Converted {len(good)} of 3 A replicas: {imported}")
            print("ATLAS CONVERTED",protein,[r["trajectory_id"] for r in good],flush=True)
        except Exception as ex:
            problems[protein]={"error":repr(ex),"traceback":traceback.format_exc()[-1000:]}
            print("ATLAS FAILED",protein,repr(ex),flush=True)

    rows={}
    for p in ORIGINAL+NEW+TEST:
        try: rows[p]=extract(p)
        except Exception as exc:
            problems[p]={"error":repr(exc)}
            print("LOADING FAILED",p,repr(exc),flush=True)
    additional=[p for p in NEW if p in rows]
    if len(additional)<2:
        raise RuntimeError(f"Fewer than two new proteins available: {additional}, errors {problems}")

    train_orig=ORIGINAL[:-1]
    train_extra=train_orig+additional
    xv,yv,_=rows[VALID]
    validation={}
    times={}
    for name,make in models().items():
        t0=time.monotonic()
        X,Y=fitdata(rows,train_extra)
        model=make().fit(X,Y)
        val=auc(yv,model.predict_proba(xv)[:,1])
        validation[name]=val
        times[name]=round(time.monotonic()-t0,2)
        print("VALID",name,val,"seconds",times[name],flush=True)
    selected=sorted(validation,key=lambda n:validation[n]["auc"],reverse=True)[:3]
    print("SELECTED",selected,flush=True)
    models_to_run=list(dict.fromkeys(["CatBoost8"]+selected))
    final_train=ORIGINAL+additional
    Xfull,Yfull=fitdata(rows,final_train)
    train_old_x,train_old_y=fitdata(rows,ORIGINAL)
    result={"source":"ATLAS real MD MiniTopol A","new_proteins":additional,
            "new_downloads":downloaded,"problems":problems,
            "new_protein_count":len(additional),"original_train":ORIGINAL,
            "expanded_train":final_train,"validation_train":train_extra,
            "validation_protein":VALID,"target":"1ns D-A distance<=3.5A",
            "features":int(Xfull.shape[1]),"validation":validation,
            "validation_seconds":times,"selected":selected,"test":{},
            "input_scope":"single current static structure; no past-motion observations"}
    tested={p:{} for p in TEST}
    # Paired old/new-data benchmark for same algorithm.
    old=models()["CatBoost8"]().fit(train_old_x,train_old_y)
    for p in TEST:
        tested[p]["CatBoost8_original4"]=old.predict_proba(rows[p][0])[:,1]
    for name in models_to_run:
        t0=time.monotonic()
        model=models()[name]().fit(Xfull,Yfull)
        for p in TEST:
            tested[p][name+"_expanded"]=model.predict_proba(rows[p][0])[:,1]
        print("FINAL_FIT",name,round(time.monotonic()-t0,2),flush=True)
    for p in TEST:
        y=rows[p][1]
        out={k:auc(y,v) for k,v in tested[p].items()}
        avg=np.mean([tested[p][n+"_expanded"] for n in selected],axis=0)
        out["top3_mean_expanded"]=auc(y,avg)
        tested[p]["top3_mean_expanded"]=avg
        result["test"][p]=out
        np.savez_compressed(OUT/f"extended_preds_{p}.npz",y=y,**tested[p])
        print("FINAL_TEST",p,json.dumps(out),flush=True)
    result["total_wall_seconds"]=round(time.monotonic()-tic,2)
    (OUT/"extended_proteins_report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print("FINISHED",json.dumps({"additional":additional,"test":result["test"]},ensure_ascii=False),flush=True)

if __name__=="__main__":main()
