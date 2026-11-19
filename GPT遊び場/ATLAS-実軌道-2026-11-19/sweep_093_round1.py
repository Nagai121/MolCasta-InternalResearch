"""AUC 0.93 exploration, round 1: multiple tree families, held-out proteins.

Four source proteins supply training and internal selection. The final 1mix_A
and 2qt4_A are NEVER used for selecting an individual model.
Directly reads the durable MiniTopol A workspace (not simulated coordinates).
"""
import json, os, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

import atlas_minitopol_models as exp

for table in (exp.DONOR_N, exp.DONOR_O, exp.ACCEPTOR_O):
    for key in table:
        table[key]=tuple(sorted(table[key]))
SEED=20261119
rng=np.random.default_rng(SEED)
OUT=Path(os.environ.get("ATLAS_EXPERIMENT_DIR","atlas_experiment"))
OUT.mkdir(parents=True,exist_ok=True)
SOURCE=["1bgf_A","1ifg_A","1j8r_A","2b0a_A"]
TEST=["1mix_A","2qt4_A"]

def load():
    all_data={}
    for protein in SOURCE+TEST:
        parts=[exp.build(f"atlas-{protein}-analysis-R{r}") for r in range(1,4)]
        X=np.concatenate([z[0] for z in parts])
        y=np.concatenate([z[1] for z in parts])
        d=np.concatenate([z[2] for z in parts])
        if len(y)>90000:
            idx=rng.choice(len(y),90000,replace=False)
            X,y,d=X[idx],y[idx],d[idx]
        all_data[protein]=(X,y,d)
        print("DATA",protein,X.shape,"positives",sum(y),flush=True)
    return all_data

def models():
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    options={
      "HGB_31x220":HistGradientBoostingClassifier(max_iter=220,learning_rate=.075,max_leaf_nodes=31,l2_regularization=.01,random_state=0),
      "HGB_63x380":HistGradientBoostingClassifier(max_iter=380,learning_rate=.045,max_leaf_nodes=63,l2_regularization=.2,random_state=0),
      "HGB_15x500":HistGradientBoostingClassifier(max_iter=500,learning_rate=.04,max_leaf_nodes=15,l2_regularization=.1,random_state=0),
      "ExtraTrees_350_leaf10":ExtraTreesClassifier(n_estimators=350,min_samples_leaf=10,max_features=.9,n_jobs=2,random_state=0),
      "ExtraTrees_350_leaf25":ExtraTreesClassifier(n_estimators=350,min_samples_leaf=25,max_features=1,n_jobs=2,random_state=0),
      "LightGBM_400_leaf31":LGBMClassifier(n_estimators=400,learning_rate=.035,num_leaves=31,min_child_samples=65,reg_lambda=1.0,verbosity=-1,n_jobs=2,random_state=0),
      "LightGBM_550_leaf63":LGBMClassifier(n_estimators=550,learning_rate=.026,num_leaves=63,min_child_samples=100,reg_lambda=3,verbosity=-1,n_jobs=2,random_state=0),
      "XGBoost_480_depth5":XGBClassifier(n_estimators=480,max_depth=5,learning_rate=.035,min_child_weight=10,subsample=.9,colsample_bytree=.9,reg_lambda=4,tree_method="hist",eval_metric="logloss",n_jobs=2,random_state=0),
      "XGBoost_580_depth7":XGBClassifier(n_estimators=580,max_depth=7,learning_rate=.024,min_child_weight=20,subsample=.9,colsample_bytree=.9,reg_lambda=6,tree_method="hist",eval_metric="logloss",n_jobs=2,random_state=0),
      "CatBoost_550_depth6":CatBoostClassifier(iterations=550,depth=6,learning_rate=.045,l2_leaf_reg=5,verbose=False,thread_count=2,random_seed=0),
      "CatBoost_700_depth8":CatBoostClassifier(iterations=700,depth=8,learning_rate=.035,l2_leaf_reg=8,verbose=False,thread_count=2,random_seed=0),
    }
    return options

def metric(y,p):
    p=np.clip(p,1e-7,1-1e-7)
    return {"auc":float(roc_auc_score(y,p)), "brier":float(brier_score_loss(y,p)),
            "logloss":float(log_loss(y,p,labels=[0,1]))}

def main():
    rows=load()
    Xtrain=np.concatenate([rows[p][0] for p in SOURCE[:3]])
    ytrain=np.concatenate([rows[p][1] for p in SOURCE[:3]])
    Xval,yval,_=rows[SOURCE[3]]
    trials=[]
    options=models()
    print("Train",len(ytrain),"internal validation",len(yval),flush=True)
    for name,model in options.items():
        tick=time.monotonic()
        try:
            model.fit(Xtrain,ytrain)
            pred=model.predict_proba(Xval)[:,1]
            score=metric(yval,pred)
            trials.append({"model":name,"internal_validation":score,
                           "seconds":round(time.monotonic()-tick,2)})
            print("VALIDATION",name,score,"seconds",round(time.monotonic()-tick,1),flush=True)
        except Exception as ex:
            trials.append({"model":name,"error":repr(ex)})
            print("FAILED",name,repr(ex),flush=True)
    valid=sorted([x for x in trials if "internal_validation" in x],key=lambda v:v["internal_validation"]["auc"],reverse=True)
    chosen=[x["model"] for x in valid[:4]]
    if "HGB_31x220" not in chosen:chosen.insert(0,"HGB_31x220")
    assert len(chosen)>=2
    Xfull=np.concatenate([rows[p][0] for p in SOURCE])
    yfull=np.concatenate([rows[p][1] for p in SOURCE])
    report={"comparison":"ATLAS MiniTopol A, 14 static features, 1ns future distance<=3.5A",
            "train_proteins":SOURCE[:3],"validation_protein":SOURCE[3],
            "final_train_proteins":SOURCE,"test_proteins":TEST,
            "protocol":"select top4 by validation AUC, then refit on all 4 train proteins",
            "selected":chosen,"validation_trials":trials,"test":{}}
    preds={}
    for name in chosen:
        model=models()[name]
        t=time.monotonic()
        model.fit(Xfull,yfull)
        for protein in TEST:
            p=model.predict_proba(rows[protein][0])[:,1]
            preds.setdefault(protein,{})[name]=p
        print("REFIT",name,round(time.monotonic()-t,1),flush=True)
    for protein in TEST:
        y=rows[protein][1]
        report["test"][protein]={}
        for name,p in preds[protein].items():
            report["test"][protein][name]=metric(y,p)
            print("TEST",protein,name,report["test"][protein][name],flush=True)
        best_names=[x["model"] for x in valid[:3]]
        en=np.mean([preds[protein][n] for n in best_names],axis=0)
        report["test"][protein]["ensemble_top3"]=metric(y,en)
        print("TEST",protein,"ensemble_top3",report["test"][protein]["ensemble_top3"],flush=True)
        np.savez_compressed(OUT/f"sweep_predictions_{protein}.npz",y=y,**preds[protein],ensemble_top3=en)
    (OUT/"sweep_round1_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("FINAL",json.dumps({"validation_sorted":valid,"test":report["test"]},ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
