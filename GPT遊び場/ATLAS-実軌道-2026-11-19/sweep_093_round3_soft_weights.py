"""Round 3: soft continuous teacher, asymmetric sample weight, boosted classifiers.

AUC target >= 0.93 on original 1ns hydrogen bond formation event.
Selection: train proteins 1bgf/1ifg/1j8r; validation 2b0a;
untouched test labels for 1mix/2qt4 until top models are selected.
"""
import json,os,time
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score,brier_score_loss,log_loss
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import atlas_minitopol_models as exp

for tab in (exp.DONOR_N,exp.DONOR_O,exp.ACCEPTOR_O):
    for k in tab:tab[k]=tuple(sorted(tab[k]))
rng=np.random.default_rng(20261119)
OUT=Path(os.environ.get("ATLAS_EXPERIMENT_DIR","atlas_experiment"));OUT.mkdir(parents=True,exist_ok=True)
TRAIN=["1bgf_A","1ifg_A","1j8r_A"];VALID="2b0a_A";TEST=("1mix_A","2qt4_A")
def rows():
    out={}
    for p in TRAIN+[VALID]+list(TEST):
        parts=[exp.build(f"atlas-{p}-analysis-R{r}") for r in range(1,4)]
        x=np.concatenate([z[0] for z in parts]);y=np.concatenate([z[1] for z in parts]);d=np.concatenate([z[2] for z in parts])
        if len(y)>90000:
            selected=rng.choice(len(y),90000,replace=False)
            x,y,d=x[selected],y[selected],d[selected]
        out[p]=(x,y,d)
        print("READY",p,len(y),int(y.sum()),flush=True)
    return out
def configurations():
    trials=[]
    for depth,iters,w in [(6,750,1.),(6,750,2.),(8,800,2.),(8,800,4.),(8,850,8.)]:
        name=f"CatBoost_d{depth}_w{w:g}"
        def create(depth=depth,iters=iters,w=w):
            return CatBoostClassifier(iterations=iters,depth=depth,learning_rate=.034,l2_leaf_reg=7,thread_count=2,random_seed=0,verbose=False,class_weights=[1.,w])
        trials.append((name,create,"binary"))
    for width in (.12,.24,.4):
        name=f"CatBoost_soft_{width}"
        def create(width=width):
            return CatBoostClassifier(iterations=750,depth=6,learning_rate=.037,l2_leaf_reg=7,thread_count=2,random_seed=0,verbose=False,loss_function="CrossEntropy")
        trials.append((name,create,("soft",width)))
    trials.append(("XGB_weighted4",lambda: XGBClassifier(n_estimators=550,max_depth=5,learning_rate=.03,min_child_weight=13,subsample=.9,colsample_bytree=.9,reg_lambda=4,scale_pos_weight=4,tree_method="hist",n_jobs=2,random_state=0),"binary"))
    trials.append(("LightGBM_weighted3",lambda: LGBMClassifier(n_estimators=500,learning_rate=.035,num_leaves=31,min_child_samples=80,reg_lambda=3,scale_pos_weight=3,verbosity=-1,n_jobs=2,random_state=0),"binary"))
    return trials
def metric(y,p):
    p=np.clip(p,1e-7,1-1e-7)
    return {"auc":float(roc_auc_score(y,p)),"brier":float(brier_score_loss(y,p)),"logloss":float(log_loss(y,p,labels=[0,1]))}
def target(y,d,kind):
    if kind=="binary":return y
    assert kind[0]=="soft"
    return expit(np.clip((3.5-d)/kind[1],-25,25))
def main():
    data=rows()
    x=np.concatenate([data[p][0] for p in TRAIN])
    y=np.concatenate([data[p][1] for p in TRAIN])
    d=np.concatenate([data[p][2] for p in TRAIN])
    xv,yv,dv=data[VALID]
    scores=[];options={name:(make,kind) for name,make,kind in configurations()}
    for name,(make,kind) in options.items():
        tick=time.monotonic()
        try:
            model=make()
            model.fit(x,target(y,d,kind))
            p=model.predict_proba(xv)[:,1]
            m=metric(yv,p)
            scores.append({"model":name,"validation":m,"seconds":round(time.monotonic()-tick,2)})
            print("VALID",name,m,flush=True)
        except Exception as e:
            scores.append({"model":name,"error":repr(e)})
            print("FAILED",name,repr(e),flush=True)
    ranked=sorted([s for s in scores if "validation" in s],key=lambda z:z["validation"]["auc"],reverse=True)
    chosen=[z["model"] for z in ranked[:4]]
    X=np.concatenate([data[p][0] for p in TRAIN+[VALID]])
    Y=np.concatenate([data[p][1] for p in TRAIN+[VALID]])
    D=np.concatenate([data[p][2] for p in TRAIN+[VALID]])
    result={"data":"MiniTopol A ATLAS real MD","validation":scores,"selected":chosen,"test":{}}
    preds={p:{} for p in TEST}
    for name in chosen:
        make,kind=options[name]
        model=make()
        model.fit(X,target(Y,D,kind))
        for p in TEST:preds[p][name]=model.predict_proba(data[p][0])[:,1]
    for p in TEST:
        yy=data[p][1]
        res={k:metric(yy,v) for k,v in preds[p].items()}
        for n in (2,3,4):
            if len(chosen)>=n:
                res["mean_top"+str(n)]=metric(yy,np.mean([preds[p][name] for name in chosen[:n]],axis=0))
        result["test"][p]=res
        np.savez_compressed(OUT/f"soft_weighted_preds_{p}.npz",y=yy,**preds[p])
        print("TEST",p,json.dumps(res),flush=True)
    (OUT/"sweep_round3_soft_weighted.json").write_text(json.dumps(result,indent=2))
    print("FINISHED",json.dumps(result["test"]),flush=True)
if __name__=="__main__":main()
