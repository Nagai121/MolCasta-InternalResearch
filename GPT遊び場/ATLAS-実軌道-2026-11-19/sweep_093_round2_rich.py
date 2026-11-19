"""Round 2: geometry, local competing interactions and chemical identities.

Uses 18 original ATLAS trajectories converted to MiniTopol A.
No MD history input, all features from the currently observed coordinates.
Protein-disjoint train / validation / final test. Targets: AUC >=0.93.
"""
import json, os, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.metrics import roc_auc_score,brier_score_loss,log_loss

import atlas_minitopol_models as exp

for table in (exp.DONOR_N,exp.DONOR_O,exp.ACCEPTOR_O):
    for k in table: table[k]=tuple(sorted(table[k]))
SEED=20261119
rng=np.random.default_rng(SEED)
OUT=Path(os.environ.get("ATLAS_EXPERIMENT_DIR","atlas_experiment"))
OUT.mkdir(exist_ok=True,parents=True)
SOURCE=["1bgf_A","1ifg_A","1j8r_A","2b0a_A"]
TEST=["1mix_A","2qt4_A"]
RESIDUES=["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
          "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"]
TARGET_LAG=10

def safe_cos(u,v):
    return np.sum(u*v,axis=-1)/np.maximum(1e-8,np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1))

def min2_excluding(masked,ii,jj):
    # Candidate may or may not be the nearest competitor.
    row=np.partition(masked,1,axis=1)[:,:2]
    col=np.partition(masked,1,axis=0)[:2,:]
    best_d,second_d=row[:,0],row[:,1]
    best_a,second_a=col[0],col[1]
    v=masked[ii,jj]
    donor_other=np.where(v<=best_d[ii]+1e-8,second_d[ii],best_d[ii])
    acceptor_other=np.where(v<=best_a[jj]+1e-8,second_a[jj],best_a[jj])
    return np.minimum(donor_other,12), np.minimum(acceptor_other,12)

def rich_build(tid):
    blocks=list(exp.REG.blocks(tid,chunk_frames=128))
    pos=np.concatenate([b.positions for b in blocks],axis=0)
    boxes=np.concatenate([b.box for b in blocks],axis=0)
    maps, donors, acceptors=exp.atom_layout(tid)
    d_at,d_res,d_kind,d_anchor=np.asarray(donors,dtype=int).T
    a_at,a_res,a_kind,a_anchor=np.asarray(acceptors,dtype=int).T
    rnames=np.asarray(exp.REG.atoms(tid)["residue_name"].to_pylist(),dtype=object)
    names=np.asarray([rnames[m["CA"]] for m in maps],dtype=object)
    residue_code=np.array([RESIDUES.index(n) if n in RESIDUES else -1 for n in names])
    charge=np.array([1.0 if n in ("ARG","LYS") else (-1.0 if n in ("ASP","GLU") else 0.0) for n in names],dtype=float)
    ca=np.array([m["CA"] for m in maps],dtype=int)
    n=len(maps)
    sep=np.abs(np.subtract.outer(np.arange(n),np.arange(n)))
    different=d_res[:,None]!=a_res[None,:]
    res_backbone=np.array([m["C"] for m in maps],dtype=int)
    res_cb=np.array([m.get("CB",m["CA"]) for m in maps],dtype=int)
    Xparts,Yparts,Dparts=[],[],[]
    for t in range(49,len(pos)-TARGET_LAG,5):
        cur,box=pos[t],boxes[t]
        dist=exp.distance(cur[d_at,None,:]-cur[None,a_at,:],box)
        cand=(dist>3.5)&(dist<=6.0)&different
        ii,jj=np.where(cand)
        if len(ii)==0:continue
        rd,ra=d_res[ii],a_res[jj]
        def wrapped(v):
            if not np.isfinite(box).all() or abs(np.linalg.det(box))<1e-8:return v
            frac=v @ np.linalg.inv(box)
            return (frac-np.rint(frac)) @ box
        ca_dist=exp.distance(cur[ca,None,:]-cur[None,ca,:],box)
        dense=((ca_dist<=8.0)&(sep>=1)).sum(axis=1)
        da=wrapped(cur[a_at[jj]]-cur[d_at[ii]])
        donor_anchor=wrapped(cur[d_anchor[ii]]-cur[d_at[ii]])
        acc_anchor=wrapped(cur[a_anchor[jj]]-cur[a_at[jj]])
        # Original 14 features. Their definitions match previous playground runs.
        near=(dist<=4)&different
        bonded=(dist<=3.5)&different
        x14=np.stack([
          dist[ii,jj],ca_dist[rd,ra],np.log(np.maximum(sep[rd,ra],1)),
          (d_kind[ii]==0).astype(float),(d_kind[ii]==2).astype(float),
          (a_kind[jj]==0).astype(float),
          safe_cos(acc_anchor,-da),safe_cos(donor_anchor,da),
          near.sum(axis=1)[ii]-1,near.sum(axis=0)[jj]-1,
          bonded.any(axis=1)[ii].astype(float),bonded.any(axis=0)[jj].astype(float),
          dense[rd],dense[ra]],axis=1).astype(np.float32)
        # Number and distance of alternate hydrogen-bond donors/acceptors.
        masked=np.where(different,dist,np.inf)
        competitor_d,competitor_a=min2_excluding(masked,ii,jj)
        counts=[]
        for rad in (3.5,4.0,5.0,6.0):
            q=(masked<=rad)
            counts.extend((q.sum(axis=1)[ii]-(dist[ii,jj]<=rad),
                           q.sum(axis=0)[jj]-(dist[ii,jj]<=rad)))
        cc=cur[ca]
        bb=wrapped(cur[res_backbone]-cc)
        cb=wrapped(cur[res_cb]-cc)
        ca_vector=wrapped(cc[ra]-cc[rd])
        # Charge field / nearby packing around each target residue.
        valid=(sep>=2).astype(np.float32)
        densities=[]
        for rad in (5.,7.,10.,13.):
            mask=(ca_dist<rad)*valid
            cnt=mask.sum(axis=1)
            densities.extend((cnt[rd],cnt[ra]))
        field=(np.where(ca_dist<12,1/np.maximum(ca_dist,2.0),0)*valid)@charge
        positive=(np.where(ca_dist<10,1/np.maximum(ca_dist,2.0),0)*valid)@(charge>0).astype(float)
        negative=(np.where(ca_dist<10,1/np.maximum(ca_dist,2.0),0)*valid)@(charge<0).astype(float)
        pair=np.stack([
          competitor_d,competitor_a,dist[ii,jj]-competitor_d,dist[ii,jj]-competitor_a,
          safe_cos(donor_anchor,-acc_anchor),
          safe_cos(bb[rd],bb[ra]),
          safe_cos(bb[rd],ca_vector),safe_cos(bb[ra],-ca_vector),
          safe_cos(cb[rd],ca_vector),safe_cos(cb[ra],-ca_vector),
          safe_cos(cb[rd],cb[ra]),
          exp.distance(cur[d_at[ii]]-cc[rd],box),
          exp.distance(cur[a_at[jj]]-cc[ra],box),
          field[rd],field[ra],field[rd]-field[ra],
          positive[rd],positive[ra],negative[rd],negative[ra],
          charge[rd],charge[ra],
          *counts,*densities
        ],axis=1).astype(np.float32)
        # Explicit chemistry indicators (one hot) avoid treating residue IDs as numerical ordinals.
        donor_identity=(residue_code[rd,None]==np.arange(20)[None,:]).astype(np.float32)
        acceptor_identity=(residue_code[ra,None]==np.arange(20)[None,:]).astype(np.float32)
        xx=np.column_stack([x14,pair,donor_identity,acceptor_identity])
        future=exp.distance(pos[t+TARGET_LAG,d_at[ii]]-pos[t+TARGET_LAG,a_at[jj]],boxes[t+TARGET_LAG])
        Xparts.append(xx)
        Yparts.append((future<=3.5).astype(np.uint8))
        Dparts.append(future.astype(np.float32))
    X=np.concatenate(Xparts)
    Y=np.concatenate(Yparts)
    D=np.concatenate(Dparts)
    assert X.shape[1]>=75 and np.isfinite(X).all(),(tid,X.shape)
    return X,Y,D

def load():
    rows={}
    for protein in SOURCE+TEST:
        parts=[rich_build(f"atlas-{protein}-analysis-R{r}") for r in (1,2,3)]
        X=np.concatenate([q[0] for q in parts])
        Y=np.concatenate([q[1] for q in parts])
        D=np.concatenate([q[2] for q in parts])
        if len(Y)>90000:
            ix=rng.choice(len(Y),90000,replace=False)
            X,Y,D=X[ix],Y[ix],D[ix]
        rows[protein]=(X,Y,D)
        print("READY",protein,"shape",X.shape,"positives",int(Y.sum()),flush=True)
    return rows

def models():
    from catboost import CatBoostClassifier
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    return {
      "rich_HGB_31":HistGradientBoostingClassifier(max_iter=250,max_leaf_nodes=31,learning_rate=.065,l2_regularization=.1,random_state=0),
      "rich_HGB_63":HistGradientBoostingClassifier(max_iter=380,max_leaf_nodes=63,learning_rate=.045,l2_regularization=.5,random_state=0),
      "rich_LGBM_31":LGBMClassifier(n_estimators=450,learning_rate=.035,num_leaves=31,min_child_samples=80,reg_lambda=3,verbosity=-1,n_jobs=2,random_state=0),
      "rich_LGBM_63":LGBMClassifier(n_estimators=520,learning_rate=.027,num_leaves=63,min_child_samples=110,reg_lambda=6,verbosity=-1,n_jobs=2,random_state=0),
      "rich_XGB_5":XGBClassifier(n_estimators=520,max_depth=5,learning_rate=.03,min_child_weight=14,subsample=.9,colsample_bytree=.85,reg_lambda=5,tree_method="hist",n_jobs=2,random_state=0),
      "rich_XGB_7":XGBClassifier(n_estimators=600,max_depth=7,learning_rate=.024,min_child_weight=22,subsample=.9,colsample_bytree=.85,reg_lambda=8,tree_method="hist",n_jobs=2,random_state=0),
      "rich_Catboost_6":CatBoostClassifier(iterations=600,depth=6,learning_rate=.045,l2_leaf_reg=7,thread_count=2,random_seed=0,verbose=False),
      "rich_Catboost_8":CatBoostClassifier(iterations=650,depth=8,learning_rate=.037,l2_leaf_reg=10,thread_count=2,random_seed=0,verbose=False),
      "rich_ExtraTrees":ExtraTreesClassifier(n_estimators=350,min_samples_leaf=20,max_features=.85,n_jobs=2,random_state=0)
    }

def metric(y,p):
    p=np.clip(p,1e-7,1-1e-7)
    return {"auc":float(roc_auc_score(y,p)),"brier":float(brier_score_loss(y,p)),
            "logloss":float(log_loss(y,p,labels=[0,1]))}

def main():
    rows=load()
    Xtrain=np.concatenate([rows[p][0] for p in SOURCE[:3]])
    Ytrain=np.concatenate([rows[p][1] for p in SOURCE[:3]])
    Xv,Yv,_=rows[SOURCE[3]]
    baseline={}
    timings={}
    opts=models()
    for name,model in opts.items():
        tick=time.monotonic()
        try:
            model.fit(Xtrain,Ytrain)
            score=metric(Yv,model.predict_proba(Xv)[:,1])
            baseline[name]=score
            timings[name]=round(time.monotonic()-tick,1)
            print("VALIDATION",name,score,"time",timings[name],flush=True)
        except Exception as exc:
            baseline[name]={"error":repr(exc)}
            print("FAILED",name,repr(exc),flush=True)
    ranking=sorted((n for n in opts if "auc" in baseline[n]),key=lambda n:baseline[n]["auc"],reverse=True)
    winners=ranking[:4]
    print("SELECTED internal validation:",winners,flush=True)
    Xfull=np.concatenate([rows[p][0] for p in SOURCE])
    Yfull=np.concatenate([rows[p][1] for p in SOURCE])
    predictions={p:{} for p in TEST}
    for name in winners:
        tick=time.monotonic()
        mod=models()[name]
        mod.fit(Xfull,Yfull)
        for p in TEST:predictions[p][name]=mod.predict_proba(rows[p][0])[:,1]
        print("TRAIN_FINAL",name,"time",round(time.monotonic()-tick,1),flush=True)
    report={"data":"ATLAS MiniTopol A from permanent Release; six proteins,18 replicas,1001 frames each",
       "features":"current-frame geometry, polar competitors, coarse charge fields, residue identity",
       "n_features":int(Xtrain.shape[1]),"target":"formation distance<=3.5A after 1ns",
       "train":SOURCE[:3],"internal_validation":SOURCE[3],"final_training":SOURCE,
       "held_out":TEST,"random_seed":SEED,"validate_scores":baseline,
       "validation_fit_seconds":timings,"selected":winners,"test":{}}
    for p in TEST:
        Y=rows[p][1]
        output={name:metric(Y,score) for name,score in predictions[p].items()}
        for k in (2,3,4):
            if k<=len(winners):
                avg=np.mean([predictions[p][n] for n in winners[:k]],axis=0)
                output[f"ensemble_top{k}"]=metric(Y,avg)
        report["test"][p]=output
        np.savez_compressed(OUT/f"rich_preds_{p}.npz",y=Y,**predictions[p])
        print("FINAL_TEST",p,json.dumps(output),flush=True)
    (OUT/"sweep_round2_rich_report.json").write_text(json.dumps(report,indent=2))
    print("DONE",json.dumps(report["test"]),flush=True)

if __name__=="__main__": main()
