"""Fixed 0-1 ns observed history vs single 1 ns structure, three events x six horizons.
Independent reference experiment; DOES NOT use local T1I2006 checkpoint.
Data: ATLAS analysis (100 ps/frame), 6 proteins x 3 replicas, MiniTopol A.
Predicts newly formed HB/salt/contact at t=1+h ns; horizon h=1/5/10/30/50/90 ns.
"""
import json, os, warnings
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from atlas_minitopol_models import REG, atom_layout, distance

PHEN = ("hb", "salt", "contact")
HORIZONS = (1, 5, 10, 30, 50, 90)
PROTEINS = ("1bgf_A", "1ifg_A", "1j8r_A", "2b0a_A", "1mix_A", "2qt4_A")
TRAIN = PROTEINS[:4]
TEST = PROTEINS[4:]
THRESH = {"hb":3.5,"salt":4.0,"contact":4.5}
REACH = {"hb":6.0,"salt":10.0,"contact":12.0}
OUT = Path(os.environ.get("EXPERIMENT_OUT", "history_results"))
OUT.mkdir(parents=True, exist_ok=True)

def pair_dist(pos, box, a, b):
    return distance(pos[a] - pos[b], box)

def reduced_dist(pos, box, a, b, pair_ids, n_pairs):
    # many atom-atom distances mapped back to the same residue pair
    vals = pair_dist(pos, box, a, b)
    out = np.full(n_pairs, np.inf)
    np.minimum.at(out, pair_ids, vals)
    return out

def atom_pairs(maps, ii, jj, selected):
    aa, bb, kk = [], [], []
    for k,(i,j) in enumerate(zip(ii,jj)):
        ia = selected[int(i)]
        ib = selected[int(j)]
        if len(ia)==0 or len(ib)==0: continue
        aa.append(np.repeat(ia,len(ib))); bb.append(np.tile(ib,len(ia)))
        kk.append(np.full(len(ia)*len(ib),k,dtype=np.int32))
    if not aa: raise ValueError("No heavy atom pairs")
    return np.concatenate(aa),np.concatenate(bb),np.concatenate(kk)

def features_from_history(series, bound):
    # 0-1 ns, all eleven 100 ps frames, unchanged for every prediction horizon
    return np.stack([series[0],series.mean(0),series.std(0),
                     series.min(0),series[-1]-series[0],
                     (series<=bound).mean(0)],axis=1).astype(np.float32)

def build(tid):
    meta = REG.manifest(tid)
    blocks = list(REG.blocks(tid,chunk_frames=128))
    pos = np.concatenate([b.positions for b in blocks],axis=0)
    box = np.concatenate([b.box for b in blocks],axis=0)
    times = np.concatenate([b.time for b in blocks],axis=0)
    dt = float(np.median(np.diff(times)))
    if not (98.0<=dt<=102.0 and pos.shape[0]>=911):
        raise RuntimeError(f"{tid}: expected 100ps/frame and >=911 frames; dt={dt}, n={len(pos)}")
    if len(times)!=len(pos): raise RuntimeError(f"{tid}: time shape mismatch")
    t = 10
    at = REG.atoms(tid).to_pydict()
    maps, donors, acceptors = atom_layout(tid)
    names = [at["residue_name"][m["CA"]] for m in maps]
    n = len(maps)
    ca = np.array([m["CA"] for m in maps],dtype=int)
    sep = np.abs(np.subtract.outer(np.arange(n),np.arange(n)))
    ca_d = distance(pos[t,ca[:,None],:]-pos[t,ca[None,:],:],box[t])
    output = {}

    # donor/acceptor distance formation; same thresholds as repo's existing HB study
    da = np.asarray(donors,dtype=int)
    ac = np.asarray(acceptors,dtype=int)
    d_at,d_res,d_kind,_ = da.T
    a_at,a_res,a_kind,_ = ac.T
    dd = distance(pos[t,d_at[:,None],:]-pos[t,a_at[None,:],:],box[t])
    ii,jj = np.where((dd>THRESH["hb"])&(dd<=REACH["hb"])&(d_res[:,None]!=a_res[None,:]))
    if len(ii):
        a,b = d_at[ii],a_at[jj]
        hist = np.stack([pair_dist(pos[f],box[f],a,b) for f in range(11)])
        x = np.stack([hist[-1],ca_d[d_res[ii],a_res[jj]],
                      np.log1p(sep[d_res[ii],a_res[jj]]),
                      (d_kind[ii]==0), (a_kind[jj]==0),
                      (d_kind[ii]==2), (a_kind[jj]==1)],axis=1).astype(np.float32)
        y = np.column_stack([(pair_dist(pos[t+10*h],box[t+10*h],a,b)<=3.5)
                             for h in HORIZONS]).astype(np.uint8)
        output["hb"]=(x,features_from_history(hist,3.5),y)

    # salt bridges between charged residues, min charged-heavy-atom separation
    positive, negative = [], []
    for k,(m,r) in enumerate(zip(maps,names)):
        if r=="LYS" and "NZ" in m: positive.append((k,np.array([m["NZ"]])))
        if r=="ARG":
            aa=np.array([m[a] for a in ("NE","NH1","NH2") if a in m],dtype=int)
            if len(aa): positive.append((k,aa))
        if r in ("ASP","GLU"):
            aa=np.array([m[a] for a in (("OD1","OD2") if r=="ASP" else ("OE1","OE2")) if a in m],dtype=int)
            if len(aa): negative.append((k,aa))
    if positive and negative:
        pi,pj = np.indices((len(positive),len(negative)))
        ii,jj=pi.ravel(),pj.ravel()
        pp = [a for _,a in positive]; nn=[a for _,a in negative]
        # expand residue pairs to charged atom pairs once
        a,b,k = atom_pairs(None,ii,jj,(pp,nn)) if False else (None,None,None)
        aL,bL,kL=[],[],[]
        for z,(i,j) in enumerate(zip(ii,jj)):
            aL.append(np.repeat(pp[i],len(nn[j])))
            bL.append(np.tile(nn[j],len(pp[i])))
            kL.append(np.full(len(pp[i])*len(nn[j]),z,dtype=np.int32))
        a=np.concatenate(aL); b=np.concatenate(bL); k=np.concatenate(kL)
        cur = reduced_dist(pos[t],box[t],a,b,k,len(ii))
        sel=np.flatnonzero((cur>4.0)&(cur<=10.0)&
                           (sep[[positive[i][0] for i in ii],[negative[j][0] for j in jj]]>=2))
        if len(sel):
            # reuse unfiltered full distances and subset, avoiding changed candidate identities
            hist0=np.stack([reduced_dist(pos[f],box[f],a,b,k,len(ii))[sel] for f in range(11)])
            ri=np.array([positive[ii[z]][0] for z in sel])
            rj=np.array([negative[jj[z]][0] for z in sel])
            x=np.stack([hist0[-1],ca_d[ri,rj],np.log1p(sep[ri,rj]),
                        (np.array(names,dtype=object)[ri]=="ARG"),
                        (np.array(names,dtype=object)[rj]=="GLU")],axis=1).astype(np.float32)
            y=np.column_stack([(reduced_dist(pos[t+10*h],box[t+10*h],a,b,k,len(ii))[sel]<=4.0)
                               for h in HORIZONS]).astype(np.uint8)
            output["salt"]=(x,features_from_history(hist0,4.0),y)

    # formation of heavy-atom residue contacts (minimum inter-atomic distance <=4.5 A)
    ii,jj=np.where((ca_d<=12.0)&(sep>=2)&(np.arange(n)[:,None]<np.arange(n)[None,:]))
    if len(ii):
        heavy=[]
        for m in maps:
            aa=np.asarray([v for key,v in m.items() if not key.startswith("H") and not key[0].isdigit()],dtype=int)
            heavy.append(aa)
        a,b,k=atom_pairs(maps,ii,jj,heavy)
        cur=reduced_dist(pos[t],box[t],a,b,k,len(ii))
        sel=np.flatnonzero(cur>4.5)
        if len(sel):
            hist0=np.stack([reduced_dist(pos[f],box[f],a,b,k,len(ii))[sel] for f in range(11)])
            x=np.stack([hist0[-1],ca_d[ii[sel],jj[sel]],np.log1p(sep[ii[sel],jj[sel]]),
                        np.array([len(heavy[i]) for i in ii[sel]]),
                        np.array([len(heavy[j]) for j in jj[sel]])],axis=1).astype(np.float32)
            y=np.column_stack([(reduced_dist(pos[t+10*h],box[t+10*h],a,b,k,len(ii))[sel]<=4.5)
                               for h in HORIZONS]).astype(np.uint8)
            output["contact"]=(x,features_from_history(hist0,4.5),y)
    print("built",tid,"dt_ps",dt,{k:(len(v[0]),int(v[2].sum())) for k,v in output.items()},flush=True)
    return output

def predict(trainx, trainy, testx):
    if np.unique(trainy).size<2: return np.full(len(testx),float(np.mean(trainy)))
    mod=HistGradientBoostingClassifier(max_iter=120,learning_rate=.075,max_leaf_nodes=31,
                                       min_samples_leaf=15,l2_regularization=.02,random_state=42)
    mod.fit(trainx,trainy)
    return mod.predict_proba(testx)[:,1]

def metrics(y,p):
    if len(y)==0: return {"n":0}
    p=np.clip(p,1e-8,1-1e-8)
    positives=int(y.sum())
    order=np.argsort(-p,kind="stable")
    k80=None
    if positives:
        k80=int(np.flatnonzero(np.cumsum(y[order])>=int(np.ceil(.8*positives)))[0]+1)
    return {"n":len(y),"positives":positives,"prevalence":float(y.mean()),
            "auprc":float(average_precision_score(y,p)) if 0<positives<len(y) else None,
            "auc":float(roc_auc_score(y,p)) if 0<positives<len(y) else None,
            "brier":float(brier_score_loss(y,p)),
            "logloss":float(log_loss(y,p,labels=[0,1])),
            "n80":k80}

def main():
    records={}
    for protein in PROTEINS:
        records[protein]=[build(f"atlas-{protein}-analysis-R{r}") for r in (1,2,3)]
    result={"experiment":"fixed_0to1ns_real_observed_history",
            "reference_only":True,
            "not_current_best":True,
            "source":"ATLAS analysis MiniTopol A, 100ps per frame",
            "input_frames":"0 to 10 inclusive (0 to 1 ns) for every horizon",
            "prediction_origin_ns":1,
            "target_absolute_ns":[1+h for h in HORIZONS],
            "horizons_ns":HORIZONS,"phenomena":PHEN,
            "train_proteins":TRAIN,"test_proteins":TEST,
            "models":"HistGradientBoostingClassifier per phenomenon and horizon, trained separately, same candidates for both input conditions",
            "results":{}}
    for ph in PHEN:
        result["results"][ph]={}
        for hi,h in enumerate(HORIZONS):
            tr=[(r[ph][0],r[ph][1],r[ph][2][:,hi])
                for prot in TRAIN for r in records[prot] if ph in r]
            te=[(r[ph][0],r[ph][1],r[ph][2][:,hi])
                for prot in TEST for r in records[prot] if ph in r]
            if not tr or not te: raise RuntimeError(f"missing phenomenon {ph}")
            xtr=np.concatenate([z[0] for z in tr]); wtr=np.concatenate([z[1] for z in tr])
            ytr=np.concatenate([z[2] for z in tr])
            xt=np.concatenate([z[0] for z in te]); wt=np.concatenate([z[1] for z in te])
            yt=np.concatenate([z[2] for z in te])
            p0=predict(xtr,ytr,xt)
            p1=predict(np.concatenate([xtr,wtr],axis=1),ytr,np.concatenate([xt,wt],axis=1))
            result["results"][ph][str(h)]={"train_n":len(ytr),"test_n":len(yt),
                 "structure_only":metrics(yt,p0),"structure_plus_real_0to1ns":metrics(yt,p1)}
            m0=result["results"][ph][str(h)]["structure_only"]
            m1=result["results"][ph][str(h)]["structure_plus_real_0to1ns"]
            print(ph,h,"AUPRC",m0["auprc"],m1["auprc"],
                  "AUC",m0["auc"],m1["auc"],"Brier",m0["brier"],m1["brier"],flush=True)
            (OUT/"report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False))
    rows=["# Fixed 0-1 ns observed history experiment", "",
          "Reference models trained in this run; NOT the unavailable local T1I2006/current best.",
          "Prediction origin is absolute t=1ns; targets 2/6/11/31/51/91ns.",
          "Both arms use identical training proteins, candidate pairs and labels.",
          "",
          "| Phenomenon | Horizon ns | AUPRC static | AUPRC 0-1ns | AUC static | AUC 0-1ns | Brier static | Brier 0-1ns |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ph in PHEN:
        for h in HORIZONS:
            row=result["results"][ph][str(h)]
            a,b=row["structure_only"],row["structure_plus_real_0to1ns"]
            def fmt(v):return "-" if v is None else f"{v:.5f}"
            rows.append(f"| {ph} | {h} | {fmt(a['auprc'])} | {fmt(b['auprc'])} | {fmt(a['auc'])} | {fmt(b['auc'])} | {fmt(a['brier'])} | {fmt(b['brier'])} |")
    (OUT/"report.md").write_text("\n".join(rows)+"\n")
    print("completed all 18 phenomenon-horizon cases",flush=True)

if __name__=="__main__":
    main()
