"""T1_01: experimental next-generation full-option ROD for MolCasta research.

Uncommitted ROD mathematics is NOT settled by this experimental architecture.

End-to-end prediction path (all executable):
  complete unordered protein-heavy-atom pairs -> task-dependent chemistry
  -> learned time/task-conditioned first-stage screening without distance cutoff
  -> enriched current-structure options -> competitive atom-linked relational
     updates -> predicted event probabilities.

T1_01 weighs all 3 tasks and 5 horizons jointly, no coordinate rollout.
R8 frozen trained gate is reused to isolate downstream improvement and guarantee
identical screened options when comparing frozen R8 T3 and T1_01. Gate learning
remains implemented in original rod_full_options_relation_loops.py; new gating
is NOT claimed. HB formation / salt bridge / contact labels are distance proxies.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from catboost import CatBoostClassifier

ROOT=Path(__file__).resolve().parents[1]
PKG=ROOT/"GPT遊び場"/"ATLAS-実軌道-2026-11-19"
sys.path.insert(0,str(PKG))
import rod_full_options_relation_loops as r8
# Original R8 checkpoint loader is embedded to avoid branch-only dependencies.
def load_r8(path,kind):
    state=torch.load(path,map_location="cpu",weights_only=True)
    mu=state["feature_mean"].numpy()
    sigma=state["feature_std"].numpy()
    if kind=="gate":
        model=r8.Gate(len(mu))
    elif kind=="T3":
        assert state["steps"]==3 and state["hidden"]==96
        assert state["mode"]=="baseline"
        model=r8.OptionsNetwork(len(mu),3,hidden=96,mode="baseline")
    else:
        raise ValueError(kind)
    model.load_state_dict(state["state"],strict=True)
    model.eval()
    return model,mu,sigma


TRAIN=r8.TRAIN
VALID=("2qt4_A",)
TEST=("1mix_A",)
TASKS=r8.TASKS
LAGS=r8.LAGS
TOPK={"hb":2400,"salt":512,"contact":9000}
HYBRID_FRACTION=.2
SEED=20261120
torch.set_num_threads(2)


def file_sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as stream:
        for b in iter(lambda:stream.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def periodic_vector(v,box):
    box=np.asarray(box,dtype=np.float64)
    if not np.isfinite(box).all() or abs(np.linalg.det(box))<1e-9:
        return v
    if np.allclose(box,np.diag(np.diag(box)),atol=1e-5):
        diagonal=np.diag(box)
        return v-diagonal*np.rint(v/diagonal)
    inv=np.linalg.inv(box)
    f=v@inv
    return (f-np.rint(f))@box


def norm(x):
    return np.linalg.norm(x,axis=1).clip(1e-7)


def cosine(x,y):
    return np.clip(np.sum(x*y,axis=1)/(norm(x)*norm(y)),-1,1)


def screen_snapshot(s,task_id,lag,gate,gm,gs,cap,proximity_fraction=.2,
                    chunk=20000):
    """Complete candidate scoring, current frame only. No future positions read.

    Exact same physical mask as original R8; no 6/10/12Å distance cutoff.
    Candidate limit is a measured top-K option budget, not a prior search limit.
    """
    task=TASKS[task_id]
    ids=s.physics_ids[task]
    threshold=r8.THRESHOLDS[task_id]
    all_n=len(s.i)
    retain_i=np.empty(0,np.int64)
    retain_s=np.empty(0,np.float32)
    near_i=np.empty(0,np.int64)
    near_d=np.empty(0,np.float32)
    phys_count=0
    gate.eval()
    with torch.no_grad():
        for begin in range(0,len(ids),chunk):
            rows=ids[begin:begin+chunk]
            f=r8.features(s,rows,task_id,lag)
            keep=f[:,0]>threshold
            if not keep.any():continue
            rows=rows[keep];f=f[keep]
            phys_count+=len(rows)
            scores=torch.sigmoid(gate(torch.from_numpy(
                np.clip((f-gm)/gs,-12,12)))).numpy().astype(np.float32)
            distance=f[:,0]
            if proximity_fraction:
                count=min(cap,len(rows))
                nearest=np.argpartition(distance,count-1)[:count]
                nd=np.concatenate((near_d,distance[nearest]))
                ni=np.concatenate((near_i,rows[nearest]))
                take=np.argsort(nd,kind="stable")[:cap]
                near_d,near_i=nd[take],ni[take]
            count=min(cap,len(rows))
            highest=np.argpartition(scores,-count)[-count:]
            all_scores=np.concatenate((retain_s,scores[highest]))
            all_idx=np.concatenate((retain_i,rows[highest]))
            if len(all_scores)>cap:
                pick=np.argpartition(all_scores,-cap)[-cap:]
                all_scores,all_idx=all_scores[pick],all_idx[pick]
            retain_s,retain_i=all_scores,all_idx
    if not len(retain_i):
        return None,{"full_all_atom_pairs":int(all_n),
                     "physical_after_chemistry":int(len(ids)),
                     "initially_unformed_physical":int(phys_count),
                     "nn_retained_options":0}
    reserve=min(int(round(cap*proximity_fraction)),len(near_i))
    reserved=near_i[:reserve]
    mask=~np.isin(retain_i,reserved)
    remain=retain_i[mask]
    rscore=retain_s[mask]
    n_remaining=max(0,cap-len(reserved))
    if len(remain)>n_remaining:
        take=np.argpartition(rscore,-n_remaining)[-n_remaining:]
        remain=remain[take]
    selected=np.sort(np.concatenate((reserved,remain)))
    f=r8.features(s,selected,task_id,lag)
    with torch.no_grad():
        probabilities=torch.sigmoid(gate(torch.from_numpy(
            np.clip((f-gm)/gs,-12,12)))).numpy().astype(np.float32)
    original_features=np.column_stack((f,probabilities)).astype(np.float32)
    graph=r8.Options(
        original_features,np.zeros(len(selected),np.float32),
        s.i[selected],s.j[selected],s.n,s.name,s.t,lag,task)
    counts={"full_all_atom_pairs":int(all_n),
            "physical_after_chemistry":int(len(ids)),
            "initially_unformed_physical":int(phys_count),
            "nn_retained_options":int(len(selected))}
    return graph,counts


def labels_and_audit(s,g,task_id,lag,counts,chunk=30000):
    """Labels are attached only in evaluation/training, never during screening."""
    threshold=r8.THRESHOLDS[task_id]
    ids=s.physics_ids[TASKS[task_id]]
    if lag not in s.future:return None
    future=s.future[lag]
    fbox=s.future_boxes[lag]
    full_positive=0
    for start in range(0,len(ids),chunk):
        rows=ids[start:start+chunk]
        current=r8.mic_dist(s.pos,s.box,s.i[rows],s.j[rows])
        rows=rows[current>threshold]
        if len(rows):
            future_dist=r8.mic_dist(future,fbox,s.i[rows],s.j[rows])
            full_positive+=int(np.count_nonzero(future_dist<=threshold))
    y=(r8.mic_dist(future,fbox,g.i,g.j)<=threshold).astype(np.float32)
    assert int(y.sum())<=full_positive
    audit=dict(counts,formation_events_in_physical_space=int(full_positive),
               formation_events_retained=int(y.sum()),
               learned_screen_recall=(float(y.sum()/full_positive) if full_positive else None))
    return replace(g,y=y),audit


def enrich(s,g):
    """Current-origin structural descriptors plus competition on the selected graph.

    The input is rotation/translation invariant. These 18 additional fields are
    not available in the old R8 independent options head.
    """
    i=g.i.astype(np.int64);j=g.j.astype(np.int64)
    p=s.pos.astype(np.float64,copy=False)
    sep=periodic_vector(p[j]-p[i],s.box)
    vi=periodic_vector(p[i]-p[s.atom_ca[i]],s.box)
    vj=periodic_vector(p[j]-p[s.atom_ca[j]],s.box)
    ca_sep=periodic_vector(p[s.atom_ca[j]]-p[s.atom_ca[i]],s.box)
    cos_i=cosine(vi,sep)
    cos_j=cosine(vj,-sep)
    cos_pair=cosine(vi,vj)
    # Invariant to swapping the two endpoints.
    orientation=np.column_stack((
        norm(vi)+norm(vj),np.abs(norm(vi)-norm(vj)),
        cos_i+cos_j,np.abs(cos_i-cos_j),cos_pair,
        cosine(sep,ca_sep),norm(ca_sep),
    ))
    gate_prob=np.clip(g.x[:,-1],1e-6,1)
    n=s.n
    degree=np.bincount(np.concatenate((i,j)),minlength=n).astype(np.float32)
    mass=np.bincount(np.concatenate((i,j)),
                    weights=np.tile(gate_prob,2),minlength=n).astype(np.float32)
    max_score=np.zeros(n,dtype=np.float32)
    np.maximum.at(max_score,i,gate_prob)
    np.maximum.at(max_score,j,gate_prob)
    competitor_i=np.maximum(degree[i]-1,0)
    competitor_j=np.maximum(degree[j]-1,0)
    total_mass_i=np.maximum(mass[i]-gate_prob,0)
    total_mass_j=np.maximum(mass[j]-gate_prob,0)
    rivalry=np.column_stack((
        np.log1p(competitor_i+competitor_j),
        np.log1p(np.abs(competitor_i-competitor_j)),
        np.log1p(total_mass_i+total_mass_j),
        np.log1p(np.abs(total_mass_i-total_mass_j)),
        0.5*(max_score[i]+max_score[j]),
        np.abs(max_score[i]-max_score[j]),
    ))
    near=np.column_stack((
        (g.x[:,0]<=6).astype(np.float32),
        np.log1p(np.maximum(g.x[:,0]-6,0)),
        np.log1p(np.maximum(g.x[:,0]-12,0)),
        np.log1p(np.minimum(np.abs(s.atom_res[i]-s.atom_res[j]),300)),
        np.ones(len(i),np.float32),
    ))
    extras=np.column_stack((orientation,rivalry,near)).astype(np.float32)
    assert extras.shape==(len(i),18)
    enriched=np.concatenate((g.x,extras),axis=1).astype(np.float32)
    assert np.isfinite(enriched).all()
    return replace(g,x=enriched)


class T1_01(nn.Module):
    """Task/time-conditioned relation-network with cautious residual refinement.

    Updates are symmetric in atom pair endpoints; all calculations only use
    the selected options and their shared atoms. An update gate prevents
    replacement of reliable independent logits by unstable relation messages.
    """
    def __init__(self,n_features,hidden=96,steps=3,dropout=0.,relation="symmetric"):
        super().__init__()
        if relation not in ("symmetric","shared"):
            raise ValueError(relation)
        self.steps=int(steps)
        self.hidden=int(hidden)
        self.relation=relation
        self.encoder=nn.Sequential(
            nn.Linear(n_features,hidden),nn.LayerNorm(hidden),nn.SiLU(),
            nn.Linear(hidden,hidden),nn.SiLU())
        self.initial=nn.Linear(hidden,1)
        fields=hidden*3+4 if relation=="symmetric" else hidden*2+2
        self.updates=nn.ModuleList(
            nn.Sequential(nn.Linear(fields,hidden),nn.SiLU(),
                          nn.Dropout(dropout),nn.Linear(hidden,hidden))
            for _ in range(self.steps))
        self.update_gates=nn.ModuleList(nn.Linear(fields,hidden) for _ in range(self.steps))
        self.logit_heads=nn.ModuleList(nn.Linear(hidden,1) for _ in range(self.steps))
        self.logit_gates=nn.ModuleList(nn.Linear(hidden,1) for _ in range(self.steps))
        for m in self.logit_gates:
            nn.init.constant_(m.bias,-2.0)
    def forward(self,x,ends,n_atoms):
        h=self.encoder(x)
        logits=self.initial(h).squeeze(-1)
        a,b=ends[:,0],ends[:,1]
        ones=torch.ones((len(h),1),dtype=h.dtype,device=h.device)
        for block,gate,head,logit_gate in zip(
                self.updates,self.update_gates,self.logit_heads,self.logit_gates):
            weights=torch.sigmoid(logits).unsqueeze(1)
            context_sum=h.new_zeros((n_atoms,h.shape[1]))
            mass=h.new_zeros((n_atoms,1))
            count=h.new_zeros((n_atoms,1))
            context_sum.index_add_(0,a,h*weights)
            context_sum.index_add_(0,b,h*weights)
            mass.index_add_(0,a,weights)
            mass.index_add_(0,b,weights)
            count.index_add_(0,a,ones)
            count.index_add_(0,b,ones)
            if self.relation=="symmetric":
                ml=(mass[a]-weights).clamp_min(0)
                mr=(mass[b]-weights).clamp_min(0)
                sl=(context_sum[a]-h*weights)/ml.clamp_min(1e-4)
                sr=(context_sum[b]-h*weights)/mr.clamp_min(1e-4)
                cl=(count[a]-1).clamp_min(0)
                cr=(count[b]-1).clamp_min(0)
                context=torch.cat((
                    h,(sl+sr)*.5,torch.abs(sl-sr),
                    torch.log1p(ml+mr),torch.log1p(torch.abs(ml-mr)),
                    torch.log1p(cl+cr),torch.log1p(torch.abs(cl-cr))
                ),dim=1)
            else:
                m=(mass[a]+mass[b]-2*weights).clamp_min(0)
                c=(count[a]+count[b]-2).clamp_min(0)
                avg=(context_sum[a]+context_sum[b]-2*h*weights)/m.clamp_min(1e-4)
                context=torch.cat((h,avg,torch.log1p(m),torch.log1p(c)),dim=1)
            dh=torch.tanh(block(context))
            h=h+.35*torch.sigmoid(gate(context))*dh
            logits=logits+.5*torch.sigmoid(logit_gate(h)).squeeze(-1)*head(h).squeeze(-1)
        return logits


def running_norm(graphs):
    count=0
    total=None;sq=None
    for g in graphs:
        x=g.x.astype(np.float64)
        if total is None:
            total=x.sum(axis=0);sq=np.square(x).sum(axis=0)
        else:
            total+=x.sum(axis=0);sq+=np.square(x).sum(axis=0)
        count+=len(x)
    mean=(total/count).astype(np.float32)
    std=np.sqrt(np.maximum(sq/count-np.square(total/count),1e-8)).astype(np.float32)
    return mean,np.where(std<1e-5,1.,std)


def train_nn(graphs,mean,std,hidden,steps,epochs,relation,seed):
    torch.manual_seed(seed)
    model=T1_01(len(mean),hidden,steps,dropout=.04,relation=relation)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00085,weight_decay=.0002)
    history=[]
    for epoch in range(epochs):
        model.train()
        accum=0.;n=0
        for x,y,ends,n_atoms in r8.batch_iter(
                graphs,mean,std,max_rows=10000,shuffle=True,seed=seed+epoch):
            out=model(x,ends,n_atoms)
            loss=F.binary_cross_entropy_with_logits(out,y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch+1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),3.)
            optimizer.step()
            accum+=float(loss.item())*len(y)
            n+=len(y)
        history.append(float(accum/n))
        print("T1_01_EPOCH",relation,steps,epoch+1,round(history[-1],7),flush=True)
    return model,history


def infer(model,graphs,mean,std):
    model.eval()
    y=[];p=[]
    with torch.no_grad():
        for x,yy,ends,n_atoms in r8.batch_iter(graphs,mean,std,max_rows=10000):
            logits=model(x,ends,n_atoms)
            y.append(yy.numpy())
            p.append(torch.sigmoid(logits).numpy())
    return np.concatenate(y),np.concatenate(p)


def conditions(graphs):
    groups={}
    for g in graphs:
        groups.setdefault((g.task,g.lag),[]).append(g)
    return groups


def compare_scores(original,enhanced,model,mean,std,original_t3,mu,sd,cat):
    prediction={}
    grouped_old=conditions(original);grouped_new=conditions(enhanced)
    assert grouped_old.keys()==grouped_new.keys()
    for task_lag in sorted(grouped_new):
        a=grouped_old[task_lag]
        b=grouped_new[task_lag]
        assert len(a)==len(b)
        assert all(np.array_equal(x.y,y.y) and np.array_equal(x.i,y.i)
                   and np.array_equal(x.j,y.j) for x,y in zip(a,b))
        y,p=infer(model,b,mean,std)
        y_r8,p_r8=r8.predict_options(original_t3,a,mu,sd)
        assert np.array_equal(y,y_r8)
        cat_x=np.concatenate([g.x for g in a])
        p_cat=cat.predict_proba(cat_x)[:,1]
        prediction[f"{task_lag[0]}_{task_lag[1]/10:g}ns"]={
            "T1_01":r8.evaluate(y,p),
            "R8_T3_same_selected_candidates":r8.evaluate(y,p_r8),
            "R8_CatBoost_same_selected_candidates":r8.evaluate(y,p_cat),
        }
    return prediction


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--r8-gate",type=Path,required=True)
    ap.add_argument("--r8-t3",type=Path,required=True)
    ap.add_argument("--r8-cat",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--epochs",type=int,default=12)
    ap.add_argument("--hidden",type=int,default=96)
    args=ap.parse_args()
    assert 1<=args.epochs<=200 and args.hidden>=32
    output=args.out;output.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    r8.USE_CONTEXT=True
    gate,gm,gs=load_r8(args.r8_gate,"gate")
    original,mu,sd=load_r8(args.r8_t3,"T3")
    old_cat=CatBoostClassifier()
    old_cat.load_model(str(args.r8_cat))
    gate.eval();original.eval()
    results={
        "model_name":"T1_01",
        "status":"running",
        "source":"ATLAS analysis protein heavy atoms, MiniTopol A",
        "tasks":list(TASKS),
        "horizons_ns":[lag/10 for lag in LAGS],
        "train_proteins":list(TRAIN),"validation_proteins":list(VALID),
        "test_proteins":list(TEST),
        "design_provenance":{
            "all_pairs":"unrestricted n*(n-1)//2 unordered heavy-atom pair expansion at each origin",
            "physical_mask":"HB donor-acceptor, salt opposite-charge, contact inter-residue; same R8 physical masks",
            "screen":"original frozen R8 gate weights; score every chemical candidate without initial distance cutoff",
            "gate_checkpoint_sha256":file_sha(args.r8_gate),
            "comparison_R8_T3_sha256":file_sha(args.r8_t3),
            "topK":TOPK,"hybrid_proximity_fraction":HYBRID_FRACTION,
            "structural_features":"R8 original task/time-conditioned 36 columns + 18 new geometry and competition columns",
            "relation":"residual gated atom-shared option communication with symmetric endpoint invariance",
            "train_source":"original R8 four proteins; no protein overlap with 2qt4_A or 1mix_A",
            "target_label":"distance-based proxy at t+lag; future frames used for labels only",
            "not_final_ROD_math":True,
        },
        "variants":[],"full_screen_audit":{},"best":None,
        "caveats":[
            "This is one full-path experimental T1_01, not a user-approved final mathematical ROD definition.",
            "Current protein-heavy-atom ATLAS analysis data exclude solvent/hydrogen atoms.",
            "The stage-1 R8 gate remains frozen; only the new stage-2 T1_01 is trained.",
            "Evaluation AUC is conditional on the gate-retained candidate space. Gate recall is reported separately.",
            "No coordinate rollout or future positions are used in model features.",
            "1mix_A and 2qt4_A have appeared in prior method-development experiments.",
            "HB and salt-bridge labels are distance proxies without angle/solvent chemistry.",
        ],
    }
    def save():
        results["elapsed_seconds"]=round(time.monotonic()-start,2)
        (output/"T1_01_report.json").write_text(
            json.dumps(results,ensure_ascii=False,indent=2)+"\n")
    save()

    all_orig={};all_enh={}
    for protein in (*TRAIN,*VALID,*TEST):
        orig=[];enh=[];aud={}
        for replica in (1,2,3):
            snapshots=r8.make_snapshots(protein,replica)
            for s in snapshots:
                for task_id,task in enumerate(TASKS):
                    for lag in LAGS:
                        if lag not in s.future:continue
                        g,count=screen_snapshot(s,task_id,lag,gate,gm,gs,TOPK[task])
                        if g is None:continue
                        labeled,m=labels_and_audit(s,g,task_id,lag,count)
                        aud[f"R{replica}_t{s.t}_{task}_{lag/10:g}ns"]=m
                        orig.append(labeled)
                        enh.append(enrich(s,labeled))
            del snapshots
        all_orig[protein]=orig;all_enh[protein]=enh
        results["full_screen_audit"][protein]=aud
        print("T1_01_FULL_OPTIONS",protein,len(orig),sum(len(g.y) for g in orig),flush=True)
        save()

    training=[g for p in TRAIN for g in all_enh[p]]
    mean,std=running_norm(training)
    results["train_graphs"]=len(training)
    results["train_postscreen_options"]=int(sum(len(g.y) for g in training))
    results["feature_dimension"]=len(mean)
    assert len(mean)==len(training[0].x[0]) and len(mean)>45
    del training
    save()

    variants=[
        dict(label="T1_01_A_shared",steps=3,relation="shared",epochs=args.epochs),
        dict(label="T1_01_B_symmetric",steps=3,relation="symmetric",epochs=args.epochs),
        dict(label="T1_01_C_deep",steps=5,relation="symmetric",epochs=args.epochs),
    ]
    # Each variant is trained on exactly the same gate-selected labelled options.
    # Only the 2qt4_A validation conditions rank architectures.
    best_validation=-float("inf")
    for index,cfg in enumerate(variants):
        training=[g for p in TRAIN for g in all_enh[p]]
        model,losses=train_nn(training,mean,std,args.hidden,cfg["steps"],
                              cfg["epochs"],cfg["relation"],SEED+index)
        del training
        valid_result=compare_scores(all_orig[VALID[0]],all_enh[VALID[0]],
            model,mean,std,original,mu,sd,old_cat)
        test_result=compare_scores(all_orig[TEST[0]],all_enh[TEST[0]],
            model,mean,std,original,mu,sd,old_cat)
        valid_auc=np.array([row["T1_01"]["auc"] for row in valid_result.values() if row["T1_01"]["auc"] is not None])
        assert len(valid_auc)>0
        score=float(valid_auc.mean())
        path=output/f"{cfg['label']}.pt"
        torch.save({
            "architecture":"T1_01", "state":model.state_dict(),
            "input_feature_mean":torch.from_numpy(mean.copy()),
            "input_feature_std":torch.from_numpy(std.copy()),
            "hidden":args.hidden,"steps":cfg["steps"],"relation":cfg["relation"],
            "tasks":TASKS,"lags":LAGS,"epochs":cfg["epochs"],
            "seed":SEED+index,"train_proteins":TRAIN
        },path)
        loaded=torch.load(path,map_location="cpu",weights_only=True)
        fresh=T1_01(len(mean),args.hidden,cfg["steps"],dropout=.04,relation=cfg["relation"])
        fresh.load_state_dict(loaded["state"])
        assert all(torch.equal(fresh.state_dict()[key],value)
                   for key,value in model.state_dict().items())
        meta={"name":cfg["label"],"steps":cfg["steps"],"relation":cfg["relation"],
            "training_losses":losses,"valid_macro_auc":score,
            "validation":valid_result,"test":test_result,
            "parameters":int(sum(x.numel() for x in model.parameters())),
            "checkpoint":path.name,"sha256":file_sha(path),"reload_verified":True}
        results["variants"].append(meta)
        if score>best_validation:
            best_validation=score
            results["best"]=cfg["label"]
        print("T1_VARIANT_DONE",cfg["label"],"validation_macro_AUC",score,flush=True)
        save()
        del model

    results["status"]="completed"
    save()
    best=next(v for v in results["variants"] if v["name"]==results["best"])
    table=["# T1_01: full-option next-generation ROD experiment","",
        "Original frozen R8 gate and R8 T3/CatBoost compare on the *same* candidate graphs.",
        "Model selection uses only the 2qt4_A validation protein. 1mix_A is development test.",
        "","| Variant | Validation macro AUC | Test macro AUC | Parameters |",
        "|---|---:|---:|---:|"]
    for variant in results["variants"]:
        a=np.mean([r["T1_01"]["auc"] for r in variant["test"].values()
                   if r["T1_01"]["auc"] is not None])
        table.append(f"| {variant['name']} | {variant['valid_macro_auc']:.6f} | {a:.6f} | {variant['parameters']:,} |")
    table+=["",f"Selected model: **{best['name']}**.","",
            "| Phenomenon and time | T1_01 test AUC | Original R8 T3 AUC | CatBoost AUC |",
            "|---|---:|---:|---:|"]
    for key,pred in sorted(best["test"].items()):
        table.append(f"| {key} | {pred['T1_01']['auc']:.6f} | {pred['R8_T3_same_selected_candidates']['auc']:.6f} | {pred['R8_CatBoost_same_selected_candidates']['auc']:.6f} |")
    table+=["","**Important:** metrics above are conditional on retained candidates; candidate recovery is included in JSON.","",
            "This experimental T1_01 does not decide the final ROD mathematics or production architecture."]
    (output/"T1_01_report.md").write_text("\n".join(table)+"\n")
    print("T1_01_COMPLETE",results["best"],"validation_auc",best_validation,flush=True)


if __name__=="__main__":
    main()
