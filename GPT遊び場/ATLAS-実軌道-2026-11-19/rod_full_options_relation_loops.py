"""Research variants R5-R8 of the real ATLAS all-option ROD experiment.

R5: residual probability-logit corrections, same context/horizon/candidate selection as R4.
R6: endpoint-symmetric alternatives aggregation and residual corrections.
R7: five residual refinement iterations to test iteration depth.
R8: more candidate capacity and lower proximity quota (different evaluated population).
All are experimental proposals, not changes to MolCasta's accepted ROD specification.
"""
"""Improvement experiment of full-space ROD: complete heavy-atom pair expansion -> physical
chemistry mask -> learned screening -> three-step relational option updates.

This is a complete executable *experimental pipeline* following the ROD
concept, not a claim that the yet-undefined final ROD mathematics is settled.

Per frame enumerates ALL n*(n-1)//2 unordered heavy-atom pairs. No distance
radius truncation. Handles HB (donor/acceptor distance proxy), salt bridges,
and atomic contacts. Inputs only one current frame plus phenomenon and horizon.
Targets exactly future-state formation among presently non-formed pairs.

Each task/time uses one shared learned first-stage gate and a shared second
stage network (conditioned on phenomenon and time). Baseline CatBoost and T0
network see identical learned-screened options as T3; use gate recall and
physical-stage counts to diagnose end-to-end false-negative truncation.
"""
from __future__ import annotations
import argparse, hashlib, json, os, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from catboost import CatBoostClassifier
import atlas_minitopol_models as exp

TASKS=("hb","salt","contact")
THRESHOLDS=(3.5,4.0,4.5)
LAGS=(1,10,100,500,900)
TRAIN=("1bgf_A","1ifg_A","1j8r_A","2b0a_A")
TEST=("1mix_A","2qt4_A")
ORIGINS=(49,79,299,449)
SEED=20261119
USE_CONTEXT=False
torch.set_num_threads(2)


@dataclass
class Snapshot:
    name: str
    replica: int
    t: int
    pos: np.ndarray
    box: np.ndarray
    future: dict
    future_boxes: dict
    atom_res: np.ndarray
    atom_ca: np.ndarray
    donor: np.ndarray
    acceptor: np.ndarray
    poscharge: np.ndarray
    negcharge: np.ndarray
    elements: np.ndarray
    i: np.ndarray
    j: np.ndarray
    physics_ids: dict
    physical_counts: dict
    n: int

@dataclass
class Options:
    x: np.ndarray
    y: np.ndarray
    i: np.ndarray
    j: np.ndarray
    n_atoms: int
    name: str
    t: int
    lag: int
    task: str


def mic_dist(pos, box, i, j):
    if not len(i):
        return np.empty(0,dtype=np.float32)
    return exp.distance(pos[i]-pos[j],box).astype(np.float32)


def make_snapshots(name,replica):
    tid=f"atlas-{name}-analysis-R{replica}"
    blocks=list(exp.REG.blocks(tid,chunk_frames=128))
    positions=np.concatenate([b.positions for b in blocks],axis=0)
    boxes=np.concatenate([b.box for b in blocks],axis=0)
    top=exp.REG.atoms(tid).to_pydict()
    n=len(top["name"])
    res_indices=np.asarray(top["residue_index"],dtype=np.int32)
    unique,atom_res=np.unique(res_indices,return_inverse=True)
    res_name=np.asarray(top["residue_name"],dtype=str)
    atom_name=np.asarray(top["name"],dtype=str)
    nres=len(unique)
    ca=np.full(nres,-1,np.int32)
    for a in range(n):
        if atom_name[a]=="CA":
            ca[atom_res[a]]=a
    fallback=np.zeros(nres,np.int32)
    for a,r in enumerate(atom_res):
        fallback[r]=a
    ca=np.where(ca>=0,ca,fallback)
    atom_ca=ca[atom_res]
    donor=np.zeros(n,bool);acceptor=np.zeros(n,bool)
    _,ds,acs=exp.atom_layout(tid)
    for a,_,_,_ in ds: donor[a]=True
    for a,_,_,_ in acs: acceptor[a]=True
    positive=np.zeros(n,bool);negative=np.zeros(n,bool)
    for a,(rn,an) in enumerate(zip(res_name,atom_name)):
        positive[a]=(rn=="LYS" and an=="NZ") or (rn=="ARG" and an in ("NE","NH1","NH2"))
        negative[a]=(rn=="ASP" and an in ("OD1","OD2")) or (rn=="GLU" and an in ("OE1","OE2"))
    elements=np.zeros(n,np.int8)
    for el,k in (("C",0),("N",1),("O",2),("S",3)):
        elements[np.char.startswith(atom_name,el)]=k
    elements[~(np.char.startswith(atom_name,"C")|
               np.char.startswith(atom_name,"N")|
               np.char.startswith(atom_name,"O")|
               np.char.startswith(atom_name,"S"))]=4
    # Actual complete combinatorial expansion, not an implicit neighbour list.
    ii,jj=np.triu_indices(n,1)
    ii=ii.astype(np.int32);jj=jj.astype(np.int32)
    valid_sep=np.abs(atom_res[ii]-atom_res[jj])>=2
    valid_res=atom_res[ii]!=atom_res[jj]
    physics={
        "hb":np.flatnonzero(valid_res&
            ((donor[ii]&acceptor[jj])|(acceptor[ii]&donor[jj]))),
        "salt":np.flatnonzero(valid_sep&
            ((positive[ii]&negative[jj])|(negative[ii]&positive[jj]))),
        "contact":np.flatnonzero(valid_sep),
    }
    count={task:len(ids) for task,ids in physics.items()}
    snaps=[]
    for t in ORIGINS:
        if t>=len(positions):continue
        future={lag:positions[t+lag].astype(np.float32)
                for lag in LAGS if t+lag<len(positions)}
        future_boxes={lag:np.asarray(boxes[t+lag]) for lag in future}
        snap=Snapshot(name,replica,t,
            positions[t].astype(np.float32),np.asarray(boxes[t]),
            future,future_boxes,atom_res,atom_ca,donor,acceptor,positive,negative,
            elements,ii,jj,physics,count,n)
        if USE_CONTEXT:
            # Rotation and translation-invariant local residue density,
            # minimum-image geometry for periodic/triclinic MD boxes.
            rr=positions[t][ca]
            rc=exp.distance(rr[:,None,:]-rr[None,:,:],boxes[t])
            nonself=~np.eye(len(ca),dtype=bool)
            c8=np.count_nonzero((rc<=8.0)&nonself,axis=1)
            c12=np.count_nonzero((rc<=12.0)&nonself,axis=1)
            snap.density8=c8[atom_res].astype(np.float32)
            snap.density12=c12[atom_res].astype(np.float32)
        snaps.append(snap)
    print("EXPANDED",tid,"atoms",n,"all_pairs",len(ii),
          "chemistry_counts",count,"origins",len(snaps),flush=True)
    return snaps


def features(s, ids, task_id, lag, pos=None):
    i=s.i[ids];j=s.j[ids]
    p=s.pos if pos is None else pos
    dist=mic_dist(p,s.box,i,j)
    ca_d=mic_dist(p,s.box,s.atom_ca[i],s.atom_ca[j])
    sep=np.abs(s.atom_res[i]-s.atom_res[j]).astype(np.float32)
    elems_i=s.elements[i];elems_j=s.elements[j]
    nt=len(ids)
    fields=[
      dist,1/(dist+1),np.log1p(sep),np.minimum(sep,100)/100,
      ca_d,
      s.donor[i].astype(np.float32),s.donor[j].astype(np.float32),
      s.acceptor[i].astype(np.float32),s.acceptor[j].astype(np.float32),
      s.poscharge[i].astype(np.float32),s.poscharge[j].astype(np.float32),
      s.negcharge[i].astype(np.float32),s.negcharge[j].astype(np.float32),
    ]
    for k in range(5):
        fields.append((elems_i==k).astype(np.float32))
    for k in range(5):
        fields.append((elems_j==k).astype(np.float32))
    if USE_CONTEXT:
        dens_i=s.density8[i]
        dens_j=s.density8[j]
        d12_i=s.density12[i]
        d12_j=s.density12[j]
        fields.extend([dens_i,dens_j,d12_i,d12_j,
                       np.abs(dens_i-dens_j),
                       np.minimum(dens_i,dens_j),
                       np.abs(d12_i-d12_j),
                       np.minimum(d12_i,d12_j)])
    fields.append(np.full(nt,np.log1p(lag/10),np.float32))
    for k in range(3):
        fields.append(np.full(nt,float(k==task_id),np.float32))
    return np.column_stack(fields).astype(np.float32)


def sample_gate(s, task_id, lag, rng, per_class=1200):
    task=TASKS[task_id]
    if lag not in s.future:return None
    ids=s.physics_ids[task]
    if not len(ids):return None
    # Neighbour sampling only defines training examples. It is NOT an inference
    # filter: the learned gate scores all physical candidates at evaluation.
    n=s.n
    if not hasattr(s,"near_training_pairs"):
        s.near_training_pairs=cKDTree(s.pos).query_pairs(14.,output_type="ndarray")
    raw_near=s.near_training_pairs
    near=np.empty(0,dtype=np.int64)
    if len(raw_near):
        a=raw_near[:,0].astype(np.int64);b=raw_near[:,1].astype(np.int64)
        flat=a*(2*n-a-1)//2+(b-a-1)
        phys=np.zeros(len(s.i),bool)
        phys[ids]=True
        near=flat[phys[flat]]
    if len(near):
        near=rng.choice(near,min(per_class*2,len(near)),replace=False)
    global_sample=rng.choice(ids,min(per_class,len(ids)),replace=False)
    chosen=np.unique(np.concatenate([near,global_sample]))
    p=features(s,chosen,task_id,lag)
    now=p[:,0]
    eligible=now>THRESHOLDS[task_id]
    chosen=chosen[eligible];p=p[eligible]
    y=(mic_dist(s.future[lag],s.future_boxes[lag],s.i[chosen],s.j[chosen])<=THRESHOLDS[task_id]).astype(np.float32)
    return p,y


class Gate(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,48),nn.SiLU(),nn.Linear(48,32),
                               nn.SiLU(),nn.Linear(32,1))
    def forward(self,x):
        return self.net(x).squeeze(-1)


def norm_fit(X):
    mean=X.mean(axis=0,dtype=np.float64).astype(np.float32)
    std=X.std(axis=0,dtype=np.float64).astype(np.float32)
    std=np.where(std<1e-5,1,std)
    return mean,std


def train_gate(snaps,epochs,seed,pos_weight=1.0):
    rng=np.random.default_rng(seed)
    xs=[];ys=[]
    for s in snaps:
        for task_id in range(3):
            for lag in LAGS:
                r=sample_gate(s,task_id,lag,rng)
                if r is None or not len(r[1]):continue
                xs.append(r[0]);ys.append(r[1])
    X=np.concatenate(xs);y=np.concatenate(ys)
    mean,std=norm_fit(X)
    x=torch.from_numpy(np.clip((X-mean)/std,-12,12))
    target=torch.from_numpy(y)
    del X
    torch.manual_seed(seed)
    model=Gate(x.shape[1])
    optim=torch.optim.AdamW(model.parameters(),lr=0.002,weight_decay=1e-4)
    for e in range(epochs):
        perm=torch.randperm(len(target))
        total=0.
        model.train()
        for chunk in perm.split(16384):
            logits=model(x[chunk])
            loss=F.binary_cross_entropy_with_logits(
                logits,target[chunk],pos_weight=torch.tensor(pos_weight))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total+=float(loss.item())*len(chunk)
        print("GATE_EPOCH",e+1,round(total/len(target),6),flush=True)
    return model,mean,std,{"examples":int(len(y)),"positive_rate":float(y.mean()),
                           "positive_class_weight":float(pos_weight)}


def gate_all(s,task_id,lag,model,mean,std,topk,chunk=20000,hybrid_fraction=0.0):
    task=TASKS[task_id]
    ids=s.physics_ids[task]
    threshold=THRESHOLDS[task_id]
    keep_score=np.empty(0,np.float32)
    keep_idx=np.empty(0,np.int64)
    keep_distance=np.empty(0,np.float32)
    near_idx=np.empty(0,np.int64)
    near_score=np.empty(0,np.float32)
    near_distance=np.empty(0,np.float32)
    phys_unformed=0
    phys_events=0
    all_pairs=len(s.i)
    model.eval()
    # Scores every physically compatible pair, including remote pairs.
    # A fixed distance ceiling is NOT applied.
    with torch.no_grad():
        for piece in np.array_split(ids,max(1,(len(ids)+chunk-1)//chunk)):
            if not len(piece):continue
            feat=features(s,piece,task_id,lag)
            mask=feat[:,0]>threshold
            if not np.any(mask):continue
            piece=piece[mask];feat=feat[mask]
            phys_unformed+=len(piece)
            true_d=mic_dist(s.future[lag],s.future_boxes[lag],s.i[piece],s.j[piece])
            phys_events+=int(np.count_nonzero(true_d<=threshold))
            x=torch.from_numpy(np.clip((feat-mean)/std,-12,12))
            scores=torch.sigmoid(model(x)).numpy()
            current_distance=feat[:,0]
            if hybrid_fraction>0:
                # Maintain an independent nearest-distance reservoir across
                # ALL physics-compatible pairs, not just the gate-selected ones.
                local=np.argsort(current_distance)[:topk]
                combined_i=np.concatenate([near_idx,piece[local]])
                combined_s=np.concatenate([near_score,scores[local]])
                combined_d=np.concatenate([near_distance,current_distance[local]])
                best=np.argsort(combined_d)[:topk]
                near_idx,near_score,near_distance=(combined_i[best],combined_s[best],combined_d[best])
            if len(scores)>topk:
                selected=np.argpartition(scores,-topk)[-topk:]
                scores=scores[selected]
                piece=piece[selected]
            merged_s=np.concatenate([keep_score,scores])
            merged_i=np.concatenate([keep_idx,piece])
            if len(merged_s)>topk:
                take=np.argpartition(merged_s,-topk)[-topk:]
                merged_s=merged_s[take];merged_i=merged_i[take]
            keep_score=merged_s;keep_idx=merged_i
    if not len(keep_idx):return None,{}
    if hybrid_fraction>0:
        reserved=min(len(near_idx),int(round(topk*hybrid_fraction)))
        near_take=near_idx[:reserved]
        keep_mask=~np.isin(keep_idx,near_take)
        other_idx=keep_idx[keep_mask]
        other_score=keep_score[keep_mask]
        n_extra=max(0,topk-reserved)
        if len(other_idx)>n_extra:
            take=np.argpartition(other_score,-n_extra)[-n_extra:]
            other_idx=other_idx[take]
        chosen=np.concatenate([near_take,other_idx])
    else:
        chosen=keep_idx
    chosen=np.sort(chosen)
    feat=features(s,chosen,task_id,lag)
    with torch.no_grad():
        norm=torch.from_numpy(np.clip((feat-mean)/std,-12,12))
        score=torch.sigmoid(model(norm)).numpy()

    y=(mic_dist(s.future[lag],s.future_boxes[lag],s.i[chosen],s.j[chosen])<=threshold).astype(np.float32)
    x=np.column_stack([feat,score]).astype(np.float32)
    graph=Options(x,y,s.i[chosen],s.j[chosen],s.n,s.name,s.t,lag,task)
    metrics={
        "full_all_atom_pairs":int(all_pairs),
        "physical_after_chemistry":int(len(ids)),
        "initially_unformed_physical":int(phys_unformed),
        "formation_events_in_physical_space":int(phys_events),
        "nn_retained_options":int(len(chosen)),
        "formation_events_retained":int(y.sum()),
        "learned_screen_recall":(float(y.sum()/phys_events) if phys_events else None),
        "physical_candidate_rate":float(len(ids)/all_pairs),
    }
    return graph,metrics


def batch_iter(graphs,mean,std,max_rows=12000,shuffle=False,seed=SEED):
    order=np.arange(len(graphs))
    if shuffle:np.random.default_rng(seed).shuffle(order)
    buf=[];rows=0
    def assemble(items):
        xs=[];ys=[];ends=[];offset=0
        for g in items:
            xs.append(np.clip((g.x-mean)/std,-12,12))
            ys.append(g.y)
            ends.append(np.column_stack([g.i+offset,g.j+offset]))
            offset+=g.n_atoms
        return (torch.from_numpy(np.concatenate(xs)),
                torch.from_numpy(np.concatenate(ys)),
                torch.from_numpy(np.concatenate(ends).astype(np.int64)),
                offset)
    for k in order:
        g=graphs[int(k)]
        if buf and rows+len(g.y)>max_rows:
            yield assemble(buf)
            buf=[];rows=0
        buf.append(g);rows+=len(g.y)
    if buf:yield assemble(buf)


class OptionsNetwork(nn.Module):
    """ROD-type message-passing variants; no canonical ROD math is assumed.

    baseline:  previous R4 aggregate of all alternatives per edge
    residual:  same relation, but accumulate logit refinements
    endpoint:  treat competing alternatives around each endpoint separately,
               then use endpoint-symmetric sum and absolute difference
    """
    def __init__(self,d,steps,hidden=48,mode="baseline"):
        super().__init__()
        if mode not in ("baseline","residual","endpoint"):
            raise ValueError("unknown relation mode")
        self.mode=mode
        self.steps=steps
        self.encoder=nn.Sequential(nn.Linear(d,hidden),nn.SiLU(),
                                   nn.Linear(hidden,hidden),nn.SiLU())
        self.initial=nn.Linear(hidden,1)
        context_dim=hidden*3+4 if mode=="endpoint" else hidden*2+2
        self.updates=nn.ModuleList([
            nn.Sequential(nn.Linear(context_dim,hidden),nn.SiLU(),
                          nn.Linear(hidden,hidden)) for _ in range(steps)
        ])
        self.heads=nn.ModuleList([nn.Linear(hidden,1) for _ in range(steps)])

    def forward(self,x,ends,n_atoms):
        h=self.encoder(x)
        logits=self.initial(h).squeeze(1)
        for up,head in zip(self.updates,self.heads):
            p=torch.sigmoid(logits).unsqueeze(1)
            mass=h.new_zeros((n_atoms,1))
            accumulated=h.new_zeros((n_atoms,h.shape[1]))
            count=h.new_zeros((n_atoms,1))
            for side in (0,1):
                idx=ends[:,side]
                mass.index_add_(0,idx,p)
                accumulated.index_add_(0,idx,h*p)
                count.index_add_(0,idx,torch.ones_like(p))
            if self.mode=="endpoint":
                # Each endpoint's alternatives exclude this very edge.
                mass_l=(mass[ends[:,0]]-p).clamp_min(0)
                mass_r=(mass[ends[:,1]]-p).clamp_min(0)
                left=(accumulated[ends[:,0]]-h*p)/mass_l.clamp_min(1e-4)
                right=(accumulated[ends[:,1]]-h*p)/mass_r.clamp_min(1e-4)
                cnt_l=(count[ends[:,0]]-1).clamp_min(0)
                cnt_r=(count[ends[:,1]]-1).clamp_min(0)
                # Invariant under atom i/j exchange, unlike ordered endpoints.
                ctx=torch.cat([
                    h,0.5*(left+right),torch.abs(left-right),
                    torch.log1p(mass_l+mass_r),torch.log1p(torch.abs(mass_l-mass_r)),
                    torch.log1p(cnt_l+cnt_r),torch.log1p(torch.abs(cnt_l-cnt_r)),
                ],dim=1)
            else:
                shared=accumulated[ends[:,0]]+accumulated[ends[:,1]]-2*h*p
                other_mass=(mass[ends[:,0]]+mass[ends[:,1]]-2*p).clamp_min(0)
                other_count=(count[ends[:,0]]+count[ends[:,1]]-2).clamp_min(0)
                ctx=torch.cat([
                    h,shared/other_mass.clamp_min(1e-4),
                    torch.log1p(other_mass),torch.log1p(other_count)],dim=1)
            h=h+0.35*torch.tanh(up(ctx))
            delta=head(h).squeeze(1)
            logits=logits+0.5*delta if self.mode in ("residual","endpoint") else delta
        return logits


def train_options(graphs,steps,epochs,mean,std,hidden=48,mode="baseline"):
    torch.manual_seed(SEED+steps)
    model=OptionsNetwork(len(mean),steps,hidden=hidden,mode=mode)
    optim=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=2e-4)
    for e in range(epochs):
        total=0;count=0
        model.train()
        for x,y,ends,n in batch_iter(graphs,mean,std,shuffle=True,seed=SEED+e):
            loss=F.binary_cross_entropy_with_logits(model(x,ends,n),y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)
            optim.step()
            total+=float(loss)*len(y);count+=len(y)
        print("OPTION_EPOCH",steps,e+1,round(total/count,6),flush=True)
    return model


def predict_options(model,graphs,mean,std):
    out=[];ys=[]
    model.eval()
    with torch.no_grad():
        for x,y,ends,n in batch_iter(graphs,mean,std):
            out.append(torch.sigmoid(model(x,ends,n)).numpy())
            ys.append(y.numpy())
    return np.concatenate(ys),np.concatenate(out)


def evaluate(y,p):
    # Match prior experiment's metrics. Explicit one-class handling.
    from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
    y=np.asarray(y,np.float64)
    p=np.clip(np.asarray(p,np.float64),1e-8,1-1e-8)
    if len(np.unique(y))<2:
        auc=None
    else:
        auc=float(roc_auc_score(y,p))
    ece=0.
    for b in range(15):
        pick=np.minimum((p*15).astype(int),14)==b
        if pick.any():
            ece+=float(pick.mean())*abs(float(y[pick].mean()-p[pick].mean()))
    return {"auc":auc,"auprc":float(average_precision_score(y,p)),
            "brier":float(brier_score_loss(y,p)),
            "logloss":float(log_loss(y,p,labels=[0,1])),
            "ece":ece,"n":int(len(y)),"positive_rate":float(y.mean())}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--trial",default="context")
    ap.add_argument("--context",action="store_true")
    ap.add_argument("--hidden",type=int,default=48)
    ap.add_argument("--relation-mode",choices=("baseline","residual","endpoint"),default="baseline")
    ap.add_argument("--relation-steps",type=int,default=3)
    ap.add_argument("--gate-pos-weight",type=float,default=1.0)
    ap.add_argument("--hybrid-fraction",type=float,default=0.0)
    ap.add_argument("--gate-epochs",type=int,default=5)
    ap.add_argument("--model-epochs",type=int,default=10)
    ap.add_argument("--top-hb",type=int,default=1200)
    ap.add_argument("--top-salt",type=int,default=512)
    ap.add_argument("--top-contact",type=int,default=3500)
    ap.add_argument("--out",default="output")
    args=ap.parse_args()
    global USE_CONTEXT
    USE_CONTEXT=bool(args.context)
    assert args.hidden>=16 and 0<=args.relation_steps<=8
    assert args.gate_pos_weight>0 and 0<=args.hybrid_fraction<1
    t0=time.monotonic()
    torch.manual_seed(SEED);np.random.seed(SEED)
    output=Path(args.out);output.mkdir(exist_ok=True,parents=True)
    systems={}
    for p in (*TRAIN,*TEST):
        systems[p]=[]
        for r in (1,2,3):
            systems[p].extend(make_snapshots(p,r))
    training=[s for p in TRAIN for s in systems[p]]
    gate,gm,gs,gate_audit=train_gate(training,args.gate_epochs,SEED,args.gate_pos_weight)
    torch.save({"state":gate.state_dict(),"feature_mean":torch.from_numpy(gm.copy()),"feature_std":torch.from_numpy(gs.copy()),
                "tasks":TASKS,"lags":LAGS,"training_proteins":TRAIN},
               output/"ROD_full_stage1_gate.pt")
    all_options={p:[] for p in (*TRAIN,*TEST)}
    audit={}
    topk={"hb":args.top_hb,"salt":args.top_salt,"contact":args.top_contact}
    for p in (*TRAIN,*TEST):
        for s in systems[p]:
            for task_id,task in enumerate(TASKS):
                for lag in LAGS:
                    if lag not in s.future:continue
                    g,m=gate_all(s,task_id,lag,gate,gm,gs,topk[task],
                        hybrid_fraction=args.hybrid_fraction)
                    if g is None:continue
                    all_options[p].append(g)
                    audit[f"{p}_R{s.replica}_t{s.t}_{task}_lag{lag}"]=m
        print("OPTIONS",p,"graphs",len(all_options[p]),
              "candidates",sum(len(g.y) for g in all_options[p]),flush=True)
    train_graphs=[g for p in TRAIN for g in all_options[p]]
    X=np.concatenate([g.x for g in train_graphs])
    y=np.concatenate([g.y for g in train_graphs])
    om,os_=norm_fit(X)
    baseline=CatBoostClassifier(iterations=450,depth=7,learning_rate=0.045,
        l2_leaf_reg=9,thread_count=2,random_seed=0,verbose=False)
    baseline.fit(X,y)
    baseline.save_model(str(output/"ROD_full_CatBoost.cbm"))
    model0=train_options(train_graphs,0,args.model_epochs,om,os_,hidden=args.hidden,mode=args.relation_mode)
    model3=train_options(train_graphs,args.relation_steps,args.model_epochs,om,os_,
                         hidden=args.hidden,mode=args.relation_mode)
    checkpoints={}
    for name,model in (("T0",model0),(f"T{args.relation_steps}",model3)):
        file=output/f"ROD_full_{name}.pt"
        torch.save({"state":model.state_dict(),"feature_mean":torch.from_numpy(om.copy()),
                    "feature_std":torch.from_numpy(os_.copy()),"steps":model.steps,"hidden":args.hidden,"mode":model.mode,
                    "training_proteins":TRAIN},file)
        reload=torch.load(file,map_location="cpu",weights_only=True)
        fresh=OptionsNetwork(len(om),model.steps,hidden=args.hidden,mode=model.mode)
        fresh.load_state_dict(reload["state"])
        for key,tensor in model.state_dict().items():
            assert torch.equal(fresh.state_dict()[key],tensor)
        checkpoints[name]={"file":file.name,"sha256":hashlib.sha256(file.read_bytes()).hexdigest(),
                            "parameters":sum(q.numel() for q in model.parameters()),"reload_verified":True}
    evaluations={}
    for p in TEST:
        evaluations[p]={}
        grouped={}
        for g in all_options[p]:
            grouped.setdefault((g.task,g.lag),[]).append(g)
        for (task,lag),graphs in sorted(grouped.items()):
            xf=np.concatenate([g.x for g in graphs])
            yt=np.concatenate([g.y for g in graphs])
            gatep=xf[:,-1]
            y0,p0=predict_options(model0,graphs,om,os_)
            y3,p3=predict_options(model3,graphs,om,os_)
            assert np.array_equal(yt,y0) and np.array_equal(yt,y3)
            pb=baseline.predict_proba(xf)[:,1]
            entry={"gate":evaluate(yt,gatep),
                   "CatBoost":evaluate(yt,pb),
                   "NN_T0":evaluate(yt,p0),
                   f"ROD_T{args.relation_steps}":evaluate(yt,p3)}
            sub={key:d for key,d in audit.items()
                 if key.startswith(p+"_") and key.endswith("_"+task+"_lag"+str(lag))}
            all_event=sum(d["formation_events_in_physical_space"] for d in sub.values())
            keep_event=sum(d["formation_events_retained"] for d in sub.values())
            entry["screen_recall"]=keep_event/all_event if all_event else None
            entry["full_events"]=all_event
            entry["retained_events"]=keep_event
            entry["full_physical_options"]=sum(d["initially_unformed_physical"] for d in sub.values())
            entry["retained_options"]=sum(d["nn_retained_options"] for d in sub.values())
            evaluations[p][f"{task}_{lag/10:g}ns"]=entry
            print("RESULT",p,task,"lag_ns",lag/10,"screen_recall",entry["screen_recall"],
                  "AUC", {k:entry[k]["auc"] for k in ("gate","CatBoost","NN_T0",f"ROD_T{args.relation_steps}")},
                  "Brier", {k:entry[k]["brier"] for k in ("CatBoost",f"ROD_T{args.relation_steps}")},
                  flush=True)
    result={
      "experiment":"full atom-pair ROD loop improvement test "+args.trial,
      "trial":args.trial,
      "improvement_params":{"context":bool(args.context),
         "relation_mode":args.relation_mode,
         "relation_steps":args.relation_steps,
         "hidden":args.hidden,
         "gate_pos_weight":args.gate_pos_weight,
         "hybrid_fraction":args.hybrid_fraction,
         "gate_epochs":args.gate_epochs,"model_epochs":args.model_epochs,
         "top_hb":args.top_hb,"top_salt":args.top_salt,
         "top_contact":args.top_contact},
      "not_normative_ROD_spec":True,
      "source":"ATLAS analysis protein heavy atoms MiniTopol A",
      "all_pair_rule":"all n*(n-1)/2 per-origin pairs enumerated before phenomenon physics, no distance ceiling",
      "phenomena":TASKS,"horizon_frames":LAGS,"horizon_ns":[lag/10 for lag in LAGS],
      "train_proteins":TRAIN,"test_proteins":TEST,
      "original_labeled_task":"formation of heavy-atom distance at t+lag",
      "physical_filter":"separated-residue hydrogen-bond donor/acceptor chemistry; opposite salt charge; all heavy atom inter-residue contacts",
      "learnt_screening":"single shared time- and task-conditioned gate for all complete physical pairs, global topK per origin/task/lag",
      "candidate_cap_by_phenomenon":topk,
      "gate_train":gate_audit,
      "training_graphs":len(train_graphs),
      "training_postscreen_options":int(len(y)),
      "checkpoints":checkpoints,
      "full_enumeration_audit":audit,
      "test_results":evaluations,
      "methodology_cautions":[
        "R5-R8 compare experimental message passing/loss parameterizations; no final ROD design selected.",
        "No distance cutoff, but topK neural gate can miss events: screen recall is always reported.",
        "Comparisons for AUC/Brier are *conditional on gate-selected options*; not end-to-end over all raw pairs.",
        "Gate's near-enriched training examples make gate probability uncalibrated.",
        "The current graph step is message passing; ROD diffusion mathematics remains user-undecided.",
        "0.1-90ns used; late times have fewer origin structures.",
        "Angle-independent hydrogen-bond proxy, no solvent in analysis trajectories.",
        "The evaluation proteins 1mix_A and 2qt4_A were reused by past exploration.",
        "The experiment shares one time/task-conditioned model, not one model per prediction time.",
      ],
      "seconds":round(time.monotonic()-t0,2)}
    (output/"ROD_full_experiment_report.json").write_text(
        json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print("FULL_DONE",result["seconds"],"training_options",len(y),flush=True)


if __name__=="__main__":
    main()
