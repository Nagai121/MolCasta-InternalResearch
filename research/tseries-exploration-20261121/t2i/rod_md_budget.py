"""A059 ablations for shorter generated MD and fewer force field branches."""
import json
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from . import rod_scratch50 as pilot
from .ga308 import relations
from .rod_anchored60 import anchor, layer
from .rod_scratch240 import OUT as PRIOR, tensor

OUT=pilot.R/"rod-md-budget"
CASES=((2,1,(0,)),(5,1,(0,)),(10,1,(0,)),(10,1,(1,)),
       (10,1,(0,1)),(10,2,(0,1)),(25,1,(0,1)),(25,2,(0,1)))
SAMPLE=(2,5,10,15,20,25)


def encode(pair, tracks):
    g=[relations([dict(pair=pair)],h.transpose(2,0,1)) for h in tracks]
    mean=[h.mean(0).T for h in tracks]
    spread=[x for h in tracks for x in (h.std((0,1)),h.mean(1).std(0))]
    if len(tracks)==1:
        return np.c_[*mean,*spread,*g]
    a,b=tracks
    u,v=mean
    return np.c_[u,v,u-v,a.std((0,1)),b.std((0,1)),
                 a.mean(1).std(0),b.mean(1).std(0),*g,g[0]-g[1]]


def assemble(x, names, origins, directories, multiscale=False):
    pair,y=pilot.candidates(x,names,origins)
    output=[None]*len(CASES)
    cost=[[] for _ in CASES]
    for name in np.unique(names):
        for origin in np.unique(origins[names==name]):
            mask=(names==name)&(origins==origin)
            p=pair[mask]
            arrays=[]
            for path in directories(name,int(origin)):
                with np.load(path/f"{name}-{origin}.npz") as z:
                    np.testing.assert_array_equal(p,z["pair"])
                    arrays.append((z["tracks"]-p[:,2],z["costs"],z["contexts"],float(z["prep"])))
            for j,(ps,seed,fields) in enumerate(CASES):
                last=SAMPLE.index(ps)
                tracks=[arrays[k][0][:seed,:last+1] for k in fields]
                f=encode(p,tracks)
                if multiscale and j==1:
                    f=np.c_[f,encode(p,[h[:,:2] for h in tracks]),
                            encode(p,[h[:,:3] for h in tracks])]
                if output[j] is None:
                    output[j]=np.empty((len(y),f.shape[1]),np.float32)
                output[j][mask]=f
                cost[j].append(sum(arrays[k][3]+arrays[k][1][:seed,last].sum()+
                                   arrays[k][2][:seed].sum() for k in fields))
    return output,y,pair,cost


def main(search=False):
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    root=pilot.R
    (x,_,_,_,o,n),(v,_,_,_,vo,vn,_,_)=pilot.pool()
    lock=json.loads((pilot.OUT/"selection.json").read_bytes())
    with np.load(PRIOR/"frozen-aligned.npz") as z:
        ref={k:z[k] for k in z.files}
    old=tuple(root/p for p in ("ga360/amber","ga360/charmm"))
    def pooled(name,origin):
        options=[("ga333","ga355")] if origin==49 else [("ga365","ga385"),("ga392/amber","ga392/charmm")]
        return next((root/a,root/b) for a,b in options if (root/a/f"{name}-{origin}.npz").is_file()
                    and (root/b/f"{name}-{origin}.npz").is_file())
    multiscale=search=="multiscale"
    feat,y,_,_=assemble(x,n,o,pooled,multiscale)
    dev,vy,_,_=assemble(v,vn,vo,lambda *_:old,multiscale)
    held=np.isin(n,lock["validation_names"])
    yy=tensor(y[~held],"cuda")
    vv=np.r_[vy,y[held]]
    pa=anchor(ref["pool"][~held])
    pb=anchor(np.r_[ref["original-validation"],ref["pool"][held]])
    oa,ob=tensor(pa,"cuda"),tensor(pb)
    models=[]
    configs=[(j,32,8,1.5,0.,False) for j in range(len(CASES))]
    if search:
        from itertools import product
        if search=="ensemble":
            configs += [(0,32,8,1.5,0.,False)]*12
        elif multiscale:
            configs += [(1,w,e,b,c,False) for w,e,b,c in product(
                (24,48),(3,6,9),(1.5,2.5),(0.,.75))]
        elif search=="early":
            configs += [(0,w,e,b,c,False) for w,e,b,c in product(
                (16,32,64),(2,4,6),(1.5,2.5),(0.,.75))]
        else:
            configs += [(0,w,e,b,c,weighted) for w,e,b,c,weighted in product(
                (32,64),(12,24),(1.,2.),(0.,.75),(False,True))]
    for i,(j,width,epochs,bound,brier,weighted) in enumerate(configs,1):
        spec,fa,fb=CASES[j],feat[j],dev[j]
        a=np.c_[pa,fa[~held]]
        b=np.c_[pb,np.concatenate((fb,fa[held]))]
        c,s=a.mean(0),a.std(0).clip(.001)
        a=tensor(((a-c)/s).clip(-10,10),"cuda")
        b=tensor(((b-c)/s).clip(-10,10))
        seed=500+i-1 if search=="ensemble" else 500
        torch.manual_seed(seed)
        net=layer(a.shape[1],2).cuda()
        if width!=32:
            from torch import nn
            net=nn.Sequential(nn.Linear(a.shape[1],width),nn.SiLU(),nn.Linear(width,width),
                              nn.SiLU(),nn.Linear(width,1)).cuda()
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
        if weighted:
            _,group,counts=np.unique(n[~held],return_inverse=True,return_counts=True)
            weights=tensor((len(group)/len(counts))/counts[group],"cuda")
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.012)
        torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        for _ in range(epochs):
            for k in torch.randperm(len(a),device="cuda").split(4096):
                delta=bound*net(a[k]).flatten().tanh()
                logit=oa[k]+delta
                losses=F.binary_cross_entropy_with_logits(logit,yy[k],reduction="none")
                if brier:
                    losses=losses+brier*(logit.sigmoid()-yy[k]).square()
                loss=(losses*weights[k] if weighted else losses).mean()+.01*delta.square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        torch.cuda.synchronize()
        elapsed=perf_counter()-start
        peak=torch.cuda.max_memory_allocated()
        net.cpu().eval()
        with torch.inference_mode():
            p=(ob+bound*net(b).flatten().tanh()).sigmoid().numpy()
        row=dict(id=f"{'P' if search else 'M'}{i:02}",ps=spec[0],seeds_per_field=spec[1],fields=spec[2],
                 width=width,epochs=epochs,bound=bound,brier_weight=brier,protein_weighted=weighted,
                 scales_ps=[5,10,20] if multiscale and j==1 else [spec[0]],
                 seed=seed,
                 validation=pilot.scores(vv,p),fit_seconds=elapsed,cuda_peak_bytes=peak)
        torch.save(dict(state=net.state_dict(),center=c,scale=s),OUT/f"{row['id']}.pt")
        models.append((row,net,c,s,j))
        if search=="ensemble":
            np.save(OUT/f"{row['id']}-validation.npy",p)
        print(row,flush=True)
    final=[row for row,*_ in models]
    (OUT/"validation.json").write_text(json.dumps(final,indent=2))
    expected=json.loads((PRIOR/"anchored-selection.json").read_bytes())["best"]["scores"]
    if search:
        baseline=next(m for m in models if m[0]["id"]=="P01")
        keys=("auc","auprc","brier","log_loss")
        signs=(1,1,-1,-1)
        rank={m[0]["id"]:0 for m in models}
        for key,sign in zip(keys,signs):
            for i,m in enumerate(sorted(models,key=lambda m:sign*m[0]["validation"][key],reverse=True)):
                rank[m[0]["id"]]+=i
        winner=min(models,key=lambda m:rank[m[0]["id"]])
        ap=max(models,key=lambda m:m[0]["validation"]["auprc"])
        if search=="ensemble":
            member_ids=[m[0]["id"] for m in models]
            mean=np.mean([np.load(OUT/f"{tag}-validation.npy") for tag in member_ids],axis=0)
            ensemble=dict(id="ensemble",members=member_ids,validation=pilot.scores(vv,mean))
        else:
            models=list({m[0]["id"]:m for m in (baseline,winner,ap)}.values())
            ensemble=None
        (OUT/"selection.json").write_text(json.dumps(dict(baseline=baseline[0],winner=winner[0],ap=ap[0],ensemble=ensemble),indent=2))
    else:
        np.testing.assert_allclose(final[-1]["validation"]["auprc"],expected["auprc"],atol=2e-6)
    test=list(pilot.load_test())
    tag="ga351"
    roster=json.loads((PRIOR/"ga351-summary.json").read_bytes())["proteins"]
    path=root/tag/"blind"
    a,_,_,_,o,n=pilot.assemble(roster,(49,),path/"amber",path/"charmm")
    test.append((tag,(a,None,None,o,n)))
    results={}
    for tag,(a,_,_,o,n) in test:
        path=root/tag/"blind"
        fs,y,pair,md=assemble(a,n,o,lambda *_:(path/"amber",path/"charmm"),multiscale)
        with np.load(PRIOR/("ga351-panel.npz" if tag=="ga351" else f"{tag}-A059.npz")) as previous:
            np.testing.assert_array_equal(pair,previous["pair"])
            np.testing.assert_array_equal(y,previous["label"])
            base=previous["T1I2007"] if tag=="ga351" else ref[tag]
            a059=previous["A059"] if tag=="ga351" else previous["prediction"]
        out={"T1I2007":pilot.scores(y,base),"A059":pilot.scores(y,a059)}
        p=anchor(base)
        predictions=[]
        for rec,net,c,s,j in models:
            f,cost=fs[j],md[j]
            z=tensor(((np.c_[p,f]-c)/s).clip(-10,10))
            start=perf_counter()
            with torch.inference_mode():
                q=(tensor(p)+rec["bound"]*net(z).flatten().tanh()).sigmoid().numpy()
            if search:
                np.savez_compressed(OUT/f"{tag}-{rec['id']}.npz",pair=pair,label=y,protein=n,prediction=q)
            if search=="ensemble":
                predictions.append(q)
            out[rec["id"]]=dict(**pilot.scores(y,q),cpu_seconds=perf_counter()-start,
                                md_median_seconds=float(np.median(cost)),md_seconds_by_origin=cost)
        if search=="ensemble":
            mean=np.mean(predictions,axis=0)
            np.savez_compressed(OUT/f"{tag}-ensemble.npz",pair=pair,label=y,protein=n,prediction=mean)
            out["ensemble"]=pilot.scores(y,mean)
        results[tag]=out
        print(tag,{k:(round(v["auprc"],5),round(v.get("md_median_seconds",0),2)) for k,v in out.items()},flush=True)
    (OUT/"summary.json").write_text(json.dumps(dict(models=final,comparison=results),indent=2))


if __name__=="__main__":
    main()
