"""Origin-only learned message passing over hydrogen-bond options."""
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn

from .data import TRAIN, VALIDATION
from .hb_single_structure import OUT, key, load, validation_report
from .search_events import EXTRA_TRAINING, dump, view


class OptionsNetwork(nn.Module):
    def __init__(self, size, hidden, rounds):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(size,hidden),nn.LayerNorm(hidden),nn.SiLU())
        self.layers=nn.ModuleList(nn.Sequential(nn.Linear(hidden*3+2,hidden),nn.SiLU(),
                                              nn.Linear(hidden,hidden)) for _ in range(rounds))
        self.head=nn.Linear(hidden,1)

    def forward(self, x, endpoints, size):
        h=self.encoder(x)
        for layer in self.layers:
            messages=[]
            counts=[]
            for ids in endpoints.T:
                count=h.new_zeros((size,1)).index_add_(0,ids,h.new_ones((len(h),1)))[ids]-1
                total=h.new_zeros((size,h.shape[1])).index_add_(0,ids,h)[ids]-h
                messages.append(total/count.clamp_min(1))
                counts.append(torch.log1p(count.clamp_min(0)))
            h=h+.3*layer(torch.cat([h,*messages,*counts],dim=1))
        return self.head(h).squeeze(1)


def graphs(parts,config,training=False):
    for part in parts:
        x=view(part,config)
        ends=part["pair"][:,:2].astype(np.int64)
        for start,end in zip(np.r_[0,part["ends"][:-1]],part["ends"]):
            if end>start:
                _, inverse=np.unique(ends[start:end],return_inverse=True)
                pair=inverse.reshape(-1,2)
                labels=part["y"][start:end] if training else None
                yield x[start:end],labels,pair,int(pair.max())+1


def batches(rows, order, center, scale, device, graph_limit):
    for start in range(0,len(order),graph_limit):
        group=[rows[int(i)] for i in order[start:start+graph_limit]]
        x,y,edges,sizes=zip(*group)
        offsets=np.r_[0,np.cumsum(sizes[:-1])]
        ends=np.concatenate([pair+offset for pair,offset in zip(edges,offsets)])
        target=None if y[0] is None else torch.as_tensor(np.concatenate(y),device=device,dtype=torch.float32)
        yield (torch.as_tensor((np.concatenate(x)-center)/scale,device=device),target,
               torch.as_tensor(ends,device=device,dtype=torch.long),sum(sizes))


def read_and_predict(parts,folder,record):
    torch.set_num_threads(3)
    state=torch.load(folder/record["fit"]["checkpoint"],map_location="cpu",weights_only=True)
    center,scale=state["center"].numpy(),state["scale"].numpy()
    model=OptionsNetwork(len(center),state["hidden"],state["rounds"]).eval()
    model.load_state_dict(state["model"])
    y=[]
    with torch.inference_mode():
        for part in parts:
            rows=list(graphs([part],record["config"]))
            output=[]
            for x,_,ends,size in batches(rows,np.arange(len(rows)),center,scale,"cpu",6):
                output.append(torch.sigmoid(model(x,ends,size)).numpy())
            y.append(np.concatenate(output))
    return y


def fit_model(name,folder,train,config,rounds):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    torch.manual_seed(27182)
    rows=list(graphs(train,config,training=True))
    all_x=np.concatenate([r[0] for r in rows])
    center=all_x.mean(0,dtype=np.float64).astype(np.float32)
    scale=np.maximum(1e-6,all_x.std(0,dtype=np.float64)).astype(np.float32)
    del all_x
    hidden=config[4]
    model=OptionsNetwork(len(center),hidden,rounds).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    torch.cuda.reset_peak_memory_stats()
    clock=time.perf_counter()
    rng=np.random.default_rng(27182)
    for _ in range(16):
        for x,y,ends,size in batches(rows,rng.permutation(len(rows)),center,scale,"cuda",5):
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(model(x,ends,size),y)
            loss.backward()
            optimizer.step()
    torch.cuda.synchronize()
    checkpoint=folder/f"{name}.pt"
    torch.save(dict(model=model.cpu().state_dict(),center=torch.from_numpy(center),
                    scale=torch.from_numpy(scale),hidden=hidden,rounds=rounds),checkpoint)
    return dict(checkpoint=checkpoint.name,sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                train_rows=sum(len(x[1]) for x in rows),train_positives=sum(int(x[1].sum()) for x in rows),
                updater="AdamW",cuda="cuda:0",fit_seconds=time.perf_counter()-clock,
                cuda_allocated_peak_bytes=torch.cuda.max_memory_allocated(),message_rounds=rounds)


def main():
    import argparse
    from .hb_directional import add_directional
    from .hb_single_structure import ADDITIONAL_TRAINING

    parser=argparse.ArgumentParser()
    parser.add_argument("--volume",action="store_true")
    args=parser.parse_args()
    folder=OUT/("graph_volume" if args.volume else "graph")
    folder.mkdir(exist_ok=True)
    basic=load(TRAIN,25,geometry=True)
    middle=load(EXTRA_TRAINING,50,geometry=True)
    train=basic+middle
    validation=load(VALIDATION,100,geometry=True)
    choices=((118,"environment",False,64,1),(118,"local",True,64,2),(142,"competition",True,96,3))
    if args.volume:
        panels=(OUT/"diverse_training_panel.json",OUT/"volume_training_panel.json")
        extra=tuple(p for panel in panels for p in json.loads(panel.read_text(encoding="utf-8"))["proteins"])
        middle+=load(ADDITIONAL_TRAINING,50,geometry=True)
        late=load(extra,100,geometry=True)
        for parts,stride in ((basic,25),(middle,50),(late,100),(validation,100)):
            for part in parts:
                add_directional(part,stride)
        train=basic+middle+late
        choices=((118,"directional",False,64,1),(118,"directional",True,96,2))
    ledger={}
    for i,(width,kind,inherit,hidden,rounds) in enumerate(choices,1221 if args.volume else 631):
        name=f"T1I{i}"
        config=("hb-gnn",width,f"hb-origin-{kind}",inherit,hidden,1.0)
        row=dict(config=config,fit=fit_model(name,folder,train,config,rounds))
        row["validation"]=validation_report(validation,read_and_predict(validation,folder,row))
        ledger[name]=row
        dump(folder/"validation.json",ledger)
        print(name,row["validation"]["candidate"]["auprc"],key(row),flush=True)
    best=max(ledger,key=lambda n:key(ledger[n]))
    dump(folder/"selection.json",dict(name=best,**ledger[best]))


if __name__=="__main__":
    main()
