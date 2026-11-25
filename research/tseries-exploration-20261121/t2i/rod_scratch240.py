"""Follow-up to S50: prespecified broad search, then validation-only refinement."""
from itertools import product
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import rod_scratch50 as pilot

OUT = pilot.R / "rod-scratch240"


def designs(x, d, g, o, n, pair):
    v = pilot.views(x, d, g, o, n, pair)
    static = v["static"]
    level = v["generated"][:, x.shape[1]:]
    return {
        "static": static,
        "level": np.c_[static, level],
        "full": np.c_[static, d],
        "graph": np.c_[static, level, g],
        "combined": v["combined"],
        "combined_full": np.c_[v["combined"], d],
        "combined_graph": np.c_[v["combined"], g],
        "response_only": np.c_[v["compact"], d, g],
    }


class Readout(nn.Module):
    def __init__(self, size, width, architecture, aux, drop):
        super().__init__()
        self.architecture = architecture
        self.entry = nn.Sequential(nn.Linear(size, width), nn.LayerNorm(width), nn.SiLU())
        self.block = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(drop))
        self.gate = nn.Linear(width, width) if architecture == "gated" else nn.Identity()
        self.head = nn.Linear(width, 1 + aux)

    def forward(self, x):
        root = self.entry(x)
        h = self.block(root)
        if self.architecture == "residual":
            h = root + h
        elif self.architecture == "gated":
            h = root + torch.sigmoid(self.gate(root)) * h
        return self.head(h)


def prepared():
    lock = json.loads((pilot.OUT/"selection.json").read_bytes())
    (x,d,g,h,o,n),(v,e,j,_,vo,vn,_,_) = pilot.pool()
    memory = pilot.targets(x,h,o,n)
    held = np.isin(n,lock["validation_names"])
    v,e,j,vo,vn = (np.concatenate((a,b[held])) for a,b in zip((v,e,j,vo,vn),(x,d,g,o,n)))
    x,d,g,o,n,memory = (b[~held] for b in (x,d,g,o,n,memory))
    assert set(vn) == set(lock["validation_names"]) and set(n) == set(lock["training_names"])
    p,y = pilot.candidates(x,n,o)
    vp,vy = pilot.candidates(v,vn,vo)
    return lock, designs(x,d,g,o,n,p), designs(v,e,j,vo,vn,vp), memory, y, vy


def tensor(x, device="cpu"):
    return torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32), device=device)


def infer(net, a):
    net.cpu().eval()
    with torch.inference_mode():
        return net(a)[:,0].sigmoid().numpy()


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    lock, train, dev, history, y, vy = prepared()
    labels = tensor(y, "cuda")
    teacher = tensor((history-history.mean(0))/history.std(0).clip(.001),"cuda")
    normal = {}
    for name,a in train.items():
        center,scale = a.mean(0),a.std(0).clip(.001)
        normal[name] = (tensor(((a-center)/scale).clip(-10,10)),
                        tensor(((dev[name]-center)/scale).clip(-10,10)),center,scale)
    path = OUT/"trials.jsonl"
    rows = [json.loads(r) for r in path.read_text().splitlines()] if path.exists() else []
    memo = {}
    cols = {"none": (), "moments": (0,5,6), "multi": tuple(range(history.shape[1]))}

    def run(spec, index):
        view, arch, target, profile, width, epochs, alpha, drop = spec
        if index <= len(rows):
            assert rows[index-1]["config"] == list(spec)
            return
        a,b,center,scale = normal[view]
        if view not in memo:
            memo.clear()
            memo[view] = a.cuda()
        a = memo[view]
        torch.manual_seed(500)
        selected = cols[target]
        net = Readout(a.shape[1],width,arch,len(selected),drop).cuda()
        opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.012)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for _ in range(epochs):
            for k in torch.randperm(len(a),device="cuda").split(2048):
                out = net(a[k])
                logits = out[:,0]
                loss = F.binary_cross_entropy_with_logits(logits,labels[k])
                if profile == "brier":
                    loss = loss + (logits.sigmoid()-labels[k]).square().mean()
                if selected:
                    loss = loss + alpha*F.smooth_l1_loss(out[:,1:],teacher[k][:,selected])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        torch.cuda.synchronize()
        secs = perf_counter()-start
        peak = torch.cuda.max_memory_allocated()
        start = perf_counter()
        prob = infer(net,b)
        elapsed = perf_counter()-start
        key = f"F{index:03d}"
        value = dict(id=key,config=list(spec),scores=pilot.scores(vy,prob),fit_seconds=secs,
                     cpu_seconds=elapsed,cuda_peak_bytes=peak)
        torch.save(dict(state=net.state_dict(),center=center,scale=scale,aux=len(selected)),OUT/f"{key}.pt")
        with path.open("a",encoding="utf-8") as file:
            file.write(json.dumps(value,allow_nan=False)+"\n")
        rows.append(value)
        if index%10==0:
            top=max(rows,key=lambda r:r["scores"]["auprc"])
            print(index,top["id"],top["scores"],flush=True)

    broad = [(v,a,t,p,96,12,.3,0.) for v,a,t,p in
             product(normal,("dense","residual","gated"),cols,("bce","brier"))]
    for i,spec in enumerate(broad,1):
        run(spec,i)
    leaders = []
    # Preserve one leader per input space so a single family cannot consume stage two.
    for view in normal:
        subset = [r for r in rows[:len(broad)] if r["config"][0]==view]
        leaders.append(max(subset,key=lambda r:r["scores"]["auprc"])["config"][:4])
    for i,(lead,w,e,d) in enumerate(product(leaders,(64,128,192),(8,20),(.0,.15)),len(broad)+1):
        run((*lead,w,e,.3,d),i)
    assert len(rows)==240
    best = max(rows,key=lambda r:r["scores"]["auprc"])
    calibrated = min(rows,key=lambda r:r["scores"]["log_loss"])
    static = max((r for r in rows if r["config"][0]=="static"),key=lambda r:r["scores"]["auprc"])
    chosen = dict(best=best,best_log_loss=calibrated,best_static=static,training=lock["training_names"],
                  validation=lock["validation_names"])
    (OUT/"selection.json").write_text(json.dumps(chosen,indent=2),encoding="utf-8")
    result = {}
    for tag,(x,d,g,o,n) in pilot.load_test():
        assert not set(n)&(set(chosen["training"])|set(chosen["validation"]))
        pair,y = pilot.candidates(x,n,o)
        check = np.load(pilot.OUT/f"{tag}-S50.npz")
        for field,arr in (("pair",pair),("label",y),("protein",n),("origin",o)):
            np.testing.assert_array_equal(check[field],arr)
        inputs = designs(x,d,g,o,n,pair)
        out = {"S50":pilot.scores(y,check["prediction"])}
        for rec in {r["id"]:r for r in (best,calibrated,static)}.values():
            view,arch,_,_,width,_,_,drop = rec["config"]
            state = torch.load(OUT/f"{rec['id']}.pt",map_location="cpu",weights_only=False)
            a = inputs[view]
            net = Readout(a.shape[1],width,arch,state["aux"],drop)
            net.load_state_dict(state["state"])
            p = infer(net,tensor(((a-state["center"])/state["scale"]).clip(-10,10)))
            out[rec["id"]] = pilot.scores(y,p)
            np.savez_compressed(OUT/f"{tag}-{rec['id']}.npz",prediction=p,label=y,pair=pair,protein=n,origin=o)
        result[tag] = out
        print(tag,out,flush=True)
    (OUT/"summary.json").write_text(json.dumps(dict(selection=chosen,comparison=result),indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()

