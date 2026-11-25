"""Probe a frozen AMBER correction with time-scaled samples from fresh 1 ns trajectories."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from openmm import OpenMMException
import torch

from .ga365 import parts
from .ga_native240 import simulate
from .rod_anchored60 import anchor, layer
from .rod_md_budget import encode
from .rod_scratch50 import scores
from .rod_scratch240 import tensor

RUN=Path("runs")
OUT=RUN/"rod-md-nanosecond"
WINDOWS={10:(2,5,10),20:(4,10,20),100:(20,50,100),500:(100,250,500),1000:(200,500,1000)}


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    origin=49
    panels=("ga841-fresh-panel","ga1145-prospective","ga351")
    state=torch.load(RUN/"rod-md-budget/M03.pt",map_location="cpu",weights_only=False)
    net=layer(len(state["center"]),2).eval()
    net.load_state_dict(state["state"])
    indices=sorted(set(t for window in WINDOWS.values() for t in window))
    summary=OUT/"summary.json"
    collapsed=json.loads(summary.read_bytes()) if summary.exists() else {}
    for tag in panels:
        entries=json.loads((RUN/tag/"reserved.json").read_bytes())["proteins"]
        name=entries[0]["id"]
        ref=RUN/"rod-scratch240"
        with np.load(ref/("ga351-panel.npz" if tag=="ga351" else f"{tag}-A059.npz")) as z:
            mask=(z["protein"]==name)&(z["origin"]==origin)
            pair,y=z["pair"][mask],z["label"][mask]
            with np.load(ref/"frozen-aligned.npz") as base:
                p=(z["T1I2007"] if tag=="ga351" else base[tag])[mask]
        def source(names):
            items,features,_=parts(names,origins=(origin,))
            np.testing.assert_array_equal(pair,items[0]["pair"])
            return items,features,p
        path=OUT/f"{name}-{origin}.npz"
        fresh=not path.exists()
        start=perf_counter()
        options=dict(destination=OUT,samples=indices,branches=1,parts_fn=source)
        try:
            _,phase=simulate((name,),1,**options)
        except (OpenMMException,RuntimeError) as exc:
            if "NaN" not in str(exc) and "Nonfinite native trajectory" not in str(exc):
                raise
            (OUT/f"{name}-recovery.json").write_text(json.dumps(dict(step_fs=2,reason=str(exc))))
            _,phase=simulate((name,),1,step_fs=2,minimize_iterations=100,**options)
        wall=perf_counter()-start
        report={"protein":name,"fresh_seconds":wall if fresh else collapsed.get(tag,{}).get("fresh_seconds"),"timing":phase[0],
                "baseline":scores(y,p),"windows":{}}
        with np.load(path) as z:
            np.testing.assert_array_equal(pair,z["pair"])
            response=z["tracks"]-pair[:,2]
            off=anchor(p)
            for ps,samples in WINDOWS.items():
                chosen=[indices.index(t) for t in samples]
                design=np.c_[off,encode(pair,[response[:,chosen]])]
                a=tensor(((design-state["center"])/state["scale"]).clip(-10,10))
                with torch.inference_mode():
                    predicted=(tensor(off)+1.5*net(a).flatten().tanh()).sigmoid().numpy()
                report["windows"][ps]=dict(scores(y,predicted),
                                          integration_seconds=float(z["costs"][0,chosen[-1]]))
        collapsed[tag]=report
        summary.write_text(json.dumps(collapsed,indent=2),encoding="utf-8")
        print(name,report,flush=True)


if __name__=="__main__":
    main()
