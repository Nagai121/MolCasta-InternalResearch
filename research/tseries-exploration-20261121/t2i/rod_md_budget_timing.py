"""Time the existing CPU frozen inference route and fresh OpenCL MD on one protein."""
from functools import partial
import json
from time import perf_counter

import numpy as np
import torch

from . import frontends as front
from . import rod_scratch50 as pilot
from .ga_native240 import simulate
from .ga_openmm_pilot import build
from .rod_anchored60 import anchor,layer
from .rod_md_budget import OUT,SAMPLE,encode
from .rod_scratch240 import tensor


def main():
    torch.set_num_threads(3)
    roster=json.loads((pilot.R/"ga841-fresh-panel"/"reserved.json").read_bytes())["proteins"]
    name=roster[0]["id"]
    origin=49
    t=perf_counter()
    reg=pilot.registry(pilot.ROOT,name)
    tid=pilot.trajectory(name,1)
    _,_,context,types=pilot.topology(reg.atoms(tid).to_pydict())
    block=next(reg.blocks(tid,start=origin,stop=origin+1))
    pair,*_=pilot.expand(block.positions[0],pilot.cell(block.box[0]),context,types,6.)
    rod=perf_counter()-t
    t=perf_counter()
    parts=front.load((name,),front.STRIDE,geometry=True)
    for part in parts:
        front.prepare(part,front.STRIDE)
    recipe=json.loads((front.OUT/"selections/T1I2007/ap_recipe.json").read_bytes())
    _,prob=front.replay(parts,recipe)
    part,p=next((row,p) for row,p in zip(parts,prob) if row["replica"]==1)
    select=part["origin"]==origin
    np.testing.assert_array_equal(pair,part["pair"][select])
    p=p[select]
    frozen=perf_counter()-t
    item=dict(protein=name,replica=1,pair=pair,origin=np.full(len(p),origin),
              ends=np.array([len(p)]),y=np.zeros(len(p)))
    parts_fn=lambda names:([item],{"combined":np.empty((len(p),0))},p)
    result=dict(protein=name,origin=origin,candidates=len(p),rod_seconds=rod,
                frozen_cpu_seconds=frozen,frozen_scope="all cached-feature origins for 3 replicas; actual CPU readout",
                openmm_platform="OpenCL",models={})
    for tag,ps in (("M06",10),("M08",25)):
        t=perf_counter()
        deltas=[]
        for field,step,minimize,setup in (
            ("amber",4,25,build),
            ("charmm",2,60,partial(build,force_files=("charmm36_2024.xml","implicit/gbn2.xml")))):
            dest=OUT/"fresh-timing"/tag/field
            dest.mkdir(parents=True,exist_ok=True)
            if (dest/f"{name}-{origin}.npz").exists():
                raise FileExistsError("Fresh benchmark requires an unused destination")
            rows,_=simulate((name,),1,destination=dest,samples=tuple(s for s in SAMPLE if s<=ps),branches=2,
                            step_fs=step,minimize_iterations=minimize,setup_fn=setup,parts_fn=parts_fn)
            deltas.append(rows[0]["tracks"]-pair[:,2])
        generated=perf_counter()-t
        t=perf_counter()
        z=np.c_[anchor(p),encode(pair,deltas)]
        state=torch.load(OUT/f"{tag}.pt",map_location="cpu",weights_only=False)
        net=layer(z.shape[1],2).eval()
        net.load_state_dict(state["state"])
        with torch.inference_mode():
            output=(tensor(anchor(p))+1.5*net(tensor(((z-state["center"])/state["scale"]).clip(-10,10))).flatten().tanh()).sigmoid()
        assert torch.isfinite(output).all()
        readout=perf_counter()-t
        result["models"][tag]=dict(fresh_md_seconds=generated,feature_and_readout_seconds=readout,
                                   pipeline_seconds=rod+frozen+generated+readout)
        print(tag,result["models"][tag],flush=True)
    (OUT/"fresh-timing.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
