"""Additional fixed GA351 panel for the follow-up classifiers."""
import json

import numpy as np
import torch

from . import rod_scratch50 as pilot
from .frontends import data
from .rod_anchored60 import anchor, layer, representations
from .rod_scratch240 import OUT, Readout, designs, infer, tensor


def main():
    torch.set_num_threads(3)
    root=pilot.R/"ga351"
    reserved=json.loads((root/"reserved.json").read_bytes())
    roster=tuple(row["id"] for row in reserved["proteins"])
    lock=json.loads((OUT/"selection.json").read_bytes())
    assert not set(roster)&(set(lock["training"])|set(lock["validation"]))
    x,d,g,_,o,n=pilot.assemble(roster,(49,),root/"blind/amber",root/"blind/charmm")
    pair,y=pilot.candidates(x,n,o)
    rod=pilot.verify_rod(n,o,pair,y)
    inputs=designs(x,d,g,o,n,pair)
    part,_,p=data(roster)
    p0=np.empty(len(y))
    start=0
    count=0
    for row in part:
        end=start+len(row["y"])
        if row["replica"]==1:
            a=n==row["protein"]
            b=row["origin"]==49
            np.testing.assert_array_equal(pair[a],row["pair"][b])
            np.testing.assert_array_equal(y[a],row["y"][b])
            p0[a]=p[start:end][b]
            count+=a.sum()
        start=end
    assert count==len(y)
    pred={"T1I2007":p0}
    ref=torch.load(pilot.OUT/"S50.pt",map_location="cpu",weights_only=False)
    u=inputs["combined"]
    model=pilot.Predictor(u.shape[1],ref["architecture"],ref["n_targets"])
    model.load_state_dict(ref["state"])
    pred["S50"]=infer(model,tensor(((u-ref["center"])/ref["scale"]).clip(-10,10)))
    for trial in {lock[key]["id"]:lock[key] for key in ("best","best_log_loss","best_static")}.values():
        tag=trial["id"]
        view,arch,_,_,width,_,_,drop=trial["config"]
        state=torch.load(OUT/f"{tag}.pt",map_location="cpu",weights_only=False)
        u=inputs[view]
        model=Readout(u.shape[1],width,arch,state["aux"],drop)
        model.load_state_dict(state["state"])
        pred[tag]=infer(model,tensor(((u-state["center"])/state["scale"]).clip(-10,10)))
    adapted=OUT/"anchored-selection.json"
    if adapted.exists():
        rules=json.loads(adapted.read_bytes())
        offset=tensor(anchor(p0))
        values=representations(inputs,p0)
        for row in {rules[key]["id"]:rules[key] for key in ("best","best_loss","control")}.values():
            tag=row["id"]
            view,bound,depth,_=row["spec"]
            state=torch.load(OUT/f"{tag}.pt",map_location="cpu",weights_only=False)
            u=values[view]
            model=layer(u.shape[1],depth).eval()
            model.load_state_dict(state["state"])
            a=tensor(((u-state["center"])/state["scale"]).clip(-10,10))
            with torch.inference_mode():
                pred[tag]=(offset+bound*model(a).flatten().tanh()).sigmoid().numpy()
    result={tag:pilot.scores(y,p) for tag,p in pred.items()}
    np.savez_compressed(OUT/"ga351-panel.npz",protein=n,origin=o,pair=pair,label=y,**pred)
    (OUT/"ga351-summary.json").write_text(json.dumps(dict(proteins=roster,rod=rod,comparison=result),indent=2))
    print(result,flush=True)


if __name__=="__main__":
    main()
