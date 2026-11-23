import json
from pathlib import Path
import numpy as np
import torch
from tseries.data import TEST
from .audit import paired_ap
from .explore import record, score
from .ga_evidence300 import arrays,infer
from .ga_native240 import CONFIRM,simulate
from .t2i0001_speed_fresh import PROTEINS
from .t2i0001_speed300 import old_model
from .t2i_accuracy300 import DEST,inputs,predict


def main():
    torch.set_num_threads(3)
    chosen=json.loads((DEST/"locked.json").read_bytes())["selected"][0]
    rows=json.loads((DEST/"development.json").read_bytes())["trials"]
    s=torch.load(DEST/rows[chosen]["checkpoint"],map_location="cpu",weights_only=True)
    reference=old_model()
    summary={}
    for ids,label in ((CONFIRM,"earlier3"),(TEST,"earlier4"),(PROTEINS,"earlier2")):
        parts,_=simulate(ids)
        p=np.concatenate([q["frozen"] for q in parts])
        y=np.concatenate([q["y"] for q in parts])
        r=infer(arrays(parts,100)["basic"],p,reference)
        z=predict(inputs(parts)[chosen.split("/")[0]],p,s)
        k=score(parts,r)["r80"]
        chosen_ref=y[np.argsort(-r,kind="stable")[:k]].sum()
        chosen_new=y[np.argsort(-z,kind="stable")[:k]].sum()
        summary[label]=dict(bootstrap=paired_ap(parts,z,{"T2I0001":r}),
                            same_review=dict(k=k,reference=int(chosen_ref),proposed=int(chosen_new)))
    record(DEST/"paired.json",dict(chosen=chosen,comparison=summary))


if __name__=="__main__":
    main()
