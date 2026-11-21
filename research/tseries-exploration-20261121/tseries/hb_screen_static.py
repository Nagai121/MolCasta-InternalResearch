"""Tune a static shortlist independently from its probability ranking."""
import hashlib
import itertools
import json

import numpy as np

from .data import TEST, VALIDATION
from .hb_directional import add_directional
from .hb_single_structure import OUT,historical,load,predict,validation_report
from .search_events import WORK_REDUCTION,count_to_recall,dump,gate,test_report


def setup(which):
    folder=OUT
    lookup={}
    supported={"hb-origin-environment","hb-origin-directional","hb-origin-local","hb-origin-competition"}
    for stage in ("basic","directional","cohort","diverse","balanced"):
        path=folder/stage/"validation.json"
        if not path.is_file(): continue
        current=json.loads(path.read_text())
        for n,row in current.items():
            if row["config"][2] in supported:
                lookup[n]=(path.parent,row)
    root=folder/"selections"/"T1I604"/"selection.json"
    if not root.is_file():
        root=folder/"selection.json"
    selected=json.loads(root.read_text())["weights"]
    definitions={"blend":{n:w for n,w in selected.items() if w}}
    for better in (
        lambda item:item[1]["validation"]["screens"][0]["reduction"],
        lambda item:item[1]["validation"]["candidate"]["auprc"],
        lambda item:-item[1]["validation"]["candidate"]["logloss"],
    ):
        winner=max(lookup,key=lambda n:better(lookup[n]))
        definitions[winner]={winner:1.0}
    if which=="valid":
        parts=load(VALIDATION,100,geometry=True)
        stride=100
    elif which=="historical":
        from .hb_local_geometry import add_geometry
        parts=historical()
        stride=25
        for p in parts: add_geometry(p,stride)
    else:
        parts=load(TEST,100,geometry=True)
        stride=100
    names=set().union(*(m.keys() for m in definitions.values()))
    if any(lookup[n][1]["config"][2]=="hb-origin-directional" for n in names):
        for part in parts: add_directional(part,stride)
    predictions={}
    for name in names:
        path,row=lookup[name]
        prop=row["fit"]
        if hashlib.sha256((path/prop["checkpoint"]).read_bytes()).hexdigest()!=prop["sha256"]:
            raise ValueError(f"Checkpoint changed: {name}")
        predictions[name]=predict(parts,path,row)
    mixtures={name:[sum(w*predictions[n][index] for n,w in mixture.items())
                    for index in range(len(parts))]
              for name,mixture in definitions.items()}
    mixtures["original"]=[p["old"] for p in parts]
    return parts,mixtures,definitions


def shortlist(part,scores,configuration):
    distance,cap,split=configuration
    if not split:
        return gate(part,scores,(distance,cap))
    keep=np.zeros(len(scores),dtype=bool)
    backbone=(part["base"][:,3]==1)&(part["base"][:,5]==1)
    for start,end in zip(np.r_[0,part["ends"][:-1]],part["ends"]):
        active=np.arange(start,end)
        for own,limit in ((~backbone,cap),(backbone,cap*2)):
            ids=active[own[active]]
            if distance is not None: ids=ids[part["base"][ids,0]<=distance]
            order=ids[np.argsort(-scores[ids],kind="stable")]
            keep[order[:limit]]=True
    return keep


def main():
    output=OUT/"screening"
    output.mkdir(exist_ok=True)
    parts,buckets,definitions=setup("valid")
    y=np.concatenate([p["y"] for p in parts])
    v={n:validation_report(parts,p) for n,p in buckets.items() if n!="original"}
    configurations=tuple(itertools.product((None,5.5,5.75),(16,24,36,54,80,120,200),(False,True)))
    old=next(iter(v.values()))["old_review_at_80"]
    ledger=[]
    for gate_name,gate_scores in buckets.items():
        for cfg in configurations:
            rows=[shortlist(p,s,cfg) for p,s in zip(parts,gate_scores)]
            keep=np.concatenate(rows)
            remain=int(y[keep].sum())
            for rank_name,prob in buckets.items():
                if rank_name not in v or not v[rank_name]["passes_accuracy"]:
                    continue
                needed=count_to_recall(y,np.concatenate(prob),keep)
                ratio=old/needed if needed else 0.
                ledger.append(dict(gate_model=gate_name,ranking_model=rank_name,
                                   config=cfg,retained=int(keep.sum()),retained_positives=remain,
                                   review_at_80=needed,reduction=ratio))
    best=max(ledger,key=lambda row:row["reduction"])
    dump(output/"validation.json",dict(trials=ledger,definitions=definitions,base=v))
    dump(output/"selection.json",dict(name="T1I961",**best))
    if best["reduction"]>v["blend"]["screens"][0]["reduction"]:
        refs,values,_=setup("historical")
        keep=[shortlist(p,g,best["config"]) for p,g in zip(refs,values[best["gate_model"]])]
        prior=[dict(p,old=p["trial38"]) for p in refs]
        h=test_report(prior,values[best["ranking_model"]],(None,None),keep)
        dump(output/"historical.json",h)
    if best["reduction"]>=WORK_REDUCTION and not (OUT/"final.json").exists():
        refs,values,_=setup("test")
        keep=[shortlist(p,g,best["config"]) for p,g in zip(refs,values[best["gate_model"]])]
        dump(OUT/"final.json",test_report(refs,values[best["ranking_model"]],(None,None),keep))
    print("SCREEN_CHECKED",len(ledger),best,flush=True)


if __name__=="__main__":
    main()
