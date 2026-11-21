"""Shortlist by per-structure probability mass with per-protein coverage checks."""
import itertools

import numpy as np

from .hb_screen_static import setup
from .hb_single_structure import OUT,validation_report
from .search_events import WORK_REDUCTION,count_to_recall,dump,test_report


def mass_screen(part, p, fraction, lower):
    keep=np.zeros(len(p),dtype=bool)
    for start,end in zip(np.r_[0,part["ends"][:-1]],part["ends"]):
        order=np.argsort(-p[start:end],kind="stable")+start
        acc=np.cumsum(p[order],dtype=np.float64)
        if not len(acc):
            continue
        wanted=int(np.searchsorted(acc,fraction*acc[-1]))+1
        keep[order[:max(wanted,lower)]]=True
    return keep


def coverage(parts,masks):
    totals={}
    for part,keep in zip(parts,masks):
        totals.setdefault(part["protein"],[0,0])
        counts=totals[part["protein"]]
        counts[0]+=int(part["y"][keep].sum()); counts[1]+=int(part["y"].sum())
    return {name:num/den if den else 1. for name,(num,den) in totals.items()}


def main():
    folder=OUT/"mass_screen"
    folder.mkdir(exist_ok=True)
    parts,scores,definitions=setup("valid")
    y=np.concatenate([part["y"] for part in parts])
    baseline={name:validation_report(parts,p) for name,p in scores.items() if name!="original"}
    old=baseline["blend"]["old_review_at_80"]
    options=[]
    for (name,p),(rate,lower) in itertools.product(scores.items(),
            itertools.product((.85,.9,.925,.95,.975,.99),(24,48,72,120))):
        keep=[mass_screen(q,prob,rate,lower) for q,prob in zip(parts,p)]
        by_protein=coverage(parts,keep)
        if min(by_protein.values())<.86:
            continue
        combined=np.concatenate(keep)
        for target,v in baseline.items():
            if not v["passes_accuracy"]:
                continue
            reviewed=count_to_recall(y,np.concatenate(scores[target]),combined)
            options.append(dict(screen_model=name,ranking_model=target,probability_mass=rate,
                minimum_per_origin=lower,review_at_80=reviewed,reduction=old/reviewed if reviewed else 0,
                coverage_by_protein=by_protein,retained=int(combined.sum())))
    if not options:
        raise RuntimeError("No screen satisfied the validation coverage guard")
    best=max(options,key=lambda r:(r["reduction"],-r["retained"]))
    dump(folder/"validation.json",dict(trials=options,definitions=definitions,base=baseline))
    dump(folder/"selection.json",dict(name="T1I971",**best))
    cohort,values,_=setup("historical")
    kept=[mass_screen(q,p,best["probability_mass"],best["minimum_per_origin"])
          for q,p in zip(cohort,values[best["screen_model"]])]
    report=test_report([dict(q,old=q["trial38"]) for q in cohort],
                       values[best["ranking_model"]],(None,None),kept)
    dump(folder/"historical.json",report)
    if best["reduction"]>=WORK_REDUCTION and not (OUT/"final.json").exists():
        cohort,values,_=setup("test")
        kept=[mass_screen(q,p,best["probability_mass"],best["minimum_per_origin"])
              for q,p in zip(cohort,values[best["screen_model"]])]
        dump(OUT/"final.json",test_report(cohort,values[best["ranking_model"]],(None,None),kept))
    print("MASS_SCREEN",len(options),best,report["screens"][0],flush=True)


if __name__=="__main__":
    main()
