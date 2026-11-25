"""Cache row-aligned frozen T1I2007 probabilities for the ROD follow-up."""

import numpy as np
import torch

from .frontends import data
from .ga_static_offset import TRAIN_GROUPS, VALID
from . import rod_scratch50 as pilot
from .rod_scratch240 import OUT


def main():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    (x,_,_,_,o,n),(v,_,_,_,vo,vn,_,_)=pilot.pool()
    yp,y=pilot.candidates(x,n,o)
    vp,vy=pilot.candidates(v,vn,vo)
    sets=[("pool",n,o,yp,y),("original-validation",vn,vo,vp,vy)]
    for tag,(a,_,_,t,g) in pilot.load_test():
        p,b=pilot.candidates(a,g,t)
        sets.append((tag,g,t,p,b))
    names=set(n)|set(vn)
    old=[tuple(group) for group in (*TRAIN_GROUPS,VALID) if names.intersection(group)]
    other=sorted(names-set().union(*map(set,old)))
    rosters=old+[tuple(other[i:i+5]) for i in range(0,len(other),5)]
    rosters.extend(tuple(dict.fromkeys(g)) for _,g,_,_,_ in sets[2:])
    by_record={}
    wanted={(name,int(origin)) for _,g,t,_,_ in sets for name,origin in zip(g,t)}
    for roster in rosters:
        print("Frozen replay",roster,flush=True)
        parts,_,prob=data(roster)
        offset=0
        for part in parts:
            end=offset+len(part["y"])
            if part["replica"]==1:
                name=part["protein"]
                for origin in np.unique(part["origin"]):
                    key=name,int(origin)
                    if key in wanted:
                        mask=part["origin"]==origin
                        by_record[key]=(part["pair"][mask],part["y"][mask],prob[offset:end][mask])
            offset=end
    result={}
    for tag,groups,origins,pairs,labels in sets:
        p=np.full(len(labels), np.nan)
        for name in np.unique(groups):
            for origin in np.unique(origins[groups==name]):
                mask=(groups==name)&(origins==origin)
                a,b,q=by_record[name,int(origin)]
                np.testing.assert_array_equal(a,pairs[mask])
                np.testing.assert_array_equal(b,labels[mask])
                p[mask]=q
        assert np.isfinite(p).all()
        result[tag]=p
    np.savez_compressed(OUT/"frozen-aligned.npz", **result)
    print("Frozen scores matched", {k:len(v) for k,v in result.items()},flush=True)


if __name__=="__main__":
    main()
