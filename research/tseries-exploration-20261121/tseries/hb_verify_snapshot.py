"""Verify a frozen structural blend from one CPU snapshot."""
import argparse
import json
import os

import numpy as np
from threadpoolctl import threadpool_limits

from .data import cell, frame, inputs, registry, topology, trajectory
from .hb_atom_stiffness import add_stiffness, stiffness
from .hb_cloud import add_cloud, cloud
from .hb_directional import add_directional, directional_features
from .hb_ensemble_calibration import component_representations
from .hb_local_geometry import add_geometry, origin_features
from .hb_occupied import add_occupied, occupied
from .hb_peptide_motion import add_peptide_motion, peptide_motion
from .hb_single_structure import OUT, PROTEIN, ROOT, RUNS, load, predict
from .hb_torsional import add_torsional, torsional
from .models import load_cpu
from .search_events import dump


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    args=parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="-1":
        parser.error("Set CUDA_VISIBLE_DEVICES=-1 before running this verification")
    archive=OUT/"selections"/args.model
    selected=json.loads((archive/"selection.json").read_text(encoding="utf-8"))
    weights={name:weight for name,weight in selected["weights"].items() if weight}
    records={}
    for folder in OUT.iterdir():
        path=folder/"validation.json"
        if not (folder/"selection.json").is_file() or not path.is_file():
            continue
        reports=json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(reports,dict):
            continue
        for name in weights.keys() & reports.keys():
            row=reports[name]
            if not isinstance(row,dict) or "config" not in row or "fit" not in row:
                continue
            rep=row["config"][2]
            if rep not in ("hb-origin-environment","hb-origin-directional","hb-origin-cloud",
                           "hb-origin-occupied","hb-origin-stiffness","hb-origin-context",
                           "hb-origin-calibration","hb-origin-torsional","hb-origin-explicit",
                           "hb-origin-peptide") and not rep.startswith("hb-origin-stacked-"):
                raise ValueError(f"Unsupported snapshot representation for {name}")
            records[name]=(folder,row)
    if records.keys()!=weights.keys():
        raise ValueError("Missing active checkpoint records")
    cached=load((PROTEIN,),25)[0]
    start=int(cached["origin"][0])
    end=int(cached["ends"][0])
    replica=cached["replica"]
    tid=trajectory(PROTEIN,replica)
    reg=registry(ROOT,PROTEIN)
    topo=topology(reg.atoms(tid).to_pydict())
    snapshot=next(reg.blocks(tid,start=start,stop=start+1))
    assert len(snapshot.positions)==1
    position=snapshot.positions[0]
    box=cell(snapshot.box[0])
    pair,base,_,_=frame(position,box,topo,8.0)
    keep=pair[:,2]<=6.0
    pair,base=pair[keep],base[keep]
    assert np.array_equal(pair,cached["pair"][:end])
    with threadpool_limits(limits=1,user_api="blas"):
        direct=dict(pair=pair,base=base,local=origin_features(position,box,pair,base,topo),
                    directional=directional_features(position,box,pair,topo[0]),ends=np.array([end]))
    metadata,baseline=load_cpu("T1I14",RUNS/"confirmation")
    direct["old"]=baseline(inputs(pair,base,metadata["width"],metadata["representation"]))
    add_geometry(cached,25)
    add_directional(cached,25)
    reference={name:cached[name][:end] for name in ("pair","base","local","directional","old")}
    representations=set().union(*(component_representations(folder,row) for folder,row in records.values()))
    stacked=any(rep.startswith("hb-origin-stacked-") for rep in representations)
    if stacked or "hb-origin-cloud" in representations:
        direct["cloud"]=cloud(position,box,pair,topo[3])
        add_cloud(cached,25)
        reference["cloud"]=cached["cloud"][:end]
    if stacked or "hb-origin-occupied" in representations:
        direct["occupied"]=occupied(position,box,pair,topo)
        add_occupied(cached,25)
        reference["occupied"]=cached["occupied"][:end]
    if "hb-origin-stiffness" in representations:
        direct["stiffness"]=stiffness(position,box,pair,topo)
        add_stiffness(cached,25)
        reference["stiffness"]=cached["stiffness"][:end]
    if "hb-origin-torsional" in representations:
        direct["torsional"]=torsional(position,box,pair,topo)
        add_torsional(cached,25)
        reference["torsional"]=cached["torsional"][:end]
    if representations & {"hb-origin-explicit","hb-origin-stacked-explicit"}:
        from .hb_explicit_hydrogen import add_explicit, open_explicit
        with open_explicit(reg,PROTEIN,replica) as read:
            direct["explicit"]=read(start,snapshot,pair)
        add_explicit(cached,25)
        reference["explicit"]=cached["explicit"][:end]
    if "hb-origin-peptide" in representations:
        direct["peptide"]=peptide_motion(position,box,pair,topo)
        add_peptide_motion(cached,25)
        reference["peptide"]=cached["peptide"][:end]
    reference["ends"]=direct["ends"]
    measured={}
    for name,weight in weights.items():
        fresh=predict([direct],*records[name])[0]
        existing=predict([reference],*records[name])[0]
        np.testing.assert_array_equal(fresh,existing)
        measured[name]=dict(weight=weight,maximum_absolute_error=float(np.max(abs(fresh-existing))))
    report=dict(model=args.model,device="cpu",protein=PROTEIN,replica=replica,
                frames_read_for_inference=1,origin=start,candidates=end,components=measured)
    dump(archive/"snapshot_verification.json",report)
    print(report)


if __name__=="__main__":
    main()
