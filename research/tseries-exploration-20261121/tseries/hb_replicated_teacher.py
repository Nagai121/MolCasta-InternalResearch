"""Add empirical soft targets for common origins of independent replicas."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from .data import REPLICAS, TRAIN, VALIDATION, cell, frame, inputs, registry, topology, trajectory
from .features import _mic
from .hb_cloud import add_cloud, cloud
from .hb_directional import add_directional, directional_features
from .hb_local_geometry import origin_features
from .hb_occupied import add_occupied, occupied
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, RUNS, explore, load
from .models import load_cpu
from .search_events import EXTRA_TRAINING, dump


def replicated_origin(protein,baseline):
    reg=registry(ROOT,protein)
    ids=[trajectory(protein,r) for r in REPLICAS]
    blocks=[next(reg.blocks(tid,start=0,stop=11,chunk_frames=11)) for tid in ids]
    reference=blocks[0]
    atoms=[reg.atoms(tid).to_pydict() for tid in ids]
    keys=("name","residue_index","residue_name","element")
    if not all(all(table[key]==atoms[0][key] for key in keys) for table in atoms[1:]):
        raise ValueError(f"Starting atom order differs across replicas for {protein}")
    if not all(np.array_equal(other.positions[0],reference.positions[0]) and
               np.array_equal(other.box[0],reference.box[0]) for other in blocks[1:]):
        raise ValueError(f"Starting protein structure differs across replicas for {protein}")
    topo=topology(atoms[0])
    position,box=reference.positions[0],cell(reference.box[0])
    pair,base,_,_=frame(position,box,topo,8.)
    keep=pair[:,2]<=6.0
    pair,base=pair[keep],base[keep]
    a,b=pair[:,:2].astype(np.intp).T
    y=[]
    for block in blocks:
        if not np.isclose(block.time[10]-block.time[0],1000,atol=.01,rtol=0):
            raise ValueError(f"Unexpected prediction grid for {protein}")
        d=_mic(block.positions[10,b]-block.positions[10,a],cell(block.box[10]))
        y.append(np.linalg.norm(d,axis=-1)<=3.5)
    mean=np.mean(y,axis=0,dtype=np.float32)
    meta,predict=baseline
    previous=predict(inputs(pair,base,meta["width"],meta["representation"]))
    return dict(pair=pair,base=base,old=previous,y=y[0],training_soft_label=mean,
                ends=np.array([len(pair)]),protein=protein,
                local=origin_features(position,box,pair,base,topo),
                directional=directional_features(position,box,pair,topo[0]),
                cloud=cloud(position,box,pair,topo[3]),occupied=occupied(position,box,pair,topo))


def main():
    panels=(OUT/"diverse_training_panel.json",OUT/"volume_training_panel.json")
    extra=tuple(p for path in panels for p in json.loads(path.read_text(encoding="utf-8"))["proteins"])
    base=load(TRAIN,25,geometry=True)
    former=load(EXTRA_TRAINING+ADDITIONAL_TRAINING,50,geometry=True)
    recent=load(extra,100,geometry=True)
    valid=load(VALIDATION,100,geometry=True)
    for parts,stride in ((base,25),(former,50),(recent,100),(valid,100)):
        for part in parts:
            add_cloud(part,stride)
            add_directional(part,stride)
            add_occupied(part,stride)
    regular=base+former+recent
    for part in regular:
        part["training_soft_label"]=part["y"].astype(np.float32)
        part["training_weight"]=np.ones(len(part["y"]),dtype=np.float32)
    baseline=load_cpu("T1I14",RUNS/"confirmation")
    panel=TRAIN+EXTRA_TRAINING+ADDITIONAL_TRAINING+extra
    with threadpool_limits(limits=1,user_api="blas"):
        initial=[replicated_origin(protein,baseline) for protein in panel]
    report={}
    for index,weight in enumerate((.75,2.),1421):
        train=regular+[dict(part,training_weight=np.full(len(part["y"]),weight,dtype=np.float32))
                       for part in initial]
        stage=f"replicated_teacher_{index}"
        config=(("xgb",118,"hb-origin-stacked-directional",False,6,1.),)
        explore(stage,config,index,train,valid)
        report[stage]=dict(base_rows=sum(len(p["y"]) for p in regular),
                           independent_origin_rows=sum(len(p["y"]) for p in initial),
                           effective_positive_mass=sum(float(p["training_soft_label"].sum()) for p in initial),
                           origin_row_weight=weight,training_proteins=panel)
    dump(OUT/"replicated_teacher.json",report)


if __name__=="__main__":
    main()
