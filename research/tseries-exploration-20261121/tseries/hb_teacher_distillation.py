"""Train an origin-only selector with out-of-protein trajectory teacher labels."""
import argparse
import hashlib
import json

import numpy as np

from .data import HISTORICAL, TEST, TRAIN, VALIDATION
from .hb_cloud import add_cloud
from .hb_directional import add_directional
from .hb_history import load as load_teacher_rows
from .hb_occupied import add_occupied
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load
from .search_events import EXTRA_TRAINING, cpu_predict, dump, fit, view


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--volume",action="store_true")
    args=parser.parse_args()
    panel=tuple(json.loads((OUT/"diverse_training_panel.json").read_text(encoding="utf-8"))["proteins"])
    if args.volume:
        panel+=tuple(json.loads((OUT/"volume_training_panel.json").read_text(encoding="utf-8"))["proteins"])
    protocols=((TRAIN,25),(EXTRA_TRAINING+ADDITIONAL_TRAINING,50),(panel,100))
    proteins=tuple(protein for names,_ in protocols for protein in names)
    if set(proteins)&set(VALIDATION+TEST+HISTORICAL):
        raise ValueError("Trajectory teacher is restricted to the fitting panel")
    static=[]
    temporal=[]
    for names,stride in protocols:
        current=load(names,stride,geometry=True)
        teacher=load_teacher_rows(names,stride)
        for part,old in zip(current,teacher,strict=True):
            if (part["protein"]!=old["protein"] or not np.array_equal(part["pair"],old["pair"])
                    or not np.array_equal(part["y"],old["y"]) or not np.array_equal(part["ends"],old["ends"])):
                raise ValueError("Out-of-protein teacher rows do not align with student rows")
            add_cloud(part,stride)
            add_directional(part,stride)
            add_occupied(part,stride)
        static.extend(current)
        temporal.extend(teacher)
    valid=load(VALIDATION,100,geometry=True)
    for part in valid:
        add_cloud(part,100)
        add_directional(part,100)
        add_occupied(part,100)
    directory=OUT/("teacher_distillation_volume" if args.volume else "teacher_distillation")
    directory.mkdir(exist_ok=True)
    names=sorted(proteins,key=lambda name:hashlib.sha256(name.encode()).digest())
    cfg=("xgb",118,"hb-dynamics",False,6,1.)
    generated=[None]*len(static)
    manifest={}
    start=1471 if args.volume else 1461
    for fold in range(2):
        hidden=set(names[fold::2])
        training=[part for part in temporal if part["protein"] not in hidden]
        record=fit(f"T1I{start+3+fold}",directory,training,cfg)
        runner=cpu_predict(directory/record["checkpoint"],cfg)
        for index,part in enumerate(temporal):
            if part["protein"] in hidden:
                generated[index]=runner(view(part,cfg))
        manifest[str(fold)]=dict(fit=record,teacher_training=sorted(set(names)-hidden),
                                 student_label_proteins=sorted(hidden))
    if any(value is None for value in generated):
        raise ValueError("The trajectory teacher did not cover every student row")
    del temporal
    dump(directory/"teacher_folds.json",manifest)
    for index,ratio in enumerate((.15,.35,.60),start):
        for part,soft in zip(static,generated):
            part["training_soft_label"]=(1-ratio)*part["y"]+ratio*soft
        stage=f"distilled_trajectory_{index}"
        student=(("xgb",118,"hb-origin-stacked-directional",False,6,1.),)
        explore(stage,student,index,static,valid)
        dump(OUT/stage/"teacher_weight.json",dict(weight=ratio,teacher_folds=f"../{directory.name}/teacher_folds.json"))


if __name__=="__main__":
    main()
