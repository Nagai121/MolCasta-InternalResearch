"""Test protein-balanced learning on expanded training panels."""
import argparse
import json
from collections import Counter

import numpy as np

from .data import TRAIN, VALIDATION
from .hb_directional import add_directional
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load
from .search_events import EXTRA_TRAINING


def main():
    parser=argparse.ArgumentParser()
    size=parser.add_mutually_exclusive_group()
    size.add_argument("--volume",action="store_true")
    size.add_argument("--volume-96",action="store_true")
    args=parser.parse_args()
    expanded=json.loads((OUT/"diverse_training_panel.json").read_text())["proteins"]
    if args.volume or args.volume_96:
        expanded+=json.loads((OUT/"volume_training_panel.json").read_text())["proteins"]
    if args.volume_96:
        expanded+=json.loads((OUT/"volume_96_training_panel.json").read_text())["proteins"]
    early=load(TRAIN,25,True,True)
    middle=load(EXTRA_TRAINING+ADDITIONAL_TRAINING,50,True,True)
    recent=load(expanded,100,True,True)
    valid=load(VALIDATION,100,geometry=True)
    groups=((early,25),(middle,50),(recent,100),(valid,100))
    for parts,stride in groups:
        for p in parts:
            add_directional(p,stride)
    train=early+middle+recent
    counts=Counter()
    for p in train: counts[p["protein"]]+=len(p["y"])
    midpoint=float(np.median(list(counts.values())))
    for p in train:
        # Label-independent weights retain a proper probability target.
        base=np.clip(np.sqrt(midpoint/counts[p["protein"]]),.45,2)
        d=p["base"][:,0]
        band=np.where(d<4.1,1.4,np.where(d<5.,1.,.70))
        p["training_weight"]=(base*band).astype(np.float32)
    config=(
        ("xgb",118,"hb-origin-environment",False,6,1.),
        ("xgb",166,"hb-origin-environment",False,6,1.),
        ("xgb",118,"hb-origin-directional",False,5,1.),
        ("xgb",166,"hb-origin-directional",True,6,1.),
        ("xgb-soft-tune-0.15-0.2-320-local",118,"hb-origin-directional",False,5,1.),
        ("xgb",142,"hb-origin-competition",True,5,1.),
    )
    stage,start=("balanced_volume",1111) if args.volume else ("balanced",941)
    if args.volume_96:
        stage,start="balanced_volume_96",1171
    explore(stage,config,start,train,valid)


if __name__=="__main__":
    main()
