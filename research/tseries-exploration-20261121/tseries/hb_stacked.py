"""Fit one selector to complementary single-frame feature blocks."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from .data import TRAIN, VALIDATION
from .hb_cloud import add_cloud
from .hb_directional import add_directional
from .hb_occupied import add_occupied
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, explore, load
from .search_events import EXTRA_TRAINING


def main():
    parser=argparse.ArgumentParser()
    size=parser.add_mutually_exclusive_group()
    size.add_argument("--volume",action="store_true")
    size.add_argument("--volume-96",action="store_true")
    size.add_argument("--volume-128",action="store_true")
    size.add_argument("--dense-origins",action="store_true")
    size.add_argument("--explicit",action="store_true")
    args=parser.parse_args()
    panel=json.loads((OUT/"diverse_training_panel.json").read_text(encoding="utf-8"))["proteins"]
    if args.volume or args.volume_96 or args.volume_128:
        panel+=json.loads((OUT/"volume_training_panel.json").read_text(encoding="utf-8"))["proteins"]
    if args.volume_96 or args.volume_128:
        panel+=json.loads((OUT/"volume_96_training_panel.json").read_text(encoding="utf-8"))["proteins"]
    if args.volume_128:
        panel+=json.loads((OUT/"volume_128_training_panel.json").read_text(encoding="utf-8"))["proteins"]
    basic=load(TRAIN,25,geometry=True)
    middle=load(EXTRA_TRAINING+ADDITIONAL_TRAINING,50,geometry=True)
    late=load(panel,100,geometry=True)
    valid=load(VALIDATION,100,geometry=True)
    dense=[]
    if args.dense_origins:
        expanded=json.loads((OUT/"volume_training_panel.json").read_text(encoding="utf-8"))["proteins"]
        dense=load(expanded,50,geometry=True)

    def prepare(part,stride):
        add_cloud(part,stride)
        add_occupied(part,stride)
        add_directional(part,stride)
        if args.explicit:
            from .hb_explicit_hydrogen import add_explicit
            add_explicit(part,stride)

    groups=((basic,25),(middle+dense,50),(late,100),(valid,100))
    with ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(prepare,part,stride) for parts,stride in groups for part in parts]
        for job in jobs:
            job.result()
    configs=(("xgb",118,"hb-origin-stacked-directional",False,6,1.),
             ("xgb",166,"hb-origin-stacked-occupied",False,5,1.),
             ("xgb",166,"hb-origin-stacked-cloud",True,5,1.))
    stage,start=("stacked_volume",1281) if args.volume else ("stacked",1271)
    if args.volume_96:
        stage,start="stacked_volume_96",1301
    if args.volume_128:
        stage,start="stacked_volume_128",1441
        configs=configs[:2]
    if args.dense_origins:
        stage,start="stacked_dense_origins",1361
        configs=configs[:2]
    if args.explicit:
        stage,start="stacked_explicit",1431
        configs=(("xgb",118,"hb-origin-stacked-explicit",False,6,1.),
                 ("xgb",166,"hb-origin-stacked-explicit",False,5,1.))
    explore(stage,configs,start,basic+middle+late+dense,valid)


if __name__=="__main__":
    main()
