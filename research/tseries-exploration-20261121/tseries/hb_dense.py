"""Repeat the strongest origin-only families with denser training origins."""
import json

from .data import TRAIN, VALIDATION
from .hb_single_structure import OUT, explore, key, load
from .search_events import EXTRA_TRAINING


def main():
    records = {}
    for stage in ("basic","geometry","refine","ranking","flexibility"):
        path = OUT/stage/"validation.json"
        records.update(json.loads(path.read_text()))
    by_representation = {}
    for row in sorted(records.values(),key=key,reverse=True):
        cfg=row["config"]
        if cfg[0].startswith("xgb") and cfg[0]!="xgb-rank":
            by_representation.setdefault(cfg[2],cfg)
    selected=tuple(by_representation.values())
    train=load(TRAIN,10,True,True)+load(EXTRA_TRAINING,25,True,True)
    valid=load(VALIDATION,100,geometry=True)
    if any(cfg[2]=="hb-origin-flexibility" for cfg in selected):
        from .hb_flexibility import add_flexibility
        for parts,stride in ((train[:12],10),(train[12:],25),(valid,100)):
            for part in parts:
                add_flexibility(part,stride)
    print("DENSE ORIGIN DATA",sum(len(p["y"]) for p in train),flush=True)
    explore("dense",selected,641,train,valid)


if __name__=="__main__":
    main()
