"""Test larger, structurally varied training cohorts without changing inference."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .audit_split import similarity
from .data import PANELS, TRAIN, VALIDATION, acquire
from .hb_crossfit import add_union
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load
from .search_events import EXTRA_TRAINING, dump


def audit():
    with Path("atlas-info.tsv").open(encoding="utf-8") as source:
        catalog={row["PDB"]:row for row in csv.DictReader(source,delimiter="\t")}
    reference=tuple(dict.fromkeys(TRAIN+EXTRA_TRAINING+PANELS["validation"]+
                                  PANELS["test"]+PANELS["historical"]+ADDITIONAL_TRAINING))
    assert len({catalog[p]["UniProt"] for p in reference})==len(reference)
    report={}
    for name in ADDITIONAL_TRAINING:
        r=catalog[name]
        matches={p:similarity(r["sequence"],catalog[p]["sequence"])["identity_over_shorter"]
                 for p in reference if p!=name}
        report[name]=dict(uniprot=r["UniProt"],residues=int(r["length"]),
                          architecture=r["CATH_architecture"],identity=matches)
    dump(OUT/"expanded_training_audit.json",report)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args=parser.parse_args()
    audit()
    if args.prepare:
        with ThreadPoolExecutor(4) as executor:
            list(executor.map(lambda name: acquire(ROOT,name),ADDITIONAL_TRAINING))
    added=load(ADDITIONAL_TRAINING,50,True,True)
    train=load(TRAIN,25,True,True)
    previous=load(EXTRA_TRAINING,50,True,True)
    valid=load(VALIDATION,100,geometry=True)
    for parts,stride in ((train,25),(previous,50),(added,50),(valid,100)):
        add_union(parts,stride)
    print("COHORT_DATA",sum(len(p["y"]) for p in added),sum(len(p["y"]) for p in train+previous+added),flush=True)
    tests=(
        ("xgb",118,"hb-origin-environment",False,6,1.0),
        ("xgb",118,"hb-origin-directional",False,6,1.0),
        ("xgb",166,"hb-origin-union",False,5,1.0),
        ("xgb-soft-tune-0.15-0.25-320-local",118,"hb-origin-union",True,5,1.0),
        ("xgb-soft-tune-0.25-0.4-400-local",166,"hb-origin-directional",False,5,1.0),
        ("xgb",118,"hb-origin-union",True,6,1.0),
    )
    explore("cohort",tests,821,train+previous+added,valid)


if __name__=="__main__":
    main()
