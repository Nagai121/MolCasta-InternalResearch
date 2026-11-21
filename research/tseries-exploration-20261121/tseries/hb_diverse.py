"""Expand training with a structure-stratified panel, preserving the existing holdouts."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .audit_split import similarity
from .data import PANELS, TRAIN, VALIDATION, acquire
from .hb_directional import add_directional
from .hb_single_structure import ADDITIONAL_TRAINING, OUT, ROOT, explore, load
from .search_events import EXTRA_TRAINING, dump

GROUPS = ("Mainly Alpha","Mainly Beta","Alpha Beta","Few Secondary Structures")


def select_catalog():
    candidate=OUT/"diverse_training_panel.json"
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))["proteins"]
    with Path("atlas-info.tsv").open(encoding="utf-8") as handle:
        rows={r["PDB"]:r for r in csv.DictReader(handle,delimiter="\t")}
    frozen=TRAIN+EXTRA_TRAINING+ADDITIONAL_TRAINING+PANELS["validation"]+PANELS["test"]+PANELS["historical"]
    used={rows[p]["UniProt"] for p in frozen}
    selected={}
    for group in GROUPS:
        allowed=(group,"Special") if group=="Few Secondary Structures" else (group,)
        candidates=[r for r in rows.values() if r["non_redundant_protein"]=="True"
                    and r["CATH_class"].strip('"') in allowed and 65<=int(r["length"])<=125
                    and r["UniProt"] not in used and r["UniProt"] not in ("","-")
                    and not any(t in r["protein_name"].lower() for t in ("toxin","effector"))
                    and "virus" not in r["organism"].lower()]
        candidates.sort(key=lambda r:(r["CATH_class"].strip('"')!=group,
                                      abs(int(r["length"])-90),r["PDB"]))
        architectures=set()
        count=0
        for r in candidates:
            identifier=r["PDB"]
            if identifier in frozen or identifier in selected or r["UniProt"] in used:
                continue
            by=tuple(frozen)+tuple(selected)
            measured={q:similarity(r["sequence"],rows[q]["sequence"])["identity_over_shorter"] for q in by}
            if max(measured.values())>.30:
                continue
            name=r["CATH_architecture"]
            if name in architectures and group!="Few Secondary Structures" and count<2:
                continue
            selected[identifier]=dict(uniprot=r["UniProt"],structure_class=r["CATH_class"].strip('"'),
                architecture=name,residues=int(r["length"]),max_identity=max(measured.values()),
                closest=max(measured,key=measured.get))
            architectures.add(name)
            used.add(r["UniProt"])
            count+=1
            if count==4:
                break
        if count!=4:
            raise ValueError(f"Only {count} qualified training chains for {group}")
    dump(candidate,dict(proteins=list(selected),metadata=selected,
                        validation=PANELS["validation"],test=PANELS["test"]))
    return list(selected)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    args=parser.parse_args()
    chosen=select_catalog()
    print("SELECTED_TRAIN_ONLY",chosen,flush=True)
    if args.prepare:
        def get(name):
            acquire(ROOT,name)
            print("DIVERSE_ACQUIRED",name,flush=True)
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(get,chosen))
    base=load(TRAIN,25,True,True)
    former=load(EXTRA_TRAINING+ADDITIONAL_TRAINING,50,True,True)
    new=load(chosen,100,True,True)
    valid=load(VALIDATION,100,geometry=True)
    for parts,stride in ((base,25),(former,50),(new,100),(valid,100)):
        with ThreadPoolExecutor(3) as pool:
            jobs=[pool.submit(add_directional,p,stride) for p in parts]
            for job in jobs: job.result()
    tests=tuple(("xgb",width,"hb-origin-"+rep,False,depth,1.)
                for width,rep,depth in ((118,"environment",6),(118,"directional",6),
                                        (166,"directional",5),(166,"environment",5)))
    print("DIVERSE_DATA",sum(len(p["y"]) for p in new),sum(len(p["y"]) for p in base+former+new),flush=True)
    explore("diverse",tests,901,base+former+new,valid)


if __name__=="__main__":
    main()
