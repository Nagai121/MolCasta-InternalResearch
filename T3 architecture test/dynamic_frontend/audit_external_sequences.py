"""Audit sequence separation of the external histories and ATLAS fitting panels."""
import csv
import json
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from Bio.Align import PairwiseAligner
from Bio.SeqUtils import seq1

from eval_fluc import ROOT
from research_history import DEST,eligible
from train_t3i0001 import PRIOR,roster


def extract(pdb):
    atoms=mda.Universe(str(pdb))
    return "".join(seq1(res.resname,custom_map={"HID":"H","HIE":"H","HIP":"H","CYX":"C"})
                   for res in atoms.residues if {"N","CA","C","O"}.issubset(set(res.atoms.names)))


def main():
    with (PRIOR/"atlas-info.tsv").open(encoding="utf-8") as stream:
        catalog={r["PDB"]:r["sequence"] for r in csv.DictReader(stream,delimiter="\t")}
    anchors=roster()
    history=eligible()
    panels={"t3_training":anchors["train"],"t3_validation":anchors["val"],
            "history_training":history["train"],"history_validation":history["validation"]}
    systems={"fs":ROOT/"fs_input/fs-peptide.pdb","bpti":ROOT/"bpti_input/run1.pdb"}
    for case in ("80","110","150"):
        result=json.loads((DEST/f"fluc_{case}_results.json").read_text())
        source=ROOT/f"fluc_input_{case}"
        from eval_fluc import find_topology
        track=next(source/t["track"] for t in result["tracks"] if "omitted" not in t)
        systems[f"flu_{case}"]=find_topology(sorted(source.glob("*.pdb")),track)
    aligner=PairwiseAligner(mode="global",match_score=2,mismatch_score=-1,
                           open_gap_score=-10,extend_gap_score=-1)
    output={}
    for system,pdb in systems.items():
        seq=extract(pdb)
        entry={"residues":len(seq),"same_sequence_or_subsequence":{},"closest_global":{}}
        for panel,names in panels.items():
            ranked=sorted(((aligner.align(seq,catalog[p])[0].counts().identities/min(len(seq),len(catalog[p])),p)
                           for p in names),reverse=True)
            entry["closest_global"][panel]=[{"pdb":p,"identity_over_shorter":float(value)}
                                            for value,p in ranked[:3]]
            entry["same_sequence_or_subsequence"][panel]=[p for p in names if seq in catalog[p] or catalog[p] in seq]
        output[system]=entry
        print(system,len(seq), {k:v[0] for k,v in entry["closest_global"].items()},flush=True)
    (DEST/"external_sequence_audit.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()
