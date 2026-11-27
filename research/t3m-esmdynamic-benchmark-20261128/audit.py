"""Audit MolCasta supervised split; leave the ESMDynamic audit open without its inventories."""
import argparse
import json
from pathlib import Path

from Bio.Align import PairwiseAligner
from Bio.SeqUtils import seq1
import numpy as np


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("base_cache",type=Path)
    cli.add_argument("cases",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    aln=PairwiseAligner(mode="global",match_score=2,mismatch_score=-1,
                       open_gap_score=-4,extend_gap_score=-.5)
    references={}
    for split in ("train","val"):
        references[split]={}
        for path in sorted((args.base_cache/split).glob("*.npz")):
            with np.load(path,allow_pickle=True) as z:
                names=z["resnames"]
                letters="".join(seq1(str(n),custom_map={"HSD":"H","HSE":"H","HSP":"H"}) for n in names)
            references[split][path.stem]=letters
    if [len(references[k]) for k in ("train","val")] != [225,28]:
        raise ValueError("Reference counts disagree with the model release")
    result={}
    for src in sorted(args.cases.glob("*/source.json")):
        seq=json.loads(src.read_text())["sequence"]
        ranking=[]
        for split,proteins in references.items():
            for name,ref in proteins.items():
                alignment=aln.align(seq,ref)[0]
                ident=int(alignment.counts().identities)
                ranking.append({"id":name,"split":split,"identity_per_shorter_length":ident/min(len(seq),len(ref)),
                                "identity_per_alignment_column":ident/alignment.length,
                                "exact_or_subsequence":seq in ref or ref in seq})
        ranking.sort(key=lambda row:row["identity_per_shorter_length"],reverse=True)
        result[src.parent.name]={"nearest":ranking[:5],
              "max_by_alignment_columns":max(ranking,key=lambda row:row["identity_per_alignment_column"]),
              "exact_or_subsequence_matches":[row for row in ranking if row["exact_or_subsequence"]]}
    record={"molcasta_counts":{k:len(v) for k,v in references.items()},
            "alignment":"Global Needleman-Wunsch with affine gaps. No exclusion implied by this diagnostic alone.",
            "molcasta":result,"esmdynamic":{"status":"unverified: official supervised split archives unavailable"},
            "foundation_pretraining":"not certified: complete source inventories not audited"}
    args.out.write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    main()
