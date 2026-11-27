"""Read published ESMDynamic-v2 split IDs and sequence representatives in-place."""
import argparse
import io
import json
from pathlib import Path
import tarfile
import zipfile

from Bio.Align import PairwiseAligner
import numpy as np


def load_reference(where, name):
    prefix = "rcsb/" if name == "rcsb" else ""
    archive_name = prefix + ("rcsb.tar.gz" if name == "rcsb" else "mdcath.tar.xz")
    references = {}
    with zipfile.ZipFile(where/f"{name}.zip") as z:
        splits = {split:set(z.read(f"{prefix}{split}.csv").decode().split())
                  for split in ("train", "val", "test")}
        wanted = splits["train"] | splits["val"]
        with z.open(archive_name) as f, tarfile.open(fileobj=f, mode="r|*") as t:
            for entry in t:
                path = Path(entry.name)
                member_id = path.parent.name if name=="rcsb" else path.stem
                if not entry.isfile() or member_id not in wanted:
                    continue
                if name=="rcsb" and path.name=="consensus.fasta":
                    lines = t.extractfile(entry).read().decode().splitlines()
                    references[member_id]="".join(line.strip() for line in lines if not line.startswith(">"))
                elif name=="mdcath" and path.suffix==".npz":
                    with np.load(io.BytesIO(t.extractfile(entry).read()), allow_pickle=False) as data:
                        references[member_id]=str(data["seq"].item())
    return splits, wanted, references


def audit(seq, references, aln, query_id):
    hits, suspects = [], []
    target_pdb = query_id[:4].lower() if "_" in query_id else None
    pdb_hits=[]
    for ident, ref in references.items():
        if target_pdb is not None and ident[:4].lower() == target_pdb:
            pdb_hits.append(ident)
        a=aln.align(seq,ref)[0]
        ident_count=a.counts().identities
        fraction=ident_count/a.length
        aligned_coverage=min(1.,min(len(seq),len(ref))/max(len(seq),len(ref)))
        record={"id":ident,"identity_in_global_alignment":fraction,"length_ratio":aligned_coverage}
        if seq in ref or ref in seq:
            hits.append(record)
        if fraction>=.20:
            suspects.append(record)
    return {"contains_or_contained":hits,"same_pdb_prefix":pdb_hits,
            "matches_ge_20_percent":len(suspects),
            "best_ge_20_percent":sorted(suspects,key=lambda r:r["identity_in_global_alignment"],reverse=True)[:10]}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("archives",type=Path)
    ap.add_argument("cases",type=Path,nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    aligner=PairwiseAligner(mode="global",match_score=2,mismatch_score=-1,
                           open_gap_score=-4,extend_gap_score=-.5)
    cases={}
    for folder in args.cases:
        for f in folder.glob("*/source.json"):
            cases[f.parent.name]=json.loads(f.read_text())["sequence"]
    result={"scope":"Supervised mdCATH domain sequences and RCSB cluster consensus sequences. RCSB member sequences and ESM foundation pretraining are outside this audit.","datasets":{}}
    for name in ("rcsb","mdcath"):
        splits,wanted,references=load_reference(args.archives, name)
        print(name,"sequences",len(references),"expected",len(wanted),flush=True)
        findings={}
        for query,seq in cases.items():
            findings[query]=audit(seq,references,aligner,query)
            print(name,query,findings[query]["matches_ge_20_percent"],len(findings[query]["contains_or_contained"]),flush=True)
        result["datasets"][name]={"published_split_counts":{k:len(v) for k,v in splits.items()},
            "sequence_representatives_found":len(references),"expected_train_val":len(wanted),
            "cases":findings}
        args.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
