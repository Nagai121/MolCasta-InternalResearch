"""Read published ESMDynamic-v2 split IDs and sequence representatives in-place."""
import argparse
import io
import json
from pathlib import Path
import tarfile
import re
import shutil
import subprocess
import tempfile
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
        if name == "rcsb":
            with tempfile.TemporaryDirectory() as tmp:
                tar_path = Path(tmp)/"rcsb.tar.gz"
                with z.open(archive_name) as source, tar_path.open("wb") as target:
                    shutil.copyfileobj(source,target,8*1024*1024)
                bundle=subprocess.check_output(
                    ["tar","-xOf",str(tar_path),"--include","*/consensus.fasta"])
            for fasta in bundle.split(b">"):
                header, _, seq=fasta.partition(b"\n")
                match=re.match(rb"RCSB_SEQ_ALIGNMENT_(\d+)_",header)
                if match:
                    ident=match[1].decode().zfill(8)
                    if ident in wanted:
                        references[ident]=b"".join(seq.split()).decode()
            if len(references) != len(wanted):
                raise ValueError(f"RCSB split coverage {len(references)}/{len(wanted)}")
            return splits,wanted,references
        with z.open(archive_name) as f, tarfile.open(fileobj=f, mode="r|*", bufsize=1024*1024) as t:
            for entry in t:
                path = Path(entry.name)
                member_id = path.parent.name if name=="rcsb" else path.stem
                if not entry.isfile() or member_id not in wanted:
                    continue
                if path.suffix==".npz":
                    with np.load(io.BytesIO(t.extractfile(entry).read()), allow_pickle=False) as data:
                        references[member_id]=str(data["seq"].item())
    return splits, wanted, references


def audit(seq, references, aln, query_id, exact_only):
    hits, suspects = [], []
    target_pdb = query_id[:4].lower() if "_" in query_id else None
    pdb_hits=[]
    for ident, ref in references.items():
        if target_pdb is not None and ident[:4].lower() == target_pdb:
            pdb_hits.append(ident)
        is_contained=seq in ref or ref in seq
        if exact_only and not is_contained:
            continue
        a=aln.align(seq,ref)[0]
        ident_count=a.counts().identities
        fraction=ident_count/a.length
        aligned_coverage=min(1.,min(len(seq),len(ref))/max(len(seq),len(ref)))
        record={"id":ident,"identity_in_global_alignment":fraction,"length_ratio":aligned_coverage}
        if is_contained:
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
    ap.add_argument("--datasets",choices=("rcsb","mdcath"),nargs="+",default=("rcsb","mdcath"))
    ap.add_argument("--exact-only",action="store_true")
    ap.add_argument("--include",nargs="+")
    args=ap.parse_args()
    aligner=PairwiseAligner(mode="global",match_score=2,mismatch_score=-1,
                           open_gap_score=-4,extend_gap_score=-.5)
    cases={}
    for folder in args.cases:
        for f in folder.glob("*/source.json"):
            if args.include is None or f.parent.name in args.include:
                cases[f.parent.name]=json.loads(f.read_text())["sequence"]
    result={"exact_only":args.exact_only,"scope":"Supervised mdCATH domain sequences and RCSB cluster consensus sequences. RCSB member sequences and ESM foundation pretraining are outside this audit.","datasets":{}}
    for name in args.datasets:
        splits,wanted,references=load_reference(args.archives, name)
        print(name,"sequences",len(references),"expected",len(wanted),flush=True)
        findings={}
        for query,seq in cases.items():
            findings[query]=audit(seq,references,aligner,query,args.exact_only)
            print(name,query,findings[query]["matches_ge_20_percent"],len(findings[query]["contains_or_contained"]),flush=True)
        result["datasets"][name]={"published_split_counts":{k:len(v) for k,v in splits.items()},
            "sequence_representatives_found":len(references),"expected_train_val":len(wanted),
            "cases":findings}
        args.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
