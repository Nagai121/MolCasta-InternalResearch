"""Extract only official ATLAS topology and R1 from preregistered archives."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("input",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--include",nargs="+")
    args=ap.parse_args()
    for archive in sorted(args.input.glob("*.zip")):
        name=archive.stem
        if args.include is not None and name not in args.include:
            continue
        unpacked=args.input/name
        unpacked.mkdir(exist_ok=True)
        out=args.out/name
        with ZipFile(archive) as z:
            f={}
            for filename in (name+".pdb",name+"_R1.xtc"):
                matches=[member for member in z.namelist() if Path(member).name==filename]
                if len(matches)!=1:
                    raise ValueError(f"Expected one {filename} in {archive}")
                f[filename]=unpacked/filename
                with z.open(matches[0]) as source, f[filename].open("wb") as dest:
                    shutil.copyfileobj(source,dest)
        subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("prepare.py")),
                        *(str(x) for x in f.values()),str(out),"--times","1","5","10","30","50","90"],
                       check=True)
        desc=out/"source.json"
        record=json.loads(desc.read_text())
        with archive.open("rb") as h:
            record["atlas_analysis_zip_sha256"]=file_digest(h,"sha256").hexdigest()
        record["atlas_analysis_url"]="https://www.dsimb.inserm.fr/ATLAS/api/ATLAS/analysis/"+name
        desc.write_text(json.dumps(record,indent=2)+"\n")
        print("Prepared",name,flush=True)


if __name__=="__main__":
    main()
