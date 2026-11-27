"""Fetch and verify the public Fs peptide benchmark files listed by Figshare."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent / "fs_input"


def fetch(item):
    target = ROOT / item["name"]
    verify = item.get("computed_md5") or item.get("supplied_md5")
    if target.exists() and target.stat().st_size == item["size"]:
        with target.open("rb") as src:
            if hashlib.file_digest(src,"md5").hexdigest() == verify:
                return target.name
    temporary = target.with_suffix(target.suffix+".partial")
    subprocess.run(["curl.exe","-fsSL","--retry","2","--max-time","150",
                    item["download_url"],"-o",str(temporary)],check=True)
    with temporary.open("rb") as src:
        checksum=hashlib.file_digest(src,"md5").hexdigest()
    if temporary.stat().st_size!=item["size"] or checksum!=verify:
        raise ValueError(f"Invalid {temporary.name}: {checksum}")
    temporary.replace(target)
    print(target.name,flush=True)
    return target.name


def main():
    ROOT.mkdir(exist_ok=True)
    info=json.loads(subprocess.check_output(
        ["curl.exe","-fsSL","--max-time","25","https://api.figshare.com/v2/articles/1030363"]))
    files=[item for item in info["files"]
           if item["name"].endswith(".xtc") or item["name"]=="fs-peptide.pdb"]
    assert len(files)==29
    (ROOT/"manifest.json").write_text(json.dumps(files,indent=2)+"\n")
    with ThreadPoolExecutor(max_workers=14) as executor:
        print("Verified",len(list(executor.map(fetch,files))),"files",flush=True)


if __name__=="__main__":
    main()
