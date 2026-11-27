"""Fetch published FLuc archives by range and verify the Zenodo MD5."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import shutil
import subprocess

CHECKSUMS = {"80": "853860d6037fe69eaf2d4b0d55fb1375",
             "110": "af4cf668baea0c8ecade1b1cb978956c",
             "150": "1bcb3bf6e18792688e9f6e477825f514"}
BASE = Path(__file__).resolve().parent


def md5(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest()


def fetch(construct):
    filename = f"FLuc_d4-{construct}.zip"
    fetch_archive(filename, f"https://zenodo.org/records/20836784/files/{filename}?download=1",
                  CHECKSUMS[construct])


def fetch_archive(filename, url, checksum):
    target = BASE / filename
    if target.exists() and md5(target) == checksum:
        print("Present and verified", filename, flush=True)
        return
    parts = BASE / (filename + ".parts")
    parts.mkdir(exist_ok=True)
    response = subprocess.check_output(
        ["curl.exe", "-fsSL", "--max-time", "30", "-D", "-", "-r", "0-0", url, "-o", "NUL"],
        text=True,
    )
    size = int(re.search(r"content-range: bytes 0-0/(\d+)", response, re.I)[1])
    part_size = 8 * 1024**2

    def run(start):
        end = min(start+part_size, size)-1
        path = parts / f"{start:09d}.bin"
        if not path.exists() or path.stat().st_size != end-start+1:
            subprocess.run(
                ["curl.exe", "-fsSL", "--retry", "3", "--retry-delay", "2", "--max-time", "120",
                 "-r", f"{start}-{end}", f"{url}&part={start}", "-o", str(path)], check=True,
            )
        if path.stat().st_size != end-start+1:
            raise ValueError(f"Invalid chunk length {path}")
        return path

    with ThreadPoolExecutor(max_workers=20) as executor:
        paths = list(executor.map(run, range(0, size, part_size)))
    temporary = target.with_suffix(".partial")
    with temporary.open("wb") as output:
        for path in paths:
            with path.open("rb") as src:
                shutil.copyfileobj(src, output)
    if md5(temporary) != checksum:
        raise ValueError(f"Archive checksum mismatch: {filename}")
    temporary.replace(target)
    print("Verified", filename, size, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("construct", choices=CHECKSUMS, nargs="+")
    for case in cli.parse_args().construct:
        fetch(case)
