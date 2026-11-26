"""Local 88-protein mini-production run for Arm 1 (Pure System 1: 0 ps MD, Full-Atom 3D EGNN).

Uses ONLY the 88 already-local atlas_train proteins (78 train / 10 length-stratified val, 0 downloads)
and evaluates on all 49 strictly unseen E05 atlas_test proteins (~7 min total, ~20 MB disk).
"""
from __future__ import annotations

import concurrent.futures
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

M01_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(M01_DIR))

from common_rod import extract_protein_record
from stream_build_cache import load_split_list

LOCAL_ATLAS = Path(r"d:\KineScope\experiments\shared_data\atlas")
MINI_CACHE = M01_DIR / "local_mini_cache"


def extract_one_local(args):
    prot, out_npz = args
    if out_npz.exists():
        return (prot, "cached", 0.0)
    t0 = time.time()
    pdir = LOCAL_ATLAS / prot
    meta = json.loads((pdir / "done.json").read_text(encoding="utf-8"))
    pdb_path = pdir / meta["pdb"]
    r1_xtc = pdir / sorted(meta["xtc_files"])[0]
    rec = extract_protein_record(prot, pdb_path, r1_xtc, origin_frame=10, eq_stride=10)
    tmp_out = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_out, **rec)
    tmp_out.replace(out_npz)
    return (prot, f"ok ({out_npz.stat().st_size/(1024*1024):.2f}MB)", time.time() - t0)


def main():
    t0 = time.time()
    train_all = load_split_list("train", max_len=1000)
    local_train = [p for p in train_all if (LOCAL_ATLAS / p / "done.json").exists()]
    print(f"Found {len(local_train)} already-local atlas_train proteins (0 downloads)", flush=True)

    # Length-stratified split: every 9th protein -> val (~10 proteins), rest -> train (~78 proteins)
    val_prots = [p for i, p in enumerate(local_train) if i % 9 == 4]
    tr_prots = [p for i, p in enumerate(local_train) if i % 9 != 4]
    print(f"Split: train={len(tr_prots)}, val={len(val_prots)}, test=49 (E05 strictly unseen)", flush=True)

    tr_dir = MINI_CACHE / "base" / "train"
    va_dir = MINI_CACHE / "base" / "val"
    te_dir = MINI_CACHE / "base" / "e05_test"
    tr_dir.mkdir(parents=True, exist_ok=True)
    va_dir.mkdir(parents=True, exist_ok=True)
    if not te_dir.exists():
        shutil.copytree(M01_DIR / "e05_test_pack" / "base" / "e05_test", te_dir)

    jobs = [(p, tr_dir / f"{p}.npz") for p in tr_prots] + [(p, va_dir / f"{p}.npz") for p in val_prots]
    ok = cached = fail = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(extract_one_local, j): j[0] for j in jobs}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            p = futs[fut]
            try:
                prot, status, dt = fut.result()
                if status == "cached":
                    cached += 1
                else:
                    ok += 1
                if i % 15 == 0 or i == len(jobs):
                    print(f"  [{i}/{len(jobs)}] {prot}: {status} ({dt:.1f}s)", flush=True)
            except Exception as e:
                fail += 1
                print(f"  [{i}/{len(jobs)}] {p}: FAIL {e}", flush=True)
    sz_mb = sum(f.stat().st_size for f in (MINI_CACHE / "base").rglob("*.npz")) / (1024 ** 2)
    print(f"Extraction done in {time.time()-t0:.1f}s | ok={ok} cached={cached} fail={fail} | cache={sz_mb:.1f} MB", flush=True)

    # Train & evaluate Arm 1 (Pure System 1: 0 ps MD)
    cmd = [
        sys.executable, str(M01_DIR / "train_and_eval.py"),
        "--cache-dir", str(MINI_CACHE),
        "--out-dir", str(M01_DIR / "runs_local_mini"),
        "--e05-ref-json", str(M01_DIR / "e05_paired_results.json"),
        "--arm", "system1_0ps",
        "--epochs", "35",
        "--grad-accum", "8",
        "--lr", "1.5e-3",
        "--hidden-dim", "128",
        "--n-layers", "5",
    ]
    subprocess.run(cmd, check=True)
    print(f"Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
