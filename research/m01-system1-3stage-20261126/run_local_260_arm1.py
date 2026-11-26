"""Local ~260-protein benchmark for Patched M01 Arm 1 (Pure System 1: 0 ps, linear Stage 3 + CT closest-atom).

Collects all already-local atlas_train proteins from BOTH:
  1. d:\KineScope\experiments\shared_data\atlas\
  2. D:\MIniTopol prior reserch\atlas-workspace\*\sources\ATLAS\*-analysis\
Zero network downloads, strict zero overlap with E05 49 test proteins (~230 train / ~30 val -> 49 E05 test).
Also updates M01_system1_3stage.zip with the patched code + rebuilt E05 test pack!
"""
from __future__ import annotations

import concurrent.futures
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import numpy as np

M01_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(M01_DIR))

from common_rod import extract_protein_record
from stream_build_cache import load_split_list

LOCAL_ATLAS_1 = Path(r"d:\KineScope\experiments\shared_data\atlas")
LOCAL_ATLAS_2 = Path(r"D:\MIniTopol prior reserch\atlas-workspace")
CACHE_260 = M01_DIR / "local_260_cache"


def find_local_pdb_xtc(prot: str) -> tuple[Path, Path] | None:
    # 1. Check shared_data/atlas
    pdir = LOCAL_ATLAS_1 / prot
    if (pdir / "done.json").exists():
        meta = json.loads((pdir / "done.json").read_text(encoding="utf-8"))
        pdb_p = pdir / meta["pdb"]
        xtc_p = pdir / sorted(meta["xtc_files"])[0]
        if pdb_p.exists() and xtc_p.exists():
            return pdb_p, xtc_p
    # 2. Check MIniTopol prior reserch/atlas-workspace
    adir = LOCAL_ATLAS_2 / prot / "sources" / "ATLAS" / f"{prot}-analysis"
    if adir.is_dir():
        pdb_cands = sorted(adir.glob("*.pdb"))
        xtc_cands = sorted(adir.glob("*R1*.xtc")) or sorted(adir.glob("*.xtc"))
        if pdb_cands and xtc_cands:
            return pdb_cands[0], xtc_cands[0]
    return None


def extract_one(args):
    prot, pdb_p, xtc_p, out_npz = args
    if out_npz.exists():
        # Verify patched ct_form_pair_heavy exists
        with np.load(out_npz, allow_pickle=True) as z:
            if "ct_form_pair_heavy" in z.files:
                return (prot, "cached", 0.0)
    t0 = time.time()
    rec = extract_protein_record(prot, pdb_p, xtc_p, origin_frame=10, eq_stride=10)
    tmp_out = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_out, **rec)
    tmp_out.replace(out_npz)
    return (prot, f"ok ({out_npz.stat().st_size/(1024*1024):.2f}MB)", time.time() - t0)


def refresh_colab_zip():
    zp = M01_DIR.parent / "M01_system1_3stage.zip"
    skip_dirs = {"__pycache__", "_smoke_tmp", "local_mini_cache", "local_260_cache",
                 "runs_local_mini", "runs_local_260", "_t1_ws"}
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(M01_DIR.rglob("*")):
            if f.is_file() and not (skip_dirs & set(f.parts)):
                zf.write(f, f.relative_to(M01_DIR))
    print(f"Updated Colab zip -> {zp} ({zp.stat().st_size/(1024*1024):.2f} MB)", flush=True)


def main():
    t0 = time.time()
    refresh_colab_zip()

    train_all = load_split_list("train", max_len=1000)
    found = []
    for p in train_all:
        pair = find_local_pdb_xtc(p)
        if pair is not None:
            found.append((p, pair[0], pair[1]))
    print(f"Found {len(found)} unique local atlas_train proteins across both directories (0 downloads)", flush=True)

    # Length-stratified split: ~12% -> val (~30 proteins), rest -> train (~225+ proteins)
    val_items = [x for i, x in enumerate(found) if i % 9 == 4]
    tr_items = [x for i, x in enumerate(found) if i % 9 != 4]
    print(f"Split: train={len(tr_items)}, val={len(val_items)}, test=49 (E05 strictly unseen)", flush=True)

    tr_dir = CACHE_260 / "base" / "train"
    va_dir = CACHE_260 / "base" / "val"
    te_dir = CACHE_260 / "base" / "e05_test"
    tr_dir.mkdir(parents=True, exist_ok=True)
    va_dir.mkdir(parents=True, exist_ok=True)
    if te_dir.exists():
        shutil.rmtree(te_dir)
    shutil.copytree(M01_DIR / "e05_test_pack" / "base" / "e05_test", te_dir)

    jobs = [(p, pdb, xtc, tr_dir / f"{p}.npz") for p, pdb, xtc in tr_items] + \
           [(p, pdb, xtc, va_dir / f"{p}.npz") for p, pdb, xtc in val_items]

    ok = cached = fail = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(extract_one, j): j[0] for j in jobs}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            p = futs[fut]
            try:
                prot, status, dt = fut.result()
                if status == "cached":
                    cached += 1
                else:
                    ok += 1
                if i % 30 == 0 or i == len(jobs):
                    print(f"  [{i}/{len(jobs)}] {prot}: {status} ({dt:.1f}s)", flush=True)
            except Exception as e:
                fail += 1
                print(f"  [{i}/{len(jobs)}] {p}: FAIL {e}", flush=True)
    sz_mb = sum(f.stat().st_size for f in (CACHE_260 / "base").rglob("*.npz")) / (1024 ** 2)
    print(f"Extraction done in {time.time()-t0:.1f}s | ok={ok} cached={cached} fail={fail} | cache={sz_mb:.1f} MB", flush=True)

    # Train & evaluate Patched Arm 1 (Pure System 1: 0 ps MD) on ~230 train / ~30 val
    cmd = [
        sys.executable, str(M01_DIR / "train_and_eval.py"),
        "--cache-dir", str(CACHE_260),
        "--out-dir", str(M01_DIR / "runs_local_260"),
        "--e05-ref-json", str(M01_DIR / "e05_paired_results.json"),
        "--arm", "system1_0ps",
        "--epochs", "40",
        "--grad-accum", "8",
        "--lr", "1.5e-3",
        "--hidden-dim", "128",
        "--n-layers", "5",
    ]
    subprocess.run(cmd, check=True)
    print(f"Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
