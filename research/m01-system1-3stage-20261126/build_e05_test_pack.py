"""Export the compact, leak-free E05 49-protein test pack + split CSVs into M01_system1_3stage/
so Google Colab can evaluate directly against E05 (Static, Explicit 1ns MD, 4x100ps GBn2, MDGen, Hybrid)
without re-downloading the 49 test trajectories.
"""
from __future__ import annotations

import concurrent.futures
import json
import shutil
import time
from pathlib import Path
import numpy as np

from common_rod import extract_protein_record
from stream_build_cache import load_split_list

M01_DIR = Path(__file__).resolve().parent
MDGEN_SPLITS = Path(r"d:\KineScope\experiments\E04_public_generator_static_redundancy\mdgen_repo\splits")
E05_DIR = Path(r"d:\KineScope\experiments\E05_paired_6phenomena_replication")
LOCAL_ATLAS = Path(r"d:\KineScope\experiments\shared_data\atlas")


def sync_splits_and_ref():
    splits_out = M01_DIR / "splits"
    splits_out.mkdir(parents=True, exist_ok=True)
    for fn in ("atlas_train.csv", "atlas_val.csv", "atlas_test.csv"):
        shutil.copy2(MDGEN_SPLITS / fn, splits_out / fn)
    shutil.copy2(E05_DIR / "e05_paired_results.json", M01_DIR / "e05_paired_results.json")
    print(f"Synced split CSVs and e05_paired_results.json into {M01_DIR}", flush=True)


def build_one(prot: str, out_npz: Path):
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
    sync_splits_and_ref()
    e05_prots = load_split_list("e05_test", max_len=250)
    out_dir = M01_DIR / "e05_test_pack" / "base" / "e05_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building compact E05 49-protein test pack in {out_dir}...", flush=True)
    t0 = time.time()
    ok = cached = fail = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(build_one, p, out_dir / f"{p}.npz"): p for p in e05_prots}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            p = futs[fut]
            try:
                prot, status, dt = fut.result()
                if status == "cached":
                    cached += 1
                else:
                    ok += 1
                if status != "cached" or i % 10 == 0 or i == len(e05_prots):
                    print(f"  [{i}/{len(e05_prots)}] {prot}: {status} ({dt:.1f}s)", flush=True)
            except Exception as e:
                fail += 1
                print(f"  [{i}/{len(e05_prots)}] {p}: FAIL {e}", flush=True)
    total_mb = sum(f.stat().st_size for f in out_dir.glob("*.npz")) / (1024 ** 2)
    print(f"Done in {time.time()-t0:.1f}s | ok={ok} cached={cached} fail={fail} | total={total_mb:.1f} MB", flush=True)
    assert fail == 0, f"{fail} E05 proteins failed"


if __name__ == "__main__":
    main()
