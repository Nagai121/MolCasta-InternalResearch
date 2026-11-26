"""End-to-end local GPU smoke test for MolCasta M01 (0 downloads, < 20 MB scratch)."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

M01_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(M01_DIR))

from stream_build_cache import download_and_extract_one, load_split_list
from stage1_md import pick_openmm_platform, run_stage1_for_record


def main():
    smoke = M01_DIR / "_smoke_tmp"
    if smoke.exists():
        shutil.rmtree(smoke)
    local_atlas = Path(r"d:\KineScope\experiments\shared_data\atlas")

    train_all = load_split_list("train", max_len=160)
    local_train = [p for p in train_all if (local_atlas / p / "done.json").exists()][:5]
    print("Smoke train+val proteins:", local_train, flush=True)
    assert len(local_train) >= 4, f"Need >=4 local train proteins, found {local_train}"

    (smoke / "base" / "train").mkdir(parents=True)
    (smoke / "base" / "val").mkdir(parents=True)
    (smoke / "base" / "e05_test").mkdir(parents=True)

    for p in local_train[:4]:
        print("  extract train:", download_and_extract_one(p, smoke / "base" / "train" / f"{p}.npz", local_atlas), flush=True)
    print("  extract val:", download_and_extract_one(local_train[4], smoke / "base" / "val" / f"{local_train[4]}.npz", local_atlas), flush=True)

    e05_files = sorted((M01_DIR / "e05_test_pack" / "base" / "e05_test").glob("*.npz"))[:3]
    for f in e05_files:
        shutil.copy2(f, smoke / "base" / "e05_test" / f.name)

    plat = pick_openmm_platform()
    print("OpenMM platform:", plat.getName(), flush=True)
    for sp in ("train", "val", "e05_test"):
        (smoke / "stage1" / sp).mkdir(parents=True, exist_ok=True)
        for f in sorted((smoke / "base" / sp).glob("*.npz")):
            with np.load(f, allow_pickle=True) as rec:
                res = run_stage1_for_record(rec, n_seeds=2, sim_ps=100.0, snap_ps=10.0, step_fs=4.0, platform=plat)
            np.savez_compressed(smoke / "stage1" / sp / f.name, **res)
            dt_s = float(res["stage1_elapsed_s"])
            dt_fs = float(res["stage1_dt_fs"])
            err = float(res["stage1_max_d0_err"])
            print(f"  stage1 [{sp}] {f.stem}: {dt_s:.1f}s | dt={dt_fs:.0f}fs | d0_err={err:.6f}A", flush=True)

    for arm in ("system1_0ps", "raw_100ps", "full_3stage"):
        cmd = [
            sys.executable, str(M01_DIR / "train_and_eval.py"),
            "--cache-dir", str(smoke),
            "--out-dir", str(smoke / "runs"),
            "--e05-ref-json", str(M01_DIR / "e05_paired_results.json"),
            "--arm", arm,
            "--epochs", "3",
            "--grad-accum", "2",
        ]
        subprocess.run(cmd, check=True)

    shutil.rmtree(smoke, ignore_errors=True)
    print("\nALL SMOKE CHECKS PASSED AND SCRATCH CLEANED!", flush=True)


if __name__ == "__main__":
    main()
