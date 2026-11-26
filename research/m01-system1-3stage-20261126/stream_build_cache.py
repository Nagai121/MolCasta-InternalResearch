"""MolCasta M01 — Zero-bloat streaming ATLAS cache builder + Stage 1 MD runner.

Designed for Google Colab (Drive-safe, peak disk < 200 MB during download; final 1,200-protein
dataset ~2.5-3.5 GB total) and local testing (supports --local-atlas-dir for 0-download runs).

Usage:
  # Phase A (Colab CPU, ~1 CU for 1,200 proteins): stream DL -> extract .npz -> delete raw zip/xtc
  python stream_build_cache.py --phase extract --split train --out-dir /content/drive/MyDrive/MolCasta_M01/cache --max-len 350

  # Phase B (Colab L4 GPU, ~15 CU for 1,200 proteins): run Stage 1 100 ps GBn2 (4fs HMR x 2 seeds)
  python stream_build_cache.py --phase stage1 --split train --out-dir /content/drive/MyDrive/MolCasta_M01/cache
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import shutil
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
import numpy as np

from common_rod import extract_protein_record
from stage1_md import pick_openmm_platform, run_stage1_for_record

BASE_URL = "https://www.dsimb.inserm.fr/ATLAS/api/ATLAS/analysis/{prot}"
SPLITS_DIR = Path(__file__).resolve().parent / "splits"


def load_split_list(split: str, max_len: int = 350) -> list[str]:
    """Load split proteins sorted by sequence length, strictly excluding atlas_test from train/val."""
    test_csv = SPLITS_DIR / "atlas_test.csv"
    test_set = set(r["name"] for r in csv.DictReader(test_csv.open(encoding="utf-8")))

    if split == "e05_test":
        rows = list(csv.DictReader(test_csv.open(encoding="utf-8")))
        return [r["name"] for r in sorted(rows, key=lambda r: (len(r["seqres"]), r["name"])) if len(r["seqres"]) <= 250]

    csv_path = SPLITS_DIR / f"atlas_{split}.csv"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    chosen = []
    for r in sorted(rows, key=lambda r: (len(r["seqres"]), r["name"])):
        name = r["name"]
        if name in test_set:
            continue
        if len(r["seqres"]) <= max_len:
            chosen.append(name)
    return chosen


def download_and_extract_one(prot: str, out_npz: Path, local_atlas_dir: Path | None = None,
                             retries: int = 3) -> tuple[str, str, float]:
    if out_npz.exists():
        return (prot, "cached", 0.0)
    t0 = time.time()

    # Fast local path if already downloaded on disk
    if local_atlas_dir is not None:
        pdir = local_atlas_dir / prot
        if (pdir / "done.json").exists():
            meta = json.loads((pdir / "done.json").read_text(encoding="utf-8"))
            pdb_path = pdir / meta["pdb"]
            r1_xtc = pdir / sorted(meta["xtc_files"])[0]
            rec = extract_protein_record(prot, pdb_path, r1_xtc, origin_frame=10, eq_stride=10)
            tmp_out = out_npz.with_suffix(".tmp.npz")
            np.savez_compressed(tmp_out, **rec)
            tmp_out.replace(out_npz)
            sz_mb = out_npz.stat().st_size / (1024 * 1024)
            return (prot, f"ok_local (L={int(rec['n_res'])}, {sz_mb:.2f}MB)", time.time() - t0)

    # Streaming download into temporary directory -> extract -> delete raw files immediately
    url = BASE_URL.format(prot=prot)
    last_err = None
    for attempt in range(1, retries + 1):
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"atlas_{prot}_"))
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "MolCasta-M01/1.0"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                raw = resp.read()
            pdb_path = None
            xtc_paths = []
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                for member in zf.namelist():
                    base = Path(member).name
                    if not base:
                        continue
                    low = base.lower()
                    if low.endswith(".pdb") and ("_r" not in low or low == f"{prot.lower()}.pdb"):
                        p = tmp_dir / base
                        p.write_bytes(zf.read(member))
                        if low == f"{prot.lower()}.pdb" or pdb_path is None:
                            pdb_path = p
                    elif low.endswith(".xtc"):
                        # Keep only R1 (first sorted replica) to minimize temp I/O
                        if "_r1" in low or "_1_" in low:
                            p = tmp_dir / base
                            p.write_bytes(zf.read(member))
                            xtc_paths.append(p)
                if not xtc_paths:
                    for member in sorted(zf.namelist()):
                        base = Path(member).name
                        if base.lower().endswith(".xtc"):
                            p = tmp_dir / base
                            p.write_bytes(zf.read(member))
                            xtc_paths.append(p)
                            break
                if pdb_path is None:
                    for member in zf.namelist():
                        base = Path(member).name
                        if base.lower().endswith(".pdb"):
                            p = tmp_dir / base
                            p.write_bytes(zf.read(member))
                            pdb_path = p
                            break
            del raw
            assert pdb_path is not None and len(xtc_paths) >= 1, f"{prot}: missing pdb/xtc"
            r1_xtc = sorted(xtc_paths)[0]
            rec = extract_protein_record(prot, pdb_path, r1_xtc, origin_frame=10, eq_stride=10)
            tmp_out = out_npz.with_suffix(".tmp.npz")
            np.savez_compressed(tmp_out, **rec)
            tmp_out.replace(out_npz)
            sz_mb = out_npz.stat().st_size / (1024 * 1024)
            return (prot, f"ok (L={int(rec['n_res'])}, {sz_mb:.2f}MB)", time.time() - t0)
        except Exception as e:
            last_err = str(e)
            time.sleep(2.0 * attempt)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return (prot, f"FAIL: {last_err}", time.time() - t0)


def run_phase_extract(args):
    prots = load_split_list(args.split, max_len=args.max_len)
    if args.limit > 0:
        prots = prots[:args.limit]
    base_dir = Path(args.out_dir) / "base" / args.split
    base_dir.mkdir(parents=True, exist_ok=True)
    local_dir = Path(args.local_atlas_dir) if args.local_atlas_dir else None

    print(f"[Phase A: extract] split={args.split} | targets={len(prots)} | out={base_dir}", flush=True)
    t0 = time.time()
    ok = cached = fail = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_and_extract_one, p, base_dir / f"{p}.npz", local_dir): p for p in prots}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            p = futs[fut]
            try:
                prot, status, dt = fut.result()
                if status == "cached":
                    cached += 1
                elif status.startswith("ok"):
                    ok += 1
                else:
                    fail += 1
                if status != "cached" or i % 50 == 0 or i == len(prots):
                    print(f"  [{i}/{len(prots)}] {prot}: {status} ({dt:.1f}s)", flush=True)
            except Exception as e:
                fail += 1
                print(f"  [{i}/{len(prots)}] {p}: EXCEPTION {e}", flush=True)
    total_gb = sum(f.stat().st_size for f in base_dir.glob("*.npz")) / (1024 ** 3)
    print(f"[Phase A done] {time.time()-t0:.1f}s | ok={ok} cached={cached} fail={fail} | dir_size={total_gb:.2f} GB", flush=True)


def run_phase_stage1(args):
    prots = load_split_list(args.split, max_len=args.max_len)
    if args.limit > 0:
        prots = prots[:args.limit]
    base_dir = Path(args.out_dir) / "base" / args.split
    s1_dir = Path(args.out_dir) / "stage1" / args.split
    s1_dir.mkdir(parents=True, exist_ok=True)

    ready = [p for p in prots if (base_dir / f"{p}.npz").exists()]
    platform = pick_openmm_platform()
    print(
        f"[Phase B: stage1 MD] split={args.split} | ready={len(ready)}/{len(prots)} | "
        f"platform={platform.getName()} | {args.sim_ps}ps x {args.n_seeds} seeds ({args.step_fs}fs HMR)",
        flush=True,
    )
    t0 = time.time()
    ok = cached = fail = 0
    for i, p in enumerate(ready, 1):
        out_npz = s1_dir / f"{p}.npz"
        if out_npz.exists():
            cached += 1
            if i % 100 == 0 or i == len(ready):
                print(f"  [{i}/{len(ready)}] {p}: cached", flush=True)
            continue
        try:
            with np.load(base_dir / f"{p}.npz", allow_pickle=True) as rec:
                res = run_stage1_for_record(
                    rec,
                    n_seeds=args.n_seeds,
                    sim_ps=args.sim_ps,
                    snap_ps=args.snap_ps,
                    step_fs=args.step_fs,
                    platform=platform,
                )
            tmp_out = out_npz.with_suffix(".tmp.npz")
            np.savez_compressed(tmp_out, **res)
            tmp_out.replace(out_npz)
            ok += 1
            dt = float(res["stage1_elapsed_s"])
            err = float(res["stage1_max_d0_err"])
            dt_fs = float(res["stage1_dt_fs"])
            print(f"  [{i}/{len(ready)}] {p}: ok ({dt:.1f}s, dt={dt_fs:.0f}fs, d0_err={err:.4f}A)", flush=True)
        except Exception as e:
            fail += 1
            print(f"  [{i}/{len(ready)}] {p}: FAIL {e}", flush=True)
    print(f"[Phase B done] {time.time()-t0:.1f}s | ok={ok} cached={cached} fail={fail}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("extract", "stage1"), required=True)
    ap.add_argument("--split", choices=("train", "val", "e05_test"), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--local-atlas-dir", default=None)
    ap.add_argument("--max-len", type=int, default=350)
    ap.add_argument("--limit", type=int, default=0, help="0 = all proteins in split")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--sim-ps", type=float, default=100.0)
    ap.add_argument("--snap-ps", type=float, default=10.0)
    ap.add_argument("--step-fs", type=float, default=4.0)
    args = ap.parse_args()
    if args.phase == "extract":
        run_phase_extract(args)
    else:
        run_phase_stage1(args)


if __name__ == "__main__":
    main()
