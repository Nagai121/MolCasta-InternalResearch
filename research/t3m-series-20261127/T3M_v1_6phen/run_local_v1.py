"""Local RTX 4060 Ti end-to-end resumable runner for MolCasta T3M-v1 (All 6 Phenomena).

Uses existing local_260_cache (225 train / 28 val / 49 e05_test = 302 proteins, ZERO downloads).
Every protein's Probe-40 cache is saved individually so it can be paused and resumed at any time.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(r"d:\KineScope")
V1_DIR = ROOT / "experiments" / "T3M_v1_6phen"
CACHE_DIR = ROOT / "experiments" / "M01_system1_3stage" / "local_260_cache"
OUT_DIR = V1_DIR / "runs_local_225"
E05_REF = ROOT / "workdir" / "MolCasta-InternalResearch" / "research" / "m01-system1-3stage-20261126" / "e05_paired_results.json"
PY = sys.executable


def run_step(cmd: list[str]):
    print("\n>>>", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, cwd=str(V1_DIR))
    if res.returncode != 0:
        raise SystemExit(res.returncode)


def main():
    for sp in ("e05_test", "val", "train"):
        run_step([PY, "-u", "-B", "train_t3m_v1.py", "--mode", "extract-probe", "--cache-dir", str(CACHE_DIR), "--split", sp])

    train_cmd = [
        PY, "-u", "-B", "train_t3m_v1.py",
        "--mode", "train",
        "--cache-dir", str(CACHE_DIR),
        "--out-dir", str(OUT_DIR),
        "--epochs", "35",
        "--grad-accum", "8",
        "--lr", "1.5e-3",
        "--hidden-dim", "128",
        "--n-layers", "5",
    ]
    if E05_REF.exists():
        train_cmd += ["--e05-ref-json", str(E05_REF)]
    run_step(train_cmd)


if __name__ == "__main__":
    main()
