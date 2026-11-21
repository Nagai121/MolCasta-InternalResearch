"""Acquire and prepare ATLAS replicas with MiniTopol."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .data import PANELS, REPLICAS, acquire, shard


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--panels", nargs="+", choices=tuple(PANELS), default=tuple(PANELS))
    parser.add_argument("--stride", type=int, default=100)
    parser.add_argument("--screen", type=float, default=8.0)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    screen = args.screen or None

    def build(protein):
        acquire(args.root, protein)
        for replica in REPLICAS:
            print("CACHE", protein, replica, shard(args.root, protein, replica, args.stride, screen),
                  flush=True)

    failures = {}
    with ThreadPoolExecutor(args.jobs) as executor:
        pending = {executor.submit(build, protein): protein
                   for panel in args.panels for protein in PANELS[panel]}
        for future in as_completed(pending):
            protein = pending[future]
            try:
                future.result()
            except Exception as error:
                failures[protein] = repr(error)
                print("FAILED", protein, repr(error), flush=True)
    if failures:
        raise SystemExit(failures)


if __name__ == "__main__":
    main()
