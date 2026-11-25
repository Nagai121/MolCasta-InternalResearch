"""Explore readout accuracy with a fixed two-field, 20 ps MD input."""
import argparse

from . import rod_md_budget as run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("standard", "early", "multiscale", "ensemble"), default="standard")
    args = parser.parse_args()
    suffix = "" if args.mode=="standard" else f"-{args.mode}"
    run.OUT = run.pilot.R / f"rod-md-accuracy{suffix}"
    run.CASES = ((20, 2, (0, 1)),)
    if args.mode=="multiscale":
        run.CASES *= 2
    run.main(search=args.mode)
