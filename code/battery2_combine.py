"""Merge per-trial partial results into results_battery2.json.

Trials: t1 teacher-student soft distillation, t2 retrieval borrowing,
t3 short real MD (subset), t4 quantile distillation, t5 field
distillation. Each trial file maps test protein -> arm -> metrics.
The combined file maps trial -> test -> arm -> metrics, plus a
per-trial "note" string recorded by the trial script where relevant.
"""
import json
import sys
from pathlib import Path

TRIALS = {
    "t1_teacher_soft": "results_battery2_t1.json",
    "t2_retrieval": "results_battery2_t2.json",
    "t3_short_md": "results_battery2_t3.json",
    "t4_quantile_distill": "results_battery2_t4.json",
    "t5_field_distill": "results_battery2_t5.json",
}


def main():
    out = {}
    for trial, fname in TRIALS.items():
        p = Path(fname)
        if not p.exists():
            print(f"{trial}: {fname} missing, skipped", flush=True)
            continue
        out[trial] = json.loads(p.read_text())
        print(f"{trial}: loaded", flush=True)
    Path("results_battery2.json").write_text(json.dumps(out, indent=1))
    print("saved results_battery2.json", flush=True)


if __name__ == "__main__":
    main()
