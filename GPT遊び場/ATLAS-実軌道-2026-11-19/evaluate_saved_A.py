"""Evaluate the stored MiniTopol A trajectories without ATLAS redownload/reconversion.

Requires the A-release ZIP extracted into <ATLAS_EXPERIMENT_DIR>/workspace.
Reuses the exact feature construction and 5 models in atlas_minitopol_models.py.
"""
import json
import os
from pathlib import Path

import numpy as np

import atlas_minitopol_models as experiment


def main():
    experiment.rng = np.random.default_rng(21)
    records = {}
    details = {}
    for protein in experiment.DATASETS:
        parts = []
        for replica in range(1, 4):
            trajectory = f"atlas-{protein}-analysis-R{replica}"
            result = experiment.build(trajectory)
            if result is None:
                continue
            parts.append(result)
        if not parts:
            raise RuntimeError(f"No usable rows in {protein}")
        X = np.concatenate([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts])
        distance = np.concatenate([p[2] for p in parts])
        if len(y) > 90000:
            subset = experiment.rng.choice(len(y), 90000, replace=False)
            X, y, distance = X[subset], y[subset], distance[subset]
        records[protein] = (X, y, distance, {})
        details[protein] = {"n": int(len(y)), "positives": int(y.sum()),
                            "replicas": len(parts)}

    evaluation = experiment.train_compare(records)
    out = {"input": "saved MiniTopol A (no redownload or reconversion)",
           "selection": details, "comparison": evaluation,
           "pythonhashseed": os.environ.get("PYTHONHASHSEED", "unset")}
    dest = Path(os.environ.get("ATLAS_EXPERIMENT_DIR", "atlas_experiment")) / "evaluation_saved_A.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Result written:", dest.resolve())


if __name__ == "__main__":
    main()
