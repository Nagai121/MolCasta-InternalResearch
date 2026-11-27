"""Compare saved target-search predictions on identical held-out PDB groups."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from run_1_to_30ns import evaluate
from train_t3i0001 import HERE, PRIOR, roster
from train_target_anchored import frozen_score

OUT = HERE / "target_30pct"


def average_ap(y, p):
    return np.mean([average_precision_score(t, s) for t, s in zip(y.T, p.T)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--static-only", action="store_true")
    args = parser.parse_args()
    proteins = roster()["test"]
    source = HERE / "T3I0001_rich/data/test"
    ys, groups = [], []
    for protein in proteins:
        with np.load(source / f"{protein}.npz") as z:
            ys.append(z["y"])
            groups.extend([protein] * len(z["y"]))
    y, groups = np.concatenate(ys), np.asarray(groups)
    base = np.broadcast_to(frozen_score(groups)[:, None], y.shape)
    panels = PRIOR / "runs/hb_single_structure"
    prior_ids = {
        protein.split("_")[0]
        for path in panels.glob("*training_panel.json")
        for protein in json.loads(path.read_text(encoding="utf-8"))["proteins"]
    }
    clear = np.array([protein.split("_")[0] not in prior_ids for protein in groups])
    test_results = {}
    rng = np.random.default_rng(20261127)
    rows = [np.flatnonzero(groups == protein) for protein in proteins]
    bootstrap = [np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
                 for _ in range(250)]
    ap_base = np.array([average_ap(y[i], base[i]) for i in bootstrap])
    baseline = evaluate(y, base, groups)["mean"]
    clean_baseline = evaluate(y[clear], base[clear], groups[clear])["mean"]
    prediction_files = {
        kind: OUT / f"{kind}_predictions.npz"
        for kind in ("boosted", "physical", "anchored", "rich_physics", "distilled",
                     "static_ranking", "dense_static", "dense_blend")
    }
    prediction_files.update({
        "static_graph_blend": OUT / "static_graph/blend_predictions.npz",
        "backbone_blend": OUT / "backbone_static/blend_predictions.npz",
        "pdb_balanced": OUT / "pdb_balanced/predictions.npz",
        "local_packing": OUT / "local_packing/predictions.npz",
        "local_packing_blend": OUT / "local_packing/blend_predictions.npz",
        "dense_origin_rank": OUT / "dense_origin_rank/predictions.npz",
    })
    for kind, path in prediction_files.items():
        if args.static_only and kind in ("physical", "anchored", "rich_physics", "distilled"):
            continue
        if not path.is_file():
            continue
        with np.load(path) as archive:
            np.testing.assert_array_equal(archive["groups"], groups)
            p, j = archive["p_formed"], archive["p_states"]
        np.testing.assert_allclose(j.sum(-1), 1, atol=1e-6)
        np.testing.assert_allclose(j[..., 2:].sum(-1), p[:, :-1], atol=1e-6)
        np.testing.assert_allclose(j[..., 1] + j[..., 3], p[:, 1:], atol=1e-6)
        metrics = evaluate(y, p, groups, j)["mean"]
        comparison = {
            "metrics": metrics,
            "relative_ap": metrics["auprc"] / baseline["auprc"] - 1,
            "relative_review_reduction": 1 - metrics["review_at_80"] / baseline["review_at_80"],
            "known_panel_disjoint": evaluate(y[clear], p[clear], groups[clear], j[clear])["mean"],
        }
        if kind in ("anchored", "rich_physics", "distilled", "backbone_blend",
                    "local_packing_blend", "dense_origin_rank"):
            distribution = [average_ap(y[i], p[i]) for i in bootstrap] / ap_base - 1
            comparison["relative_ap_pdb_bootstrap_95_interval"] = np.quantile(distribution, [0.025, 0.975]).tolist()
        test_results[kind] = comparison
        print(kind, comparison, flush=True)
    report = {
        "baseline": baseline, "target_auprc": baseline["auprc"] * 1.30,
        "known_panel_disjoint_baseline": clean_baseline,
        "excluded_by_conservative_t2_panel_overlap": np.unique(groups[~clear]).tolist(),
        "pdb_bootstrap_draws": len(bootstrap), "test": test_results,
    }
    filename = "comparison_static.json" if args.static_only else "comparison.json"
    (OUT / filename).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
