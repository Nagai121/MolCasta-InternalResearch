"""Execute archived trial38-retrained checkpoint on exactly the previously frozen R8 evaluation rows.

This is NOT the original campaign's unsaved estimator. It is checkpoint model.pkl
retrained from recorded trial38 settings, at main/checkpoints/trial38/.
All 591546 rows must exactly match the saved R8/iteration9 identities and labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
import win_build
import rich_build
from minitopol import Workspace
from minitopol.registry import Registry

EXPECTED_MODEL_SHA256 = "bff480dc45fc376067fc9ff8a377542780f3bd891b5bc671febf55700accc1db"
EXPECTED_ROWS = 591546
EXPECTED_POSITIVES = 38993
EXPECTED_R8_AUC = 0.9028791880935766

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def score(y, prob):
    p = np.clip(np.asarray(prob, dtype=np.float32), 1e-15, 1 - 1e-15)
    return {
        "auc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "logloss": float(log_loss(y, p, labels=[0, 1])),
        "rows": int(len(y)),
        "positives": int(np.sum(y)),
    }

def test_features():
    reg = Registry(Workspace(Path("atlas-ws/storage")))
    feats, labels, replicas, origins, pairkeys = [], [], [], [], []
    for replica in (1, 2, 3):
        tid = f"atlas-1mix_A-analysis-R{replica}"
        wc = win_build.build_win(tid)
        rc = rich_build.build_rich(tid)
        n_atoms = len(reg.atoms(tid).to_pydict()["name"])
        with np.load(wc) as w, np.load(rc) as r:
            lag_idx = int(np.flatnonzero(w["lags"] == 10)[0])
            mask = (~w["state"]) & w["valid"][:, lag_idx]
            x = np.concatenate((w["X"][mask], r["R"][mask]), axis=1).astype(np.float32)
            d = w["d_atom"][mask].astype(np.int64)
            a = w["a_atom"][mask].astype(np.int64)
            pair = np.minimum(d, a) * n_atoms + np.maximum(d, a)
            feats.append(x)
            labels.append(w["Y"][mask, lag_idx].astype(np.uint8))
            replicas.append(np.full(mask.sum(), replica, dtype=np.int8))
            origins.append(w["origin"][mask].astype(np.int16))
            pairkeys.append(pair)
            print("FEATURES", tid, "rows", len(x), "positives", int(labels[-1].sum()), flush=True)
    return {key: np.concatenate(parts) for key, parts in {
        "x": feats, "label": labels, "replica": replicas,
        "origin": origins, "pairkey": pairkeys,
    }.items()}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--matched", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    observed_sha = digest(args.checkpoint)
    assert observed_sha == EXPECTED_MODEL_SHA256, f"trial38 checkpoint SHA mismatch: {observed_sha}"
    meta = json.loads(args.meta.read_text())
    assert meta["config"]["ntrain"] == 13
    assert meta["test_protein"] == "1mix_A"
    assert meta["model_class"] == "sklearn.ensemble.HistGradientBoostingClassifier"

    dataset = test_features()
    assert dataset["x"].shape == (EXPECTED_ROWS, 118), dataset["x"].shape
    assert int(dataset["label"].sum()) == EXPECTED_POSITIVES
    with np.load(args.matched) as ref:
        saved = {k: ref[k] for k in ref.files}
    for k in ("label", "replica", "origin", "pairkey", "Muse_iter9", "R8_T3"):
        assert k in saved, f"Missing prior-run datum: {k}"
    assert len(saved["label"]) == EXPECTED_ROWS

    # Stable identity alignment, not merely checking aggregate candidate counts.
    by_features = np.lexsort((dataset["pairkey"], dataset["origin"], dataset["replica"]))
    by_saved = np.lexsort((saved["pairkey"], saved["origin"], saved["replica"]))
    matches = {k: bool(np.array_equal(dataset[k][by_features], saved[k][by_saved]))
               for k in ("replica", "origin", "pairkey", "label")}
    print("MATCHED_591546_ROWS", json.dumps(matches), flush=True)
    if not all(matches.values()):
        raise RuntimeError("Evaluation candidate atom identities, times, replicas or labels differ")

    # The checkpoint is from this repository; the checksum above prevents substitution.
    with open(args.checkpoint, "rb") as f:
        model = pickle.load(f)
    assert type(model).__name__ == "HistGradientBoostingClassifier"
    assert model.n_features_in_ == 118

    p38 = np.asarray(model.predict_proba(dataset["x"])[:, 1], dtype=np.float32)[by_features]
    y = dataset["label"][by_features]
    p_r8 = saved["R8_T3"][by_saved]
    p_iter9 = saved["Muse_iter9"][by_saved]
    results = {
        "Trial38_recorded_config_RETRAINED_checkpoint": score(y, p38),
        "Original_R8_T3_frozen_prior_run": score(y, p_r8),
        "Muse_iteration9_RETRAINED_prior_run": score(y, p_iter9),
    }
    assert abs(results["Original_R8_T3_frozen_prior_run"]["auc"] - EXPECTED_R8_AUC) < 1e-6, "R8 original score changed"
    assert abs(results["Original_R8_T3_frozen_prior_run"]["logloss"] - 0.1632571816444397) < 1e-6, "R8 prior-run logloss clipping convention differs"

    (args.out / "trial38_matched_predictions.npz").unlink(missing_ok=True)
    np.savez_compressed(args.out / "trial38_matched_predictions.npz",
        label=y, replica=dataset["replica"][by_features],
        origin=dataset["origin"][by_features], pairkey=dataset["pairkey"][by_features],
        Trial38_retrained=p38, R8_T3=p_r8, Muse_iter9=p_iter9)
    report = {
        "completed": True,
        "checkpoint_kind": "trial38 recorded-config retrained artifact; NOT original unsaved campaign model",
        "checkpoint_sha256": observed_sha,
        "checkpoint_config": meta["config"],
        "historical_trial38_auc_reference": meta["recorded_metrics_1mix_A"]["auc"],
        "prior_retrained_trial38_metrics_reference": meta["reproduced_metrics_1mix_A"],
        "test_protein": "1mix_A",
        "prediction_horizon_ns": 1,
        "candidate_rows": EXPECTED_ROWS,
        "positive_rows": EXPECTED_POSITIVES,
        "same_candidate_rows_verified": matches,
        "comparison": results,
        "delta_trial38_minus_r8": {
            key: results["Trial38_recorded_config_RETRAINED_checkpoint"][key] -
                 results["Original_R8_T3_frozen_prior_run"][key]
            for key in ("auc", "brier", "logloss", "auprc")
        },
        "r8_source": "gpt-playground-muse-iter9-original-r8-direct-44568425238 release matched_predictions.npz; frozen R8 checkpoint was run in Actions 44568425238",
        "caveats": [
            "This evaluates the trial38 recorded-settings retrained model, not the unsaved original estimator.",
            "The saved R8 T3 and Muse iteration9 scores originate from the prior verified execution, not a new retraining.",
            "1mix_A is a development protein used in earlier model selection, not an independent blind holdout.",
            "The recorded training pipeline contained a scalar-box bug affecting 2cg7_A; this reproduction intentionally retains its historical semantics.",
        ],
        "elapsed_seconds": round(time.monotonic() - start, 2),
    }
    (args.out / "trial38_vs_r8.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    md = [
        "# Same-row trial38 retrained checkpoint vs frozen R8 T3",
        "",
        "Test: 1mix_A, hydrogen-bond formation, 1 ns, 591546 candidates.",
        "All replica, time, atom-pair identities and labels: **exactly matched**.",
        "Trial38 is the archived **retrained** checkpoint (original campaign model was not saved).",
        "",
        "| Model | AUC | Brier | Log Loss | AUPRC |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        md.append(f"| {name} | {result['auc']:.8f} | {result['brier']:.8f} | {result['logloss']:.8f} | {result['auprc']:.8f} |")
    md += ["", "Trial38 historical AUC: 0.9293429188 (reference only).",
           "", "Checkpoint SHA-256: `" + observed_sha + "`.",
           "", "Full row-level verification: trial38_vs_r8.json.",
           "", "Prior R8 T3 and Muse iteration9 probabilities are the frozen outputs of GitHub Actions run 44568425238."]
    (args.out / "trial38_vs_r8.md").write_text("\n".join(md) + "\n")
    print("COMPLETE_SAME_ROWS", json.dumps(results), flush=True)

if __name__ == "__main__":
    main()
