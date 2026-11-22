"""Measure the gain from new preprocessing relative to the frozen T1I2007."""
import argparse
import hashlib
import json
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score

from .hb_ap_search import candidate_roles
from .hb_ap_replay import replay
from .hb_preprocessing_kinetic import prepare
from .hb_single_structure import OUT, load, predict, validation_report
from .hb_validation10 import panel10
from .search_events import dump


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--incremental", action="store_true",
                        help="Reuse existing model-by-model mixture choices after replay verification")
    args = parser.parse_args()
    clock = perf_counter()
    root = OUT / "ap15_preprocessing"
    report_path = root/"blends.json"
    prior = json.loads(report_path.read_bytes()) if args.incremental and report_path.exists() else {}
    checkpoints = sorted(root.glob("T1I*/selection.json"))
    need_pocket = any("T1I215" in p.parent.name for p in checkpoints)
    need_occupied = any("T1I216" in p.parent.name for p in checkpoints)
    need_screened = any("T1I218" in p.parent.name for p in checkpoints)
    need_atomnet = any(p.parent.name.startswith(("T1I222", "T1I230")) for p in checkpoints)
    need_topology = any("T1I225" in p.parent.name for p in checkpoints)
    need_force = any("T1I227" in p.parent.name for p in checkpoints)
    parts = load(panel10(), 100, geometry=True)
    for part in parts:
        if need_force:
            from .hb_preprocessing_force_projection import prepare as prepare_force
            prepare_force(part, 100)
        if need_topology:
            from .hb_preprocessing_topology import prepare as prepare_topology
            prepare_topology(part, 100)
        if need_atomnet:
            from .hb_preprocessing_atomnet import prepare as prepare_atomnet
            prepare_atomnet(part, 100)
        if need_occupied:
            from .hb_preprocessing_occupied import prepare as prepare_occupied
            prepare_occupied(part, 100)
        if need_screened:
            from .hb_preprocessing_screened import prepare as prepare_screened
            prepare_screened(part, 100)
        if need_pocket:
            from .hb_preprocessing_pocket import prepare as prepare_pocket
            prepare_pocket(part, 100)
        prepare(part, 100)
    if any(p.parent.name.startswith(("T1I217", "T1I229")) for p in checkpoints):
        from .hb_preprocessing_distribution import add_teacher
        add_teacher(parts)
    if any("T1I219" in p.parent.name for p in checkpoints):
        from .hb_preprocessing_coordinate import add_features
        add_features(parts)
    if any("T1I223" in p.parent.name for p in checkpoints):
        from .hb_preprocessing_crossfit import validation_features
        validation_features(parts)
    if any("T1I228" in p.parent.name for p in checkpoints):
        from .hb_preprocessing_first_passage import add_features
        add_features(parts)
    if any("T1I231" in p.parent.name for p in checkpoints):
        from .hb_preprocessing_passage_crossfit import validation_features as passage_crossfit_features
        passage_crossfit_features(parts)
    if any("T1I232" in p.parent.name for p in checkpoints):
        from .hb_preprocessing_reversible import add_reversible
        add_reversible(parts)
    if any("T1I234" in p.parent.name for p in checkpoints):
        from .hb_preprocessing_markov import add_markov
        add_markov(parts)
    if any(p.parent.name.startswith(("T1I235", "T1I236", "T1I237", "T1I238")) or
           p.parent.name in ("T1I2391", "T1I2392") for p in checkpoints):
        from .hb_preprocessing_reversible_crossfit import validation_features as reverse_crossfit
        reverse_crossfit(parts)
    if any(p.parent.name in ("T1I2393", "T1I2394") for p in checkpoints):
        from .hb_preprocessing_contact_distribution import add_distribution
        add_distribution(parts)
    if any(p.parent.name in ("T1I2395", "T1I2396") for p in checkpoints):
        from .hb_preprocessing_contact_distribution import add_distribution
        add_distribution(parts, competition=True)
    preprocessing_seconds = perf_counter()-clock
    recipe = json.loads((OUT / "selections/T1I2007/ap_recipe.json").read_bytes())
    clock = perf_counter()
    _, frozen = replay(parts, recipe)
    baseline_seconds = perf_counter()-clock
    benchmark = validation_report(parts, frozen)
    if not np.isclose(benchmark["candidate"]["auprc"], recipe["best"]["auprc"], rtol=0, atol=1e-12):
        raise ValueError("T1I2007 scores changed on replay")
    target = 1.15 * benchmark["candidate"]["auprc"]
    y = np.concatenate([part["y"] for part in parts])
    p = np.concatenate(frozen).astype(np.float64)
    ends = np.cumsum([len(part["y"]) for part in parts])[:-1]
    distance = np.concatenate([part["pair"][:, 2] for part in parts])
    masks = {"all": np.ones(len(p), dtype=bool), "near": distance < 4.,
             "middle": (distance >= 4.) & (distance < 4.75), "far": distance >= 4.75}
    roles = candidate_roles(parts)
    masks.update({f"role_{role}": roles == role for role in np.unique(roles) if np.sum(roles == role) >= 500})
    scores = {}
    limits = {}
    selector_seconds = {}
    for path in checkpoints:
        model = json.loads(path.read_bytes())
        fit = model["fit"]
        if hashlib.sha256((path.parent/fit["checkpoint"]).read_bytes()).hexdigest() != fit["sha256"]:
            raise ValueError(f"Selector checkpoint changed: {path.parent.name}")
        clock = perf_counter()
        if model["config"][0] == "hb-pocket-net":
            from .hb_preprocessing_atomnet import read_and_predict
            probabilities = read_and_predict(parts, path.parent, model)
        else:
            probabilities = predict(parts, path.parent, model)
        selector_seconds[model["name"]] = perf_counter()-clock
        q = np.concatenate(probabilities).astype(np.float64)
        previous_ap = model["validation"]["candidate"]["auprc"]
        if not np.isclose(average_precision_score(y, q), previous_ap, atol=1e-6, rtol=0):
            raise ValueError(f"Stored and replayed AUPRC differ for {model['name']}")
        scores[model["name"]] = q
        limits[model["name"]] = (model.get("training_distance_min", -np.inf),
                                 model.get("training_distance_limit", np.inf))
    results = {}
    steps = {}
    residuals = {}
    for name, q in scores.items():
        control_name = (
            "T1I23001" if name in ("T1I23001", "T1I2399") else
            "T1I2121" if name.startswith(("T1I213", "T1I215", "T1I217", "T1I219", "T1I225", "T1I228",
                                         "T1I229", "T1I230", "T1I232", "T1I234")) else
            "T1I2111" if name.startswith(("T1I216", "T1I220", "T1I222", "T1I227")) else
            "T1I2141" if name.startswith(("T1I223", "T1I231", "T1I235")) else
            "T1I2261" if name.startswith(("T1I236", "T1I238")) else
            "T1I2121" if name in ("T1I2393", "T1I2394", "T1I2395", "T1I2396") else
            name[:-1] + "3" if name in ("T1I2373", "T1I2374") else name[:-1] + "1"
        )
        control = scores.get(control_name) if name != control_name else None
        low, high = limits[name]
        eligible = (distance >= low) & (distance < high)
        deltas = {"direct": q-p}
        if control is not None:
            deltas["residual"] = q-control
            residuals[name] = np.where(eligible, deltas["residual"], 0.)
        cached = prior.get("results", {}).get(name)
        reused = False
        if cached and prior["baseline"]["candidate"] == benchmark["candidate"]:
            mode, region, weight = (cached[k] for k in ("mode", "region", "weight"))
            if mode in deltas and region in masks:
                mask = masks[region] & eligible
                combined = np.clip(p+mask*weight*deltas[mode], 1e-9, 1.-1e-9)
                ap = average_precision_score(y, combined)
                reused = np.isclose(ap, cached["evaluation"]["candidate"]["auprc"], rtol=0, atol=1e-12)
        if not reused:
            best = (-np.inf, None, None, None, None)
            for mode, delta in deltas.items():
                for region, mask in masks.items():
                    mask = mask & eligible
                    for weight in (.03125, .0625, .125, .25, .5, 1.):
                        combined = np.clip(p + mask * weight * delta, 1e-9, 1-1e-9)
                        candidate = float(average_precision_score(y, combined))
                        if candidate > best[0]:
                            best = (candidate, mode, region, weight, combined)
            _, mode, region, weight, combined = best
        results[name] = dict(mode=mode, region=region, weight=weight,
                             evaluation=validation_report(parts, np.split(combined, ends)))
        steps[name] = combined-p
        print(name, results[name]["evaluation"]["candidate"], flush=True)
    current = p
    best_ap = benchmark["candidate"]["auprc"]
    path = []
    for _ in range(8):
        proposal = None
        for name, delta in steps.items():
            for multiplier in (.25, .5, 1.):
                q = np.clip(current+multiplier*delta, 1e-9, 1-1e-9)
                ap = float(average_precision_score(y, q))
                if ap > best_ap + 1e-8:
                    best_ap = ap
                    proposal = (name, multiplier, q)
        if proposal is None:
            break
        name, multiplier, current = proposal
        path.append(dict(name=name, multiplier=multiplier, auprc=best_ap))
        print("COMBINATION", path[-1], flush=True)
    evaluation = validation_report(parts, np.split(current, ends))
    diagnostics = {
        region: dict(rows=int(mask.sum()), positives=int(y[mask].sum()),
                     baseline_ap=float(average_precision_score(y[mask], p[mask])),
                     combined_ap=float(average_precision_score(y[mask], current[mask])))
        for region, mask in masks.items() if y[mask].any()
    }
    protein = np.repeat([part["protein"] for part in parts], [len(part["y"]) for part in parts])
    pooled = p.copy()
    fold_choices = {}
    for name in np.unique(protein):
        held = protein == name
        keep = ~held
        baseline_ap = average_precision_score(y[keep], p[keep])
        best = (baseline_ap, None, 0.)
        for model, delta in residuals.items():
            for weight in (.0625, .125, .25):
                q = np.clip(p[keep] + weight*delta[keep], 1e-9, 1.-1e-9)
                ap = average_precision_score(y[keep], q)
                if ap > best[0]:
                    best = (ap, model, weight)
        if best[1] is not None:
            pooled[held] = np.clip(p[held] + best[2]*residuals[best[1]][held], 1e-9, 1.-1e-9)
        fold_choices[name] = dict(model=best[1], weight=best[2], tuning_delta=float(best[0]-baseline_ap))
    diagnostic_oof = validation_report(parts, np.split(pooled, ends))
    dump(report_path, dict(baseline=benchmark, goal=target, reached=best_ap >= target,
                                    results=results, combination=dict(path=path, evaluation=evaluation),
                                    diagnostics=diagnostics,
                                    cpu_replay=dict(preprocessing_seconds=preprocessing_seconds,
                                                    baseline_seconds=baseline_seconds,
                                                    selector_seconds=selector_seconds),
                                    leave_one_protein_out=dict(choices=fold_choices, evaluation=diagnostic_oof)))


if __name__ == "__main__":
    main()
