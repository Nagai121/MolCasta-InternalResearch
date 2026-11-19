"""Explore learned-candidate-screening losses on ATLAS real trajectories.

This is an experimental plugin for rod_full_options_relation_loops.py.
It preserves the complete physical pair enumeration, downstream ROD model,
CatBoost control, and identical held-out evaluation tasks. It only replaces
the first-stage gate training method; this is not a MolCasta specification.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

import rod_full_options_relation_loops as base


def fit_gate(X, y, *, seed, epochs, positive_weight, objective, gamma,
             rank_fraction):
    """Fit a fully learned gate. Validation data never enters this function."""
    mean, std = base.norm_fit(X)
    xx = torch.from_numpy(np.clip((X - mean) / std, -12, 12))
    yy = torch.from_numpy(y)
    torch.manual_seed(seed)
    network = base.Gate(xx.shape[1])
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.002,
                                  weight_decay=1e-4)
    for e in range(epochs):
        order = torch.randperm(len(yy))
        numerator = 0.0
        network.train()
        for ids in order.split(16384):
            logits = network(xx[ids])
            labels = yy[ids]
            raw_bce = F.binary_cross_entropy_with_logits(
                logits, labels, reduction="none")
            per_example_weights = torch.where(
                labels > 0.5,
                torch.full_like(labels, positive_weight),
                torch.ones_like(labels))
            if objective == "focal":
                pt = torch.exp(-raw_bce)
                main_loss = (per_example_weights * (1 - pt).pow(gamma)
                             * raw_bce).mean()
            else:
                main_loss = (per_example_weights * raw_bce).mean()
            if objective == "rank":
                pos_idx = torch.where(labels > 0.5)[0]
                neg_idx = torch.where(labels <= 0.5)[0]
                if len(pos_idx) and len(neg_idx):
                    pair_count = min(512, len(pos_idx), len(neg_idx))
                    ia = pos_idx[torch.randint(len(pos_idx), (pair_count,))]
                    ib = neg_idx[torch.randint(len(neg_idx), (pair_count,))]
                    pair_loss = F.softplus(logits[ib] - logits[ia]).mean()
                    loss = (1 - rank_fraction) * main_loss + rank_fraction * pair_loss
                else:
                    loss = main_loss
            else:
                loss = main_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)
            optimizer.step()
            numerator += float(loss.item()) * len(ids)
        print("EXPLORE_GATE_EPOCH", objective, e + 1,
              round(numerator / len(yy), 6), flush=True)
    return network, mean, std


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gate-objective",
                        choices=("bce", "focal", "rank"), required=True)
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--rank-fraction", type=float, default=0.35)
    parser.add_argument("--gate-sample-per-class", type=int, default=1800)
    parser.add_argument("--inner-validation-protein",
                        default="2b0a_A")
    exploration, remaining_args = parser.parse_known_args()
    if not (0 <= exploration.rank_fraction < 1):
        raise ValueError("rank fraction must be between 0 and 1")
    if exploration.gate_sample_per_class < 1:
        raise ValueError("sample size must be positive")

    def replacement(snaps, epochs, seed, pos_weight=1.0):
        rng = np.random.default_rng(seed)
        xs, ys, protein_names = [], [], []
        for s in snaps:
            for task_id in range(len(base.TASKS)):
                for lag in base.LAGS:
                    result = base.sample_gate(
                        s, task_id, lag, rng,
                        per_class=exploration.gate_sample_per_class)
                    if result is None or not len(result[1]):
                        continue
                    x, y = result
                    xs.append(x)
                    ys.append(y)
                    protein_names.append(s.name)
        if not xs:
            raise RuntimeError("no real-trajectory training samples")
        X_all = np.concatenate(xs)
        y_all = np.concatenate(ys)
        validation_protein = exploration.inner_validation_protein
        if validation_protein not in set(protein_names):
            raise ValueError("inner validation protein absent from training pool")
        validation_mask = np.concatenate([
            np.full(len(y), name == validation_protein, dtype=bool)
            for name, y in zip(protein_names, ys)
        ])
        if not validation_mask.any() or validation_mask.all():
            raise RuntimeError("invalid inner validation split")

        # Inner assessment: hold a complete training protein out of gate fitting.
        # Model-selection diagnostics use samples from this training protein,
        # never either previously reused external evaluation protein.
        temp, temp_mean, temp_std = fit_gate(
            X_all[~validation_mask], y_all[~validation_mask],
            seed=seed, epochs=epochs, positive_weight=pos_weight,
            objective=exploration.gate_objective,
            gamma=exploration.focal_gamma,
            rank_fraction=exploration.rank_fraction)
        with torch.no_grad():
            val_x = torch.from_numpy(
                np.clip((X_all[validation_mask] - temp_mean) / temp_std,
                        -12, 12))
            val_p = torch.sigmoid(temp(val_x)).numpy()
        val_y = y_all[validation_mask]
        audit = {
            "objective": exploration.gate_objective,
            "inner_validation_protein": validation_protein,
            "inner_validation_samples": int(len(val_y)),
            "inner_validation_positive_rate": float(val_y.mean()),
            "inner_validation_auc": (
                float(roc_auc_score(val_y, val_p))
                if len(np.unique(val_y)) == 2 else None),
            "inner_validation_auprc": float(average_precision_score(
                val_y, val_p)),
            "inner_validation_scope": "sampled gate training population, not all physical candidates",
            "full_training_examples": int(len(y_all)),
            "positive_rate": float(y_all.mean()),
            "positive_class_weight": float(pos_weight),
            "gamma": exploration.focal_gamma,
            "rank_fraction": exploration.rank_fraction,
            "sample_per_class": exploration.gate_sample_per_class,
            "seed": int(seed),
        }
        del temp, val_x, val_p, validation_mask
        print("INNER_VALIDATION", json.dumps(audit), flush=True)

        # Retrain the same pre-registered objective using all four training
        # proteins; the two external evaluation proteins remain excluded.
        final, mean, std = fit_gate(
            X_all, y_all, seed=seed, epochs=epochs,
            positive_weight=pos_weight,
            objective=exploration.gate_objective,
            gamma=exploration.focal_gamma,
            rank_fraction=exploration.rank_fraction)
        return final, mean, std, audit

    base.train_gate = replacement
    sys.argv = [sys.argv[0], *remaining_args]
    base.main()


if __name__ == "__main__":
    main()
