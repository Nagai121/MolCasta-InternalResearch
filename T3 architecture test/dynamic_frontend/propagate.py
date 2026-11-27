"""Standalone two-state propagator. Time is measured in ns."""
import argparse
from pathlib import Path

import numpy as np


def fit(joint, intervals):
    """Pool expected transition counts from the first requested 1 ns intervals."""
    j = np.asarray(joint, dtype=np.float64)
    if j.ndim != 3 or j.shape[2] != 4 or not 1 <= intervals <= j.shape[1]:
        raise ValueError("Expected [candidate, interval, 4] and a valid interval count")
    if not np.isfinite(j).all() or np.any(j < -1e-6):
        raise ValueError("Invalid probabilities")
    np.testing.assert_allclose(j.sum(axis=-1), 1, atol=1e-6)
    j = j.clip(0, 1)
    np.testing.assert_allclose(j[:, :-1, 1] + j[:, :-1, 3],
                               j[:, 1:, 2] + j[:, 1:, 3], atol=1e-6)
    count = j[:, :intervals].sum(axis=1)
    off, on = count[:, :2].sum(axis=1), count[:, 2:].sum(axis=1)
    formation = np.divide(count[:, 1], off, out=np.zeros_like(off), where=off > 0)
    dissociation = np.divide(count[:, 2], on, out=np.zeros_like(on), where=on > 0)
    return formation, dissociation


def propagate(initial, formation, dissociation, steps):
    """Propagate a one-ns Markov step in closed form, including absorbing states."""
    p0, form, diss = (np.asarray(a, dtype=float) for a in (initial, formation, dissociation))
    if p0.ndim != 1 or not (p0.shape == form.shape == diss.shape):
        raise ValueError("Initial and transition probabilities must align by candidate")
    for values in (p0, form, diss):
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("Probabilities must lie in [0, 1]")
    times = np.asarray(steps)
    if times.ndim != 1 or not np.issubdtype(times.dtype, np.integer) or np.any(times < 0):
        raise ValueError("Forecast offsets must be nonnegative integer ns")
    total = form + diss
    equilibrium = np.divide(form, total, out=p0.copy(), where=total > 0)
    decay = np.power((1-total)[:, None], times)
    return np.clip(equilibrium[:, None] + (p0-equilibrium)[:, None]*decay, 0, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--anchor", type=int, default=15, help="Anchor in ns from origin")
    parser.add_argument("--targets", type=int, nargs="+", default=[16, 20, 30, 1_000_000])
    args = parser.parse_args()
    with np.load(args.prediction) as source:
        p, j = source["p_formed"], source["p_states"]
        if args.anchor >= p.shape[1] or args.anchor < 2:
            raise ValueError("Anchor out of range")
        np.testing.assert_allclose(j[...,2]+j[...,3],p[:,:-1],atol=1e-6)
        np.testing.assert_allclose(j[...,1]+j[...,3],p[:,1:],atol=1e-6)
        extra = {k: source[k] for k in ("groups", "pairs") if k in source}
    form, diss = fit(j, args.anchor-1)
    forecast = propagate(p[:, args.anchor-1], form, diss, np.asarray(args.targets)-args.anchor)
    np.savez_compressed(args.output, p_formed=forecast, horizons=args.targets,
                        p_form_next_ns=form,p_dissolve_next_ns=diss,**extra)


if __name__ == "__main__":
    main()
