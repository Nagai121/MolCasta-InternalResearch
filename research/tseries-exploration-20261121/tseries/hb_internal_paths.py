"""Backbone internal-coordinate paths, coupled planes, loop closure and rigid segments."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .data import topology
from .features import _mic
from .hb_heavy_dynamics import neighbor_pairs
from .hb_trajectory_screen import summary


def rotate(x, origin, axis, angle):
    u = axis / max(np.linalg.norm(axis), 1e-8)
    return origin + Rotation.from_rotvec(u*angle).apply(x-origin)


def dihedral(a, b, c, d):
    axis = c-b
    axis /= max(np.linalg.norm(axis), 1e-8)
    v, w = a-b, d-c
    v -= (v@axis)*axis
    w -= (w@axis)*axis
    return np.degrees(np.arctan2(np.dot(np.cross(axis, v), w), np.dot(v, w)))


def backbone(position, box, residues):
    names = np.array([[r[k] for k in ("N", "CA", "C", "O")] for r in residues])
    joined = np.linalg.norm(_mic(position[names[1:, 0]]-position[names[:-1, 2]], box), axis=1) < 1.85
    boundaries = np.r_[0, np.flatnonzero(~joined)+1, len(residues)]
    x = position.copy()
    state = np.zeros(len(residues), dtype=np.intp)
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        ca = position[names[lo:hi, 1]]
        path = ca[0] + np.vstack((np.zeros(3), np.cumsum(_mic(np.diff(ca, axis=0), box), axis=0)))
        for i, (r, center) in enumerate(zip(residues[lo:hi], path), lo):
            ids = list(r.values())
            x[ids] = center + _mic(position[ids]-position[r["CA"]], box)
        for i in range(lo+1, hi-1):
            n, a, c, _ = names[i]
            phi = dihedral(x[names[i-1, 2]], x[n], x[a], x[c])
            psi = dihedral(x[n], x[a], x[c], x[names[i+1, 0]])
            if -105. < phi < -30. and -85. < psi < 0.:
                state[i] = 1
            elif phi < -80. and (psi > 75. or psi < -150.):
                state[i] = 2
    return x, names, boundaries, state


def pivots(residues, names, lo, hi, limit, proline):
    data = []
    tail = np.array([k for r in residues[hi:limit] for k in r.values()], dtype=np.intp)
    for i in range(hi-1, lo-1, -1):
        n, a, c, o = names[i]
        if len(tail):
            data.append((i, a, c, np.r_[o, tail]))
        if not proline[i]:
            current = np.array([j for j in residues[i].values() if j not in (a, n)], dtype=np.intp)
            data.append((i, n, a, np.r_[current, tail]))
        tail = np.r_[list(residues[i].values()), tail]
    return data[::-1]


def transformed(x, axes, angles):
    trial = x.copy()
    for (_, a, b, mobile), angle in zip(axes, angles):
        trial[mobile] = rotate(trial[mobile], trial[a], trial[b]-trial[a], angle)
    return trial


def features(position, box, pair, atoms, rng):
    residues, resnames, _, _ = topology(atoms)
    x, names, boundaries, state = backbone(position, box, residues)
    proline = np.asarray(resnames) == "PRO"
    left, right = neighbor_pairs(position, box, 3.8).T
    original = np.linalg.norm(_mic(position[right]-position[left], box), axis=1)
    nonbonded = original > 2.15
    li, ri = left[nonbonded], right[nonbonded]
    clashes = np.minimum(2.15, original[nonbonded]-.15)
    a, b = pair[:, :2].astype(np.intp).T

    def acceptable(y):
        return np.all(np.linalg.norm(_mic(y[ri]-y[li], box), axis=1) >= clashes)

    def distances(y):
        return np.linalg.norm(_mic(y[b]-y[a], box), axis=1)

    all_paths = {i: [] for i in (6, 7, 9, 10)}
    for _ in range(3):
        axes = []
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            options = pivots(residues, names, lo, hi, hi, proline)
            if options:
                chosen = sorted(rng.choice(len(options), min(12, len(options)), replace=False))
                axes.extend(options[k] for k in chosen)
        q = np.zeros(len(axes))
        velocity = rng.normal(0., .018, len(axes))
        plane = rng.normal(0., .09, len(residues))
        plane[1:] += .6*plane[:-1]
        loops = []
        rigid = []
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            starts = [i for i in range(lo+1, hi-5) if np.count_nonzero(state[i:i+5] == 0) >= 3]
            if starts:
                start = int(rng.choice(starts))
                end = start+5
                sub = pivots(residues, names, start, end, end+1, proline)
                loops.append((sub, names[end, :3], rng.normal(0., .10, len(sub))))
            run_start = lo
            for i in range(lo+1, hi+1):
                if i < hi and state[i] == state[run_start]:
                    continue
                kind = state[run_start]
                if kind and i-run_start >= (3 if kind == 1 else 2):
                    ids = [j for res in residues[run_start:i] for j in res.values()]
                    seam = []
                    if run_start > lo:
                        seam.append((names[run_start-1, 2], names[run_start, 0]))
                    if i < hi:
                        seam.append((names[i-1, 2], names[i, 0]))
                    rigid.append((ids, seam, rng.normal(0., .12, 3), rng.normal(0., .08, 3)))
                run_start = i
        series = {i: [] for i in all_paths}
        last = {i: x for i in all_paths}
        for step in range(1, 9):
            phase = np.sin(np.pi*step/14.)
            velocity = .8*velocity-.2*q+rng.normal(0., .012, len(q))
            proposed = q + velocity
            y = transformed(x, axes, proposed)
            if acceptable(y):
                q, last[6] = proposed, y
            else:
                velocity *= -.4
            y = x.copy()
            for lo, hi in zip(boundaries[:-1], boundaries[1:]):
                ids = np.arange(lo, hi-1)
                ids = ids[~proline[ids+1]]
                moving = names[ids[:, None], [2, 3]]
                moving = np.column_stack((moving, names[ids+1, 0]))
                for i, part in zip(ids, moving):
                    anchor = x[names[i, 1]]
                    y[part] = rotate(x[part], anchor, x[names[i+1, 1]]-anchor, phase*plane[i])
            bonds = np.linalg.norm(_mic(y[right]-y[left], box), axis=1)
            covalent = original < 1.85
            if acceptable(y) and np.max(np.abs(bonds[covalent]-original[covalent]), initial=0.) < .07:
                last[7] = y
            y = x.copy()
            for sub, end, trial in loops:
                target = phase*trial

                def residual(angles):
                    seam = (transformed(x, sub, angles)[end]-x[end]).ravel()
                    return np.r_[seam, .025*(angles-target)]

                solution = least_squares(residual, target, max_nfev=9).x
                local = transformed(x, sub, solution)
                if np.max(np.linalg.norm(local[end]-x[end], axis=1)) < .025:
                    changed = np.any(np.abs(local-x)>1e-9, axis=1)
                    changed[end] = False
                    y[changed] = local[changed]
            if acceptable(y):
                last[9] = y
            y = x.copy()
            for ids, seam, translation, angular in rigid:
                center = x[ids].mean(axis=0)
                candidate = x.copy()
                candidate[ids] = center + Rotation.from_rotvec(phase*angular).apply(x[ids]-center)
                candidate[ids] += phase*translation
                if all(abs(np.linalg.norm(candidate[i]-candidate[j])-np.linalg.norm(x[i]-x[j])) < .16
                       for i, j in seam):
                    y[ids] = candidate[ids]
            if acceptable(y):
                last[10] = y
            for i in all_paths:
                series[i].append(distances(last[i]))
        for i in all_paths:
            all_paths[i].append(series[i])
    return {i: summary(np.asarray(path).transpose(2, 0, 1), pair[:, 2]) for i, path in all_paths.items()}
