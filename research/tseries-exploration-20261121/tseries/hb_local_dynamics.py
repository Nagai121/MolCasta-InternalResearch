"""Reduced local dynamics with anchored neighbors and directed perturbations."""
import numpy as np

from .features import _mic
from .hb_heavy_dynamics import bonded_terms, neighbor_pairs
from .hb_trajectory_screen import summary


def anchoring(position, box, atoms):
    edges, _, strength, mass, adjacency = bonded_terms(position, box, atoms)
    close = neighbor_pairs(position, box, 4.4)
    left, right = np.concatenate((edges, close)).T
    delta = _mic(position[right]-position[left], box)
    distance = np.maximum(np.linalg.norm(delta, axis=1), 1e-8)
    unit = delta / distance[:, None]
    stiffness = np.r_[strength, 3. * np.exp(2.7-distance[len(edges):])]
    blocks = stiffness[:, None, None]*unit[:, :, None]*unit[:, None, :]
    anchor = np.broadcast_to(2.5*np.eye(3), (len(position), 3, 3)).copy()
    np.add.at(anchor, left, blocks)
    np.add.at(anchor, right, blocks)
    return anchor, mass, edges, strength, adjacency


def shared_motion(position, box, a, b, mass, edges, stiffness, rng):
    """Simulate the same anchored heavy-atom neighborhood for each donor's candidates."""
    paths = np.empty((len(a), 2, 8), dtype=np.float32)
    for donor in np.unique(a):
        rows = np.flatnonzero(a == donor)
        delta = _mic(position-position[donor], box)
        mobile = np.flatnonzero(np.linalg.norm(delta, axis=1) < 7.)
        index = np.full(len(position), -1, dtype=np.intp)
        index[mobile] = np.arange(len(mobile))
        live = np.any(index[edges] >= 0, axis=1)
        ep = edges[live]
        left, right = (index[ep]+1).T
        diff = _mic(position[ep[:, 1]]-position[ep[:, 0]], box)
        rest = np.linalg.norm(diff, axis=1)
        spring = stiffness[live]
        shift = np.zeros((2, len(mobile)+1, 3))
        v = rng.normal(0., .18, (2, len(mobile), 3))
        a0 = index[donor]+1
        b0 = index[b[rows]]+1
        endpoint = _mic(position[b[rows]]-position[donor], box)
        for t in range(16):
            current = diff[None] + shift[:, right]-shift[:, left]
            norm = np.maximum(np.linalg.norm(current, axis=-1), 1e-8)
            reaction = current * (spring*(norm-rest)/norm)[:, :, None]
            force = -2.5*shift[:, 1:]
            for branch in range(2):
                for k in range(3):
                    f = reaction[branch, :, k]
                    force[branch, :, k] += (np.bincount(left, f, len(mobile)+1) -
                                            np.bincount(right, f, len(mobile)+1))[1:]
            v = .92*v + .07*force/mass[mobile, None] + rng.normal(0., .05, v.shape)
            shift[:, 1:] += .07*v
            if t % 2:
                paths[rows, :, t//2] = np.linalg.norm(endpoint+shift[:, b0]-shift[:, a0, None], axis=-1).T
    return paths


def integrate(sites, mass, anchor, rng, drive, *, restoring=False, initial=None, noise=.08,
              links=()):
    """Integrate atoms against the origin's fixed covalent and packing environment."""
    shift = np.zeros_like(sites) if initial is None else initial.copy()
    velocity = rng.normal(0., .20, size=sites.shape)
    frames = []
    for step in range(16):
        force = -np.einsum("nsij,nsj->nsi", anchor, shift) + drive(step)
        if restoring:
            for target in range(1, sites.shape[1]):
                delta = sites[:, target] - sites[:, 0] + shift[:, target] - shift[:, 0]
                norm = np.maximum(np.linalg.norm(delta, axis=1), 1e-8)
                reaction = delta * (30.*np.minimum(norm-2.75, 0.)/norm)[:, None]
                force[:, 0] += reaction
                force[:, target] -= reaction
        for left, right, stiffness in links:
            rest = sites[:, right]-sites[:, left]
            delta = rest+shift[:, right]-shift[:, left]
            norm = np.maximum(np.linalg.norm(delta, axis=1), 1e-8)
            extension = norm-np.linalg.norm(rest, axis=1)
            reaction = delta*(stiffness*extension/norm)[:, None]
            force[:, left] += reaction
            force[:, right] -= reaction
        velocity = .94*velocity + .095*force/mass[:, :, None] + rng.normal(0., noise, sites.shape)
        shift += .095*velocity
        if step % 2:
            frames.append(shift.copy())
    return np.stack(frames, axis=1)


def features(position, box, pair, atoms, rng):
    a, b = pair[:, :2].astype(np.intp).T
    anchor, mass, edges, stiffness, neighbors = anchoring(position, box, atoms)
    d = pair[:, 2]
    base = _mic(position[b]-position[a], box)
    physical = shared_motion(position, box, a, b, mass, edges, stiffness, rng)
    zero = np.zeros((len(d), 3))
    sites = np.stack((zero, base), axis=1)
    atom_set = np.stack((a, b), axis=1)
    directed = 8.*base/d[:, None]
    external = np.stack((directed, -directed), axis=1)

    def dynamics(drive, atoms=atom_set, positions=sites, **kwargs):
        return integrate(positions, mass[atoms], anchor[atoms], rng, drive, **kwargs)

    def distances(path):
        return np.linalg.norm(base[:, None]+path[:, :, 1]-path[:, :, 0], axis=-1)

    probed = np.stack([distances(dynamics(lambda _, sign=s: sign*external))
                       for s in (1., -1.)], axis=1)
    release = np.stack([distances(dynamics(lambda t: external if t < 6 else 0.))
                        for _ in range(3)], axis=1)
    order = np.lexsort((d, a))
    alternatives = b.copy()
    for donor in np.unique(a):
        group = order[a[order] == donor]
        if len(group) > 1:
            alternatives[group] = b[group[0]]
            alternatives[group[0]] = b[group[1]]
    alt = _mic(position[alternatives]-position[a], box)
    pos = np.stack((zero, base, alt), axis=1)
    trial = []
    for target, direction in ((1, base), (2, alt)):
        f = np.zeros_like(pos)
        f[:, 0] = 8.*direction / np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
        f[:, target] = -f[:, 0]
        f[alternatives == b] = 0.
        branch = dynamics(lambda t: f if t < 6 else 0., np.stack((a, b, alternatives), axis=1), pos,
                          links=((0, 1, 1.), (0, 2, 1.)))
        trial.append(distances(branch))
    competition = np.stack(trial, axis=1)
    competition[alternatives == b] = release[alternatives == b, :2]

    preliminary = np.stack([dynamics(lambda _: 0., noise=.14) for _ in range(3)], axis=1)
    quick = np.stack([distances(preliminary[:, i]) for i in range(3)], axis=1)
    near = (quick.min((1, 2)) < 4.25) & (quick.max((1, 2)) > 3.45)
    adaptive = summary(quick, d)
    if np.any(near):
        extra = [integrate(sites[near], mass[atom_set[near]], anchor[atom_set[near]], rng,
                           lambda _: 0., noise=.14) for _ in range(4)]
        local = np.stack([np.linalg.norm(base[near, None]+p[:, :, 1]-p[:, :, 0], axis=-1)
                          for p in extra], axis=1)
        adaptive[near] = summary(np.concatenate((quick[near], local), axis=1), d[near])

    order = np.argsort(quick[:, :, -1], axis=1)
    rank = np.arange(len(d))
    bonded_a = np.array([min(neighbors[i], default=i) for i in a])
    bonded_b = np.array([min(neighbors[i], default=i) for i in b])
    atom_set4 = np.stack((a, b, bonded_a, bonded_b), axis=1)
    sites4 = _mic(position[atom_set4]-position[a, None], box)
    links = ((0, 2, np.where(bonded_a != a, 85., 0.)),
             (1, 3, np.where(bonded_b != b, 85., 0.)))
    refined = []
    for chosen in (order[:, 0], order[:, 1], order[:, -1]):
        representatives = preliminary[rank, chosen, -1]
        init = np.concatenate((representatives, .35*representatives), axis=1)
        refined.append(distances(dynamics(lambda _: 0., atom_set4, sites4, initial=init,
                                          links=links, restoring=False)))
    refined = np.stack(refined, axis=1)
    return {4: summary(physical, d), 16: summary(probed, d), 17: summary(release, d),
            18: summary(competition, d), 19: adaptive, 20: summary(refined, d)}
