"""Mixed-resolution integration and coarse motion followed by atomic relaxation."""
import numpy as np

from .data import topology
from .features import _mic
from .hb_elastic_paths import elastic_modes, mode_paths
from .hb_heavy_dynamics import bonded_terms, neighbor_pairs
from .hb_trajectory_screen import summary


def force(position, box, left, right, rest, spring, covalent):
    delta = _mic(position[right]-position[left], box)
    length = np.maximum(np.linalg.norm(delta, axis=1), 1e-8)
    extension = np.where(covalent, length-rest, np.minimum(length-rest, 0.))
    reaction = delta * (spring*extension/length)[:, None]
    return np.column_stack([np.bincount(left, f, len(position))-np.bincount(right, f, len(position))
                            for f in reaction.T])


def interactions(position, box, bonded, stiffness, radii):
    n = len(position)
    contacts = neighbor_pairs(position, box, 4.6)
    contacts = contacts[~np.isin(contacts[:, 0]*n+contacts[:, 1], bonded[:, 0]*n+bonded[:, 1])]
    left, right = np.concatenate((bonded, contacts)).T
    distance = np.linalg.norm(_mic(position[right]-position[left], box), axis=1)
    rest = distance.copy()
    rest[len(bonded):] = np.minimum(distance[len(bonded):],
                                    (radii[left]+radii[right])[len(bonded):])
    spring = np.r_[stiffness, np.full(len(contacts), 17.)]
    return left, right, rest, spring, np.arange(len(rest)) < len(bonded)


def mixed(position, box, a, b, residues, edges, mass, strength, rng):
    n = len(position)
    mapping = np.arange(n)
    endpoint = set(a) | set(b)
    kinetic_mass = mass.copy()
    particles = position.copy()
    radii = np.full(n, 1.35)
    for residue in residues:
        side = [i for name, i in residue.items() if name not in {"N", "CA", "C", "O", "OXT"}]
        if len(side) < 2 or endpoint.intersection(side):
            continue
        bead = side[0]
        delta = _mic(position[side]-position[bead], box)
        particles[bead] += np.average(delta, axis=0, weights=mass[side])
        kinetic_mass[bead] = mass[side].sum()
        radii[bead] = 1.35 + .25*np.cbrt(len(side))
        mapping[side] = bead
    keep, inverse = np.unique(mapping, return_inverse=True)
    if np.any(keep[inverse[a]] != a) or np.any(keep[inverse[b]] != b):
        raise ValueError("Mixed resolution collapsed an active endpoint")
    mapped = np.sort(inverse[edges], axis=1)
    live = mapped[:, 0] < mapped[:, 1]
    bonds, row = np.unique(mapped[live], return_index=True, axis=0)
    x = particles[keep]
    potential = interactions(x, box, bonds, strength[live][row], radii[keep])
    paths = []
    for _ in range(3):
        coords = x.copy()
        scale = np.sqrt(.6/kinetic_mass[keep, None])
        v = rng.normal(size=x.shape)*scale
        path = []
        for step in range(32):
            v = .97*(v + .035*force(coords, box, *potential)/kinetic_mass[keep, None])
            v += .24*scale*rng.normal(size=x.shape)
            coords += .035*v
            if step % 4 == 3:
                d = _mic(coords[inverse[b]]-coords[inverse[a]], box)
                path.append(np.linalg.norm(d, axis=1))
        paths.append(path)
    return np.asarray(paths).transpose(2, 0, 1)


def relaxed(position, box, a, b, residues, edges, stiffness, rng):
    ca = position[[r["CA"] for r in residues]]
    owner = np.full(len(position), -1, dtype=np.intp)
    for i, res in enumerate(residues):
        owner[list(res.values())] = i
    eigenvalues, modes, _, _, _ = elastic_modes(ca, box)
    signal = mode_paths(modes, eigenvalues, rng)
    shifts = np.einsum("ncm,rtm->rtnc", modes, signal)
    potential = interactions(position, box, edges, stiffness, np.full(len(position), 1.35))
    active = np.isin(owner, np.unique(owner[np.r_[a, b]]))
    paths = []
    for branch in shifts:
        path = []
        for step in branch:
            reference = position + step[np.maximum(owner, 0)] * (owner >= 0)[:, None]
            relaxed = reference.copy()
            for _ in range(10):
                f = force(relaxed, box, *potential) - 12.*(relaxed-reference)
                delta = .001*f
                relaxed[active] += np.clip(delta[active], -.035, .035)
            path.append(np.linalg.norm(_mic(relaxed[b]-relaxed[a], box), axis=1))
        paths.append(path)
    return np.asarray(paths).transpose(2, 0, 1)


def features(position, box, pair, atoms, rng):
    residues = topology(atoms)[0]
    edges, _, stiffness, mass, _ = bonded_terms(position, box, atoms)
    a, b = pair[:, :2].astype(np.intp).T
    mixed_path = mixed(position, box, a, b, residues, edges, mass, stiffness, rng)
    relaxed_path = relaxed(position, box, a, b, residues, edges, stiffness, rng)
    return {3: summary(mixed_path, pair[:, 2]), 5: summary(relaxed_path, pair[:, 2])}
