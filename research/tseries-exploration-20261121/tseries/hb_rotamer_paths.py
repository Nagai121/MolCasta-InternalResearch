"""Single-chi rotamer transitions with a steric check along the entire path."""
import numpy as np

from .data import topology
from .features import _mic, _pd
from .hb_torsional import BACKBONE, connected


CHI = (
    (("N",), ("CA",), ("CB",), ("CG", "CG1", "OG", "OG1", "SG")),
    (("CA",), ("CB",), ("CG", "CG1", "SG"), ("CD", "CD1", "OD1", "ND1", "SD", "SE")),
    (("CB",), ("CG",), ("CD", "SD"), ("CE", "NE", "OE1")),
    (("CG",), ("CD",), ("CE", "NE"), ("NZ", "CZ")),
)


def transitions(position, box, residues):
    paths = [[] for _ in position]
    for residue in residues:
        names = list(residue)
        indices = np.array(list(residue.values()))
        origin = position[residue["CA"]]
        coords = origin + _mic(position[indices]-origin, box)
        distance = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
        graph = [np.flatnonzero((row > .85) & (row < 1.98)).tolist() for row in distance]
        for chi in CHI:
            definition = [next((names.index(name) for name in choices if name in residue), None)
                          for choices in chi]
            if None in definition:
                continue
            a, b, c, d = definition
            moving = connected(graph, c, {(b, c), (c, b)}) - {c}
            if d not in moving or any(names[m] in BACKBONE for m in moving):
                continue
            moving = np.array(sorted(moving))
            u = coords[c]-coords[b]
            u /= max(np.linalg.norm(u), 1e-9)
            first = coords[a]-coords[b]
            first -= np.dot(first, u)*u
            last = coords[d]-coords[c]
            last -= np.dot(last, u)*u
            if min(np.linalg.norm(first), np.linalg.norm(last)) < 1e-7:
                continue
            angle = np.arctan2(np.dot(np.cross(u, first), last), np.dot(first, last))
            vector = coords[moving]-coords[c]
            parallel = (vector @ u)[:, None]*u
            radial = vector-parallel
            tangential = np.cross(u, radial)
            fixed = np.flatnonzero(~np.isin(np.arange(len(position)), np.r_[indices[moving], indices[c]]))
            before = _pd(coords[moving], position[fixed], box)
            if np.any(before < np.where(np.isin(fixed, indices), 1.35, 2.12)):
                continue
            cutoff = 2.25+2*np.linalg.norm(radial, axis=1).max()
            near = before.min(axis=0)<cutoff
            points = position[fixed[near]]
            boundary = np.minimum(2.25, before[:, near]-.10)
            for target in np.radians((-60., 60., 180.)):
                shift = (target-angle+np.pi) % (2*np.pi)-np.pi
                if abs(shift)<np.radians(35.):
                    continue
                phase = np.linspace(0., shift, 9)[1:, None, None]
                states = coords[c] + parallel + np.cos(phase)*radial + np.sin(phase)*tangential
                if any(np.any(_pd(state, points, box)<boundary) for state in states):
                    continue
                for atom, path in zip(indices[moving], states.transpose(1, 0, 2)):
                    paths[atom].append(path)
    return paths


def features(position, box, pair, atoms, rng):
    paths = transitions(position, box, topology(atoms)[0])
    a, b = pair[:, :2].astype(np.intp).T
    width = max(1, max(map(len, paths)))
    moved = np.repeat(position[:, None, None, :], width, axis=1)
    moved = np.repeat(moved, 8, axis=2)
    count = np.array([len(path) for path in paths])
    for atom, path in enumerate(paths):
        if path:
            moved[atom, :len(path)] = path
    columns = []
    for source, destination in ((a, b), (b, a)):
        d = np.linalg.norm(_mic(position[destination, None, None] - moved[source], box), axis=-1)
        change = d - pair[:, 2, None, None]
        valid = np.arange(width)[None, :] < count[source, None]
        columns.extend((np.log1p(count[source]), np.where(valid[:, :, None], change, 0.).min((1, 2)),
                        np.where(valid[:, :, None], change, 0.).max((1, 2)),
                        ((d <= 3.5) & valid[:, :, None]).sum((1, 2)) /
                        (8*np.maximum(count[source], 1))))
    return np.column_stack(columns).astype(np.float32)
