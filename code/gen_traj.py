"""Coarse-grained C-alpha Langevin trajectory generator (measurement only).

Model: harmonic bonds (3.8 A), Lennard-Jones between non-bonded pairs
(sigma 5.0 A), Langevin thermostat (kT = 1, mass = 1), cubic periodic box.
Time windows are labelled by achieved RMS displacement, not by a
pretended nanosecond mapping.
"""
import json, sys
from pathlib import Path
import numpy as np
from numba import njit

@njit(cache=True, nogil=True)
def randn(state):
    u1 = 0.0
    while u1 == 0.0:
        state[0] ^= state[0] << np.uint64(13); state[0] ^= state[0] >> np.uint64(7); state[0] ^= state[0] << np.uint64(17)
        u1 = (state[0] & np.uint64(0xFFFFFFFFFFFF)) / 281474976710656.0
    state[0] ^= state[0] << np.uint64(13); state[0] ^= state[0] >> np.uint64(7); state[0] ^= state[0] << np.uint64(17)
    u2 = (state[0] & np.uint64(0xFFFFFFFFFFFF)) / 281474976710656.0
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)

@njit(cache=True, nogil=True)
def simulate(pos, box, steps, save_every, dt, gamma, kbond, eps, sigma, state, save_pos):
    n = pos.shape[0]
    vel = np.zeros((n, 3))
    force = np.zeros((n, 3))
    saved = 0
    sigma2 = sigma * sigma
    cutoff2 = (2.5 * sigma) ** 2
    c = np.exp(-gamma * dt)
    noise = np.sqrt(1.0 - c * c)
    for step in range(steps):
        for i in range(n):
            force[i, 0] = 0.0; force[i, 1] = 0.0; force[i, 2] = 0.0
        for i in range(n - 1):
            dx = pos[i + 1, 0] - pos[i, 0]; dy = pos[i + 1, 1] - pos[i, 1]; dz = pos[i + 1, 2] - pos[i, 2]
            dx -= box * np.round(dx / box); dy -= box * np.round(dy / box); dz -= box * np.round(dz / box)
            r = np.sqrt(dx * dx + dy * dy + dz * dz)
            f = kbond * (r - 3.8) / r
            force[i, 0] += f * dx; force[i, 1] += f * dy; force[i, 2] += f * dz
            force[i + 1, 0] -= f * dx; force[i + 1, 1] -= f * dy; force[i + 1, 2] -= f * dz
        for i in range(n):
            for j in range(i + 2, n):
                dx = pos[j, 0] - pos[i, 0]; dy = pos[j, 1] - pos[i, 1]; dz = pos[j, 2] - pos[i, 2]
                dx -= box * np.round(dx / box); dy -= box * np.round(dy / box); dz -= box * np.round(dz / box)
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < cutoff2 and r2 > 1e-6:
                    sr2 = sigma2 / r2
                    sr6 = sr2 * sr2 * sr2
                    f = 24.0 * eps * (2.0 * sr6 * sr6 - sr6) / r2
                    force[i, 0] -= f * dx; force[i, 1] -= f * dy; force[i, 2] -= f * dz
                    force[j, 0] += f * dx; force[j, 1] += f * dy; force[j, 2] += f * dz
        for i in range(n):
            for a in range(3):
                f = force[i, a]
                if f > 300.0: f = 300.0
                elif f < -300.0: f = -300.0
                v = c * vel[i, a] + f * dt + noise * randn(state)
                if v > 5.0: v = 5.0
                elif v < -5.0: v = -5.0
                vel[i, a] = v
                pos[i, a] += v * dt
        if (step + 1) % save_every == 0:
            for i in range(n):
                save_pos[saved, i, 0] = pos[i, 0]; save_pos[saved, i, 1] = pos[i, 1]; save_pos[saved, i, 2] = pos[i, 2]
            saved += 1
    return saved

def self_avoiding_chain(n, box, rng, bond=3.8, min_dist=4.6):
    pos = np.zeros((n, 3))
    pos[0] = rng.uniform(0, box, 3)
    step = np.array([bond, 0.0, 0.0])
    for i in range(1, n):
        placed = False
        for _ in range(2000):
            step = rng.normal(size=3); step *= bond / np.linalg.norm(step)
            cand = pos[i - 1] + step
            d = pos[:i] - cand
            d -= box * np.round(d / box)
            if np.all(np.linalg.norm(d, axis=1) > min_dist):
                pos[i] = cand; placed = True; break
        if not placed:
            pos[i] = pos[i - 1] + step
    return pos

def main():
    out = Path(sys.argv[1]); n = int(sys.argv[2]); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 120_000
    save_every = 200
    n_frames = steps // save_every
    box = float((n * 140.0 * 2.2) ** (1 / 3))
    rng = np.random.default_rng(seed)
    pos = self_avoiding_chain(n, box, rng)
    save_pos = np.empty((n_frames, n, 3), dtype=np.float64)
    state = np.array([12345 + seed], dtype=np.uint64)
    simulate(pos, box, steps, save_every, 0.02, 20.0, 50.0, 0.8, 5.0, state, save_pos)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "ca.npy", save_pos.astype(np.float32))
    center = save_pos.mean(axis=1, keepdims=True)
    rg = np.sqrt(((save_pos - center) ** 2).sum(axis=2).mean(axis=1))
    d = np.diff(save_pos, axis=1)
    d -= box * np.round(d / box)
    bonds = np.linalg.norm(d, axis=2)
    disp = {}
    for lag in (1, 5, 25, 100, 300):
        if lag < n_frames:
            dd = save_pos[lag:] - save_pos[:-lag]
            dd -= box * np.round(dd / box)
            dist = np.linalg.norm(dd, axis=2)
            disp[str(lag)] = {"rms": round(float(np.sqrt((dist ** 2).mean())), 3),
                              "p999": round(float(np.quantile(dist, 0.999)), 3),
                              "max": round(float(dist.max()), 3)}
    manifest = {"n_residues": n, "box": box, "frames": int(n_frames),
                "rg_first": round(float(rg[:20].mean()), 2), "rg_last": round(float(rg[-20:].mean()), 2),
                "bond_mean": round(float(bonds.mean()), 3), "bond_std": round(float(bonds.std()), 3),
                "disp_by_lag_frames": disp, "seed": seed}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))

if __name__ == "__main__":
    main()
