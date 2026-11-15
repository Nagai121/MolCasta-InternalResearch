"""Go-model folded-regime trajectory: native contacts (from an equilibrated
globule frame) get an LJ minimum at their native distance; non-native pairs
are repulsive-only (WCA). Produces a stable fold with persistent contacts
and plateaued displacement, unlike the molten globule.
Usage: gen_go.py <globule_traj_dir> <out_dir> <steps>
"""
import json, sys
from pathlib import Path
import numpy as np
from numba import njit
sys.path.insert(0, ".")
from gen_traj import randn

@njit(cache=True, nogil=True)
def simulate_go(pos, box, native, steps, save_every, dt, gamma, kbond, eps_nat, eps_rep, sigma, state, save_pos):
    n = pos.shape[0]
    vel = np.zeros((n, 3)); force = np.zeros((n, 3)); saved = 0
    c = np.exp(-gamma * dt); noise = np.sqrt(1.0 - c * c)
    wca_cut2 = (2.0 ** (1.0 / 6.0) * sigma) ** 2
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
                dn = native[i, j]
                if dn > 0.0:
                    sig = dn / (2.0 ** (1.0 / 6.0))
                    if r2 < (2.5 * sig) ** 2 and r2 > 1e-6:
                        sr2 = sig * sig / r2; sr6 = sr2 * sr2 * sr2
                        f = 24.0 * eps_nat * (2.0 * sr6 * sr6 - sr6) / r2
                        force[i, 0] -= f * dx; force[i, 1] -= f * dy; force[i, 2] -= f * dz
                        force[j, 0] += f * dx; force[j, 1] += f * dy; force[j, 2] += f * dz
                elif r2 < wca_cut2 and r2 > 1e-6:
                    sr2 = sigma * sigma / r2; sr6 = sr2 * sr2 * sr2
                    f = 24.0 * eps_rep * (2.0 * sr6 * sr6 - sr6) / r2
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
                vel[i, a] = v; pos[i, a] += v * dt
        if (step + 1) % save_every == 0:
            for i in range(n):
                save_pos[saved, i, 0] = pos[i, 0]; save_pos[saved, i, 1] = pos[i, 1]; save_pos[saved, i, 2] = pos[i, 2]
            saved += 1
    return saved

def main():
    src_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 120_000
    traj = np.load(src_dir / "ca.npy").astype(np.float64)
    manifest = json.loads((src_dir / "manifest.json").read_text())
    box, n = manifest["box"], traj.shape[1]
    native_frame = traj[min(300, len(traj) - 1)]
    d = native_frame[:, None, :] - native_frame[None, :, :]
    d -= box * np.round(d / box)
    dist = np.linalg.norm(d, axis=2)
    native = np.where((dist <= 8.5) & (np.abs(np.subtract.outer(np.arange(n), np.arange(n))) >= 3), dist, 0.0)
    n_native = int((np.triu(native, k=1) > 0).sum())
    save_every = 200
    save_pos = np.empty((steps // save_every, n, 3))
    state = np.array([777], dtype=np.uint64)
    simulate_go(native_frame.copy(), box, native.astype(np.float64), steps, save_every,
                0.02, 20.0, 50.0, 1.2, 0.8, 5.0, state, save_pos)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "ca.npy", save_pos.astype(np.float32))
    # diagnostics
    center = save_pos.mean(axis=1, keepdims=True)
    rg = np.sqrt(((save_pos - center) ** 2).sum(axis=2).mean(axis=1))
    disp = {}
    for lag in (1, 5, 25, 100, 300):
        if lag < len(save_pos):
            dd = save_pos[lag:] - save_pos[:-lag]
            dd -= box * np.round(dd / box)
            distd = np.linalg.norm(dd, axis=2)
            disp[str(lag)] = {"rms": round(float(np.sqrt((distd ** 2).mean())), 3),
                              "p999": round(float(np.quantile(distd, 0.999)), 3),
                              "max": round(float(distd.max()), 3)}
    # native contact persistence (fraction of native pairs in contact, last frames)
    dl = save_pos[-1][:, None, :] - save_pos[-1][None, :, :]
    dl -= box * np.round(dl / box)
    persist = float(((np.linalg.norm(dl, axis=2) <= 8.5) & (native > 0)).sum() / max(1, n_native))
    man = {"n_residues": n, "box": box, "frames": int(len(save_pos)),
           "rg_first": round(float(rg[:20].mean()), 2), "rg_last": round(float(rg[-20:].mean()), 2),
           "bond_mean": 3.8, "bond_std": 0.0, "disp_by_lag_frames": disp,
           "native_pairs": n_native, "native_persistence_last_frame": round(persist, 3),
           "seed": 777, "model": "go"}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))

if __name__ == "__main__":
    main()
