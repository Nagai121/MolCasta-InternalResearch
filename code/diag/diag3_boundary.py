"""DESIGN13 D3: error distribution by distance to the label boundary,
extended from audit 3 (HB) to salt bridges and contacts.

Method (pre-registered in DESIGN13.md):
- Model: phen-cache base features, HistGBM (400 / 0.06 / 63, seed 0);
  train = the other 13 proteins, pooled cap 150,000 rows (audit37.cap
  semantics, one shared RNG seeded 0); tests {1mix_A, 2qt4_A};
  tasks {formation, dissociation}; lags {10, 50} frames.
- Sample identity (origin + pair residues) is not in the phen caches,
  so it is rebuilt here by mirroring phenomena.build_phen's
  enumeration. The rebuilt X / state / Y / valid must equal the caches
  EXACTLY for every rebuilt replica; any mismatch aborts the run
  before any modelling (the replica is void).
- Boundary distance at the label frame is recomputed from the
  MiniTopol coordinates with phenomena.py's label definitions:
  salt |dmin_charged(t+lag) - 4.0 A| (mirror of _pd arithmetic),
  contact |min all-atom-pair distance(t+lag) - 4.5 A| (mirror of the
  np.linalg.norm label arithmetic). The recomputed state at t+lag
  must equal the cached Y for every evaluated row; the mismatch
  count is recorded per cell (a nonzero count voids the cell).
Output: diag/results_diag3.json (audit37 shape per cell).
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier
from window_eval import PROTEINS
from features_real import load_replica
from phenomena import (build_phen, _pd, _mic, _res_maps, _contact_pair_atoms,
                       LAGS, SALT_DIST, SALT_REACH, CONTACT_DIST,
                       CONTACT_REACH_CA, HYDROPHOBIC)

GBM = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=63, random_state=0)
TESTS = ["1mix_A", "2qt4_A"]
LAG_IDX = {10: 3, 50: 5}
EDGES = [0, 0.1, 0.3, 0.5, 1.0, np.inf]
RNG = np.random.default_rng(0)
THR = {"salt": SALT_DIST, "contact": CONTACT_DIST}


def cap(X, y, n=150_000):
    """audit37.cap semantics (shared module-level RNG, seed 0)."""
    if len(y) <= n:
        return X, y
    i = RNG.choice(len(y), n, replace=False)
    return X[i], y[i]


# ---------------------------------------------------------------- rebuild
def rebuild(tid, phen, stride=5, equil=20):
    """Mirror of phenomena.build_phen for salt/contact that also records
    per-row origin and pair residue ordinals. The feature/state/label
    computation copies build_phen verbatim (the only deviation is the
    contact min-heavy matrix, computed in atom blocks; every pairwise
    distance and the min reduction are identical, so values are the
    same bit for bit)."""
    pos, idx, is_pro, box, n = load_replica(tid)
    box = float(box)
    maps, rnames, by_res, keep = _res_maps(tid)
    frames = pos.shape[0]
    ar = np.arange(n)
    seq = np.abs(np.subtract.outer(ar, ar))
    CAi = idx["CA"]
    origins = list(range(equil, frames - 1, stride))

    if phen == "salt":
        pos_res, neg_res = [], []
        for k in range(n):
            if rnames[k] == "LYS" and "NZ" in maps[k]:
                pos_res.append((k, [maps[k]["NZ"]]))
            elif rnames[k] == "ARG":
                pos_res.append((k, [maps[k][a] for a in ("NE", "NH1", "NH2") if a in maps[k]]))
            if rnames[k] == "ASP":
                neg_res.append((k, [maps[k][a] for a in ("OD1", "OD2") if a in maps[k]]))
            elif rnames[k] == "GLU":
                neg_res.append((k, [maps[k][a] for a in ("OE1", "OE2") if a in maps[k]]))
        aux = {"pos_atoms": {k: v for k, v in pos_res},
               "neg_atoms": {k: v for k, v in neg_res}}
    elif phen == "contact":
        cb = np.array([maps[k].get("CB", maps[k]["CA"]) for k in range(n)])
        hydro = np.array([1.0 if rnames[k] in HYDROPHOBIC else 0.0 for k in range(n)])
        res_atoms = [np.array(by_res[keep[k]]) for k in range(n)]
        aux = {"res_atoms": res_atoms}
    else:
        raise ValueError(phen)

    Xs, Ss, Ys, Vs, Os, PIs, PJs = [], [], [], [], [], [], []
    for t in origins:
        P = pos[t]
        dca = _pd(P[CAi], P[CAi], box)
        burial = ((dca <= 8.0) & (seq >= 1)).sum(axis=1)
        valid = np.array([t + lag <= frames - 1 for lag in LAGS])
        if phen == "salt":
            np_, nn_ = len(pos_res), len(neg_res)
            dmin = np.full((np_, nn_), np.inf); cent = np.zeros((np_, nn_))
            Pall = P
            for a in range(np_):
                ca_ = Pall[pos_res[a][1]]
                for b in range(nn_):
                    cb_ = Pall[neg_res[b][1]]
                    dm = _pd(ca_, cb_, box)
                    dmin[a, b] = dm.min()
                    cent[a, b] = np.linalg.norm(_mic(ca_.mean(axis=0) - cb_.mean(axis=0), box))
            pi = np.array([p[0] for p in pos_res]); ni = np.array([q[0] for q in neg_res])
            cand = (dmin <= SALT_REACH) & (seq[np.ix_(pi, ni)] >= 2)
            ii, jj = np.where(cand)
            if len(ii) == 0:
                continue
            rp, rn_ = pi[ii], ni[jj]
            opp_p = ((dmin <= 8.0)).sum(axis=1); opp_n = ((dmin <= 8.0)).sum(axis=0)
            same_p = ((dca <= 10.0) & (seq >= 1))[np.ix_(pi, pi)].sum(axis=1)
            same_n = ((dca <= 10.0) & (seq >= 1))[np.ix_(ni, ni)].sum(axis=1)
            cols = [dmin[ii, jj], dca[rp, rn_], cent[ii, jj], np.log(seq[rp, rn_].astype(np.float64)),
                    burial[rp].astype(np.float64), burial[rn_].astype(np.float64),
                    opp_p[ii].astype(np.float64), opp_n[jj].astype(np.float64),
                    same_p[ii].astype(np.float64), same_n[jj].astype(np.float64),
                    np.array([1.0 if rnames[r] == "ARG" else 0.0 for r in rp]),
                    np.array([1.0 if rnames[r] == "GLU" else 0.0 for r in rn_])]
            state_t = dmin[ii, jj] <= SALT_DIST
            pair_res = (rp, rn_)
        else:  # contact
            # min-heavy-atom (in the code: min over ALL atom pairs of the
            # two residues), computed in atom blocks; identical values
            # to phenomena's full _pd(P, P) + np.minimum.at reduction.
            res_ord = np.zeros(P.shape[0], dtype=int)
            for k in range(n):
                res_ord[res_atoms[k]] = k
            minheavy = np.full(n * n, np.inf)
            B = 512
            for s in range(0, P.shape[0], B):
                e = min(s + B, P.shape[0])
                D = _pd(P[s:e], P, box)
                pid = res_ord[s:e, None] * n + res_ord[None, :]
                np.minimum.at(minheavy, pid.ravel(), D.ravel())
            minheavy = minheavy.reshape(n, n)
            state_m = (minheavy <= CONTACT_DIST) & (seq >= 2)
            cand = (dca <= CONTACT_REACH_CA) & (seq >= 2)
            ii, jj = np.where(cand & (ar[:, None] < ar[None, :]))
            if len(ii) == 0:
                continue
            coord = state_m.sum(axis=1)
            cols = [dca[ii, jj], minheavy[ii, jj], _pd(P[cb], P[cb], box)[ii, jj],
                    np.log(seq[ii, jj].astype(np.float64)), burial[ii].astype(np.float64),
                    burial[jj].astype(np.float64), hydro[ii], hydro[jj],
                    coord[ii].astype(np.float64), coord[jj].astype(np.float64)]
            state_t = state_m[ii, jj]
            pair_res = (ii, jj)
            contact_atoms = _contact_pair_atoms(ii, jj, res_atoms)
        # labels for all lags (verbatim from build_phen)
        Y = np.zeros((len(state_t), len(LAGS)), dtype=bool)
        for li, lag in enumerate(LAGS):
            if not valid[li]:
                continue
            f = t + lag
            if phen == "salt":
                rp, rn_ = pair_res
                pi_d = {r: a for a, r in enumerate([p[0] for p in pos_res])}
                ni_d = {r: a for a, r in enumerate([q[0] for q in neg_res])}
                vals = np.full(len(rp), np.inf)
                for a in range(len(rp)):
                    ca_ = pos[f, pos_res[pi_d[rp[a]]][1]]
                    cb_ = pos[f, neg_res[ni_d[rn_[a]]][1]]
                    vals[a] = _pd(ca_, cb_, box).min()
                Y[:, li] = vals <= SALT_DIST
            else:
                ii2, jj2 = pair_res
                cai, caj, cpid = contact_atoms
                dd = np.linalg.norm(_mic(pos[f, cai] - pos[f, caj], box), axis=1)
                vals = np.full(len(ii2), np.inf)
                np.minimum.at(vals, cpid, dd)
                Y[:, li] = vals <= CONTACT_DIST
        Xs.append(np.stack(cols, axis=1).astype(np.float32))
        Ss.append(state_t)
        Ys.append(Y)
        Vs.append(np.broadcast_to(valid, (len(state_t), len(LAGS))).copy())
        Os.append(np.full(len(state_t), t, dtype=np.int32))
        PIs.append(pair_res[0].astype(np.int32))
        PJs.append(pair_res[1].astype(np.int32))
    return (np.concatenate(Xs), np.concatenate(Ss), np.concatenate(Ys),
            np.concatenate(Vs), np.concatenate(Os), np.concatenate(PIs),
            np.concatenate(PJs), aux, pos, box)


# ------------------------------------------------------- boundary distance
def _atom_pair_arrays(atom_sets_i, atom_sets_j):
    """Like phenomena._contact_pair_atoms but over arbitrary per-pair
    atom sets: returns ai, aj, pid index arrays."""
    ai, aj, pid = [], [], []
    for a in range(len(atom_sets_i)):
        A = atom_sets_i[a]; B = atom_sets_j[a]
        ai.append(np.repeat(A, len(B))); aj.append(np.tile(B, len(A)))
        pid.append(np.full(len(A) * len(B), a))
    if not ai:
        return (np.array([], dtype=int), np.array([], dtype=int),
                np.array([], dtype=int))
    return np.concatenate(ai), np.concatenate(aj), np.concatenate(pid)


def future_dmin(phen, pos, box, aux, org, pi_, pj_, lag):
    """Min pair distance at frame origin+lag for each row, mirroring
    phenomena.py's label arithmetic (salt: _pd expression; contact:
    np.linalg.norm over _mic'd pairwise deltas)."""
    fut = org + lag
    vals = np.full(len(org), np.inf)
    for f in np.unique(fut):
        m = fut == f
        idxs = np.where(m)[0]
        if phen == "salt":
            sets_i = [aux["pos_atoms"][int(r)] for r in pi_[idxs]]
            sets_j = [aux["neg_atoms"][int(r)] for r in pj_[idxs]]
            ai, aj, pid = _atom_pair_arrays(sets_i, sets_j)
            delta = _mic(pos[f, ai] - pos[f, aj], box)
            dd = np.sqrt((delta * delta).sum(axis=1))
        else:
            ai, aj, pid = _contact_pair_atoms(pi_[idxs], pj_[idxs],
                                              aux["res_atoms"])
            dd = np.linalg.norm(_mic(pos[f, ai] - pos[f, aj], box), axis=1)
        v = np.full(len(idxs), np.inf)
        np.minimum.at(v, pid, dd)
        vals[idxs] = v
    return vals


def aux_and_pos(tid, phen, pos=None, box=None):
    """Rebuild only the auxiliary structures (charged atom sets for
    salt, res_atoms for contact) plus coordinates/box. Used when
    loading verified identities from the checkpoint. Coordinates may
    be passed in preloaded so salt/contact entries for one replica
    share a single pos array."""
    maps, rnames, by_res, keep = _res_maps(tid)
    if pos is None:
        pos, idx, is_pro, box, n = load_replica(tid)
        box = float(box)
    else:
        n = len(keep)
    if phen == "salt":
        pos_atoms, neg_atoms = {}, {}
        for k in range(n):
            if rnames[k] == "LYS" and "NZ" in maps[k]:
                pos_atoms[k] = [maps[k]["NZ"]]
            elif rnames[k] == "ARG":
                pos_atoms[k] = [maps[k][a] for a in ("NE", "NH1", "NH2") if a in maps[k]]
            if rnames[k] == "ASP":
                neg_atoms[k] = [maps[k][a] for a in ("OD1", "OD2") if a in maps[k]]
            elif rnames[k] == "GLU":
                neg_atoms[k] = [maps[k][a] for a in ("OE1", "OE2") if a in maps[k]]
        aux = {"pos_atoms": pos_atoms, "neg_atoms": neg_atoms}
    else:
        aux = {"res_atoms": [np.array(by_res[keep[k]]) for k in range(n)]}
    return aux, pos, box


def cell_stats(err, dist):
    buckets = {}
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        bm = (dist >= lo) & (dist < hi)
        buckets[f"{lo}-{hi}"] = {
            "n": int(bm.sum()), "errors": int((err & bm).sum()),
            "error_rate": float(err[bm].mean()) if bm.sum() else None}
    return {
        "n": int(len(err)), "error_rate": float(err.mean()),
        "share_errors_within_0.3A": float((dist[err] < 0.3).mean()) if err.any() else None,
        "median_dist_errors": float(np.median(dist[err])) if err.any() else None,
        "median_dist_correct": float(np.median(dist[~err])) if (~err).any() else None,
        "buckets": buckets}


def main():
    t0 = time.time()
    out = {"verification": {}, "salt": {}, "contact": {}}

    # ---- Phase A: rebuild identity for the test replicas and verify
    # ---- exact equality against the phen caches. Any mismatch aborts.
    # ---- If a checkpoint from a previous fully-verified run exists,
    # ---- reuse it (verification results are preserved verbatim).
    ident = {}  # (phen, tid) -> dict with org/pi/pj/aux/pos/box
    failures = []
    ckpt_npz = Path("diag/diag3_ident.npz")
    ckpt_json = Path("diag/diag3_verification.json")
    if ckpt_npz.exists() and ckpt_json.exists():
        saved = json.loads(ckpt_json.read_text())
        out["verification"] = saved["verification"]
        if saved.get("failures"):
            print("checkpoint records verification failures; aborting",
                  flush=True)
            sys.exit(1)
        z = np.load(ckpt_npz)
        pos_by_tid = {}
        for phen in ("salt", "contact"):
            for test in TESTS:
                for r in (1, 2, 3):
                    tid = f"atlas-{test}-analysis-R{r}"
                    if tid not in pos_by_tid:
                        p_, _i, _ip, b_, _n = load_replica(tid)
                        pos_by_tid[tid] = (p_, float(b_))
                    pos, box = pos_by_tid[tid]
                    aux, _, _ = aux_and_pos(tid, phen, pos=pos, box=box)
                    ident[(phen, tid)] = {
                        "org": z[f"{phen}|{tid}|org"],
                        "pi": z[f"{phen}|{tid}|pi"],
                        "pj": z[f"{phen}|{tid}|pj"],
                        "aux": aux, "pos": pos, "box": box}
        print("identity loaded from checkpoint; verification had "
              "passed for all 12 replicas in the previous run",
              flush=True)
    else:
        store = {}
        for phen in ("salt", "contact"):
            for test in TESTS:
                for r in (1, 2, 3):
                    tid = f"atlas-{test}-analysis-R{r}"
                    X, S, Y, V, O, PI, PJ, aux, pos, box = rebuild(tid, phen)
                    z = np.load(f"phen_{phen}_{tid}.npz")
                    chk = {
                        "rows": int(len(S)),
                        "x_equal": bool(np.array_equal(X, z["X"])),
                        "state_equal": bool(np.array_equal(S, z["state"])),
                        "y_equal": bool(np.array_equal(Y, z["Y"])),
                        "valid_equal": bool(np.array_equal(V, z["valid"])),
                    }
                    out["verification"][f"{phen}/{tid}"] = chk
                    print("verify", phen, tid, chk, flush=True)
                    if not all([chk["x_equal"], chk["state_equal"],
                                chk["y_equal"], chk["valid_equal"]]):
                        failures.append(f"{phen}/{tid}")
                    ident[(phen, tid)] = {"org": O, "pi": PI, "pj": PJ,
                                          "aux": aux, "pos": pos, "box": box}
                    store[f"{phen}|{tid}|org"] = O
                    store[f"{phen}|{tid}|pi"] = PI
                    store[f"{phen}|{tid}|pj"] = PJ
        np.savez(ckpt_npz, **store)
        ckpt_json.write_text(json.dumps(
            {"verification": out["verification"], "failures": failures},
            indent=1, default=str))
        print("identity checkpoint saved", flush=True)
    if failures:
        out["aborted"] = ("identity verification failed for: "
                           + ", ".join(failures))
        Path("diag/results_diag3.json").write_text(
            json.dumps(out, indent=1, default=str))
        print("ABORT: identity verification failed:", failures, flush=True)
        sys.exit(1)
    print("all identity verifications passed", flush=True)

    # ---- Phase B: model + boundary analysis per cell.
    # ---- Cells already present in a previous partial results file are
    # ---- kept verbatim; cap() still runs for them (in the original
    # ---- loop order) so the shared RNG is consumed identically.
    prior = {}
    res_path = Path("diag/results_diag3.json")
    if res_path.exists():
        try:
            prev = json.loads(res_path.read_text())
            for phen in ("salt", "contact"):
                prior[phen] = {
                    t: {task: {int(lg): cell
                               for lg, cell in cells.items()}
                        for task, cells in tasks.items()}
                    for t, tasks in prev.get(phen, {}).items()}
            print("loaded prior cell results:",
                  {p: sum(len(c) for t in prior[p].values()
                          for c in t.values()) for p in prior},
                  flush=True)
        except Exception as e:
            print("could not load prior results:", e, flush=True)
            prior = {}
    # Seed BOTH phenomenon subtrees before the loop: every write of
    # `out` (per-cell and per-phenomenon saves) must always carry all
    # previously computed cells, otherwise a salt-phase save would
    # clobber the contact cells on disk.
    out["salt"] = prior.get("salt", {})
    out["contact"] = prior.get("contact", {})
    for phen in ("salt", "contact"):
        thr = THR[phen]
        for test in TESTS:
            # Build this test's training pool by filling preallocated
            # arrays replica by replica (same protein/replica order
            # as a plain concatenation, so the arrays are identical)
            # and free it before the next test: the transient peak
            # stays near one pool instead of parts + output copies.
            tids = [f"atlas-{p}-analysis-{r}" for p in PROTEINS
                    if p != test for r in ("R1", "R2", "R3")]
            nrows = 0
            dt = None
            for tid in tids:
                z = np.load(f"phen_{phen}_{tid}.npz")
                nrows += int(z["state"].shape[0])
                if dt is None:
                    dt = (z["X"].dtype, z["X"].shape[1], z["state"].dtype,
                          z["Y"].dtype, z["Y"].shape[1], z["valid"].dtype)
            Xtr = np.empty((nrows, dt[1]), dtype=dt[0])
            Str = np.empty(nrows, dtype=dt[2])
            Ytr = np.empty((nrows, dt[4]), dtype=dt[3])
            Vtr = np.empty((nrows, dt[4]), dtype=dt[5])
            o = 0
            for tid in tids:
                x, s, y, v, _ = build_phen(tid, phen)
                k = len(s)
                Xtr[o:o + k] = x; Str[o:o + k] = s
                Ytr[o:o + k] = y; Vtr[o:o + k] = v
                o += k
                del x, s, y, v
            out[phen].setdefault(test, {})
            for task, want in (("formation", 0), ("dissociation", 1)):
                out[phen][test].setdefault(task, {})
                for lag in (10, 50):
                    li = LAG_IDX[lag]
                    mtr = (Str == want) & (Vtr[:, li] > 0)
                    ytr = Ytr[mtr, li] if want == 0 else ~Ytr[mtr, li]
                    Xf, yf = cap(Xtr[mtr], ytr)
                    if lag in out[phen][test][task]:
                        print("skip (already computed)", phen, test, task,
                              lag, flush=True)
                        continue
                    g = HistGradientBoostingClassifier(**GBM).fit(Xf, yf)
                    errs, dists = [], []
                    mismatches = 0
                    for r in (1, 2, 3):
                        tid = f"atlas-{test}-analysis-R{r}"
                        z = np.load(f"phen_{phen}_{tid}.npz")
                        m = (z["state"] == want) & (z["valid"][:, li] > 0)
                        if m.sum() == 0:
                            continue
                        p = g.predict_proba(z["X"][m])[:, 1]
                        y = z["Y"][m, li] if want == 0 else ~z["Y"][m, li]
                        errs.append((p >= 0.5) != y)
                        idn = ident[(phen, tid)]
                        dmin = future_dmin(phen, idn["pos"], idn["box"],
                                           idn["aux"], idn["org"][m],
                                           idn["pi"][m], idn["pj"][m], lag)
                        mismatches += int(((dmin <= thr)
                                           != z["Y"][m, li]).sum())
                        dists.append(np.abs(dmin - thr))
                    err = np.concatenate(errs); dist = np.concatenate(dists)
                    cell = cell_stats(err, dist)
                    cell["state_mismatches"] = mismatches
                    cell["void"] = bool(mismatches > 0)
                    out[phen][test][task][lag] = cell
                    print("diag3", phen, test, task, lag,
                          "n", cell["n"], "err", round(cell["error_rate"], 4),
                          "share<0.3A", cell["share_errors_within_0.3A"],
                          "state_mismatches", mismatches, flush=True)
                    Path("diag/results_diag3.json").write_text(
                        json.dumps(out, indent=1, default=str))
                    print("cell result saved", flush=True)
            del Xtr, Str, Ytr, Vtr
        Path("diag/results_diag3.json").write_text(
            json.dumps(out, indent=1, default=str))
        print("partial results saved after", phen, flush=True)
    out["runtime_sec"] = time.time() - t0
    Path("diag/results_diag3.json").write_text(
        json.dumps(out, indent=1, default=str))
    print("saved diag/results_diag3.json", flush=True)


if __name__ == "__main__":
    main()
