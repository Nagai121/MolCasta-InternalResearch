"""DESIGN13 D4: where the errors concentrate.

Stages (run sequentially, each writes a partial JSON):
  axis1   leave-one-protein-out rotation, grid protocol, lag 10 only.
          Saves held-out predictions to diag/d4_preds/.
  axis3   HB pair-property bins (audit 3 setup: base+win, pooled cap
          150k, seed 0, tests 1mix_A / 2qt4_A, lags 10 / 50).
  axis24  axis 2 (horizon) + axis 4 (probability range) from saved
          predictions (d4_preds from axis 1, d2_preds from D2).
  assemble  merge partials into diag/results_diag4.json.

Memory care: fits run one at a time, and before each fit (and before
loading a full trajectory) the stage waits until MemAvailable is
above MEM_GATE_MB.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")

from sklearn.ensemble import HistGradientBoostingClassifier
from rod_eval import evaluate

WS = Path(".")
DIAG = Path("diag")
WORK = DIAG / "d4_work"
PRED_DIR = DIAG / "d4_preds"
D2_PRED_DIR = DIAG / "d2_preds"

PROTEINS = ["1bgf_A", "1ifg_A", "1j8r_A", "1mix_A", "1msc_A", "1qw2_A",
            "2b0a_A", "2cg7_A", "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A",
            "3hvv_A", "5ydn_A"]
GBM_GRID = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=63,
                random_state=0)
CAP_GRID = 40_000
LAG10_LI = 3          # phenomena.LAGS = [1,2,5,10,...]; lag 10 -> idx 3
MEM_GATE_MB = 600


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def mem_available_mb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return 0


def wait_mem(tag, gate=MEM_GATE_MB, max_wait_s=3 * 3600):
    waited = 0
    while mem_available_mb() < gate:
        if waited == 0:
            log(f"wait_mem({tag}): MemAvailable {mem_available_mb()} MB "
                f"< {gate} MB, waiting")
        time.sleep(20)
        waited += 20
        if waited > max_wait_s:
            log(f"wait_mem({tag}): gave up after {waited}s, proceeding")
            return
    if waited:
        log(f"wait_mem({tag}): proceeding after {waited}s")


def safe_metrics(y, p):
    """AUC / Log Loss with single-class guards."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    out = {"auc": None, "logloss": None}
    if len(np.unique(y)) > 1 and len(np.unique(p)) > 1:
        try:
            out["auc"] = float(evaluate(y, p)["auc"])
        except Exception:
            out["auc"] = None
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    out["logloss"] = float(-np.mean(y * np.log(pc)
                                    + (1 - y) * np.log(1 - pc)))
    return out


def bin_stats(bin_idx, n_bins, labels, err):
    """Per-bin concentration table (DESIGN13 fixed measure)."""
    err = np.asarray(err, dtype=bool)
    tot_n = int(len(err))
    tot_e = int(err.sum())
    rows = []
    for i in range(n_bins):
        m = bin_idx == i
        n = int(m.sum())
        e = int(err[m].sum()) if n else 0
        eshare = (e / tot_e) if tot_e else 0.0
        sshare = (n / tot_n) if tot_n else 0.0
        rows.append({
            "bin": labels[i],
            "n": n,
            "errors": e,
            "error_rate": (e / n) if n else None,
            "error_share": float(eshare),
            "sample_share": float(sshare),
            "ratio": float(eshare / sshare) if sshare > 0 else None,
        })
    return rows


# ---------------------------------------------------------------- axis 1

def axis1_prep(phen):
    """Per protein, save lag-10 masked arrays for both cells."""
    from phenomena import build_phen
    WORK.mkdir(parents=True, exist_ok=True)
    counts = {}
    for p in PROTEINS:
        Xs, Ss, Ys, Vs = [], [], [], []
        for r in ("R1", "R2", "R3"):
            x, s, y, v, _ = build_phen(f"atlas-{p}-analysis-{r}", phen)
            Xs.append(x); Ss.append(s); Ys.append(y); Vs.append(v)
        X = np.concatenate(Xs); S = np.concatenate(Ss)
        Y = np.concatenate(Ys); V = np.concatenate(Vs)
        del Xs, Ss, Ys, Vs
        li = LAG10_LI
        mf = V[:, li] & ~S
        mb = V[:, li] & S
        np.save(WORK / f"{phen}_form_{p}_X.npy", X[mf])
        np.save(WORK / f"{phen}_form_{p}_y.npy",
                np.asarray(Y[mf, li], dtype=bool))
        np.save(WORK / f"{phen}_bond_{p}_X.npy", X[mb])
        np.save(WORK / f"{phen}_bond_{p}_y.npy",
                np.asarray(~Y[mb, li], dtype=bool))
        counts[p] = {"form": int(mf.sum()), "bond": int(mb.sum())}
        del X, S, Y, V
        log(f"axis1 prep {phen} {p}: form {counts[p]['form']} "
            f"bond {counts[p]['bond']}")
    return counts


def axis1_cell(phen, cell, held, counts):
    """One rotation fit. cell in {'form','bond'}; returns metrics dict
    or a skip record. Saves predictions to PRED_DIR."""
    task = "formation" if cell == "form" else "dissociation"
    train_prots = [p for p in PROTEINS if p != held]
    ys = {p: np.load(WORK / f"{phen}_{cell}_{p}_y.npy") for p in PROTEINS}
    pool_pos = int(sum(int(ys[p].sum()) for p in train_prots))
    pool_n = int(sum(len(ys[p]) for p in train_prots))
    pool_neg = pool_n - pool_pos
    n_test = int(len(ys[held]))
    if pool_pos < 50 or pool_neg < 50 or n_test < 100:
        return {"held_out": held, "skipped": True,
                "reason": f"pool_pos {pool_pos} pool_neg {pool_neg} "
                          f"n_test {n_test}"}
    # resume: predictions from an earlier (interrupted) run are reused;
    # the record is a pure function of (y, p), so this changes nothing.
    pred_file = PRED_DIR / f"{phen}_{task}_lag10_test-{held}.npz"
    if pred_file.exists():
        z = np.load(pred_file)
        y_r = np.asarray(z["y"]); p_r = np.asarray(z["p"], dtype=float)
        err_r = (p_r >= 0.5) != y_r
        met_r = safe_metrics(y_r, p_r)
        log(f"axis1 {phen} {task} test={held}: reusing saved predictions")
        return {"held_out": held, "n": int(len(y_r)),
                "pos_rate": float(y_r.mean()),
                "error_rate": float(err_r.mean()),
                "errors": int(err_r.sum()),
                "auc": met_r["auc"], "logloss": met_r["logloss"]}
    # replicate grid_run.cap_mask exactly: fresh default_rng(0), one
    # choice call per training protein (ascending order) whose masked
    # count exceeds the cap; positions depend only on counts.
    rng = np.random.default_rng(0)
    Xparts, yparts = [], []
    for p in train_prots:
        y_p = ys[p]
        cnt = len(y_p)
        if cnt > CAP_GRID:
            sel = rng.choice(cnt, CAP_GRID, replace=False)
        else:
            sel = np.arange(cnt)
        Xp = np.load(WORK / f"{phen}_{cell}_{p}_X.npy", mmap_mode="r")
        Xparts.append(np.asarray(Xp[sel]))
        yparts.append(y_p[sel])
    Xtr = np.concatenate(Xparts); ytr = np.concatenate(yparts)
    del Xparts, yparts, ys
    Xte = np.load(WORK / f"{phen}_{cell}_{held}_X.npy")
    yte = np.load(WORK / f"{phen}_{cell}_{held}_y.npy")
    wait_mem(f"axis1 {phen} {task} test={held}")
    m = HistGradientBoostingClassifier(**GBM_GRID)
    m.fit(Xtr, ytr)
    del Xtr, ytr
    p = m.predict_proba(Xte)[:, 1]
    del m, Xte
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        PRED_DIR / f"{phen}_{task}_lag10_test-{held}.npz",
        y=np.asarray(yte, dtype=bool), p=np.asarray(p, dtype=np.float32))
    err = (p >= 0.5) != yte
    met = safe_metrics(yte, p)
    rec = {"held_out": held, "n": int(len(yte)),
           "pos_rate": float(yte.mean()),
           "error_rate": float(err.mean()),
           "errors": int(err.sum()),
           "auc": met["auc"], "logloss": met["logloss"]}
    del p, yte, err
    return rec


def stage_axis1():
    out = {"protocol": "LOPO rotation, grid protocol (phen base, "
                       "HistGBM 400/0.06/63 seed 0, cap 40000/protein "
                       "seed 0), lag 10 frames",
           "cells": {}}
    for phen in ("hb", "salt", "contact"):
        counts = axis1_prep(phen)
        for cell, task in (("form", "formation"), ("bond", "dissociation")):
            key = f"{phen}|{task}|lag10"
            per = {}
            skipped = []
            for held in PROTEINS:
                rec = axis1_cell(phen, cell, held, counts)
                if rec.get("skipped"):
                    skipped.append(rec)
                else:
                    per[held] = rec
                log(f"axis1 {key} held={held} "
                    f"{'SKIP' if rec.get('skipped') else rec['error_rate']}")
                # incremental dump so an interruption loses at most
                # the cell currently being fitted (shares are filled
                # in when the cell key completes, below)
                out["cells"][key] = {
                    "per_protein": per, "skipped": skipped,
                    "total_errors": int(sum(r["errors"]
                                            for r in per.values())),
                    "total_n": int(sum(r["n"] for r in per.values()))}
                (DIAG / "d4_axis1.json").write_text(json.dumps(out,
                                                               indent=1))
            tot_e = sum(r["errors"] for r in per.values())
            tot_n = sum(r["n"] for r in per.values())
            for prot, r in per.items():
                r["error_share"] = (r["errors"] / tot_e) if tot_e else 0.0
                r["sample_share"] = (r["n"] / tot_n) if tot_n else 0.0
                r["ratio"] = (r["error_share"] / r["sample_share"]
                              if r["sample_share"] > 0 else None)
            out["cells"][key] = {"per_protein": per, "skipped": skipped,
                                 "total_errors": int(tot_e),
                                 "total_n": int(tot_n)}
            log(f"axis1 {key} done: total errors {tot_e} / {tot_n}")
        # free this phenomenon's work files
        for f in WORK.glob(f"{phen}_*.npy"):
            f.unlink()
    (DIAG / "d4_axis1.json").write_text(json.dumps(out, indent=1))
    log("axis1 stage complete")


# ---------------------------------------------------------------- axis 3

TESTS_A3 = ["1mix_A", "2qt4_A"]
LAGS_A3 = {10: 3, 50: 5}
CAP_A3 = 150_000
DIST_EDGES = [0.0, 3.5, 4.5, 5.5, 6.0]
DIST_LABELS = ["[0,3.5)", "[3.5,4.5)", "[4.5,5.5)", "[5.5,6.0]"]
DONOR_LABELS = {0: "backbone_N", 1: "sidechain_N", 2: "sidechain_O"}
ACCEPTOR_LABELS = {0: "backbone_O", 1: "sidechain_O"}


def _dihedral(p0, p1, p2, p3, box):
    """Mirror of rich_build._dihedral, vectorised over rows."""
    from phenomena import _mic
    b0 = _mic(p1 - p0, box); b1 = _mic(p2 - p1, box); b2 = _mic(p3 - p2, box)
    b1n = b1 / np.maximum(1e-9, np.linalg.norm(b1, axis=1, keepdims=True))
    v = b0 - (b0 * b1n).sum(axis=1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(axis=1, keepdims=True) * b1n
    x = (v * w).sum(axis=1)
    y = (np.cross(b1n, v) * w).sum(axis=1)
    return np.arctan2(y, x)


def hb_enumeration(tid):
    """Rebuild win_build's donor/acceptor enumeration for one replica.
    Returns (donor_kind_by_atom, acceptor_kind_by_atom, maps)."""
    from phenomena import _res_maps, _anchor, DONOR_N, DONOR_O, ACCEPTOR_O
    maps, rnames, by_res, keep = _res_maps(tid)
    n = len(maps)
    d_kind = {}
    a_kind = {}
    for k in range(n):
        rn = rnames[k]
        # backbone N donor, kind 0 (PRO backbone N never occurs as a
        # donor atom in the win caches, so mapping it is harmless)
        d_kind[maps[k]["N"]] = 0
        for an in DONOR_N.get(rn, ()):
            if an in maps[k]:
                d_kind[maps[k][an]] = 1
        for an in DONOR_O.get(rn, ()):
            if an in maps[k]:
                d_kind[maps[k][an]] = 2
        a_kind[maps[k]["O"]] = 0
        if "OXT" in maps[k]:
            a_kind[maps[k]["OXT"]] = 0
        for an in ACCEPTOR_O.get(rn, ()):
            if an in maps[k]:
                a_kind[maps[k][an]] = 1
    return d_kind, a_kind, maps, rnames


def residue_ss_classes(tid, frames_needed):
    """Per needed origin frame: SS class per residue ordinal.
    Returns dict frame -> int8 array (0 other, 1 helix, 2 sheet)."""
    from features_real import load_replica
    from phenomena import _res_maps
    maps, rnames, by_res, keep = _res_maps(tid)
    n = len(maps)
    N_at = np.array([maps[k]["N"] for k in range(n)])
    CA_at = np.array([maps[k]["CA"] for k in range(n)])
    C_at = np.array([maps[k]["C"] for k in range(n)])
    wait_mem(f"axis3 load_replica {tid}")
    pos, idx, is_pro, box, nres = load_replica(tid)
    box = float(box)
    out = {}
    for f in frames_needed:
        P = pos[int(f)]
        phi = np.full(n, np.nan)
        psi = np.full(n, np.nan)
        if n > 1:
            phi[1:] = np.degrees(_dihedral(
                P[C_at[:-1]], P[N_at[1:]], P[CA_at[1:]], P[C_at[1:]], box))
            psi[:-1] = np.degrees(_dihedral(
                P[N_at[:-1]], P[CA_at[:-1]], P[C_at[:-1]], P[N_at[1:]], box))
        cls = np.zeros(n, dtype=np.int8)
        helix = (phi >= -100) & (phi <= -30) & (psi >= -80) & (psi <= -10)
        sheet = (phi >= -180) & (phi <= -80) & (psi >= 80) & (psi <= 180)
        cls[helix] = 1
        cls[sheet] = 2
        out[int(f)] = cls
    del pos
    return out


def stage_axis3():
    from window_eval import GBM as GBM_WIN
    rng = np.random.default_rng(0)   # audit37's shared RNG, same order
    out = {"protocol": "audit 3 setup: base+win, HistGBM window_eval "
                       "config, pooled cap 150000 seed 0 (single shared "
                       "RNG consumed in audit37 order)",
           "cells": {}}
    prev = DIAG / "d4_axis3.json"
    if prev.exists():
        try:
            old = json.loads(prev.read_text())
            if isinstance(old.get("cells"), dict) and old["cells"]:
                out = old
                log(f"axis3 resume: {len(out['cells'])} cells already "
                    f"done: {sorted(out['cells'])}")
        except Exception as e:
            log(f"axis3 resume: could not read previous results ({e})")
    for test in TESTS_A3:
        train_prots = [p for p in PROTEINS if p != test]
        # pass 1: masked counts per (task, lag, protein, replica)
        counts = {}   # (want, li) -> list of (p, r, cnt) in order
        for want in (0, 1):
            for li in LAGS_A3.values():
                counts[(want, li)] = []
        for p in train_prots:
            for r in (1, 2, 3):
                z = np.load(f"win_hb_atlas-{p}-analysis-R{r}.npz")
                S = z["state"]; V = z["valid"]
                for want in (0, 1):
                    for li in LAGS_A3.values():
                        m = (S == want) & (V[:, li] > 0)
                        counts[(want, li)].append((p, r, int(m.sum())))
                del z
        # draws in audit37 order: task formation, dissociation; lag 10, 50
        draws = {}
        for task, want in (("formation", 0), ("dissociation", 1)):
            for lag, li in LAGS_A3.items():
                segs = counts[(want, li)]
                total = sum(c for _, _, c in segs)
                if total > CAP_A3:
                    sel = rng.choice(total, CAP_A3, replace=False)
                else:
                    sel = np.arange(total)
                draws[(task, lag)] = (np.sort(sel), segs, total)
        # per-cell gather / fit / evaluate
        for task, want in (("formation", 0), ("dissociation", 1)):
            for lag, li in LAGS_A3.items():
                sel, segs, total = draws[(task, lag)]
                if f"{test}|{task}|lag{lag}" in out["cells"]:
                    # draws above already consumed this cell's share of
                    # the shared RNG, so skipping the fit keeps the
                    # stream identical for the remaining cells
                    log(f"axis3 {test}|{task}|lag{lag}: already done, "
                        f"skipping fit")
                    continue
                Xparts, yparts = [], []
                starts = {}
                off = 0
                for (p, r, c) in segs:
                    starts[(p, r)] = (off, c)
                    off += c
                for (p, r, c) in segs:
                    if c == 0:
                        continue
                    s0 = starts[(p, r)][0]
                    loc = sel[(sel >= s0) & (sel < s0 + c)] - s0
                    if len(loc) == 0:
                        continue
                    z = np.load(f"win_hb_atlas-{p}-analysis-R{r}.npz")
                    m = (z["state"] == want) & (z["valid"][:, li] > 0)
                    XW = np.concatenate([z["X"], z["W"]], axis=1)[m]
                    yy = z["Y"][m, li] if want == 0 else ~z["Y"][m, li]
                    Xparts.append(XW[loc]); yparts.append(yy[loc])
                    del z, XW, yy
                Xtr = np.concatenate(Xparts); ytr = np.concatenate(yparts)
                del Xparts, yparts
                wait_mem(f"axis3 {test} {task} lag{lag}")
                g = HistGradientBoostingClassifier(**GBM_WIN).fit(Xtr, ytr)
                del Xtr, ytr
                # test evaluation, per replica (identity needed)
                ys, ps, dda, bur, dcls, acls, ss = [], [], [], [], [], [], []
                for r in (1, 2, 3):
                    tid = f"atlas-{test}-analysis-R{r}"
                    z = np.load(f"win_hb_{tid}.npz")
                    m = (z["state"] == want) & (z["valid"][:, li] > 0)
                    if m.sum() == 0:
                        del z
                        continue
                    XW = np.concatenate([z["X"], z["W"]], axis=1)[m]
                    yy = z["Y"][m, li] if want == 0 else ~z["Y"][m, li]
                    pp = g.predict_proba(XW)[:, 1]
                    del XW
                    d_kind_map, a_kind_map, maps, rnames = \
                        hb_enumeration(tid)
                    dres = z["d_res"][m]; ares = z["a_res"][m]
                    dat = z["d_atom"][m]; aat = z["a_atom"][m]
                    org = z["origin"][m]
                    frames_needed = sorted(set(int(v) for v in org))
                    ss_by_frame = residue_ss_classes(tid, frames_needed)
                    ss_d = np.empty(len(yy), dtype=np.int8)
                    ss_a = np.empty(len(yy), dtype=np.int8)
                    for f in frames_needed:
                        fm = org == f
                        cls = ss_by_frame[f]
                        ss_d[fm] = cls[dres[fm]]
                        ss_a[fm] = cls[ares[fm]]
                    pair_ss = np.where(
                        (ss_d == 1) & (ss_a == 1), 0,
                        np.where((ss_d == 2) & (ss_a == 2), 1, 2))
                    ys.append(yy); ps.append(pp)
                    dda.append(z["X"][m][:, 0])
                    bur.append(z["X"][m][:, 12].astype(np.float64)
                               + z["X"][m][:, 13].astype(np.float64))
                    dcls.append(np.array([d_kind_map[int(a)] for a in dat]))
                    acls.append(np.array([a_kind_map[int(a)] for a in aat]))
                    ss.append(pair_ss)
                    del z
                del g
                y = np.concatenate(ys); p = np.concatenate(ps)
                dda = np.concatenate(dda); bur = np.concatenate(bur)
                dcls = np.concatenate(dcls); acls = np.concatenate(acls)
                ss = np.concatenate(ss)
                del ys, ps
                err = (p >= 0.5) != y
                key = f"{test}|{task}|lag{lag}"
                cell = {"test": test, "task": task, "lag_frames": lag,
                        "n": int(len(y)), "errors": int(err.sum()),
                        "error_rate": float(err.mean()),
                        "axes": {}}
                didx = np.clip(np.searchsorted(DIST_EDGES, dda,
                                               side="right") - 1, 0, 3)
                cell["axes"]["distance"] = bin_stats(
                    didx, 4, DIST_LABELS, err)
                cell["n_distance_above_6.0"] = int((dda > 6.0).sum())
                pair_idx = dcls * 2 + acls
                pair_labels = [f"{DONOR_LABELS[d]} x {ACCEPTOR_LABELS[a]}"
                               for d in (0, 1, 2) for a in (0, 1)]
                cell["axes"]["donor_acceptor_class"] = bin_stats(
                    pair_idx, 6, pair_labels, err)
                q1, q2 = np.quantile(bur, [1 / 3, 2 / 3])
                eidx = (bur > q1).astype(int) + (bur > q2).astype(int)
                cell["axes"]["exposure_tertiles"] = {
                    "edges": [float(q1), float(q2)],
                    "bins": bin_stats(eidx, 3,
                                      ["tertile1_low", "tertile2_mid",
                                       "tertile3_high"], err)}
                cell["axes"]["ss_context"] = bin_stats(
                    ss, 3, ["both_helix", "both_sheet", "mixed_or_other"],
                    err)
                out["cells"][key] = cell
                log(f"axis3 {key}: n {len(y)} err {err.mean():.4f}")
                (DIAG / "d4_axis3.json").write_text(json.dumps(out,
                                                               indent=1))
                del y, p, err, dda, bur, dcls, acls, ss
    (DIAG / "d4_axis3.json").write_text(json.dumps(out, indent=1))
    log("axis3 stage complete")


# --------------------------------------------------------------- axis 2/4

PROB_EDGES = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
PROB_LABELS = ["[0,0.1)", "[0.1,0.3)", "[0.3,0.5)", "[0.5,0.7)",
               "[0.7,0.9)", "[0.9,1.0]"]


def prob_bin_idx(p):
    return np.clip(np.searchsorted(PROB_EDGES, p, side="right") - 1, 0, 5)


def prob_axis(y, p):
    err = (p >= 0.5) != y
    bins = bin_stats(prob_bin_idx(p), 6, PROB_LABELS, err)
    conf = err & ((p >= 0.9) | (p <= 0.1))
    return {"bins": bins,
            "n": int(len(y)), "errors": int(err.sum()),
            "confident_errors": int(conf.sum()),
            "confident_error_share": (float(conf.sum() / err.sum())
                                      if err.sum() else 0.0)}


def stage_axis24():
    out2 = {"source": "diag/d2_preds (D2, test 1mix_A, grid protocol)",
            "groups": {}}
    out4 = {"from_axis1": {"groups": {}}, "from_d2": {"groups": {}}}
    # ---- axis 4 from axis-1 predictions
    a1_groups = {}
    if PRED_DIR.exists():
        for f in sorted(PRED_DIR.glob("*_lag10_test-*.npz")):
            phen, task = f.name.split("_")[0], f.name.split("_")[1]
            z = np.load(f)
            a1_groups.setdefault((phen, task), []).append(
                (np.asarray(z["y"]), np.asarray(z["p"], dtype=float)))
    for (phen, task), parts in sorted(a1_groups.items()):
        y = np.concatenate([a for a, _ in parts])
        p = np.concatenate([b for _, b in parts])
        out4["from_axis1"]["groups"][f"{phen}|{task}"] = prob_axis(y, p)
    if a1_groups:
        y = np.concatenate([a for parts in a1_groups.values()
                            for a, _ in parts])
        p = np.concatenate([b for parts in a1_groups.values()
                            for _, b in parts])
        out4["from_axis1"]["overall"] = prob_axis(y, p)
    # ---- D2 predictions: axis 2 + axis 4
    d2_files = sorted(D2_PRED_DIR.glob("*.npz")) if D2_PRED_DIR.exists() \
        else []
    if not d2_files:
        out2["status"] = "blocked: diag/d2_preds absent or empty"
        out4["from_d2"] = {"status": "blocked: diag/d2_preds absent "
                                      "or empty"}
        log("axis24: d2_preds absent -> axis2 and axis4-from-d2 blocked")
    else:
        out2["status"] = "ok"
        groups = {}
        a4_groups = {}
        for f in d2_files:
            stem = f.name[:-4]                    # phen_task_lag{n}
            phen, rest = stem.split("_", 1)
            task, lag_s = rest.rsplit("_lag", 1)
            lag = int(lag_s)
            z = np.load(f)
            y = np.asarray(z["y"]); p = np.asarray(z["p"], dtype=float)
            err = (p >= 0.5) != y
            g = groups.setdefault((phen, task), {})
            g[lag] = {"lag_frames": lag, "n": int(len(y)),
                      "errors": int(err.sum()),
                      "error_rate": float(err.mean())}
            a4_groups.setdefault((phen, task), []).append((y, p))
        for (phen, task), g in sorted(groups.items()):
            tot_e = sum(v["errors"] for v in g.values())
            lags = {}
            for lag in sorted(g):
                v = dict(g[lag])
                v["error_share"] = (v["errors"] / tot_e) if tot_e else 0.0
                lags[str(lag)] = v
            out2["groups"][f"{phen}|{task}"] = {
                "lags": lags, "total_errors": int(tot_e)}
        for (phen, task), parts in sorted(a4_groups.items()):
            y = np.concatenate([a for a, _ in parts])
            p = np.concatenate([b for _, b in parts])
            out4["from_d2"]["groups"][f"{phen}|{task}"] = prob_axis(y, p)
        y = np.concatenate([a for parts in a4_groups.values()
                            for a, _ in parts])
        p = np.concatenate([b for parts in a4_groups.values()
                            for _, b in parts])
        out4["from_d2"]["overall"] = prob_axis(y, p)
        log(f"axis24: processed {len(d2_files)} d2 prediction files")
    (DIAG / "d4_axis24.json").write_text(
        json.dumps({"axis2_horizon": out2,
                    "axis4_probability_range": out4}, indent=1))
    log("axis24 stage complete")


def stage_assemble():
    res = {"diagnostic": "DESIGN13 D4 error concentration",
           "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "concentration_rule": "bin ratio (error share / sample "
                                 "share) >= 1.5 counts as a "
                                 "concentration; errors are "
                                 "threshold-0.5 classification errors"}
    a1 = DIAG / "d4_axis1.json"
    a3 = DIAG / "d4_axis3.json"
    a24 = DIAG / "d4_axis24.json"
    res["axis1_protein"] = json.loads(a1.read_text()) if a1.exists() \
        else {"status": "missing"}
    res["axis3_pair_properties"] = json.loads(a3.read_text()) \
        if a3.exists() else {"status": "missing"}
    if a24.exists():
        d = json.loads(a24.read_text())
        res["axis2_horizon"] = d["axis2_horizon"]
        res["axis4_probability_range"] = d["axis4_probability_range"]
    else:
        res["axis2_horizon"] = {"status": "missing"}
        res["axis4_probability_range"] = {"status": "missing"}
    (DIAG / "results_diag4.json").write_text(json.dumps(res, indent=1))
    log("assembled diag/results_diag4.json")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage == "axis1":
        stage_axis1()
    elif stage == "axis3":
        stage_axis3()
    elif stage == "axis24":
        stage_axis24()
    elif stage == "assemble":
        stage_assemble()
    else:
        raise SystemExit(f"unknown stage {stage}")
