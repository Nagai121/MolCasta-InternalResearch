"""DESIGN13 D1: leakage ceiling measurement (HB formation, lag 10).

Arms: F0 = base14(t)+rich104(t); F1 = F0 + base14(t+1); F5 = F0 +
base14(t+5); F10 = F0 + base14(t+10) (sanity anchor, AUC must be ~1).

base-14 at shifted frames is recomputed from the MiniTopol
coordinates for the identical campaign sample rows, replicating
win_build.py / phenomena.py HB definitions column-for-column.

Checks (DESIGN13): Delta=0 recomputation on 1mix_A R1 (all rows)
must match the win cache X (max abs diff < 1e-6); per-protein row
counts must equal campaign095.load's counts; F10 AUC ~ 1.0 or the
pipeline is declared broken.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica
from phenomena import (_pd, _mic, _res_maps, _anchor, DONOR_N, DONOR_O,
                       ACCEPTOR_O, HB_DIST, LAGS)
from campaign095 import PROTEINS, LAG, cap_idx, load as campaign_load
from rod_eval import evaluate
from sklearn.ensemble import HistGradientBoostingClassifier

DIAG = Path("diag")
CAP = 40000
GBM = dict(max_iter=1500, learning_rate=0.02, max_leaf_nodes=127,
           min_samples_leaf=60, l2_regularization=0.0, random_state=0)
# counts produced by campaign095.load(p) on this machine (asserted below)
EXPECTED_COUNTS = {"1bgf_A": 346042, "1ifg_A": 373182, "1j8r_A": 597836,
                   "1mix_A": 591546, "1msc_A": 363718, "1qw2_A": 267212,
                   "2b0a_A": 488616, "2cg7_A": 354045, "2j6b_A": 273465,
                   "2qev_A": 429810, "2qt4_A": 359711, "2w0g_A": 359552,
                   "3hvv_A": 520977, "5ydn_A": 322875}
RESULTS = DIAG / "results_diag1.json"


def log(*a, **kw):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def enum_da(tid):
    """Donor/acceptor enumeration identical to win_build.build_win."""
    pos, idx, is_pro, box, n = load_replica(tid)
    box = float(box)
    maps, rnames, by_res, keep = _res_maps(tid)
    donors, acceptors = [], []
    for k in range(n):
        rn = rnames[k]
        if not is_pro[k]:
            donors.append((maps[k]["N"], k, 0, maps[k]["CA"]))
        for an in DONOR_N.get(rn, ()):
            if an in maps[k]:
                donors.append((maps[k][an], k, 1, _anchor(maps[k], rn, an)))
        for an in DONOR_O.get(rn, ()):
            if an in maps[k]:
                donors.append((maps[k][an], k, 2, _anchor(maps[k], rn, an)))
        acceptors.append((maps[k]["O"], k, 0, maps[k]["C"]))
        if "OXT" in maps[k]:
            acceptors.append((maps[k]["OXT"], k, 0, maps[k]["C"]))
        for an in ACCEPTOR_O.get(rn, ()):
            if an in maps[k]:
                acceptors.append((maps[k][an], k, 1, _anchor(maps[k], rn, an)))

    def pack(lst):
        return {"atom": np.array([x[0] for x in lst]),
                "res": np.array([x[1] for x in lst]),
                "kind": np.array([x[2] for x in lst]),
                "anc": np.array([x[3] for x in lst])}
    D_, A_ = pack(donors), pack(acceptors)
    d_ord = np.full(int(max(D_["atom"].max(), A_["atom"].max())) + 1, -1, dtype=np.int64)
    a_ord = np.full(len(d_ord), -1, dtype=np.int64)
    d_ord[D_["atom"]] = np.arange(len(D_["atom"]))
    a_ord[A_["atom"]] = np.arange(len(A_["atom"]))
    ar = np.arange(n)
    seq = np.abs(np.subtract.outer(ar, ar))
    diff_res = D_["res"][:, None] != A_["res"][None, :]
    return pos, idx, box, n, seq, diff_res, D_, A_, d_ord, a_ord


def frame_feats(P, CAi, box, seq, diff_res, D_, A_, ii, jj):
    """base-14 for pairs (ii, jj) (donor/acceptor ordinals) at one frame.
    Column order and formulas copied from win_build.build_win."""
    dca = _pd(P[CAi], P[CAi], box)
    burial = ((dca <= 8.0) & (seq >= 1)).sum(axis=1)
    D = _pd(P[D_["atom"]], P[A_["atom"]], box)
    bonded = (D <= HB_DIST) & diff_res
    near = (D <= 4.0) & diff_res
    rd, ra = D_["res"][ii], A_["res"][jj]
    vA = _mic(P[A_["anc"][jj]] - P[A_["atom"][jj]], box)
    vAD = _mic(P[D_["atom"][ii]] - P[A_["atom"][jj]], box)
    cosA = (vA * vAD).sum(axis=1) / np.maximum(
        1e-9, np.linalg.norm(vA, axis=1) * np.linalg.norm(vAD, axis=1))
    vD = _mic(P[D_["anc"][ii]] - P[D_["atom"][ii]], box)
    vDA = -vAD
    cosD = (vD * vDA).sum(axis=1) / np.maximum(
        1e-9, np.linalg.norm(vD, axis=1) * np.linalg.norm(vDA, axis=1))
    cols = [D[ii, jj], dca[rd, ra],
            np.log(np.maximum(seq[rd, ra], 1).astype(np.float64)),
            (D_["kind"][ii] == 0).astype(np.float64),
            (D_["kind"][ii] == 2).astype(np.float64),
            (A_["kind"][jj] == 0).astype(np.float64), cosA, cosD,
            (near.sum(axis=1)[ii] - 1).astype(np.float64),
            (near.sum(axis=0)[jj] - 1).astype(np.float64),
            bonded.any(axis=1)[ii].astype(np.float64),
            bonded.any(axis=0)[jj].astype(np.float64),
            burial[rd].astype(np.float64), burial[ra].astype(np.float64)]
    return np.stack(cols, axis=1).astype(np.float32)


def shifted_rows(ctx, z, delta, row_idx):
    """base-14 at frame origin+delta for the given win-cache rows."""
    pos, idx, box, n, seq, diff_res, D_, A_, d_ord, a_ord = ctx
    CAi = idx["CA"]
    frames = z["origin"][row_idx].astype(np.int64) + delta
    ii = d_ord[z["d_atom"][row_idx]]
    jj = a_ord[z["a_atom"][row_idx]]
    assert (ii >= 0).all() and (jj >= 0).all()
    out = np.empty((len(row_idx), 14), dtype=np.float32)
    for f in np.unique(frames):
        sel = np.where(frames == f)[0]
        out[sel] = frame_feats(pos[int(f)], CAi, box, seq, diff_res,
                               D_, A_, ii[sel], jj[sel])
    return out


def delta0_check():
    tid = "atlas-1mix_A-analysis-R1"
    z = np.load(f"win_hb_{tid}.npz")
    ctx = enum_da(tid)
    rec = shifted_rows(ctx, z, 0, np.arange(len(z["state"])))
    diff = np.abs(rec.astype(np.float64) - z["X"].astype(np.float64))
    return {"replica": tid, "n_rows": int(len(rec)),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean())}


def build_protein(p):
    """Assemble X, R, y, S1, S5, S10 for the campaign rows of protein p."""
    out = DIAG / f"data_{p}.npz"
    if out.exists():
        log("skip build", p)
        return
    Xs, Rs, ys, S1s, S5s, S10s = [], [], [], [], [], []
    li = int(np.where(LAGS == LAG)[0][0])
    for r in (1, 2, 3):
        tid = f"atlas-{p}-analysis-R{r}"
        z = np.load(f"win_hb_{tid}.npz")
        f = np.load(f"rich_hb_{tid}.npz")
        assert len(f["R"]) == len(z["state"])
        m = (~z["state"]) & z["valid"][:, li]
        rows = np.where(m)[0]
        ctx = enum_da(tid)
        Xs.append(z["X"][m]); Rs.append(f["R"][m]); ys.append(z["Y"][m, li])
        S1s.append(shifted_rows(ctx, z, 1, rows))
        S5s.append(shifted_rows(ctx, z, 5, rows))
        S10s.append(shifted_rows(ctx, z, 10, rows))
        log("built", tid, int(m.sum()), flush=True)
        del ctx, z, f
    X = np.concatenate(Xs); R = np.concatenate(Rs); y = np.concatenate(ys)
    assert len(y) == EXPECTED_COUNTS[p], (p, len(y), EXPECTED_COUNTS[p])
    np.savez(out, X=X, R=R, y=y, S1=np.concatenate(S1s),
             S5=np.concatenate(S5s), S10=np.concatenate(S10s))
    log("saved", out, len(y))


def arm_matrix(d, arm, idx=None):
    keys = ["X", "R"]
    if arm in ("F1", "F5", "F10"):
        keys.append(arm.replace("F", "S"))
    if idx is None:
        return np.concatenate([d[k] for k in keys], axis=1)
    return np.concatenate([d[k][idx] for k in keys], axis=1)


def load_protein(p):
    z = np.load(DIAG / f"data_{p}.npz")
    return {k: z[k] for k in z.files}


def run_test(test, arms, results):
    """Memory-lean: stream proteins from disk, keep only capped rows."""
    results.setdefault(test, {})
    for arm in arms:
        t0 = time.time()
        ndim = 132 if arm in ("F1", "F5", "F10") else 118
        ntr = sum(min(EXPECTED_COUNTS[p], CAP) for p in PROTEINS if p != test)
        Xtr = np.empty((ntr, ndim), dtype=np.float32)
        ytr = np.empty(ntr, dtype=bool)
        pos = 0
        for p in PROTEINS:
            if p == test:
                continue
            d = load_protein(p)
            idx = cap_idx(len(d["y"]), CAP, 0)
            blk = arm_matrix(d, arm, idx)
            Xtr[pos:pos + len(idx)] = blk
            ytr[pos:pos + len(idx)] = d["y"][idx]
            pos += len(idx)
            del blk, d
        assert pos == ntr
        clf = HistGradientBoostingClassifier(**GBM).fit(Xtr, ytr)
        del Xtr, ytr
        # test protein loaded only now; predict in chunks to bound memory
        d = load_protein(test)
        Xte = arm_matrix(d, arm); yte = d["y"]
        del d
        proba = np.empty(len(yte), dtype=np.float64)
        for s in range(0, len(yte), 150000):
            proba[s:s + 150000] = clf.predict_proba(Xte[s:s + 150000])[:, 1]
        del Xte
        m = evaluate(yte, proba)
        m["sec"] = round(time.time() - t0, 1)
        m["n_iter"] = int(clf.n_iter_)
        results[test][arm] = m
        log(test, arm, f"AUC {m['auc']:.4f} Brier {m['brier']:.4f} "
            f"LogLoss {m['logloss']:.4f} ECE {m['ece']:.4f} ({m['sec']}s)")
        RESULTS.write_text(json.dumps(results, indent=1))
        del clf, proba, yte


def main():
    results = {"design": "DESIGN13 D1", "cap": CAP, "gbm": GBM,
               "status": "running"}
    # ---- mandatory check 1: Delta=0 alignment on 1mix_A R1 (all rows)
    chk = delta0_check()
    results["delta0_check"] = chk
    log("delta0 check", chk)
    RESULTS.write_text(json.dumps(results, indent=1))
    if chk["max_abs_diff"] >= 1e-6:
        results["status"] = "void_delta0"
        RESULTS.write_text(json.dumps(results, indent=1))
        log("VOID: delta0 max abs diff >= 1e-6")
        return
    # ---- build per-protein data (asserts counts vs campaign095.load)
    for p in PROTEINS:
        build_protein(p)
    # exact-array spot check against campaign095.load for 1mix_A
    def _exact_check():
        X, R, y = campaign_load("1mix_A")
        d = np.load(DIAG / "data_1mix_A.npz")
        assert np.array_equal(d["X"], X) and np.array_equal(d["R"], R) \
            and np.array_equal(d["y"], y)
    _exact_check()
    log("exact array check vs campaign095.load(1mix_A): OK")
    results["counts"] = {p: int(len(np.load(DIAG / f"data_{p}.npz")["y"]))
                         for p in PROTEINS}
    RESULTS.write_text(json.dumps(results, indent=1))
    # ---- 1mix_A: F10 sanity first, then the rest (streamed, low memory)
    run_test("1mix_A", ["F10"], results)
    if results["1mix_A"]["F10"]["auc"] < 0.99:
        results["status"] = "broken_f10"
        RESULTS.write_text(json.dumps(results, indent=1))
        log("BROKEN: F10 AUC < 0.99 on 1mix_A")
        return
    run_test("1mix_A", ["F0", "F1", "F5"], results)
    run_test("2qt4_A", ["F0", "F1", "F5", "F10"], results)
    if results["2qt4_A"]["F10"]["auc"] < 0.99:
        results["status"] = "broken_f10_2qt4"
    else:
        results["status"] = "ok"
    RESULTS.write_text(json.dumps(results, indent=1))
    log("DONE", results["status"])


def wait_for_memory(min_avail_gb=0.95, timeout_s=2400):
    """Sibling diagnostic jobs share this VM; wait for headroom."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                avail = int(line.split()[1]) / 1e6
                break
        if avail >= min_avail_gb:
            log(f"MemAvailable {avail:.2f} GB, proceeding")
            return
        time.sleep(20)
    log("memory wait timed out, proceeding anyway")


def fit_mode(test, arm):
    results = json.loads(RESULTS.read_text())
    wait_for_memory()
    run_test(test, [arm], results)
    RESULTS.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "fit":
        fit_mode(sys.argv[2], sys.argv[3])
    else:
        main()
