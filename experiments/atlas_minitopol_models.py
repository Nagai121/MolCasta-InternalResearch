"""Real ATLAS trajectories -> MiniTopol A -> held-out-protein model comparison.

Research-only runner. No modifications to MiniTopol or its original sources.
Dataset format: ATLAS 'analysis' (1000 frames/replica, nominal 100 ps).
Task: donor--acceptor distance <=3.5 A at t+1 ns, conditioned on unbonded at t.
Model features are computed solely from origin structure, no MD-derived history.
"""
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.special import ndtr, expit
from sklearn.ensemble import HistGradientBoostingClassifier as HBC
from sklearn.ensemble import HistGradientBoostingRegressor as HBR
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold

from minitopol import Workspace
from minitopol.atlas import AtlasClient, import_atlas
from minitopol.registry import Registry

DATASETS = ["1bgf_A", "1ifg_A", "1j8r_A", "2b0a_A", "1mix_A", "2qt4_A"]
TESTS = ["1mix_A", "2qt4_A"]
BASE = Path(os.environ.get("ATLAS_EXPERIMENT_DIR", "atlas_experiment")).resolve()
BASE.mkdir(parents=True, exist_ok=True)
WS = Workspace(BASE / "workspace")
REG = Registry(WS)
rng = np.random.default_rng(21)
LAG = 10
D0 = 3.5
REACH = 6.0
DONOR_N = {"LYS": {"NZ"}, "ARG": {"NE", "NH1", "NH2"}, "ASN": {"ND2"},
           "GLN": {"NE2"}, "HIS": {"ND1", "NE2"}, "TRP": {"NE1"}}
DONOR_O = {"SER": {"OG"}, "THR": {"OG1"}, "TYR": {"OH"}}
ACCEPTOR_O = {"ASP": {"OD1", "OD2"}, "GLU": {"OE1", "OE2"},
              "ASN": {"OD1"}, "GLN": {"OE1"}, "SER": {"OG"},
              "THR": {"OG1"}, "TYR": {"OH"}}
ANCHOR = {("LYS", "NZ"): "CE", ("ARG", "NE"): "CZ",
          ("ARG", "NH1"): "CZ", ("ARG", "NH2"): "CZ",
          ("ASN", "ND2"): "CG", ("GLN", "NE2"): "CD",
          ("HIS", "ND1"): "CG", ("HIS", "NE2"): "CE1",
          ("TRP", "NE1"): "CE2", ("SER", "OG"): "CB",
          ("THR", "OG1"): "CB", ("TYR", "OH"): "CZ",
          ("ASP", "OD1"): "CG", ("ASP", "OD2"): "CG",
          ("GLU", "OE1"): "CD", ("GLU", "OE2"): "CD",
          ("ASN", "OD1"): "CG", ("GLN", "OE1"): "CD"}


def distance(v, box):
    """Correct fractional minimum image for a 3x3 triclinic box (row vectors)."""
    box = np.asarray(box, dtype=np.float64)
    if not np.isfinite(box).all() or abs(np.linalg.det(box)) < 1e-9:
        return np.linalg.norm(v, axis=-1)
    if np.allclose(box, np.diag(np.diag(box)), atol=1e-5):
        lengths = np.diag(box)
        v = v - lengths * np.rint(v / lengths)
    else:
        inv = np.linalg.inv(box)
        fractional = v @ inv
        fractional -= np.rint(fractional)
        v = fractional @ box
    return np.linalg.norm(v, axis=-1)


def atom_layout(tid):
    data = REG.atoms(tid).to_pydict()
    ridx = np.asarray(data["residue_index"])
    order = list(dict.fromkeys(ridx.tolist()))
    maps = []
    names = []
    for residue in order:
        indices = np.flatnonzero(ridx == residue)
        names_here = {data["name"][i]: int(i) for i in indices}
        if not {"N", "CA", "C", "O"}.issubset(names_here):
            continue
        maps.append(names_here)
        names.append(data["residue_name"][int(indices[0])])
    donors, acceptors = [], []
    for k, (m, r) in enumerate(zip(maps, names)):
        if r != "PRO":
            donors.append((m["N"], k, 0, m["CA"]))
        for name in DONOR_N.get(r, ()):
            if name in m:
                donors.append((m[name], k, 1, m.get(ANCHOR.get((r, name)), m["CA"])))
        for name in DONOR_O.get(r, ()):
            if name in m:
                donors.append((m[name], k, 2, m.get(ANCHOR.get((r, name)), m["CA"])))
        acceptors.append((m["O"], k, 0, m["C"]))
        if "OXT" in m:
            acceptors.append((m["OXT"], k, 0, m["C"]))
        for name in ACCEPTOR_O.get(r, ()):
            if name in m:
                acceptors.append((m[name], k, 1, m.get(ANCHOR.get((r, name)), m["CA"])))
    if not donors or not acceptors:
        raise RuntimeError("No donor/acceptor atoms")
    return maps, donors, acceptors


def build(tid):
    manifest = REG.manifest(tid)
    frames = manifest["frames"]
    atoms = manifest["atoms"]
    print("  reading", tid, frames, atoms, flush=True)
    blocks = list(REG.blocks(tid, chunk_frames=128))
    P = np.concatenate([b.positions for b in blocks], axis=0)
    BOX = np.concatenate([b.box for b in blocks], axis=0)
    TIME = np.concatenate([b.time for b in blocks], axis=0)
    maps, donors, acceptors = atom_layout(tid)
    d_at, d_res, d_kind, d_anchor = np.asarray(donors).T
    a_at, a_res, a_kind, a_anchor = np.asarray(acceptors).T
    ca = np.asarray([m["CA"] for m in maps])
    n = len(maps)
    seq = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    differ = d_res[:, None] != a_res[None, :]
    xs, ys, distances = [], [], []
    # Sample origins 5 frames apart; 100 ps per frame gives 0.5 ns stride.
    for t in range(49, frames - LAG, 5):
        pos, box = P[t], BOX[t]
        da = distance(pos[d_at, None, :] - pos[None, a_at, :], box)
        cand = (da <= REACH) & (da > D0) & differ
        ii, jj = np.where(cand)
        if len(ii) == 0:
            continue
        rd, ra = d_res[ii], a_res[jj]
        ca_dist = distance(pos[ca, None, :] - pos[None, ca, :], box)
        burial = ((ca_dist <= 8) & (seq >= 1)).sum(axis=1)
        # Anchor atom geometry with minimum-image displacement vectors.
        def wrapped(v):
            if not np.isfinite(box).all() or abs(np.linalg.det(box)) < 1e-9:
                return v
            inv = np.linalg.inv(box)
            u = v @ inv
            return (u - np.rint(u)) @ box
        vad = wrapped(pos[a_anchor[jj]] - pos[a_at[jj]])
        va_d = wrapped(pos[d_at[ii]] - pos[a_at[jj]])
        vdd = wrapped(pos[d_anchor[ii]] - pos[d_at[ii]])
        vd_a = -va_d
        def cos(u, v):
            return np.einsum("ij,ij->i", u, v) / np.maximum(
                1e-9, np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        near = (da <= 4.0) & differ
        bonded = (da <= D0) & differ
        X = np.stack([
            da[ii, jj], ca_dist[rd, ra], np.log(np.maximum(seq[rd, ra], 1)),
            (d_kind[ii] == 0).astype(float), (d_kind[ii] == 2).astype(float),
            (a_kind[jj] == 0).astype(float),
            cos(vad, va_d), cos(vdd, vd_a),
            near.sum(axis=1)[ii] - 1, near.sum(axis=0)[jj] - 1,
            bonded.any(axis=1)[ii].astype(float),
            bonded.any(axis=0)[jj].astype(float),
            burial[rd], burial[ra]], axis=1).astype(np.float32)
        fut = distance(P[t + LAG, d_at[ii], :] - P[t + LAG, a_at[jj], :], BOX[t + LAG])
        xs.append(X)
        distances.append(fut.astype(np.float32))
        ys.append((fut <= D0).astype(np.uint8))
    if not xs:
        return None
    X = np.concatenate(xs)
    y = np.concatenate(ys)
    d = np.concatenate(distances)
    return X, y, d, {"frames": frames, "atoms": atoms, "samples": len(y),
                      "positives": int(y.sum()), "dt_ps_median": float(np.median(np.diff(TIME)))}


def performance(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return {"auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
            "brier": float(brier_score_loss(y, p)),
            "logloss": float(log_loss(y, p, labels=[0, 1]))}


def hbc():
    return HBC(max_iter=220, learning_rate=0.075, max_leaf_nodes=31,
               l2_regularization=0.01, random_state=0)

def hbr(**kwargs):
    return HBR(max_iter=180, learning_rate=0.075, max_leaf_nodes=31,
               l2_regularization=0.01, random_state=0, **kwargs)


def train_compare(rows):
    result = {"tests": {}}
    if len(rows) < 4:
        print("too few datasets for a held-out-protein comparison", flush=True)
        return result
    for test in TESTS:
        if test not in rows:
            continue
        train = [p for p in rows if p not in TESTS]
        if len(train) < 2:
            continue
        Xtr = np.concatenate([rows[p][0] for p in train])
        ytr = np.concatenate([rows[p][1] for p in train])
        dtr = np.concatenate([rows[p][2] for p in train])
        groups = np.concatenate([np.full(len(rows[p][1]), p, dtype=object) for p in train])
        Xt, yt, dt, _ = rows[test]
        print("TEST", test, "training", len(ytr), "test", len(yt),
              "test positives", int(yt.sum()), flush=True)
        if ytr.sum() < 30 or yt.sum() < 10:
            result["tests"][test] = {"error": "insufficient positive examples"}
            continue
        predictions = {}
        timing = {}
        tic = time.time()
        base = hbc().fit(Xtr, ytr)
        predictions["binary_HistGBM"] = base.predict_proba(Xt)[:, 1]
        timing["binary_HistGBM"] = round(time.time() - tic, 2)
        print(" baseline:", performance(yt, predictions["binary_HistGBM"]), flush=True)

        tic = time.time()
        # Direct continuous-distance regression; fixed-scale Gaussian map (diagnostic).
        mean_fit = hbr().fit(Xtr, dtr)
        mu_test = mean_fit.predict(Xt)
        sigma = max(0.15, float(np.std(dtr - mean_fit.predict(Xtr))))
        predictions["continuous_distance_gaussian"] = ndtr((D0 - mu_test) / sigma)
        timing["continuous_distance_gaussian"] = round(time.time() - tic, 2)

        tic = time.time()
        # Soft distance targets: eliminate hard target discontinuity during training.
        smooth = expit(np.clip((D0 - dtr) / 0.16, -30, 30))
        soft = hbr().fit(Xtr, smooth)
        predictions["soft_distance_teacher"] = np.clip(soft.predict(Xt), 0, 1)
        timing["soft_distance_teacher"] = round(time.time() - tic, 2)

        tic = time.time()
        # 2-stage latent distance, first stage cross-fitted by entire protein;
        # avoids training the second stage on in-sample distance estimates.
        folds = GroupKFold(n_splits=min(3, len(train)))
        latent_train = np.zeros(len(ytr))
        for i_train, i_valid in folds.split(Xtr, ytr, groups):
            f = hbr().fit(Xtr[i_train], dtr[i_train])
            latent_train[i_valid] = f.predict(Xtr[i_valid])
        latent_test = mean_fit.predict(Xt)  # already fit on whole training pool
        stage2 = hbc().fit(np.column_stack([Xtr, latent_train]), ytr)
        predictions["two_stage_latent_distance"] = stage2.predict_proba(
            np.column_stack([Xt, latent_test]))[:, 1]
        timing["two_stage_latent_distance"] = round(time.time() - tic, 2)

        tic = time.time()
        # Conditional future-distance quantiles, then parametric threshold readout.
        q16 = hbr(loss="quantile", quantile=0.16).fit(Xtr, dtr)
        q50 = hbr(loss="quantile", quantile=0.50).fit(Xtr, dtr)
        q84 = hbr(loss="quantile", quantile=0.84).fit(Xtr, dtr)
        local_sigma = np.clip((q84.predict(Xt) - q16.predict(Xt)) / 2, 0.15, 10.0)
        predictions["quantile_distance_distribution"] = ndtr((D0 - q50.predict(Xt)) / local_sigma)
        timing["quantile_distance_distribution"] = round(time.time() - tic, 2)

        result["tests"][test] = {
            "n_train": int(len(ytr)), "n_test": int(len(yt)), "positives": int(yt.sum()),
            "models": {k: performance(yt, v) for k, v in predictions.items()},
            "train_seconds": timing}
        for name in predictions:
            print(" ", name, result["tests"][test]["models"][name],
                  "train_s", timing[name], flush=True)
    return result


def main():
    client = AtlasClient(timeout=120)
    all_rows, downloads, problems = {}, {}, {}
    for protein in DATASETS:
        try:
            tick = time.time()
            print("Downloading ATLAS", protein, "analysis", flush=True)
            info = client.download(WS, protein, "analysis")
            print(" Download done seconds", round(time.time() - tick, 1),
                  "sha256", info["sha256"], flush=True)
            downloads[protein] = {"sha256": info["sha256"],
                                  "archive": info["archive"], "bytes": Path(info["archive"]).stat().st_size}
            converted = import_atlas(WS, protein, "analysis", hydrogen_bonds=False)
            print(" Conversion result", json.dumps(converted), flush=True)
            if not any(r["A"] == "complete" for r in converted["replicas"]):
                problems[protein] = {"conversion": converted}
                continue
            parts = []
            details = []
            for replica in converted["replicas"]:
                if replica["A"] != "complete":
                    continue
                tid = replica["trajectory_id"]
                x = build(tid)
                if x is None:
                    continue
                parts.append(x)
                details.append({"trajectory": tid, **x[3]})
            if not parts:
                problems[protein] = {"reason": "no usable candidate pairs", "conversion": converted}
                continue
            X = np.concatenate([a[0] for a in parts])
            y = np.concatenate([a[1] for a in parts])
            d = np.concatenate([a[2] for a in parts])
            # Cap training and tests to prevent skew across proteins.
            if len(y) > 90000:
                pick = rng.choice(len(y), 90000, replace=False)
                X, y, d = X[pick], y[pick], d[pick]
            all_rows[protein] = (X, y, d, {"replicas": details})
            print(" READY", protein, "rows", len(y), "pos", int(y.sum()), flush=True)
        except Exception as ex:
            problems[protein] = {"error": repr(ex), "traceback": traceback.format_exc()[-4000:]}
            print(" FAILURE", protein, repr(ex), flush=True)
    report = {"data_source": "ATLAS analysis 1000-frame MD archives, MiniTopol v0.2.0 main",
              "task": "1ns forward water-free protein HB donor--acceptor distance <= 3.5A, candidates at 3.5--6.0A",
              "feature_scope": "single-origin structure only, Muse 14 base-style features",
              "downloads": downloads, "trajectories": {p: v[3] for p,v in all_rows.items()},
              "problems": problems}
    report["comparison"] = train_compare(all_rows)
    (BASE / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("FINAL_REPORT", json.dumps(report, ensure_ascii=False), flush=True)
    if len(all_rows) < 4 or len(report["comparison"]["tests"]) < 1:
        raise SystemExit("Inadequate real-trajectory coverage; see report.json")


if __name__ == "__main__":
    main()
