"""Battery batch 2, slot 1: time audit + window-length ladder.

Part A (mechanical audit, audit task 4): regenerate two replicas
(1mix_A R1, 2qt4_A R1) with the shared per-origin generator and
compare origin / d_atom / a_atom / d_res / a_res / state / Y / X / W
against the cached win npz for every row. Definitions under audit:
window = frames [t-49, t]; state = dist(t) <= 3.5 A; label
Y(lag) = dist(t+lag) <= 3.5 A.

Part B (comparison, training side only): build W1 / W5 / W10 = the
same 17 statistics computed from the last 1 / 5 / 10 frames (both
stat blocks and the C-alpha std use the same short window, so the
feature schema is identical and only the window length differs),
for the 13 training proteins. Inner split fixed in advance:
validation = 2b0a_A and 5ydn_A, train on the other 11 training
proteins (capped 30k/protein, seed 0). Arms: base14, base+W1,
base+W5, base+W10, base+W17.

Pre-fixed reading: W1 recovers >= 50% of W17's gain -> the gain is
instantaneous coordinate information, not time history. W1 ~ 0 with
W5/W10 interpolating -> genuinely temporal history.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from battery2_common import (PROTEINS, cap, fit_eval, LI, load as common_load)
from battery3_build_common import iter_origins, tids_for
from phenomena import HB_DIST
from win_build import _series_stats


def series_stats_safe(series):
    """_series_stats with W=1 guarded (slope 0 instead of 0/0)."""
    if series.shape[0] == 1:
        out = _series_stats(np.concatenate([series, series], axis=0))
        # recompute honestly for W=1: mean=min=d, std=0, slope=0,
        # frac/runlen from the single bonded indicator
        d = series[0]
        bonded = d <= HB_DIST
        row = np.stack([d, d, np.zeros_like(d), np.zeros_like(d),
                        bonded.astype(np.float64),
                        (d <= 4.5).astype(np.float64),
                        bonded.astype(np.float64), bonded.astype(np.float64)])
        return row
    return _series_stats(series)


def ladder_cols(dser, dca_ser):
    """(17, P) ladder stats for window lengths 1, 5, 10."""
    out = {}
    for k in (1, 5, 10):
        s = series_stats_safe(dser[-k:])
        out[k] = np.concatenate(
            [s, s, dca_ser[-k:].std(axis=0, keepdims=True)], axis=0)
    return out


def audit_replica(tid):
    z = np.load(f"win_hb_{tid}.npz")
    ref = {k: z[k] for k in ("X", "W", "state", "Y", "origin",
                             "d_atom", "a_atom", "d_res", "a_res")}
    Xs, Ws, Ss, Ys, Os, PD, PA, RD, RA = [], [], [], [], [], [], [], [], []
    for o in iter_origins(tid):
        Xs.append(o["X"]); Ws.append(o["W"]); Ss.append(o["state_t"])
        Ys.append(o["Y"])
        Os.append(np.full(len(o["state_t"]), o["t"], dtype=np.int32))
        PD.append(o["pa"][0].astype(np.int32)); PA.append(o["pa"][1].astype(np.int32))
        RD.append(o["rd"].astype(np.int32)); RA.append(o["ra"].astype(np.int32))
    got = dict(X=np.concatenate(Xs), W=np.concatenate(Ws),
               state=np.concatenate(Ss), Y=np.concatenate(Ys),
               origin=np.concatenate(Os), d_atom=np.concatenate(PD),
               a_atom=np.concatenate(PA), d_res=np.concatenate(RD),
               a_res=np.concatenate(RA))
    rep = {"tid": tid, "rows": len(got["state"]),
           "rows_ref": len(ref["state"])}
    rep["n_rows_match"] = bool(len(got["state"]) == len(ref["state"]))
    for k in ("origin", "d_atom", "a_atom", "d_res", "a_res", "state", "Y"):
        rep[f"{k}_exact"] = bool(np.array_equal(got[k], ref[k]))
    for k in ("X", "W"):
        rep[f"{k}_max_abs_diff"] = float(np.abs(got[k] - ref[k]).max())
    print(f"audit {tid}: rows {rep['rows']} vs {rep['rows_ref']}, "
          f"X diff {rep['X_max_abs_diff']:.2e}, W diff {rep['W_max_abs_diff']:.2e}",
          flush=True)
    return rep


def build_ladder(protein):
    """W1/W5/W10 caches for one protein (3 replicas), skip if present."""
    for tid in tids_for(protein):
        cache = Path(f"winladder_hb_{tid}.npz")
        if cache.exists():
            continue
        W1s, W5s, W10s = [], [], []
        for o in iter_origins(tid):
            lad = ladder_cols(o["dser"], o["dca_ser"])
            W1s.append(lad[1].T.astype(np.float32))
            W5s.append(lad[5].T.astype(np.float32))
            W10s.append(lad[10].T.astype(np.float32))
        np.savez(cache, W1=np.concatenate(W1s), W5=np.concatenate(W5s),
                 W10=np.concatenate(W10s))
        print(f"{tid} ladder cached", flush=True)
        del W1s, W5s, W10s
        gc.collect()


def load_rows(protein, want):
    """Capped (train) or full (val) rows: X, R, W, W1, W5, W10, y.

    want = 'train' (cap 30k, seed 0) or 'val' (full). Same row mask
    as battery2_common.load.
    """
    Xs, Rs, Ws, ys, L1s, L5s, L10s = [], [], [], [], [], [], []
    for r in (1, 2, 3):
        z = np.load(f"win_hb_atlas-{protein}-analysis-R{r}.npz")
        q = np.load(f"rich_hb_atlas-{protein}-analysis-R{r}.npz")
        l = np.load(f"winladder_hb_atlas-{protein}-analysis-R{r}.npz")
        m = (~z["state"]) & z["valid"][:, LI]
        Xs.append(z["X"][m]); Rs.append(q["R"][m]); Ws.append(z["W"][m])
        ys.append(z["Y"][:, LI][m])
        L1s.append(l["W1"][m]); L5s.append(l["W5"][m]); L10s.append(l["W10"][m])
    X = np.concatenate(Xs); R = np.concatenate(Rs); W = np.concatenate(Ws)
    y = np.concatenate(ys)
    W1 = np.concatenate(L1s); W5 = np.concatenate(L5s); W10 = np.concatenate(L10s)
    if want == "train":
        (X, R, W, W1, W5, W10), y = cap([X, R, W, W1, W5, W10], y)
    return X, R, W, W1, W5, W10, y


def main():
    out = {}
    # ---- Part A: mechanical audit ----
    audit = [audit_replica(f"atlas-{p}-analysis-R1")
             for p in ("1mix_A", "2qt4_A")]
    out["audit"] = audit
    Path("results_battery3_audit.json").write_text(json.dumps(out, indent=1))

    # ---- Part B: ladder build for the 13 training proteins ----
    train_prots = [p for p in PROTEINS if p not in ("1mix_A", "2qt4_A")]
    for p in train_prots:
        build_ladder(p)

    # ---- Part B: GBM comparison, inner split ----
    val_prots = ["2b0a_A", "5ydn_A"]
    Xtr, W1tr, W5tr, W10tr, Wtr, ytr = [], [], [], [], [], []
    for p in train_prots:
        if p in val_prots:
            continue
        X, _, W, W1, W5, W10, y = load_rows(p, "train")
        Xtr.append(X); Wtr.append(W); W1tr.append(W1)
        W5tr.append(W5); W10tr.append(W10); ytr.append(y)
        del X, W, W1, W5, W10, y
        gc.collect()
    Xte, W1te, W5te, W10te, Wte, yte = [], [], [], [], [], []
    for p in val_prots:
        X, _, W, W1, W5, W10, y = load_rows(p, "val")
        Xte.append(X); Wte.append(W); W1te.append(W1)
        W5te.append(W5); W10te.append(W10); yte.append(y)
        del X, W, W1, W5, W10, y
        gc.collect()
    Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr)
    Xte = np.concatenate(Xte); yte = np.concatenate(yte)
    arms = {}
    arms["base14"] = fit_eval(Xtr, Xte, ytr, yte)
    for tag, Wtr_, Wte_ in (("base+W1", np.concatenate(W1tr), np.concatenate(W1te)),
                            ("base+W5", np.concatenate(W5tr), np.concatenate(W5te)),
                            ("base+W10", np.concatenate(W10tr), np.concatenate(W10te)),
                            ("base+W17", np.concatenate(Wtr), np.concatenate(Wte))):
        arms[tag] = fit_eval(np.concatenate([Xtr, Wtr_], 1),
                             np.concatenate([Xte, Wte_], 1), ytr, yte)
        print(f"audit {tag} AUC {arms[tag]['auc']:.4f}", flush=True)
    gw = arms["base+W17"]["auc"] - arms["base14"]["auc"]
    for tag in arms:
        arms[tag]["auc_gain_recovered"] = float(
            (arms[tag]["auc"] - arms["base14"]["auc"]) / gw)
    out["comparison"] = arms
    out["comparison"]["_val_proteins"] = val_prots
    Path("results_battery3_audit.json").write_text(json.dumps(out, indent=1))
    print("saved results_battery3_audit.json", flush=True)


if __name__ == "__main__":
    main()
