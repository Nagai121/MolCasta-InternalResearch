"""Battery round 2, trial 2: borrowing window statistics from similar
pairs (retrieval).

For each candidate pair, find the k=5 nearest pairs among the TRAINING
proteins by local environment and borrow their measured 17 window
statistics (distance-weighted mean). The test protein's own trajectory
is never used: the pool contains training proteins only, and a
training row's neighbours always come from other training proteins
(leave-one-protein-out).

Similarity features (28 dims, standardised on the pool): from X --
d_DA, d_CACA, log_seqsep, cos_at_A, cos_at_D, n_acc_near_D,
n_don_near_A, burial_donor, burial_acceptor; from R -- g_minheavy,
g_cbcb, g_centroid, pack_d6, pack_a6, pack_d4, pack_a4, the sine of
the four dihedrals, and the donor/acceptor residue class features
(hydrophobic / positive / negative / aromatic). Neighbour search is a
kd-tree (leaf 100) over a pool capped at 6000 rows per protein.

Arms: base14, rich, base+win (reference), base+borrowed, rich+borrowed.
Recovery vs base14/base+win on the identical capped samples.
Borrowed statistics are cached per test protein in borrow2_<test>.npz
so a restart resumes without re-running the search.
"""
import gc
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from sklearn.neighbors import KDTree

from battery2_common import (PROTEINS, load, cap, train_test, base_arms,
                             add_recovery, save_partial, load_partial)

POOL_CAP = 6000
K = 5
X_COLS = [0, 1, 2, 6, 7, 8, 9, 12, 13]
R_NAMES = ["g_minheavy", "g_cbcb", "g_centroid", "pack_d6", "pack_a6",
           "pack_d4", "pack_a4", "dih_phi_i_s", "dih_psi_i_s",
           "dih_phi_j_s", "dih_psi_j_s", "type_di_hydro", "type_di_pos",
           "type_di_neg", "type_di_arom", "type_aj_hydro", "type_aj_pos",
           "type_aj_neg", "type_aj_arom"]


def sim_feats(X, R, r_cols):
    return np.concatenate([X[:, X_COLS].astype(np.float64),
                           R[:, r_cols].astype(np.float64)], axis=1)


def borrow(tree, S_query, W_pool):
    dist, ind = tree.query(S_query, k=K)
    w = 1.0 / (dist + 0.1)
    w = w / w.sum(axis=1, keepdims=True)
    return (w[:, :, None] * W_pool[ind]).sum(axis=1).astype(np.float32)


def main():
    names_R = np.load("rich_hb_atlas-1mix_A-analysis-R1.npz")["names_R"]
    r_cols = np.array([list(names_R).index(n) for n in R_NAMES])
    out = load_partial("results_battery2_t2.json")
    for test in ["1mix_A", "2qt4_A"]:
        if test in out:
            print(f"{test} already done, skipping", flush=True)
            continue
        cache = Path(f"borrow2_{test}.npz")
        (Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte,
         train_prots, train_counts) = train_test(test)
        if cache.exists():
            z = np.load(cache)
            Wb_tr, Wb_te = z["Wb_tr"], z["Wb_te"]
            print(f"{test} borrowed stats loaded from cache", flush=True)
        else:
            # ---- pool: training proteins only, capped ----
            Sp, Wp, Pp = [], [], []
            for p in train_prots:
                X, R, W, y = load(p)
                (Xc, Rc, Wc), yc = cap([X, R, W], y, nmax=POOL_CAP, seed=3)
                Sp.append(sim_feats(Xc, Rc, r_cols))
                Wp.append(Wc)
                Pp.append(np.full(len(yc), p, dtype=object))
                del X, R, W, y
                gc.collect()
            S_pool = np.concatenate(Sp).astype(np.float32)
            W_pool = np.concatenate(Wp)
            P_pool = np.concatenate(Pp)
            del Sp, Wp, Pp
            mu = S_pool.astype(np.float64).mean(axis=0)
            sd = S_pool.astype(np.float64).std(axis=0) + 1e-9
            S_pool = ((S_pool - mu) / sd).astype(np.float32)
            # ---- training rows: leave-one-protein-out ----
            # Per-protein part caches: the VM reboots ~every 2 h and the
            # full borrow takes longer, so each protein's borrowed stats
            # are saved as soon as they are computed.
            Wb_tr = np.zeros((len(ytr), 17), dtype=np.float32)
            off = 0
            for p, c in zip(train_prots, train_counts):
                part = Path(f"borrow2_{test}_part_{p}.npz")
                if part.exists():
                    Wb_tr[off:off + c] = np.load(part)["Wb"]
                    print(f"{test} borrow train {p} loaded from part cache",
                          flush=True)
                else:
                    mask = P_pool != p
                    tree = KDTree(S_pool[mask], leaf_size=100)
                    S_q = ((sim_feats(Xtr[off:off + c], Rtr[off:off + c], r_cols) - mu) / sd
                           ).astype(np.float32)
                    Wb_tr[off:off + c] = borrow(tree, S_q, W_pool[mask])
                    del tree, S_q
                    gc.collect()
                    np.savez(part, Wb=Wb_tr[off:off + c])
                    print(f"{test} borrow train {p} done", flush=True)
                off += c
            # ---- test rows: whole pool (cached separately) ----
            te_part = Path(f"borrow2_{test}_te.npz")
            if te_part.exists():
                Wb_te = np.load(te_part)["Wb"]
                print(f"{test} borrowed test stats loaded from cache", flush=True)
            else:
                tree = KDTree(S_pool, leaf_size=100)
                S_q = ((sim_feats(Xte, Rte, r_cols) - mu) / sd).astype(np.float32)
                Wb_te = borrow(tree, S_q, W_pool)
                del tree, S_q
                gc.collect()
                np.savez(te_part, Wb=Wb_te)
                print(f"{test} borrowed test stats cached", flush=True)
            del S_pool, W_pool, P_pool
            gc.collect()
            np.savez_compressed(cache, Wb_tr=Wb_tr, Wb_te=Wb_te)
            for p in train_prots:
                Path(f"borrow2_{test}_part_{p}.npz").unlink(missing_ok=True)
            te_part.unlink(missing_ok=True)
            print(f"{test} borrowed stats cached", flush=True)

        import json
        ck = Path(f"ckpt_t2_{test}.json")
        res = json.loads(ck.read_text()) if ck.exists() else {}

        def save_ck():
            ck.write_text(json.dumps(res, indent=1))

        if not all(k in res for k in ("base14", "rich", "base+win")):
            res.update(base_arms(Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte))
            save_ck()
        from battery2_common import fit_eval
        for tag, Atr, Ate in (
                ("base+borrowed", np.concatenate([Xtr, Wb_tr], 1),
                 np.concatenate([Xte, Wb_te], 1)),
                ("rich+borrowed", np.concatenate([Xtr, Rtr, Wb_tr], 1),
                 np.concatenate([Xte, Rte, Wb_te], 1))):
            if tag not in res:
                res[tag] = fit_eval(Atr, Ate, ytr, yte)
                print(f"{test} {tag} AUC {res[tag]['auc']:.4f}", flush=True)
                save_ck()
            del Atr, Ate
            gc.collect()
        out[test] = add_recovery(res)
        ck.unlink(missing_ok=True)
        save_partial("results_battery2_t2.json", out)
        del Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte, Wb_tr, Wb_te, res
        gc.collect()


if __name__ == "__main__":
    main()
