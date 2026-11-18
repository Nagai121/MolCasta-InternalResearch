"""Battery round 2, trial 1: teacher-student soft distillation.

Teacher: HistGBM classifier on [X|R|W] (structure + rich statics + true
window), i.e. the best model that is allowed to see the trajectory.
Student: HistGBM regressor on [X|R] trained to reproduce the teacher's
predicted probability (soft target) instead of the hard label.

Leakage control: the teacher's soft targets on TRAINING rows are
out-of-fold by protein. The 13 training proteins are split into two
halves (6/7 by list order); a teacher trained on one half predicts
the other half, and vice versa. The teacher that predicts the TEST
protein is trained on all 13 training proteins (test labels are never
used). The student therefore never sees a soft target that was fitted
on the same row's label.

Control arm: the same regressor trained on the hard labels, to separate
"regressor instead of classifier" from "soft target" effects.

Arms: base14, rich, base+win (reference), teacher (test only),
student_soft, student_hard. Recovery vs base14/base+win on the
identical capped samples.

Checkpointing: the VM reboots roughly every ~2 h while one test
protein takes ~2.5-3 h, so results are saved after every phase
(base arms, soft targets as npz, teacher, each student) and a restart
resumes at the first unfinished phase.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from rod_eval import evaluate
from battery2_common import (PROTEINS, train_test, base_arms, add_recovery,
                             save_partial, load_partial)

REG_CLS = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=63,
               random_state=0)


def main():
    out = load_partial("results_battery2_t1.json")
    for test in ["1mix_A", "2qt4_A"]:
        if test in out:
            print(f"{test} already done, skipping", flush=True)
            continue
        ck = Path(f"ckpt_t1_{test}.json")
        res = json.loads(ck.read_text()) if ck.exists() else {}

        def save_ck():
            ck.write_text(json.dumps(res, indent=1))
            print(f"{test} checkpoint saved", flush=True)

        (Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte,
         train_prots, train_counts) = train_test(test)

        # ---- phase 1: base arms ----
        if not all(k in res for k in ("base14", "rich", "base+win")):
            res.update(base_arms(Xtr, Rtr, Wtr, ytr, Xte, Rte, Wte, yte))
            save_ck()
        else:
            print(f"{test} base arms loaded from checkpoint", flush=True)

        # ---- phase 2: teacher soft targets, out-of-fold by protein half ----
        soft_path = Path(f"soft_t1_{test}.npz")
        if soft_path.exists():
            soft_tr = np.load(soft_path)["soft"]
            print(f"{test} soft targets loaded from cache", flush=True)
        else:
            half = len(train_prots) // 2
            prot_idx = np.concatenate(
                [np.full(c, i, dtype=np.int16)
                 for i, c in enumerate(train_counts)])
            soft_tr = np.zeros(len(ytr), dtype=np.float64)
            for gi in range(2):
                fit_mask = (prot_idx < half) if gi == 0 else (prot_idx >= half)
                pred_mask = ~fit_mask
                A_fit = np.concatenate([Xtr[fit_mask], Rtr[fit_mask], Wtr[fit_mask]], 1)
                t = HistGradientBoostingClassifier(**REG_CLS).fit(A_fit, ytr[fit_mask])
                A_pred = np.concatenate([Xtr[pred_mask], Rtr[pred_mask], Wtr[pred_mask]], 1)
                soft_tr[pred_mask] = t.predict_proba(A_pred)[:, 1]
                del A_fit, A_pred, t
                gc.collect()
                print(f"{test} teacher OOF half {gi} done", flush=True)
            del prot_idx
            np.savez_compressed(soft_path, soft=soft_tr)
            print(f"{test} soft targets cached", flush=True)

        # ---- phase 3: teacher trained on all training rows, test eval ----
        if "teacher" not in res:
            t_full = HistGradientBoostingClassifier(**REG_CLS).fit(
                np.concatenate([Xtr, Rtr, Wtr], 1), ytr)
            A_te = np.concatenate([Xte, Rte, Wte], 1)
            res["teacher"] = evaluate(yte, t_full.predict_proba(A_te)[:, 1])
            print(f"{test} teacher        AUC {res['teacher']['auc']:.4f}", flush=True)
            del t_full, A_te
            gc.collect()
            save_ck()
        else:
            print(f"{test} teacher loaded from checkpoint", flush=True)

        # ---- phase 4: students ----
        S_tr = np.concatenate([Xtr, Rtr], 1)
        S_te = np.concatenate([Xte, Rte], 1)
        # free the split arrays before the student fits (peak-memory cut;
        # attempt 1 was OOM-killed during the student phase)
        del Xtr, Rtr, Wtr, Xte, Rte, Wte
        gc.collect()
        for tag, target in (("student_soft", soft_tr),
                            ("student_hard", ytr.astype(np.float64))):
            if tag in res:
                print(f"{test} {tag} loaded from checkpoint", flush=True)
                continue
            s = HistGradientBoostingRegressor(**REG_CLS).fit(S_tr, target)
            p = np.clip(s.predict(S_te), 0.0, 1.0)
            res[tag] = evaluate(yte, p)
            print(f"{test} {tag:14s} AUC {res[tag]['auc']:.4f} "
                  f"Brier {res[tag]['brier']:.4f} LogLoss {res[tag]['logloss']:.4f}",
                  flush=True)
            del s, p
            gc.collect()
            save_ck()
        del S_tr, S_te, soft_tr
        gc.collect()
        out[test] = add_recovery(res)
        save_partial("results_battery2_t1.json", out)
        ck.unlink(missing_ok=True)
        soft_path.unlink(missing_ok=True)
        del ytr, yte, res
        gc.collect()


if __name__ == "__main__":
    main()
