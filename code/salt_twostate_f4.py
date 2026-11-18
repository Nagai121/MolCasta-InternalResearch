"""Trial F4 (DESIGN11): F2 statistics on the HMM-decoded
state series. Successor to F3 (verdict: label flicker).

Refits F3's M1 (hidden two-state Markov chain, shared
emission errors, per-pair transitions; Baum-Welch as in
salt_twostate_f3.py) on the FULL series of the 326 F2
qualifying pairs (cached in series_f3.npz), decodes each
pair's hidden path by Viterbi, and recomputes F2's three
statistics on the decoded bound-state dwells with F2's
completed-dwell counting. The same statistics are recomputed
on the observed series as a sanity check against F2's
published medians (CV 1.219, lag-1 0.047, 1-frame fraction
0.398 vs geometric 0.198).

Readings (fixed in DESIGN11): label artefact confirmed iff
median decoded CV in [0.85, 1.18] AND median decoded 1-frame
fraction within +/- 0.05 of the median geometric prediction;
genuine sub-states remain iff median decoded CV > 1.18.
Output: results_twostate_f4.json
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from salt_twostate_f3 import fit_m1, stationary, CACHE

MIN_DWELLS = 30


def viterbi(obs, A, E, pi):
    T = len(obs)
    logA = np.log(np.clip(A, 1e-12, 1))
    logE = np.log(np.clip(E, 1e-12, 1))
    delta = np.log(np.clip(pi, 1e-12, 1)) + logE[:, obs[0]]
    psi = np.zeros((T, 2), dtype=int)
    for t in range(1, T):
        cand = delta[:, None] + logA
        psi[t] = np.argmax(cand, axis=0)
        delta = cand[psi[t], np.arange(2)] + logE[:, obs[t]]
    path = np.empty(T, dtype=int)
    path[-1] = int(np.argmax(delta))
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


def completed_dwells(s):
    frames = len(s)
    chg = np.flatnonzero(np.diff(s.astype(np.int8))) + 1
    bounds = np.concatenate([[0], chg, [frames]])
    done = []
    for bi in range(len(bounds) - 1):
        start, end = bounds[bi], bounds[bi + 1]
        last = bi == len(bounds) - 2
        if s[start] and not (last and end == frames):
            done.append(end - start)
    return done


def dwell_stats(series_list):
    cvs, lag1s, frac1s, geo1s = [], [], [], []
    for s in series_list:
        done = completed_dwells(s)
        if len(done) < MIN_DWELLS:
            continue
        d = np.asarray(done, dtype=float)
        cvs.append(float(d.std() / d.mean()))
        lag1s.append(float(np.corrcoef(d[:-1], d[1:])[0, 1]) if len(d) > 2 else np.nan)
        frac1s.append(float((d == 1).mean()))
        geo1s.append(float(1.0 / d.mean()))
    return {"n_pairs": len(cvs),
            "cv_median": float(np.median(cvs)) if cvs else None,
            "lag1_median": float(np.nanmedian(lag1s)) if lag1s else None,
            "frac_1frame_median": float(np.median(frac1s)) if frac1s else None,
            "geom_pred_1frame_median": float(np.median(geo1s)) if geo1s else None}


def main():
    z = np.load(CACHE, allow_pickle=True)
    keys = [tuple(k) for k in z["keys"]]
    S = z["series"]
    n_pairs, frames = S.shape
    full = [S[i].astype(np.int8) for i in range(n_pairs)]
    best = None
    for e_init in (0.02, 0.05, 0.10, 0.20):
        tot, As, (e0, e1) = fit_m1(full, e_init)
        print(f"restart e_init={e_init}: fit LL {tot:.1f} -> e0 {e0:.4f} e1 {e1:.4f}",
              flush=True)
        if best is None or tot > best[0]:
            best = (tot, As, e0, e1)
    _, As, e0, e1 = best
    E = np.array([[1 - e0, e0], [e1, 1 - e1]])
    decoded = []
    for i in range(n_pairs):
        path = viterbi(full[i], As[i], E, stationary(As[i]))
        decoded.append(path.astype(bool))
    obs_stats = dwell_stats(full)
    dec_stats = dwell_stats(decoded)
    cv = dec_stats["cv_median"]
    gap = abs(dec_stats["frac_1frame_median"] - dec_stats["geom_pred_1frame_median"])
    if cv is not None and cv > 1.18:
        verdict = "genuine_substates_remain"
    elif cv is not None and 0.85 <= cv <= 1.18 and gap <= 0.05:
        verdict = "label_artefact_confirmed"
    else:
        verdict = "mixed"
    out = {"n_qualifying_pairs": int(n_pairs),
           "emission_e0_obs1_given_unbound": e0,
           "emission_e1_obs0_given_bound": e1,
           "observed_stats_sanity": obs_stats,
           "decoded_stats": dec_stats,
           "frac1_gap_decoded": float(gap),
           "verdict": verdict}
    Path("results_twostate_f4.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
