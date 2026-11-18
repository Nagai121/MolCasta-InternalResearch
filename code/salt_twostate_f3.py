"""Trial F3 (DESIGN11): hidden two-state model of the
salt-bridge bonded-state series, successor to F2.

Population and extraction exactly as trials F/F2: 12 non-test
proteins x 3 replicas, pairs ever bonded (dmin <= 4.0 A),
100 ps frames; qualifying pairs have >= 30 completed dwells
(completed-dwell counting as in F2). The full per-frame state
series of qualifying pairs is cached in series_f3.npz.

Models (fixed in DESIGN11):
  M0  the observed series is the true process: a two-state
      Markov chain with the pair's own transition rates
      (geometric dwells).
  M1  a hidden two-state Markov chain (true bound / unbound,
      per-pair transition rates) observed through per-state
      emission error probabilities shared across pairs
      (label noise), fitted by maximum likelihood
      (Baum-Welch, direct numpy implementation).
Comparison (fixed): held-out log-likelihood. Each pair's
series is split in half in time; parameters are fitted on the
first half, and both models score the conditional likelihood
of the second half given the first. M1 is supported only if
the total held-out log-likelihood improves over M0 AND the
improvement is positive for >= 60% of qualifying pairs.
Reported either way: fitted shared emission error rates,
per-pair hidden bound-state dwell means and their (geometric)
CVs, and the M1-implied observed fraction of 1-frame dwells
(simulation) vs the empirical one.
Output: results_twostate_f3.json
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/hatch/workspace/minitopol-read-opt/src")
sys.path.insert(0, ".")
from features_real import load_replica
from phenomena import _pd, _res_maps, SALT_DIST
from window_eval import PROTEINS

TESTS = {"1mix_A", "2qt4_A"}
MIN_DWELLS = 30
CACHE = Path("series_f3.npz")
SMOOTH = 0.5


def extract_series():
    """-> (keys, series): keys = list of (tid, a, b); series =
    bool array (n_pairs, frames) for qualifying pairs only."""
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return [tuple(k) for k in z["keys"]], z["series"]
    keys, series = [], []
    for p in PROTEINS:
        if p in TESTS:
            continue
        for r in (1, 2, 3):
            tid = f"atlas-{p}-analysis-R{r}"
            pos, idx, is_pro, box, n = load_replica(tid)
            box = float(box)
            maps, rnames, by_res, keep = _res_maps(tid)
            frames = pos.shape[0]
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
            pa = np.array([a for _, ats in pos_res for a in ats])
            p_owner = np.array([i for i, (_, ats) in enumerate(pos_res) for _ in ats])
            na = np.array([a for _, ats in neg_res for a in ats])
            n_owner = np.array([j for j, (_, ats) in enumerate(neg_res) for _ in ats])
            np_, nn_ = len(pos_res), len(neg_res)
            seqok = np.abs(np.subtract.outer([q[0] for q in pos_res],
                                             [q[0] for q in neg_res])) >= 2
            bonded = np.zeros((frames, np_, nn_), dtype=bool)
            for f in range(frames):
                R = _pd(pos[f, pa], pos[f, na], box)
                M = np.full((np_, nn_), np.inf)
                np.minimum.at(M, (np.repeat(p_owner, len(na)),
                                  np.tile(n_owner, len(pa))), R.ravel())
                bonded[f] = (M <= SALT_DIST) & seqok
            ever = bonded.any(axis=0)
            ii, jj = np.where(ever)
            for a, b in zip(ii, jj):
                s = bonded[:, a, b]
                chg = np.flatnonzero(np.diff(s.astype(np.int8))) + 1
                bounds = np.concatenate([[0], chg, [frames]])
                ndone = 0
                for bi in range(len(bounds) - 1):
                    start, end = bounds[bi], bounds[bi + 1]
                    last = bi == len(bounds) - 2
                    if s[start] and not (last and end == frames):
                        ndone += 1
                if ndone >= MIN_DWELLS:
                    keys.append((tid, int(a), int(b)))
                    series.append(s)
            print(tid, "done, qualifying so far", len(keys), flush=True)
    S = np.stack(series)
    np.savez_compressed(CACHE, keys=np.array(keys, dtype=object), series=S)
    return keys, S


def trans_fit(obs):
    """Markov transition matrix from an observed 0/1 series,
    Laplace-smoothed."""
    C = np.full((2, 2), SMOOTH)
    np.add.at(C, (obs[:-1], obs[1:]), 1.0)
    return C / C.sum(axis=1, keepdims=True)


def stationary(A):
    w, v = np.linalg.eig(A.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    pi = np.abs(pi)
    return pi / pi.sum()


def forward(obs, A, E, alpha0):
    """Scaled forward pass. E[h, o] = P(obs=o | hidden=h).
    Returns (loglik, filtered alpha at the last frame)."""
    alpha = alpha0 * E[:, obs[0]]
    ll = np.log(alpha.sum())
    alpha /= alpha.sum()
    for t in range(1, len(obs)):
        alpha = (alpha @ A) * E[:, obs[t]]
        s = alpha.sum()
        ll += np.log(s)
        alpha /= s
    return ll, alpha


def forward_backward(obs, A, E, pi):
    T = len(obs)
    alpha = np.empty((T, 2)); scale = np.empty(T)
    a = pi * E[:, obs[0]]
    scale[0] = a.sum(); alpha[0] = a / scale[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * E[:, obs[t]]
        scale[t] = a.sum(); alpha[t] = a / scale[t]
    beta = np.empty((T, 2)); beta[-1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = (A * (E[:, obs[t + 1]] * beta[t + 1])).sum(axis=1) / scale[t + 1]
    ll = float(np.log(scale).sum())
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    xi = np.zeros((2, 2))
    for t in range(T - 1):
        m = A * np.outer(alpha[t], E[:, obs[t + 1]] * beta[t + 1])
        xi += m / m.sum()
    return ll, gamma, xi


def fit_m1(fit_series, e_init, iters=100, tol=1e-6):
    """EM for M1: per-pair A, shared emissions. Returns
    (total fit loglik, list of A, (e0, e1))."""
    e0 = e1 = e_init
    As = [trans_fit(s) for s in fit_series]
    prev = -np.inf
    for it in range(iters):
        E = np.array([[1 - e0, e0], [e1, 1 - e1]])
        emit_num = np.zeros((2, 2))  # [hidden, obs]
        total = 0.0
        new_As = []
        for s, A in zip(fit_series, As):
            pi = stationary(A)
            ll, gamma, xi = forward_backward(s, A, E, pi)
            total += ll
            C = xi + SMOOTH
            new_As.append(C / C.sum(axis=1, keepdims=True))
            for o in (0, 1):
                emit_num[:, o] += gamma[s == o].sum(axis=0)
        As = new_As
        En = emit_num + SMOOTH
        En = En / En.sum(axis=1, keepdims=True)
        e0, e1 = float(En[0, 1]), float(En[1, 0])
        if abs(total - prev) < tol * (abs(total) + 1):
            prev = total
            break
        prev = total
    E = np.array([[1 - e0, e0], [e1, 1 - e1]])
    total = 0.0
    for s, A in zip(fit_series, As):
        ll, _ = forward(s, A, E, stationary(A))
        total += ll
    return total, As, (e0, e1)


def main():
    keys, S = extract_series()
    n_pairs, frames = S.shape
    half = frames // 2
    print("qualifying pairs:", n_pairs, "frames:", frames, flush=True)
    fit = [S[i, :half].astype(np.int8) for i in range(n_pairs)]
    ho = [S[i, half:].astype(np.int8) for i in range(n_pairs)]
    last_fit = [int(S[i, half - 1]) for i in range(n_pairs)]

    # ---- M0 ----
    ll0 = np.zeros(n_pairs)
    for i in range(n_pairs):
        A0 = trans_fit(fit[i])
        seq = np.concatenate([[last_fit[i]], ho[i]])
        ll0[i] = float(np.log(A0[seq[:-1], seq[1:]]).sum())

    # ---- M1 (restarts over the shared-emission init) ----
    best = None
    for e_init in (0.02, 0.05, 0.10, 0.20):
        tot, As, (e0, e1) = fit_m1(fit, e_init)
        print(f"restart e_init={e_init}: fit LL {tot:.1f} -> e0 {e0:.4f} e1 {e1:.4f}",
              flush=True)
        if best is None or tot > best[0]:
            best = (tot, As, e0, e1)
    _, As, e0, e1 = best
    E = np.array([[1 - e0, e0], [e1, 1 - e1]])
    ll1 = np.zeros(n_pairs)
    for i in range(n_pairs):
        _, alpha_end = forward(fit[i], As[i], E, stationary(As[i]))
        # one transition across the split boundary, then score the
        # held-out half continuing the forward recursion
        ll1[i], _ = forward(ho[i], As[i], E, alpha_end @ As[i])

    imp = ll1 - ll0
    frac_pos = float((imp > 0).mean())
    supported = bool(imp.sum() > 0 and frac_pos >= 0.60)

    # hidden bound-state dwell stats from fitted A
    p_exit = np.array([A[1, 0] for A in As])
    dwell_mean = 1.0 / np.maximum(p_exit, 1e-9)
    dwell_cv = np.sqrt(1.0 - p_exit)

    # M1-implied observed 1-frame dwell fraction (simulation)
    rng = np.random.default_rng(0)
    sim_frac1 = []
    for i in range(n_pairs):
        A = As[i]
        pi = stationary(A)
        hid = np.empty(frames, dtype=np.int8)
        hid[0] = rng.choice(2, p=pi)
        u = rng.random(frames)
        for t in range(1, frames):
            hid[t] = 0 if u[t] < A[hid[t - 1], 0] else 1
        obs = np.where(hid == 1,
                       (rng.random(frames) < e1).astype(np.int8),
                       (rng.random(frames) < e0).astype(np.int8))
        obs = np.where(hid == 1, 1 - obs, obs)  # obs=1 w.p. 1-e1 in state 1
        chg = np.flatnonzero(np.diff(obs)) + 1
        bounds = np.concatenate([[0], chg, [frames]])
        done = []
        for bi in range(len(bounds) - 1):
            start, end = bounds[bi], bounds[bi + 1]
            last = bi == len(bounds) - 2
            if obs[start] and not (last and end == frames):
                done.append(end - start)
        if done:
            sim_frac1.append(float((np.asarray(done) == 1).mean()))

    med_cv = float(np.median(dwell_cv))
    if not supported:
        verdict = "hmm_not_supported"
    elif 0.85 <= med_cv <= 1.18:
        verdict = "label_flicker"
    else:
        verdict = "hmm_supported_hidden_process_fast"
    out = {"n_qualifying_pairs": int(n_pairs),
           "frames": int(frames), "half": int(half),
           "heldout_ll_M0_total": float(ll0.sum()),
           "heldout_ll_M1_total": float(ll1.sum()),
           "heldout_ll_improvement_total": float(imp.sum()),
           "frac_pairs_improved": frac_pos,
           "m1_supported": supported,
           "emission_e0_obs1_given_unbound": e0,
           "emission_e1_obs0_given_bound": e1,
           "hidden_bound_dwell_mean_frames_median": float(np.median(dwell_mean)),
           "hidden_bound_dwell_cv_median": med_cv,
           "sim_observed_frac_1frame_median": float(np.median(sim_frac1)) if sim_frac1 else None,
           "verdict": verdict,
           "per_pair": [{"tid": k[0], "pos_i": k[1], "neg_i": k[2],
                         "ll0": float(ll0[i]), "ll1": float(ll1[i]),
                         "hidden_dwell_mean_frames": float(dwell_mean[i]),
                         "hidden_dwell_cv": float(dwell_cv[i])}
                        for i, k in enumerate(keys)]}
    Path("results_twostate_f3.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_pair"}, indent=1),
          flush=True)


if __name__ == "__main__":
    main()
