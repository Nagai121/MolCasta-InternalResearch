"""VM-side supervisor v3 for the 0.95 campaign: the machine layer
of the two-layer trial design approved by Echizen 2026-11-17.

Trials are generated only from already-implemented parts, over the
axes: input representation (kind) x HistGBM settings x training
conditions (cap, number of training proteins). Phenomenon / task /
horizon stay at HB formation, lag 10 (1 ns) -- the only data parts
that exist. Generation is a duplicate-free systematic enumeration
followed by seeded random sampling. Every claimed trial is written
to registry.jsonl BEFORE it runs (pre-registration: axis values,
the screening criteria, and the best AUC it is judged against).

Fixed screening (does not change the DESIGN8 achievement rule):
- a 1mix_A result at or above the current best + 0.005 is
  automatically confirmed on 2qt4_A;
- a confirmation at or above the current best's 2qt4_A value
  + 0.003 is a HIT (hits.jsonl; reported upwards by the agent);
- achievement is still AUC >= 0.95 on 1mix_A confirmed on 2qt4_A.

Execution: CPU Colab sessions, WORKERS in parallel, per-worker
exponential backoff on chunk failures (allocation refusals must
not be hammered). A one-line daily summary (JST) goes to
daily_log.md. State lives in state.json in this directory;
canonical records stay in ../campaign095_log.jsonl,
../campaign095_best.json, ../campaign095_SUCCESS.json.
"""
import json
import os
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

BASE = Path("/home/hatch/workspace/rod-survival-exp")
CAMP = BASE / "colab_campaign"
STATE = CAMP / "state.json"
SLOG = CAMP / "supervisor.log"
LOG = BASE / "campaign095_log.jsonl"
BEST = BASE / "campaign095_best.json"
SUCCESS = BASE / "campaign095_SUCCESS.json"
REGISTRY = CAMP / "registry.jsonl"
HITS = CAMP / "hits.jsonl"
DAILY = CAMP / "daily_log.md"
TEMPLATE = CAMP / "attempt_template3.py"
WRAPPER = ["/home/hatch/.local/share/colab-cli-venv/bin/python",
           "/home/hatch/workspace/colab-cli/run_colab.py"]
PROTEINS = ["1bgf_A", "1ifg_A", "1j8r_A", "1mix_A", "1msc_A", "1qw2_A", "2b0a_A",
            "2cg7_A", "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A"]
EXTRA_PARTS = ["res_idx", "embeddings"]
TARGET = 0.95
SCREEN_MARGIN = 0.005
HIT_MARGIN = 0.003
CHUNK = 2
WORKERS = 3
RUN_TIMEOUT = 5400
JST = timezone(timedelta(hours=9))

ITER9_CFG = dict(kind="base+rich", max_iter=2146, lr=0.040671407048945535,
                 leaves=31, min_leaf=97, l2=0.36318733227681754,
                 cap=120000, seed=30327)
ITER2_CFG = dict(kind="base+rich", max_iter=1200, lr=0.03, leaves=127,
                 min_leaf=20, l2=0.0, cap=40000, seed=0)
EMB_QUEUE = [
    dict(kind="base+rich+emb", **{k: v for k, v in ITER9_CFG.items() if k != "kind"}),
    dict(kind="emb", max_iter=400, lr=0.06, leaves=63, min_leaf=20, l2=0.0,
         cap=40000, seed=0),
    dict(kind="base+rich+emb", **{k: v for k, v in ITER2_CFG.items() if k != "kind"}),
]

GRID_KINDS = ["base+rich", "rich", "base+rich+emb", "base", "emb",
              "base+emb", "rich+emb"]
GRID_CAPS = [40000, 120000, 80000]
GRID_NTRAINS = [13, 9, 6]
GRID_PARAMS = [
    (2146, 0.0407, 31, 97, 0.363), (1200, 0.03, 127, 20, 0.0),
    (400, 0.06, 63, 20, 0.0), (800, 0.05, 255, 40, 0.1),
    (1500, 0.02, 127, 60, 0.0), (600, 0.08, 63, 30, 0.5),
    (2500, 0.02, 31, 100, 1.0), (1000, 0.04, 511, 20, 0.0),
    (300, 0.1, 127, 10, 0.0), (1800, 0.03, 63, 150, 0.3),
    (900, 0.05, 31, 20, 0.0), (500, 0.07, 255, 80, 0.2),
]

LOCK = threading.RLock()
DONE = threading.Event()
FAIL_COUNT = {}


def now_jst():
    return datetime.now(JST)


def log(msg):
    line = f"{now_jst().strftime('%Y-%m-%d %H:%M:%S')} JST {msg}"
    print(line, flush=True)
    with LOCK:
        with SLOG.open("a") as fh:
            fh.write(line + "\n")


def cfg_key(cfg):
    return (cfg["kind"], int(cfg["max_iter"]), round(float(cfg["lr"]), 4),
            int(cfg["leaves"]), int(cfg["min_leaf"]), round(float(cfg["l2"]), 3),
            int(cfg["cap"]), int(cfg.get("ntrain", 13)))


def build_seen():
    seen = set()
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            try:
                seen.add(cfg_key(json.loads(line)["cfg"]))
            except Exception:
                pass
    if REGISTRY.exists():
        for line in REGISTRY.read_text().splitlines():
            try:
                seen.add(cfg_key(json.loads(line)["cfg"]))
            except Exception:
                pass
    return seen


SEEN = build_seen()


def grid_at(index):
    n_p, n_n, n_c = len(GRID_PARAMS), len(GRID_NTRAINS), len(GRID_CAPS)
    total = n_p * n_n * n_c * len(GRID_KINDS)
    if index >= total:
        return None
    i, rem = divmod(index, n_p * n_n * n_c)
    j, rem = divmod(rem, n_p * n_n)
    k, m = divmod(rem, n_p)
    max_iter, lr, leaves, min_leaf, l2 = GRID_PARAMS[m]
    return dict(kind=GRID_KINDS[i], max_iter=max_iter, lr=lr, leaves=leaves,
                min_leaf=min_leaf, l2=l2, cap=GRID_CAPS[k],
                ntrain=GRID_NTRAINS[j], seed=0)


def random_cfg(pos):
    rng = np.random.default_rng(20000 + pos)
    return dict(kind=str(rng.choice(GRID_KINDS)),
                max_iter=int(rng.integers(300, 2500)),
                lr=float(rng.uniform(0.015, 0.1)),
                leaves=int(rng.choice([31, 63, 127, 255, 511])),
                min_leaf=int(rng.integers(10, 200)),
                l2=float(rng.uniform(0.0, 1.0)),
                cap=int(rng.choice(GRID_CAPS)),
                ntrain=int(rng.choice(GRID_NTRAINS)),
                seed=int(rng.integers(0, 100000)))


def load_state():
    if STATE.exists():
        st = json.loads(STATE.read_text())
    else:
        st = {"next_iter": 3, "parts": {}, "pending_confirm": None,
              "status": "running"}
    st.setdefault("stream_pos", st["next_iter"])
    st.setdefault("emb_pos", 0)
    st.setdefault("grid_pos", 0)
    st.setdefault("rand_pos", 0)
    st.setdefault("best2qt4", None)
    st.setdefault("unjudged_confirms", [])
    st.setdefault("day", {"date": now_jst().strftime("%Y-%m-%d"),
                           "completed": 0, "hits": 0})
    st["inflight"] = {}
    return st


def save_state(st):
    STATE.write_text(json.dumps(st, indent=1))


def parse_expiry(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


REPO = "Nagai121/MolCasta-InternalResearch"
CLONE = Path("/home/hatch/workspace/MolCasta-InternalResearch-git")


def mint_url(repo_path):
    proc = subprocess.run(
        ["gh", "api", f"repos/{REPO}/contents/{repo_path}",
         "--jq", ".download_url"],
        capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"gh api failed for {repo_path}: {proc.stderr[-200:]}")
    return proc.stdout.strip()


def parts_valid(st):
    now = datetime.now(timezone.utc)
    missing = []
    for p in PROTEINS + EXTRA_PARTS:
        info = st["parts"].get(p, {})
        if info.get("repo_path"):
            if not (CLONE / info["repo_path"]).exists():
                missing.append(p)
            continue
        exp = parse_expiry(info.get("expires_at", ""))
        if not info.get("url") or not exp or (exp - now).total_seconds() <= 6 * 3600:
            missing.append(p)
    return missing


def current_best():
    if BEST.exists():
        return json.loads(BEST.read_text())
    return {"auc": -1.0, "iter": None, "cfg": None}


def register(job, best_ref):
    entry = {"iter": job["iter"], "track": job["track"],
             "test": job["test"], "cfg": job["cfg"],
             "registered_at": now_jst().strftime("%Y-%m-%d %H:%M:%S"),
             "criteria": ("screen: 1mix_A >= best + 0.005 -> confirm on "
                          "2qt4_A; hit: confirm >= best_2qt4 + 0.003; "
                          "achievement: >= 0.95 on both (DESIGN8)"),
             "best_ref_1mix": best_ref}
    with REGISTRY.open("a") as fh:
        fh.write(json.dumps(entry) + "\n")
    SEEN.add(cfg_key(job["cfg"]))


def claim_jobs(st):
    with LOCK:
        if DONE.is_set():
            return []
        jobs = []
        inflight_tracks = {j["track"] for j in st["inflight"].values()}

        def take(job):
            job = dict(job)
            st["inflight"][str(job["iter"])] = {**job, "claimed_at": time.time()}
            register(job, current_best().get("auc"))
            jobs.append(job)

        if st["pending_confirm"] and "confirm" not in inflight_tracks:
            pc = st["pending_confirm"]
            take({"iter": pc["iter"], "cfg": pc["cfg"], "test": "2qt4_A",
                  "track": "confirm", "pos": -1})
        else:
            while st.get("retry_queue") and len(jobs) < CHUNK:
                take(st["retry_queue"].pop(0))
            if (len(jobs) < CHUNK and st["best2qt4"] is None
                    and "base2" not in inflight_tracks
                    and not st.get("base2_queued")):
                best = current_best()
                if best.get("cfg"):
                    take({"iter": st["next_iter"], "cfg": best["cfg"],
                          "test": "2qt4_A", "track": "base2", "pos": -1})
                    st["next_iter"] += 1
                    st["base2_queued"] = True
            if len(jobs) < CHUNK and st["emb_pos"] < len(EMB_QUEUE) \
                    and "emb" not in inflight_tracks:
                take({"iter": st["next_iter"], "cfg": EMB_QUEUE[st["emb_pos"]],
                      "test": "1mix_A", "track": "emb", "pos": st["emb_pos"]})
                st["next_iter"] += 1
                st["emb_pos"] += 1
            while len(jobs) < CHUNK:
                cfg = grid_at(st["grid_pos"])
                if cfg is not None:
                    st["grid_pos"] += 1
                    if cfg_key(cfg) in SEEN:
                        continue
                    track = "grid"
                else:
                    cfg = random_cfg(st["rand_pos"])
                    st["rand_pos"] += 1
                    if cfg_key(cfg) in SEEN:
                        continue
                    track = "random"
                take({"iter": st["next_iter"], "cfg": cfg, "test": "1mix_A",
                      "track": track, "pos": -1})
                st["next_iter"] += 1
        save_state(st)
        return jobs


def release_jobs(st, jobs):
    with LOCK:
        for j in jobs:
            st["inflight"].pop(str(j["iter"]), None)
        save_state(st)


def part_url(info):
    if info.get("repo_path"):
        return mint_url(info["repo_path"])
    return info["url"]


def run_chunk(st, jobs, wid):
    with LOCK:
        parts = dict(st["parts"])
    try:
        urls = {p: part_url(parts[p]) for p in PROTEINS}
        residx_url = part_url(parts["res_idx"])
        emb_url = part_url(parts["embeddings"])
    except Exception as e:
        log(f"w{wid} part URL minting failed: {e!r}")
        return None
    script = (TEMPLATE.read_text()
              .replace("__URLS_JSON__", json.dumps(urls))
              .replace("__RESIDX_URL__", residx_url)
              .replace("__EMB_URL__", emb_url)
              .replace("__JOBS_JSON__", json.dumps(
                  [{k: j[k] for k in ("iter", "cfg", "test")} for j in jobs])))
    job_path = CAMP / f"job3_attempt_w{wid}.py"
    job_path.write_text(script)
    env = dict(os.environ)
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "300"
    t0 = time.time()
    try:
        proc = subprocess.run(
            WRAPPER + ["run", "--timeout", str(RUN_TIMEOUT), str(job_path)],
            capture_output=True, text=True, timeout=RUN_TIMEOUT + 1800, env=env)
        out = proc.stdout + "\n" + proc.stderr
        rc = proc.returncode
    except Exception as e:
        log(f"w{wid} chunk launch failed: {e!r}")
        return None
    (CAMP / f"last3_run_output_w{wid}.txt").write_text(out[-60000:])
    if "RESULT_JSON_BEGIN" not in out:
        log(f"w{wid} chunk failed rc={rc} after {time.time() - t0:.0f}s; "
            f"tail: {out[-300:]!r}")
        return None
    payload = out.split("RESULT_JSON_BEGIN")[1].split("RESULT_JSON_END")[0]
    return json.loads(payload)


def already_recorded(it, test):
    if not LOG.exists():
        return False
    for line in LOG.read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("iter") == it and r.get("test") == test and "auc" in r:
            return True
    return False


def roll_day(st):
    today = now_jst().strftime("%Y-%m-%d")
    if st["day"]["date"] != today:
        d = st["day"]
        best = current_best()
        with DAILY.open("a") as fh:
            fh.write(f"- {d['date']}: completed {d['completed']}, "
                     f"best {best.get('auc')} (iter {best.get('iter')}), "
                     f"hits {d['hits']}\n")
        st["day"] = {"date": today, "completed": 0, "hits": 0}


def judge_hit(st, screen_rec, confirm_rec):
    """HIT judgement for one confirmed screening pass."""
    if st["best2qt4"] is None:
        st["unjudged_confirms"].append(
            {"iter": confirm_rec["iter"], "screen_auc": screen_rec["auc"],
             "confirm_auc": confirm_rec["auc"], "cfg": confirm_rec["cfg"]})
        return
    if confirm_rec["auc"] >= st["best2qt4"] + HIT_MARGIN:
        hit = {"iter": confirm_rec["iter"], "cfg": confirm_rec["cfg"],
               "auc_1mix": screen_rec["auc"], "auc_2qt4": confirm_rec["auc"],
               "best2qt4_ref": st["best2qt4"],
               "ts": now_jst().strftime("%Y-%m-%d %H:%M:%S")}
        with HITS.open("a") as fh:
            fh.write(json.dumps(hit) + "\n")
        st["day"]["hits"] += 1
        log(f"HIT iter {confirm_rec['iter']}: 1mix {screen_rec['auc']:.4f} "
            f"2qt4 {confirm_rec['auc']:.4f} (best2qt4 {st['best2qt4']:.4f})")


def record(st, job, rec):
    with LOCK:
        roll_day(st)
        if job.get("track") == "base2":
            st["base2_queued"] = False
            best = current_best()
            if best.get("cfg") and cfg_key(job["cfg"]) == cfg_key(best["cfg"]):
                st["best2qt4"] = rec["auc"]
                log(f"baseline 2qt4_A for current best cfg: AUC {rec['auc']:.4f}")
            else:
                # baseline for a superseded best: keep it as a record
                # but do not use it as the hit reference
                log(f"baseline 2qt4_A for superseded cfg (iter "
                    f"{best.get('iter')} is best now): AUC {rec['auc']:.4f}")
            pending = st["unjudged_confirms"]
            st["unjudged_confirms"] = []
            for u in pending:
                judge_hit(st, {"auc": u["screen_auc"], "cfg": u["cfg"]},
                          {"iter": u["iter"], "auc": u["confirm_auc"],
                           "cfg": u["cfg"]})
            save_state(st)
            return
        if already_recorded(rec["iter"], rec["test"]):
            log(f"iter {rec['iter']} {rec['test']} already recorded; skipped")
            return
        rec = dict(rec)
        rec["ts"] = now_jst().strftime("%Y-%m-%d %H:%M:%S")
        with LOG.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        st["day"]["completed"] += 1
        log(f"iter {rec['iter']} {rec['test']} AUC {rec.get('auc')}")
        if rec["test"] == "1mix_A":
            best = current_best()
            if rec["auc"] > best.get("auc", -1):
                BEST.write_text(json.dumps(
                    {"auc": rec["auc"], "iter": rec["iter"], "cfg": rec["cfg"]},
                    indent=1))
                # the new best has no 2qt4_A value yet
                st["best2qt4"] = None
                st["base2_queued"] = False
                log(f"new best iter {rec['iter']} AUC {rec['auc']:.4f}")
            if rec["auc"] >= TARGET or rec["auc"] >= best.get("auc", -1) + SCREEN_MARGIN:
                if not st["pending_confirm"]:
                    st["pending_confirm"] = {
                        "iter": rec["iter"], "cfg": rec["cfg"],
                        "screen_auc": rec["auc"]}
                    log(f"screening pass iter {rec['iter']} AUC {rec['auc']:.4f}; "
                        "confirmation on 2qt4_A next")
        elif rec["test"] == "2qt4_A" and st["pending_confirm"] \
                and st["pending_confirm"]["iter"] == rec["iter"]:
            pc = st["pending_confirm"]
            st["pending_confirm"] = None
            screen_auc = pc.get("screen_auc")
            if screen_auc is None:
                for line in LOG.read_text().splitlines():
                    r = json.loads(line)
                    if r["iter"] == rec["iter"] and r["test"] == "1mix_A":
                        screen_auc = r["auc"]
            if screen_auc is not None and screen_auc >= TARGET and rec["auc"] >= TARGET:
                SUCCESS.write_text(json.dumps(
                    {"cfg": rec["cfg"],
                     "1mix_A": {"auc": screen_auc},
                     "2qt4_A": {k: rec[k] for k in ("auc", "brier", "logloss", "ece")}},
                    indent=1))
                st["status"] = "complete"
                log(f"TARGET CONFIRMED iter {rec['iter']} "
                    f"2qt4_A AUC {rec['auc']:.4f}; campaign complete")
                DONE.set()
            else:
                judge_hit(st, {"auc": screen_auc, "cfg": rec["cfg"]}, rec)
                if st["best2qt4"] is not None and rec["auc"] > st["best2qt4"]:
                    st["best2qt4"] = rec["auc"]
        save_state(st)


def worker(st, wid):
    fails = 0
    while not DONE.is_set():
        with LOCK:
            missing = parts_valid(st)
            if missing:
                disk = json.loads(STATE.read_text()) if STATE.exists() else {}
                if disk.get("parts"):
                    st["parts"] = disk["parts"]
                    missing = parts_valid(st)
        if missing:
            log(f"w{wid} parts need refresh: {missing}; wait 300s")
            time.sleep(300)
            continue
        jobs = claim_jobs(st)
        if not jobs:
            time.sleep(10)
            continue
        results = run_chunk(st, jobs, wid)
        if results is None:
            fails += 1
            with LOCK:
                for j in jobs:
                    st["inflight"].pop(str(j["iter"]), None)
                    if j["track"] == "confirm":
                        pass  # re-claimed via pending_confirm
                    elif j["track"] == "base2":
                        st["base2_queued"] = False
                    else:
                        st.setdefault("retry_queue", []).append(
                            {k: j[k] for k in ("iter", "cfg", "test", "track", "pos")})
                save_state(st)
            wait = min(60 * (2 ** fails), 900)
            log(f"w{wid} backoff {wait}s (consecutive failures: {fails})")
            time.sleep(wait)
            continue
        fails = 0
        by_iter = {j["iter"]: j for j in jobs}
        for rec in results:
            job = by_iter.get(rec["iter"], {})
            if "error" in rec:
                log(f"attempt error iter {rec['iter']}: {rec['error']}")
                if rec["test"] == "2qt4_A":
                    with LOCK:
                        if job.get("track") == "base2":
                            st["base2_queued"] = False
                        elif st["pending_confirm"]:
                            st["pending_confirm"] = None
                        save_state(st)
                continue
            record(st, job, rec)
        release_jobs(st, jobs)
        time.sleep(5)


def main():
    st = load_state()
    if SUCCESS.exists():
        st["status"] = "complete"
        save_state(st)
        log("SUCCESS file already present; campaign complete")
        return
    with LOCK:
        roll_day(st)
        save_state(st)
    log(f"supervisor v3 start (parallel x{WORKERS}): next_iter={st['next_iter']} "
        f"grid_pos={st['grid_pos']} emb_pos={st['emb_pos']} "
        f"best2qt4={st['best2qt4']} pending_confirm={st['pending_confirm']}")
    threads = [threading.Thread(target=worker, args=(st, w), daemon=True)
               for w in range(WORKERS)]
    for t in threads:
        t.start()
    while not DONE.is_set():
        time.sleep(30)
    log("campaign complete; supervisor exiting")


if __name__ == "__main__":
    main()
