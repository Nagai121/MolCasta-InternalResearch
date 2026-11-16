"""VM-side supervisor for the 0.95 campaign on Colab (DESIGN8).

Fallback design approved by Echizen 2026-11-16 (Drive routes all
failed): campaign state lives here in the workspace, the converted
data is split per protein on temporary storage (re-uploaded before
expiry), each Colab run is a short chunk of attempts whose results
come back on stdout, and this supervisor keeps launching chunks
until the target is confirmed or it is stopped.

State: colab_campaign/state.json {next_iter, parts, pending_confirm,
status}. Canonical campaign records stay in ../campaign095_log.jsonl,
../campaign095_best.json, ../campaign095_SUCCESS.json.
"""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BASE = Path("/home/hatch/workspace/rod-survival-exp")
CAMP = BASE / "colab_campaign"
STATE = CAMP / "state.json"
SLOG = CAMP / "supervisor.log"
LOG = BASE / "campaign095_log.jsonl"
BEST = BASE / "campaign095_best.json"
SUCCESS = BASE / "campaign095_SUCCESS.json"
TEMPLATE = CAMP / "attempt_template.py"
WRAPPER = ["/home/hatch/.local/share/colab-cli-venv/bin/python",
           "/home/hatch/workspace/colab-cli/run_colab.py"]
REMOTE_STORAGE = "/opt/hatch/bin/remote-storage"
PROTEINS = ["1bgf_A", "1ifg_A", "1j8r_A", "1mix_A", "1msc_A", "1qw2_A", "2b0a_A",
            "2cg7_A", "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A"]
TARGET = 0.95
CHUNK = 2
RUN_TIMEOUT = 5400


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with SLOG.open("a") as fh:
        fh.write(line + "\n")


def config_stream():
    starters = [
        dict(kind="base+rich", max_iter=400, lr=0.06, leaves=63, min_leaf=20, l2=0.0, cap=40000, seed=0),
        dict(kind="rich", max_iter=400, lr=0.06, leaves=63, min_leaf=20, l2=0.0, cap=40000, seed=0),
        dict(kind="base+rich", max_iter=1200, lr=0.03, leaves=127, min_leaf=20, l2=0.0, cap=40000, seed=0),
        dict(kind="base+rich", max_iter=800, lr=0.05, leaves=255, min_leaf=40, l2=0.1, cap=80000, seed=1),
        dict(kind="rich", max_iter=1500, lr=0.02, leaves=127, min_leaf=60, l2=0.0, cap=80000, seed=2),
    ]
    for s in starters:
        yield s
    i = 0
    while True:
        rng = np.random.default_rng(10000 + i)
        yield dict(kind=str(rng.choice(["base+rich", "rich"])),
                   max_iter=int(rng.integers(300, 2500)),
                   lr=float(rng.uniform(0.015, 0.1)),
                   leaves=int(rng.choice([31, 63, 127, 255, 511])),
                   min_leaf=int(rng.integers(10, 200)),
                   l2=float(rng.uniform(0.0, 1.0)),
                   cap=int(rng.choice([40000, 80000, 120000])),
                   seed=int(rng.integers(0, 100000)))
        i += 1


def config_at(index):
    for i, cfg in enumerate(config_stream()):
        if i == index:
            return cfg
    raise IndexError(index)


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"next_iter": 3, "parts": {}, "pending_confirm": None,
            "status": "running"}


def save_state(st):
    STATE.write_text(json.dumps(st, indent=1))


def parse_expiry(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def ensure_parts(st):
    """Uploads cannot run from this service (the storage tool needs an
    interactive approval context). Parts are uploaded agent-side by
    refresh_uploads.py into state.json; here we only check that every
    part has a URL with > 6 h of validity left."""
    now = datetime.now(timezone.utc)
    missing = []
    for p in PROTEINS:
        info = st["parts"].get(p, {})
        exp = parse_expiry(info.get("expires_at", ""))
        if not info.get("url") or not exp or (exp - now).total_seconds() <= 6 * 3600:
            missing.append(p)
    if missing:
        raise RuntimeError(f"parts need refresh: {missing}")


def run_chunk(st, jobs):
    urls = {p: st["parts"][p]["url"] for p in PROTEINS}
    script = (TEMPLATE.read_text()
              .replace("__URLS_JSON__", json.dumps(urls))
              .replace("__JOBS_JSON__", json.dumps(jobs)))
    job_path = CAMP / "job_attempt.py"
    job_path.write_text(script)
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "300"
    t0 = time.time()
    proc = subprocess.run(
        WRAPPER + ["run", "--timeout", str(RUN_TIMEOUT), str(job_path)],
        capture_output=True, text=True, timeout=RUN_TIMEOUT + 1800, env=env)
    out = proc.stdout + "\n" + proc.stderr
    (CAMP / "last_run_output.txt").write_text(out[-60000:])
    if "RESULT_JSON_BEGIN" not in out:
        log(f"chunk failed rc={proc.returncode} after {time.time() - t0:.0f}s; "
            f"tail: {out[-300:]!r}")
        return None
    payload = out.split("RESULT_JSON_BEGIN")[1].split("RESULT_JSON_END")[0]
    return json.loads(payload)


def record(rec):
    rec = dict(rec)
    rec["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with LOG.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    log(f"iter {rec['iter']} {rec['test']} AUC {rec.get('auc')}")


def main():
    st = load_state()
    if SUCCESS.exists():
        st["status"] = "complete"
        save_state(st)
        log("SUCCESS file already present; campaign complete")
        return
    log(f"supervisor start: next_iter={st['next_iter']} "
        f"pending_confirm={st['pending_confirm']}")
    while True:
        try:
            ensure_parts(st)
        except Exception as e:
            log(f"ensure_parts failed: {e!r}; retry in 300s")
            time.sleep(300)
            continue
        if st["pending_confirm"]:
            pc = st["pending_confirm"]
            jobs = [{"iter": pc["iter"], "cfg": pc["cfg"], "test": "2qt4_A"}]
        else:
            jobs = [{"iter": st["next_iter"] + k,
                     "cfg": config_at(st["next_iter"] + k), "test": "1mix_A"}
                    for k in range(CHUNK)]
        results = run_chunk(st, jobs)
        if results is None:
            time.sleep(300)
            continue
        for rec in results:
            if "error" in rec:
                log(f"attempt error iter {rec['iter']}: {rec['error']}")
                if rec["test"] == "1mix_A" and not st["pending_confirm"]:
                    st["next_iter"] = max(st["next_iter"], rec["iter"] + 1)
                if st["pending_confirm"] and rec["test"] == "2qt4_A":
                    st["pending_confirm"] = None
                save_state(st)
                continue
            record(rec)
            if rec["test"] == "1mix_A":
                st["next_iter"] = max(st["next_iter"], rec["iter"] + 1)
                best = json.loads(BEST.read_text()) if BEST.exists() else {"auc": -1.0}
                if rec["auc"] > best.get("auc", -1):
                    BEST.write_text(json.dumps(
                        {"auc": rec["auc"], "iter": rec["iter"], "cfg": rec["cfg"]},
                        indent=1))
                if rec["auc"] >= TARGET and not st["pending_confirm"]:
                    st["pending_confirm"] = {"iter": rec["iter"], "cfg": rec["cfg"]}
                    log(f"screening hit iter {rec['iter']} AUC {rec['auc']:.4f}; "
                        "confirmation on 2qt4_A next")
            elif rec["test"] == "2qt4_A" and st["pending_confirm"]:
                st["pending_confirm"] = None
                if rec["auc"] >= TARGET:
                    cfg = rec["cfg"]
                    screen = None
                    for line in LOG.read_text().splitlines():
                        r = json.loads(line)
                        if r["iter"] == rec["iter"] and r["test"] == "1mix_A":
                            screen = {k: r[k] for k in ("auc", "brier", "logloss", "ece")}
                    SUCCESS.write_text(json.dumps(
                        {"cfg": cfg, "1mix_A": screen,
                         "2qt4_A": {k: rec[k] for k in ("auc", "brier", "logloss", "ece")}},
                        indent=1))
                    st["status"] = "complete"
                    save_state(st)
                    log(f"TARGET CONFIRMED iter {rec['iter']} "
                        f"2qt4_A AUC {rec['auc']:.4f}; campaign complete")
                    return
                log(f"confirmation failed iter {rec['iter']} "
                    f"2qt4_A AUC {rec['auc']:.4f}; resuming search")
            save_state(st)
        time.sleep(10)


if __name__ == "__main__":
    main()
