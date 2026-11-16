"""Agent-side uploader for campaign data parts.

Run from an interactive agent session (the storage tool needs an
approval context the supervisor service does not have). Uploads any
part whose URL is missing or expires within 12 h, and merges the
fresh URLs into state.json. Prints one line per part.
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

CAMP = Path("/home/hatch/workspace/rod-survival-exp/colab_campaign")
STATE = CAMP / "state.json"
REMOTE_STORAGE = "/opt/hatch/bin/remote-storage"
PROTEINS = ["1bgf_A", "1ifg_A", "1j8r_A", "1mix_A", "1msc_A", "1qw2_A", "2b0a_A",
            "2cg7_A", "2j6b_A", "2qev_A", "2qt4_A", "2w0g_A", "3hvv_A", "5ydn_A"]


def parse_expiry(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def main():
    st = json.loads(STATE.read_text()) if STATE.exists() else {
        "next_iter": 3, "parts": {}, "pending_confirm": None, "status": "running"}
    now = datetime.now(timezone.utc)
    for p in PROTEINS:
        info = st["parts"].get(p, {})
        exp = parse_expiry(info.get("expires_at", ""))
        if info.get("url") and exp and (exp - now).total_seconds() > 12 * 3600:
            print("fresh", p, flush=True)
            continue
        out = subprocess.run(
            [REMOTE_STORAGE, "upload-file", "--path", str(CAMP / "data" / f"{p}.npz")],
            capture_output=True, text=True, timeout=1800)
        res = json.loads(out.stdout.strip().splitlines()[-1])
        st["parts"][p] = {"url": res["url"], "expires_at": res["expires_at"]}
        STATE.write_text(json.dumps(st, indent=1))
        print("uploaded", p, res["expires_at"], flush=True)
    print("ALL_PARTS_READY", flush=True)


if __name__ == "__main__":
    sys.exit(main())
