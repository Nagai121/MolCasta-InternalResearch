#!/bin/bash
# t3 driver: probe timing, then run all 42 replicas on Colab T4.
export HOME=/home/hatch
# Resumable: replicas with mdwin_hb_{tid}.npz in md_results/ are skipped.
set -u
cd /home/hatch/workspace/rod-survival-exp
PY=/home/hatch/workspace/mt-venv/bin/python
COLAB="env COLAB_CLI_REQUEST_TIMEOUT=300 /home/hatch/.local/share/colab-cli-venv/bin/python /home/hatch/workspace/colab-cli/run_colab.py"
LOG=md_results/driver.log
mkdir -p md_results colab_jobs

log() { echo "[driver] $* $(date)" >> "$LOG"; }

run_job() { # $1 = job script, $2 = run log
  for i in $(seq 1 30); do
    $COLAB run --gpu T4 --timeout 7200 "$1" > "$2" 2>&1
    if grep -q "RESULT_B64_BEGIN" "$2"; then return 0; fi
    if grep -q "Allocation refused" "$2"; then
      log "allocation refused (attempt $i), waiting 5 min: $1"
      sleep 300; continue
    fi
    log "run failed (attempt $i), see $2"
    sleep 60
  done
  return 1
}

extract() { # $1 = run log, $2 = output npz
  "$PY" - "$1" "$2" <<'EOF'
import base64, re, sys
txt = open(sys.argv[1], errors="ignore").read()
m = re.search(r"RESULT_B64_BEGIN(.*?)RESULT_B64_END", txt, re.S)
if not m:
    sys.exit(1)
b64 = "".join(re.findall(r"[A-Za-z0-9+/=]{20,}", m.group(1)))
open(sys.argv[2], "wb").write(base64.b64decode(b64))
EOF
}

# --- probe (skip if a probe timing already recorded) ---
if [ ! -f md_results/probe_timing.txt ]; then
  log "probe start"
  if run_job colab_jobs/md_probe_1mix_R1.py md_results/probe_run.log; then
    grep -E "origin .* done" md_results/probe_run.log | tail -1 > md_results/probe_timing.txt
    log "probe ok: $(cat md_results/probe_timing.txt)"
  else
    log "probe FAILED"
    exit 1
  fi
fi

# --- production: 42 replicas ---
TIDS=$("$PY" - <<'EOF'
prots = ["1bgf_A","1ifg_A","1j8r_A","1mix_A","1msc_A","1qw2_A","2b0a_A",
         "2cg7_A","2j6b_A","2qev_A","2qt4_A","2w0g_A","3hvv_A","5ydn_A"]
for p in prots:
    for r in (1,2,3):
        print(f"atlas-{p}-analysis-R{r}")
EOF
)
for tid in $TIDS; do
  out="md_results/mdwin_hb_${tid}.npz"
  [ -f "$out" ] && { log "skip $tid"; continue; }
  "$PY" md_gen_job.py "$tid" >> "$LOG" 2>&1
  log "run $tid"
  if run_job "colab_jobs/md_run_${tid}.py" "md_results/colab_${tid}.log"; then
    if extract "md_results/colab_${tid}.log" "$out"; then
      log "done $tid"
    else
      log "extract FAILED $tid"
    fi
  else
    log "FAILED $tid"
  fi
done
log "ALL FINISHED"
