#!/bin/bash
# Battery round 2 chain: run trials in priority order, skipping trials
# whose partial result file already exists (resume after VM reboot /
# OOM). Before each trial, wait until at least MEM_NEED_MB of memory is
# available (other tenants on this VM come and go; starting a GBM fit
# into a full machine is what SIGKILLed round 1 repeatedly). Each
# trial writes results_battery2_t<N>.json; the combiner merges them
# into results_battery2.json at the end.
cd ~/workspace/rod-survival-exp || exit 1
PY=~/workspace/mt-venv/bin/python
export OPENMM_CPU_THREADS=1
MEM_NEED_MB=1800

avail_mb() {
  awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo
}

wait_mem() {
  local tries=0
  while [ "$(avail_mb)" -lt "$MEM_NEED_MB" ]; do
    if [ $((tries % 12)) -eq 0 ]; then
      echo "[chain] waiting for memory: avail $(avail_mb) MB < $MEM_NEED_MB MB $(date)"
    fi
    tries=$((tries + 1))
    sleep 300
  done
}

# complete = partial has both test proteins, or carries a _status
# (t3 not_executed). Trial scripts save after each test protein, so a
# partial that exists but is incomplete must be resumed, not skipped.
complete() {
  $PY - "$1" <<'EOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(1)
ok = isinstance(d, dict) and (("_status" in d)
      or ("1mix_A" in d and "2qt4_A" in d))
sys.exit(0 if ok else 1)
EOF
}

run_trial() {
  local tag="$1" script="$2" partial="$3"
  if complete "$partial"; then
    echo "[chain] $tag already done, skipping $(date)"
    return 0
  fi
  local attempt=1
  while [ $attempt -le 6 ]; do
    wait_mem
    echo "[chain] $tag start attempt $attempt $(date)"
    $PY -u "$script" > "battery2_${tag}.log" 2>&1
    if complete "$partial"; then
      echo "[chain] $tag done $(date)"
      return 0
    fi
    echo "[chain] $tag attempt $attempt produced no result $(date)"
    attempt=$((attempt + 1))
    sleep 120
  done
  echo "[chain] $tag FAILED after retries $(date)"
  return 1
}

run_trial t1 battery2_t1.py results_battery2_t1.json || exit 1
run_trial t2 battery2_t2.py results_battery2_t2.json || exit 1
run_trial t4 battery2_t4.py results_battery2_t4.json || exit 1
run_trial t5 battery2_t5.py results_battery2_t5.json || exit 1
run_trial t3 battery2_t3.py results_battery2_t3.json || exit 1
$PY -u battery2_combine.py > battery2_combine.log 2>&1
echo "[chain] ALL DONE $(date)"
