#!/bin/bash
# byline-faces runner, run 2 (Inspiron, Ubuntu). Copyright 2026 Munim, Inc. (MV2). Apache-2.0.
# Made with AI agents working for MV2 of Munim, Inc. See ADDENDUM-EXEC-2.md in
# github.com/munimtechnologies/byline-faces for why and how this runner is used.
#
# B2 = the folder holding this script (e.g. ~/mv2-jobs/byline-faces-run2).
# B1 = run 1's folder (~/mv2-jobs/byline-faces-2026-11-29): its job folders, venv and data cache
#      are reused unchanged. Nothing in B1 is edited except what the jobs' own fetch step writes.
# Outputs: B2/results/<job name>/ (fetch/unittest/main stdout+stderr, exit.txt, out/),
#          B2/run.log, B2/results/RUN-INFO.txt, B2/results/DONE.txt, B2/SETUP-FAILED.txt.
# Outputs include private face images (flagged*/, records.jsonl): they stay on this machine.

set -u
B="$(cd "$(dirname "$0")" && pwd)"
B1="$(dirname "$B")/byline-faces-2026-11-29"
cd "$B" || exit 1
mkdir -p results
LOG="$B/run.log"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOG"; }
fail_setup() { log "SETUP FAILED: $*"; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" > "$B/SETUP-FAILED.txt"; exit 1; }

log "runner 2 start (pid $$)"
rm -f "$B/SETUP-FAILED.txt"

# 1. Wait until execution addendum 2 is public on GitHub main.
ADD_URL="https://raw.githubusercontent.com/munimtechnologies/byline-faces/main/ADDENDUM-EXEC-2.md"
waited=0
until curl -fsS --max-time 60 "$ADD_URL" 2>/dev/null | grep -q "Execution addendum 2"; do
  if [ "$waited" -ge 720 ]; then fail_setup "ADDENDUM-EXEC-2.md not on GitHub main after 12 h"; fi
  if [ "$waited" -eq 0 ]; then log "waiting for ADDENDUM-EXEC-2.md on GitHub main"; fi
  sleep 300; waited=$((waited + 5))
done
log "addendum 2 is public"

# 2. Same job files as run 1: check them against run 1's RUN-INFO before anything runs.
PY="$B1/venv/bin/python"
[ -x "$PY" ] || fail_setup "run 1 venv not found at $B1/venv"
grep -E '^[0-9a-f]{64}  jobs/' "$B1/results/RUN-INFO.txt" > "$B/results/expected-sha256.txt" \
  || fail_setup "no job hashes in run 1 RUN-INFO"
{
  echo "host: $(hostname)"; echo "nproc: $(nproc)"; free -g; uname -srm; echo "start: $(date -u)"
  echo "--- job files checked against run 1 RUN-INFO"
  (cd "$B1" && sha256sum -c "$B/results/expected-sha256.txt")
} > results/RUN-INFO.txt 2>&1 || fail_setup "job files differ from run 1 (see results/RUN-INFO.txt)"
"$PY" -c "import torch, torchvision, cv2, timm, pyarrow, numpy, sys; x = torch.ones(64, 64); print('python', sys.version.split()[0], 'torch', torch.__version__, 'cv2', cv2.__version__, 'timm', timm.__version__, 'numpy', numpy.__version__, 'pyarrow', pyarrow.__version__, 'matmul_ok', float((x @ x).sum()))" \
    >> results/RUN-INFO.txt 2>&1 || fail_setup "import check failed"
log "python ready: $(tail -1 results/RUN-INFO.txt)"

# 3. One request to the Wayback CDX index; wait (re-check every 30 min, up to 24 h) until it answers 200.
wb_ok() {
  local code
  code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 60 'https://web.archive.org/cdx/search/cdx?url=example.com&limit=1')"
  [ "$code" = "200" ]
}
wait_wayback() {
  local w=0
  until wb_ok; do
    if [ "$w" -ge 1440 ]; then log "wayback not answering 200 after 24 h"; return 1; fi
    if [ "$w" -eq 0 ]; then log "wayback not answering 200; waiting"; fi
    sleep 1800; w=$((w + 30))
  done
  log "wayback answers 200"
}

# 4. One job: run_job <result name> <job folder in B1/jobs> <timeout min> <fetch script or -> <test module> <main args...>
run_job() {
  local name="$1" dir="$2" tmo="$3" fetch="$4" test="$5"; shift 5
  local R="$B/results/$name"
  if [ -f "$R/finished.txt" ]; then log "$name already finished, skipping"; return; fi
  if ! wait_wayback; then mkdir -p "$R"; echo "not run: wayback unreachable" > "$R/exit.txt"; return; fi
  mkdir -p "$R/out"
  : > "$R/exit.txt"
  log "$name: start"
  cd "$B1/jobs/$dir" || { echo "cd 1" >> "$R/exit.txt"; cd "$B"; return; }
  if [ "$fetch" != "-" ]; then
    "$PY" "$fetch" > "$R/fetch.out.txt" 2> "$R/fetch.err.txt"; local rc=$?
    echo "fetch $rc" >> "$R/exit.txt"
    if [ $rc -ne 0 ]; then log "$name: fetch failed ($rc)"; cd "$B"; return; fi
  fi
  "$PY" -m unittest -v "$test" > "$R/unittest.out.txt" 2> "$R/unittest.err.txt"; local rt=$?
  echo "unittest $rt" >> "$R/exit.txt"
  if [ $rt -ne 0 ]; then log "$name: unit tests failed ($rt)"; cd "$B"; return; fi
  log "$name: unit tests passed, main step started"
  timeout "${tmo}m" "$PY" "$@" --out-dir "$R/out" --data-dir "$B1/data" > "$R/main.out.txt" 2> "$R/main.err.txt"
  local rm=$?
  echo "main $rm" >> "$R/exit.txt"
  date -u > "$R/finished.txt"
  log "$name: main step exit $rm"
  (cd "$R/out" && find . -type f -name '*.json*' -exec sha256sum {} + > "$R/out-json-sha256.txt" 2>/dev/null)
  cd "$B"
}

# 5. The jobs (ADDENDUM-EXEC-2): survey 3 graded run, then run 2 of surveys 4 and 2, an hour apart.
run_job byline-faces-atlas1-v2 atlas 175 fetch_base3.py test_atlas \
  -X faulthandler atlas.py --time-budget-min 135 --calib-n 100 --pages-per-case 30
sleep 3600
run_job byline-faces-timeline1-v1-run2 timeline 170 fetch_base3.py test_timeline \
  timeline.py --time-budget-min 120 --captures-per-page 10 --pause 5
sleep 3600
run_job byline-faces-eras1-v1-run2 eras 660 fetch_base.py test_eras \
  eras.py --time-budget-min 600 --calib-n 200 --max-sites 1500 --threads 1 --rate 0.2

date -u > "$B/results/DONE.txt"
log "all jobs done"
