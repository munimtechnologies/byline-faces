#!/bin/bash
# byline-faces runner for the Inspiron (Ubuntu). Copyright 2026 Munim, Inc. (MV2). Apache-2.0.
# Made with AI agents working for MV2 of Munim, Inc. See ADDENDUM-EXEC-1.md in
# github.com/munimtechnologies/byline-faces for why and how this runner is used.
#
# Layout (B = the folder holding this script):
#   B/jobs/{atlas,timeline,eras,survey1}/   the four job folders exactly as filed for the compete lane
#   B/data/                                 shared download cache (the compete lane's data_key "byline-faces")
#   B/results/<job name>/                   fetch/unittest/main stdout+stderr, exit.txt, out/
#   B/run.log, B/results/RUN-INFO.txt, B/results/DONE.txt, B/SETUP-FAILED.txt (only on failure)
# Jobs run ONE AT A TIME with the exact pre-registered commands. A job whose results folder has
# finished.txt is skipped, so re-starting the runner resumes where it stopped.
# Outputs include private face images (flagged*/, records.jsonl): they stay on this machine.

set -u
B="$(cd "$(dirname "$0")" && pwd)"
cd "$B" || exit 1
mkdir -p results data
LOG="$B/run.log"
log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" >> "$LOG"; }
fail_setup() { log "SETUP FAILED: $*"; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" > "$B/SETUP-FAILED.txt"; exit 1; }

log "runner start (pid $$)"
rm -f "$B/SETUP-FAILED.txt"

# 1. Wait until the execution addendum is public on GitHub, so the venue is fixed before any data.
ADD_URL="https://raw.githubusercontent.com/munimtechnologies/byline-faces/main/ADDENDUM-EXEC-1.md"
waited=0
until curl -fsS --max-time 60 "$ADD_URL" 2>/dev/null | grep -q "Execution addendum 1"; do
  if [ "$waited" -ge 720 ]; then fail_setup "ADDENDUM-EXEC-1.md not on GitHub main after 12 h"; fi
  if [ "$waited" -eq 0 ]; then log "waiting for ADDENDUM-EXEC-1.md on GitHub main"; fi
  sleep 300; waited=$((waited + 5))
done
log "addendum is public"

# 2. Record the machine and the exact files that will run.
{
  echo "host: $(hostname)"; echo "nproc: $(nproc)"; free -g; uname -srm; echo "start: $(date -u)"
  echo "--- sha256 of job files"; sha256sum jobs/*/*.py jobs/*/*.txt
} > results/RUN-INFO.txt 2>&1

# 3. Python 3.12 in a user-space venv (system python3 is 3.14 without ensurepip).
if [ ! -x "$B/venv/bin/python" ]; then
  UV="$(command -v uv || true)"
  for c in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
    if [ -z "$UV" ] && [ -x "$c" ]; then UV="$c"; fi
  done
  if [ -z "$UV" ]; then
    log "installing uv (user space)"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh >> "$LOG" 2>&1 || fail_setup "uv install"
    UV="$HOME/.local/bin/uv"
  fi
  log "uv: $UV"
  "$UV" venv --python 3.12 "$B/venv" >> "$LOG" 2>&1 || fail_setup "uv venv 3.12"
  "$UV" pip install --python "$B/venv/bin/python" --index-strategy unsafe-best-match \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      torch==2.5.1+cpu torchvision==0.20.1+cpu >> "$LOG" 2>&1 || fail_setup "torch install"
  "$UV" pip install --python "$B/venv/bin/python" -r "$B/jobs/atlas/requirements-eras.txt" >> "$LOG" 2>&1 \
      || fail_setup "requirements-eras install"
fi
PY="$B/venv/bin/python"
"$PY" -c "import torch, torchvision, cv2, timm, pyarrow, numpy, sys; x = torch.ones(64, 64); print('python', sys.version.split()[0], 'torch', torch.__version__, 'cv2', cv2.__version__, 'timm', timm.__version__, 'numpy', numpy.__version__, 'pyarrow', pyarrow.__version__, 'matmul_ok', float((x @ x).sum()))" \
    >> results/RUN-INFO.txt 2>&1 || fail_setup "import check failed (see results/RUN-INFO.txt; an 'Illegal instruction' means this CPU lacks an instruction set the wheel needs)"
log "python ready: $(tail -1 results/RUN-INFO.txt)"

# 4. One job: run_job <job name> <folder> <timeout minutes> <fetch script or -> <test module> <main script and args...>
run_job() {
  local name="$1" dir="$2" tmo="$3" fetch="$4" test="$5"; shift 5
  local R="$B/results/$name"
  if [ -f "$R/finished.txt" ]; then log "$name already finished, skipping"; return; fi
  mkdir -p "$R/out"
  : > "$R/exit.txt"
  log "$name: start"
  cd "$B/jobs/$dir" || { echo "cd 1" >> "$R/exit.txt"; return; }
  if [ "$fetch" != "-" ]; then
    "$PY" "$fetch" > "$R/fetch.out.txt" 2> "$R/fetch.err.txt"; local rc=$?
    echo "fetch $rc" >> "$R/exit.txt"
    if [ $rc -ne 0 ]; then log "$name: fetch failed ($rc)"; cd "$B"; return; fi
  fi
  "$PY" -m unittest -v "$test" > "$R/unittest.out.txt" 2> "$R/unittest.err.txt"; local rt=$?
  echo "unittest $rt" >> "$R/exit.txt"
  if [ $rt -ne 0 ]; then log "$name: unit tests failed ($rt)"; cd "$B"; return; fi
  log "$name: unit tests passed, main step started"
  timeout "${tmo}m" "$PY" "$@" --out-dir "$R/out" --data-dir "$B/data" > "$R/main.out.txt" 2> "$R/main.err.txt"
  local rm=$?
  echo "main $rm" >> "$R/exit.txt"
  date -u > "$R/finished.txt"
  log "$name: main step exit $rm"
  (cd "$R/out" && find . -type f -name '*.json*' -exec sha256sum {} + > "$R/out-json-sha256.txt" 2>/dev/null)
  cd "$B"
}

# 5. The four jobs, exactly as filed (order: atlas, timeline, eras, survey 1).
run_job byline-faces-atlas1-v2 atlas 175 fetch_base3.py test_atlas \
  atlas.py --time-budget-min 135 --calib-n 100 --pages-per-case 30
run_job byline-faces-timeline1-v1 timeline 170 fetch_base3.py test_timeline \
  timeline.py --time-budget-min 120 --captures-per-page 10
run_job byline-faces-eras1-v1 eras 240 fetch_base.py test_eras \
  eras.py --time-budget-min 210 --calib-n 200 --max-sites 1500 --threads 4 --rate 1.5
run_job byline-faces-survey1-v2 survey1 180 - test_byline_faces \
  job.py --time-budget-min 160 --calib-fake 300 --calib-real 300 --neg-n 1000 --max-sites 2500 --threads 16

date -u > "$B/results/DONE.txt"
log "all jobs done"
