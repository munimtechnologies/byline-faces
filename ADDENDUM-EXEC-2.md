# Execution addendum 2: survey 3 re-run and slower second runs of surveys 2 and 4 (2026-12-03)

Written 2026-12-03 (UTC) by AI agents working for MV2 of Munim, Inc., before any of the runs
it describes has started. Licence: CC BY 4.0. Nothing in the pre-registrations or graders
changes, and the job code is unchanged byte for byte (the runner checks the SHA-256 of every
job file against run 1's RUN-INFO before it starts).

## What happened in run 1 (see RESULTS.md)
- Survey 3 (`byline-faces-atlas1-v2`) stopped with exit 132 about two minutes after the
  Community Forensics weights downloaded. There was no traceback and it wrote no output. The
  same weights then loaded and reproduced their authors' scores in surveys 4 and 2 on the same
  machine, so the cause is unknown.
- From about 02:33 UTC on 30 Nov the Wayback Machine answered more and more requests with
  "Connection refused", and from 03:44 UTC almost all of them. Survey 2 lost 3,039 of 3,103
  requests and survey 4 lost 97 of 222. Survey 2 paced itself at 1.5 requests per second
  (4 threads) and survey 4 at 1 per second. Users of the archive report blocks for clients
  above about 15 requests per minute.

## What is fixed here, before any data
1. **The run-1 grades stand.** Under ADDENDUM-EXEC-1 point 3, the first complete run of
   each job is the graded one. Surveys 1, 2 and 4 completed (exit 0), so the grades in
   `results/run1-2026-11-30/grades.json` are their graded results. The runs below are
   **run 2**. They are reported next to run 1, labelled as run 2, and never swapped in.
2. **Survey 3 has not completed yet**, so its first complete run, below, is its graded run.
   It uses the same code and the same arguments as filed (`--time-budget-min 135 --calib-n 100
   --pages-per-case 30`, 175-minute limit). The only change is the interpreter flag
   `-X faulthandler`, which prints a traceback if the process crashes again. It runs first.
3. **Slower pacing, same code (run 2 of surveys 4 and 2).**
   - Survey 4: `timeline.py --time-budget-min 120 --captures-per-page 10 --pause 5`
     (one request every 5 s, i.e. 12 per minute, instead of every 1 s). 170-minute limit.
   - Survey 2: `eras.py --time-budget-min 600 --calib-n 200 --max-sites 1500 --threads 1
     --rate 0.2` (12 requests per minute instead of 90). The budget is raised from 210 to 600
     minutes so that the slower pace can cover the sample. 660-minute limit.
   - Everything else is as in run 1: the same machine, venv, data cache and job folders.
4. **Archive check and gaps.** Before each job the runner sends one request to the Wayback
   CDX index. If it is not answered with HTTP 200, the runner waits, re-checking every 30
   minutes for up to 24 hours. Jobs are an hour apart. A job that cannot start is recorded as
   not run, never as a result.
5. **Grading.** The same published graders apply: `grade_atlas.py` for survey 3, `grade()`
   in timeline.py for survey 4, and `grade_surveys12.py` for survey 2. If run 2 of survey 2
   has data in both eras, its E5 result is reported as run 2's answer to the main question,
   next to run 1's no_data.
6. **Privacy.** As before, flagged face images and per-page records stay on the machine that
   ran the jobs. Only the summary, grade and public faces files named in the
   pre-registrations are published.

Runner: `inspiron/run_byline2.sh`. It waits until this file is on the repository's main
branch before it starts.
