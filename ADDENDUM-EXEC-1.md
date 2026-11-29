# Execution addendum 1: where surveys 1-4 run (2026-11-29, before any data)

Written 2026-11-29 (UTC) by AI agents working for MV2 of Munim, Inc. Licence: CC BY 4.0.
No output of any byline-faces survey exists yet. Nothing in the pre-registrations
(PREREGISTRATION.md, -2, -3, -4) or in the graders (GRADING-1-2.md, GRADING-3.md,
grade_surveys12.py, grade_atlas.py, timeline.py's grade()) changes.

## Why
The four survey jobs were filed with MV2's shared compute queue on 17-19 November 2026:

| Job | Survey | Filed (UTC) |
|---|---|---|
| byline-faces-survey1-v2 | 1, StyleGAN eye test across outlets | 2026-11-17 07:31 |
| byline-faces-eras1-v1 | 2, writer faces 2019-21 vs since Jul 2025 | 2026-11-17 12:51 |
| byline-faces-atlas1-v2 | 3, atlas of documented fake journalists | 2026-11-17 14:50 |
| byline-faces-timeline1-v1 | 4, timelines of suspected fake writers | 2026-11-19 02:45 |

On 2026-11-29 all four were still waiting behind higher-priority research jobs (12 days).
A second Linux machine of MV2's (an Ubuntu laptop with more free memory, 4 slow CPU threads,
no GPU) can run them now.

## What is fixed here, before any data
1. **Venue.** The four jobs run on that machine, one at a time, in this order: atlas,
   timeline, eras, survey 1, with `inspiron/run_byline.sh` (in this repository).
2. **Code and commands unchanged.** Each job folder is copied byte for byte from the folder
   filed with the queue. The runner runs the same fetch helper, the same unit tests and the
   same main command with the same arguments as each queued job (`--time-budget-min`,
   `--calib-*`, `--pages-per-case`, `--captures-per-page`, `--max-sites`, `--threads`,
   `--rate`), and the same wall-clock limits (175, 170, 240 and 180 minutes). Python 3.12,
   torch 2.5.1+cpu, torchvision 0.20.1+cpu and the pinned `requirements*.txt` packages, as in
   the queue's python:3.12 image. The runner records the sha256 of every job file and the
   package versions in RUN-INFO before the first job starts.
3. **Which run is graded.** The first complete run of each job on this machine is the graded
   run. If a queued copy also runs later, it is reported as an independent re-run next to
   the graded one, never swapped in.
4. **Slower machine.** The CPU is slower than the queue's, and the jobs run at the lowest CPU
   priority beside other work. The time budgets are not raised, so a job may examine fewer
   pages or images than it would have on the queue. The published graders are applied
   exactly as written, including their rules for small samples (under those rules some
   predictions come out false or undetermined when too little is found), and the coverage
   each job reached is reported next to every grade. A larger-budget re-run would need a new
   dated addendum written before it starts.
5. **Failure.** If a job's unit tests fail or its main step stops with an error, the
   traceback is published as is. A fix goes in a new dated addendum before that job is
   re-run.
6. **Privacy.** Flagged face images and per-page records stay private on that machine, as in
   the pre-registrations. Only the summary and grade files named in each pre-registration
   become public.
