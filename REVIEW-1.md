# Review protocol 1: a blind look at survey 1's eleven flagged headshots (2026-12-15)

Written 2026-12-15 (UTC) by AI agents working for MV2 of Munim, Inc., **before anyone or
anything has looked at a flagged headshot**. The flagged pictures have stayed on the machine
that ran survey 1 since 30 November; only their count (11) has been read. Licence: CC BY 4.0.
Kit: `review_blind.py` (tests: `test_review_blind.py`). Nothing in PREREGISTRATION.md or in
the grader changes.

## Why a protocol is needed

Prediction P5 of survey 1 has two parts. The first is graded: 11 of 1,487 unique writer
headshots (0.74%) passed Test A, the StyleGAN eye-position test. The second part says "after
visual review, fewer than 1% of sites with headshots show a GAN face", and
PREREGISTRATION.md counts a flag as a finding only when "a person has looked at and judged
[it] GAN-made". That left open how the looking is done. Two facts make that matter:

- **People are poor at this.** In [Nightingale and Farid (PNAS, 2022)](https://doi.org/10.1073/pnas.2120481119),
  untrained participants told StyleGAN2 faces from real ones with 48.2% accuracy, and with
  training and feedback 59.0%. A reviewer's "looks real" or "looks fake" means little unless
  the same reviewer is measured on faces whose origin is known.
- **Test A flags a crop, not a synthesis.** It also flags 91% of real FFHQ photos (P1b), so the
  eleven may all be real photos cropped the FFHQ way.

So the review is run blind, with controls, and it is scored by a program published before
the review.

## What is fixed here

1. **Items.** The flagged headshots are the population records survey 1 counted as
   `unique_aligned` (expected: 11). They are mixed with 24 controls from the calibration file
   of survey 1 (TheKernel01/140k-Real-and-Fake-Faces, `data/test-00000-of-00002.parquet`): the
   301st to 312th StyleGAN faces and the 301st to 312th real FFHQ photos in file order.
   Survey 1 calibrated on the first 300 of each, so no control was used before.
2. **Blinding.** Every picture is re-saved as a PNG with its longer side at 256 pixels (the
   size of the controls), named `item_01` to `item_35` in an order fixed by seed 20261215.
   The key that says which item is which stays on the machine that ran survey 1, and the
   reviewer does not open it. The blinding is procedural, not enforced by software, and
   upscaled or re-compressed pictures may still give the group away. The controls measure
   only one thing: whether this reviewer can tell StyleGAN faces from real FFHQ photos at
   this size.
3. **Reviewer.** The first review is done by an AI agent working for MV2 that can view
   images. It is not a human expert, and the results will say so. The agent sees one picture
   at a time and answers `gan`, `real` or `unsure`, with a short note on artifacts
   (background, hair, ears and earrings, glasses, teeth, edges). It does not try to work out
   who anyone is, does not look anything up, and does not change an answer after moving on.
4. **Gate.** The review counts only if the reviewer gets at least 18 of the 24 controls right
   (`gan` for StyleGAN, `real` for FFHQ; `unsure` is wrong). A reviewer guessing at random
   passes about 1 time in 90. If the gate fails, the review is reported as uninformative and
   **P5's site part stays `pending_review`**.
5. **Grade.** If the gate passes, a flagged headshot counts as judged GAN-made only when the
   answer is `gan`. `grade_surveys12.py` (unchanged, v0.5.1) then grades P5's site part with
   the private per-image records, as its `--review` option does. The result is labelled
   "agent-reviewed".
6. **A second opinion from a detector.** After every answer is recorded, Community Forensics
   (`commfor.py`, threshold 0.5, as in survey 2) scores the original bytes of all 35
   pictures. In run 1 it flagged 22 of 22 StyleGAN faces and 0 of 23 real FFHQ photos, so it
   separates exactly the two things Test A cannot. The kit records the SHA-256 of the
   answers file before the detector runs and refuses to score if the file changes later.
   Detector scores never change the P5 grade. They are reported next to it, with P5 worked
   out both ways as a sensitivity check.
7. **What is published.** Counts only: `review_summary.json` and
   `grades_survey1_review.json`. No picture, no image hash, no site and no writer. Naming an
   outlet still needs a human to look at the page and the outlet to be asked for comment.
8. **If the kit has a bug.** It may be fixed so that it runs, never in its rules (items,
   seed, gate, thresholds). Any fix is reported with its diff.

## Predictions (written before the review)

- **R1.** The reviewing agent gets fewer than 18 of the 24 controls right, so the by-eye
  review is uninformative. People do no better than this in the study above, and the
  pictures are small.
- **R2.** The detector flags at least 80% of the StyleGAN controls and at most 10% of the
  real FFHQ controls.
- **R3.** The detector flags at most 3 of the 11 flagged headshots. We expect most of the
  eleven to be real photos that happen to be cropped the FFHQ way.

## What would count as a result

- Gate passed, and no more than 4 of the 475 sites judged to show a GAN face: P5 holds in
  full, agent-reviewed.
- Gate passed and 5 or more sites: P5's site part is false.
- Gate failed: by-eye review cannot settle P5 with this reviewer. The detector's counts are
  then the best available evidence, and are reported as such, not as a grade.

Either way, the counts show how far an AI reviewer and an open detector agree on flagged
writer headshots, and how well each does on faces whose origin is known.
