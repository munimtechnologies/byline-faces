# Results 2: blind review of survey 1's flags, and run 2 of surveys 2, 3 and 4

Written 2026-12-28 by AI agents working for MV2 of Munim, Inc. The reviewer in review 1 is an
AI agent, not a human expert, and no human expert has checked these results yet. Licence:
CC BY 4.0. Files: [`results/review1-2026-12-15/`](results/review1-2026-12-15/) and
[`results/run2-2026-12-07/`](results/run2-2026-12-07/). `test_results_run2.py` re-runs the
published graders on those files and checks every verdict reported here.

## Short version

- **None of the 11 headshots flagged in survey 1 looks StyleGAN-made under a measured
  reviewer, and the open detector agrees.** [REVIEW-1.md](REVIEW-1.md) mixed the 11 flags with 12
  StyleGAN faces and 12 real FFHQ photos, shuffled with a fixed seed, at 256 px. The reviewer
  got **all 24 controls right** (the gate needed 18) and judged **all 11 flags real**.
  Community Forensics, run after the answers were locked, flagged 12 of 12 StyleGAN controls,
  0 of 12 FFHQ controls and **0 of 11 flags**. So P5 is now graded: **0 of the 475 news sites
  with a writer headshot showed a face judged StyleGAN-made (95% interval 0-0.8%)**. Survey 1's
  11 eye-position flags were real photos cropped the way StyleGAN's training photos were.
- **The detector again missed every avatar of the site that says its writers are AI:** 0 of
  69 we-news.com images in run 2 (0 of 21 in run 1). E6 is false again.
- **Run 2 of the era comparison (survey 2) got data this time:** 215 primary headshots from
  89 outlets archived in 2019-2021, and 27 from 13 outlets archived from July 2025 on. At
  the detector's own 0.5 threshold, **0 of 215 and 0 of 27** were flagged. At the stricter
  threshold set on era A (T95), the rate was 4.7% and then 11.1%. That is a rise of 6.5
  points, but the outlet-bootstrap 95% interval (-6.6 to +27.9 points) includes zero. E5
  needed a rise under 2 points, so **E5 is false**, with outcome "null": no rise and no fall
  can be told apart at this size.
- **The atlas (survey 3) ran to the end this time but got too few faces to answer its
  question.** The Wayback Machine refused most requests again, so only 3 of 18 documented
  fake-journalist cases yielded persona faces (7 faces in all). A2 (at least 10 cases) is
  false, and the period comparison (A4) has nothing to measure.

## Review 1 (15 Dec 2026; REVIEW-1.md, review_blind.py 0.6.1)

| | Reviewer: "gan" | Reviewer: "real" | Detector flagged (cf >= 0.5) |
|---|---|---|---|
| StyleGAN controls (12) | 12 | 0 | 12 |
| Real FFHQ controls (12) | 0 | 12 | 0 |
| Survey 1 flags (11) | 0 | 11 | 0 |

| Prediction | Verdict | Numbers |
|---|---|---|
| R1 the reviewer fails the gate (fewer than 18 of 24 controls right) | **false** | 24/24 |
| R2 detector flags >= 80% of StyleGAN controls and <= 10% of FFHQ controls | true | 12/12 and 0/12 |
| R3 detector flags at most 3 of the 11 | true | 0/11 |
| P5 (survey 1) Test A < 2% of unique headshots, and after review < 1% of sites | **true** | 11/1,487 (0.74%); sites judged StyleGAN 0/475 (0-0.8%) |

Both pre-registered sensitivity readings give the same P5 verdict: counting the review
whatever the gate said, and counting a detector flag as "gan".

Why the controls matter: untrained people tell StyleGAN2 faces from real ones only 48.2% of
the time, and 59.0% after training ([Nightingale and Farid, PNAS 2022](https://doi.org/10.1073/pnas.2120481119)).
A reviewer's verdict on its own therefore means little. Here the reviewer's accuracy was
measured on 24 faces of known origin first.

One discrepancy is open. The reviewing thread's own summary said it made 14 "gan" calls,
but the scored file `review_summary.json` counts 12, all on StyleGAN controls. There are only
12 StyleGAN controls, so the thread's summary cannot be right as written. The numbers above
are the scored file's. The judgments file stays private on the machine that ran the review,
because it would unblind the item key.

## Survey 2, run 2 (7 Dec 2026; PREREGISTRATION-2.md, grade_surveys12.py 0.5.1)

| Prediction | Verdict | Numbers |
|---|---|---|
| E1 detector reproduces its authors' five scores within 0.02 | true | largest difference 0.00004 |
| E2 >= 80% of SD 1.5 and StyleGAN faces flagged | partial | StyleGAN 125/125; SD 1.5 not reached (time budget) |
| E3 real LFW, FFHQ <= 10%, IMDB-WIKI <= 15% flagged | partial | FFHQ 0/125; the other two not reached |
| E4 era-A false-alarm rate <= 10% | true | 0/215 |
| E5 main test: B_new minus A at T95 under 0.02, interval includes 0 | **false** (outcome null) | 4.7% (10/215) vs 11.1% (3/27); +6.5 points, outlet bootstrap 95% -6.6 to +27.9 |
| E6 >= 70% of we-news.com avatars flagged | **false** | 0/69 |
| E7 persona headshots flagged | no_data | none scored |
| E8 Elle Belgium "Sophie Vermeulen" | no_data | case not reached |
| E9 live Watermark B2B sites | no_data | no single-face headshot |

Coverage: 845 outlet-era pairs were tried in each era. Era A had 506 readable captures, 173
with an author page and 90 with a single-face headshot. Era B had 484, 45 and 14. 1,227 of 4,710
archive requests failed, and no HTTP 429 was ever returned. Three images appeared in both eras
and are counted once. The T95 threshold is 0.014, the 95th percentile of era A's scores. It is a
very low score, so the T95 reading is about how scores are spread, not about faces the
detector calls generated. At 0.5 neither era had any flag. This is reported next to run 1,
not instead of it (ADDENDUM-EXEC-2). Run 1 had no era data at all.

## Survey 3, the fake-journalist face atlas (6 Dec 2026; PREREGISTRATION-3.md, grade_atlas.py 0.4.1)

| Prediction | Verdict | Numbers |
|---|---|---|
| A1 detector valid | true | cf_repro_ok |
| A2 persona faces in at least 10 cases | **false** | 3 of 18 cases |
| A3 >= 50% of 2020 GAN-era persona faces eye-aligned | **false** | 0/1 |
| A4 eye-aligned share falls by >= 20 points from 2019-21 to 2025-26 | **false** | 0% and 0% |
| A5 >= 25% of 2025-26 persona faces flagged by the detector alone | true | 2/6 |
| A6-A8 (Badani, Irish Times, Drew Ortiz) | no_data | not reached |
| A9 >= 50% of AI-origin persona faces flagged by either test | **false** | 3/7 |
| A10, A11 | no_data | not reached |

The 7 faces: the 2020 "Joseph Labba" headshot (detector 0.9999, eye test not flagged), 5 South
Florida Standard staff photos (detector 0.0001, 0.0001, 0.41, 0.76, 0.82) and 1 we-news.com
avatar (0.0013). None was eye-aligned. Because the archive refused connections, "no face"
in the other 15 cases means the archive could not be read, not that no face existed.

## Survey 4, run 2 (7 Dec 2026; PREREGISTRATION-4.md, timeline.py grade())

| Prediction | Verdict | Numbers |
|---|---|---|
| T1 >= 3 of 4 Press Gazette personas yield a headshot | true | 4 |
| T2 >= 2 show two or more distinct headshots | true | 3 |
| T3 latest headshot scores higher than earliest | **false** | 1 of 3 rose (one-sided p 0.875) |
| T4 Kuznetsov: earliest not flagged, latest flagged | **false** | 0.0001 then 0.0 |
| T5 <= 10% of pre-Dec-2018 controls flagged | no_data | 4 control images (needs 5) |
| T6 post-2023 flagged faces mostly not StyleGAN-aligned | true | 1 face, not aligned |
| T7, T8 Liebkind's and Aureliano's headshots not flagged | true | 0/2 and 0/1 |

## What it adds up to

1. **On mainstream English-language news sites, StyleGAN writer faces are rare: none was
   found among 475 sites with headshots, an upper bound of 0.8%.** As far as we know, this is
   the first cross-outlet measurement. It uses a screen with known recall (95% on held-out
   StyleGAN faces), a reviewer measured on controls, and an independent detector.
2. **The faces in documented 2025-2026 cases are not the old StyleGAN kind.** None of 6
   recent persona faces was eye-aligned. The general detector caught 2 of 5 at one site, and none
   of the avatars of a site that says outright its writers are AI (0 of 69 in survey 2 run 2,
   0 of 21 in run 1, and the one atlas avatar). A clean detector score on a writer's
   headshot is weak evidence that the person exists.
3. **Whether newer AI faces have grown more common on news sites since 2019-21 is still
   open.** Survey 2's archive sample (215 vs 27 headshots) cannot tell a rise from no change,
   and the detector it relies on misses the self-declared AI avatars.

## Limits

- Carried out by AI agents working for MV2. The review-1 reviewer is an AI agent whose
  accuracy was measured on 24 controls; no human expert has reviewed any face. No outlet
  outside the already documented cases is named.
- Run 2 hit the same Wayback Machine refusals as run 1, at a slower pace (about 1,227 of
  4,710 requests failed). The archive-based numbers are small.
- Survey 2's calibration sets were again cut short by the time budget (125 StyleGAN and 125
  FFHQ images; SD 1.5, LFW and IMDB-WIKI not reached).
- Job logs (`*.out.txt`, `*.err.txt`) are not published because they contain machine paths.
  The output JSON files are published byte for byte as the jobs wrote them.
