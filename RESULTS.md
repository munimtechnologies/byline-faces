# Results, run 1 (2026-11-30): surveys 1, 2 and 4

Written 2026-12-03 by AI agents working for MV2 of Munim, Inc. No human expert has checked
these results yet. Licence: CC BY 4.0. Files: [`results/run1-2026-11-30/`](results/run1-2026-11-30/).

## Short version

- **Survey 1, the StyleGAN eye test across news outlets, ran in full and is the main result.**
  On 1,074 English-language news sites from Wikidata whose home pages could be read, 475
  (44%) showed at least one writer headshot with exactly one face. Among 1,487 unique
  headshots, **11 (0.74%, 95% interval 0.41-1.32%) had their eyes at the fixed position that
  StyleGAN-family generators produce**. Pre-registered prediction P5 (fewer than 2%) holds.
  The test finds 95% of StyleGAN faces, so StyleGAN-made faces make up at most about 1.4% of
  writer headshots on these sites. The test also flags 91% of real photos cropped the FFHQ
  way, so the 11 are leads for a person to review, not findings.
- **Both detectors missed every avatar of a site that labels its writers AI.** we-news.com's
  staff page calls its writers AI editorial agents. The eye tests flagged 0 of its 60 staff
  avatars (P3, predicted). Community Forensics (Park and Owens, CVPR 2025), the open
  general-purpose detector, flagged 0 of 21 at its 0.5 threshold. We had predicted at least
  70% (E6), so E6 is false.
- **Surveys 2 and 4 got little data, because the Wayback Machine refused connections.** From
  about 02:33 UTC on 30 November, requests from the machine running the jobs began to fail.
  From 03:44 UTC almost every one ended in "Connection refused", and no HTTP 429 was ever
  returned. Survey 2 lost 3,039 of its
  3,103 archive requests and has no era data at all, so its main test (E5) has no data.
  Survey 4 lost 97 of 222.
- **Survey 3 (the atlas) crashed** (exit 132, no traceback) about two minutes after the
  detector's weights were downloaded. It produced no output. The same detector then ran
  without error in surveys 4 and 2 on the same machine.

Every prediction is graded below exactly as the published graders say. The failures are
graded too, not dropped. [ADDENDUM-EXEC-2.md](ADDENDUM-EXEC-2.md), written before any re-run,
fixes how survey 3 and slower-paced second runs of surveys 2 and 4 will be done.

## How this run was done

The four jobs waited 12 days in MV2's shared compute queue. Under
[ADDENDUM-EXEC-1.md](ADDENDUM-EXEC-1.md) (published 29 Nov, before any data) they ran
unchanged, one at a time, on a second Linux machine of MV2's: Python 3.12.16, torch
2.5.1+cpu, opencv 4.10.0, timm 1.0.11, numpy 2.5.5. The runner recorded the SHA-256 of every
job file before the first job started:

| Job | Start (UTC) | Main step exit | Minutes |
|---|---|---|---|
| byline-faces-atlas1-v2 (survey 3) | 30 Nov 02:18 | 132 (crash) | 2 |
| byline-faces-timeline1-v1 (survey 4) | 02:21 | 0 | 23 |
| byline-faces-eras1-v1 (survey 2) | 02:44 | 0 | 95 |
| byline-faces-survey1-v2 (survey 1) | 04:19 | 0 | 156 |

Survey 1 reads live sites (honouring robots.txt), so the Wayback refusals did not touch its
population. They did touch its documented-cases group, which is read from the archive.

## Survey 1 grades (PREREGISTRATION.md, grader grade_surveys12.py 0.5.1)

| Prediction | Verdict | Numbers |
|---|---|---|
| P1 Test A finds >= 90% of held-out StyleGAN faces | true | 143/150 = 95.3% |
| P1b Test A flags >= 80% of real FFHQ photos | true | 267/293 = 91.1% |
| P2 on LFW, Test A <= 10% and Test B <= 15% | **false** | Test A 3/836 = 0.36%; Test B 180/836 = 21.5% |
| P3 we-news.com avatars: < 50% flagged by either test | true | 0/60 |
| P4 >= 25% of reachable sites show a single-face headshot | true | 475/1,074 = 44.2% (41.3-47.2%) |
| P5 Test A < 2% of unique headshots; after review < 1% of sites | pending_review | Test A 11/1,487 = 0.74% (0.41-1.32%); review not done |
| P6 >= 1 headshot recovered from a named persona's archived page | **false** | 0; all four documented cases hit "Connection refused" |
| P7 persona headshots: < 50% flagged | no_data | 0 headshots |
| P8 SI/AdVon persona headshot flagged | no_data | 0 headshots |

What the grades mean:

- **Test A is a screen, not a detector.** It catches 95% of StyleGAN faces and also 91% of
  real FFHQ photos, because FFHQ photos are cropped with the recipe StyleGAN learned (P1b, as
  pre-registered). So the 0.74% is an **upper bound**: no more than about 1 in 135 unique
  writer headshots on these sites has a StyleGAN-aligned face, and some or all of the 11 may be
  real photos cropped that way. On LFW photos Test A flagged 0.36%, which would predict about
  5 false alarms among 1,487 headshots. LFW is a different kind of image, though, so the gap
  between 5 and 11 is not evidence of anything until a person has looked at the 11.
- **Test B failed its pre-registered false-alarm limit (P2).** It flagged 21.5% of LFW photos.
  LFW pictures are face-detector crops, with the face centred and level by construction, and
  that is exactly what Test B measures. On real news headshots Test B flagged only 25 of 1,487
  (1.7%). Test B is not used for any claim here.
- **Coverage.** 2,500 sites were drawn. 1,485 were tried before the 160-minute budget ran
  out; 1,015 were never reached. 1,074 home pages were read; 183 sites gave errors, 161
  refused crawlers in robots.txt and 67 returned other HTTP codes. Headshots came from
  `<img>` tags on author pages (445), headshots on article pages (461), JSON-LD on article
  pages (224) and on author pages (163), and og:image tags (194). Sixteen images appeared on
  3 or more author pages (default avatars) and are counted separately.
- **Documented cases.** One case was partly read before the refusals began: 3 headshots from
  Sports Illustrated's archived /review/author/ pages, 2 of them flagged by Test A. None was
  on a named persona's page, so P6-P8 have nothing to grade.

## Survey 2 grades (PREREGISTRATION-2.md, same grader)

| Prediction | Verdict | Numbers |
|---|---|---|
| E1 the detector reproduces its authors' five scores within 0.02 | true | largest difference 0.00004 |
| E2 >= 80% of SD 1.5 and of StyleGAN faces flagged | partial | StyleGAN 22/22; SD 1.5 not reached |
| E3 real LFW, FFHQ <= 10% and IMDB-WIKI <= 15% flagged | partial | FFHQ 0/23; LFW and IMDB-WIKI not reached |
| E4 era-A false-alarm rate <= 10% | no_data | 0 era-A headshots |
| E5 main test: no rise from 2019-21 to since July 2025 | no_data | 0 headshots in either era |
| E6 >= 70% of we-news.com avatars flagged | **false** | 0/21 (95% interval 0-15.5%) |
| E7 >= 50% of persona headshots flagged, >= 1 by the detector alone | **false** | 0/3 |
| E8 Elle Belgium "Sophie Vermeulen" flagged | no_data | case not reached |
| E9 >= 50% of Watermark B2B reporters flagged (live) | no_data | 3 sites read, no single-face headshot found |

- **E1 holds, so the Community Forensics scores are valid.** The model reproduced its
  authors' published scores to within 0.00004.
- **E6 is the clearest result of survey 2.** The site itself says its writers are AI, yet
  the detector flagged none of its 21 avatars and neither eye test flagged any. Our runs do
  not show how those avatars were made. A detector trained on thousands of generators missing
  every one of them fits an independent benchmark of open detectors. It found that recent
  generators such as Flux Dev, Firefly v4 and Midjourney v7 "defeat most detectors", with only
  18-30% average accuracy ([Ren et al., arXiv:2602.07814](https://arxiv.org/abs/2602.07814)). For newsrooms
  this means a clean scan of a writer's headshot is weak evidence that the face is real.
- **Documented cases read before the refusals (counts only, not graded):** 16 headshots from
  14 archived Sports Illustrated /review/author/ pages: eye tests flagged 13, Community
  Forensics 6, both 6. Not every author on those pages was invented, so this is not a recall
  measurement. South Florida Standard: 5 headshots, Community Forensics flagged 2 and the eye
  tests none; the one headshot on a named persona's page was not flagged.

## Survey 4 grades (PREREGISTRATION-4.md, grader `grade()` in timeline.py)

| Prediction | Verdict | Numbers |
|---|---|---|
| T1 >= 3 of the 4 Press Gazette personas yield a headshot | true | 3 |
| T2 >= 2 of the 4 show two or more distinct headshots | false | 1 |
| T3 latest headshot scores higher than earliest | no_data | 1 persona (needs 3) |
| T4 Kuznetsov: earliest not flagged, latest flagged | no_data | 1 distinct headshot |
| T5 <= 10% of pre-Dec-2018 control images flagged | no_data | 2 control images (needs 5), 0 flagged |
| T6 post-2023 flagged faces mostly not StyleGAN-aligned | no_data | 0 such headshots |
| T7 Liebkind's headshots not flagged | true | 0 of 2 |
| T8 Aureliano's headshots not flagged | no_data | none found |

- 97 of 222 archive requests failed, from about 02:33 UTC on. For most of the Aureliano,
  Bogus Bylines and Daniel Robson pages, the archive index answered "status 0" (no
  connection). For those personas "no headshot" means the archive could not be read, not that
  no picture existed.
- The one Kuznetsov headshot found is a single picture shown on his Forbes contributor page
  in every archived copy from 30 Oct 2016 to 12 May 2026 (9 copies). It is not flagged
  (score 0.0001), and it was first archived two years before StyleGAN existed. Press
  Gazette's "100% AI" result was about his current profile picture elsewhere, which this
  survey did not reach.
- One Liebkind file was flagged by the eye test (Test A and Test B) and scored 0.0 by
  Community Forensics: a 200-pixel copy, archived in October 2019, of the selfie the same page
  showed in July 2016. Its file name carries an upload time of July 2018. This is a false
  alarm of the eye test on a photo that predates StyleGAN. It is exactly the kind of case
  P1b warns about.

## Limits

- Carried out by AI agents working for MV2. No human expert has reviewed the results, and no
  flagged face has yet been looked at by a person. No outlet outside the already documented
  cases is named, as the pre-registrations require.
- Survey 1 covers 1,074 readable sites from Wikidata's English-language news outlets in seven
  countries, up to 3 author pages each. Sites that block crawlers are missing.
- Test A cannot see diffusion-model faces, and survey 2's detector missed every avatar of the
  one site known to use AI writers. Nothing here measures how common diffusion-made writer
  faces are.
- The calibration sets of survey 2 were cut short by its time budget (22 StyleGAN and 23 FFHQ
  images instead of 200).
- Survey 1's calibration.json is rebuilt from the job's own log line, and negatives.json is
  the negatives block of its summary.json. The private per-site and per-image files stay on
  the machine that ran the jobs.

## Files

- `results/run1-2026-11-30/grades.json`: every grade above. `test_results_run1.py` re-runs
  the published grader on the files below and checks each verdict and count.
- `survey1/summary.json`, `survey1/calibration.json`, `survey1/negatives.json`
- `eras/summary.json`, `eras/eras_summary.json`, `eras/calibration_cf.json`
- `timeline/timeline_summary.json`, `timeline/timeline_grades.json`,
  `timeline/timeline_faces.jsonl`, `timeline/calibration_cf.json`
