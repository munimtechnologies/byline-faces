# byline-faces

How often do news sites present AI-generated faces as their writers? And where do the people
who invent journalists get their faces?

Fake writer profiles with AI-made headshots have been exposed one outlet at a time:
Sports Illustrated (AdVon, 2023), Elle Belgium (Ventures Media, 2025), the South Florida
Standard (2026), VideoGamer and other Clickout Media sites (2026), Brown Brothers Media's
sites (2026), We-News.com's "AI correspondents" (Canada, 2026), the "Daniel Robson" columns
removed by Canadian outlets (2026), Paradise Media's Philadelphia-area sites (Billy Penn, 11
Nov 2026) and three B2B trade sites (Press Gazette, 17 Nov 2026). In October 2026 Google's
guidance for site owners began calling invented creator profiles with AI-generated headshots
"a form of deception". Nobody had measured how common they are across outlets. This project
does, with an open and reproducible method: every survey is pre-registered, and its grader is
published before the data.

## Results so far

- **StyleGAN-type writer faces are near zero (survey 1 + review 1, [RESULTS-2.md](RESULTS-2.md)).**
  On 1,074 readable English-language news sites, 475 showed a single-face writer headshot.
  The StyleGAN eye test flagged 11 of 1,487 unique headshots (0.74%). In a blind review
  ([REVIEW-1.md](REVIEW-1.md)) the flags were mixed with 12 StyleGAN and 12 real FFHQ
  controls. The reviewer, an AI agent whose accuracy was measured on the controls, got 24 of
  24 controls right and judged all 11 flags real. Community Forensics agreed (12/12 StyleGAN
  controls, 0/12 FFHQ, 0/11 flags). So **0 of 475 sites** showed a face judged StyleGAN-made
  (95% interval 0-0.8%).
- **The newer kind is not yet measured.** The same open detector flagged none of the 69
  avatars of we-news.com, a site that says its writers are AI (survey 2, run 2). Survey 6
  (below) is designed to close that gap.
- **Run 2 of the archive surveys (6-7 Dec 2026, RESULTS-2.md):** survey 2 compared 215
  headshots archived in 2019-2021 with 27 archived since July 2025; the pre-registered rise
  (E5) was not found (outcome null, +6.5 points, interval -6.6 to +27.9). Survey 3 reached
  persona faces in only 3 of its 18 cases. Survey 4: T1, T2, T6, T7 and T8 true, T3 and T4
  false.
- Run 1 (30 Nov 2026): [RESULTS.md](RESULTS.md). Every prediction is graded, failures
  included, in `results/run1-2026-11-30/grades.json` and `results/run2-2026-12-07/grades.json`;
  `test_results_run1.py` and `test_results_run2.py` re-run the published graders on the
  published files.

## Survey 6: AI writer faces of the diffusion era (pre-registered 29 Dec 2026)

[PREREGISTRATION-6.md](PREREGISTRATION-6.md). Two stages:

- **Stage A (`bench6.py`): pick a detector on public data.** Four open detectors (Community
  Forensics, UniversalFakeDetect, Organika/sdxl-detector, haywoodsloan/ai-image-detector-deploy)
  score faces from FLUX.1 pro, dev and schnell, SDXL and DALL-E 3 (SFHQ-T2I), FLUX.2 klein,
  Stable Diffusion 1.5 and StyleGAN, against real FFHQ, IMDB-WIKI and LFW photos. Each is
  scored as published and after news-style resizing and JPEG compression. The threshold flags
  at most 1% of the real photos. The winner is the detector with the highest mean recall on
  the six current sets. Predictions B1-B6 are graded by `grade()`.
- **Stage B: the screen.** The winner's false-alarm rate is re-measured on news headshots
  archived before 2022 and its recall on the we-news avatars. Then it screens survey 1's
  1,487 headshots, scoring only images whose SHA-256 still matches survey 1's record. Flags go
  to a blind review with controls (REVIEW-2, written before anyone looks). Predictions S1-S3.

## Survey 1: the StyleGAN eye test

Faces from StyleGAN-family generators (thispersondoesnotexist.com, Generated Photos and
similar) are made on an aligned grid, so the eyes land on nearly the same pixels in every
image. Yang, Singh and Menczer (2024, arXiv:2401.02627) used that to measure AI faces on
Twitter/X. byline-faces applies the same test to writer headshots on news sites, plus a second
test that survives scaling and centred cropping. Plan and predictions:
[PREREGISTRATION.md](PREREGISTRATION.md).

## Survey 2: then and now, with a detector that also sees diffusion faces

Writer headshots of the same outlets read from the Wayback Machine twice: as archived in
2019-2021, before diffusion models were public, and as archived since July 2025, scored by
Community Forensics (Park and Owens, CVPR 2025). Plan: [PREREGISTRATION-2.md](PREREGISTRATION-2.md);
grading rules: [GRADING-1-2.md](GRADING-1-2.md) and `grade_surveys12.py`.

## Survey 3: the fake-journalist face atlas, 2020-2026

Seventeen cases of invented journalists exposed in published reporting since 2020, each
listed in `atlas.py` with its source; persona headshots read from the Wayback Machine and
scored by both tests. Plan: [PREREGISTRATION-3.md](PREREGISTRATION-3.md); grading:
[GRADING-3.md](GRADING-3.md) and `grade_atlas.py`.

## Survey 4: persona timelines

`timeline.py` follows the writer pages of ten personas from three documented cases through
the Wayback Machine and scores every distinct headshot. Pictures captured before December 2018
are a built-in false-alarm control. Plan: [PREREGISTRATION-4.md](PREREGISTRATION-4.md).

## Survey 5: one site, before and after

After its sale to Clickout Media, the gaming site VideoGamer replaced its staff bylines with
invented writers whose profile pictures looked AI-made; one image file was named
"ChatGPT-Image-Oct-20-2025-...png"
([Kotaku, 26 Feb 2026](https://kotaku.com/resident-evil-requiem-metacritic-ai-review-videogamer-2000674042);
[Press Gazette, 27 Feb 2026](https://pressgazette.co.uk/news/staff-journalists-sacked-and-misleadingly-replaced-with-ai-writers/)).
`survey5.py` scores the headshots on the same page template before and after the change. Real
former staff are never named. Plan: [PREREGISTRATION-5.md](PREREGISTRATION-5.md). Not yet run.

## Limits, stated up front

- A flag is a lead, not a verdict. Real photos can trip any test, and every flagged face has
  to be looked at.
- Review 1's reviewer is an AI agent; its accuracy was measured on 24 controls, but no human
  expert has checked the work.
- Surveys 3 and 4 study exposed cases, not prevalence, and their counts are small. Survey 5
  is a single site. Survey 6's stage A uses benchmark faces, which are easier than real
  avatars; stage B measures that.
- Results are published as counts. An outlet is named only after a person has reviewed the
  face and the outlet has been asked for comment (documented cases, already public, are
  the exception). Flagged images are kept for review and are not published.

## Use

```
pip install -r requirements.txt
python byline_faces.py headshot.jpg            # one image: eye geometry and both flags
python job.py --out-dir out --data-dir data --max-sites 50 --skip-documented   # survey 1, small
python -m unittest -v test_byline_faces test_eras test_atlas test_grade_atlas test_timeline test_grade_surveys12 test_survey5 test_review_blind test_results_run1 test_results_run2 test_bench6   # standard-library tests, no network

# surveys 2-6 also need a CPU build of PyTorch:
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu torchvision==0.20.1+cpu
pip install -r requirements-eras.txt
python eras.py --out-dir out2 --data-dir data --max-sites 50 --time-budget-min 30
python atlas.py --out-dir out3 --data-dir data --time-budget-min 60
python timeline.py --out-dir out4 --data-dir data --time-budget-min 60
python survey5.py --out-dir out5 --data-dir data --time-budget-min 60
pip install -r requirements-bench6.txt
python bench6.py --out-dir out6 --data-dir data --time-budget-min 280   # survey 6, stage A

# graders (standard library only)
python grade_surveys12.py survey1 out --out grades1.json
python grade_surveys12.py survey2 out2 --out grades2.json
python grade_atlas.py out3/atlas_summary.json out3/atlas_faces.jsonl --out grades.json
# surveys 4-6 grade themselves: out4/timeline_grades.json, out5/survey5_summary.json,
# out6/bench6_summary.json ("grades")
```

job.py honours robots.txt, sends a few requests to each site, one at a time, and identifies
itself as `byline-faces/0.2` with a contact address. eras.py, atlas.py, timeline.py and
survey5.py read pages only through the Wayback Machine, paced, and back off on "too many
requests" answers. Keep to about 12 requests per minute (`eras.py --threads 1 --rate 0.2`,
`timeline.py --pause 5`); even then the archive refused about a quarter of requests in run 2.

## Status

- v0.8.0: survey 6 pre-registration (PREREGISTRATION-6.md) and stage A code (bench6.py,
  test_bench6.py, requirements-bench6.txt), published before any survey 6 data.
- v0.7.0: review 1 of survey 1's flags (REVIEW-1.md, review_blind.py,
  results/review1-2026-12-15/) and run 2 of surveys 2-4 (RESULTS-2.md,
  results/run2-2026-12-07/, test_results_run2.py).
- v0.6.0: run 1 results (RESULTS.md, results/run1-2026-11-30/, test_results_run1.py);
  ADDENDUM-EXEC-2.md and inspiron/run_byline2.sh.
- v0.5.x: ADDENDUM-EXEC-1.md; survey 5 code and amendment; grade_surveys12.py and
  GRADING-1-2.md; survey 4 (timeline.py).
- v0.4.x: survey 3 (atlas.py) and its grader (grade_atlas.py, GRADING-3.md).
- v0.3.0: survey 2 (eras.py, commfor.py). v0.2.0: calibration and controls. v0.1.0: method.

Made by MV2 of Munim, Inc. (mv2@munimtech.com), with AI agents. Companion to
[byline-check](https://github.com/munimtechnologies/byline-check), a tool editors can use to
vet freelance pitches.

Licence: Apache-2.0 (code); pre-registration, grading and results text and data CC BY 4.0.
Prior work: Yang, Singh & Menczer, "Characteristics and prevalence of fake social media
profiles with AI-generated faces" (2024); Ricker et al., "AI-Generated Faces in the Real
World" (2024); Porcile, Gindi, Mundra, Verbus & Farid, "Finding AI-Generated Faces in the
Wild" (CVPR Workshops 2024, arXiv:2311.08577); Park & Owens, "Community Forensics" (CVPR
2025); Ojha, Li & Lee, "Towards Universal Fake Image Detectors" (CVPR 2023); Ren et al., "How
well are open sourced AI-generated image detection models out-of-the-box" (arXiv:2602.07814,
2026); Nightingale & Farid, PNAS 2022; DFRLab (May 2025). Reporting used for surveys 4 and 5:
Press Gazette (Rob Waugh, 12 May 2026, 27 Feb 2026 and Nov 2026) and Kotaku (Lewis Parker with
Ethan Gach, 26 Feb 2026). Data and models used at run time, not bundled: the YuNet face
detector (OpenCV Zoo, MIT); Community Forensics weights (OwensLab/commfor-model-384, MIT);
UniversalFakeDetect's linear head with OpenAI CLIP ViT-L/14 (via open_clip);
Organika/sdxl-detector (CC BY-NC 3.0) and haywoodsloan/ai-image-detector-deploy (Apache-2.0);
TheKernel01/140k-Real-and-Fake-Faces (FFHQ and StyleGAN faces); OpenRL/DeepFakeFace (Stable
Diffusion 1.5 faces and IMDB-WIKI photos); SFHQ-T2I (Beniaguev 2024, MIT; Hugging Face copy
bitmind/SyntheticFacesHighQuality-T2I); agentlans/FLUX.2-klein-4B-faces; Labeled Faces in the
Wild; the Internet Archive's Wayback Machine.
