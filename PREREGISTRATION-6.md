# Survey 6: AI writer faces of the diffusion era (pre-registration)

Written 29 December 2026, before any survey 6 data. Made with AI agents working for MV2 of
Munim, Inc. Text CC BY 4.0, code Apache-2.0.

## Why

Surveys 1-4 measured StyleGAN-type writer faces. After a blind review with a measured
reviewer (REVIEW-1, RESULTS-2.md), 0 of 475 English-language news sites with writer headshots
showed a StyleGAN-made face (95% interval 0-0.8%). The faces now exposed in published
reporting are mostly newer kinds: text-to-image (diffusion and flow) portraits, for example
VideoGamer's writer picture whose file name read "ChatGPT-Image-Oct-20-2025". Our only
general detector, Community Forensics, missed every one of the 69 avatars of we-news.com, a
site that says its writers are AI (survey 2, run 2). So the rate of AI writer faces of the
current kind across news outlets is still unmeasured, and we do not yet have a detector we
can trust for it.

Survey 6 does this in two stages. Stage A picks a detector on public data with a rule fixed
here. Stage B uses it to screen survey 1's writer headshots. Its rules are fixed here too.

## Prior work (checked 29 Dec 2026)

- Porcile, Gindi, Mundra, Verbus and Farid, "Finding AI-Generated Faces in the Wild" (CVPR
  Workshops 2024, arXiv:2311.08577). A LinkedIn face-only detector reached 84.5% recall on
  engines it had not seen, at 0.5% false positives on real profile photos. The model is not
  public and the paper measures no prevalence.
- Ren et al., "How well are open sourced AI-generated image detection models out-of-the-box"
  (arXiv:2602.07814, 2026): 16 open detectors, no universal winner, and Flux Dev and
  Midjourney v7 fool most of them. They report accuracy, not recall at a fixed low false-alarm
  rate, and they do not test faces specifically.
- Yang, Singh and Menczer 2024 (arXiv:2401.02627) and Ricker et al. 2024 (arXiv:2404.14244)
  measured GAN faces on Twitter/X profiles. Neither looks at news writers or at diffusion faces.
- Face-detector benchmarks on SFHQ-T2I already exist (e.g. github.com/Ezed9/faceProof,
  arXiv:2606.04863). **So stage A is not claimed as new on its own.** It is the instrument
  check that stage B needs.
- New in survey 6: the first cross-outlet rate of diffusion-era AI writer faces on news sites,
  with the detector's recall and false-alarm rate measured before the screen.

## Stage A: which open detector, at a 1% false-alarm rate (bench6.py)

**Candidates (four, all with public weights, run on a CPU):**
1. `commfor`: Community Forensics ViT-S/384 (Park and Owens, CVPR 2025;
   OwensLab/commfor-model-384), the recipe in commfor.py, checked against the authors' scores.
2. `univfd`: UniversalFakeDetect (Ojha, Li and Lee, CVPR 2023): CLIP ViT-L/14 (OpenAI weights
   via open_clip) with the authors' linear head (pretrained_weights/fc_weights.pth). Images are
   resized so the shorter side is 224 (bicubic), centre-cropped to 224 and normalised with CLIP
   statistics. Score = sigmoid of the head.
3. `organika`: Organika/sdxl-detector (Swin, Hugging Face), P(label "artificial").
4. `haywoodsloan`: haywoodsloan/ai-image-detector-deploy (SwinV2, Hugging Face), P("artificial").

**Data (public, fetched at run time, nothing bundled):**
- AI-made, current kind ("modern", six sets): SFHQ-T2I (Beniaguev 2024; the Hugging Face copy
  bitmind/SyntheticFacesHighQuality-T2I), split by file name into FLUX.1 pro, FLUX.1 dev,
  FLUX.1 schnell, SDXL and DALL-E 3; and agentlans/FLUX.2-klein-4B-faces (FLUX.2 klein 4B).
- AI-made, older kinds (reported, not used for selection): Stable Diffusion 1.5 faces
  (OpenRL/DeepFakeFace text2img.zip) and StyleGAN faces (TheKernel01/140k-Real-and-Fake-Faces).
- Real photos: FFHQ (same 140k set), IMDB-WIKI (DeepFakeFace wiki.zip) and Labeled Faces in
  the Wild.
- Up to 100 images per AI set and 300 per real set, chosen deterministically: evenly spread
  over the sorted member names for zip files, evenly spread over the rows for the FLUX.2 file,
  the first rows of each label for the 140k file, every 13th file for LFW. Exact duplicates
  (same SHA-256) are dropped. If ranged reads of the 22.9 GB SFHQ-T2I zip fail, the job uses
  the same rules on its small-sample.zip instead and says so.

**Two conditions.** `clean` scores the file as published. `news` imitates a news-site
headshot: decode, shrink so the shorter side is 256 px (Lanczos; never enlarge), and save as
JPEG quality 80. **`news` is the primary condition.**

**Threshold.** For each detector and condition, pool the real scores (n real images). Let
k = floor(0.01 n) and t = the (k+1)-th highest real score. An image is flagged if its score is
greater than t, so at most 1% of the real images are flagged. Recall of a set = flagged / scored.
AUC (Mann-Whitney, ties count half) is reported against the pooled real scores.

**Selection rule.** A set counts if at least 30 of its images were scored. The winner is the
detector with the highest mean recall over the modern sets that count (news condition). Ties
go to the higher mean AUC over the same sets. If fewer than four modern sets count, there is
no winner ("insufficient") and stage A is re-run with a new version, with these rules
unchanged. The winner is **usable** if its mean modern recall is at least 50%.

**Predictions (graded by `grade()` in bench6.py, news condition, 1% threshold):**
- B1: no candidate reaches a mean modern recall of 90%.
- B2: at least one candidate reaches 50% (a usable winner exists).
- B3: Community Forensics' mean modern recall is below 50%.
- B4: the winner's mean modern recall is lower in `news` than in `clean`.
- B5: no universal winner: the best detector differs between at least two modern sets.
- B6: every candidate's mean recall on the four FLUX sets is lower than its recall on SD 1.5.

A prediction whose inputs are missing is graded `no_data`. Every verdict is published,
including the false ones.

**Integrity.** Before reading any data, bench6.py waits until this file is public on GitHub
(up to 3 hours), records its SHA-256, and records whether the bench6.py on GitHub is
byte-identical to the one running. Scores for every image (set, member name, SHA-256,
condition, detector, score) are published. No image is redistributed.

## Stage B: the screen (rules fixed now; code published before it runs)

Stage B runs on MV2's Linux machine, where survey 1's private records are.

1. **Detector.** The stage A winner, with the stage A preprocessing. If stage A has no usable
   winner, stage B still runs with the winner, and every rate is reported together with that
   recall.
2. **The news-site false-alarm rate.** The era-A headshots of survey 2 run 2 (215 headshots,
   89 outlets, archived 2019-2021, before public text-to-image models) are re-read from the
   Wayback Machine and scored. The screen threshold is the higher of the stage A threshold
   (news condition) and the threshold that flags at most 1% of the era-A headshots under the
   same k rule.
3. **Recall in the wild.** The 69 we-news.com avatars (a site that labels its writers AI
   agents) and the persona faces of surveys 3 and 4 that the reporting says are AI-made are
   scored. Their recall is reported next to stage A's.
4. **Screen.** Each of survey 1's 1,487 unique headshots is fetched again from its recorded
   image URL. It is scored only if its SHA-256 matches survey 1's record. Images that are gone
   or changed are counted, not scored. We report flagged / scored headshots and the number of
   sites with at least one flag, with Wilson 95% intervals, and an upper bound on the true rate
   that is corrected for the measured recall.
5. **Review.** Flags go to a blind review on the REVIEW-1 pattern, written as REVIEW-2.md
   before anyone looks: flags mixed with an equal number of modern AI controls (SFHQ-T2I and
   FLUX.2 faces not used in stage A) and real controls (FFHQ, LFW), with a gate on the
   controls. Outlets are named only after a person has looked and the outlet was asked for
   comment.

**Stage B predictions (graded by the stage B code, which must implement exactly these):**
- S1: fewer than 5% of the scored survey 1 headshots are flagged.
- S2: after review, the share of the 475 headshot sites with a face judged AI-made has a 95%
  upper bound below 2%.
- S3: the winner's recall on the we-news avatars is lower than its mean modern recall in
  stage A (faces in the wild are harder than benchmark faces).

## Limits, stated up front

- Benchmark faces are not news headshots. SFHQ-T2I and FLUX.2 klein portraits are curated
  and often studio-lit. The `news` condition only imitates resizing and compression, so stage
  A recall may be too high for real avatars; S3 tests that.
- 300 real images per set give a noisy 1% threshold (about 9 real images above it).
- The four candidates are not all of the open detectors. They are the ones whose weights
  download without an account and run on a CPU in a sealed job.
- Midjourney, GPT Image and Gemini faces are not in stage A's public data. Stage B's
  in-the-wild avatars are the only check on them.
- The work is carried out with AI agents; no human expert has checked it yet.
