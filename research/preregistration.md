# Preregistration: Do echocardiography foundation models read ejection fraction off left-ventricular size?

Status: **FROZEN** 2026-12-10 (owner-approved v2). Any change after this line is logged under Deviations.

## Basis
- G1 scouts (`plans/reports/261210-1540-…-g1-prior-art.md`, `261210-1556-…-supplements-temporal-ablations.md`): no study stratifies foundation-model EF error by LV size at fixed EF; temporal shuffle/reverse/freeze tests exist for non-foundation models (arXiv 2611.40665) and as one line in CardioBench (arXiv 2510.00520).
- Day-0 power check (`plans/reports/261210-1555-day0-power-check-output.txt`).
- Exploratory analysis of PanEcho on the full official TRAIN split (7,465 videos), `scripts/analyse_panecho.py results/runs/panecho-v1`. Native protocol, absolute cuts:
  - raw decoupled-cell bias is confounded by regression to the mean: both reduced-EF cells are over-predicted (non-dilated +14.1, dilated +7.3), so v1's C1 ("bias beyond ±5 in decoupled cells") was dropped;
  - within the reduced-EF band, non-dilated minus dilated signed error +6.8 [+5.3, +8.4]; within the preserved band, dilated minus non-dilated −3.7 [−5.1, −2.4];
  - signed error on log2(EDV), adjusted for true EF by a restricted cubic spline: −3.0 [−3.3, −2.8] EF points per doubling of EDV;
  - the same contrasts hold under cycle and sparse sampling; the single-frame condition shows almost none (−0.7 and +0.9; slope −1.2), because single-frame predictions collapse toward normal EF.
- Pilot (10 videos, `results/runs/panecho-pilot`): only overall MAE was looked at; some of these videos may belong to VAL/TEST.
- PanEcho predictions for all 10,030 videos, VAL and TEST included, were computed in the same run (`results/runs/panecho-v1`, 40 shards; SHA-256 of the sorted per-shard SHA-256 list `8d624f12ce532d5929d0a8a362c9c66023c5b2c4adbff3dc8ae285888a990277`). No statistic was computed on VAL or TEST rows; the analysis script refuses them until this file says FROZEN. The confirmatory analysis uses these stored predictions unchanged.

## Data
- EchoNet-Dynamic, 10,030 apical-4-chamber videos with EF/EDV/ESV labels (EF = (EDV−ESV)/EDV exactly).
- **Exploratory set:** official TRAIN split (7,465 videos).
- **Confirmatory set:** official VAL + TEST splits (2,565 videos).
- Cells (EchoNet-Dynamic has no body-surface area or sex, so dilation uses absolute EDV): non-dilated EDV < 106 mL, dilated EDV ≥ 150 mL; reduced EF < 40 %, preserved EF ≥ 50 %. Confirmatory cell sizes: non-dilated reduced 103, dilated reduced 128, dilated preserved 59, non-dilated preserved 1,626.

## Design (fixed)
- Model: PanEcho, torch.hub `CarDS-Yale/PanEcho` at commit 836c46ef6bc4eace50b7dc36704ecef2d33affde, heads EF, LVEDV and LVESV, zero-shot.
- Preprocessing as PanEcho's EchoNet-Dynamic loader (resize 256, centre-crop 224, ImageNet normalisation).
- Primary condition: `native_orig` (16 consecutive frames, 4 clips from per-video seeded random starts, predictions averaged). Seed 20261210; per-video seed = SHA-256 of "20261210:<file name>" (`src/echo_audit/clip_conditions.py`).
- Hardware: NVIDIA A100 80GB PCIe (Azure Container Apps), fp16 autocast.
- Signed error = predicted EF − label EF, in EF percentage points.

## Confirmatory hypotheses (PanEcho, `native_orig`, absolute cuts, confirmatory set)
- **C1 (size effect within EF band).** Both parts must hold:
  - (a) reduced EF: mean signed error in non-dilated minus dilated > 0;
  - (b) preserved EF: mean signed error in dilated minus non-dilated < 0.
  Supported if each 95 % CI (10,000 video-level bootstrap resamples, cells resampled independently) excludes 0 in the stated direction and each point estimate is at least 2 EF points in magnitude.
- **C2 (adjusted size slope).** In an OLS regression of signed error on log2(EDV) plus a restricted cubic spline of label EF (knots at the 5th, 35th, 65th and 95th percentiles of TRAIN EF), the log2(EDV) coefficient is < 0, its 95 % CI (2,000 video-level bootstrap resamples) excludes 0, and the point estimate is ≤ −1.5 EF points per doubling.
- Multiplicity: Holm at α = 0.05 over {C1, C2}, using one-sided bootstrap p-values (C1 uses the larger of its two parts' p-values).
- The trivial outcome, reported as such: C1 and C2 both fail, meaning PanEcho's error does not depend on LV size once true EF is held fixed.

## Stopping rule
The confirmatory analysis is a single pass over stored predictions; no re-run, no re-sampling of videos, no change of cuts or knots.

## Exploratory (labelled as such in the paper)
- C1 and C2 under cycle and sparse sampling and under shuffle, reverse and single-frame transforms (does removing motion change size reliance?).
- Quantile cuts (TRAIN EDV median and 75th percentile).
- Internal consistency: |EF head − 100·(LVEDV head − LVESV head)/LVEDV head| in decoupled vs coupled cells (TRAIN difference +0.4 points, too small to be a confirmatory claim).
- Reverse vs shuffle sensitivity.
- Size-only floor (isotonic EF on EDV) for comparison.
- EchoPrime, EchoCLIP and EchoFM (adapters in `src/echo_audit/adapters/`; EchoFM saw EchoNet-Dynamic videos in self-supervised pretraining, so it is reported with that exposure disclosed), including EchoPrime's neighbour-EF spread as a shrinkage diagnostic; cross-fitted probes on frozen embeddings; EchoNet-Pediatric replication if access is granted.

## Known limitations, declared in advance
- Dilation cuts use absolute volumes, not indexed to body size or sex.
- Labels come from a single apical-4-chamber tracing per video. Tracing error in EDV moves the EF label too, so part of an EDV-dependent error at fixed label EF can come from label noise; this is discussed, and checked with ESV-based cells as an exploratory sensitivity analysis.
- PanEcho's heads were trained on another institution's reports (YNHHS); the results describe a retrospective benchmark, not clinical performance.
- The hypotheses were chosen after seeing TRAIN results; the confirmatory set is what makes them tests.

## Deviations

- 2026-12-11 (exploratory part only; confirmatory analysis unaffected). The declared label-noise check "with ESV-based cells" was replaced by a simulation calibrated from published inter-observer variability (`scripts/simulate_label_noise.py`, `plans/reports/261211-0720-researcher-echo-label-noise.md`): ESV comes from the same tracing as EDV and EF, so ESV-based cells share the noise they were meant to check. Owner approved reporting relative size reliance first and absolute slopes with the label-noise range (decision log, 2026-12-11).
