# Amendment to OSF w25md: EchoNet-Pediatric replication (exploratory)

Status: **FROZEN** 2026-12-11 (owner-approved). Timestamped with OpenTimestamps and submitted to OSF before any
Pediatric error statistic is computed. Any later change is logged as a deviation.

## Basis
- The frozen preregistration (OSF w25md, file SHA-256 `90bd578859e8f33047b11787a6d734dac0bf87f3d2aa73ee6051c68b9f32ee46`)
  lists "EchoNet-Pediatric replication if access is granted" among the exploratory analyses, without a method.
  This amendment fixes the method. It is exploratory and outside the confirmatory C1/C2 test.
- The method was chosen after the EchoNet-Dynamic results were known.
- Owner accepted the EchoNet-Pediatric Research Use Agreement on 2026-12-11.

## What had been looked at before freezing
- File list fields and distributions: EF (mean 60.9, 189 videos with EF < 40), age, sex, weight, height, the
  10-fold split. Ten videos lack weight or height and seven have implausible values (for example height 931 cm).
- File-name structure: 3,284 videos, 1,598 patients (first file-name field), 3,176 studies; folds are per patient.
- Tracings: two traced frames per video, pixel coordinates, 119 rows with empty coordinates. EF recomputed by
  area-length from the A4C tracings correlates 0.86 with the label (labels use the bullet method on A4C and PSAX).
- Five videos were decoded to test the reader (shape, frame rate only).
- Model predictions: PanEcho outputs for all 3,284 videos are stored (`results/runs/panecho-ped-v1`); EchoPrime,
  EchoCLIP and EchoFM outputs are being computed. **No prediction, error, MAE or slope on Pediatric had been
  computed or viewed.**

## Data
- EchoNet-Pediatric, apical four-chamber view, all 3,284 videos (all folds; nothing is fitted on Pediatric).
- Exclusions, fixed now: missing weight or height, height outside 40-210 cm, weight outside 1-200 kg.

## Readouts (identical to the Dynamic analysis; everything fitted on EchoNet-Dynamic TRAIN only)
- PanEcho EF head (native sampling); EchoPrime retrieval (cycle sampling); EchoCLIP zero-shot recalibrated by the
  linear map fitted on Dynamic TRAIN; ridge probes on PanEcho, EchoPrime, EchoCLIP and EchoFM embeddings fitted on
  Dynamic TRAIN (native_orig embeddings, float64; alpha chosen as for Dynamic, one random stream seeded 0 in
  the order PanEcho, EchoPrime, EchoCLIP, EchoFM, so the probes equal the Dynamic probes).
- Predictions are the mean over the four seeded clips, as for Dynamic.
- A readout whose MAE exceeds that of the best constant predictor (the Pediatric label mean) is not interpreted.

## Estimands
- Signed error = prediction - labelled EF.
- **Primary:** size slope on log2 BSA (Mosteller, sqrt(weight kg x height cm / 3600)), from the OLS of signed error on
  [1, log2 BSA, restricted cubic spline of labelled EF with knots at the 5/35/65/95th percentiles of Dynamic TRAIN EF].
  BSA is measured apart from the echo, so the label-noise term of the Dynamic analysis does not enter; no noise or
  gain correction is applied.
- **Secondary:** the same slope on log2 apparent LV size on the A4C image (area-length volume, pixel units, of the
  larger of the two traced frames; videos with an unusable tracing are dropped). It shares tracing noise with the
  label and is reported raw, as supporting evidence only.
- **Frame order:** change in the BSA slope from original to shuffled frames (paired), for order-sensitive readouts.
- No within-band cell contrasts (only 189 reduced-EF videos; no BSA-indexed dilation cut is fixed here).
- 95% patient-level percentile bootstrap intervals (patients resampled with replacement), B = 2,000, seed 20261210.

## Reading of results (fixed now)
- Replication of size reliance on children: BSA slope negative with interval excluding 0 for a readout that is
  interpreted. Reported per readout; no multiplicity correction, no pass/fail claim beyond description.
- Agreement in sign with the Dynamic slopes is described, not tested.

## Code
- `scripts/pediatric_assets.py` at commit `f50a7c9f2ebcb96553d00e9f9052622e2b610b6f`
  (file SHA-256 `11977b2e68ba622b890f1763f72771263e9f2b484848a70f02ac010578a796a7`).
- Runs `panecho-ped-v1` and `fm-ped-v1`, promoted with shard hashes by `scripts/promote_runs.py` before analysis.
