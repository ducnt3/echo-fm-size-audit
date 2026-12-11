# Do echocardiography foundation models read ejection fraction off ventricular size?

Code, preregistration and aggregate results for the paper *Do Echocardiography Foundation Models Read Ejection Fraction off Ventricular Size? A Preregistered Audit* (Duc Nguyen Tien, 2026).

- Preregistration: OSF [osf.io/w25md](https://osf.io/w25md); EchoNet-Pediatric amendment: [osf.io/wurk3](https://osf.io/wurk3). The frozen files and their OpenTimestamps proofs are in `research/timestamps/`.
- Paper source: `paper/` (MELBA template). Every number in the paper is a macro generated into `paper/tables/*.tex`; `paper/claims.json` maps each macro to its source and population.

## What is not here

EchoNet-Dynamic and EchoNet-Pediatric are available from Stanford AIMI under research-use agreements that forbid redistribution. This repository contains no videos, labels, tracings or per-video predictions. Model weights are not redistributed; the adapters download them from their publishers at pinned revisions.

## Reproducing the numbers

1. Obtain both datasets from Stanford AIMI and place `FileList.csv` (Dynamic) in `data/`, and the Pediatric `FileList.csv` and `VolumeTracings.csv` in `data/pediatric/`.
2. Install with `uv sync` (Python version in `.python-version`).
3. Regenerate predictions with `src/echo_audit/run_panecho.py` and `src/echo_audit/run_adapters.py` into `results/runs/<run>/`; check each shard against the SHA-256 hashes in `results/verified/<run>.json`.
4. Run `python scripts/build_paper_assets.py` (EchoNet-Dynamic numbers, figure and tables; also recomputes the preregistered test with its frozen seed and checks it against `results/confirmatory/`) and `python scripts/pediatric_assets.py` (EchoNet-Pediatric numbers).
5. Build the paper with `pdflatex main; bibtex main; pdflatex main; pdflatex main` in `paper/`.

The runs used one NVIDIA A100 80 GB (Azure); `scripts/azure_job.sh`, `scripts/job_boot.sh` and `src/echo_audit/azure_job_worker.py` are the job wrappers used.

## Licences

- Code (`src/`, `scripts/`, `tests/`): MIT, see `LICENSE`.
- Paper text, figures and tables (`paper/`, except `melba.cls`, `logo.png` and `orcid.png`, which belong to the MELBA journal template): CC BY 4.0.
- Preregistration and aggregate results (`research/`, `results/`): CC BY-NC 4.0, because they derive from datasets licensed for non-commercial research only.

## Citation

See `CITATION.cff`.
