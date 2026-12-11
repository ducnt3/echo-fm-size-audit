"""How much adjusted size slope can tracing noise in the labels create on its own?

Treat the TRAIN labels as the truth, add multiplicative tracing noise to EDV and ESV (log-normal, SD sigma,
correlation rho between the two tracings of one video), recompute the labelled EF, and score a perfect
predictor (prediction = true EF) with the same estimand as the audit: OLS of signed error on log2(labelled
EDV) plus a restricted cubic spline of labelled EF. Any slope found is produced by label noise alone.
The implied SD of the EF label noise is printed so each row can be matched to published inter-observer
variability. Usage: python scripts/simulate_label_noise.py
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_panecho import ROOT, rcs_basis  # noqa: E402

REPS = 200


def slope(err, edv, ef, knots):
    X = np.column_stack([np.ones_like(ef), np.log2(edv), rcs_basis(ef, knots)])
    return np.linalg.lstsq(X, err, rcond=None)[0][1]


def main():
    rows = [r for r in csv.DictReader(open(ROOT / "data/FileList.csv")) if r["Split"].upper() == "TRAIN"]
    edv = np.array([float(r["EDV"]) for r in rows])
    esv = np.array([float(r["ESV"]) for r in rows])
    ok = (edv > 0) & (esv > 0) & (esv < edv)
    edv, esv = edv[ok], esv[ok]
    ef = 100 * (1 - esv / edv)
    knots = np.percentile(ef, [5, 35, 65, 95])
    rng = np.random.default_rng(20261211)
    print(f"TRAIN videos n={len(ef)}; perfect predictor scored against noisy labels; {REPS} replicates")
    print(f"{'sigma':>6} {'rho':>5} {'EF label noise SD':>18} {'slope/doubling (mean [2.5, 97.5])':>36}")
    for sigma in (0.05, 0.08, 0.10, 0.15, 0.20):
        for rho in (0.0, 0.5, 0.8):
            cov = sigma ** 2 * np.array([[1, rho], [rho, 1]])
            s, sd = [], []
            for _ in range(REPS):
                e = rng.multivariate_normal([0, 0], cov, len(ef))
                edv_o, esv_o = edv * np.exp(e[:, 0]), esv * np.exp(e[:, 1])
                ef_o = 100 * (1 - esv_o / edv_o)
                sd.append(np.std(ef_o - ef))
                s.append(slope(ef - ef_o, edv_o, ef_o, knots))
            s = np.array(s)
            print(f"{sigma:6.2f} {rho:5.1f} {np.mean(sd):18.2f}   {s.mean():+.2f} [{np.percentile(s, 2.5):+.2f}, "
                  f"{np.percentile(s, 97.5):+.2f}]")

    # Literature-calibrated scenarios (plans/reports/261211-0720-researcher-echo-label-noise.md): per-reading
    # relative noise ~7% EDV and ~11% ESV (Malm 2004), positive EDV/ESV error correlation, plus an optional
    # additive reader offset in mL shared by both volumes (CAMUS reader biases are roughly equal in mL).
    print(f"\nliterature-calibrated: sigma_EDV, sigma_ESV, rho, shared mL offset SD -> EF noise SD, slope")
    for s_d, s_s in ((0.07, 0.11), (0.05, 0.08), (0.09, 0.14)):
        for rho in (0.2, 0.4, 0.6):
            for off in (0.0, 10.0, 15.0):
                cov = np.array([[s_d ** 2, rho * s_d * s_s], [rho * s_d * s_s, s_s ** 2]])
                s, sd = [], []
                for _ in range(REPS // 2):
                    e = rng.multivariate_normal([0, 0], cov, len(ef))
                    o = rng.normal(0, off, len(ef)) if off else 0.0
                    edv_o, esv_o = edv * np.exp(e[:, 0]) + o, esv * np.exp(e[:, 1]) + o
                    good = (esv_o > 0) & (edv_o > esv_o)
                    ef_o = 100 * (1 - esv_o[good] / edv_o[good])
                    sd.append(np.std(ef_o - ef[good]))
                    s.append(slope(ef[good] - ef_o, edv_o[good], ef_o, knots))
                s = np.array(s)
                print(f"  {s_d:.2f} {s_s:.2f} {rho:.1f} {off:4.0f}   SD {np.mean(sd):5.2f}   slope {s.mean():+.2f} "
                      f"[{np.percentile(s, 2.5):+.2f}, {np.percentile(s, 97.5):+.2f}]")


if __name__ == "__main__":
    main()
