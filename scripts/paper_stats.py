"""Estimators for the paper: size slope, readout gain, label-noise term and gain-adjusted excess slope.

Signed error e = prediction - labelled EF. With labelled EF = true EF + n (tracing noise) and a readout
pred = a + g * trueEF + (size term) + (other error), the error regressed on X = [1, log2 EDV, spline(label EF)]
gives slope(e) = slope(size term + other error) + g * slope(-n), because least squares is linear in the response
and (g - 1) * label EF is absorbed by the spline. slope(-n) is the noise slope N of a perfect predictor, simulated
here on the evaluation labels. A readout that shrinks towards the mean (g < 1) therefore inherits only g * N.
The gain g is estimated from pred ~ 1 + label EF + log2 EDV and corrected for attenuation by the reliability
lambda = 1 - var(n) / var(label EF). This is a linear approximation; the paper says so.
"""

import numpy as np

from analyse_panecho import rcs_basis

NB = 2000


def design(edv, ef, knots):
    return np.column_stack([np.ones_like(ef), np.log2(edv), rcs_basis(ef, knots)])


def coef1(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0][1]


def simulate_noise(edv, esv, knots, s_d, s_s, rho, rng, reps=100):
    """Noise slope N of a perfect predictor, its Monte Carlo SD, the implied EF noise SD, and the noise-only
    within-band contrasts (reduced ND-D, preserved D-ND) with cells defined on the perturbed labels."""
    ef = 100 * (1 - esv / edv)
    cov = np.array([[s_d ** 2, rho * s_d * s_s], [rho * s_d * s_s, s_s ** 2]])
    sl, sd, red, pres = [], [], [], []
    for _ in range(reps):
        e = rng.multivariate_normal([0, 0], cov, len(ef))
        edv_o, esv_o = edv * np.exp(e[:, 0]), esv * np.exp(e[:, 1])
        ef_o = 100 * (1 - esv_o / edv_o)
        err = ef - ef_o
        sl.append(coef1(design(edv_o, ef_o, knots), err))
        sd.append(np.std(ef_o - ef))
        nd, d, r, p = edv_o < 106, edv_o >= 150, ef_o < 40, ef_o >= 50
        red.append(err[nd & r].mean() - err[d & r].mean())
        pres.append(err[d & p].mean() - err[nd & p].mean())
    return {"N": float(np.mean(sl)), "N_mc_sd": float(np.std(sl)), "ef_sd": float(np.mean(sd)),
            "red": float(np.mean(red)), "pres": float(np.mean(pres))}


def gain(pred, ef, edv, lam):
    Xg = np.column_stack([np.ones_like(ef), ef, np.log2(edv)])
    return coef1(Xg, pred) / lam


def excess(pred, ef, edv, knots, lam, N):
    X = design(edv, ef, knots)
    s = coef1(X, pred - ef)
    return s, gain(pred, ef, edv, lam), s - gain(pred, ef, edv, lam) * N


def boot_excess(pred, ef, edv, knots, lam, N, rng):
    """Point estimates and video-level bootstrap 95% intervals of (slope, gain, excess)."""
    est = excess(pred, ef, edv, knots, lam, N)
    bs = []
    for _ in range(NB):
        i = rng.integers(0, len(ef), len(ef))
        bs.append(excess(pred[i], ef[i], edv[i], knots, lam, N))
    bs = np.array(bs)
    return [(est[k], np.percentile(bs[:, k], 2.5), np.percentile(bs[:, k], 97.5)) for k in range(3)]


def paired_excess_diff(pred_a, pred_b, ef, edv, knots, lam, N, rng):
    """excess(b) - excess(a) on the same videos, paired video-level bootstrap."""
    f = lambda i: excess(pred_b[i], ef[i], edv[i], knots, lam, N)[2] - excess(pred_a[i], ef[i], edv[i], knots, lam, N)[2]
    allidx = np.arange(len(ef))
    bs = [f(rng.integers(0, len(ef), len(ef))) for _ in range(NB)]
    return f(allidx), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
