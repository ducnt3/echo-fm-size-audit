"""Exploratory size/function analysis for EchoPrime, EchoCLIP and EchoFM (not covered by the preregistered
confirmatory tests, which are PanEcho-only).

Two readouts per model:
  * native EF output where the model has one (EchoPrime retrieval EF, EchoCLIP zero-shot EF);
  * a ridge linear probe on the clip-averaged embedding, fitted on TRAIN native_orig only and applied
    unchanged to every condition on the evaluation set (EchoFM has no EF head, so this is its only readout).
Usage:
  python scripts/analyse_fm.py results/runs/fm-v1 [--eval train|valtest] [--cuts absolute|quantile]
With --eval train the probe numbers are 5-fold cross-fitted on TRAIN.
"""

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_panecho import ROOT, boot_diff, cells, fmt, size_slope  # noqa: E402

ALPHAS = 10.0 ** np.arange(-2, 5)
CONDS_SHOWN = ("native_orig", "cycle_orig", "sparse_orig", "native_shuffle", "native_single")


def load(run_dir):
    fn, preds, embs, meta = [], {}, {}, None
    for f in sorted(glob.glob(f"{run_dir}/shard-*.npz")):
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        fn += list(z["fnames"])
        for m in meta["models"]:
            preds.setdefault(m, []).append(np.nanmean(z[f"{m}__preds"], 2) if z[f"{m}__preds"].shape[-1] else None)
            embs.setdefault(m, []).append(z[f"{m}__embs"].astype(np.float32))
    P = {m: np.concatenate(v) for m, v in preds.items() if v[0] is not None}
    E = {m: np.concatenate(v) for m, v in embs.items()}
    return np.array(fn), P, E, meta


def ridge_fit(X, y, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Xn: ((Xn - mu) / sd) @ w + y.mean()


def pick_alpha(X, y, rng, k=5):
    fold = rng.permutation(len(y)) % k
    mse = [np.mean([np.mean((ridge_fit(X[fold != i], y[fold != i], a)(X[fold == i]) - y[fold == i]) ** 2)
                    for i in range(k)]) for a in ALPHAS]
    return float(ALPHAS[int(np.argmin(mse))])


def probe_preds(E_tr, y_tr, E_ev, cross_fit, rng, k=5):
    """Probe trained on native_orig embeddings; returns predictions (n_eval, n_cond)."""
    alpha = pick_alpha(E_tr[:, 0], y_tr, rng)
    if not cross_fit:
        f = ridge_fit(E_tr[:, 0], y_tr, alpha)
        return np.stack([f(E_ev[:, c]) for c in range(E_ev.shape[1])], 1), alpha
    out = np.empty(E_tr.shape[:2])
    fold = rng.permutation(len(y_tr)) % k
    for i in range(k):
        f = ridge_fit(E_tr[fold != i, 0], y_tr[fold != i], alpha)
        out[fold == i] = np.stack([f(E_tr[fold == i, c]) for c in range(E_tr.shape[1])], 1)
    return out, alpha


def summarise(name, pred, ef, edv, C, conds, knots, rng):
    ci = {c: i for i, c in enumerate(conds)}
    print(f"\n[{name}]")
    print("  " + "  ".join(f"{c}:{np.abs(pred[:, i] - ef).mean():.2f}" for c, i in ci.items()) + "  (MAE)")
    for cond in CONDS_SHOWN:
        err = pred[:, ci[cond]] - ef
        red = boot_diff(err[C["ND-R"]], err[C["D-R"]], rng)
        pres = boot_diff(err[C["D-P"]], err[C["ND-P"]], rng)
        sl = size_slope(err, edv, ef, knots, rng)
        print(f"  {cond:15s} MAE {np.abs(err).mean():5.2f} bias {err.mean():+5.2f}  reduced ND-D {fmt(red)}  "
              f"preserved D-ND {fmt(pres)}  slope/doubling {fmt(sl)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--eval", default="train", choices=["train", "valtest"])
    ap.add_argument("--cuts", default="absolute", choices=["absolute", "quantile"])
    a = ap.parse_args()
    lab = {r["FileName"]: r for r in csv.DictReader(open(ROOT / "data/FileList.csv"))}
    fn, P, E, meta = load(a.run_dir)
    conds = meta["conditions"]
    split = np.array([lab[f]["Split"].upper() for f in fn])
    ef_all = np.array([float(lab[f]["EF"]) for f in fn])
    edv_all = np.array([float(lab[f]["EDV"]) for f in fn])
    tr = split == "TRAIN"
    ev = tr if a.eval == "train" else ~tr
    train_rows = [r for r in lab.values() if r["Split"].upper() == "TRAIN"]
    knots = np.percentile([float(r["EF"]) for r in train_rows], [5, 35, 65, 95])
    nd_max, d_min = (106.0, 150.0) if a.cuts == "absolute" else \
        tuple(np.percentile([float(r["EDV"]) for r in train_rows], [50, 75]))
    ef, edv = ef_all[ev], edv_all[ev]
    C = cells(edv, ef, nd_max, d_min)
    rng = np.random.default_rng(0)
    print(f"EXPLORATORY eval={a.eval} n={ev.sum()} (videos loaded {len(fn)}/10030) cuts=({nd_max:.0f},{d_min:.0f}) "
          f"cells={ {k: int(v.sum()) for k, v in C.items()} }")

    for m, pm in P.items():
        summarise(f"{m} native EF output", pm[ev][..., 0], ef, edv, C, conds, knots, rng)
        # linear recalibration (label ~ prediction) fitted on TRAIN native_orig; removes a dataset offset
        a1, b1 = np.polyfit(pm[tr][:, 0, 0], ef_all[tr], 1)
        summarise(f"{m} native EF, linear recalibration fitted on TRAIN (EF = {a1:.3f}*pred {b1:+.2f})",
                  a1 * pm[ev][..., 0] + b1, ef, edv, C, conds, knots, rng)
    if "echoprime" in P:
        sd = P["echoprime"][ev][:, 0, 1]
        print(f"  echoprime EF_nn_sd (neighbour spread, native_orig): mean {np.nanmean(sd):.2f}; "
              + "  ".join(f"{k} {np.nanmean(sd[C[k]]):.2f}" for k in C))
    for m, em in E.items():
        pred, alpha = probe_preds(em[tr], ef_all[tr], em[ev], a.eval == "train", rng)
        summarise(f"{m} linear probe (ridge alpha={alpha:g}, {'5-fold cross-fitted' if a.eval == 'train' else 'fit on TRAIN'})",
                  pred, ef, edv, C, conds, knots, rng)


if __name__ == "__main__":
    main()
