"""Size/function-decoupling analysis of PanEcho EF predictions (estimands C1-C5 of the preregistration).

Default and only allowed set before the freeze: the exploratory TRAIN split. The confirmatory set
(VAL+TEST) is refused unless research/preregistration.md says "Status: **FROZEN" and the caller passes
--confirmatory. Usage:
  python scripts/analyse_panecho.py results/runs/panecho-v1 [--cuts absolute|quantile] [--confirmatory]
"""

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B = 10_000


def load(run_dir: str):
    fn, preds, conds = [], [], None
    for f in sorted(glob.glob(f"{run_dir}/shard-*.npz")):
        z = np.load(f)
        conds = json.loads(str(z["meta"]))["conditions"]
        fn += list(z["fnames"])
        preds.append(z["preds"].mean(2))  # (n, cond, head) averaged over clips
    return np.array(fn), np.concatenate(preds), conds


def cells(edv, ef, nd_max, d_min):
    nd, d = edv < nd_max, edv >= d_min
    red, pres = ef < 40, ef >= 50
    return {"ND-R": nd & red, "D-P": d & pres, "ND-P": nd & pres, "D-R": d & red}


def boot_ci(x, rng, stat=np.mean):
    x = np.asarray(x)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    bs = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(B)])
    return (float(stat(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def boot_diff(a, b, rng):
    a, b = np.asarray(a), np.asarray(b)
    bs = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(B)]
    boot_diff.last = np.asarray(bs)
    return (float(a.mean() - b.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def rcs_basis(x, knots):
    """Restricted cubic spline basis (Harrell), linear beyond the outer knots."""
    k = np.asarray(knots, float)
    t = lambda u: np.clip(u, 0, None) ** 3
    d = (k[-1] - k[-2])
    cols = [x]
    for j in range(len(k) - 2):
        cols.append((t(x - k[j]) - t(x - k[-2]) * (k[-1] - k[j]) / d + t(x - k[-1]) * (k[-2] - k[j]) / d)
                    / (k[-1] - k[0]) ** 2)
    return np.column_stack(cols)


def size_slope(err, edv, ef, knots, rng):
    """OLS slope of signed EF error on log2(EDV), adjusted for true EF by a restricted cubic spline.
    Units: EF points per doubling of EDV. 95% CI by video-level bootstrap."""
    X = np.column_stack([np.ones_like(ef), np.log2(edv), rcs_basis(ef, knots)])
    fit = lambda idx: np.linalg.lstsq(X[idx], err[idx], rcond=None)[0][1]
    allidx = np.arange(len(err))
    bs = np.array([fit(rng.integers(0, len(err), len(err))) for _ in range(2000)])
    size_slope.last = bs
    return (float(fit(allidx)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def fmt(t):
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--cuts", default="absolute", choices=["absolute", "quantile"])
    ap.add_argument("--confirmatory", action="store_true")
    a = ap.parse_args()
    if a.confirmatory and "Status: **FROZEN" not in (ROOT / "research/preregistration.md").read_text():
        raise SystemExit("refused: preregistration is not frozen")
    splits = {"VAL", "TEST"} if a.confirmatory else {"TRAIN"}

    lab = {r["FileName"]: r for r in csv.DictReader(open(ROOT / "data/FileList.csv"))}
    fn, P, conds = load(a.run_dir)
    keep = np.array([lab[f]["Split"].upper() in splits for f in fn])
    fn, P = fn[keep], P[keep]
    ef = np.array([float(lab[f]["EF"]) for f in fn])
    edv = np.array([float(lab[f]["EDV"]) for f in fn])
    train_edv = np.array([float(r["EDV"]) for r in lab.values() if r["Split"].upper() == "TRAIN"])
    nd_max, d_min = (106.0, 150.0) if a.cuts == "absolute" else tuple(np.percentile(train_edv, [50, 75]))
    C = cells(edv, ef, nd_max, d_min)
    rng = np.random.default_rng(0)
    ci = {c: i for i, c in enumerate(conds)}

    print(f"set={'confirmatory VAL+TEST' if a.confirmatory else 'exploratory TRAIN'} n={len(fn)} cuts={a.cuts} "
          f"({nd_max:.0f},{d_min:.0f}) cells={ {k: int(v.sum()) for k, v in C.items()} }")
    for cond in conds:
        err = P[:, ci[cond], 0] - ef
        print(f"  {cond:15s} MAE {np.abs(err).mean():5.2f}  bias {err.mean():+5.2f}")

    def report(cond):
        err = P[:, ci[cond], 0] - ef
        print(f"\n[{cond}]")
        for k in C:
            print(f"  {k:5s} n={C[k].sum():4d} signed {fmt(boot_ci(err[C[k]], rng))}  MAE {np.abs(err[C[k]]).mean():.2f}")
        dec = np.abs(np.concatenate([err[C['ND-R']], err[C['D-P']]]))
        cou = np.abs(np.concatenate([err[C['D-R']], err[C['ND-P']]]))
        print(f"  C2 decoupled-minus-coupled MAE {fmt(boot_diff(dec, cou, rng))}")
        ef_vol = 100 * (P[:, ci[cond], 1] - P[:, ci[cond], 2]) / P[:, ci[cond], 1]
        gap = np.abs(P[:, ci[cond], 0] - ef_vol)
        dg = np.concatenate([gap[C["ND-R"]], gap[C["D-P"]]])
        cg = np.concatenate([gap[C["D-R"]], gap[C["ND-P"]]])
        print(f"  C4 |EF_head - EF_volheads| decoupled-minus-coupled {fmt(boot_diff(dg, cg, rng))}"
              f" (overall mean gap {gap.mean():.2f})")
        return err

    e_vid, e_one = report("native_orig"), report("native_single")
    knots = np.percentile(np.array([float(r["EF"]) for r in lab.values() if r["Split"].upper() == "TRAIN"]),
                          [5, 35, 65, 95])
    if a.confirmatory:
        # Preregistered decision rule (research/preregistration.md, frozen 2026-12-10, OSF w25md):
        # C1 (a) reduced: ND-R minus D-R > 0; (b) preserved: D-P minus ND-P < 0; each CI excludes 0 in the
        # stated direction and |estimate| >= 2. C2: adjusted log2(EDV) slope < 0, CI excludes 0, <= -1.5.
        # One-sided bootstrap p-values; C1 uses the larger of its two; Holm at 0.05 over {C1, C2}.
        crng = np.random.default_rng(20261210)
        err = P[:, ci["native_orig"], 0] - ef
        c1a = boot_diff(err[C["ND-R"]], err[C["D-R"]], crng); p1a = float((boot_diff.last <= 0).mean())
        c1b = boot_diff(err[C["D-P"]], err[C["ND-P"]], crng); p1b = float((boot_diff.last >= 0).mean())
        c2 = size_slope(err, edv, ef, knots, crng); p2 = float((size_slope.last >= 0).mean())
        p = {"C1": max(p1a, p1b), "C2": p2}
        order = sorted(p, key=p.get)
        holm = {h: (p[h] <= 0.05 / (len(p) - i)) for i, h in enumerate(order)}
        for i, h in enumerate(order):  # Holm is step-down: stop at the first failure
            if not holm[h]:
                for h2 in order[i:]:
                    holm[h2] = False
                break
        ok1 = holm["C1"] and c1a[1] > 0 and c1b[2] < 0 and c1a[0] >= 2 and c1b[0] <= -2
        ok2 = holm["C2"] and c2[2] < 0 and c2[0] <= -1.5
        print("\n[CONFIRMATORY, native_orig, absolute cuts, VAL+TEST]")
        print(f"  C1a reduced ND-R minus D-R  {fmt(c1a)}  p_one_sided={p1a:.4f}")
        print(f"  C1b preserved D-P minus ND-P {fmt(c1b)}  p_one_sided={p1b:.4f}")
        print(f"  C2  slope per EDV doubling   {fmt(c2)}  p_one_sided={p2:.4f}")
        print(f"  Holm pass: {holm}")
        print(f"  C1 SUPPORTED: {ok1}   C2 SUPPORTED: {ok2}")
    print("\n[within-EF-band size contrasts and adjusted size slope]")
    for cond in ("native_orig", "cycle_orig", "sparse_orig", "native_shuffle", "native_single"):
        err = P[:, ci[cond], 0] - ef
        red = boot_diff(err[C["ND-R"]], err[C["D-R"]], rng)    # reduced EF: non-dilated minus dilated
        pres = boot_diff(err[C["D-P"]], err[C["ND-P"]], rng)   # preserved EF: dilated minus non-dilated
        sl = size_slope(err, edv, ef, knots, rng)
        print(f"  {cond:15s} C1 reduced ND-D {fmt(red)}  preserved D-ND {fmt(pres)}  C2 slope/doubling {fmt(sl)}")
    for k in ("ND-R", "D-P"):
        r = e_vid[C[k]].mean() / e_one[C[k]].mean()
        print(f"  C3 {k}: signed(video)/signed(single) = {r:.2f}")
    for s in ("native", "cycle", "sparse"):
        o = P[:, ci[f"{s}_orig"], 0]
        print(f"  C5 {s}: mean|reverse-orig| {np.abs(P[:, ci[f'{s}_reverse'], 0] - o).mean():.2f}  "
              f"mean|shuffle-orig| {np.abs(P[:, ci[f'{s}_shuffle'], 0] - o).mean():.2f}")

    # size-only floor: non-increasing isotonic fit of EF on EDV (pool-adjacent-violators), in-sample here
    order = np.argsort(edv)
    blocks = [[ef[i], 1.0] for i in order]
    out = []
    for v, w in blocks:
        out.append([v, w])
        while len(out) > 1 and out[-2][0] < out[-1][0]:  # enforce non-increasing EF with EDV
            v2, w2 = out.pop()
            v1, w1 = out.pop()
            out.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    fit = np.repeat([b[0] for b in out], [int(b[1]) for b in out])
    floor = np.empty_like(ef)
    floor[order] = fit
    ferr = floor - ef
    print("\n[size-only floor, isotonic EF~EDV]")
    for k in C:
        print(f"  {k:5s} signed {ferr[C[k]].mean():+.2f}  MAE {np.abs(ferr[C[k]]).mean():.2f}")


if __name__ == "__main__":
    main()
