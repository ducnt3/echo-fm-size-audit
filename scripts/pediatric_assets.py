"""EchoNet-Pediatric replication: size slopes of every readout on children, with nothing fitted on Pediatric.

Amendment recorded in research/decision_log.md before any Pediatric statistic was computed:
  primary size measure  log2 BSA (Mosteller, sqrt(weight kg * height cm / 3600)); BSA is measured apart from the
                        echo, so the label-noise term of the Dynamic analysis does not enter its slope;
  secondary             log2 apparent LV size on the A4C image (area-length volume of the larger of the two released
                        tracings, pixel units); it shares tracing noise with the label, so it is reported raw.
  readouts              PanEcho head, EchoPrime retrieval (cycle sampling), EchoCLIP recalibrated on Dynamic TRAIN,
                        ridge probes fitted on Dynamic TRAIN; EF spline knots from Dynamic TRAIN.
  exclusions            missing or implausible weight/height (height outside 40-210 cm, weight outside 1-200 kg),
                        fixed before outcomes were looked at. A readout whose MAE exceeds the best constant predictor
                        (the Pediatric label mean) is not interpreted.
  resampling            patient-level bootstrap (patient = first file-name field; folds are assigned per patient),
                        B = 2,000, seed 20261210.
Writes paper/tables/pediatric.tex (rows) and paper/tables/pediatric-numbers.tex (macros prefixed Ped).
Usage: python scripts/pediatric_assets.py
"""

import collections
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_fm import load as load_fm, probe_preds  # noqa: E402
from analyse_panecho import ROOT, rcs_basis  # noqa: E402
from build_paper_assets import check_verified, load_panecho  # noqa: E402

NB, SEED = 2000, 20261210
TAB = ROOT / "paper/tables"
macros = {}


def mac(name, value, fmt="{:.2f}"):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    macros["Ped" + name] = (value if isinstance(value, str) else fmt.format(value)).replace("-", "$-$")


def load_runs(pe_run, fm_run):
    """Pediatric PanEcho and adapter outputs, mean over clips, in file-name order."""
    import glob
    fn, P, E = [], [], []
    for f in sorted(glob.glob(str(ROOT / f"results/runs/{pe_run}/shard-*.npz"))):
        z = np.load(f)
        fn += list(z["fnames"]); P.append(z["preds"].mean(2)); E.append(z["embs"].astype(np.float32))
    fn_f, P_f, E_f, meta = load_fm(str(ROOT / f"results/runs/{fm_run}"))
    assert list(fn) == list(fn_f), "runs must list videos in the same order"
    return np.array(fn), np.concatenate(P), np.concatenate(E), P_f, E_f, meta


def apparent_size(path):
    """log2 area-length volume (pixels^3) of the larger traced frame per video; NaN when a tracing is unusable."""
    pts = collections.defaultdict(list)
    for r in csv.DictReader(open(path)):
        try:
            pts[(r["FileName"], r["Frame"])].append((float(r["X"]), float(r["Y"])))
        except ValueError:
            pts[(r["FileName"], r["Frame"])].append(None)
    vols = collections.defaultdict(list)
    for (f, _), P in pts.items():
        if None in P or len(P) < 3:
            vols[f].append(np.nan); continue
        P = np.array(P); x, y = P[:, 0], P[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        length = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)).max()
        vols[f].append(8 * area ** 2 / (3 * np.pi * length))
    return {f: (np.log2(max(v)) if len(v) == 2 and not np.isnan(v).any() else np.nan) for f, v in vols.items()}


def slope(err, size, ef, knots):
    X = np.column_stack([np.ones_like(ef), size, rcs_basis(ef, knots)])
    return np.linalg.lstsq(X, err, rcond=None)[0][1]


def boot(stat, groups, rng):
    """Point estimate and patient-level bootstrap 95% interval of stat(index array)."""
    ids = np.unique(groups); members = {g: np.flatnonzero(groups == g) for g in ids}
    bs = [stat(np.concatenate([members[g] for g in rng.choice(ids, len(ids))])) for _ in range(NB)]
    return stat(np.arange(len(groups))), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def ci(t):
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]".replace("-", "$-$")


def main():
    for r in ("panecho-v1", "fm-v1", "panecho-ped-v1", "fm-ped-v1"):
        check_verified(r)
    # Dynamic TRAIN: everything that is fitted (knots, recalibration, probes)
    dlab = {r["FileName"]: r for r in csv.DictReader(open(ROOT / "data/FileList.csv"))}
    fn_d, _, E_d = load_panecho()
    fn_df, P_df, E_df, _ = load_fm(str(ROOT / "results/runs/fm-v1"))
    tr = np.array([dlab[f]["Split"].upper() == "TRAIN" for f in fn_d])
    ef_tr = np.array([float(dlab[f]["EF"]) for f in fn_d])[tr]
    knots = np.percentile(ef_tr, [5, 35, 65, 95])
    a1, b1 = np.polyfit(P_df["echoclip"][tr][:, 0, 0], ef_tr, 1)

    plab = {r["FileName"]: r for r in csv.DictReader(open(ROOT / "data/pediatric/FileList.csv"))}
    fn, P, E, P_f, E_f, meta = load_runs("panecho-ped-v1", "fm-ped-v1")
    ci_ = {c: i for i, c in enumerate(meta["conditions"])}
    num = lambda k: np.array([float(plab[f][k]) if plab[f][k] not in ("", "nan") else np.nan for f in fn])
    ef, w, h = num("EF"), num("Weight"), num("Height")
    keep = np.isfinite(w) & np.isfinite(h) & (h >= 40) & (h <= 210) & (w >= 1) & (w <= 200)
    app = apparent_size(ROOT / "data/pediatric/VolumeTracings.csv")
    asz = np.array([app.get(f, np.nan) for f in fn])
    patient = np.array([f.split("-")[0] for f in fn])
    mac("NVideos", len(fn), "{:,}"); mac("NPatients", len(np.unique(patient)), "{:,}")
    mac("NExcluded", int((~keep).sum()), "{:d}"); mac("NKept", int(keep.sum()), "{:,}")
    mac("NKeptPatients", len(np.unique(patient[keep])), "{:,}")
    mac("NApparent", int((keep & np.isfinite(asz)).sum()), "{:,}")
    mac("NReduced", int((keep & (ef < 40)).sum()), "{:d}")

    bsa = np.log2(np.sqrt(w * h / 3600))
    k, ef, bsa, asz, grp = keep, ef[keep], bsa[keep], asz[keep], patient[keep]
    mac("EFMean", ef.mean(), "{:.1f}"); mac("AgeMedian", float(np.median(num("Age")[k])), "{:.0f}")
    fa = np.isfinite(asz)
    mac("CorrBsaApparent", float(np.corrcoef(bsa[fa], asz[fa])[0, 1]))
    const_mae = float(np.abs(ef - ef.mean()).mean()); mac("ConstMAE", const_mae)

    rng = np.random.default_rng(SEED)
    R = [("PanEcho head", P[k][..., 0], "native"), ("EchoPrime retrieval", P_f["echoprime"][k][..., 0], "cycle"),
         ("EchoCLIP zero-shot (recal.)", a1 * P_f["echoclip"][k][..., 0] + b1, "native")]
    prng = np.random.default_rng(0)  # one stream in the Dynamic order, so alphas match the Dynamic probes
    for m, emb_d, emb_p in (("PanEcho", E_d, E), ("EchoPrime", E_df["echoprime"], E_f["echoprime"]),
                            ("EchoCLIP", E_df["echoclip"], E_f["echoclip"]), ("EchoFM", E_df["echofm"], E_f["echofm"])):
        pred = probe_preds(emb_d[tr].astype(np.float64), ef_tr, emb_p[k].astype(np.float64), False, prng)[0]
        R.append((f"{m} probe", pred, "native"))

    rows, n_neg = [], 0
    for name, pred, smp in R:
        key = re.sub(r"[^A-Za-z]", "", name.title())
        o, s = pred[:, ci_[f"{smp}_orig"]], pred[:, ci_[f"{smp}_shuffle"]]
        mae = float(np.abs(o - ef).mean()); mac(key + "MAE", mae)
        if mae > const_mae:
            rows.append(f"{name} & {smp} & {mae:.2f} & n/a & n/a & n/a \\\\"); continue
        sb = boot(lambda i: slope(o[i] - ef[i], bsa[i], ef[i], knots), grp, rng)
        sa = boot(lambda i: slope(o[i][fa[i]] - ef[i][fa[i]], asz[i][fa[i]], ef[i][fa[i]], knots), grp, rng)
        order_inv = np.allclose(o, s, atol=1e-3)
        sd = None if order_inv else boot(lambda i: slope(s[i] - ef[i], bsa[i], ef[i], knots)
                                         - slope(o[i] - ef[i], bsa[i], ef[i], knots), grp, rng)
        n_neg += sb[2] < 0
        mac(key + "Bsa", sb[0]); mac(key + "BsaLo", sb[1]); mac(key + "BsaHi", sb[2])
        mac(key + "App", sa[0]); mac(key + "AppLo", sa[1]); mac(key + "AppHi", sa[2])
        if sd is not None:
            mac(key + "Shuf", sd[0]); mac(key + "ShufLo", sd[1]); mac(key + "ShufHi", sd[2])
        rows.append(f"{name} & {smp} & {mae:.2f} & {ci(sb)} & {ci(sa)} & "
                    + ("order-invariant" if sd is None else ci(sd)) + " \\\\")
    mac("NReadouts", len(R), "{:d}"); mac("NBsaNeg", int(n_neg), "{:d}")
    mac("NInterpreted", sum("n/a" not in r for r in rows), "{:d}")

    head = "% Generated by scripts/pediatric_assets.py. Do not edit.\n"
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "pediatric.tex").write_text(head + "\n".join(rows) + "\n\\bottomrule\n")
    (TAB / "pediatric-numbers.tex").write_text(head + "".join(
        f"\\newcommand{{\\{n}}}{{{v}}}\n" for n, v in sorted(macros.items())))
    print(json.dumps(macros, indent=1))


if __name__ == "__main__":
    main()
