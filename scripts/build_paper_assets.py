"""Build every number, table and figure of paper/main.tex from the verified runs.

Inputs: results/verified/{panecho-v1,fm-v1}.json (shard hashes are checked before use), the raw shards in
results/runs/, data/FileList.csv. Outputs: paper/tables/numbers.tex (macros), paper/tables/*.tex,
paper/figures/size-slopes.pdf. Everything is on VAL+TEST (the evaluation set) unless a macro says Train.
The preregistered confirmatory numbers are recomputed with the frozen seed and checked against the stored
confirmatory output. Estimators are in scripts/paper_stats.py. Usage: python scripts/build_paper_assets.py
"""

import csv
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_fm import load as load_fm, probe_preds  # noqa: E402
from analyse_panecho import ROOT, boot_diff, cells, size_slope  # noqa: E402
from paper_stats import boot_excess, excess, paired_excess_diff, simulate_noise  # noqa: E402

TAB, FIG = ROOT / "paper/tables", ROOT / "paper/figures"
CENTRAL = (0.07, 0.11, 0.4)           # per-reading EDV, ESV relative noise SD and their error correlation
SIGMAS = ((0.05, 0.08), (0.07, 0.11), (0.09, 0.14))
RHOS = (0.2, 0.4, 0.6)
EF_NOISE_RANGE = (3.5, 6.0)           # plausible per-label EF noise SD (plans/reports/261211-0720-...)
macros = {}


def mac(name, value, fmt="{:.2f}"):
    """Register a LaTeX macro; minus signs are typeset as math minus."""
    assert re.fullmatch(r"[A-Za-z]+", name), name
    macros[name] = (value if isinstance(value, str) else fmt.format(value)).replace("-", "$-$")


def ci(t, f="{:+.2f}"):
    return (f"{f.format(t[0])} [{f.format(t[1])}, {f.format(t[2])}]").replace("-", "$-$")


def check_verified(run):
    rec = json.loads((ROOT / f"results/verified/{run}.json").read_text())
    lines = "".join(f"{hashlib.sha256(open(ROOT / s['file'], 'rb').read()).hexdigest()}  {s['file']}\n"
                    for s in rec["shards"])
    assert hashlib.sha256(lines.encode()).hexdigest() == rec["outputs_sha256"], f"{run} outputs changed"


def load_panecho():
    fn, P, E = [], [], []
    for f in sorted(glob.glob(str(ROOT / "results/runs/panecho-v1/shard-*.npz"))):
        z = np.load(f)
        fn += list(z["fnames"]); P.append(z["preds"].mean(2)); E.append(z["embs"].astype(np.float32))
    return np.array(fn), np.concatenate(P), np.concatenate(E)


def main():
    for r in ("panecho-v1", "fm-v1"):
        check_verified(r)
    lab = {r["FileName"]: r for r in csv.DictReader(open(ROOT / "data/FileList.csv"))}
    tr_rows = [r for r in lab.values() if r["Split"].upper() == "TRAIN"]
    knots = np.percentile([float(r["EF"]) for r in tr_rows], [5, 35, 65, 95])
    fn_p, P_p, E_p = load_panecho()
    fn_f, P_f, E_f, meta = load_fm(str(ROOT / "results/runs/fm-v1"))
    assert list(fn_p) == list(fn_f), "runs must list videos in the same order"
    ci_ = {c: i for i, c in enumerate(meta["conditions"])}
    col = lambda k: np.array([float(lab[f][k]) for f in fn_p])
    split = np.array([lab[f]["Split"].upper() for f in fn_p])
    ef_all, edv_all, esv_all = col("EF"), col("EDV"), col("ESV")
    tr, ev = split == "TRAIN", split != "TRAIN"
    ef, edv, esv = ef_all[ev], edv_all[ev], esv_all[ev]
    C = cells(edv, ef, 106.0, 150.0)
    mac("NVideos", len(fn_p), "{:,}"); mac("NTrain", int(tr.sum()), "{:,}"); mac("NEval", int(ev.sum()), "{:,}")
    mac("NCells", int(sum(v.sum() for v in C.values())), "{:,}")
    for k, nm in (("ND-R", "NDR"), ("D-R", "DR"), ("D-P", "DP"), ("ND-P", "NDP")):
        mac(f"Cell{nm}", int(C[k].sum()), "{:,}")
    const_mae = float(np.abs(ef_all[tr].mean() - ef).mean()); mac("ConstMAE", const_mae)

    # --- preregistered confirmatory analysis, recomputed with the frozen seed ---
    crng = np.random.default_rng(20261210)
    err = P_p[ev][:, ci_["native_orig"], 0] - ef
    c1a = boot_diff(err[C["ND-R"]], err[C["D-R"]], crng); p1a = (boot_diff.last <= 0).mean()
    c1b = boot_diff(err[C["D-P"]], err[C["ND-P"]], crng); p1b = (boot_diff.last >= 0).mean()
    c2 = size_slope(err, edv, ef, knots, crng); p2 = (size_slope.last >= 0).mean()
    txt = next((ROOT / "results/confirmatory").glob("panecho-v1-confirmatory-*.txt")).read_text()
    for t in (c1a, c1b, c2):
        assert f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]" in txt, "confirmatory recomputation differs from stored"
    assert p1a == 0 and p2 == 0
    for nm, t in (("CoA", c1a), ("CoB", c1b), ("CTwo", c2)):
        mac(nm, t[0]); mac(nm + "Lo", t[1]); mac(nm + "Hi", t[2])
    mac("PCoB", float(p1b), "{:.4f}"); mac("PFloorBoot", 1e-4, "{:.4f}"); mac("PFloorSlope", 5e-4, "{:.4f}")
    # Holm over {C1, C2}: C2 has the smaller p, so its adjusted p is 2*p_C2 (< 2 * floor), and C1's is
    # max(2*p_C2, p_C1), where p_C1 is the larger p of its two parts.
    mac("PHolmCOne", max(2 * p2, max(p1a, p1b)), "{:.4f}"); mac("PHolmCTwoBound", 2 * 5e-4, "{:.3f}")

    # --- label-noise term on the evaluation labels ---
    okv = (esv > 0) & (esv < edv)
    nrng = np.random.default_rng(20261211)
    grid = {(s_d, s_s, rho): simulate_noise(edv[okv], esv[okv], knots, s_d, s_s, rho, nrng)
            for s_d, s_s in SIGMAS for rho in RHOS}
    mid = grid[CENTRAL]; N = mid["N"]
    plaus = [k for k, v in grid.items() if EF_NOISE_RANGE[0] <= v["ef_sd"] <= EF_NOISE_RANGE[1]]
    n_lo, n_hi = max(grid[k]["N"] for k in plaus), min(grid[k]["N"] for k in plaus)  # least, most negative
    mac("NoiseSlope", N); mac("NoiseMCSD", mid["N_mc_sd"]); mac("NoiseSD", mid["ef_sd"], "{:.1f}")
    mac("NoiseSlopeLo", n_lo); mac("NoiseSlopeHi", n_hi); mac("NoiseRed", mid["red"], "{:.1f}")
    mac("NoisePres", mid["pres"], "{:.1f}"); mac("NoiseNPlaus", len(plaus), "{:d}"); mac("NoiseNGrid", len(grid), "{:d}")
    rel = lambda k: 1 - grid[k]["ef_sd"] ** 2 / np.var(ef)   # label reliability under noise setting k
    lam = rel(CENTRAL); mac("Reliability", lam)
    k_ext = min(grid, key=lambda k: grid[k]["N"]); mac("NoiseSlopeExtreme", grid[k_ext]["N"])
    mac("NoiseSDExtreme", grid[k_ext]["ef_sd"], "{:.1f}")
    n_ext_neg = 0
    TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    head = "% Generated by scripts/build_paper_assets.py. Do not edit.\n"
    (TAB / "noise.tex").write_text(head + "\n".join(
        f"{k[0]:.2f} & {k[1]:.2f} & {k[2]:.1f} & {v['ef_sd']:.2f} & "
        + f"{v['N']:+.2f} ({v['N_mc_sd']:.2f})".replace("-", "$-$")
        + (" & yes" if k in plaus else " & no") + " \\\\" for k, v in grid.items()) + "\n\\bottomrule\n")

    # --- readouts: (name, predictions on the evaluation set, primary sampling) ---
    rng = np.random.default_rng(0)
    R = [("PanEcho head", P_p[ev][..., 0], "native"), ("EchoPrime retrieval", P_f["echoprime"][ev][..., 0], "cycle")]
    a1, b1 = np.polyfit(P_f["echoclip"][tr][:, 0, 0], ef_all[tr], 1)
    R.append(("EchoCLIP zero-shot (recal.)", a1 * P_f["echoclip"][ev][..., 0] + b1, "native"))
    for m, emb in (("PanEcho", E_p), ("EchoPrime", E_f["echoprime"]), ("EchoCLIP", E_f["echoclip"]),
                   ("EchoFM", E_f["echofm"])):
        R.append((f"{m} probe", probe_preds(emb[tr].astype(np.float64), ef_all[tr], emb[ev].astype(np.float64), False, rng)[0], "native"))
    raw = P_f["echoclip"][ev][:, ci_["native_orig"], 0]
    mac("EchoclipRawMAE", float(np.abs(raw - ef).mean())); mac("EchoclipRawBias", float((raw - ef).mean()), "{:+.1f}")
    mac("EchoclipRawCorr", float(np.corrcoef(raw, ef)[0, 1]))
    mac("EchoprimeNativeMAE", float(np.abs(P_f["echoprime"][ev][:, ci_["native_orig"], 0] - ef).mean()))

    rows, crow, fig = [], [], []
    for name, pred, smp in R:
        key = re.sub(r"[^A-Za-z]", "", name.title())
        p0 = pred[:, ci_[f"{smp}_orig"]]; e0 = p0 - ef
        sl, g, ex = boot_excess(p0, ef, edv, knots, lam, N, rng)
        red = boot_diff(e0[C["ND-R"]], e0[C["D-R"]], rng); pres = boot_diff(e0[C["D-P"]], e0[C["ND-P"]], rng)
        g_raw = g[0] * lam      # unscaled EF coefficient; each setting rescales it by its own reliability
        ex_k = [sl[0] - g_raw / rel(k) * grid[k]["N"] for k in plaus]
        ex_rng = (min(ex_k), max(ex_k))
        ex_ext = sl[0] - g_raw / rel(k_ext) * grid[k_ext]["N"]
        n_ext_neg += ex_ext < 0; mac(key + "ExcessExtreme", ex_ext)
        label = name + (" (cycle)" if smp == "cycle" else "")
        rows.append(f"{label} & {np.abs(e0).mean():.2f} & {ci(red)} & {ci(pres)} & {ci(sl)} & {g[0]:.2f} & "
                    f"{ci(ex)} & " + f"{ex_rng[0]:+.1f} to {ex_rng[1]:+.1f}".replace("-", "$-$") + " \\\\")
        mac(key + "MAE", float(np.abs(e0).mean())); mac(key + "Gain", g[0])
        for nm, t in (("Slope", sl), ("Excess", ex)):
            mac(key + nm, t[0]); mac(key + nm + "Lo", t[1]); mac(key + nm + "Hi", t[2])
        mac(key + "ExcessRangeLo", ex_rng[0], "{:.1f}"); mac(key + "ExcessRangeHi", ex_rng[1], "{:.1f}")
        cells_out = []
        for t in ("reverse", "shuffle", "single"):
            pc = pred[:, ci_[f"{smp}_{t}"]]
            if np.allclose(pc, p0, atol=1e-3):  # frame models see the same frame set in any order
                cells_out.append("order-invariant"); continue
            mae_c = float(np.abs(pc - ef).mean())
            mac(key + t.title() + "MAE", mae_c)
            if mae_c > const_mae:   # worse than predicting the TRAIN mean: not interpreted
                cells_out.append(f"n/a (MAE {mae_c:.2f})"); continue
            d = paired_excess_diff(p0, pc, ef, edv, knots, lam, N, rng)
            mac(key + t.title() + "Diff", float(d[0]), "{:+.2f}"); cells_out.append(ci(d))
        crow.append(f"{label} & " + " & ".join(cells_out) + " \\\\")
        ps = pred[:, ci_[f"{smp}_shuffle"]]
        show = np.abs(ps - ef).mean() <= const_mae and not np.allclose(ps, p0, atol=1e-3)
        fig.append((label, ex, excess(ps, ef, edv, knots, lam, N)[2] if show else None))

    mac("NExtremeNeg", n_ext_neg, "{:d}"); mac("NReadouts", len(R), "{:d}")

    # --- preregistered sampling sensitivity: ordered clips at native, cycle and sparse sampling ---
    srows = []
    for name, pred, _ in R:
        key = re.sub(r"[^A-Za-z]", "", name.title())
        for smp in ("native", "cycle", "sparse"):
            p0 = pred[:, ci_[f"{smp}_orig"]]; e0 = p0 - ef; mae0 = float(np.abs(e0).mean())
            lab_ = f"{name} & {smp}" if smp == "native" else f" & {smp}"
            if mae0 > const_mae:
                srows.append(f"{lab_} & {mae0:.2f} & \\multicolumn{{3}}{{c}}{{n/a (worse than constant)}} \\\\"); continue
            red = boot_diff(e0[C["ND-R"]], e0[C["D-R"]], rng); pres = boot_diff(e0[C["D-P"]], e0[C["ND-P"]], rng)
            ex = boot_excess(p0, ef, edv, knots, lam, N, rng)[2]
            srows.append(f"{lab_} & {mae0:.2f} & {ci(red)} & {ci(pres)} & {ci(ex)} \\\\")
            S = key + smp.title()
            mac(S + "MAE", mae0); mac(S + "Pres", pres[0]); mac(S + "PresLo", pres[1]); mac(S + "PresHi", pres[2])
            mac(S + "Excess", ex[0]); mac(S + "ExcessLo", ex[1]); mac(S + "ExcessHi", ex[2])
        srows[-1] += " \\midrule" if name != R[-1][0] else ""
    trows = []
    for name, pred, smp in R:
        key = re.sub(r"[^A-Za-z]", "", name.title())
        for t in ("orig", "reverse", "shuffle", "single"):
            pc = pred[:, ci_[f"{smp}_{t}"]]; e0 = pc - ef; mae0 = float(np.abs(e0).mean())
            lab_ = f"{name} ({smp}) & {t}" if t == "orig" else f" & {t}"
            if mae0 > const_mae:
                trows.append(f"{lab_} & {mae0:.2f} & \\multicolumn{{3}}{{c}}{{n/a (worse than constant)}} \\\\"); continue
            red = boot_diff(e0[C["ND-R"]], e0[C["D-R"]], rng); pres = boot_diff(e0[C["D-P"]], e0[C["ND-P"]], rng)
            sl = boot_excess(pc, ef, edv, knots, lam, N, rng)[0]
            trows.append(f"{lab_} & {mae0:.2f} & {ci(red)} & {ci(pres)} & {ci(sl)} \\\\")
            if t == "single":
                mac(key + "SingleRed", red[0]); mac(key + "SinglePres", pres[0]); mac(key + "SingleSlope", sl[0])
        trows[-1] += " \\midrule" if name != R[-1][0] else ""
    (TAB / "transforms.tex").write_text(head + "\n".join(trows) + "\n\\bottomrule\n")

    # EchoPrime neighbour-EF spread (shrinkage diagnostic): SD of the 50 retrieved studies' EF, cycle ordered
    nn_sd = P_f["echoprime"][ev][:, ci_["cycle_orig"], 1]
    mac("EchoprimeNnSd", float(nn_sd.mean()), "{:.1f}")
    mac("EchoprimeNnSdRed", float(nn_sd[ef < 40].mean()), "{:.1f}"); mac("EchoprimeNnSdPres", float(nn_sd[ef >= 50].mean()), "{:.1f}")

    # --- other preregistered exploratory analyses (PanEcho, native ordered) ---
    tr_edv = np.array([float(r["EDV"]) for r in tr_rows])
    qnd, qd = np.percentile(tr_edv, [50, 75]); Cq = cells(edv, ef, qnd, qd)
    mac("QuantND", qnd, "{:.0f}"); mac("QuantD", qd, "{:.0f}")
    mac("QuantRed", boot_diff(err[Cq["ND-R"]], err[Cq["D-R"]], rng)[0])
    mac("QuantPres", boot_diff(err[Cq["D-P"]], err[Cq["ND-P"]], rng)[0])
    pv = P_p[ev][:, ci_["native_orig"]]
    gap = np.abs(pv[:, 0] - 100 * (pv[:, 1] - pv[:, 2]) / pv[:, 1])
    dec, cou = C["ND-R"] | C["D-P"], C["D-R"] | C["ND-P"]
    c4 = boot_diff(gap[dec], gap[cou], rng); mac("CFour", c4[0]); mac("CFourLo", c4[1]); mac("CFourHi", c4[2])
    for t in ("reverse", "shuffle"):
        mac("PanechoMeanAbs" + t.title(), float(np.abs(P_p[ev][:, ci_[f"native_{t}"], 0] - pv[:, 0]).mean()))
    edv_tr, ef_tr = edv_all[tr], ef_all[tr]
    order = np.argsort(edv_tr); out = []
    for v in ef_tr[order]:       # non-increasing isotonic fit of EF on EDV on TRAIN (pool-adjacent-violators)
        out.append([v, 1.0])
        while len(out) > 1 and out[-2][0] < out[-1][0]:
            (v2, w2), (v1, w1) = out.pop(), out.pop(); out.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    fit_tr = np.repeat([b[0] for b in out], [int(b[1]) for b in out])
    floor = np.interp(edv, edv_tr[order], fit_tr)   # step fit evaluated at evaluation-set EDV
    for k, nm in (("ND-R", "NDR"), ("D-P", "DP")):
        mac("Floor" + nm, float((floor - ef)[C[k]].mean()), "{:+.1f}")

    (TAB / "sampling.tex").write_text(head + "\n".join(srows) + "\n\\bottomrule\n")
    (TAB / "readouts.tex").write_text(head + "\n".join(rows) + "\n\\bottomrule\n")
    (TAB / "conditions.tex").write_text(head + "\n".join(crow) + "\n\\bottomrule\n")
    (TAB / "numbers.tex").write_text(head + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(3.3, 2.9))
    y = np.arange(len(fig))[::-1]
    for yi, (name, ex, sh) in zip(y, fig):
        ax.errorbar(ex[0], yi, xerr=[[ex[0] - ex[1]], [ex[2] - ex[0]]], fmt="o", color="k", ms=3, lw=1)
        if sh is not None:
            ax.plot(sh, yi, marker="x", color="tab:red", ms=4, ls="none")
    ax.plot([], [], "o", color="k", ms=3, label="ordered frames (95% CI)")
    ax.plot([], [], "x", color="tab:red", label="shuffled frames")
    ax.set_yticks(y, [n for n, _, _ in fig], fontsize=6.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("Excess slope, EF points per EDV doubling", fontsize=7)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.35, -0.22), ncol=2, frameon=False)
    f.tight_layout(); f.savefig(FIG / "size-slopes.pdf")
    print(f"{len(macros)} macros, {len(rows)} readouts written")


if __name__ == "__main__":
    main()
