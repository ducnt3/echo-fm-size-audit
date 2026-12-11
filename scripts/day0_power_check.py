"""Day-0 power check: count EchoNet-Dynamic videos whose LV size and function decouple.

Decoupled cells (the primary estimand needs them):
  - non-dilated with reduced EF: EDV below the non-dilated cut and EF < 40
  - dilated with preserved EF:   EDV at or above the dilated cut and EF >= 50
EchoNet-Dynamic has no body-surface area, so EDV cannot be indexed; two cut families are reported:
  - absolute: ASE/EACVI 2015 2D upper limits of normal LVEDV (women 106 mL, men 150 mL);
    non-dilated = EDV < 106 mL, dilated = EDV >= 150 mL (sex is unknown, so the stricter limit on each side)
  - quantile: non-dilated = EDV below the median, dilated = EDV in the top quartile
Kill rule (research/hypotheses.md): the two decoupled cells together hold fewer than 150 videos.
Reads only FileList.csv; writes aggregate counts to stdout (no per-video data leaves data/).
"""

import csv
import sys
from pathlib import Path

KILL_MIN = 150


def load(path: Path) -> list[dict]:
    with path.open() as f:
        rows = [r for r in csv.DictReader(f)]
    return [r for r in rows if r["EF"] and r["EDV"] and float(r["EDV"]) > 0]


def cells(rows: list[dict], non_dilated_max: float, dilated_min: float) -> dict[str, int]:
    out = {"nondilated_EFlt40": 0, "dilated_EFge50": 0, "coupled_nondilated_EFge50": 0, "coupled_dilated_EFlt40": 0}
    for r in rows:
        ef, edv = float(r["EF"]), float(r["EDV"])
        size = "nondilated" if edv < non_dilated_max else "dilated" if edv >= dilated_min else None
        func = "EFlt40" if ef < 40 else "EFge50" if ef >= 50 else None
        if size and func:
            decoupled = (size, func) in {("nondilated", "EFlt40"), ("dilated", "EFge50")}
            out[("" if decoupled else "coupled_") + f"{size}_{func}"] += 1
    return out


def quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def main(filelist: Path) -> None:
    rows = load(filelist)
    edv = [float(r["EDV"]) for r in rows]
    print(f"videos with EF and EDV: {len(rows)}")
    for split in ("ALL", "TRAIN", "VAL", "TEST"):
        sub = rows if split == "ALL" else [r for r in rows if r["Split"].upper() == split]
        for name, lo, hi in (
            ("absolute 106/150 mL", 106.0, 150.0),
            ("quantile p50/p75", quantile(edv, 0.50), quantile(edv, 0.75)),
        ):
            c = cells(sub, lo, hi)
            dec = c["nondilated_EFlt40"] + c["dilated_EFge50"]
            verdict = "" if split != "ALL" else ("  -> PASS" if dec >= KILL_MIN else "  -> KILL")
            print(f"{split:5s} {name:22s} cuts=({lo:.0f},{hi:.0f}) n={len(sub)} {c} decoupled={dec}{verdict}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
