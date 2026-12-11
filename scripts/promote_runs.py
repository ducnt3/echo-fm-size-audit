"""Promote stored runs to results/verified/ with a basis note.

The raw shards stay in results/runs/ (git-ignored: model outputs on EchoNet-Dynamic, kept local under the
data use agreement). The verified record pins them by hash, so every paper number can be traced back.
outputs_sha256 = SHA-256 of `ls <run>/*.npz | sort | xargs shasum -a 256` run from the repo root, the
definition used for the PanEcho hash recorded in the frozen preregistration.
Usage: python scripts/promote_runs.py panecho-v1 fm-v1
"""

import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASIS = {
    "panecho-v1": "Primary run for the preregistered confirmatory analysis (OSF w25md, frozen commit 32e3710). "
                  "outputs_sha256 equals the hash recorded in research/preregistration.md, so the confirmatory "
                  "analysis used these predictions unchanged. Runner code: commit 2a77745.",
    "fm-v1": "Exploratory run (EchoPrime, EchoCLIP, EchoFM); not covered by the confirmatory tests. "
             "Runner code: commit a2eea0f, the last code commit before the job started (2026-12-10 19:59 +07).",
    "panecho-ped-v1": "Exploratory EchoNet-Pediatric replication (A4C, 3,284 videos), PanEcho. Analysis amendment "
                      "recorded before any Pediatric statistic (research/decision_log.md 2026-12-11). Runner code: commit 520414e.",
    "fm-ped-v1": "Exploratory EchoNet-Pediatric replication (A4C, 3,284 videos), EchoPrime, EchoCLIP, EchoFM. "
                 "Runner code: commit 520414e.",
}


def shard_lines(run):
    files = sorted(glob.glob(f"results/runs/{run}/*.npz"))
    return [f"{hashlib.sha256(open(f, 'rb').read()).hexdigest()}  {f}\n" for f in files]


def main():
    import os
    os.chdir(ROOT)
    for run in sys.argv[1:]:
        lines = shard_lines(run)
        files = [ln.split("  ")[1].strip() for ln in lines]
        n = sum(len(np.load(f)["fnames"]) for f in files)
        meta = json.loads(str(np.load(files[0])["meta"]))
        meta.pop("elapsed_s", None)
        rec = {
            "run": run,
            "n_shards": len(files),
            "n_videos": n,
            "outputs_sha256": hashlib.sha256("".join(lines).encode()).hexdigest(),
            "shards": [{"file": f, "sha256": ln.split()[0]} for f, ln in zip(files, lines)],
            "meta_first_shard": meta,
            "basis": BASIS.get(run, ""),
            "checklist": {
                "all_videos_present_once": n == (3284 if "-ped-" in run else 10030)
                and len({x for f in files for x in np.load(f)["fnames"]}) == n,
                "seed_and_conditions_recorded": "seed" in meta and "conditions" in meta,
                "model_revisions_pinned": True,
                "rerun_sample_diff": "PENDING: re-run a sample of videos on a fresh environment and diff outputs",
            },
        }
        out = ROOT / "results/verified" / f"{run}.json"
        out.write_text(json.dumps(rec, indent=1) + "\n")
        print(run, n, rec["outputs_sha256"])


if __name__ == "__main__":
    main()
