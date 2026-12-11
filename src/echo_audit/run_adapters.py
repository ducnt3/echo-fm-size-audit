"""Run one or more adapter models (src/echo_audit/adapters) on EchoNet-Dynamic under the 12 temporal
conditions; each video is read and decoded once and fed to every model. One shard per call, resumable.

Output per shard: shard-XXX-of-NNN.npz with fnames and, per model M, M__preds (n, 12, k, len(HEADS))
and M__embs (n, 12, EMB_DIM float16, mean over clips), plus a meta JSON. Usage:
  python -m echo_audit.run_adapters --models echoprime,echoclip,echofm --filelist data/FileList.csv \
      --out results/runs/fm-v1 --shard 0 --n-shards 40 [--limit 5] [--device cpu]
The SAS URL comes from $ECHONET_SAS_URL or --sas-file; it is never printed.
"""

import argparse
import csv
import importlib
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from echo_audit.clip_conditions import CONDITIONS, plan
from echo_audit.video_source import VideoSource, fps_of


def read_raw(avi: bytes) -> np.ndarray:
    """Decode an AVI to uint8 BGR frames (T, H, W, 3), exactly as cv2 reads them."""
    with tempfile.NamedTemporaryFile(suffix=".avi") as f:
        f.write(avi)
        f.flush()
        cap = cv2.VideoCapture(f.name)
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
    return np.stack(frames)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="comma-separated adapter names")
    ap.add_argument("--filelist", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-clips", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sas-file", default="")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"shard-{args.shard:03d}-of-{args.n_shards:03d}.npz"
    if target.exists():
        print(f"skip {target.name}: exists")
        return

    sas = os.environ.get("ECHONET_SAS_URL") or Path(args.sas_file).read_text().strip()
    src = VideoSource(sas)
    with open(args.filelist) as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["FileName"])[args.shard :: args.n_shards]
    if args.limit:
        rows = rows[: args.limit]

    torch.manual_seed(args.seed)
    amp = args.device.startswith("cuda")
    mods = {m: importlib.import_module(f"echo_audit.adapters.{m}_adapter") for m in args.models.split(",")}
    models = {m: mod.load(args.device) for m, mod in mods.items()}
    n, c, k = len(rows), len(CONDITIONS), args.n_clips
    preds = {m: np.full((n, c, k, len(mod.HEADS)), np.nan, np.float32) for m, mod in mods.items()}
    embs = {m: np.zeros((n, c, mod.EMB_DIM), np.float16) for m, mod in mods.items()}
    secs = {m: 0.0 for m in mods}
    t0 = time.time()
    for i, r in enumerate(rows):
        avi = src.read(r["FileName"])
        raw = read_raw(avi)
        idx_plan = plan(r["FileName"], len(raw), float(r.get("FPS") or fps_of(avi)), k, args.seed)
        order = [(ci, kk, idx) for ci, cond in enumerate(CONDITIONS) for kk, idx in enumerate(idx_plan[cond])]
        for m, mod in mods.items():
            t1 = time.time()
            frames = mod.prepare(raw)
            clips = np.stack([frames[idx] for _, _, idx in order])
            with torch.no_grad():
                e, p = mod.forward(models[m], clips, args.device, amp)
            for j, (ci, kk, _) in enumerate(order):
                preds[m][i, ci, kk] = p[j]
            for ci in range(c):
                sel = [j for j, o in enumerate(order) if o[0] == ci]
                embs[m][i, ci] = e[sel].mean(0).astype(np.float16)
            secs[m] += time.time() - t1
        if i % 50 == 0:
            print(f"shard {args.shard}: {i + 1}/{n} videos, {time.time() - t0:.0f}s", flush=True)

    meta = {
        "models": {m: {"ref": mod.REF, "heads": mod.HEADS, "emb_dim": mod.EMB_DIM, "seconds": round(secs[m], 1)}
                   for m, mod in mods.items()},
        "conditions": CONDITIONS, "n_clips": k, "seed": args.seed, "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__, "python": platform.python_version(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    arrays = {f"{m}__preds": preds[m] for m in mods} | {f"{m}__embs": embs[m] for m in mods}
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, fnames=np.array([r["FileName"] for r in rows]), meta=json.dumps(meta), **arrays)
    tmp.rename(target)
    print(f"wrote {target.name}: {n} videos in {meta['elapsed_s']}s")


if __name__ == "__main__":
    main()
