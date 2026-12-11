"""Run PanEcho on EchoNet-Dynamic under the temporal controls; one shard per call, resumable.

Output per shard (results dir, one .npz): file names; per condition and clip the EF, LVEDV and LVESV
head outputs; per condition the 768-d video embedding averaged over clips (float16). Preprocessing
follows PanEcho's EchoNet-Dynamic loader: resize each frame to 256x256 (INTER_AREA), center-crop 224,
scale to [0,1], ImageNet normalization. Usage:
  python -m echo_audit.run_panecho --filelist data/FileList.csv --out results/runs/panecho \
      --shard 0 --n-shards 16 [--limit 20] [--device cpu]
The SAS URL comes from $ECHONET_SAS_URL or --sas-file; it is never printed.
"""

import argparse
import csv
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

HEADS = ("EF", "LVEDV", "LVESV")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PANECHO_REF = "CarDS-Yale/PanEcho:836c46ef6bc4eace50b7dc36704ecef2d33affde"  # pinned commit


def decode(avi: bytes) -> np.ndarray:
    """Decode an AVI to preprocessed frames, shape (T, 3, 224, 224), float32."""
    with tempfile.NamedTemporaryFile(suffix=".avi") as f:
        f.write(avi)
        f.flush()
        cap = cv2.VideoCapture(f.name)
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            fr = cv2.resize(fr, (256, 256), interpolation=cv2.INTER_AREA)[16:240, 16:240]
            frames.append(fr)
    x = np.stack(frames).astype(np.float32) / 255.0  # PanEcho feeds cv2's BGR order as-is
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def load_model(device: str):
    model = torch.hub.load(PANECHO_REF, "PanEcho", tasks=list(HEADS), clip_len=16, trust_repo=True)
    return model.eval().to(device)


@torch.no_grad()
def infer(model, frames: np.ndarray, idx_plan: dict, device: str, amp: bool):
    clips, keys = [], []
    for cond in CONDITIONS:
        for k, idx in enumerate(idx_plan[cond]):
            clips.append(frames[idx])  # (16, 3, 224, 224)
            keys.append((cond, k))
    x = torch.from_numpy(np.stack(clips)).permute(0, 2, 1, 3, 4).to(device)  # (N, 3, 16, 224, 224)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        emb = model.encoder(x).float()
        preds = torch.cat([model.get_submodule(h + "_head")(emb).float() for h in HEADS], dim=1)
    return keys, emb.cpu().numpy(), preds.cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filelist", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="first N videos of the shard (pilot)")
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
        rows = sorted(csv.DictReader(f), key=lambda r: r["FileName"])
    rows = rows[args.shard :: args.n_shards]
    if args.limit:
        rows = rows[: args.limit]

    torch.manual_seed(args.seed)
    model = load_model(args.device)
    amp = args.device.startswith("cuda")
    n, c, k = len(rows), len(CONDITIONS), args.n_clips
    preds = np.full((n, c, k, len(HEADS)), np.nan, dtype=np.float32)
    embs = np.zeros((n, c, 768), dtype=np.float16)
    t0 = time.time()
    for i, r in enumerate(rows):
        avi = src.read(r["FileName"])
        frames = decode(avi)
        idx_plan = plan(r["FileName"], len(frames), float(r.get("FPS") or fps_of(avi)), k, args.seed)
        keys, emb, pr = infer(model, frames, idx_plan, args.device, amp)
        for (cond, kk), e, p in zip(keys, emb, pr):
            ci = CONDITIONS.index(cond)
            preds[i, ci, kk] = p
        for ci, cond in enumerate(CONDITIONS):
            sel = [j for j, (cc, _) in enumerate(keys) if cc == cond]
            embs[i, ci] = emb[sel].mean(0).astype(np.float16)
        if i % 50 == 0:
            print(f"shard {args.shard}: {i + 1}/{n} videos, {time.time() - t0:.0f}s", flush=True)

    meta = {
        "model": PANECHO_REF,
        "heads": HEADS,
        "conditions": CONDITIONS,
        "n_clips": k,
        "seed": args.seed,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, fnames=np.array([r["FileName"] for r in rows]), preds=preds, embs=embs,
                        meta=json.dumps(meta))
    tmp.rename(target)
    print(f"wrote {target.name}: {n} videos in {meta['elapsed_s']}s")


if __name__ == "__main__":
    main()
