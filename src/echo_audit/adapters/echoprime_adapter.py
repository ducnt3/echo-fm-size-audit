"""EchoPrime (Vukadinovic et al., Nature 2025; github.com/echonet/EchoPrime) adapter.

Model protocol (repo echo_prime/model.py at REF):
  - Video encoder: torchvision MViT-v2-S with a 512-d linear head, input (N, 3, 16, 224, 224).
  - Preprocessing (process_mp4s/process_dicoms): RGB frames, utils.crop_and_scale (crop 10% per
    side, INTER_CUBIC to 224x224), float pixels in 0-255 minus per-channel mean, divided by std.
  - Frame sampling: 16 frames at stride 2 (or fps-matched to 25 fps with PR #23). Here the runner's
    clip_conditions plan picks the 16 frames instead; that is the point of the audit.
  - LVEF: predict_metrics() is retrieval, not a regression head. Per report section it builds a
    view-weighted sum of video embeddings, L2-normalises it, takes the top k=50 candidate studies
    by dot product with the released candidate embeddings (these are NOT unit-norm, |c| ~29-41;
    the repo uses the raw dot product and so do we), and returns np.nanmean of those
    studies' ejection_fraction labels (the "Left Ventricle" section owns ejection_fraction).
Our deviation: one video per "study", so the view weight is a positive scalar that the L2
normalisation removes; the view classifier is therefore skipped and the clip embedding itself is
the query. (For a clip the view classifier calls A5C the LV weight is 0 and the repo's query
would be a zero vector, i.e. arbitrary neighbours; we keep the informative query instead.)
"""

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision

from echo_audit.adapters import cache_dir

NAME = "echoprime"
REF = ("echonet/EchoPrime@890d979c77431c55bad530821a0f302ad986d0cb (PR #23 merge) + release v1.0.0 "
       "assets model_data.zip, candidate_embeddings_p1.pt, candidate_embeddings_p2.pt")
PIP = ["torchvision==0.20.1"]
SETUP = r"""
set -euo pipefail
D="${ECHO_MODEL_CACHE:-$HOME/.cache/echo-fm}/echoprime"; mkdir -p "$D"; cd "$D"
# Python only (no curl/unzip/root needed). GitHub release assets are slow per stream: fetch in parallel.
python - <<'PY'
import os, zipfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
R = "https://github.com/echonet/EchoPrime/releases/download/v1.0.0"
if not os.path.exists("model_data/candidates_data/candidate_embeddings_p2.pt"):
    fs = ("model_data.zip", "candidate_embeddings_p1.pt", "candidate_embeddings_p2.pt")
    list(ThreadPoolExecutor(3).map(lambda f: urllib.request.urlretrieve(f"{R}/{f}", f), fs))
    zipfile.ZipFile("model_data.zip").extractall("."); os.remove("model_data.zip")
    for f in fs[1:]:
        os.replace(f, f"model_data/candidates_data/{f}")
PY
"""
HEADS = ("EF", "EF_nn_sd")  # retrieval EF and the SD of the 50 neighbours' EF (shrinkage diagnostic)
EMB_DIM = 512
TOP_K = 50  # predict_metrics default
MEAN = np.array([29.110628, 28.076836, 29.096405], dtype=np.float32)  # EchoPrime.__init__, 0-255 scale
STD = np.array([47.989223, 46.456997, 47.20083], dtype=np.float32)


class EchoPrimeEF(torch.nn.Module):
    """MViT-v2-S encoder plus the retrieval table used by predict_metrics for LVEF."""

    def __init__(self, encoder, cand_emb: torch.Tensor, cand_ef: torch.Tensor):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("cand_emb", cand_emb)
        self.register_buffer("cand_ef", cand_ef)  # NaN where a candidate study has no EF label


def load(device: str):
    root = cache_dir() / "echoprime" / "model_data"
    if not (root / "candidates_data" / "candidate_embeddings_p2.pt").exists():
        raise FileNotFoundError(f"EchoPrime weights missing under {root}; run this adapter's SETUP")
    enc = torchvision.models.video.mvit_v2_s()
    enc.head[-1] = torch.nn.Linear(enc.head[-1].in_features, 512)
    enc.load_state_dict(torch.load(root / "weights" / "echo_prime_encoder.pt", map_location="cpu",
                                     weights_only=True))
    cdir = root / "candidates_data"
    emb = torch.cat([torch.load(cdir / f"candidate_embeddings_p{i}.pt", map_location="cpu", weights_only=True)
                     for i in (1, 2)]).float()
    studies = list(pd.read_csv(cdir / "candidate_studies.csv")["Study"])
    labels = pd.read_pickle(cdir / "candidate_labels.pkl")["ejection_fraction"]
    ef = torch.tensor([float(labels.get(s, np.nan)) for s in studies], dtype=torch.float32)
    if len(studies) != emb.shape[0]:
        raise RuntimeError(f"candidate table mismatch: {len(studies)} studies vs {emb.shape[0]} embeddings")
    return EchoPrimeEF(enc, emb, ef).eval().to(device)


def _crop_and_scale(img: np.ndarray, res: int = 224, zoom: float = 0.1) -> np.ndarray:
    """EchoPrime utils.crop_and_scale for square input (EchoNet frames are 112x112)."""
    pad_y, pad_x = round(int(img.shape[0] * zoom)), round(int(img.shape[1] * zoom))
    img = img[pad_y:-pad_y, pad_x:-pad_x]
    return cv2.resize(img, (res, res), interpolation=cv2.INTER_CUBIC)


def prepare(raw: np.ndarray) -> np.ndarray:
    """(T,112,112,3) uint8 BGR -> (T, 3, 224, 224) float32, EchoPrime-normalised RGB."""
    rgb = raw[..., ::-1]  # EchoPrime reads RGB (torchvision.io / DICOM); cv2 gives BGR
    x = np.stack([_crop_and_scale(np.ascontiguousarray(f)) for f in rgb]).astype(np.float32)
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


@torch.no_grad()
def forward(model, clips: np.ndarray, device: str, amp: bool):
    x = torch.from_numpy(clips).permute(0, 2, 1, 3, 4).to(device)  # (N, 3, 16, 224, 224)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        emb = model.encoder(x).float()
    q = F.normalize(emb, dim=1)
    top = torch.topk(q @ model.cand_emb.T, k=TOP_K, dim=1).indices  # (N, 50)
    nn = model.cand_ef[top]
    ef = torch.nanmean(nn, dim=1, keepdim=True)  # = np.nanmean in predict_metrics
    sd = torch.sqrt(torch.nanmean((nn - ef) ** 2, dim=1, keepdim=True))
    return emb.cpu().numpy(), torch.cat([ef, sd], dim=1).cpu().numpy().astype(np.float32)
