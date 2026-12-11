"""EchoCLIP (Christensen et al., Nat Med 2024; github.com/echonet/echo_CLIP) adapter.

We use EchoCLIP (HF mkaichristensen/echo-clip, ConvNeXt-B image tower + CLIP BPE text tower), the
variant the paper evaluates for zero-shot EF (EchoCLIP-R is the long-report retrieval variant).
Model protocol (repo zero_shot_example.py + utils.py at REF):
  - Frames: utils.read_avi -> crop_and_scale(frame, (224, 224)): crop 10% per side, INTER_CUBIC
    resize. cv2 BGR arrays go through T.ToPILImage() unchanged, so the model sees BGR as if RGB;
    we keep that. Then open_clip preprocess_val (identity resize/crop at 224, /255, CLIP mean/std).
  - Each frame is an image: embedding = L2-normalised encode_image per frame.
  - Zero-shot EF (utils.compute_regression_metric): the 2 EF prompts x values 0..100 are embedded;
    per frame, all 202 candidates are ranked by cosine similarity; the ranked candidate values are
    averaged over frames (rank position by rank position); the prediction is the median of the top
    20% (first 40) of that averaged ranked list. This is the repo's own video-level procedure and
    we apply it unchanged to each 16-frame clip (the example uses 20 frames at stride 2).
  - Video embedding (ours): mean of the per-frame normalised embeddings (512-d, not re-normalised).
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

NAME = "echoclip"
HF_REPO = "mkaichristensen/echo-clip"
HF_REV = "2c66a65d0693e2fefda093de7fc8b05b2f8031ee"
REF = (f"hf:{HF_REPO}@{HF_REV} (open_clip_pytorch_model.bin sha256 016e26e15da539b3a97dec89d7fa9a30f106e1c38d36ce64789cb99420786fe0); "
       "protocol from echonet/echo_CLIP@23cd3278b5b62beabc101e07feb461e905ac3180")
PIP = ["open_clip_torch==2.32.0", "torchvision==0.20.1", "ftfy==6.3.1", "regex==2024.11.6", "wcwidth==0.2.13"]  # + huggingface_hub (timm dep)
SETUP = (f"python -c \"from huggingface_hub import hf_hub_download as d; "
         f"[d('{HF_REPO}', f, revision='{HF_REV}') for f in ('open_clip_config.json', 'open_clip_pytorch_model.bin')]\"")
HEADS = ("EF",)
EMB_DIM = 512
EF_PROMPTS = ("THE LEFT VENTRICULAR EJECTION FRACTION IS ESTIMATED TO BE <#>% ",  # utils.zero_shot_prompts
              "LV EJECTION FRACTION IS <#>%. ")
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)  # open_clip_config.json
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
CHUNK = 256  # frames per encode_image call


class EchoCLIPEF(torch.nn.Module):
    """open_clip model plus the precomputed, normalised EF prompt embeddings and their values."""

    def __init__(self, clip, prompt_emb: torch.Tensor, prompt_vals: torch.Tensor):
        super().__init__()
        self.clip = clip
        self.register_buffer("prompt_emb", prompt_emb)
        self.register_buffer("prompt_vals", prompt_vals)


@torch.no_grad()
def load(device: str):
    import json

    import open_clip
    from huggingface_hub import hf_hub_download

    # open_clip's "hf-hub:" loader cannot pin a revision, so build CLIP from the pinned config and
    # weights directly (same config dict and checkpoint loader open_clip uses for hf-hub models).
    cfg = json.loads(open(hf_hub_download(HF_REPO, "open_clip_config.json", revision=HF_REV)).read())
    clip = open_clip.CLIP(**cfg["model_cfg"])
    open_clip.load_checkpoint(clip, hf_hub_download(HF_REPO, "open_clip_pytorch_model.bin", revision=HF_REV))
    clip = clip.eval().to(device)
    texts, vals = [], []
    for p in EF_PROMPTS:
        for v in range(101):
            texts.append(p.replace("<#>", str(v)))
            vals.append(v)
    tok = open_clip.tokenize(texts).to(device)
    pe = F.normalize(clip.encode_text(tok).float(), dim=-1)
    return EchoCLIPEF(clip, pe, torch.tensor(vals, dtype=torch.float32, device=device)).eval()


def _crop_and_scale(img: np.ndarray, res: int = 224, zoom: float = 0.1) -> np.ndarray:
    """echo_CLIP utils.crop_and_scale for square input (EchoNet frames are 112x112)."""
    pad_y, pad_x = round(int(img.shape[0] * zoom)), round(int(img.shape[1] * zoom))
    return cv2.resize(img[pad_y:-pad_y, pad_x:-pad_x], (res, res), interpolation=cv2.INTER_CUBIC)


def prepare(raw: np.ndarray) -> np.ndarray:
    """(T,112,112,3) uint8 BGR -> (T, 3, 224, 224) float32; channel order kept as BGR (see above)."""
    x = np.stack([_crop_and_scale(f) for f in raw]).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def _regression_metric(frame_emb: torch.Tensor, prompt_emb: torch.Tensor, vals: torch.Tensor):
    """utils.compute_regression_metric: frame_emb (N, F, D) normalised -> (N,) predictions."""
    ranked = torch.argsort(frame_emb @ prompt_emb.T, dim=-1, descending=True)  # (N, F, C)
    avg = vals[ranked].mean(dim=1)  # (N, C)
    k = int(avg.shape[1] * 0.2)
    return avg[:, :k].median(dim=-1)[0]


@torch.no_grad()
def forward(model, clips: np.ndarray, device: str, amp: bool):
    n, f = clips.shape[:2]
    flat = torch.from_numpy(clips.reshape(n * f, *clips.shape[2:]))
    out = []
    for i in range(0, len(flat), CHUNK):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            out.append(model.clip.encode_image(flat[i : i + CHUNK].to(device)).float())
    fe = F.normalize(torch.cat(out), dim=-1).view(n, f, -1)
    ef = _regression_metric(fe, model.prompt_emb, model.prompt_vals)
    return fe.mean(1).cpu().numpy(), ef[:, None].cpu().numpy().astype(np.float32)
