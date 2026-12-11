"""EchoFM (Kim et al., IEEE TMI 2025; github.com/SekeunKim/EchoFM; HF sekeun/EchoFM) adapter.

Model protocol (repo README quick start + data/dataset.py at REF):
  - Encoder: MAE ViT-L/16 video model (models_mae.mae_vit_large_patch16), built from the
    checkpoint's model_args (num_frames=32, t_patch_size=4 -> 8 temporal x 196 spatial tokens).
  - Input: (B, 3, 32, 224, 224) RGB in [0, 1], no mean/std normalisation; EchoDataset_* flip
    BGR->RGB, divide by 255 and resize with F.interpolate(bilinear, align_corners=False).
  - forward_encoder(imgs, mask_ratio=0.0); the README's video embedding is latent.mean(dim=1)
    over all 8*196 tokens (1024-d). We return exactly that. There is no released EF head.
Our deviation: the audit feeds 16-frame clips; EchoFM's positional embeddings are fixed to 8
temporal tokens of 4 frames. Each frame is repeated twice in time (16 -> 32, nearest-neighbour
temporal upsampling), so the model runs in its trained shape and every clip condition (order,
reverse, shuffle, single frame) is preserved token for token.
"""

import sys

import numpy as np
import torch
import torch.nn.functional as F

from echo_audit.adapters import cache_dir

NAME = "echofm"
GIT_REF = "f5b6821211a530fe82df9c06dc74105a5d510638"
HF_REPO = "sekeun/EchoFM"
HF_REV = "7cad99f6adcb0e209dd4a8134af22dc2d3e59bf6"
REF = (f"SekeunKim/EchoFM@{GIT_REF} + hf:{HF_REPO}@{HF_REV} "
       "(echofm_vitl.pth sha256 fb89f4984794f5d6ae353c804c1d6c328a387239aa6b8dfb43f3a1fe3db90892)")
PIP = ["simplejson==3.20.1", "iopath==0.1.10", "portalocker==3.1.1"]
SETUP = rf"""
set -euo pipefail
D="${{ECHO_MODEL_CACHE:-$HOME/.cache/echo-fm}}/echofm"; mkdir -p "$D"
# Source tarball at the pinned commit (no git or root needed in the job container).
if [ ! -d "$D/EchoFM" ]; then
  python -c "import urllib.request as u; u.urlretrieve('https://codeload.github.com/SekeunKim/EchoFM/tar.gz/{GIT_REF}', '$D/src.tgz')"
  tar -xzf "$D/src.tgz" -C "$D" && mv "$D/EchoFM-{GIT_REF}" "$D/EchoFM" && rm "$D/src.tgz"
fi
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('{HF_REPO}', 'echofm_vitl.pth', revision='{HF_REV}')"
"""
HEADS: tuple[str, ...] = ()
EMB_DIM = 1024
SIZE = 224
CHUNK = 8  # clips per encoder call (ViT-L over 1568 tokens is memory-heavy)


@torch.no_grad()
def load(device: str):
    from huggingface_hub import hf_hub_download

    repo = cache_dir() / "echofm" / "EchoFM"
    if not (repo / "EchoFM" / "models_mae.py").exists():
        raise FileNotFoundError(f"EchoFM code missing at {repo}; run this adapter's SETUP")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from EchoFM import models_mae

    ckpt = torch.load(hf_hub_download(HF_REPO, "echofm_vitl.pth", revision=HF_REV),
                      map_location="cpu", weights_only=False)
    args = {k: ckpt["model_args"][k] for k in
            ("num_frames", "t_patch_size", "pred_t_dim", "sep_pos_embed", "cls_embed", "norm_pix_loss")}
    model = models_mae.mae_vit_large_patch16(**args)
    # strict=False as in the README: decoder/projector keys are irrelevant to the encoder; make sure
    # no encoder weight is silently left at its random init.
    missing = [k for k in model.load_state_dict(ckpt["model"], strict=False).missing_keys
               if not k.startswith(("decoder", "prj", "mask_token"))]
    if missing:
        raise RuntimeError(f"EchoFM checkpoint lacks encoder weights: {missing[:5]}")
    model.n_frames = int(args["num_frames"])
    return model.eval().to(device)


def prepare(raw: np.ndarray) -> np.ndarray:
    """(T,112,112,3) uint8 BGR -> (T, 3, 224, 224) float32 RGB in [0, 1]."""
    x = torch.from_numpy(np.ascontiguousarray(raw[..., ::-1])).float().div_(255.0).permute(0, 3, 1, 2)
    x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    return x.numpy()


@torch.no_grad()
def forward(model, clips: np.ndarray, device: str, amp: bool):
    rep = model.n_frames // clips.shape[1]  # 32 // 16 = 2
    if rep * clips.shape[1] != model.n_frames:
        raise ValueError(f"clip length {clips.shape[1]} does not divide EchoFM's {model.n_frames} frames")
    out = []
    for i in range(0, len(clips), CHUNK):
        x = torch.from_numpy(clips[i : i + CHUNK]).to(device)
        x = x.repeat_interleave(rep, dim=1).permute(0, 2, 1, 3, 4)  # (B, 3, 32, 224, 224)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            latent, _, _ = model.forward_encoder(x, mask_ratio=0.0)
        out.append(latent.float().mean(dim=1))
    emb = torch.cat(out).cpu().numpy()
    return emb, np.zeros((len(emb), 0), dtype=np.float32)
