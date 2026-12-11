"""Frame-index plans for the temporal controls.

Each video gets K clips of 16 frames. Three sampling schemes set which frames a clip spans:
  - native: 16 consecutive frames from a random start, PanEcho's published EchoNet-Dynamic protocol
    (at 50 fps this spans about a third of a cardiac cycle);
  - cycle:  16 frames at stride round(fps / 16), so the clip spans about one second (one beat at
    60 bpm);
  - sparse: 16 frames drawn at random from the whole video and kept in acquisition order (covers
    several cycles; separates "sees more of the cycle" from "uses frame order").
Four temporal transforms are applied to the same clip, so conditions are paired within a video:
  - orig:    frames in acquisition order;
  - reverse: the same frames in reverse order (a physical EF estimate should not change);
  - shuffle: the same frames in a fixed random order (destroys motion, keeps the frame set);
  - single:  one frame of the clip repeated 16 times (no motion at all).
Randomness comes from a per-video seed derived from the file name, so every run is reproducible.
"""

import hashlib

import numpy as np

CLIP_LEN = 16
SAMPLINGS = ("native", "cycle", "sparse")
TRANSFORMS = ("orig", "reverse", "shuffle", "single")
CONDITIONS = tuple(f"{s}_{t}" for s in SAMPLINGS for t in TRANSFORMS)


def video_rng(fname: str, base_seed: int) -> np.random.Generator:
    digest = hashlib.sha256(f"{base_seed}:{fname}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def clip_indices(n_frames: int, fps: float, sampling: str, rng: np.random.Generator) -> np.ndarray:
    if sampling == "sparse":
        return np.sort(rng.choice(n_frames, size=CLIP_LEN, replace=n_frames < CLIP_LEN))
    stride = 1 if sampling == "native" else max(1, round(fps / CLIP_LEN))
    span = (CLIP_LEN - 1) * stride + 1
    start = 0 if n_frames <= span else int(rng.integers(0, n_frames - span + 1))
    idx = start + stride * np.arange(CLIP_LEN)
    return np.minimum(idx, n_frames - 1)  # carry the last frame forward on short videos


def plan(fname: str, n_frames: int, fps: float, n_clips: int, base_seed: int) -> dict[str, list[np.ndarray]]:
    """Return condition -> list of K frame-index arrays (length 16 each)."""
    rng = video_rng(fname, base_seed)
    out: dict[str, list[np.ndarray]] = {c: [] for c in CONDITIONS}
    for sampling in SAMPLINGS:
        for _ in range(n_clips):
            idx = clip_indices(n_frames, fps, sampling, rng)
            perm = rng.permutation(CLIP_LEN)
            one = idx[int(rng.integers(0, CLIP_LEN))]
            out[f"{sampling}_orig"].append(idx)
            out[f"{sampling}_reverse"].append(idx[::-1].copy())
            out[f"{sampling}_shuffle"].append(idx[perm])
            out[f"{sampling}_single"].append(np.full(CLIP_LEN, one))
    return out
