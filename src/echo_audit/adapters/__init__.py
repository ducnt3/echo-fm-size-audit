"""Model adapters for the temporal audit: one module per foundation model, same small contract.

Each adapter module exposes NAME, REF, PIP, SETUP, HEADS, EMB_DIM, load(device), prepare(raw) and
forward(model, clips, device, amp). prepare() takes EchoNet frames exactly as cv2 decodes them
(uint8 BGR, (T, 112, 112, 3)); the runner gathers 16-frame clips from its output with the
clip_conditions plan, so every adapter sees the same frame indices per condition.

Weights and third-party code live under $ECHO_MODEL_CACHE (default ~/.cache/echo-fm). Each SETUP
snippet fills that directory on a fresh container; weights are never redistributed.
"""

import importlib
import os
from pathlib import Path

ADAPTERS = ("echoprime", "echoclip", "echofm")


def cache_dir() -> Path:
    """Root for downloaded weights and cloned model code (shared by all adapters)."""
    return Path(os.environ.get("ECHO_MODEL_CACHE", str(Path.home() / ".cache" / "echo-fm")))


def get(name: str):
    """Import an adapter module by NAME."""
    if name not in ADAPTERS:
        raise ValueError(f"unknown adapter {name!r}; choose from {ADAPTERS}")
    return importlib.import_module(f"echo_audit.adapters.{name}_adapter")
