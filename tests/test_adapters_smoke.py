"""Adapter contract smoke tests.

The contract checks (constants, prepare() shapes) always run. The forward test runs only when
ECHO_ADAPTER_SMOKE=1 and the model's weights are already cached under $ECHO_MODEL_CACHE / HF_HOME;
it uses a synthetic clip, so it checks shapes and finiteness, not accuracy.
"""

import os

import numpy as np
import pytest

from echo_audit import adapters
from echo_audit.clip_conditions import CLIP_LEN


@pytest.fixture(params=adapters.ADAPTERS)
def mod(request):
    return adapters.get(request.param)


def test_contract_constants(mod):
    assert mod.NAME in adapters.ADAPTERS
    assert isinstance(mod.REF, str) and mod.REF
    assert all(isinstance(p, str) and "==" in p for p in mod.PIP)
    assert isinstance(mod.SETUP, str)
    assert isinstance(mod.HEADS, tuple) and mod.EMB_DIM > 0


def test_prepare_shape(mod):
    raw = np.random.default_rng(0).integers(0, 256, size=(20, 112, 112, 3), dtype=np.uint8)
    out = mod.prepare(raw)
    assert out.dtype == np.float32 and out.shape == (20, 3, 224, 224)
    assert np.isfinite(out).all()


def test_unknown_adapter():
    with pytest.raises(ValueError):
        adapters.get("nope")


@pytest.mark.skipif(os.environ.get("ECHO_ADAPTER_SMOKE") != "1", reason="needs cached weights")
def test_forward_shapes(mod):
    raw = np.random.default_rng(1).integers(0, 256, size=(CLIP_LEN, 112, 112, 3), dtype=np.uint8)
    clips = np.stack([mod.prepare(raw)] * 2)
    model = mod.load("cpu")
    emb, preds = mod.forward(model, clips, "cpu", False)
    assert emb.shape == (2, mod.EMB_DIM) and emb.dtype == np.float32
    assert preds.shape == (2, len(mod.HEADS)) and preds.dtype == np.float32
    assert np.isfinite(emb).all() and np.isfinite(preds).all()
