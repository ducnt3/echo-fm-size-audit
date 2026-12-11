import numpy as np

from echo_audit.clip_conditions import CLIP_LEN, CONDITIONS, plan


def test_plan_is_deterministic_and_paired():
    a = plan("0XABC", 174, 50.0, 4, 1)
    b = plan("0XABC", 174, 50.0, 4, 1)
    assert set(a) == set(CONDITIONS) and len(CONDITIONS) == 12
    for c in CONDITIONS:
        assert all((x == y).all() for x, y in zip(a[c], b[c]))
        assert all(len(x) == CLIP_LEN and x.min() >= 0 and x.max() < 174 for x in a[c])
    for s in ("native", "cycle", "sparse"):
        for o, r, sh in zip(a[f"{s}_orig"], a[f"{s}_reverse"], a[f"{s}_shuffle"]):
            assert (r == o[::-1]).all() and sorted(sh) == sorted(o)
        assert all(len(set(x)) == 1 for x in a[f"{s}_single"])


def test_window_lengths():
    p = plan("0XDEF", 200, 50.0, 1, 2)
    assert np.diff(p["native_orig"][0]).tolist() == [1] * 15
    assert np.diff(p["cycle_orig"][0]).tolist() == [3] * 15  # 50 fps -> stride 3, ~0.9 s
    assert (np.diff(p["sparse_orig"][0]) > 0).all()


def test_short_video_carries_last_frame():
    p = plan("0XS", 10, 50.0, 1, 3)
    assert p["native_orig"][0].max() == 9
