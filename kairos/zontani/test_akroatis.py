# SPDX-License-Identifier: MIT
"""Tests of the live listener (synthetic signals only, no microphone, no audio files)."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import akroatis as A                     # noqa: E402
import upsilon7alpha_stadio1 as S1       # noqa: E402


def test_z1_numpy_step_equals_torch_step():
    for kind in ("snn", "twin"):
        m = S1.Montelo(kind, 3).eval()
        with torch.no_grad():
            for l in list(m.layers) + [m.plithysmos]:
                l.bn.running_mean.normal_(0, 0.1) if l.bn is not None else None
                a, b = A._RoiStromatos(l), A._NpStroma(l)
                rng = np.random.default_rng(0)
                for _ in range(100):
                    x = (rng.random(l.W.in_features) < 0.2).astype(np.float32)
                    st = a.step(torch.from_numpy(x)[None]).numpy()[0]
                    assert np.allclose(st, b.step(x), atol=1e-5), kind
    print("Z1 ok")


def test_z2_live_listener_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for name in ("sup", "pre"):
            m = S1.Montelo("snn", 0)
            p = Path(tmp) / f"{name}.pt"
            torch.save({"kind": "snn", "seed": 0, "model": m.state_dict()}, p)
            paths.append(p)
        ak = A.ZontanosAkroatis(paths[0], paths[1], theta=1.0)
        fs = 48000
        t = np.arange(fs) / fs
        x = (0.05 * np.sin(2 * np.pi * 440 * t) * (t > 0.6)).astype(np.float32)
        recs = []
        for i in range(0, len(x), 480):
            recs += ak.push(x[i:i + 480])
        assert len(recs) == 250 and all(len(r["coch"]) == 84 for r in recs)
        assert all(r["event"] is None for r in recs[:ak.warm_steps])          # no events in the warm-up
        assert any(r["s1z"] is not None for r in recs)
        for r in recs:
            if r["event"]:
                assert 0 <= r["event"]["hue"] <= 300 and 0 <= r["event"]["sat"] <= 1
    print("Z2 ok")


def test_z3_colour_follows_frequency():
    lo, hi = np.zeros((84, 3), np.float32), np.zeros((84, 3), np.float32)
    lo[75:80] = 50.0                     # CARFAC order: channel 0 is the highest pole
    hi[5:10] = 50.0
    assert A.chroma([lo])["hue"] < A.chroma([hi])["hue"]
    assert A.chroma([np.zeros((84, 3), np.float32)]) == {"hue": 0.0, "sat": 0.0}
    print("Z3 ok")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
