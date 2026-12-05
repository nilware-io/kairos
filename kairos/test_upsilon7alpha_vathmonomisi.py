# SPDX-License-Identifier: MIT
"""Υ7Α Stage 0 (δβ) level-calibration tests (synthetic only, CPU).
Run: python test_upsilon7alpha_vathmonomisi.py

V1 silence through the cochlea gives exactly the spontaneous rates (50/6/1 sp/s),
   which also checks the expected-spikes -> sp/s conversion; V2 the bisection
   recovers the gain of a toy monotone cochlea; V3 RMS normalisation; V4 the
   rate-level curve of the real cochlea rises with gain on a synthetic clip;
V5 the B hold-out list is required and checked (missing, wrong hash, moved
   file, not the frozen draw -> error), on a fake index (no archive access);
V6 the shared-gain rule fixed before the run (both bounds; saturation wins; lower end).
"""

import numpy as np

import upsilon7alpha_vathmonomisi as V


def test_v1_spont():
    r = V.koxleias_rates(np.zeros(int(1.5 * V.FS), np.float32), 0.0)
    assert np.allclose(r, V.SPONT[None, :], rtol=1e-4), r.mean(0)
    print("V1 ok:", np.round(r.mean(0), 4))


def test_v2_bisection():
    clips = [("a", np.ones(10, np.float32) * k) for k in (0.5, 1.0, 2.0)]

    def toy(clip, g):  # HSR rate = 50 + 150 * sigmoid(level in dB), 2 channels
        lev = 20 * np.log10(float(clip[0])) + g
        h = 50 + 150 / (1 + np.exp(-lev / 6.0))
        return np.array([[h, 6.0, 1.0], [h, 6.0, 1.0]])

    res = V.calibrate(clips, cochlea=toy, threads=2, log=lambda s: None)
    # median clip is k = 1 (0 dB): target 125 = midpoint -> g = 0
    assert abs(res["gain_db"]) < 0.05, res["gain_db"]
    print("V2 ok:", round(res["gain_db"], 3))


def test_v3_normalise():
    x = np.random.default_rng(0).standard_normal(48000) * 3
    y = V.normalise(x)
    assert abs(20 * np.log10(np.sqrt(np.mean(y.astype(np.float64) ** 2))) - V.CLIP_RMS_DBFS) < 1e-3
    print("V3 ok")


def test_v4_monotone():
    clip = V.synth_clips(1)[0][1][: int(2 * V.FS)]
    meds = [float(np.median(V.koxleias_rates(clip, g)[:, 0])) for g in (-20, 0, 20, 40)]
    assert all(b >= a for a, b in zip(meds, meds[1:])), meds
    print("V4 ok:", np.round(meds, 1))


def test_v5_holdout():
    import hashlib, json, tempfile
    from pathlib import Path
    from types import SimpleNamespace
    shas = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(6)]
    col = SimpleNamespace(files=[{"sha256": h} for h in shas])
    hold = [{"i": 1, "sha256": shas[1]}, {"i": 4, "sha256": shas[4]}]
    hsha = hashlib.sha256("\n".join(sorted(h["sha256"] for h in hold)).encode()).hexdigest()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "h.json"
        for doc, ok in (({"holdout": hold, "holdout_sha256": hsha}, True),
                        ({"holdout": hold, "holdout_sha256": "0" * 64}, False),
                        ({"holdout": [{"i": 2, "sha256": shas[1]}, hold[1]], "holdout_sha256": hsha}, False)):
            p.write_text(json.dumps(doc))
            try:
                got = V.load_b_holdout(col, p, expect_sha256=None)
                assert ok and got == {1, 4}
            except RuntimeError:
                assert not ok
        p.write_text(json.dumps({"holdout": hold, "holdout_sha256": hsha}))
        assert V.load_b_holdout(col, p, expect_sha256=hsha) == {1, 4}
        try:  # a consistent list that is not the frozen draw is refused (default = the frozen constant)
            V.load_b_holdout(col, p)
            raise AssertionError("non-frozen list accepted")
        except RuntimeError as e:
            assert "frozen" in str(e)
        try:
            V.load_b_holdout(col, Path(d) / "missing.json")
            raise AssertionError("missing hold-out list accepted")
        except FileNotFoundError:
            pass
    print("V5 ok")


def test_v6_koino_rule():
    # rows: saturation rises with gain, speech median rises with gain
    def grid(sat, sp):
        return [{"gain_db": g, "music_sat_hsr": a, "speech_median_hsr": b} for g, a, b in zip((2.6, 3.0, 4.0, 5.0), sat, sp)]
    c = V.koino_choice(grid((0.01, 0.03, 0.05, 0.07), (99, 101, 105, 110)))
    assert c["gain_db"] == 4.0 and c["rule"] == "both"          # 5 % inclusive, largest such gain
    c = V.koino_choice(grid((0.01, 0.03, 0.06, 0.07), (90, 95, 105, 110)))
    assert c["gain_db"] == 3.0 and c["rule"] == "saturation_only" and c["flag"]
    c = V.koino_choice(grid((0.06, 0.07, 0.08, 0.09), (101, 102, 105, 110)))
    assert c["gain_db"] == 2.6 and c["rule"] == "lower_end" and c["flag"]
    assert abs(V.KOINO_SPEECH_MIN - 100.0) < 1e-12 and V.KOINO_MAX_SAT == 0.05
    print("V6 ok")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all calibration tests passed")
