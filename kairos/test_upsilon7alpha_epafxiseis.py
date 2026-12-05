# SPDX-License-Identifier: MIT
"""Tests of upsilon7alpha_epafxiseis.py on synthetic signals only.
Run: python test_upsilon7alpha_epafxiseis.py  (or pytest)."""

import numpy as np

import upsilon7alpha_epafxiseis as E
import upsilon7alpha_migmata as M

FS = E.FS


def _db_above(x, f_hz):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / FS)
    return 10 * np.log10(X[f >= f_hz].sum() / X.sum())


def test_klirosi_deterministic_and_rates():
    a = E.klirosi("x:1:0", "mousiki")
    assert a == E.klirosi("x:1:0", "mousiki")
    assert a != E.klirosi("x:1:192000", "mousiki")
    ds = [E.klirosi(f"src:{i}:0", "alloi") for i in range(3000)]
    assert abs(np.mean([d.thoryvos for d in ds]) - 0.5) < 0.03
    assert abs(np.mean([d.alysida_8k for d in ds]) - 1 / 3) < 0.03
    assert all(0 <= d.snr_db <= 20 for d in ds)
    # speech: same draws (noise, SNR, seed) as any other domain, but never the chain
    for i in range(300):
        s, m = E.klirosi(f"src:{i}:0", "omilia"), E.klirosi(f"src:{i}:0", "mousiki")
        assert not s.alysida_8k and (s.thoryvos, s.snr_db, s.sporos) == (m.thoryvos, m.snr_db, m.sporos)


def test_alysida_8k_band_limit_and_passband():
    rng = np.random.default_rng(0)
    w = rng.standard_normal(FS)
    y = E.alysida_8k(w)
    assert len(y) == len(w)
    assert _db_above(y[2000:-2000], 8000) < -60
    t = np.arange(FS) / FS
    tone = np.sin(2 * np.pi * 1000 * t)
    yt = E.alysida_8k(tone)
    assert np.max(np.abs(yt[3000:-3000] - tone[3000:-3000])) < 2e-3


def test_alysida_matches_speech_upsampling_filter():
    """Music through the chain and speech upsampled from 16 kHz share one filter: a signal already
    band-limited by the 16 -> 48 kHz path (below the 7.6-8 kHz transition) is unchanged by the chain."""
    rng = np.random.default_rng(1)
    t = np.arange(16000) / 16000
    s16 = sum(np.sin(2 * np.pi * f * t + p) for f, p in zip(rng.uniform(100, 7400, 40), rng.uniform(0, 6, 40)))
    s48 = M.pros_48k(s16, 16000)
    y = E.alysida_8k(s48)
    inner = slice(3000, len(s48) - 3000)
    assert np.max(np.abs(y[inner] - s48[inner])) / np.std(s48) < 2e-3


def test_efarmogi_level_and_snr():
    rng = np.random.default_rng(2)
    x = 0.3 * rng.standard_normal(FS)
    clean = E.efarmogi(x, E.Epafxisi(False, 10.0, 5, False)).astype(np.float64)
    assert abs(20 * np.log10(E.rms(clean)) - E.CLIP_RMS_DBFS) < 1e-3
    noisy = E.efarmogi(x, E.Epafxisi(True, 7.5, 5, False)).astype(np.float64)
    n = noisy - clean
    assert abs(20 * np.log10(E.rms(clean) / E.rms(n)) - 7.5) < 1e-3
    np.testing.assert_allclose(n / E.rms(n), M.kafe_thoryvos(FS, 5), atol=1e-4)
    # silent input: no gain, noise from the target level
    z = E.efarmogi(np.zeros(FS), E.Epafxisi(True, 20.0, 9, False)).astype(np.float64)
    assert abs(20 * np.log10(E.rms(z)) - (E.CLIP_RMS_DBFS - 20)) < 1e-3
    assert E.efarmogi(np.zeros(100), E.Epafxisi(False, 0, 0, False)).max() == 0


def test_epafxisi_apospasmatos_reproducible():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(FS // 2)
    a, ea = E.epafxisi_apospasmatos(x, "c:7:0", "alloi")
    b, eb = E.epafxisi_apospasmatos(x, "c:7:0", "alloi")
    assert ea == eb and np.array_equal(a, b) and a.dtype == np.float32


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(name, "ok")
