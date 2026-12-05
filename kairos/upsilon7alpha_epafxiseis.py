# SPDX-License-Identifier: MIT
"""Υ7Α augmentations (επαυξήσεις): deterministic per clip, identical for cochleas Κ and Γ.

Pre-registration: kairos/runs/2026-12-05/upsilon7alpha_fortotis/prereg.md §4 (written before any run
on data). Spec: v3 §2.6 ("Αλυσίδα 8 kHz", "Επαύξηση ντετερμινιστική ανά απόσπασμα"), v2 §Σχέδιο
(brown noise p = 1/2, SNR U(0, 20) dB, shared across all domains).

Per clip, from `aug_rng(clip_id)` = rng_for("20261205:upsilon7alpha:aug:<clip_id>"), always in this
order (the draws do not depend on the domain): u1 (noise if u1 < 1/2), SNR ~ U(0, 20) dB, noise seed
~ integers(0, 2**31 - 1), u2 (8 kHz chain if u2 < 1/3 and the domain is not speech).

Applied to the whole segment (warm-up + clip) at 48 kHz, in this order:
  1. 8 kHz chain 48 -> 16 -> 48 kHz polyphase, with the very filter speech is upsampled with
     (`upsilon7alpha_migmata.fir_48k(16000)`: stopband from 8 kHz, Kaiser >= 80 dB);
  2. RMS of the segment -> -26 dBFS (no gain if the segment is silent, RMS < 1e-6);
  3. brown noise (`upsilon7alpha_migmata.kafe_thoryvos`) with RMS = signal RMS * 10**(-SNR/20)
     (from -26 dBFS if the signal is silent); no renormalisation afterwards.
The cochlea gain (Κ: +7.6 dB since 5/12 21:55, before +8.6) is applied by the loader at the cochlea input, not here. The womb
lowpass is not an augmentation of the loader (Γ only, on the GPU, per consuming step).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

import upsilon7alpha_koxleias as K
import upsilon7alpha_migmata as M
from upsilon7alpha_vathmonomisi import CLIP_RMS_DBFS

FS = 48000
P_THORYVOS = 0.5
SNR_DB = (0.0, 20.0)
P_ALYSIDA = 1.0 / 3.0
SIOPI_RMS = 1e-6
OMILIA = "omilia"


@dataclass(frozen=True)
class Epafxisi:
    """The frozen augmentation of one clip."""
    thoryvos: bool
    snr_db: float
    sporos: int
    alysida_8k: bool

    def gia_json(self) -> dict:
        return {"thoryvos": self.thoryvos, "snr_db": self.snr_db, "sporos": self.sporos,
                "alysida_8k": self.alysida_8k}


def klirosi(clip_id: str, pedio: str) -> Epafxisi:
    """Draws of clip `clip_id` (prereg §4). Four draws always, in a fixed order."""
    rng = K.aug_rng(clip_id)
    u1 = float(rng.random())
    snr = float(rng.uniform(*SNR_DB))
    seed = int(rng.integers(0, 2**31 - 1))
    u2 = float(rng.random())
    return Epafxisi(thoryvos=u1 < P_THORYVOS, snr_db=snr, sporos=seed,
                    alysida_8k=(u2 < P_ALYSIDA) and pedio != OMILIA)


@functools.lru_cache(maxsize=None)
def _fir_16k():
    up, down, h = M.fir_48k(16000, FS)
    assert (up, down) == (3, 1)
    return h


def alysida_8k(x: np.ndarray) -> np.ndarray:
    """48 -> 16 -> 48 kHz polyphase with the speech upsampling filter (stopband from 8 kHz).
    Same length as x; float64."""
    from scipy.signal import resample_poly
    h = _fir_16k()
    x = np.asarray(x, np.float64)
    y = resample_poly(x, 1, 3, window=h)
    z = resample_poly(y, 3, 1, window=h)
    if len(z) < len(x):
        z = np.concatenate([z, np.zeros(len(x) - len(z))])
    return z[:len(x)]


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def efarmogi(x: np.ndarray, e: Epafxisi, rms_dbfs: float = CLIP_RMS_DBFS) -> np.ndarray:
    """Applies the frozen augmentation `e` to a 48 kHz mono segment. Returns float32."""
    x = np.asarray(x, np.float64)
    if e.alysida_8k:
        x = alysida_8k(x)
    target = 10 ** (rms_dbfs / 20)
    r = rms(x)
    if r >= SIOPI_RMS:
        x = x * (target / r)
        r = target
    else:
        r = target
    if e.thoryvos:
        x = x + M.kafe_thoryvos(len(x), e.sporos) * (r * 10 ** (-e.snr_db / 20))
    return x.astype(np.float32)


def epafxisi_apospasmatos(x: np.ndarray, clip_id: str, pedio: str) -> tuple:
    """(augmented float32 segment, Epafxisi) for clip `clip_id` of domain `pedio`."""
    e = klirosi(clip_id, pedio)
    return efarmogi(x, e), e
