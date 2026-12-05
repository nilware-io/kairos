# SPDX-License-Identifier: MIT
"""Υ7Α Stage 0 (δβ): level calibration of a cochlea (vathmonomisi = calibration).

v2 rule: each cochlea gets one fixed input gain such that, over the tuning
clips of every domain, the median firing rate of the high-spontaneous-rate
(HSR) fibre class sits at the middle of its dynamic range,
    50 + (200 - 50) / 2 = 125 spikes/s,
with the same criterion for both cochleas (Γ, Κ), before any training and
without any onset measurement. Also logged: the share of (channel x class)
pairs saturated (> 90% of 200 sp/s) or at rest (< spontaneous + 10%).

Operational definitions (session proposal, not yet approved):
- clip: up to 10 s mono at 48 kHz (music and synthetic clips are 10 s;
  speech clips are single utterances of 4-10 s, cut at 10 s, so their length
  varies; every clip counts once in the median), RMS-normalised to CLIP_RMS_DBFS (the per-clip
  RMS level of §2.6 "Στάθμη"), then multiplied by the gain g (dB);
- the first 0.5 s of cochlea output are discarded (Στεφ 11:37: 0.5 s warm-up);
- rate of a (clip, channel, class) = time-averaged expected spikes per fibre
  per second; the criterion is the median over all (clip, channel) pairs of
  the HSR class, pooled over domains with equal clip counts;
- g is found by bisection on a monotone sweep (0.05 dB tolerance).

The cochlea is any callable clip(float32 48 kHz) -> rates (n_ch, 3) in sp/s;
`koxleias_rates` wraps upsilon7alpha_koxleias.Koxleias (Κ, CARFAC v3 + synapse).
Γ (gammatone with a dB SPL sigmoid) uses the same function when it exists;
its "dB SPL of a normalised clip" is then defined by the same 125 sp/s rule.

Sources (provisional until the domain tuning sets are downloaded, §2.8):
  speech: LibriSpeech dev-clean (CC BY 4.0) as a stand-in for the 10 tuning
          speakers of train-clean-100 (audio not local yet);
  music : collection B, pretraining tracks only (hold-out excluded), decoded
          on demand from /mnt/c/kairos, never written; aggregate numbers only;
  synth : synthetic clips (noise bursts, harmonic tones, clicks) for the
          "other sounds" domain until FSD50K/DCASE are local.

Shared gain (Στεφ 5/12/2026 15:12, `koino`): ONE gain for speech and music,
never one per domain (the live system cannot know the domain; the ear has one
setting; the CARFAC AGC handles large level differences). Criterion fixed
before the run (track note shd.md): on a 0.1 dB grid from KOINO_LO_DB to
KOINO_HI_DB, the largest gain with music HSR saturation (share of music
(clip, channel) pairs with HSR rate > 0.9 x 200 sp/s) <= KOINO_MAX_SAT and
speech median HSR rate >= KOINO_SPEECH_MIN; if none satisfies both, the
saturation bound wins (largest gain with saturation <= bound, else the lower
end) and the result is flagged. Synthetic clips are reported, not used.

Run (CPU, under heavy):
  heavy python upsilon7alpha_vathmonomisi.py run --out DIR [--n 100] [--threads 32]
  heavy python upsilon7alpha_vathmonomisi.py koino --out DIR [--n 100] [--threads 32]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np

import upsilon7alpha_koxleias as U

FS = 48000
CLIP_S = 10.0
WARMUP_S = 0.5
CLIP_RMS_DBFS = -26.0            # session proposal; pre-registered before any SNN
TARGET_HSR = 50 + 0.5 * (200 - 50)
SPONT = np.array([50.0, 6.0, 1.0])
SAT = 200.0
N_FIBERS = np.array([500.0, 350.0, 250.0])
LIBRI = Path.home() / ".cache/kairos/upsilon7alpha/librispeech/LibriSpeech/dev-clean"
B_HOLDOUT = Path.home() / ".cache/kairos/upsilon7alpha/B_holdout_track.json"
KOINO_LO_DB, KOINO_HI_DB, KOINO_STEP_DB = 2.6, 9.5, 0.1   # music-alone / speech-alone gains of the provisional run
KOINO_MAX_SAT = 0.05             # music HSR saturation bound (Στεφ 15:12: <= ~5%)
KOINO_SPEECH_MIN = 50 + 150 / 3  # speech median HSR >= 1/3 of the HSR range above spontaneous (100 sp/s)


def normalise(x: np.ndarray, dbfs: float = CLIP_RMS_DBFS) -> np.ndarray:
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    if r == 0:
        return x.astype(np.float32)
    return (x * (10 ** (dbfs / 20) / r)).astype(np.float32)


def koxleias_rates(clip: np.ndarray, gain_db: float) -> np.ndarray:
    """Time-averaged rate per fibre (sp/s), shape (n_ch, 3), after the warm-up."""
    k = U.Koxleias()
    try:
        b = k.process(clip * np.float32(10 ** (gain_db / 20)))
    finally:
        k.close()
    w = int(round(WARMUP_S * 1000 / k.grid_ms))
    return b[w:].mean(0) / (N_FIBERS * k.bin_samples / k.fs)


# ------------------------------------------------------------------ sources

def synth_clips(n: int) -> list:
    """Synthetic 'other sounds': each clip mixes noise bursts (white/pink/brown),
    harmonic tones and click trains with random onsets and levels."""
    out = []
    N = int(CLIP_S * FS)
    t = np.arange(N) / FS
    for i in range(n):
        rng = U.rng_for(f"20261205:upsilon7alpha:calib-synth:{i}")
        x = np.zeros(N)
        for _ in range(int(rng.integers(3, 9))):
            a, d = rng.uniform(0, CLIP_S - 0.2), rng.uniform(0.05, 2.0)
            m = (t >= a) & (t < a + d)
            kind, amp = rng.integers(3), 10 ** rng.uniform(-2, 0)
            if kind == 0:
                w = rng.standard_normal(m.sum())
                col = rng.integers(3)  # 0 white, 1 pink, 2 brown
                if col:
                    W = np.fft.rfft(w)
                    f = np.fft.rfftfreq(len(w), 1 / FS)
                    W[1:] /= f[1:] ** (0.5 * col)
                    W[0] = 0
                    w = np.fft.irfft(W, len(w))
                    w /= w.std() + 1e-12
                x[m] += amp * w
            elif kind == 1:
                f0 = 10 ** rng.uniform(math.log10(60), math.log10(2000))
                h = np.arange(1, int(min(20, 20000 / f0)) + 1)
                x[m] += amp * np.sum(np.sin(2 * np.pi * f0 * h[:, None] * t[m][None]) / h[:, None], 0)
            else:
                per = int(FS / rng.uniform(2, 50))
                idx = np.flatnonzero(m)[::per]
                x[idx] += amp * 5
        out.append(("synth", normalise(x)))
    return out


def libri_clips(n: int) -> list:
    import miniaudio
    from scipy.signal import resample_poly
    files = sorted(LIBRI.rglob("*.flac"))
    rng = U.rng_for("20261205:upsilon7alpha:calib-libri")
    out = []
    for i in rng.permutation(len(files)):
        if len(out) == n:
            break
        d = miniaudio.decode_file(str(files[i]), output_format=miniaudio.SampleFormat.FLOAT32, nchannels=1, sample_rate=16000)
        x = np.frombuffer(d.samples, np.float32)
        if d.sample_rate != 16000 or len(x) < 4 * 16000:
            continue
        x = resample_poly(x[: int(CLIP_S * 16000)], 3, 1)
        out.append(("speech", normalise(x)))
    return out


def load_b_holdout(col, path: Path = B_HOLDOUT, expect_sha256: Optional[str] = "frozen") -> set:
    """B index positions of the held-out tracks (upsilon7alpha_dedomena.py).
    Refuses to run without the list: calibrating on held-out tracks would leak
    them. Checks the list against its own holdout_sha256 (sha256 of the sorted
    file sha256s, one per line), that it is the frozen draw (`expect_sha256`,
    default upsilon7alpha_dedomena.FROZEN_HOLDOUT_SHA256; None only in tests on
    fake data) and that every file still sits at its index."""
    import hashlib
    if expect_sha256 == "frozen":
        from upsilon7alpha_dedomena import FROZEN_HOLDOUT_SHA256 as expect_sha256
    if not path.exists():
        raise FileNotFoundError(f"B hold-out list missing ({path}); run upsilon7alpha_dedomena.py "
                                "diaxorismos first, or pass --no-b")
    sp = json.loads(path.read_text())
    got = hashlib.sha256("\n".join(sorted(t["sha256"] for t in sp["holdout"])).encode()).hexdigest()
    if got != sp["holdout_sha256"]:
        raise RuntimeError("B hold-out list does not match its holdout_sha256")
    if expect_sha256 is not None and got != expect_sha256:
        raise RuntimeError("B hold-out list is not the frozen draw")
    for t in sp["holdout"]:
        if t["i"] >= len(col.files) or col.files[t["i"]].get("sha256") != t["sha256"]:
            raise RuntimeError("B index changed since the hold-out was drawn")
    return {t["i"] for t in sp["holdout"]}


def b_clips(n: int) -> list:
    """n excerpts of 10 s from pretraining tracks of B (hold-out excluded),
    decoded in memory. Returns no file identities."""
    from scipy.signal import resample_poly
    from upsilon7alpha_audio import Collection
    from upsilon7alpha_dedomena import coll
    col = Collection(coll("B"))          # index name from the private mapping outside git
    hold = load_b_holdout(col)
    ok = [i for i, f in enumerate(col.files) if i not in hold and f["seconds"] > CLIP_S + 1]
    rng = U.rng_for("20261205:upsilon7alpha:calib-B")
    pick = rng.choice(ok, size=min(n, len(ok)), replace=False)
    out = []
    for i in sorted(pick.tolist()):
        f = col.files[i]
        t0 = rng.uniform(0, f["seconds"] - CLIP_S - 0.5)
        x = col.seconds(i, t0, CLIP_S).mean(1)
        if f["sr"] == 44100:
            x = resample_poly(x, 160, 147)
        elif f["sr"] != FS:
            raise ValueError("unexpected rate")
        out.append(("music", normalise(x)))
    return out, len(hold)


# ------------------------------------------------------------------ calibration

def all_rates(clips: list, gain_db: float, cochlea: Callable, threads: int) -> np.ndarray:
    if getattr(cochlea, "batched", False):        # e.g. GammaRates: the whole list at once (GPU)
        return cochlea.many([c[1] for c in clips], gain_db)
    with ThreadPoolExecutor(threads) as ex:
        return np.stack(list(ex.map(lambda c: cochlea(c[1], gain_db), clips)))  # (n_clip, n_ch, 3)


def summary(R: np.ndarray) -> dict:
    hsr = R[:, :, 0]
    return {"median_hsr": float(np.median(hsr)),
            "mean_hsr": float(np.mean(hsr)),
            "frac_saturated": float(np.mean(R > 0.9 * SAT)),
            "frac_rest": float(np.mean(R < SPONT * 1.1)),
            "frac_saturated_per_class": np.mean(R > 0.9 * SAT, axis=(0, 1)).tolist(),
            "frac_rest_per_class": np.mean(R < SPONT * 1.1, axis=(0, 1)).tolist(),
            "median_rate_per_class": np.median(R, axis=(0, 1)).tolist()}


def calibrate(clips: list, cochlea: Callable = koxleias_rates, threads: int = 32,
              sweep=tuple(range(-40, 65, 5)), tol_db: float = 0.05, log=print) -> dict:
    """Single-target (125 sp/s) gain by sweep + bisection; used for the 'domain alone' gains."""
    curve = []
    for g in sweep:
        s = summary(all_rates(clips, g, cochlea, threads))
        curve.append({"gain_db": g, **s})
        log(json.dumps({"gain_db": g, "median_hsr": s["median_hsr"]}))
    med = np.array([c["median_hsr"] for c in curve])
    if not np.all(np.diff(med) >= -1e-6):
        log("warning: median HSR rate not monotone over the sweep")
    k = np.flatnonzero(med >= TARGET_HSR)
    if len(k) == 0 or k[0] == 0:
        return {"curve": curve, "gain_db": None, "reason": "target outside sweep"}
    lo, hi = float(sweep[k[0] - 1]), float(sweep[k[0]])
    while hi - lo > tol_db:
        mid = 0.5 * (lo + hi)
        if np.median(all_rates(clips, mid, cochlea, threads)[:, :, 0]) >= TARGET_HSR:
            hi = mid
        else:
            lo = mid
    g = 0.5 * (lo + hi)
    R = all_rates(clips, g, cochlea, threads)
    res = {"curve": curve, "gain_db": g, "at_gain": summary(R), "per_domain": {}}
    doms = np.array([c[0] for c in clips])
    for d in sorted(set(doms)):
        res["per_domain"][d] = summary(R[doms == d])
    return res


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    clips = libri_clips(a.n) + synth_clips(a.n)
    n_hold = None
    if not a.no_b:
        bc, n_hold = b_clips(a.n)
        clips += bc
    t_load = time.time() - t0
    counts = {d: sum(c[0] == d for c in clips) for d in ("speech", "music", "synth")}
    res = calibrate(clips, threads=a.threads)
    res.update({"clip_rms_dbfs": CLIP_RMS_DBFS, "clip_s": CLIP_S, "warmup_s": WARMUP_S, "target_hsr": TARGET_HSR,
                "counts": counts, "B_holdout_excluded": n_hold, "load_s": t_load, "wall_s": time.time() - t0,
                "input_rms_dbfs_at_gain": None if res["gain_db"] is None else CLIP_RMS_DBFS + res["gain_db"]})
    # per-domain gains (descriptive: what each domain alone would choose)
    res["gain_db_if_domain_alone"] = {}
    if not a.skip_domain:
        for d in counts:
            sub = [c for c in clips if c[0] == d]
            if sub:
                r = calibrate(sub, threads=a.threads, log=lambda s: None)
                res["gain_db_if_domain_alone"][d] = r["gain_db"]
    (out / "vathmonomisi_K.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("gain_db", "input_rms_dbfs_at_gain", "counts", "wall_s", "gain_db_if_domain_alone")}))


def koino_choice(grid: list, max_sat: float = KOINO_MAX_SAT, speech_min: float = KOINO_SPEECH_MIN) -> dict:
    """The pre-registered shared-gain rule on a sweep. grid: rows with gain_db,
    music_sat_hsr, speech_median_hsr (ascending gain). Returns the chosen gain and
    which branch of the rule applied."""
    both = [r for r in grid if r["music_sat_hsr"] <= max_sat and r["speech_median_hsr"] >= speech_min]
    if both:
        return {"gain_db": max(both, key=lambda r: r["gain_db"])["gain_db"], "rule": "both", "flag": None}
    sat = [r for r in grid if r["music_sat_hsr"] <= max_sat]
    if sat:
        return {"gain_db": max(sat, key=lambda r: r["gain_db"])["gain_db"], "rule": "saturation_only",
                "flag": "speech median HSR below the bound at every gain that keeps music saturation in bound"}
    return {"gain_db": grid[0]["gain_db"], "rule": "lower_end",
            "flag": "music saturation above the bound over the whole range"}


def koino(a):
    """Shared speech+music gain by the rule fixed before the run (module docstring, shd.md)."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    speech, synth = libri_clips(a.n), synth_clips(a.n)
    music, n_hold = b_clips(a.n)
    t_load = time.time() - t0
    n = int(round((KOINO_HI_DB - KOINO_LO_DB) / KOINO_STEP_DB))
    gains = [round(KOINO_LO_DB + i * KOINO_STEP_DB, 2) for i in range(n + 1)]
    grid = []
    for g in gains:
        Rs, Rm = all_rates(speech, g, koxleias_rates, a.threads), all_rates(music, g, koxleias_rates, a.threads)
        row = {"gain_db": g, "music_sat_hsr": float(np.mean(Rm[:, :, 0] > 0.9 * SAT)),
               "music_sat_all": float(np.mean(Rm > 0.9 * SAT)), "music_median_hsr": float(np.median(Rm[:, :, 0])),
               "speech_median_hsr": float(np.median(Rs[:, :, 0])),
               "speech_sat_hsr": float(np.mean(Rs[:, :, 0] > 0.9 * SAT)),
               "speech_rest_hsr": float(np.mean(Rs[:, :, 0] < SPONT[0] * 1.1)),
               "pooled_median_hsr": float(np.median(np.concatenate([Rs[:, :, 0], Rm[:, :, 0]])))}
        grid.append(row)
        print(json.dumps(row), flush=True)
    ch = koino_choice(grid)
    g = ch["gain_db"]
    res = {"rule": {"grid_db": [KOINO_LO_DB, KOINO_HI_DB, KOINO_STEP_DB], "max_music_sat_hsr": KOINO_MAX_SAT,
                    "speech_median_hsr_min": KOINO_SPEECH_MIN, "saturated": "HSR rate > 0.9 x 200 sp/s",
                    "choice": "largest gain meeting both; else saturation bound wins (flagged)",
                    "fixed": "shd.md, 5/12 15:15, before the run"},
           "choice": ch, "input_rms_dbfs_at_gain": CLIP_RMS_DBFS + g, "grid": grid,
           "at_gain": {"speech": summary(all_rates(speech, g, koxleias_rates, a.threads)),
                       "music": summary(all_rates(music, g, koxleias_rates, a.threads)),
                       "synth_descriptive": summary(all_rates(synth, g, koxleias_rates, a.threads))},
           "counts": {"speech": len(speech), "music": len(music), "synth": len(synth)},
           "B_holdout_excluded": n_hold, "clip_rms_dbfs": CLIP_RMS_DBFS, "warmup_s": WARMUP_S, "load_s": t_load}
    res["gain_db_if_domain_alone_target125"] = {}
    if not a.skip_domain:
        for d, sub in (("speech", speech), ("music", music)):
            res["gain_db_if_domain_alone_target125"][d] = calibrate(sub, threads=a.threads, log=lambda s: None)["gain_db"]
    res["wall_s"] = time.time() - t0
    (out / "vathmonomisi_K_koino.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("choice", "input_rms_dbfs_at_gain", "counts", "wall_s",
                                          "gain_db_if_domain_alone_target125")}))


# ------------------------------------------------------------------ real tuning sets (omilia/prereg.md, 19:36)

GAMMA_SWEEP = tuple(range(-100, 25, 5))         # Γ gains in dB re ParametroiGamma.gain = 1 (1 unit = 1 Pa)
GAMMA_WIDE = (-100.0, 20.0)


class GammaRates:
    """Cochlea Γ as a calibration cochlea: time-averaged rate per fibre (sp/s), (n_ch, 3) per clip,
    after the 0.5 s warm-up, the same quantity as `koxleias_rates`. Clips of different lengths
    are batched by zero-padding at the end (Γ is causal, so padding never changes earlier bins)
    and averaged over their own complete bins only. gain_db is re ParametroiGamma.gain = 1."""
    batched = True

    def __init__(self, device: str = "cuda", batch: int = 32, block: int = 2400, params=None):
        import upsilon7alpha_koxleias_gamma as G
        self.G, self.device, self.batch, self.block = G, device, batch, block
        self.params = params or G.ParametroiGamma()
        self._kg = {}

    def _cochlea(self, n_streams: int, gain_db: float):
        """Cached per stream count; only the input gain (read in KoxleiasGamma._front) changes."""
        import dataclasses
        kg = self._kg.get(n_streams)
        if kg is None:
            kg = self._kg[n_streams] = self.G.KoxleiasGamma(n_streams=n_streams, block=self.block,
                                                            device=self.device, params=self.params)
        kg.p = dataclasses.replace(self.params, gain=self.params.gain * 10 ** (gain_db / 20))
        kg.reset()
        return kg

    def many(self, clips: list, gain_db: float) -> np.ndarray:
        import torch
        out = []
        for b0 in range(0, len(clips), self.batch):
            cs = clips[b0:b0 + self.batch]
            kg = self._cochlea(len(cs), gain_db)
            n = max(len(c) for c in cs)
            n = -(-n // self.block) * self.block
            x = np.zeros((len(cs), n), np.float32)
            for j, c in enumerate(cs):
                x[j, :len(c)] = c
            b = kg.process(torch.from_numpy(x)).double().cpu().numpy()       # (S, n_bins, n_ch, 3)
            w = int(round(WARMUP_S * 1000 / kg.grid_ms))
            norm = np.asarray(self.params.n_fibers) * kg.bin_samples / kg.fs
            for j, c in enumerate(cs):
                nb = len(c) // kg.bin_samples
                out.append(b[j, w:nb].mean(0) / norm)
        return np.stack(out)

    def __call__(self, clip: np.ndarray, gain_db: float) -> np.ndarray:
        return self.many([clip], gain_db)[0]


def plakidia(durs, clip_s: float = CLIP_S, min_s: float = 4.0) -> list:
    """(item, t0, dur) tiles [10k, 10k + 10) s of every item; a remainder >= min_s is kept as a
    shorter tile, items shorter than min_s give nothing (omilia/prereg.md §2)."""
    out = []
    for i, d in enumerate(durs):
        k = 0
        while (k + 1) * clip_s <= d + 1e-9:
            out.append((i, k * clip_s, clip_s))
            k += 1
        r = d - k * clip_s
        if r >= min_s - 1e-9:
            out.append((i, k * clip_s, r))
    return out


def clips_from_sources(piges: list, label: str, n: int, seed: str, by_items: bool = False) -> list:
    """n clips from loader sources (`upsilon7alpha_fortotis.Pigi`), RMS-normalised, at 48 kHz.
    by_items (speech): items sorted as listed, permuted, first n with duration >= 4 s, cut at 10 s.
    Otherwise: all 10 s tiles of all sources, permuted, first n (per-hour weighting)."""
    rows = []
    for j, p in enumerate(piges):
        d = p.diarkeies()
        if by_items:
            rows += [(j, i, 0.0, min(CLIP_S, float(x))) for i, x in enumerate(d)]
        else:
            rows += [(j, i, t0, dur) for i, t0, dur in plakidia(d)]
    perm = U.rng_for(seed).permutation(len(rows))
    out = []
    for k in perm:
        if len(out) == n:
            break
        j, i, t0, dur = rows[k]
        if dur < 4.0:
            continue
        x = piges[j].fortosi(i, int(round(t0 * FS)), int(round(dur * FS)))
        out.append((label, normalise(x)))
    return out


def clips_rythmisis(n: int) -> dict:
    import upsilon7alpha_fortotis as F
    return {"speech": clips_from_sources([F.pigi_libri("rythmisi")], "speech", n,
                                         "20261205:upsilon7alpha:calib-libri-rythmisi", by_items=True),
            "music": clips_from_sources([F.pigi_maestro("validation"), F.pigi_idmt("rythmisi")], "music", n,
                                        "20261205:upsilon7alpha:calib-mousiki-rythmisi"),
            "other": clips_from_sources([F.PigiScaper("rythmisi"), F.pigi_dcase("rythmisi")], "other", n,
                                        "20261205:upsilon7alpha:calib-alloi-rythmisi")}


def grid_row(g: float, Rs: np.ndarray, Rm: np.ndarray) -> dict:
    return {"gain_db": g, "music_sat_hsr": float(np.mean(Rm[:, :, 0] > 0.9 * SAT)),
            "music_sat_all": float(np.mean(Rm > 0.9 * SAT)), "music_median_hsr": float(np.median(Rm[:, :, 0])),
            "speech_median_hsr": float(np.median(Rs[:, :, 0])),
            "speech_sat_hsr": float(np.mean(Rs[:, :, 0] > 0.9 * SAT)),
            "speech_rest_hsr": float(np.mean(Rs[:, :, 0] < SPONT[0] * 1.1)),
            "pooled_median_hsr": float(np.median(np.concatenate([Rs[:, :, 0], Rm[:, :, 0]])))}


def grid_01(lo: float, hi: float) -> list:
    a, b = int(math.floor(lo * 10 + 1e-9)), int(math.ceil(hi * 10 - 1e-9))
    return [round(k / 10, 1) for k in range(a, b + 1)]


def koino_sweep(speech, music, gains, cochlea, threads, log=print) -> list:
    grid = []
    for g in gains:
        row = grid_row(g, all_rates(speech, g, cochlea, threads), all_rates(music, g, cochlea, threads))
        grid.append(row)
        log(json.dumps(row))
    return grid


def rythmisi(a):
    """Shared-gain rule on the real tuning sets (omilia/prereg.md): Κ re-check or Γ calibration."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cl = clips_rythmisis(a.n)
    speech, music, other = cl["speech"], cl["music"], cl["other"]
    t_load = time.time() - t0
    log = (lambda s: print(s, flush=True)) if a.verbose else (lambda s: None)
    if a.kochlias == "K":
        cochlea, sweep = koxleias_rates, tuple(range(-40, 65, 5))
    else:
        cochlea, sweep = GammaRates(batch=a.batch), GAMMA_SWEEP
    alone = {d: calibrate(sub, cochlea, a.threads, sweep=sweep, log=lambda s: None)["gain_db"]
             for d, sub in (("speech", speech), ("music", music))}
    flags = []
    if a.kochlias == "K":
        lo, hi = KOINO_LO_DB, KOINO_HI_DB
    elif None in alone.values():
        lo, hi = GAMMA_WIDE
        flags.append("a domain-alone gain fell outside the sweep: wide grid used")
    else:
        lo, hi = min(alone.values()), max(alone.values())
    gains = grid_01(lo, hi)
    grid = koino_sweep(speech, music, gains, cochlea, a.threads, log)
    ch = koino_choice(grid)
    g = ch["gain_db"]
    if g in (gains[0], gains[-1]):
        flags.append(f"g* at the grid end ({g:+.1f} dB): the range binds")
    res = {"kochlias": a.kochlias, "prereg": "runs/2026-12-05/upsilon7alpha_omilia/prereg.md (19:36)",
           "rule": {"grid_db": [gains[0], gains[-1], KOINO_STEP_DB], "max_music_sat_hsr": KOINO_MAX_SAT,
                    "speech_median_hsr_min": KOINO_SPEECH_MIN, "saturated": "HSR rate > 0.9 x 200 sp/s",
                    "choice": "largest gain meeting both; else saturation bound wins (flagged)"},
           "gain_db_if_domain_alone_target125": alone, "choice": ch, "flags": flags,
           "input_rms_dbfs_at_gain": CLIP_RMS_DBFS + g, "grid": grid,
           "at_gain": {"speech": summary(all_rates(speech, g, cochlea, a.threads)),
                       "music": summary(all_rates(music, g, cochlea, a.threads)),
                       "other_descriptive": summary(all_rates(other, g, cochlea, a.threads))},
           "counts": {"speech": len(speech), "music": len(music), "other": len(other)},
           "clip_rms_dbfs": CLIP_RMS_DBFS, "warmup_s": WARMUP_S, "load_s": t_load}
    if a.kochlias == "K":
        r86 = grid_row(8.6, all_rates(speech, 8.6, cochlea, a.threads), all_rates(music, 8.6, cochlea, a.threads))
        res["at_frozen_8_6_db"] = r86
        res["frozen_8_6_holds"] = abs(g - 8.6) < 0.05
    else:
        wide = grid_01(*GAMMA_WIDE)
        coarse = koino_sweep(speech, music, [x for x in wide if abs(x - round(x)) < 1e-9], cochlea,
                             a.threads, lambda s: None)          # 1 dB pass over the wide range, then 0.1 dB
        ok = [r["gain_db"] for r in coarse if r["music_sat_hsr"] <= KOINO_MAX_SAT
              and r["speech_median_hsr"] >= KOINO_SPEECH_MIN]
        if ok:
            top = max(ok)
            fine = koino_sweep(speech, music, grid_01(top, min(GAMMA_WIDE[1], top + 1.0)), cochlea, a.threads,
                               lambda s: None)
            ok = [r["gain_db"] for r in fine if r["music_sat_hsr"] <= KOINO_MAX_SAT
                  and r["speech_median_hsr"] >= KOINO_SPEECH_MIN] + [top]
        res["wide_grid_descriptive"] = {"range_db": list(GAMMA_WIDE), "largest_gain_meeting_both": max(ok) if ok else None,
                                        "coarse_1_db": coarse, "search": "1 dB pass, then 0.1 dB above the largest passing 1 dB gain"}
        res["gamma_params"] = {k: v for k, v in vars(cochlea.params).items()}
    res["wall_s"] = time.time() - t0
    (out / f"vathmonomisi_{a.kochlias}_rythmisi.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("choice", "flags", "gain_db_if_domain_alone_target125", "counts",
                                          "input_rms_dbfs_at_gain", "wall_s")}, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=100)
    r.add_argument("--threads", type=int, default=32)
    r.add_argument("--no-b", action="store_true")
    r.add_argument("--skip-domain", action="store_true")
    k = sub.add_parser("koino")
    k.add_argument("--out", required=True)
    k.add_argument("--n", type=int, default=100)
    k.add_argument("--threads", type=int, default=32)
    k.add_argument("--skip-domain", action="store_true")
    y = sub.add_parser("rythmisi")
    y.add_argument("--kochlias", choices=("K", "G"), required=True)
    y.add_argument("--out", required=True)
    y.add_argument("--n", type=int, default=100)
    y.add_argument("--threads", type=int, default=32)
    y.add_argument("--batch", type=int, default=32)
    y.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    {"run": run, "koino": koino, "rythmisi": rythmisi}[a.cmd](a)


if __name__ == "__main__":
    main()
