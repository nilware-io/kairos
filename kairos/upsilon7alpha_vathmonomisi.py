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

Run (CPU, under heavy):
  heavy python upsilon7alpha_vathmonomisi.py run --out DIR [--n 100] [--threads 32]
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


def load_b_holdout(col, path: Path = B_HOLDOUT) -> set:
    """B index positions of the held-out tracks (upsilon7alpha_dedomena.py).
    Refuses to run without the list: calibrating on held-out tracks would leak
    them. Checks the list against its own holdout_sha256 (sha256 of the sorted
    file sha256s, one per line) and that every file still sits at its index."""
    import hashlib
    if not path.exists():
        raise FileNotFoundError(f"B hold-out list missing ({path}); run upsilon7alpha_dedomena.py "
                                "diaxorismos first, or pass --no-b")
    sp = json.loads(path.read_text())
    got = hashlib.sha256("\n".join(sorted(t["sha256"] for t in sp["holdout"])).encode()).hexdigest()
    if got != sp["holdout_sha256"]:
        raise RuntimeError("B hold-out list does not match its holdout_sha256")
    for t in sp["holdout"]:
        if t["i"] >= len(col.files) or col.files[t["i"]].get("sha256") != t["sha256"]:
            raise RuntimeError("B index changed since the hold-out was drawn")
    return {t["i"] for t in sp["holdout"]}


def b_clips(n: int) -> list:
    """n excerpts of 10 s from pretraining tracks of B (hold-out excluded),
    decoded in memory. Returns no file identities."""
    from scipy.signal import resample_poly
    from upsilon7alpha_audio import Collection
    col = Collection("diskografia-tou-papou")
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=100)
    r.add_argument("--threads", type=int, default=32)
    r.add_argument("--no-b", action="store_true")
    r.add_argument("--skip-domain", action="store_true")
    a = ap.parse_args(argv)
    run(a)


if __name__ == "__main__":
    main()
