# SPDX-License-Identifier: MIT
"""Υ7Α Σ0 (κ): loader (φορτωτής) timing per core. Run under `heavy`.

Stages per clip (10 s by default), as the Γ/Κ training loader will run them:
  decode    MP3 segment from /mnt/c/kairos through the frame index (incl. the 9p read)
  mono      channel mean
  resample  native rate -> 48 kHz, polyphase (scipy resample_poly; 44.1 kHz: 160/147)
  aug_noise additive white noise at a per-clip SNR (deterministic RNG per clip)
  aug_8k    the 48 -> 16 -> 48 kHz polyphase chain (applied to 1/3 of clips; timed on all)
  rms       RMS normalisation
Speech (16 kHz -> 48 kHz) is timed on a synthetic 16 kHz signal (no speech audio is local).
Scaper is not part of this step.

--synthetic: no archive audio at all. Each "collection" is a set of synthetic
stereo files (A: 98% 48 kHz / 2% 44.1 kHz, B: all 44.1 kHz, as measured on the
archives) and the decode stage is replaced by generating the clip (its time is
reported as decode but is not an MP3 decode). Used to check the pipeline, the
worker memory and the scaling harness without touching the archives.

Privacy: clips are drawn by index with a fixed seed; only aggregate numbers
are printed or written (no paths, titles or names); decoded audio stays in memory.

  python tools/fortotis_bench.py [--coll A=<index> --coll B=<index>] --out RESULT.json [--clips 200] [--seconds 10]
(<index> = a collection name of the frame index of upsilon7alpha_audio; default: the
labels of ~/.cache/kairos/upsilon7alpha/collections.json, outside the repo.)

Memory: peak RSS (ru_maxrss) of the main process and of every pool worker is
written to the result, so the worker budget (workers x peak) can be checked.
"""

import argparse
import json
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np                                   # noqa: E402
from scipy.signal import resample_poly               # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import upsilon7alpha_audio as AU                     # noqa: E402
import upsilon7alpha_koxleias as K                   # noqa: E402

COLL: dict = {}          # label (A, B) -> frame-index name, from --coll (kept out of the repo)
FS = 48000
_colls = {}


class SynthCollection:
    """Stand-in for AU.Collection: synthetic stereo clips, no archive audio."""

    def __init__(self, label):
        rng = K.rng_for(f"fortotis_bench:synthetic:{label}")
        n = 500
        srs = np.where(rng.random(n) < (0.02 if label == "A" else 1.0), 44100, 48000)
        self.files = [{"sr": int(sr), "n_samples": int(sr * rng.uniform(60, 600))} for sr in srs]

    def segment(self, i, start, n):
        rng = K.rng_for(f"fortotis_bench:synthetic:seg:{i}:{start}")
        return (0.1 * rng.standard_normal((n, 2))).astype(np.float32)


def coll(name):
    if name not in _colls:
        idx = COLL[name]
        _colls[name] = SynthCollection(name) if idx == "synthetic" else AU.Collection(idx)
    return _colls[name]


def plan(name, n, seconds, seed):
    """(file index, start sample) pairs, uniform over hours of the collection."""
    c = coll(name)
    rng = K.rng_for(f"20261205:upsilon7alpha:fortotis_bench:{name}:{seed}")
    secs = np.array([f["n_samples"] / f["sr"] for f in c.files])
    ok = np.where(secs > seconds + 1)[0]
    p = secs[ok] / secs[ok].sum()
    out = []
    for i in rng.choice(ok, size=n, p=p):
        f = c.files[i]
        L = int(seconds * f["sr"])
        out.append((int(i), int(rng.integers(0, f["n_samples"] - L))))
    return out


def pipeline(name, i, start, seconds, clip_id, timing=None):
    c = coll(name)
    f = c.files[i]
    t = time.perf_counter
    t0 = t()
    x = c.segment(i, start, int(seconds * f["sr"]))
    t1 = t()
    x = x.mean(axis=1, dtype=np.float32)
    t2 = t()
    if f["sr"] == 44100:
        x = resample_poly(x, 160, 147).astype(np.float32)
    elif f["sr"] != FS:
        raise ValueError(f["sr"])
    t3 = t()
    rng = K.aug_rng(f"bench:{clip_id}")
    snr_db = rng.uniform(10, 40)
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
    x = x + (rms * 10 ** (-snr_db / 20) * rng.standard_normal(len(x))).astype(np.float32)
    t4 = t()
    y = resample_poly(resample_poly(x, 1, 3), 3, 1).astype(np.float32)
    if rng.random() < 1 / 3:
        x = y[:len(x)]
    t5 = t()
    x = x / (np.sqrt(np.mean(x ** 2)) + 1e-12)
    t6 = t()
    if timing is not None:
        for k, a, b in (("decode", t0, t1), ("mono", t1, t2), ("resample", t2, t3), ("aug_noise", t3, t4),
                        ("aug_8k", t4, t5), ("rms", t5, t6)):
            timing.setdefault(k, []).append(b - a)
        timing.setdefault("audio_s", []).append(seconds)
        timing.setdefault("sr", []).append(f["sr"])
    return len(x)


def _peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9   # KiB on Linux -> GB


def _job(args):
    name, index, i, s, sec, cid = args
    COLL.setdefault(name, index)          # worker processes (forkserver) start with an empty COLL
    pipeline(name, i, s, sec, cid)
    return os.getpid(), _peak_rss_gb()


def per_core(clips, seconds):
    out = {}
    for name in ("A", "B"):
        jobs = plan(name, clips, seconds, "per_core")
        pipeline(name, *jobs[0], seconds, "warm")                        # warm-up (imports, index)
        tm = {}
        for k, (i, s) in enumerate(jobs):
            pipeline(name, i, s, seconds, f"{name}:{k}", tm)
        audio = float(np.sum(tm["audio_s"]))
        row = {"clips": clips, "audio_s": audio,
               "rate_mix": {str(r): int(np.sum(np.array(tm["sr"]) == r)) for r in sorted(set(tm["sr"]))}}
        tot = 0.0
        for k in ("decode", "mono", "resample", "aug_noise", "aug_8k", "rms"):
            s = float(np.sum(tm[k]))
            w = 1 / 3 if k == "aug_8k" else 1.0                           # expected cost: chain on 1/3 of clips
            row[k + "_cpu_s_per_audio_s"] = s / audio
            tot += w * s
        row["aug_8k_expected_cpu_s_per_audio_s"] = row["aug_8k_cpu_s_per_audio_s"] / 3
        row["total_cpu_s_per_audio_s"] = tot / audio
        row["x_realtime_per_core"] = audio / tot
        out[name] = row
    # speech: 16 kHz -> 48 kHz on a synthetic signal
    x16 = K.rng_for("bench:speech16k").standard_normal(16000 * 600).astype(np.float32)
    t0 = time.perf_counter()
    resample_poly(x16, 3, 1)
    out["speech_16k_to_48k_cpu_s_per_audio_s"] = (time.perf_counter() - t0) / 600
    return out


def scaling(clips, seconds, workers_list):
    rows = []
    wmax = max(workers_list)
    # warm-up clips are separate from the timed clips (no page-cache reuse)
    planned = plan("A", clips + wmax, seconds, "scaling")
    jobs = [("A", COLL["A"], i, s, seconds, f"scale:{k}") for k, (i, s) in enumerate(planned[:clips])]
    warm = [("A", COLL["A"], i, s, seconds, f"scale_warm:{k}") for k, (i, s) in enumerate(planned[clips:])]
    for kind, Ex in (("threads", ThreadPoolExecutor), ("processes", ProcessPoolExecutor)):
        for w in workers_list:
            with Ex(max_workers=w) as ex:
                list(ex.map(_job, warm[:w]))                              # warm-up of each worker
                t0 = time.perf_counter()
                res = list(ex.map(_job, jobs, chunksize=1))
                dt = time.perf_counter() - t0
            peak = {}
            for pid, gb in res:
                peak[pid] = max(peak.get(pid, 0.0), gb)
            row = {"kind": kind, "workers": w, "x_realtime_total": clips * seconds / dt,
                   "x_realtime_per_worker": clips * seconds / dt / w}
            if kind == "processes":
                row["worker_peak_rss_gb_max"] = max(peak.values())
                row["worker_peak_rss_gb_sum"] = sum(peak.values())
            else:
                row["main_peak_rss_gb"] = _peak_rss_gb()
            rows.append(row)
            print(rows[-1], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=200)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--scale-clips", type=int, default=400)
    ap.add_argument("--workers", default="1,8,16,32")
    ap.add_argument("--coll", action="append", help="LABEL=INDEX_NAME, for A and B (default: collections.json)")
    ap.add_argument("--synthetic", action="store_true", help="synthetic clips instead of the archives")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.synthetic:
        COLL.update({"A": "synthetic", "B": "synthetic"})
    elif a.coll:
        COLL.update(c.split("=", 1) for c in a.coll)
    else:
        COLL.update(json.loads((Path.home() / ".cache/kairos/upsilon7alpha/collections.json").read_text()))
    if set(COLL) != {"A", "B"}:
        ap.error("need --coll A=... and --coll B=...")
    t0 = time.time()
    res = {"per_core": per_core(a.clips, a.seconds)}
    res["per_core"]["main_peak_rss_gb"] = _peak_rss_gb()
    print(json.dumps(res["per_core"], indent=1), flush=True)
    res["scaling_A"] = scaling(a.scale_clips, a.seconds, [int(w) for w in a.workers.split(",")])
    res["wall_s"] = time.time() - t0
    res["cpu"] = os.cpu_count()
    res["main_peak_rss_gb"] = _peak_rss_gb()
    res["synthetic"] = bool(a.synthetic)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
