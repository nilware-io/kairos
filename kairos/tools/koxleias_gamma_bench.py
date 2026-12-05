# SPDX-License-Identifier: MIT
"""Υ7Α Σ0 (μ), Γ part: streaming speed of cochlea Γ. Run under `heavy` (GPU).

1. Live: one stream, blocks of 128 and 480 samples at 48 kHz, state carried
   from block to block. GPU: wall time per block including the host->device
   copy of the block and the device->host copy of the finished bins, with a
   synchronisation per block (what a live server sees). CPU: one thread.
   Gate (v3 §2.4 (μ)): <= 0.25 of real time on one CPU core OR < 2 ms per block on GPU.
2. Training throughput on the GPU: n lanes, large partitions, 2 s per call.
Synthetic white noise only.

  python tools/koxleias_gamma_bench.py --out RESULT.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import upsilon7alpha_koxleias_gamma as G     # noqa: E402

FS = 48000


def live(device, block, seconds, threads=None, mitra=False, graph=False):
    if threads:
        torch.set_num_threads(threads)
    k = G.KoxleiasGamma(block=block, device=device, mitra=mitra, graph=graph)
    if mitra:
        k.set_lowpass(2000.0)
    n_blocks = int(seconds * FS / block)
    x = (0.02 * np.random.default_rng(0).standard_normal((n_blocks + 50) * block)).astype(np.float32)
    xs = [torch.from_numpy(x[i * block:(i + 1) * block]) for i in range(n_blocks + 50)]
    for b in xs[:50]:                                   # warm-up (cuFFT plans, allocator)
        k.process(b).cpu()
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    sync()
    ts = np.empty(n_blocks)
    n_bins = 0
    t_all = time.perf_counter()
    for i, b in enumerate(xs[50:]):
        t0 = time.perf_counter()
        out = k.process(b).cpu()                        # .cpu() synchronises
        ts[i] = time.perf_counter() - t0
        n_bins += out.shape[0]
    total = time.perf_counter() - t_all
    blk_s = block / FS
    return {"device": device, "block": block, "mitra": mitra, "graph": graph,
            "threads": threads if device == "cpu" else None,
            "blocks": n_blocks, "bins": n_bins,
            "ms_per_block_median": 1e3 * float(np.median(ts)), "ms_per_block_p99": 1e3 * float(np.quantile(ts, 0.99)),
            "ms_per_block_max": 1e3 * float(ts.max()), "block_ms": 1e3 * blk_s,
            "frac_blocks_over_2ms": float(np.mean(ts > 2e-3)), "frac_blocks_over_block": float(np.mean(ts > blk_s)),
            "rtf_median": float(np.median(ts)) / blk_s, "rtf_total": total / (n_blocks * blk_s)}


def training(lanes, block, chunk_s=2.0, seconds=20.0, max_samples_per_call=1 << 15, compile_tail=False):
    k = G.KoxleiasGamma(n_streams=lanes, block=block, device="cuda", max_samples_per_call=max_samples_per_call,
                        compile_tail=compile_tail)
    n = int(chunk_s * FS)
    x = torch.randn(lanes, n, device="cuda") * 0.02
    k.process(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    calls = int(seconds / chunk_s)
    t0 = time.perf_counter()
    for _ in range(calls):
        k.process(x)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    audio = lanes * calls * chunk_s
    return {"lanes": lanes, "block": block, "max_samples_per_call": max_samples_per_call, "compile_tail": compile_tail,
            "x_realtime_total": audio / dt, "gpu_s_per_audio_hour": 3600 * dt / audio,
            "peak_mem_GB": torch.cuda.max_memory_allocated() / 1e9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--seconds", type=float, default=20.0)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    res = {"gpu": torch.cuda.get_device_name(0), "live": [], "training": []}
    for block in (128, 480):
        for dev, thr, mitra, graph in (("cuda", None, False, False), ("cuda", None, False, True),
                                       ("cuda", None, True, True), ("cpu", 1, False, False)):
            r = live(dev, block, a.seconds if dev == "cuda" else 5.0, thr, mitra, graph)
            res["live"].append(r)
            print(r, flush=True)
    torch.set_num_threads(8)
    # torch.compile of the tail is not available here (Triton needs Python.h, absent in this venv), so plain eager.
    for lanes, block, mspc, comp in ((8, 4096, 1 << 15, False), (32, 4096, 1 << 15, False), (32, 2048, 1 << 15, False),
                                     (32, 1024, 1 << 14, False), (64, 4096, 1 << 14, False), (32, 4096, 1 << 13, False)):
        try:
            r = training(lanes, block, max_samples_per_call=mspc, compile_tail=comp)
        except Exception as e:                       # e.g. torch.compile unavailable
            r = {"lanes": lanes, "block": block, "compile_tail": comp, "error": repr(e)[:300]}
        res["training"].append(r)
        print(r, flush=True)
        torch.cuda.empty_cache()
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
