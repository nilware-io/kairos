# SPDX-License-Identifier: MIT
"""Throughput of the Python MixaniProfortosis around the C++ cochlea (ctypes, threads).

Synthetic white noise, 1 s chunks per lane and step, womb on (schedule over the
run), float32 queue, a consumer that only takes batches. Run under `heavy`:
  heavy python tools/koxleias_engine_bench.py [LANES...]
"""
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import upsilon7alpha_koxleias as U  # noqa: E402

SECONDS_PER_LANE = 10


def run(lanes: int) -> None:
    noise = [(U.rng_for(f"bench:{l}").standard_normal(48000) * 0.05).astype(np.float32) for l in range(lanes)]
    src = lambda lane, step: (noise[lane], step == 0)
    sched = U.ProgrammaMitras(W=SECONDS_PER_LANE)
    t0 = time.perf_counter()
    with U.MixaniProfortosis(src, lanes, schedule=sched, n_steps=SECONDS_PER_LANE, workers=lanes,
                          initial_step_seconds=1e-3) as eng:
        n = sum(1 for _ in eng)
        st = eng.stats()
    dt = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"engine lanes=threads={lanes:2d} steps={n} audio_s={lanes * n} wall_s={dt:.2f} "
          f"x_rt_total={lanes * n / dt:.1f} empty={st['n_empty']}/{st['n_get']} peak_rss_mb={rss:.0f}")


if __name__ == "__main__":
    for lanes in [int(a) for a in sys.argv[1:]] or [1, 8, 18, 36, 64]:
        run(lanes)
