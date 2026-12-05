# SPDX-License-Identifier: MIT
"""Υ7Α streaming cochlea tests. Run: python test_upsilon7alpha_koxleias.py [--quick]

Synthetic signals only (tones, noise, clicks, silence, chirps); no archive audio.
C1 equivalence with the NumPy reference of google/carfac (read-only checkout at
~/.cache/kairos/ext/carfac, commit 80765d9; skipped with a message if absent);
C2 chunked == whole; C3 causality; C4 womb lowpass; C5 prefetch queue and live
mode; C6 1 ms vs 4 ms grid. Single-process; a few threads in C5 only.
"""

import importlib.util
import math
import os
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

import upsilon7alpha_koxleias as U

FS = 48000
REF = Path(os.path.expanduser("~/.cache/kairos/ext/carfac/python/src/carfac/np/carfac.py"))
QUICK = "--quick" in sys.argv


def signals(n: int) -> dict:
    t = np.arange(n) / FS
    rng = U.rng_for("test:upsilon7alpha_cochlea:signals")
    clicks = np.zeros(n)
    clicks[::480] = 0.5                                       # 100 Hz click train
    f0, f1 = 100.0, 16000.0                                   # log chirp
    k = math.log(f1 / f0) / t[-1]
    chirp = 0.1 * np.sin(2 * np.pi * f0 * (np.exp(k * t) - 1) / k)
    tone_on = 0.1 * np.sin(2 * np.pi * 1000 * t) * (t > 0.05)  # silence, then a tone onset
    return {"tone1k": 0.1 * np.sin(2 * np.pi * 1000 * t), "noise": 0.05 * rng.standard_normal(n),
            "clicks": clicks, "silence": np.zeros(n), "chirp": chirp, "onset": tone_on,
            "loud_tone": 1.0 * np.sin(2 * np.pi * 3000 * t)}


def as_f32(x):
    return np.asarray(x, np.float32)


# ------------------------------------------------------------------ C1

def load_ref():
    if not REF.exists():
        return None
    sys.dont_write_bytecode = True      # do not write __pycache__ into the reference checkout
    spec = importlib.util.spec_from_file_location("carfac_np_reference", REF)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.dont_write_bytecode = False
    return m


def ref_firings(ref, x, f64_design: bool, bin_samples: int = 192):
    """The reference's two_cap_with_syn model stepped exactly as its run_segment
    (car_step, ihc_step, syn_step, agc_step on syn_out, close_agc_loop), keeping
    the per-sample firings that run_segment discards; summed per bin.

    f64_design: the reference's own design_filters called with float64 pole
    frequencies (design_carfac stores them as float32, so all its CAR
    coefficients are float32); no reference code is changed."""
    cfp = ref.design_carfac(fs=FS, ihc_style="two_cap_with_syn")
    if f64_design:
        for e in cfp.ears:
            e.car_coeffs = ref.design_filters(cfp.car_params, FS, cfp.pole_freqs.astype(np.float64))
    cfp = ref.carfac_init(cfp)
    if f64_design:
        st = cfp.ears[0].car_state
        for k, v in vars(st).items():
            setattr(st, k, np.array(v, np.float64))
    ear = cfp.ears[0]
    n = len(x)
    R = np.zeros((n, cfp.n_ch, 3))
    naps = np.zeros((n, cfp.n_ch))
    for i in range(n):
        co, ear.car_state = ref.car_step(float(x[i]), ear.car_coeffs, ear.car_state)
        _, ear.ihc_state, vr = ref.ihc_step(co, ear.ihc_coeffs, ear.ihc_state)
        so, fi, ear.syn_state = ref.syn_step(vr, ear.syn_coeffs, ear.syn_state)
        up, ear.agc_state = ref.agc_step(so, ear.agc_coeffs, ear.agc_state)
        R[i], naps[i] = fi, so
        if up:
            cfp = ref.close_agc_loop(cfp)
    nb = n // bin_samples
    return R[:nb * bin_samples].reshape(nb, bin_samples, cfp.n_ch, 3).sum(1), naps, cfp


def rel_errors(c, r):
    d = np.abs(c.astype(np.float64) - r)
    return float((d / np.abs(r)).max()), float(d.max() / np.abs(r).max())


def test_c1_equivalence():
    ref = load_ref()
    if ref is None:
        print(f"C1 SKIPPED: NumPy reference not found at {REF}")
        return
    n = 4800 if QUICK else 9600                              # 0.1 / 0.2 s, 25 / 50 bins of 4 ms
    sig = signals(n)
    # Sanity: our stepping of the reference equals its run_segment (syn_out = nap).
    x0 = as_f32(sig["tone1k"][:1500])
    _, naps, _ = ref_firings(ref, x0, False)
    cfp = ref.carfac_init(ref.design_carfac(fs=FS, ihc_style="two_cap_with_syn"))
    nap_rs, *_ = ref.run_segment(cfp, x0)
    assert np.array_equal(nap_rs[:, :, 0], naps), "reference driver differs from run_segment"
    worst = {"f64_vs_ref64": [0, 0], "f32_vs_ref64": [0, 0], "f64_vs_ref_asis": [0, 0], "ref_asis_vs_ref64": [0, 0]}
    c64 = U.Koxleias(FS, 4.0, precision="f64")
    c32 = U.Koxleias(FS, 4.0, precision="f32")
    assert c64.n_ch == 84
    for name, x in sig.items():
        x = as_f32(x)
        r64, _, cfp = ref_firings(ref, x, True)
        ras, _, _ = ref_firings(ref, x, False)
        assert np.array_equal(c64.pole_freqs, cfp.pole_freqs)
        c64.reset(); c32.reset()
        a, b = c64.process(x), c32.process(x)
        for key, (u, v) in {"f64_vs_ref64": (a, r64), "f32_vs_ref64": (b, r64),
                            "f64_vs_ref_asis": (a, ras), "ref_asis_vs_ref64": (ras, r64)}.items():
            e = rel_errors(u, v)
            worst[key] = [max(worst[key][0], e[0]), max(worst[key][1], e[1])]
        print(f"   {name:9s} f64 vs ref(f64 design): {rel_errors(a, r64)[0]:.1e}   "
              f"f32: {rel_errors(b, r64)[0]:.1e}   ref as is: {rel_errors(a, ras)[0]:.1e}")
    for k, (e1, e2) in worst.items():
        print(f"   worst {k:18s} max|d|/|ref| elementwise {e1:.2e}   max|d|/max|ref| {e2:.2e}")
    assert worst["f64_vs_ref64"][0] < 1e-4, worst
    assert worst["f32_vs_ref64"][0] < 1e-3, worst
    assert worst["f64_vs_ref_asis"][0] < 1e-2, worst
    print(f"C1 ok: {len(sig)} signals x {n // 192} bins x 84 ch x 3 classes; C++ float64 vs reference "
          f"(float64 CAR design) max elementwise relative diff {worst['f64_vs_ref64'][0]:.1e} < 1e-4")


# ------------------------------------------------------------------ C2, C3

def test_c2_chunked_equals_whole():
    rng = np.random.default_rng(1)
    x = as_f32(signals(24000)["chirp"] + signals(24000)["noise"])
    for prec in ("f32", "f64"):
        for centroid in (False, True):
            c = U.Koxleias(FS, 4.0, precision=prec, centroid=centroid)
            c.set_lowpass(3000.0)
            whole = c.process(x)
            for sizes in ([1] * 500 + [len(x)], [7], [128], [191], [192], [193], [480], [1000], "random"):
                c.reset()
                parts, i = [], 0
                while i < len(x):
                    n = int(rng.integers(1, 3000)) if sizes == "random" else sizes[min(len(parts), len(sizes) - 1)]
                    parts.append(c.process(x[i:i + n]))
                    i += n
                if centroid:
                    got = (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
                    assert np.array_equal(got[0], whole[0]) and np.array_equal(got[1], whole[1]), (prec, sizes)
                else:
                    assert np.array_equal(np.concatenate(parts), whole), (prec, sizes)
            assert c.pending_samples == len(x) % 192
    print("C2 ok: chunk sizes 1, 7, 128, 191, 192, 193, 480, 1000 and random give bit-identical bins "
          "(f32 and f64, with lowpass, with and without centroid)")


def test_c3_causality():
    x = as_f32(signals(19200)["noise"])
    c = U.Koxleias(FS, 4.0)
    base = c.process(x)
    for m in (5000, 9600, 9601, 15000):
        y = x.copy()
        y[m:] = as_f32(U.rng_for(f"c3:{m}").standard_normal(len(x) - m) * 0.3)
        c.reset()
        out = c.process(y)
        k = m // 192                                # bins 0..k-1 end at or before sample m
        assert np.array_equal(out[:k], base[:k]), m
        assert not np.array_equal(out[k:k + 2], base[k:k + 2]), m
    c.close()
    print("C3 ok: changing samples from m on leaves every bin ending at or before m bit-identical")


# ------------------------------------------------------------------ C4

def test_c4_lowpass():
    sos = U.butter4_lowpass_sos(500.0)
    h = U.sos_response(sos, np.array([1e-3, 250.0, 500.0, 1000.0, 2000.0]))
    db = 20 * np.log10(np.abs(h))
    assert abs(db[0]) < 1e-9 and abs(db[2] + 3.0103) < 1e-3, db
    assert -24.5 < db[3] < -23.9 and db[4] < -47.5, db       # 4th order: -24 dB/octave
    gd = U.group_delay_s(sos, np.array([1.0, 250.0, 500.0]))
    gd0_analog = 1 / (2 * np.pi * 500 * math.sin(math.pi / 8))
    assert abs(gd[0] - gd0_analog) / gd0_analog < 0.02, (gd, gd0_analog)
    f = np.linspace(1, 3000, 3000)
    gdf = U.group_delay_s(sos, f)
    print(f"   500 Hz: |H| -3.01 dB at 500 Hz, {db[3]:.1f} dB at 1 kHz; group delay {gd[0]*1e3:.2f} ms at DC, "
          f"{gd[2]*1e3:.2f} ms at 500 Hz, peak {gdf.max()*1e3:.2f} ms at {f[gdf.argmax()]:.0f} Hz")
    # The C++ prefilter equals the numpy reference (each chunk = input filtered with that chunk's
    # cutoff from 40 ms before the chunk), also with a cutoff that changes every chunk, in order
    # and in random order, and with the womb switched off and on again.
    x = as_f32(signals(9600)["noise"] * 4)
    chunk = 960
    worst = 0.0
    for sched in (U.ProgrammaMitras(W=10), U.ProgrammaMitras(W=10, mode="random"), [None, 800.0, 800.0, None, 3000.0]):
        cut = [sched.cutoff(s) for s in range(10)] if isinstance(sched, U.ProgrammaMitras) else sched
        a = U.Koxleias(FS, 4.0, precision="f64")
        b = U.Koxleias(FS, 4.0, precision="f64")
        out_a = []
        for s, f in enumerate(cut):
            a.set_lowpass(f)
            out_a.append(a.process(x[s * chunk:(s + 1) * chunk]))
        n = len(cut) * chunk
        y = U.prefilter_ref(x[:n], [(s * chunk, f) for s, f in enumerate(cut)])
        out_b = b.process(as_f32(y))
        e = float(np.abs(np.concatenate(out_a) - out_b).max() / np.abs(out_b).max())
        assert e < 1e-6, (cut, e)
        worst = max(worst, e)
    # No transient at a cutoff jump: after 20 kHz -> 500 Hz (and back) the filtered input equals
    # the input filtered at the new cutoff all along. TDF-II state carried across the jump (the
    # previous design) is measured alongside for the record.
    n = FS // 2
    xn = 0.05 * U.rng_for("test:c4:jump").standard_normal(2 * n)
    jumps = {}
    for f0, f1 in ((20000.0, 500.0), (3000.0, 500.0), (500.0, 21800.0), (500.0, 520.0)):
        y = U.prefilter_ref(xn, [(0, f0), (n, f1)])
        yref, _ = U.sosfilt_ref(U.butter4_lowpass_sos(f1), xn)
        new = float(np.abs(y[n:] - yref[n:]).max() / yref[n:].std())
        _, z = U.sosfilt_ref(U.butter4_lowpass_sos(f0), xn[:n])
        ykept, _ = U.sosfilt_ref(U.butter4_lowpass_sos(f1), xn[n:], z)
        old = float(np.abs(ykept - yref[n:]).max() / yref[n:].std())
        jumps[f"{f0:.0f}->{f1:.0f}"] = (new, old)
        assert new < 1e-9, (f0, f1, new)
    print("   cutoff jump, peak error / RMS of the correctly filtered signal (warm-start vs kept TDF-II state): "
          + ", ".join(f"{k} {a:.0e} vs {b:.2g}" for k, (a, b) in jumps.items()))
    # Cutoff at or above Nyquist = off (late womb steps at fs < 44 kHz).
    c16 = U.Koxleias(16000, 4.0)
    c16.set_lowpass(U.ProgrammaMitras(100).cutoff(99))
    assert c16.cutoff_hz is None
    c16.set_lowpass(7000.0)
    assert c16.cutoff_hz == 7000.0
    c16.close()
    # Identity when the womb is off, also after it was on.
    c = U.Koxleias(FS, 4.0)
    d = U.Koxleias(FS, 4.0)
    c.set_lowpass(None)
    assert np.array_equal(c.process(x), d.process(x))
    c.reset(); d.reset()
    c.set_lowpass(1000.0); c.set_lowpass(None)
    assert np.array_equal(c.process(x), d.process(x))
    # Schedule: log-linear 500 Hz -> 22 kHz over W steps (both ends reached), then off; random arm
    # is a permutation.
    W = 1000
    s = U.ProgrammaMitras(W)
    cut = np.array([s.cutoff(i) for i in range(W)])
    assert cut[0] == 500.0 and abs(cut[-1] - 22000) < 1e-6 and s.cutoff(W) is None and s.cutoff(W + 5) is None
    assert np.allclose(np.diff(np.log(cut)), math.log(44) / (W - 1))
    assert np.allclose([U.ProgrammaMitras(4).cutoff(i) for i in range(4)], 500 * 44 ** (np.arange(4) / 3))
    r = U.ProgrammaMitras(W, mode="random")
    rc = np.array([r.cutoff(i) for i in range(W)])
    assert np.allclose(np.sort(rc), cut) and not np.allclose(rc, cut) and r.cutoff(W) is None
    assert np.array_equal(rc, [U.ProgrammaMitras(W, mode="random").cutoff(i) for i in range(W)])
    print(f"C4 ok: Butterworth 4th order at 500 Hz (DC group delay {gd[0]*1e3:.3f} ms vs analog "
          f"{gd0_analog*1e3:.3f}); C++ prefilter = numpy reference with per-chunk cutoffs, ordered/random/off-on (rel {worst:.0e}); "
          "identity when off; schedule log-linear 500 Hz..22 kHz and deterministic; no transient at cutoff jumps")


# ------------------------------------------------------------------ C5

def lane_audio(lane, step, n):
    return as_f32(U.rng_for(f"test:c5:{lane}:{step}").standard_normal(n) * 0.05 * (1 + lane))


def make_source(n_lanes, chunk, delay=0.0, calls=None):
    def src(lane, step):
        if delay:
            time.sleep(delay)
        if calls is not None:
            calls.append((lane, step))
        n = chunk + (step % 3) * 192                         # chunk lengths vary, in whole bins
        return lane_audio(lane, step, n), step % 4 == 0
    return src


def sequential(n_lanes, n_steps, chunk, sched):
    """Same work as the engine, one lane after another, no threads."""
    out = {}
    for lane in range(n_lanes):
        c = U.Koxleias(FS, 4.0)
        for step in range(n_steps):
            n = chunk + (step % 3) * 192
            if step % 4 == 0:
                c.reset()
            c.set_lowpass(sched.cutoff(step))
            out[lane, step] = c.process(lane_audio(lane, step, n))
        c.close()
    return out


def test_c5_queue():
    n_lanes, n_steps, chunk = 3, 12, 2304
    sched = U.ProgrammaMitras(W=8)
    ref = sequential(n_lanes, n_steps, chunk, sched)
    # Ordered delivery, step tags, exact bins, end of stream.
    with U.MixaniProfortosis(make_source(n_lanes, chunk), n_lanes, schedule=sched, n_steps=n_steps,
                          workers=2) as eng:
        got = []
        for b in eng:
            got.append(b.step)
            assert b.cutoff_hz == sched.cutoff(b.step)
            assert all(c == sched.cutoff(b.step) for c in b.produced_step_cutoffs), b.produced_step_cutoffs
            assert b.resets == [b.step % 4 == 0] * n_lanes
            assert b.stacked().shape == (n_lanes, ref[0, b.step].shape[0], 84, 3)
            for lane in range(n_lanes):
                assert b.bins[lane].dtype == np.float32
                assert np.array_equal(b.bins[lane], ref[lane, b.step]), (lane, b.step)
            time.sleep(0.002)
        assert got == list(range(n_steps)), got
        st = eng.stats()
    print(f"   ordered: steps 0..{n_steps - 1}, womb cutoff = schedule(step consumed), bins equal the "
          f"sequential run; stats {st}")
    # Start in the middle of the schedule: tags follow the consumed step, not a producer counter.
    # Resuming mid-clip (reset=False at start_step > 0) warns and reports the first step as a reset.
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        with U.MixaniProfortosis(make_source(1, chunk), 1, schedule=sched, start_step=5, n_steps=6, workers=1,
                              out_dtype=np.float16) as eng:
            bs = list(eng)
    assert [b.step for b in bs] == list(range(5, 11))
    assert [b.produced_step_cutoffs[0] for b in bs] == [sched.cutoff(s) for s in range(5, 11)]
    assert bs[-1].cutoff_hz is None and bs[0].bins[0].dtype == np.float16
    assert bs[0].resets == [True] and any("resumed at step 5" in str(w.message) for w in wl), wl
    # Chunks that are not whole bins are rejected (bins per step must not vary between lanes).
    eng = U.MixaniProfortosis(lambda lane, step: (np.zeros(1000, np.float32), step == 0), 2, n_steps=3)
    try:
        eng.get()
        raise AssertionError("no error")
    except RuntimeError as e:
        assert isinstance(e.__cause__, ValueError) and "whole number" in str(e.__cause__)
    eng.close()
    # max_queue_bytes caps the bytes actually queued (no hint needed): 2 lanes x 5 bins x 252 x 4 B
    # = 10080 B per step; a 25 kB cap allows at most 3 queued steps (one may start at the cap).
    with U.MixaniProfortosis(make_source(2, 960), 2, n_steps=20, max_queue_bytes=25000,
                          initial_step_seconds=1e-4) as eng:
        time.sleep(0.3)
        st = eng.stats()
        assert st["ahead_steps"] > 10 and st["queued_steps"] <= 3 and st["max_queued_bytes"] <= 3 * 20160, st
        assert len(list(eng)) == 20
    # An engine dropped without close() is collected: its threads exit and its koxlies are freed.
    n_threads = threading.active_count()
    eng = U.MixaniProfortosis(make_source(2, 960), 2, n_steps=10000, ahead_seconds=0.01)
    eng.get()
    del eng
    import gc
    gc.collect()
    t_end = time.perf_counter() + 5
    while threading.active_count() > n_threads and time.perf_counter() < t_end:
        time.sleep(0.05)
    assert threading.active_count() == n_threads, (threading.active_count(), n_threads)
    # Slow producer: the consumer finds the queue empty (GPU-wait metric).
    with U.MixaniProfortosis(make_source(2, chunk, delay=0.02), 2, n_steps=6, workers=2) as eng:
        list(eng)
        slow = eng.stats()
    assert slow["n_empty"] >= 5 and slow["wait_seconds"] > 0.05, slow
    # Slow consumer: producers stay ahead by ~ahead_seconds / consumer period, empty only at start.
    calls = []
    logs = []
    with U.MixaniProfortosis(make_source(2, 384, calls=calls), 2, n_steps=40, workers=2, ahead_seconds=0.1,
                          initial_step_seconds=0.02, log_every=10, log_fn=logs.append) as eng:
        maxq = 0
        for b in eng:
            time.sleep(0.02)
            st = eng.stats()
            maxq = max(maxq, st["queued_steps"])
            produced_ahead = max(s for _, s in calls) - b.step
            assert produced_ahead <= eng.ahead_steps + 1, (produced_ahead, eng.ahead_steps)
        fast = eng.stats()
    assert fast["n_empty"] <= 2 and fast["n_empty_steady"] == 0 and 3 <= fast["ahead_steps"] <= 8 and maxq >= 3, \
        (fast, maxq)
    assert len(logs) == 4 and "after warm-up" in logs[0], logs
    print(f"   slow producer: empty {slow['n_empty']}/{slow['n_get']}; slow consumer (20 ms/step, ahead 0.1 s): "
          f"empty {fast['n_empty']}/{fast['n_get']}, ahead_steps {fast['ahead_steps']}, max queued {maxq}")
    # Shutdown in the middle of a long stream, with producers blocked on capacity: no deadlock.
    t0 = time.perf_counter()
    eng = U.MixaniProfortosis(make_source(4, 4800), 4, n_steps=10000, workers=4, ahead_seconds=0.05)
    eng.get(); eng.get()
    eng.close(timeout=5)
    # Producer error is raised in the consumer.
    def bad(lane, step):
        if step == 2:
            raise ValueError("boom")
        return lane_audio(lane, step, 960), False
    eng2 = U.MixaniProfortosis(bad, 2, n_steps=5)
    try:
        for _ in range(5):
            eng2.get()
        raise AssertionError("no error")
    except RuntimeError as e:
        assert isinstance(e.__cause__, ValueError)
    eng2.close()
    # Live: one lane, one bin per step, a queue of one step; pushed blocks of any size.
    x = as_f32(signals(24000)["onset"] + signals(24000)["noise"] * 0.2)
    eng, push = U.zontani_mixani()
    def feeder():
        rng = np.random.default_rng(5)
        i = 0
        while i < len(x):
            n = int(rng.integers(1, 700))
            push.push(x[i:i + n]); i += n
            time.sleep(0.0005)
        push.close()
    th = threading.Thread(target=feeder); th.start()
    live = [b.bins[0] for b in eng]
    th.join()
    st = eng.stats(); eng.close()
    offline = U.Koxleias(FS, 4.0).process(x)
    assert np.array_equal(np.concatenate(live), offline) and st["ahead_steps"] == 1 and st["max_queued_steps"] <= 1
    print(f"   live: {len(live)} one-bin steps equal the offline bins; queue never above 1 step")
    print(f"C5 ok: ordered, step-tagged, exact; empty-queue metric; adaptive capacity; shutdown "
          f"{time.perf_counter() - t0:.2f} s incl. live test; errors propagate")


# ------------------------------------------------------------------ C6

def test_c6_grid():
    x = as_f32(signals(19200)["chirp"] + signals(19200)["clicks"])
    c4, c1 = U.Koxleias(FS, 4.0), U.Koxleias(FS, 1.0, centroid=True)
    assert c4.bin_samples == 192 and c1.bin_samples == 48
    b4 = c4.process(x)
    b1, cen = c1.process(x)
    s = b1.reshape(-1, 4, c1.n_ch, 3).sum(1, dtype=np.float64)
    e = float(np.abs(s - b4).max() / np.abs(b4).max())
    assert e < 1e-6, e
    assert cen.min() >= 0 and cen.max() <= 1
    q = U.Koxleias(FS, 4.0, centroid=True).process(np.zeros(1920, np.float32))[1]
    assert np.allclose(q, 0.5, atol=1e-6)
    assert U.Koxleias(FS, 2.0).bin_samples == 96 and U.Koxleias(44100, 40.0).bin_samples == 1764
    for fs, g in ((44100, 4.0), (44100, 1.0), (FS, 4.01)):   # not a whole number of samples: rejected
        try:
            U.Koxleias(fs, g)
            raise AssertionError((fs, g))
        except ValueError as err:
            assert "whole number" in str(err), err
    # C ABI: passing centroid = NULL for some calls does not corrupt the centroids of later bins.
    cA, cB = U.Koxleias(FS, 4.0, centroid=True), U.Koxleias(FS, 4.0, centroid=True)
    wa = cA.process(x)[1]
    L, parts = cB._L, []
    for i0, i1, with_c in ((0, 100, False), (100, 4000, True), (4000, 4100, False), (4100, len(x), True)):
        seg = x[i0:i1]
        nb = cB.bins_for(len(seg))
        out = np.empty((nb, cB.n_ch, 3), np.float32)
        cen = np.empty_like(out) if with_c else None
        assert L.kc_process(cB._h, U._ptr(seg), len(seg), U._ptr(out), U._ptr(cen), nb) == nb
        parts.append(cen if with_c else np.full_like(out, np.nan))
    wb = np.concatenate(parts)
    ok = ~np.isnan(wb[:, 0, 0])
    assert ok.sum() > 50 and np.array_equal(wb[ok], wa[ok])
    print(f"C6 ok: four 1 ms bins sum to the 4 ms bin (rel {e:.0e}); centroids in [0, 1], 0.5 at rest, "
          "right also after calls without a centroid buffer; non-integer bins rejected")


if __name__ == "__main__":
    t0 = time.perf_counter()
    for f in (test_c4_lowpass, test_c2_chunked_equals_whole, test_c3_causality, test_c6_grid, test_c5_queue,
              test_c1_equivalence):
        f()
    print(f"all ok ({time.perf_counter() - t0:.0f} s)")
