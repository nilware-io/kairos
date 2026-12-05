# SPDX-License-Identifier: MIT
"""Υ7Α cochlea Γ tests. Run (GPU, under `heavy`): python test_upsilon7alpha_koxleias_gamma.py [--json OUT]

Synthetic signals only; no archive audio.
G1 design: 84 channels = CARFAC poles, unit gain at cf, tails of the truncated IIRs.
G2 Σ0 (κ): GPU float32 streaming (blocks 128, 480, 4096; random call sizes)
   vs CPU float64 whole-signal reference, 20 synthetic signals, < 1e-3 relative.
G3 Σ0 (μ) equivalence: streaming in random call sizes vs one whole-signal call
   on the same device and partition. The (μ) criterion < 1e-4 applies to float64
   only (Στεφ 5/12/2026 15:12); float64 is held to < 1e-10 here. float32 is
   reported (1-2e-4 at 100 dB accepted); its bounds below (< 1e-4 up to 90 dB,
   < 1e-3 for the 100 dB mixture and block 128 vs 4096) are regression guards,
   not the criterion.
G1b silence gives exactly the spontaneous rates; level of the IHC output for tones at cf.
G8 womb cutoff change: rejected inside a partial block, exact on block boundaries
   reached by odd call sizes.
G3b live CUDA-graph path == batched path (with womb switching); G4 causality; G5 1 ms grid (4 x 1 ms = 4 ms); G6 several streams = each alone;
G7 womb lowpass vs the CARFAC prefilter reference (cutoff jumps).
Relative error = max over bins, channels and classes of |a - b| / |b|; every
reference bin is >= the spontaneous floor (>= 1 expected spike), so it is defined.
"""

import json
import math
import sys
import time

import numpy as np
import torch

import upsilon7alpha_koxleias as K
import upsilon7alpha_koxleias_gamma as G

FS = 48000
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = "test:upsilon7alpha_koxleias_gamma:signals"


def pa(db_spl: float) -> float:
    """RMS pressure (Pa) of a level in dB SPL."""
    return G.P_REF * 10 ** (db_spl / 20)


def tone(f, db, t):
    return math.sqrt(2) * pa(db) * np.sin(2 * np.pi * f * t)


def colored(rng, n, exponent, db):
    """Noise with power spectrum ~ 1/f^exponent, scaled to `db` RMS."""
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    f[0] = f[1]
    x = np.fft.irfft(X / f ** (exponent / 2), n)
    return x / np.sqrt(np.mean(x ** 2)) * pa(db)


def signals(seconds: float = 2.0) -> dict:
    """20 synthetic signals in Pa (levels 40-100 dB SPL)."""
    n = int(seconds * FS)
    t = np.arange(n) / FS
    rng = K.rng_for(SEED)
    clicks = np.zeros(n)
    clicks[::480] = 0.5
    one_click = np.zeros(n)
    one_click[int(0.5 * FS)] = 1.0
    f0, f1 = 50.0, 20000.0
    k = math.log(f1 / f0) / t[-1]
    logchirp = math.sqrt(2) * pa(65) * np.sin(2 * np.pi * f0 * (np.exp(k * t) - 1) / k)
    linchirp = math.sqrt(2) * pa(60) * np.sin(2 * np.pi * (100 * t + 0.5 * (15000 / t[-1]) * t ** 2))
    gate = (np.floor(t / 0.05) % 2 == 0).astype(float)                       # 50 ms on / 50 ms off
    harm = sum(np.sin(2 * np.pi * 150 * h * t + rng.uniform(0, 2 * np.pi)) for h in range(1, 21))
    harm = harm / np.sqrt(np.mean(harm ** 2)) * pa(70)
    nb_gate = (np.floor(t / 0.13) % 3 == 0).astype(float)
    step = colored(rng, n, 0, 90) * (t >= 0.7)
    return {
        "silence": np.zeros(n),
        "tone100_60dB": tone(100, 60, t),
        "tone1k_40dB": tone(1000, 40, t),
        "tone1k_80dB": tone(1000, 80, t),
        "tone4k_70dB": tone(4000, 70, t),
        "tone12k_60dB": tone(12000, 60, t),
        "tone40_70dB": tone(40.4, 70, t),
        "white_60dB": colored(rng, n, 0, 60),
        "pink_70dB": colored(rng, n, 1, 70),
        "brown_50dB": colored(rng, n, 2, 50),
        "clicks100Hz": clicks,
        "one_click": one_click,
        "logchirp_65dB": logchirp,
        "linchirp_60dB": linchirp,
        "am2k_70dB": tone(2000, 70, t) * (1 + 0.8 * np.sin(2 * np.pi * 4 * t)) / 1.8,
        "bursts500_75dB": tone(500, 75, t) * gate,
        "harmonic150_70dB": harm,
        "noisebursts_65dB": colored(rng, n, 0, 65) * nb_gate,
        "noise_onset_90dB": step,
        "loud_mix_100dB": tone(700, 100, t) + tone(3100, 90, t) + colored(rng, n, 0, 70),
    }


def rel_err(a, b) -> float:
    m = min(len(a), len(b))
    return float(np.max(np.abs(np.asarray(a[:m], np.float64) - b[:m]) / np.abs(b[:m]))) if m else 0.0


def stream(x, block, splits_seed=None, dtype=torch.float32, device=DEV, grid_ms=4.0, k=None):
    """Feed x through a fresh Γ in calls of random size (or one call)."""
    k = k or G.KoxleiasGamma(block=block, device=device, dtype=dtype, grid_ms=grid_ms)
    xt = torch.as_tensor(np.asarray(x, np.float32 if dtype == torch.float32 else np.float64))
    if splits_seed is None:
        return k.process(xt).cpu().numpy()
    rng = K.rng_for(f"test:gamma:splits:{splits_seed}")
    outs, i = [], 0
    while i < len(x):
        m = int(rng.integers(1, 4 * block + 2000))
        outs.append(k.process(xt[i:i + m]).cpu().numpy())
        i += m
    return np.concatenate(outs)


RESULTS: dict = {"device": DEV, "gpu": torch.cuda.get_device_name(0) if DEV == "cuda" else None}


def g1_design():
    cfs = G.pole_freqs()
    k = K.Koxleias(syn=False)
    assert len(cfs) == 84 and np.array_equal(cfs.astype(np.float32), k.pole_freqs), "CF != CARFAC poles"
    taps = G.gammatone_taps(cfs)
    assert taps.shape == (84, 5520)
    H = np.array([abs(np.sum(h * np.exp(-2j * np.pi * cf * np.arange(len(h)) / FS))) for h, cf in zip(taps, cfs)])
    assert np.allclose(H, 1, atol=1e-12)
    # envelope tail at 115 ms relative to its peak, lowest channel
    env = np.abs(taps[-1])
    tail_gt = float(env[-48:].max() / env.max())
    p = G.ParametroiGamma()
    ihc_full = G.impulse_response(G.ihc_sos(p), 4000)
    ihc_tail = float(np.abs(ihc_full[int(p.ihc_ms * FS / 1000):]).max() / np.abs(ihc_full).max())
    womb_full = G.impulse_response(G.womb_sos(500.0), 8000)
    womb_tail = float(np.abs(womb_full[G.KoxleiasGamma(device="cpu", dtype=torch.float64, mitra=True).womb_len:]).max()
                      / np.abs(womb_full).max())
    assert ihc_tail < 1e-10 and womb_tail < 1e-15
    RESULTS["G1"] = {"n_ch": 84, "cf_min_hz": float(cfs.min()), "cf_max_hz": float(cfs.max()), "taps": 5520,
                     "gammatone_tail_rel_lowest_cf": tail_gt, "ihc_tail_rel": ihc_tail, "womb500_tail_rel": womb_tail}
    print("G1 ok", RESULTS["G1"])


def g1b_levels():
    """Silence = spontaneous rates (floor rescaling); IHC output level vs tone level at cf (CPU float64)."""
    p = G.ParametroiGamma()
    cfs = G.pole_freqs()
    b = 192
    want = np.array([n / FS * b * sp for n, sp in zip(p.n_fibers, p.spont_rates)])
    ref = G.reference_bins(np.zeros(9600))
    k = G.KoxleiasGamma(device=DEV)
    st = k.process(torch.zeros(9600)).cpu().numpy()
    e_ref = float(np.abs(ref / want - 1).max())
    e_st = float(np.abs(st / want - 1).max())
    assert e_ref < 1e-12 and e_st < 1e-6, (e_ref, e_st)
    # IHC output for a 60 dB SPL tone at cf, 0.2 s, last 100 ms: mean and peak level re the tone level
    from scipy.signal import fftconvolve, sosfilt
    taps = G.gammatone_taps(cfs)
    sos = G.ihc_sos(p)
    lv = {}
    for c in (83, 60, 40, 30, 20, 0):
        t = np.arange(9600) / FS
        x = pa(60.0) * math.sqrt(2) * np.sin(2 * np.pi * cfs[c] * t)
        g = fftconvolve(x, taps[c])[:len(x)]
        y = sosfilt(sos, np.maximum(g, 0))[4800:]
        lv[f"{cfs[c]:.0f}"] = {"mean_db_re_tone": float(20 * np.log10(y.mean() / pa(60.0))),
                               "peak_db_re_tone": float(20 * np.log10(y.max() / pa(60.0)))}
    s0 = G.floor_sigmoid(p)
    RESULTS["G1b"] = {"silence_rel_err_ref": e_ref, "silence_rel_err_stream": e_st,
                      "floor_sigmoid": s0, "ihc_level_60dB_tone_at_cf": lv}
    print("G1b ok", RESULTS["G1b"])


def g2_equivalence():
    sig = signals()
    rows = {}
    t0 = time.time()
    for name, x in sig.items():
        ref = G.reference_bins(x)
        row = {}
        for block in (128, 480, 4096):
            out = stream(x, block, splits_seed=f"{name}:{block}")
            # input that does not fill a block waits for the next call (no flush)
            assert out.shape == ((len(x) // block * block) // 192, 84, 3), (out.shape, ref.shape)
            row[block] = rel_err(out, ref)
        row["ref_max"] = float(ref.max())
        rows[name] = row
    worst = max(max(r[b] for b in (128, 480, 4096)) for r in rows.values())
    RESULTS["G2"] = {"signals": rows, "worst": worst, "criterion": 1e-3, "seconds": time.time() - t0}
    for name, r in rows.items():
        print(f"  {name:18s} 128 {r[128]:.2e}  480 {r[480]:.2e}  4096 {r[4096]:.2e}  max bin {r['ref_max']:.1f}")
    assert worst < 1e-3, worst
    print(f"G2 ok: worst relative error {worst:.2e} (< 1e-3)")


def g3_stream_vs_whole():
    """Σ0 (μ): streaming (random call sizes) vs one whole-signal call, same block.

    float64 on the GPU checks the state handling (must be round-off only,
    < 1e-10); float32 differs by GPU round-off, because batched FFT/GEMM
    kernels change with the number of blocks per call (reported per signal;
    the < 1e-4 criterion is float64 only, Στεφ 15:12; the float32 bounds
    < 1e-4 up to 90 dB SPL and < 1e-3 for the 100 dB mixture are regression guards)."""
    sig = signals()
    f64 = max(rel_err(stream(x, b, splits_seed=f"g3d:{n}:{b}", dtype=torch.float64), stream(x, b, dtype=torch.float64))
              for n, x in sig.items() for b in (128, 480))
    f32 = {n: max(rel_err(stream(x, b, splits_seed=f"g3:{n}:{b}"), stream(x, b)) for b in (128, 480))
           for n, x in sig.items()}
    cross = max(rel_err(stream(x, 128, splits_seed=f"g3x:{n}"), stream(x, 4096)) for n, x in sig.items())
    worst_le90 = max(v for n, v in f32.items() if n != "loud_mix_100dB")
    RESULTS["G3"] = {"float64_split_vs_one_call": f64, "float32_split_vs_one_call": f32,
                     "float32_worst_up_to_90dB": worst_le90, "float32_block128_vs_block4096": cross}
    print("G3", {k: v for k, v in RESULTS["G3"].items() if k != "float32_split_vs_one_call"},
          "100 dB mix:", f32["loud_mix_100dB"])
    assert f64 < 1e-10 and worst_le90 < 1e-4 and f32["loud_mix_100dB"] < 1e-3 and cross < 1e-3, RESULTS["G3"]
    print("G3 ok")


def g3b_graph():
    """Live CUDA-graph path == batched path (blocks 128 and 480, womb switching)."""
    if DEV != "cuda":
        print("G3b skipped (no GPU)")
        return
    x = signals()["pink_70dB"]
    worst = 0.0
    for block in (128, 480):
        a = G.KoxleiasGamma(block=block, device=DEV, mitra=True, graph=True)
        b = G.KoxleiasGamma(block=block, device=DEV, mitra=True)
        oa, ob = [], []
        for j, (s0, f) in enumerate([(0, None), (9600, 1000.0), (19200, 3000.0), (28800, None), (38400, 700.0)]):
            s1 = [9600, 19200, 28800, 38400, len(x)][j]
            for k, o in ((a, oa), (b, ob)):
                k.set_lowpass(f)
                o.append(k.process(torch.as_tensor(x[s0:s1].astype(np.float32))).cpu().numpy())
        worst = max(worst, rel_err(np.concatenate(oa), np.concatenate(ob)))
    RESULTS["G3b"] = {"graph_vs_batched": worst}
    assert worst < 1e-4, worst
    print("G3b ok", worst)


def g4_causality():
    x = signals()["pink_70dB"]
    a = stream(x, 128)
    y = x.copy()
    m = 50_000
    y[m:] += K.rng_for("g4").standard_normal(len(x) - m) * 0.5
    b = stream(y, 128)
    first = m // 192
    assert np.array_equal(a[:first], b[:first]) and not np.array_equal(a[first], b[first])
    RESULTS["G4"] = {"bins_identical_before_change": first}
    print("G4 ok")


def g5_grid_1ms():
    x = signals()["bursts500_75dB"]
    a4 = stream(x, 480, grid_ms=4.0)
    a1 = stream(x, 480, grid_ms=1.0)
    s = a1[: 4 * len(a4)].reshape(len(a4), 4, 84, 3).sum(1)
    e = rel_err(s, a4)
    ref1 = G.reference_bins(x, grid_ms=1.0)
    e1 = rel_err(a1, ref1)
    try:
        G.KoxleiasGamma(fs=44100, grid_ms=1.0, device="cpu")
        raise AssertionError("non-integer bin accepted")
    except ValueError:
        pass
    RESULTS["G5"] = {"sum4x1ms_vs_4ms": e, "grid1ms_vs_ref": e1, "bin_samples_1ms": 48}
    assert e < 1e-5 and e1 < 1e-3
    print("G5 ok", RESULTS["G5"])


def g6_streams():
    sig = signals()
    names = ["white_60dB", "tone1k_80dB", "silence"]
    X = np.stack([sig[n] for n in names]).astype(np.float32)
    k = G.KoxleiasGamma(n_streams=3, block=480, device=DEV)
    out = k.process(torch.as_tensor(X)).cpu().numpy()
    e = max(rel_err(out[i], stream(sig[n], 480)) for i, n in enumerate(names))
    RESULTS["G6"] = {"multi_vs_single": e}
    assert e < 1e-5
    print("G6 ok", e)


def g7_womb():
    x = signals()["white_60dB"]
    B = 480
    jumps = [(0, 2000.0), (9600, 500.0), (24000, None), (33600, 22000.0), (48000, 1200.0), (72000, 8000.0)]
    k = G.KoxleiasGamma(block=B, device=DEV, mitra=True)
    outs = []
    bounds = [s for s, _ in jumps] + [len(x)]
    for (s0, f), s1 in zip(jumps, bounds[1:]):
        k.set_lowpass(f)
        outs.append(k.process(torch.as_tensor(x[s0:s1].astype(np.float32))).cpu().numpy())
    out = np.concatenate(outs)
    xw = K.prefilter_ref(x, [(s, f if f is None or f < FS / 2 else None) for s, f in jumps])
    ref = G.reference_bins(xw)
    e = rel_err(out, ref)
    RESULTS["G7"] = {"womb_jumps_vs_prefilter_ref": e}
    assert e < 1e-3
    try:
        G.KoxleiasGamma(device="cpu").set_lowpass(1000.0)
        raise AssertionError("womb without mitra=True accepted")
    except RuntimeError:
        pass
    print("G7 ok", e)


def g8_womb_unaligned():
    x = signals()["pink_70dB"].astype(np.float32)
    B = 480
    k = G.KoxleiasGamma(block=B, device=DEV, mitra=True)
    k.process(torch.as_tensor(x[:1000]))
    try:
        k.set_lowpass(1000.0)
        raise AssertionError("cutoff change inside a partial block accepted")
    except RuntimeError:
        pass
    k.set_lowpass(None)                                              # no change: allowed
    # block boundaries (9600, 24000) reached through odd call sizes
    k = G.KoxleiasGamma(block=B, device=DEV, mitra=True)
    rng = K.rng_for("test:gamma:g8")
    outs, pos = [], 0
    for s1, f in ((9600, 1500.0), (24000, 600.0), (len(x), None)):
        while pos < s1:
            n = min(s1 - pos, int(rng.integers(1, 1700)))
            outs.append(k.process(torch.as_tensor(x[pos:pos + n])).cpu().numpy())
            pos += n
        assert k.pending_samples == 0
        k.set_lowpass(f)
    out = np.concatenate(outs)
    xw = K.prefilter_ref(x.astype(np.float64), [(0, None), (9600, 1500.0), (24000, 600.0)])
    e = rel_err(out, G.reference_bins(xw)[:len(out)])
    RESULTS["G8"] = {"womb_odd_calls_vs_ref": e}
    assert e < 1e-3, e
    print("G8 ok", e)


def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for f in (g1_design, g1b_levels, g2_equivalence, g3_stream_vs_whole, g3b_graph, g4_causality, g5_grid_1ms,
              g6_streams, g7_womb, g8_womb_unaligned):
        f()
    RESULTS["seconds"] = time.time() - t0
    print(f"all ok ({RESULTS['seconds']:.0f} s)")
    if "--json" in sys.argv:
        with open(sys.argv[sys.argv.index("--json") + 1], "w") as fh:
            json.dump(RESULTS, fh, indent=1, default=str)


if __name__ == "__main__":
    main()
