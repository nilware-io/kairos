# SPDX-License-Identifier: MIT
"""Υ7Α streaming cochlea: CARFAC v3 with the 3-class synapse, in C++, at run time.

Στεφ's decisions (5/12/2026): CARFAC is computed while training runs, on the
CPU, in C++, and is never stored on disk. The grid is configurable (4 ms now,
1 ms later); the bin length in samples is round(grid_ms * fs / 1000).

Pieces (design note: docs/design/upsilon7alpha-koxleias-roi-2026-12-05.md):

- `Koxleias`: ctypes binding of koxleias/build/<hash>/libkairos_koxleias*.so (C ABI in
  koxleias/kairos_koxleias.h). One instance = one causal stream with persistent
  state: create / process(samples) -> bins / reset. Output per bin: expected
  spikes per channel and fibre class (n_ch x 3), optionally the sub-bin
  centroid. Per-sample rates are never returned or stored.
- Womb lowpass: causal 4th-order Butterworth (two biquads, designed here in
  numpy by the bilinear transform; the per-sample recursion runs inside the C++
  library, before the cochlea, with state carried across chunks).
  `ProgrammaMitras.cutoff(step)` is deterministic: log-linear 500 Hz -> 22 kHz
  over W steps, then off. `sosfilt_ref` is a slow numpy reference for tests.
- `MixaniProfortosis`: producer threads (the C++ call releases the GIL) run one
  cochlea per lane ahead of the consumer. Every chunk is tagged with the
  training step that will consume it, and the womb cutoff is that step's
  value. Capacity is in wall-clock seconds of consumption (default 10 s),
  converted to steps from the measured consumer period. Delivery is in step
  order; `stats()` counts how often the consumer found the next step not ready.
- Live mode (`MixaniProfortosis(..., live=True)` with a `PigiOthisis`): the same
  engine with one lane and a queue of one step of one bin.

Only synthetic signals are used in this step (tests and benchmarks).
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import logging
import math
import os
import platform
import shutil
import subprocess
import threading
import time
import warnings
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
SRC_DIR = HERE / "koxleias"
BUILD_ROOT = SRC_DIR / "build"
SOURCES = ("kairos_koxleias.cc", "kairos_koxleias.h", "carfac_v3.h", "build.sh")
LIB_NAMES = {"f32": "libkairos_koxleias.so", "f64": "libkairos_koxleias_f64.so"}
KC_CENTROID = 1
N_CLASSES = 3
FS = 48000

WOMB_F_START = 500.0
WOMB_F_END = 22000.0
WOMB_RAND_SEED = "20261205:upsilon7alpha:womb-rand"
AUG_SEED_PREFIX = "20261205:upsilon7alpha:aug:"


# ---------------------------------------------------------------- C library

class Params(ctypes.Structure):
    """Mirror of kc::Params (koxleias/carfac_v3.h); defaults come from the C++."""
    _fields_ = [(n, ctypes.c_double) for n in (
        "velocity_scale", "v_offset", "min_zeta", "max_zeta", "first_pole_theta", "zero_ratio",
        "high_f_damping_compression", "erb_per_step", "min_pole_hz", "erb_break_freq", "erb_q",
        "ac_corner_hz", "high_f_factor", "ihc_tau_lpf", "ihc_tau1_out", "ihc_tau1_in",
        "ihc_tau2_out", "ihc_tau2_in")] + [
        ("do_syn", ctypes.c_int),
        ("syn_n_fibers", ctypes.c_double * 3),
        ("syn_spont_rates", ctypes.c_double * 3),
        ("syn_sat_rate", ctypes.c_double),
        ("syn_sat_reservoir", ctypes.c_double),
        ("syn_v_width", ctypes.c_double),
        ("syn_tau_lpf", ctypes.c_double),
        ("syn_reservoir_tau", ctypes.c_double),
        ("syn_agc_weights", ctypes.c_double * 3),
        ("agc_n_stages", ctypes.c_int),
        ("agc_time_constants", ctypes.c_double * 8),
        ("agc_stage_gain", ctypes.c_double),
        ("agc_decimation", ctypes.c_int * 8),
        ("agc1_scales", ctypes.c_double * 8),
        ("agc2_scales", ctypes.c_double * 8),
    ]


_libs: dict = {}
_lib_lock = threading.Lock()


def _cpu_key() -> str:
    """CPU identity for -march=native builds (a library built for one CPU may
    crash with SIGILL on another): the cpuinfo flags line, else the platform."""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("flags"):
                return line
    except OSError:
        pass
    return platform.machine() + platform.processor()


def lib_dir() -> Path:
    """Build directory keyed on the sources, the compiler and the CPU flags."""
    h = hashlib.sha256()
    for n in SOURCES:
        h.update(n.encode() + b"\0" + (SRC_DIR / n).read_bytes())
    h.update(os.environ.get("CXX", "g++").encode() + _cpu_key().encode())
    return BUILD_ROOT / h.hexdigest()[:16]


def build(force: bool = False) -> Path:
    """Compile the shared libraries (koxleias/build.sh) unless an up-to-date
    build for these sources and this CPU exists. Concurrent callers
    (processes, DataLoader workers) serialise on a file lock; the build goes
    to a temporary directory that is renamed into place."""
    d = lib_dir()
    if not force and all((d / n).exists() for n in LIB_NAMES.values()):
        return d
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    with open(BUILD_ROOT / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not force and all((d / n).exists() for n in LIB_NAMES.values()):
            return d
        tmp = BUILD_ROOT / f".tmp-{os.getpid()}-{threading.get_ident()}"
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["bash", str(SRC_DIR / "build.sh"), str(tmp)], check=True)
        shutil.rmtree(d, ignore_errors=True)
        os.rename(tmp, d)
    return d


def lib(precision: str = "f32") -> ctypes.CDLL:
    with _lib_lock:
        if precision in _libs:
            return _libs[precision]
        L = ctypes.CDLL(str(build() / LIB_NAMES[precision]))
        P, H = ctypes.c_void_p, ctypes.c_void_p
        sig = {
            "kc_params_size": (ctypes.c_int, []), "kc_real_size": (ctypes.c_int, []),
            "kc_default_params": (None, [P]), "kc_last_error": (ctypes.c_char_p, []),
            "kc_create": (H, [ctypes.c_double, ctypes.c_double, P, ctypes.c_int]),
            "kc_destroy": (None, [H]), "kc_reset": (None, [H]),
            "kc_num_channels": (ctypes.c_int, [H]), "kc_num_classes": (ctypes.c_int, [H]),
            "kc_bin_samples": (ctypes.c_int, [H]), "kc_pending_samples": (ctypes.c_long, [H]),
            "kc_pole_freqs": (None, [H, P]),
            "kc_set_prefilter": (ctypes.c_int, [H, P, ctypes.c_int]),
            "kc_bins_for": (ctypes.c_long, [H, ctypes.c_long]),
            "kc_process": (ctypes.c_long, [H, P, ctypes.c_long, P, P, ctypes.c_long]),
        }
        for name, (res, args) in sig.items():
            f = getattr(L, name)
            f.restype, f.argtypes = res, args
        if L.kc_params_size() != ctypes.sizeof(Params):
            raise RuntimeError(f"Params layout mismatch: C {L.kc_params_size()} vs ctypes {ctypes.sizeof(Params)}")
        _libs[precision] = L
        return L


def default_params(precision: str = "f32") -> Params:
    p = Params()
    lib(precision).kc_default_params(ctypes.byref(p))
    return p


def _ptr(a: Optional[np.ndarray]):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


class Koxleias:
    """One causal cochlea stream (prefilter -> CARFAC v3 + synapse -> bins).

    process(x) returns float32 bins of shape (n_bins, n_ch, n_cls) with
    n_cls = 3 (synapse) or 1 (syn=False, binned IHC output); with
    centroid=True it returns (bins, centroids) of the same shape.
    """

    def __init__(self, fs: float = FS, grid_ms: float = 4.0, syn: bool = True, centroid: bool = False,
                 precision: str = "f32", params: Optional[dict] = None):
        self._L = lib(precision)
        p = default_params(precision)
        p.do_syn = int(bool(syn))
        for k, v in (params or {}).items():
            if not hasattr(p, k):
                raise KeyError(k)
            cur = getattr(p, k)
            if isinstance(cur, ctypes.Array):
                for i, x in enumerate(v):
                    cur[i] = x
            else:
                setattr(p, k, v)
        self._h = self._L.kc_create(float(fs), float(grid_ms), ctypes.byref(p), KC_CENTROID if centroid else 0)
        if not self._h:
            raise ValueError(self._L.kc_last_error().decode())
        self.fs, self.grid_ms, self.centroid, self.precision = fs, grid_ms, centroid, precision
        self.n_ch = self._L.kc_num_channels(self._h)
        self.n_cls = self._L.kc_num_classes(self._h)
        self.bin_samples = self._L.kc_bin_samples(self._h)
        pf = np.zeros(self.n_ch, np.float32)
        self._L.kc_pole_freqs(self._h, _ptr(pf))
        self.pole_freqs = pf
        self.cutoff_hz: Optional[float] = None

    def set_lowpass(self, cutoff_hz: Optional[float]) -> None:
        """Womb lowpass for the following samples; None = off (identity).

        A cutoff at or above Nyquist is treated as off (nothing to remove;
        e.g. the late womb cutoffs at fs < 44 kHz). A new cutoff is
        warm-started in C++ over the last 40 ms of input (no transient at
        jumps; see kc_set_prefilter)."""
        if cutoff_hz is not None and cutoff_hz >= self.fs / 2:
            cutoff_hz = None
        sos = None if cutoff_hz is None else butter4_lowpass_sos(cutoff_hz, self.fs)
        self.set_prefilter(sos)
        self.cutoff_hz = cutoff_hz

    def set_prefilter(self, sos: Optional[np.ndarray]) -> None:
        if sos is None:
            rc = self._L.kc_set_prefilter(self._h, None, 0)
        else:
            sos = np.ascontiguousarray(sos, dtype=np.float64).reshape(-1, 6)
            rc = self._L.kc_set_prefilter(self._h, _ptr(sos), len(sos))
        if rc != 0:
            raise ValueError("bad prefilter")

    @property
    def pending_samples(self) -> int:
        return self._L.kc_pending_samples(self._h)

    def bins_for(self, n: int) -> int:
        return self._L.kc_bins_for(self._h, n)

    def process(self, x: np.ndarray):
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
        nb = self.bins_for(len(x))
        out = np.empty((nb, self.n_ch, self.n_cls), np.float32)
        cen = np.empty_like(out) if self.centroid else None
        got = self._L.kc_process(self._h, _ptr(x), len(x), _ptr(out), _ptr(cen), nb)
        assert got == nb, (got, nb)
        return (out, cen) if self.centroid else out

    def reset(self) -> None:
        """Back to rest: model state, prefilter state and the open bin."""
        self._L.kc_reset(self._h)

    def close(self) -> None:
        if getattr(self, "_h", None):
            self._L.kc_destroy(self._h)
            self._h = None

    __del__ = close


# ---------------------------------------------------------------- womb lowpass

def butter4_lowpass_sos(cutoff_hz: float, fs: float = FS) -> np.ndarray:
    """Causal 4th-order Butterworth lowpass as 2 biquads [b0 b1 b2 a0 a1 a2].

    Bilinear transform with prewarping at the cutoff (each section is the
    RBJ lowpass with the Butterworth Q of one pole pair), so |H| = -3.01 dB
    exactly at cutoff_hz and the response is maximally flat.
    """
    if not 0 < cutoff_hz < fs / 2:
        raise ValueError(cutoff_hz)
    w0 = 2 * math.pi * cutoff_hz / fs
    cw, sw = math.cos(w0), math.sin(w0)
    rows = []
    for k in (1, 2):
        q = 1 / (2 * math.cos(math.pi * (2 * k - 1) / 8))   # 0.5412, 1.3066
        alpha = sw / (2 * q)
        rows.append([(1 - cw) / 2, 1 - cw, (1 - cw) / 2, 1 + alpha, -2 * cw, 1 - alpha])
    sos = np.array(rows)
    return sos / sos[:, 3:4]


PREFILTER_WARMUP_MS = 40.0   # kWarmupMs in kairos_koxleias.cc


def prefilter_ref(x: np.ndarray, cutoffs: list, fs: float = FS) -> np.ndarray:
    """Numpy reference of the C++ womb prefilter for a stream whose cutoff
    changes at chunk boundaries: cutoffs = [(start_sample, cutoff_hz | None)].
    Each chunk is the input filtered with that chunk's cutoff from zero state,
    starting PREFILTER_WARMUP_MS before the chunk (or at sample 0)."""
    H = int(round(PREFILTER_WARMUP_MS * fs / 1000))
    y = np.array(x, np.float64)
    bounds = [s for s, _ in cutoffs] + [len(x)]
    for (s0, f), s1 in zip(cutoffs, bounds[1:]):
        if f is None:
            continue
        w = max(0, s0 - H)
        ys, _ = sosfilt_ref(butter4_lowpass_sos(f, fs), np.asarray(x[w:s1], np.float64))
        y[s0:s1] = ys[s0 - w:]
    return y


def sosfilt_ref(sos: np.ndarray, x: np.ndarray, zi: Optional[np.ndarray] = None):
    """Slow numpy reference of the C++ prefilter (transposed direct form II).

    Returns (y, zf); zi/zf have shape (n_sections, 2)."""
    sos = np.asarray(sos, np.float64).reshape(-1, 6)
    z = np.zeros((len(sos), 2)) if zi is None else np.array(zi, np.float64)
    y = np.array(x, np.float64)
    for s, (b0, b1, b2, a0, a1, a2) in enumerate(sos):
        b0, b1, b2, a1, a2 = b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0
        s1, s2 = z[s]
        for i in range(len(y)):
            v = y[i]
            o = b0 * v + s1
            s1 = b1 * v - a1 * o + s2
            s2 = b2 * v - a2 * o
            y[i] = o
        z[s] = s1, s2
    return y, z


def sos_response(sos: np.ndarray, freqs_hz: np.ndarray, fs: float = FS) -> np.ndarray:
    """Complex frequency response of a biquad cascade."""
    z = np.exp(-1j * 2 * np.pi * np.asarray(freqs_hz, np.float64) / fs)
    h = np.ones_like(z)
    for b0, b1, b2, a0, a1, a2 in np.asarray(sos).reshape(-1, 6):
        h *= (b0 + b1 * z + b2 * z * z) / (a0 + a1 * z + a2 * z * z)
    return h


def group_delay_s(sos: np.ndarray, freqs_hz: np.ndarray, fs: float = FS) -> np.ndarray:
    """Group delay (s) by numerical differentiation of the unwrapped phase."""
    f = np.asarray(freqs_hz, np.float64)
    df = 0.01
    ph = np.unwrap(np.angle(np.stack([sos_response(sos, f - df, fs), sos_response(sos, f + df, fs)])), axis=0)
    return -(ph[1] - ph[0]) / (2 * np.pi * 2 * df)


def seed_from(string: str) -> int:
    return int.from_bytes(hashlib.sha256(string.encode()).digest()[:8], "little")


def rng_for(string: str) -> np.random.Generator:
    """Deterministic generator from an RNG string (sha256 -> PCG64)."""
    return np.random.Generator(np.random.PCG64(seed_from(string)))


def aug_rng(clip: str) -> np.random.Generator:
    """Per-clip augmentation generator: `20261205:upsilon7alpha:aug:<clip>`."""
    return rng_for(AUG_SEED_PREFIX + clip)


@dataclass(frozen=True)
class ProgrammaMitras:
    """Womb cutoff as a pure function of the training step that consumes the audio.

    ordered (M-συν / M-καθ): f(s) = f0 * (f1/f0) ** (s / (W - 1)) for
    0 <= s < W (so f(0) = 500 Hz and f(W-1) = 22 kHz; W = 1 gives 500 Hz),
    then None (off). random (M-τυχ): the same W cutoffs in a fixed random order
    (permutation from `20261205:upsilon7alpha:womb-rand`), then None.
    W = 0 disables the womb (M0).
    """
    W: int
    f_start: float = WOMB_F_START
    f_end: float = WOMB_F_END
    mode: str = "ordered"
    _perm: Optional[np.ndarray] = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if self.mode not in ("ordered", "random"):
            raise ValueError(self.mode)
        if self.mode == "random" and self.W > 0:
            object.__setattr__(self, "_perm", rng_for(WOMB_RAND_SEED).permutation(self.W))

    def cutoff(self, step: int) -> Optional[float]:
        if step < 0 or step >= self.W:
            return None
        k = int(self._perm[step]) if self.mode == "random" else step
        return self.f_start * (self.f_end / self.f_start) ** (k / max(1, self.W - 1))


# ---------------------------------------------------------------- prefetch engine

@dataclass
class Desmi:
    step: int                          # training step that consumes this batch
    cutoff_hz: Optional[float]         # womb cutoff used for every lane
    bins: list                         # per lane: (n_bins, n_ch, n_cls) array
    centroids: Optional[list]
    resets: list                       # per lane: cochlea reset before this chunk
    produced_step_cutoffs: list        # per lane: cutoff the producer applied (audit)

    def stacked(self) -> np.ndarray:
        return np.stack(self.bins)


# A source returns, for (lane, step), (audio float32 1-D, reset) or None at
# the end of the lane. It is called from producer threads, one thread per lane
# at a time, steps in increasing order; different lanes may be called
# concurrently.
Source = Callable[[int, int], Optional[tuple]]


class PigiOthisis:
    """Live input: audio blocks of any size are pushed; each step takes `chunk` samples."""

    def __init__(self, chunk: int):
        self.chunk = chunk
        self._buf: list = []
        self._n = 0
        self._closed = False
        self._cv = threading.Condition()

    def push(self, x: np.ndarray) -> None:
        with self._cv:
            self._buf.append(np.asarray(x, np.float32).reshape(-1))
            self._n += len(self._buf[-1])
            self._cv.notify_all()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def __call__(self, lane: int, step: int):
        with self._cv:
            while self._n < self.chunk and not self._closed:
                self._cv.wait()
            if self._n < self.chunk:
                return None
            data = np.concatenate(self._buf)
            out, rest = data[:self.chunk], data[self.chunk:]
            self._buf = [rest] if len(rest) else []
            self._n = len(rest)
            return out, step == 0


def _notify(cv: threading.Condition) -> None:
    with cv:
        cv.notify_all()


def _worker(wref, cv: threading.Condition, lanes: list, step: int) -> None:
    """Producer loop. Holds the engine only weakly while waiting, so an engine
    dropped without close() is collected (its finaliser wakes this thread,
    which then exits, and the koxlies are freed)."""
    while True:
        eng = wref()
        if eng is None:
            return
        with cv:
            if eng._stop or (eng.end_step is not None and step >= eng.end_step):
                return
            if eng._blocked(step):
                del eng
                cv.wait(0.5)
                continue
        if not eng._produce(lanes, step):
            return
        del eng
        step += 1


class MixaniProfortosis:
    """Producer threads run koxlies ahead of the consumer; step-tagged, ordered delivery.

    source(lane, step) -> (audio, reset) | None.  get() returns the Desmi of
    the next step (start_step, start_step+1, ...) and raises StopIteration
    at the end. Capacity: producers stay at most `ahead_steps` steps ahead of
    the consumer, where ahead_steps = ceil(ahead_seconds / consumer period),
    the period being measured between get() calls excluding the time spent
    waiting inside get() (i.e. the consumer's own compute time per step),
    clamped to [1, max_ahead_steps]; with max_queue_bytes, producers also stop
    while the bytes actually queued reach that cap (one step is always allowed).

    Chunks must be whole bins (len(audio) % bin_samples == 0), so every step
    has the same number of bins per lane and no partial bin is lost at a clip
    reset; pad clip tails to a whole bin in the source.

    Resume: with start_step > 0 every lane's cochlea starts from rest. Bins
    then equal an uninterrupted run only if the source restarts each lane at a
    clip boundary (reset=True); otherwise a warning is issued and the first
    step is reported as a reset (Desmi.resets), because it is one.

    GPU-wait metric: stats() n_empty / n_get (all gets) and n_empty_steady /
    n_get_steady (after the first warmup_gets gets, which are dominated by
    start-up); with log_every > 0 the stats are logged every log_every steps
    (log_fn, default logging.getLogger(__name__).info).
    """

    def __init__(self, source: Source, n_lanes: int, *, fs: float = FS, grid_ms: float = 4.0,
                 schedule: Optional[ProgrammaMitras] = None, start_step: int = 0, n_steps: Optional[int] = None,
                 workers: Optional[int] = None, ahead_seconds: float = 10.0, initial_step_seconds: float = 0.1,
                 max_ahead_steps: int = 100000, max_queue_bytes: Optional[int] = None,
                 out_dtype=np.float32, centroid: bool = False, precision: str = "f32",
                 params: Optional[dict] = None, syn: bool = True, live: bool = False,
                 warmup_gets: int = 5, log_every: int = 0, log_fn: Optional[Callable[[str], None]] = None):
        self.source, self.n_lanes = source, n_lanes
        self.schedule = schedule
        self.start_step = start_step
        self.end_step = start_step + n_steps if n_steps is not None else None
        self.ahead_seconds = ahead_seconds
        self.max_ahead_steps = 1 if live else max_ahead_steps
        self.max_queue_bytes = max_queue_bytes
        self.out_dtype, self.centroid = out_dtype, centroid
        self.live = live
        self.warmup_gets, self.log_every = warmup_gets, log_every
        self.log_fn = log_fn or logging.getLogger(__name__).info
        n_workers = 1 if live else max(1, min(workers or n_lanes, n_lanes))
        self.koxlies = [Koxleias(fs, grid_ms, syn=syn, centroid=centroid, precision=precision, params=params)
                         for _ in range(n_lanes)]
        c0 = self.koxlies[0]
        self.bin_samples, self.n_ch, self.n_cls = c0.bin_samples, c0.n_ch, c0.n_cls
        self._fresh = set(range(n_lanes))     # lanes whose cochlea has not processed anything yet
        self._period = initial_step_seconds
        self._ahead = 1
        self._cv = threading.Condition()
        self._slots: dict = {}
        self._slot_bytes: dict = {}
        self._queued_bytes = 0
        self._next = start_step               # next step the consumer will take
        self._stop = False
        self._error: Optional[BaseException] = None
        self._last_get_end: Optional[float] = None
        self.n_get = self.n_empty = 0
        self.n_get_steady = self.n_empty_steady = 0
        self.wait_seconds = 0.0
        self.max_queued_steps = 0
        self.max_queued_bytes = 0
        self._ahead = self._compute_ahead()
        wref = weakref.ref(self)
        self._threads = [threading.Thread(target=_worker,
                                          args=(wref, self._cv, list(range(w, n_lanes, n_workers)), start_step),
                                          name=f"koxleias-{w}", daemon=True) for w in range(n_workers)]
        self._finalizer = weakref.finalize(self, _notify, self._cv)
        for t in self._threads:
            t.start()

    # -- capacity
    def _compute_ahead(self) -> int:
        a = math.ceil(self.ahead_seconds / max(self._period, 1e-6))
        return max(1, min(a, self.max_ahead_steps))

    def _blocked(self, step: int) -> bool:
        """Called with the lock held: must the producer of `step` wait?"""
        if step >= self._next + self._ahead:
            return True
        return (self.max_queue_bytes is not None and step > self._next
                and self._queued_bytes >= self.max_queue_bytes)

    @property
    def ahead_steps(self) -> int:
        return self._ahead

    # -- producers
    def _produce(self, lanes: list, step: int) -> bool:
        """Produces `step` for `lanes`; False at the end of a lane or on error."""
        try:
            cutoff = self.schedule.cutoff(step) if self.schedule is not None else None
            done, nbytes = {}, 0
            for lane in lanes:
                item = self.source(lane, step)
                if item is None:
                    with self._cv:
                        self.end_step = step if self.end_step is None else min(self.end_step, step)
                        self._cv.notify_all()
                    return False
                audio, reset = item
                audio = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
                if len(audio) % self.bin_samples:
                    raise ValueError(f"lane {lane} step {step}: chunk of {len(audio)} samples is not a whole "
                                     f"number of {self.bin_samples}-sample bins")
                c = self.koxlies[lane]
                if lane in self._fresh:
                    self._fresh.discard(lane)
                    if not reset and step > 0:
                        warnings.warn(f"MixaniProfortosis resumed at step {step} with reset=False on lane {lane}: "
                                      "the cochlea starts from rest, so bins differ from an uninterrupted run; "
                                      "restart lanes at a clip boundary", RuntimeWarning, stacklevel=2)
                    reset = True                # a fresh cochlea is at rest: this step is a reset
                if reset:
                    c.reset()
                if cutoff != c.cutoff_hz:
                    c.set_lowpass(cutoff)
                r = c.process(audio)
                b, cen = r if self.centroid else (r, None)
                b = b.astype(self.out_dtype, copy=False)
                cen = None if cen is None else cen.astype(self.out_dtype, copy=False)
                nbytes += b.nbytes + (0 if cen is None else cen.nbytes)
                done[lane] = (b, cen, bool(reset), c.cutoff_hz)
            with self._cv:
                slot = self._slots.setdefault(step, {})
                slot.update(done)
                self._slot_bytes[step] = self._slot_bytes.get(step, 0) + nbytes
                self._queued_bytes += nbytes
                self.max_queued_bytes = max(self.max_queued_bytes, self._queued_bytes)
                if len(slot) == self.n_lanes:
                    self.max_queued_steps = max(self.max_queued_steps,
                                                sum(len(s) == self.n_lanes for s in self._slots.values()))
                self._cv.notify_all()
            return True
        except BaseException as e:  # surfaced to the consumer
            with self._cv:
                self._error = e
                self._stop = True
                self._cv.notify_all()
            return False

    # -- consumer
    def get(self) -> Desmi:
        t0 = time.perf_counter()
        if self._last_get_end is not None:   # consumer compute time of the last step
            dt = t0 - self._last_get_end
            self._period = dt if self.n_get <= 1 else 0.8 * self._period + 0.2 * dt
        with self._cv:
            self._ahead = self._compute_ahead()
            self._cv.notify_all()
            step = self._next
            ready = lambda: len(self._slots.get(step, ())) == self.n_lanes
            ended = lambda: self.end_step is not None and step >= self.end_step
            empty = not ready() and not ended() and self._error is None
            if empty:
                while not ready() and not ended() and self._error is None and not self._stop:
                    self._cv.wait()
            if self._error is not None:
                raise RuntimeError("cochlea producer failed") from self._error
            if not ready():
                raise StopIteration
            slot = self._slots.pop(step)
            self._queued_bytes -= self._slot_bytes.pop(step, 0)
            self._next = step + 1
            self._cv.notify_all()
        t1 = time.perf_counter()
        self.wait_seconds += t1 - t0
        self.n_empty += empty
        if self.n_get >= self.warmup_gets:
            self.n_get_steady += 1
            self.n_empty_steady += empty
        self.n_get += 1
        self._last_get_end = t1
        if self.log_every and self.n_get % self.log_every == 0:
            st = self.stats()
            self.log_fn(f"cochlea queue: step {step}, empty {st['n_empty_steady']}/{st['n_get_steady']} "
                        f"after warm-up ({st['n_empty']}/{st['n_get']} all), wait {st['wait_seconds']:.2f} s, "
                        f"ahead {st['ahead_steps']} steps, queued {st['queued_steps']} steps "
                        f"{st['queued_bytes'] / 1e6:.1f} MB")
        lanes = [slot[i] for i in range(self.n_lanes)]
        return Desmi(step=step, cutoff_hz=self.schedule.cutoff(step) if self.schedule else None,
                     bins=[l[0] for l in lanes], centroids=[l[1] for l in lanes] if self.centroid else None,
                     resets=[l[2] for l in lanes], produced_step_cutoffs=[l[3] for l in lanes])

    def __iter__(self):
        while True:
            try:
                yield self.get()
            except StopIteration:
                return

    def stats(self) -> dict:
        """GPU-wait metric: n_empty / n_get is the fraction of steps whose batch was not
        ready; the *_steady counts exclude the first warmup_gets gets (start-up)."""
        with self._cv:
            queued = sum(len(s) == self.n_lanes for s in self._slots.values())
            qbytes = self._queued_bytes
        return {"n_get": self.n_get, "n_empty": self.n_empty,
                "empty_fraction": self.n_empty / max(1, self.n_get),
                "n_get_steady": self.n_get_steady, "n_empty_steady": self.n_empty_steady,
                "empty_fraction_steady": self.n_empty_steady / max(1, self.n_get_steady),
                "wait_seconds": self.wait_seconds, "consumer_period_s": self._period,
                "ahead_steps": self._ahead, "queued_steps": queued, "max_queued_steps": self.max_queued_steps,
                "queued_bytes": qbytes, "max_queued_bytes": self.max_queued_bytes}

    def close(self, timeout: float = 10.0) -> None:
        """Stops producers and joins them. A producer blocked inside source() is
        released only by the source itself (PigiOthisis.close() is called here)."""
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if hasattr(self.source, "close"):
            self.source.close()
        for t in self._threads:
            t.join(timeout)
        alive = [t.name for t in self._threads if t.is_alive()]
        if alive:
            raise RuntimeError(f"producers did not stop: {alive}")
        for c in self.koxlies:
            c.close()
        self._slots.clear()
        self._slot_bytes.clear()
        self._queued_bytes = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def zontani_mixani(fs: float = FS, grid_ms: float = 4.0, **kw) -> tuple:
    """Live demo: one lane, one bin per step, queue of one step. Returns (engine, push_source)."""
    c = Koxleias(fs, grid_ms)
    src = PigiOthisis(c.bin_samples)
    c.close()
    return MixaniProfortosis(src, 1, fs=fs, grid_ms=grid_ms, live=True, out_dtype=np.float32, **kw), src
