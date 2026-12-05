# SPDX-License-Identifier: MIT
"""Υ7Α cochlea Γ: frozen 4th-order FIR gammatone + IHC + 3 fibre classes, streaming on the GPU.

Design (v3 §2.6, "as v2" for the nerve; v2 §2 "Γ (gammatone)"):

- Channels: exactly the 84 CARFAC pole frequencies at 48 kHz (the float32
  values the CARFAC model itself uses, read from `upsilon7alpha_koxleias`).
- Gammatone: 4th-order FIR, g(t) = t^3 exp(-2 pi b ERB(cf) t) cos(2 pi cf t),
  b = 1.019, ERB = 24.7 (4.37 cf/kHz + 1) (Glasberg & Moore), causal, length
  `response_ms` (115 ms = 5520 taps at 48 kHz), unit gain at cf.
- IHC: half-wave rectification, then a 3 kHz lowpass (Butterworth order 7 by
  default; v2 gives only the cutoff, the order is a session choice). The IIR
  is applied as its impulse response truncated at `ihc_ms` (8 ms: tail
  < 1e-12 of the peak), so the GPU never runs a per-sample recursion.
- Fibres (v2): sigmoid rate-level function per class, on the instantaneous
  IHC output in dB SPL; spontaneous rates 50/6/1 sp/s, saturation 200 sp/s,
  500/350/250 fibres per channel (CARFAC healthy_n_fibers x 10 IHC). No
  adaptation (v2: "Χωρίς προσαρμογή"), so the CARFAC synapse is NOT reused.
  Thresholds 0/12/28 dB SPL and dynamic ranges 20/40/80 dB (95% of the rate
  range) are a session proposal; the level calibration of Σ0 (δβ) sets the
  input gain later. IHC output below `floor_db` (-20 dB SPL) is treated as
  -20 dB SPL: with the shallow low-spont sigmoid (rate - spont ~ y^0.8 near
  zero) float32 FFT round-off (~1e-7 of the loudest sample in a block) would
  otherwise move the 1 sp/s class by > 1e-3 in silent bins next to loud ones.
  The sigmoid is rescaled so that the floor gives exactly the spontaneous
  rate and +inf the saturation rate:
  rate = spont + (sat - spont) * (s(y) - s(floor)) / (1 - s(floor)).
  The levels are those of the IHC output (rectified, lowpassed pressure in
  Pa), not of the sound: for a tone at cf above ~3 kHz the IHC output is
  about the DC of a half-wave rectified sine (peak/pi, ~ L - 7 dB), at low
  cf it follows the rectified waveform up to the peak (~ L + 3 dB).
- Nerve: expected spikes per bin, sum over the bin of n_fibers * rate / fs,
  shape (n_streams, n_bins, 84, 3), the same quantity and layout as the
  CARFAC stream (`Koxleias.process`). Every time constant is in ms; the bin
  is round(grid_ms * fs / 1000) samples and must be an integer (192 at 4 ms,
  48 at 1 ms).
- Womb (v3 §2.6, Γ only): optional causal 4th-order Butterworth lowpass before
  the gammatone, the same design as `upsilon7alpha_koxleias.butter4_lowpass_sos`,
  applied as its impulse response truncated at 40 ms (= the warm-start window
  of the CARFAC prefilter; tail < 1e-20 at 500 Hz). The FIR runs on the raw
  input history, so a cutoff change has no transient (like the CARFAC warm
  start).

Streaming: every FIR is a uniformly partitioned overlap-save convolution
(partition = `block` samples, FFT 2*block) with a frequency-domain delay line
as state; any number of complete blocks is processed in one batched call.
Input that does not fill a block waits for the next call. Output depends only
on past input (causal) and is identical for every split of the input into
calls (same `block`).

Reference: `reference_bins` computes the same model on the CPU in float64 on
the whole signal with scipy (fftconvolve for the gammatone, true IIR sosfilt
for the IHC lowpass and the womb), independent of the streaming algorithm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

FS = 48000
P_REF = 20e-6               # Pa, 0 dB SPL
WOMB_FIR_MS = 40.0          # = upsilon7alpha_koxleias.PREFILTER_WARMUP_MS


@dataclass(frozen=True)
class ParametroiGamma:
    """Parameters of cochlea Γ. Times in ms, frequencies in Hz, levels in dB SPL."""
    response_ms: float = 115.0
    erb_b: float = 1.019
    ihc_cutoff_hz: float = 3000.0
    ihc_order: int = 7
    ihc_ms: float = 8.0
    n_fibers: tuple = (500.0, 350.0, 250.0)
    spont_rates: tuple = (50.0, 6.0, 1.0)
    sat_rate: float = 200.0
    threshold_db: tuple = (0.0, 12.0, 28.0)
    dynamic_range_db: tuple = (20.0, 40.0, 80.0)
    dynamic_range_interval: float = 0.95
    floor_db: float = -20.0     # IHC output below this level counts as this level (see module doc)
    gain: float = 1.0           # input units -> Pa


def pole_freqs(fs: float = FS) -> np.ndarray:
    """The CARFAC pole frequencies (float32 values of the model, as float64)."""
    import upsilon7alpha_koxleias as K
    k = K.Koxleias(fs=fs, syn=False)
    try:
        return k.pole_freqs.astype(np.float64)
    finally:
        k.close()


def erb_hz(cf):
    return 24.7 * (4.37 * np.asarray(cf, np.float64) / 1000.0 + 1.0)


def gammatone_taps(cfs: np.ndarray, fs: float = FS, response_ms: float = 115.0, b: float = 1.019) -> np.ndarray:
    """(n_ch, L) float64 causal 4th-order gammatone FIRs with |H(cf)| = 1."""
    L = int(round(response_ms * fs / 1000.0))
    t = np.arange(L) / fs
    cfs = np.asarray(cfs, np.float64)[:, None]
    env = t ** 3 * np.exp(-2 * np.pi * b * erb_hz(cfs) * t)
    g = env * np.cos(2 * np.pi * cfs * t)
    resp = np.abs((g * np.exp(-2j * np.pi * cfs * t)).sum(1))     # DTFT at cf
    return g / resp[:, None]


def ihc_sos(p: ParametroiGamma, fs: float = FS) -> np.ndarray:
    from scipy.signal import butter
    return butter(p.ihc_order, p.ihc_cutoff_hz, fs=fs, output="sos")


def impulse_response(sos: np.ndarray, n: int) -> np.ndarray:
    from scipy.signal import sosfilt
    x = np.zeros(n)
    x[0] = 1.0
    return sosfilt(sos, x)


def womb_sos(cutoff_hz: float, fs: float = FS) -> np.ndarray:
    import upsilon7alpha_koxleias as K
    return K.butter4_lowpass_sos(cutoff_hz, fs)


def rate_constants(p: ParametroiGamma):
    """Sigmoid in log-amplitude: rate = spont + (sat - spont) * sigmoid(a (ln y - ln c)).

    Equivalent to a logistic in dB SPL with midpoint threshold + DR/2 and
    slope such that [threshold, threshold + DR] covers `dynamic_range_interval`
    of the driven range."""
    I = p.dynamic_range_interval
    out = []
    for th, dr in zip(p.threshold_db, p.dynamic_range_db):
        k_db = 2 * math.log((1 + I) / (1 - I)) / dr          # per dB
        a = k_db * 20 / math.log(10)                         # per neper of amplitude
        ln_c = math.log(P_REF) + (th + dr / 2) * math.log(10) / 20
        out.append((a, ln_c))
    return out


def floor_sigmoid(p: ParametroiGamma) -> list:
    """Per class, the sigmoid value at the IHC floor (subtracted so that silence = spont)."""
    ln_f = math.log(P_REF) + p.floor_db * math.log(10) / 20
    return [1.0 / (1.0 + math.exp(-a * (ln_f - ln_c))) for a, ln_c in rate_constants(p)]


class _Upols:
    """Uniformly partitioned overlap-save FIR bank with state.

    taps: (Ct, L) with Ct = n_out (one input, Ct filters: n_in = 1) or Ct = 1
    (one filter shared by n_in channels: n_out = n_in). Input (S, n_in, J*B),
    output (S, n_out, J*B)."""

    def __init__(self, taps: np.ndarray, block: int, n_streams: int, n_in: int, device, dtype):
        self.B, self.S, self.n_in = block, n_streams, n_in
        self.device, self.dtype = device, dtype
        self.cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        self.set_taps(taps)
        self.reset()

    def set_taps(self, taps: np.ndarray) -> None:
        taps = np.atleast_2d(np.asarray(taps, np.float64))
        Ct, L = taps.shape
        if self.n_in > 1 and Ct != 1:
            raise ValueError("multi-input banks share one filter")
        P = max(1, -(-L // self.B))
        if getattr(self, "P", P) != P:
            raise ValueError("number of partitions cannot change")
        self.P = P
        h = np.zeros((Ct, P * self.B))
        h[:, :L] = taps
        # partitions computed in float64, stored in the run precision
        H = np.fft.rfft(h.reshape(Ct, P, self.B), n=2 * self.B, axis=-1)          # (Ct, P, F)
        Hq = torch.as_tensor(H[:, ::-1, :].transpose(1, 0, 2).copy(), device=self.device).to(self.cdtype)
        if getattr(self, "Hq", None) is not None and self.Hq.shape == Hq.shape:
            self.Hq.copy_(Hq)                  # in place: a captured CUDA graph keeps reading self.Hq
        else:
            self.Hq = Hq                       # (q, Ct, F), q = P-1-p
        self.Ct = Ct

    def reset(self) -> None:
        F = self.B + 1
        if getattr(self, "prev", None) is None:
            self.prev = torch.zeros(self.S, self.n_in, self.B, device=self.device, dtype=self.dtype)
            self.fdl = torch.zeros(self.S, self.n_in, self.P - 1, F, device=self.device, dtype=self.cdtype)
        else:                                  # in place (CUDA graphs)
            self.prev.zero_()
            self.fdl.zero_()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        S, n_in, N = x.shape
        B, P = self.B, self.P
        J = N // B
        xe = torch.cat([self.prev, x], dim=-1)
        frames = xe.unfold(-1, 2 * B, B)                                          # (S, n_in, J, 2B)
        X = torch.fft.rfft(frames, n=2 * B, dim=-1)                               # (S, n_in, J, F)
        Xe = torch.cat([self.fdl, X], dim=2) if P > 1 else X                      # (S, n_in, J+P-1, F)
        if P <= 4:
            # few partitions: broadcast multiply-add, Y[s,c,j] = sum_q Xe[s,c|0,j+q] * Hq[q,c|0]
            Hb = self.Hq[:, None, :, None, :]                                     # (q, 1, Ct, 1, F)
            Xb = Xe[:, 0, None] if n_in == 1 else Xe                              # (S, 1|C, J+P-1, F)
            Y = Xb[:, :, 0:J] * Hb[0]
            for q in range(1, P):
                Y = Y + Xb[:, :, q:q + J] * Hb[q]                                 # (S, C, J, F)
        else:
            Xw = Xe.unfold(2, P, 1)                                               # (S, n_in, J, F, P)
            if n_in == 1:
                Y = torch.einsum("sjfq,qcf->scjf", Xw[:, 0], self.Hq)
            else:
                Y = torch.einsum("scjfq,qf->scjf", Xw, self.Hq[:, 0])
        y = torch.fft.irfft(Y, n=2 * B, dim=-1)[..., B:]                          # (S, C, J, B)
        self.prev.copy_(x[..., -B:])
        if P > 1:
            self.fdl.copy_(Xe[:, :, -(P - 1):])
        return y.reshape(S, y.shape[1], J * B)


class KoxleiasGamma:
    """Streaming cochlea Γ for `n_streams` independent causal streams.

    process(x) with x of shape (n_streams, n) or (n,) (one stream) returns
    the completed bins (n_streams, n_bins, n_ch, 3) on `device`. Samples that
    do not fill a `block` wait for the next call; partial bins carry over.
    """

    def __init__(self, n_streams: int = 1, block: int = 128, fs: float = FS, grid_ms: float = 4.0,
                 device: str | torch.device = "cuda", dtype: torch.dtype = torch.float32,
                 params: ParametroiGamma = ParametroiGamma(), cfs: Optional[np.ndarray] = None,
                 mitra: bool = False, max_samples_per_call: int = 1 << 15, graph: bool = False,
                 compile_tail: bool = False):
        bs = grid_ms * fs / 1000.0
        if abs(bs - round(bs)) > 1e-9 or round(bs) < 1:
            raise ValueError(f"bin of {grid_ms} ms at {fs} Hz is not an integer number of samples")
        self.fs, self.grid_ms, self.bin_samples = fs, grid_ms, int(round(bs))
        self.block, self.S, self.p = int(block), int(n_streams), params
        self.device, self.dtype = torch.device(device), dtype
        self.cfs = pole_freqs(fs) if cfs is None else np.asarray(cfs, np.float64)
        self.n_ch = len(self.cfs)
        self.n_cls = 3
        # Blocks per batched call, so the (S, C, J, F) complex intermediate stays bounded.
        self.max_blocks = max(1, max_samples_per_call // self.block)
        self.taps = gammatone_taps(self.cfs, fs, params.response_ms, params.erb_b)
        self.ihc_taps = impulse_response(ihc_sos(params, fs), int(round(params.ihc_ms * fs / 1000)))
        self.womb_len = int(round(WOMB_FIR_MS * fs / 1000))
        mk = lambda t, n_in: _Upols(t, self.block, self.S, n_in, self.device, dtype)
        self._gamma = mk(self.taps, 1)
        self._ihc = mk(self.ihc_taps[None], self.n_ch)
        # The womb FIR always sees the raw input when enabled (also while its
        # cutoff is off), so a cutoff set mid-stream has its full 40 ms history.
        self._womb = None
        if mitra:
            delta = np.zeros((1, self.womb_len))
            delta[0, 0] = 1.0
            self._womb = mk(delta, 1)
        self.cutoff_hz: Optional[float] = None
        rc = rate_constants(params)
        self._rc = [(float(a), float(c)) for a, c in rc]
        b = self.bin_samples
        # bin = n/fs * (b * spont + span * sum_t (s - s0) / (1 - s0)), s0 = sigmoid at the floor; per class
        s0 = floor_sigmoid(params)
        sp_, sat = params.spont_rates, params.sat_rate
        self._aff0 = torch.tensor([n / fs * b * (sp - (sat - sp) * z / (1 - z))
                                   for n, sp, z in zip(params.n_fibers, sp_, s0)], device=self.device, dtype=dtype)
        self._aff1 = torch.tensor([n / fs * (sat - sp) / (1 - z)
                                   for n, sp, z in zip(params.n_fibers, sp_, s0)], device=self.device, dtype=dtype)
        self._floor = P_REF * 10 ** (params.floor_db / 20)
        self._tail_core = _tail_core
        if compile_tail:
            self._tail_core = torch.compile(_tail_core, dynamic=True)
        # CUDA graph of the per-block front end (womb, gammatone, IHC) for live use.
        self.graph = bool(graph) and self.device.type == "cuda"
        self._graph = None
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self) -> None:
        """Back to rest for every stream (womb cutoff kept)."""
        self._gamma.reset()
        self._ihc.reset()
        if self._womb is not None:
            self._womb.reset()
        self._inbuf = torch.zeros(self.S, 0, device=self.device, dtype=self.dtype)
        self._pend = torch.zeros(self.S, self.n_ch, 0, device=self.device, dtype=self.dtype)   # IHC output

    def set_lowpass(self, cutoff_hz: Optional[float]) -> None:
        """Womb lowpass for the following samples (all streams); None = off.

        Applies exactly from the next input sample. Changing the cutoff is
        only allowed on a block boundary (pending_samples == 0): samples
        already waiting in a partial block would otherwise be filtered with
        the new cutoff. The womb FIR history is kept while off, so switching
        on later needs no warm-up. Needs mitra=True at construction."""
        if self._womb is None:
            raise RuntimeError("womb lowpass needs KoxleiasGamma(..., mitra=True)")
        if cutoff_hz is not None and cutoff_hz >= self.fs / 2:
            cutoff_hz = None
        if cutoff_hz != self.cutoff_hz and self.pending_samples:
            raise RuntimeError(f"womb cutoff change with {self.pending_samples} samples waiting in a partial "
                               f"block of {self.block}: feed whole blocks before changing the cutoff")
        if cutoff_hz is not None and cutoff_hz != self.cutoff_hz:
            self._womb.set_taps(impulse_response(womb_sos(cutoff_hz, self.fs), self.womb_len)[None])
        self.cutoff_hz = cutoff_hz

    @property
    def pending_samples(self) -> int:
        return int(self._inbuf.shape[1])

    # ------------------------------------------------------------ processing
    @torch.no_grad()
    def process(self, x) -> torch.Tensor:
        one = False
        x = torch.as_tensor(x)
        if x.dim() == 1:
            one = True
            x = x[None]
        if x.shape[0] != self.S:
            raise ValueError(f"expected {self.S} streams, got {x.shape[0]}")
        x = x.to(self.device, self.dtype)
        buf = torch.cat([self._inbuf, x], dim=1)
        n_full = (buf.shape[1] // self.block) * self.block
        self._inbuf = buf[:, n_full:]
        outs = []
        if self.graph:
            for s0 in range(0, n_full, self.block):
                outs.append(self._tail(self._front_graph(buf[:, s0:s0 + self.block])))
        else:
            step = self.max_blocks * self.block
            for s0 in range(0, n_full, step):
                outs.append(self._tail(self._front(buf[:, s0:min(n_full, s0 + step)])))
        out = torch.cat(outs, dim=1) if len(outs) > 1 else (outs[0] if outs else torch.zeros(
            self.S, 0, self.n_ch, 3, device=self.device, dtype=self.dtype))
        return out[0] if one else out

    def _front(self, x: torch.Tensor) -> torch.Tensor:
        """Womb, gammatone, half-wave rectification, IHC lowpass: (S, N) -> (S, C, N) in Pa."""
        x = x[:, None] * self.p.gain                                   # (S, 1, N), Pa
        if self._womb is not None:
            w = self._womb(x)
            if self.cutoff_hz is not None:
                x = w
        g = self._gamma(x)                                             # (S, C, N)
        return self._ihc(g.clamp_min(0))                               # (S, C, N), Pa

    def _front_graph(self, x: torch.Tensor) -> torch.Tensor:
        """One block through a captured CUDA graph (state updated in place).
        The womb on/off switch is part of the graph, so it is recaptured when
        it changes; a new cutoff only rewrites the taps in place."""
        key = self.cutoff_hz is not None
        if self._graph is None or self._graph[0] != key:
            self._static_in = torch.zeros(self.S, self.block, device=self.device, dtype=self.dtype)
            saved = [t.clone() for t in self._state_tensors()]
            st = torch.cuda.Stream()
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for _ in range(2):                                     # warm-up (cuFFT plans)
                    self._front(self._static_in)
            torch.cuda.current_stream().wait_stream(st)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._static_out = self._front(self._static_in)
            for t, v in zip(self._state_tensors(), saved):             # undo warm-up/capture side effects
                t.copy_(v)
            self._graph = (key, g)
        self._static_in.copy_(x)
        self._graph[1].replay()
        return self._static_out.clone()

    def _state_tensors(self) -> list:
        bank = [self._gamma, self._ihc] + ([self._womb] if self._womb is not None else [])
        return [t for u in bank for t in (u.prev, u.fdl)]

    def _tail(self, y: torch.Tensor) -> torch.Tensor:
        """IHC output -> expected spikes per completed bin (S, nb, C, 3)."""
        y = torch.cat([self._pend, y], dim=-1) if self._pend.shape[-1] else y
        b = self.bin_samples
        nb = y.shape[-1] // b
        self._pend = y[..., nb * b:]
        if nb == 0:
            return torch.zeros(self.S, 0, self.n_ch, 3, device=self.device, dtype=self.dtype)
        return self._tail_core(y[..., :nb * b].reshape(self.S, self.n_ch, nb, b), self._floor,
                               self._rc, self._aff0, self._aff1)


def _tail_core(y4: torch.Tensor, floor: float, rc: list, aff0: torch.Tensor, aff1: torch.Tensor) -> torch.Tensor:
    """(S, C, nb, b) IHC output -> (S, nb, C, 3) expected spikes per bin."""
    ln_y = torch.log(y4.clamp_min(floor))
    sig = torch.stack([torch.sigmoid(a * (ln_y - ln_c)).sum(-1) for a, ln_c in rc], dim=-1)   # (S, C, nb, 3)
    return (aff0 + aff1 * sig).permute(0, 2, 1, 3).contiguous()


# ---------------------------------------------------------------- reference

def reference_bins(x: np.ndarray, fs: float = FS, grid_ms: float = 4.0, params: ParametroiGamma = ParametroiGamma(),
                   cfs: Optional[np.ndarray] = None, womb_cutoff_hz: Optional[float] = None) -> np.ndarray:
    """CPU float64 reference on the whole signal: (n_bins, n_ch, 3).

    Gammatone by scipy fftconvolve, IHC lowpass and womb as true IIR
    (sosfilt from rest). Only complete bins are returned."""
    from scipy.signal import fftconvolve, sosfilt
    from scipy.special import expit
    cfs = pole_freqs(fs) if cfs is None else np.asarray(cfs, np.float64)
    x = np.asarray(x, np.float64) * params.gain
    n = len(x)
    if womb_cutoff_hz is not None and womb_cutoff_hz < fs / 2:
        x = sosfilt(womb_sos(womb_cutoff_hz, fs), x)
    taps = gammatone_taps(cfs, fs, params.response_ms, params.erb_b)
    g = fftconvolve(x[None, :], taps, axes=-1)[:, :n]
    y = sosfilt(ihc_sos(params, fs), np.maximum(g, 0.0), axis=-1)
    b = int(round(grid_ms * fs / 1000))
    nb = n // b
    out = np.empty((nb, len(cfs), 3))
    ln_y = np.log(np.maximum(y[:, :nb * b], P_REF * 10 ** (params.floor_db / 20)))
    s0 = floor_sigmoid(params)
    for k, (a, ln_c) in enumerate(rate_constants(params)):
        sp = params.spont_rates[k]
        r = sp + (params.sat_rate - sp) * (expit(a * (ln_y - ln_c)) - s0[k]) / (1 - s0[k])
        out[:, :, k] = (r * params.n_fibers[k] / fs).reshape(len(cfs), nb, b).sum(-1).T
    return out
