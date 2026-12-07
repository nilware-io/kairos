# SPDX-License-Identifier: MIT
"""Live listener (Σ-επίδειξη, phase 1): microphone PCM -> cochlea Κ (one live stream) -> spiking cortex,
stepped one 4 ms bin at a time with its state carried over. Per step: the onset population count and
events (θ, refractory, as in Stage 1), the silence head, and the fast surprise S1.

S1 comes from the *pretraining* model of the same run (cortex + prediction heads at 4/12/28 ms):
the supervised phase moves the cortex but not those heads, so the matched pair is the pretraining
checkpoint. S1[t] = mean over horizons h of MSE(head_h[t - h], log1p λ[t]), the loss of Stage 1
pretraining, evaluated online. Events come from the supervised model. Nothing is stored."""
from __future__ import annotations

import json
import math
import sys
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import upsilon7alpha_floios as FL          # noqa: E402
import upsilon7alpha_fortotis as F         # noqa: E402
import upsilon7alpha_koxleias as K         # noqa: E402
import upsilon7alpha_stadio1 as S1         # noqa: E402


class _RoiStromatos:
    """Streaming state of one StromaAdLIF (or twin) layer: one step at a time, B = 1, eval mode."""

    def __init__(self, l: FL.StromaAdLIF, dt_ms: float = S1.DT_MS):
        self.l = l
        self.twin = isinstance(l, S1.StromaTwin)
        self.k = FL.DT_REF_MS / dt_ms if l.event_scale else 1.0
        self.al = torch.exp(-dt_ms / l.log_tau_u.exp())
        self.be = torch.exp(-dt_ms / l.log_tau_w.exp())
        self.ga, self.gb = (1 - self.be) * l.a, (1 - self.be) * l.b * self.k
        self.n_ref = int(round(l.refractory_ms / dt_ms))
        self.reset()

    def reset(self) -> None:
        n = self.l.n
        self.u, self.w, self.s = torch.zeros(1, n), torch.zeros(1, n), torch.zeros(1, n)
        self.r = torch.zeros(1, n)

    def step(self, x: torch.Tensor) -> torch.Tensor:
        l, k = self.l, self.k
        it = l.W(x * k if k != 1 else x)
        if l.bn is not None:
            it = l.bn(it)
        if l.V is not None:
            it = it + (l.V(self.s) * k if k != 1 else l.V(self.s))
        if self.twin:
            self.u = self.al * self.u + (1 - self.al) * (it - self.w)
            self.s = torch.sigmoid(S1.TWIN_SLOPE * (self.u - FL.THETA))
            self.w = self.be * self.w + self.ga * self.u + self.gb * self.s
        elif self.n_ref > 1:
            self.u, self.w, self.s = FL._cell_step_refr(it, self.u, self.w, self.al, self.ga, self.gb, self.be,
                                                       self.r <= 0)
            self.r = torch.where(self.s > 0, torch.full_like(self.r, self.n_ref - 1), self.r - 1)
        else:
            self.u, self.w, self.s = FL._cell_step(it, self.u, self.w, self.al, self.ga, self.gb, self.be)
        return self.s


class _NpStroma:
    """The same layer step as `_RoiStromatos`, in float32 numpy (B = 1): eval batch norm folded into W,
    so one step is two mat-vecs and a few element-wise ops (torch's per-op overhead is too high for a
    4 ms real-time step on the CPU). Equal to `_RoiStromatos` up to float rounding (test)."""

    def __init__(self, l: FL.StromaAdLIF, dt_ms: float = S1.DT_MS):
        r = _RoiStromatos(l, dt_ms)
        f = lambda t: t.detach().cpu().numpy().astype(np.float32)
        k = r.k
        W = f(l.W.weight) * k
        b = f(l.W.bias) if l.W.bias is not None else np.zeros(l.n, np.float32)
        if l.bn is not None:
            sc = f(l.bn.weight) / np.sqrt(f(l.bn.running_var) + l.bn.eps)
            W, b = W * sc[:, None], (b - f(l.bn.running_mean)) * sc + f(l.bn.bias)
        self.W, self.b = np.ascontiguousarray(W), b.astype(np.float32)
        self.V = np.ascontiguousarray(f(l.V.weight) * k) if l.V is not None else None
        self.al, self.be, self.ga, self.gb = f(r.al), f(r.be), f(r.ga), f(r.gb)
        self.twin, self.n_ref, self.n = r.twin, r.n_ref, l.n
        self.theta = np.float32(FL.THETA)
        self.reset()

    def reset(self) -> None:
        z = lambda: np.zeros(self.n, np.float32)
        self.u, self.w, self.s, self.r = z(), z(), z(), z()

    def step(self, x: np.ndarray) -> np.ndarray:
        it = self.W @ x + self.b
        if self.V is not None:
            it += self.V @ self.s
        u = self.al * self.u + (1 - self.al) * (it - self.w)
        if self.twin:
            s = (1.0 / (1.0 + np.exp(-S1.TWIN_SLOPE * (u - self.theta)))).astype(np.float32)
        else:
            s = (u > self.theta).astype(np.float32)
            if self.n_ref > 1:
                s *= (self.r <= 0)
                self.r = np.where(s > 0, np.float32(self.n_ref - 1), self.r - 1).astype(np.float32)
            u = u - self.theta * s
        self.w = self.be * self.w + self.ga * u + self.gb * s
        self.u, self.s = u, s
        return s


class _NpLI:
    def __init__(self, r: FL.AnagnosiLI, dt_ms: float = S1.DT_MS):
        k = FL.DT_REF_MS / dt_ms if r.event_scale else 1.0
        self.W = np.ascontiguousarray(r.W.weight.detach().numpy().astype(np.float32) * k)
        self.b = r.W.bias.detach().numpy().astype(np.float32)
        self.alpha = np.float32(math.exp(-dt_ms / r.tau_ms))
        self.v = None

    def reset(self) -> None:
        self.v = None

    def step(self, s: np.ndarray) -> np.ndarray:
        i = self.W @ s + self.b
        self.v = (1 - self.alpha) * i if self.v is None else self.alpha * self.v + (1 - self.alpha) * i
        return self.v


class _RoiLI:
    """Streaming leaky-integrator readout (AnagnosiLI)."""

    def __init__(self, r: FL.AnagnosiLI, dt_ms: float = S1.DT_MS):
        self.r, self.k = r, (FL.DT_REF_MS / dt_ms if r.event_scale else 1.0)
        self.alpha = math.exp(-dt_ms / r.tau_ms)
        self.v = None

    def reset(self) -> None:
        self.v = None

    def step(self, s: torch.Tensor) -> torch.Tensor:
        i = self.r.W(s * self.k if self.k != 1 else s)
        self.v = (1 - self.alpha) * i if self.v is None else self.alpha * self.v + (1 - self.alpha) * i
        return self.v


def fortosi(ckpt: Path) -> S1.Montelo:
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = S1.Montelo(sd["kind"], sd["seed"])
    m.load_state_dict(sd["model"])
    return m.eval()


class ZontanosFloios:
    """Cortex of one model, stepped live in numpy. The nerve draws binomial spikes for the SNN
    (seeded per session) and log1p λ for the twin, as in training."""

    def __init__(self, m: S1.Montelo, seed: int = 0):
        if m.kind == "gru":
            raise ValueError("the live listener steps the SNN or the twin, not the GRU")
        self.m = m
        self.layers = [_NpStroma(l) for l in m.layers]
        self.pop = _NpStroma(m.plithysmos)
        self.heads = _NpLI(m.kefales)
        self.w_sil = m.k_siopi.weight.detach().numpy().astype(np.float32).reshape(-1)
        self.b_sil = float(m.k_siopi.bias.detach())
        self.rng = np.random.default_rng(seed)
        self.n = np.broadcast_to(np.asarray(S1.N_FIBERS, np.float32), (84, 3))
        self.n_int = np.broadcast_to(np.asarray(S1.N_FIBERS, np.int64), (84, 3))

    def reset(self) -> None:
        for r in self.layers + [self.pop, self.heads]:
            r.reset()

    def nevro(self, lam: np.ndarray) -> np.ndarray:
        lam = np.asarray(lam, np.float32)
        if self.m.kind == "snn":
            p = np.clip(lam / self.n, 0.0, 1.0)
            x = self.rng.binomial(self.n_int, p).astype(np.float32) / self.n
        else:
            x = np.log1p(lam)
        return x.reshape(S1.N_FEAT)

    def step(self, lam: np.ndarray, want_heads: bool = False, want_pop: bool = False) -> dict:
        h = self.nevro(lam)
        for r in self.layers:
            h = r.step(h)
        out = {"h": h}
        if want_pop:
            out["count"] = float(self.pop.step(h).sum())
            out["sil"] = float(1.0 / (1.0 + math.exp(-(float(self.w_sil @ h) + self.b_sil))))
        if want_heads:
            out["pred"] = self.heads.step(h).reshape(len(S1.HORIZONS), S1.N_FEAT)
        return out


class ZontanosAkroatis:
    """Microphone PCM (48 kHz float) -> per-step records. theta: the tuned θ of the supervised model."""

    def __init__(self, ckpt_sup: Path, ckpt_pre: Optional[Path], theta: float, *, seed: int = 0,
                 gain_db: float = 0.0, baseline_s: float = 4.0):
        torch.set_grad_enabled(False)
        self.sup = ZontanosFloios(fortosi(ckpt_sup), seed)
        self.pre = ZontanosFloios(fortosi(ckpt_pre), seed + 1) if ckpt_pre else None
        self.theta = float(theta)
        self.kox = K.Koxleias()
        self.g_k = 10 ** (F.KERDOS_K_DB / 20)
        self.set_gain(gain_db)
        self.auto, self.ms_run, self.auto_db = True, None, 0.0
        self.t_step = 0                                         # steps since start
        self.refr_left = 0
        H = max(S1.HORIZONS)
        self.past_pred = deque(maxlen=H + 1)                     # predictions of the last H+1 steps
        n_base = int(baseline_s * 1000 / S1.DT_MS)
        self.a_base = 1.0 / n_base                              # EMA of S1 for the z-score
        self.mu, self.var = None, None
        self.recent_lam = deque(maxlen=3)                       # 12 ms of cochlea for the event colour
        self.warm_steps = int(0.5 * 1000 / S1.DT_MS)             # as the loader's warm-up: no events

    # training clips are RMS-normalised to -26 dBFS before the cochlea gain (loader); the live input
    # follows the same level with a slow running RMS (frozen in silence), within AUTO_RANGE_DB
    TARGET_DBFS = -26.0
    AUTO_TAU_S = 3.0
    AUTO_FLOOR_DBFS = -65.0
    AUTO_RANGE_DB = (-20.0, 40.0)

    def set_gain(self, gain_db: float) -> None:
        self.g_user = np.float32(10 ** (gain_db / 20))

    def set_auto(self, on: bool) -> None:
        self.auto = bool(on)

    def _auto_gain(self, x: np.ndarray) -> float:
        if not getattr(self, "auto", True):
            return 1.0
        ms = float(np.mean(x.astype(np.float64) ** 2)) if len(x) else 0.0
        if ms > 10 ** (self.AUTO_FLOOR_DBFS / 10):
            a = min(1.0, len(x) / (F.FS * self.AUTO_TAU_S))
            self.ms_run = ms if getattr(self, "ms_run", None) is None else (1 - a) * self.ms_run + a * ms
        if getattr(self, "ms_run", None) is None:
            return 1.0
        g_db = self.TARGET_DBFS - 10 * math.log10(self.ms_run + 1e-12)
        self.auto_db = float(np.clip(g_db, *self.AUTO_RANGE_DB))
        return 10 ** (self.auto_db / 20)

    def reset(self) -> None:
        self.kox.reset()
        self.sup.reset()
        if self.pre:
            self.pre.reset()
        self.__init_counters()

    def __init_counters(self):
        self.t_step, self.refr_left, self.mu, self.var = 0, 0, None, None
        self.past_pred.clear()
        self.recent_lam.clear()

    def push(self, pcm: np.ndarray) -> list:
        """Feed PCM; returns one record per completed 4 ms bin."""
        x = np.asarray(pcm, np.float32) * self.g_user
        bins = self.kox.process(x * np.float32(self._auto_gain(x) * self.g_k))       # (n, 84, 3)
        return [self._step(b) for b in bins]

    def _surprise(self, lam: np.ndarray) -> Optional[float]:
        if self.pre is None:
            return None
        y = np.log1p(np.asarray(lam, np.float32)).reshape(S1.N_FEAT)
        errs = []
        for j, h in enumerate(S1.HORIZONS):
            if len(self.past_pred) >= h:
                errs.append(float(((self.past_pred[-h][j] - y) ** 2).mean()))
        return float(np.mean(errs)) if errs else None

    def _step(self, lam: np.ndarray) -> dict:
        o = self.sup.step(lam, want_pop=True)
        s1 = self._surprise(lam)
        if self.pre is not None:
            self.past_pred.append(self.pre.step(lam, want_heads=True)["pred"])
        self.recent_lam.append(lam)
        t = (self.t_step + 1) * S1.DT_MS / 1000                  # end of this bin, s since start
        rec = {"t": t, "count": o["count"], "sil": o["sil"], "s1": s1, "s1z": None, "event": None}
        if s1 is not None:
            ls = math.log(s1 + 1e-6)
            if self.mu is None:
                self.mu, self.var = ls, 0.25
            z = (ls - self.mu) / math.sqrt(self.var + 1e-6)
            a = self.a_base
            self.mu += a * (ls - self.mu)
            self.var += a * ((ls - self.mu) ** 2 - self.var)
            rec["s1z"] = float(z)
        if self.refr_left > 0:
            self.refr_left -= 1
        elif self.t_step >= self.warm_steps and o["count"] >= self.theta:
            self.refr_left = S1.REFRACTORY_POP_STEPS - 1
            rec["event"] = {"t": t, "kind": "onset", "strength": o["count"] / self.theta, **chroma(self.recent_lam)}
        rec["coch"] = energeia(lam)
        self.t_step += 1
        return rec


def energeia(lam: np.ndarray) -> np.ndarray:
    """Per-channel display energy in 0..1 (channel 0 = high frequency in CARFAC order -> reversed so
    index 0 is low): log1p of the summed rates, scaled by a fixed range."""
    e = np.log1p(np.asarray(lam, np.float32).sum(-1))
    return np.clip(e / 4.0, 0.0, 1.0)[::-1].copy()


def chroma(lams) -> dict:
    """Label-free colour of an event from the cochlea of the last bins: hue from the spectral centroid
    (low = red ... high = violet, over 0..300°), saturation from how peaked the spectrum is."""
    e = np.mean([np.asarray(l, np.float32).sum(-1) for l in lams], 0)[::-1]   # low -> high
    e = np.maximum(e - np.median(e), 0.0)
    if e.sum() <= 0:
        return {"hue": 0.0, "sat": 0.0}
    idx = np.arange(len(e))
    c = float((idx * e).sum() / e.sum()) / (len(e) - 1)
    p = e / e.sum()
    flat = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()) / len(e))     # 1/len .. 1
    return {"hue": round(300.0 * c, 1), "sat": round(float(np.clip(1.2 - flat * 1.5, 0.2, 1.0)), 3)}


def epilogi_montelou(name: str, root: Optional[Path] = None) -> dict:
    """Checkpoints and θ of a Stage 1 run by name (e.g. 'snn_K_s1')."""
    root = root or Path.home() / ".cache/kairos/upsilon7alpha/stadio1"
    d = root / name
    tun = S1.OUT / f"rythmisi_{name}.json"
    rep = json.loads(tun.read_text())
    if rep["tuning"]["d"] != 0:
        print(f"note: tuned δ = {rep['tuning']['delta_ms']} ms; the live listener shows events at detection time",
              file=sys.stderr)
    pre = d / f"{S1.PRE}.pt"
    return {"sup": d / "epivlepomeno.pt", "pre": pre if pre.exists() else None, "theta": rep["tuning"]["theta"],
            "name": name}
