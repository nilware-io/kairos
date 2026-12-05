# SPDX-License-Identifier: MIT
"""Υ7Α cortex (floios): recurrent adaptive LIF layers, time constants in ms.

Written from the published equations, no code copied (the SE-adLIF reference
code is CC BY-SA 4.0 and is not used; v2 §Άδειες):
  - adLIF / RadLIF: Bittar & Garner 2022 (Front. Neurosci.), recurrent adLIF.
  - SE discretisation: Baronig et al. 2025 (Nat. Commun.), symplectic Euler:
    the adaptation update uses the *new* membrane value.

One layer, per neuron, with dt the grid step in ms (4 ms now, 1 ms later):

    alpha = exp(-dt / tau_u),  beta = exp(-dt / tau_w)
    I[t]  = W x[t] + V s[t-1]                          (V: recurrence)
    u[t]  = alpha u[t-1] + (1 - alpha) (I[t] - w[t-1])
    s[t]  = H(u[t] - theta)                            (boxcar surrogate)
    u[t] -= theta s[t]                                  (soft reset)
    w[t]  = beta w[t-1] + (1 - beta) (a u[t] + b s[t])  (SE: u[t], not u[t-1])

Every time constant is a parameter in milliseconds (tau_u, tau_w are trained
in log-ms and clamped to their ranges), never in steps, so the same model and
checkpoint run on a 4 ms or a 1 ms grid (Στεφ 10:33, session proposal in Ο5δ).
The (1 - alpha) input scaling makes the update a consistent discretisation of
tau_u du/dt = -u + I - w across dt; spike and count inputs are additionally
scaled by DT_REF_MS / dt (see there), the identity on the 4 ms grid.

Resonance periods (§2.3 Nyquist rule): without spikes the (u, w) pair is a
2x2 linear system; complex eigenvalues lambda give a damped oscillation of
period 2*pi/|arg lambda| steps. `resonance_periods_ms` computes them after
discretisation; the initialisation resamples (a, tau_u, tau_w) of any neuron
whose period falls in a forbidden band (`nyquist_forbidden`), checked for the
4 ms grid and also for the 1 ms grid.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

# Ranges in ms (Bittar & Garner 2022 used tau_u 5-25 ms, tau_w 30-120 ms at 1 ms
# steps; tau_w is widened to 300 ms for the 4 s windows of Υ7Α).
TAU_U_MS = (5.0, 25.0)
TAU_W_MS = (30.0, 300.0)
A_RANGE = (-1.0, 1.0)
B_RANGE = (0.0, 2.0)
THETA = 1.0
# Grid the weights are trained on. Spikes and input counts are events, not
# levels: on a grid of dt they enter as count * (DT_REF_MS / dt), i.e. every
# event carries the same charge whatever the grid (a Dirac of fixed area), so
# input, recurrent, adaptation-jump (b) and readout terms keep their continuous
# meaning. Both this and REFRACTORY_MS are the identity on the 4 ms grid. They
# were added after the 4 ms SHD checkpoint, evaluated on the SHD *test* file at
# 1 ms with ms time constants alone, fell to chance (5/12); the comparison was
# redone on the validation split (track note shd.md). Switch off per model with
# Floios.set_transfer(event_scale=False, refractory_ms=0).
DT_REF_MS = 4.0
# Absolute refractory time (ms). On the 4 ms grid it is a no-op (at most one
# spike per step already). On finer grids it keeps the same maximum rate
# (250/s) as the 4 ms grid; without it the 4 ms SHD checkpoint on a 1 ms grid
# fired several times faster (layers 1/2, see shd.md). Kept (Στεφ 5/12 15:12).
REFRACTORY_MS = 4.0
SURROGATE_HALF_WIDTH = 0.5

# §2.3: grids (ms) whose Nyquist bands are checked; the 1 ms grid is the final
# goal (Στεφ 10:33), so periods are checked against it too.
GRIDS_MS = (4.0, 10.0, 25.0)
FINAL_GRID_MS = 1.0


def nyquist_forbidden(period_ms: float, grids_ms: Sequence[float] = GRIDS_MS,
                      sample_grid_ms: Sequence[float] = (4.0, FINAL_GRID_MS)) -> Optional[str]:
    """Reason a period violates §2.3, or None.

    (a) within +-20% of twice a grid step; (b) an integer multiple of a grid
    step, within +-2% *of the step* (|P - k g| <= 0.02 g); (c) <= 2x the step
    of a grid it is sampled on. Infinite periods (no oscillation) are allowed.

    Reading of (b), decided by Στεφ 5/12/2026 15:12: +-2% of ONE step (with
    +-2% of the multiple k g every period above 100 ms would be forbidden on
    the 4 ms grid, and the 67 ms example of §2.3 itself), checked on the 1 ms
    grid too: there it forbids periods within +-0.02 ms of a whole ms."""
    if not math.isfinite(period_ms):
        return None
    for g in grids_ms:
        if 0.8 * 2 * g <= period_ms <= 1.2 * 2 * g:
            return f"a:2x{g:g}ms"
        k = round(period_ms / g)
        if k >= 1 and abs(period_ms - k * g) <= 0.02 * g:
            return f"b:{k}x{g:g}ms"
    for g in sample_grid_ms:
        if g not in grids_ms and 0.8 * 2 * g <= period_ms <= 1.2 * 2 * g:
            return f"a:2x{g:g}ms"
        k = round(period_ms / g)
        if g not in grids_ms and k >= 1 and abs(period_ms - k * g) <= 0.02 * g:
            return f"b:{k}x{g:g}ms"
        if period_ms <= 2 * g:
            return f"c:<=2x{g:g}ms"
    return None


def resonance_periods_ms(tau_u_ms, tau_w_ms, a, dt_ms: float) -> np.ndarray:
    """Damped-oscillation period (ms) of the spike-free SE-adLIF pair; inf if
    the eigenvalues are real. Vectorised over neurons."""
    tau_u_ms, tau_w_ms, a = (np.asarray(v, np.float64) for v in (tau_u_ms, tau_w_ms, a))
    al, be = np.exp(-dt_ms / tau_u_ms), np.exp(-dt_ms / tau_w_ms)
    # u' = al u - (1-al) w ;  w' = be w + (1-be) a u'
    m11, m12 = al, -(1 - al)
    m21, m22 = (1 - be) * a * al, be - (1 - be) * a * (1 - al)
    tr, det = m11 + m22, m11 * m22 - m12 * m21
    disc = tr * tr - 4 * det
    out = np.full(np.broadcast(tau_u_ms, tau_w_ms, a).shape, np.inf)
    cplx = disc < 0
    ang = np.arctan2(np.sqrt(np.maximum(-disc, 0)), tr)
    with np.errstate(divide="ignore"):
        per = 2 * np.pi / ang * dt_ms
    out[cplx] = per[cplx]
    return out


class _Boxcar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v > 0).to(v.dtype)

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g * (v.abs() < SURROGATE_HALF_WIDTH).to(g.dtype)


spike = _Boxcar.apply


def _sample_neuron_params(n: int, gen: torch.Generator, dt_list=(4.0, FINAL_GRID_MS), max_tries: int = 1000):
    """Uniform init in the ranges; resample neurons whose resonance period on any
    of the grids in dt_list violates §2.3. Returns (tau_u, tau_w, a, b, n_resampled)."""
    def draw(k):
        u = torch.rand(4, k, generator=gen, dtype=torch.float64)
        tu = TAU_U_MS[0] + u[0] * (TAU_U_MS[1] - TAU_U_MS[0])
        tw = TAU_W_MS[0] + u[1] * (TAU_W_MS[1] - TAU_W_MS[0])
        a = A_RANGE[0] + u[2] * (A_RANGE[1] - A_RANGE[0])
        b = B_RANGE[0] + u[3] * (B_RANGE[1] - B_RANGE[0])
        return tu, tw, a, b

    tu, tw, a, b = draw(n)
    resampled = 0
    for _ in range(max_tries):
        bad = np.zeros(n, bool)
        for dt in dt_list:
            per = resonance_periods_ms(tu.numpy(), tw.numpy(), a.numpy(), dt)
            bad |= np.array([nyquist_forbidden(p) is not None for p in per])
        if not bad.any():
            return tu, tw, a, b, resampled
        idx = torch.from_numpy(np.flatnonzero(bad))
        resampled += len(idx)
        ntu, ntw, na, nb = draw(len(idx))
        tu[idx], tw[idx], a[idx], b[idx] = ntu, ntw, na, nb
    raise RuntimeError("could not satisfy the Nyquist rule")


def _cell_step(it, u, w, al, ga, gb, be):
    u = al * u + (1 - al) * (it - w)
    s = spike(u - THETA)
    u = u - THETA * s
    w = be * w + ga * u + gb * s
    return u, w, s


def _cell_step_refr(it, u, w, al, ga, gb, be, free):
    """As _cell_step, but a neuron inside its refractory time cannot spike."""
    u = al * u + (1 - al) * (it - w)
    s = spike(u - THETA) * free
    u = u - THETA * s
    w = be * w + ga * u + gb * s
    return u, w, s


def li_filter(I: torch.Tensor, alpha: float) -> torch.Tensor:
    """u[t] = alpha u[t-1] + (1 - alpha) I[t], u[-1] = 0, along dim 1, as one
    matmul with the lower-triangular decay matrix (exact; no time loop)."""
    T = I.shape[1]
    t = torch.arange(T, device=I.device, dtype=I.dtype)
    d = (t[:, None] - t[None, :])
    K = torch.where(d >= 0, (1 - alpha) * alpha ** d.clamp(min=0), torch.zeros((), dtype=I.dtype, device=I.device))
    return torch.einsum("ts,bsc->btc", K, I)


class StromaAdLIF(nn.Module):
    """One recurrent SE-adLIF layer (stroma = layer). Input (B, T, n_in) ->
    spikes (B, T, n). Feed-forward currents for all steps are computed in one
    matmul (with batch norm over B*T), only the recurrence is a time loop."""

    def __init__(self, n_in: int, n: int, *, recurrent: bool = True, dropout: float = 0.1,
                 batchnorm: bool = True, gen: Optional[torch.Generator] = None):
        super().__init__()
        gen = gen or torch.Generator().manual_seed(0)
        self.n = n
        self.W = nn.Linear(n_in, n, bias=not batchnorm)
        self.bn = nn.BatchNorm1d(n, momentum=0.05) if batchnorm else None
        self.V = nn.Linear(n, n, bias=False) if recurrent else None
        if self.V is not None:
            nn.init.orthogonal_(self.V.weight)
        tu, tw, a, b, self.n_resampled = _sample_neuron_params(n, gen)
        self.log_tau_u = nn.Parameter(tu.log().float())
        self.log_tau_w = nn.Parameter(tw.log().float())
        self.a = nn.Parameter(a.float())
        self.b = nn.Parameter(b.float())
        self.drop = nn.Dropout(dropout)
        self.event_scale = True             # not in state_dict: a property of the grid transfer
        self.refractory_ms = REFRACTORY_MS

    def clamp_(self) -> None:
        with torch.no_grad():
            self.log_tau_u.clamp_(math.log(TAU_U_MS[0]), math.log(TAU_U_MS[1]))
            self.log_tau_w.clamp_(math.log(TAU_W_MS[0]), math.log(TAU_W_MS[1]))
            self.a.clamp_(*A_RANGE)
            self.b.clamp_(*B_RANGE)

    def neuron_params(self) -> dict:
        return {"tau_u_ms": self.log_tau_u.exp().detach().cpu().numpy(),
                "tau_w_ms": self.log_tau_w.exp().detach().cpu().numpy(),
                "a": self.a.detach().cpu().numpy(), "b": self.b.detach().cpu().numpy()}

    def forward(self, x: torch.Tensor, dt_ms: float) -> torch.Tensor:
        B, T, _ = x.shape
        k = DT_REF_MS / dt_ms if self.event_scale else 1.0  # 1 on the reference grid
        I = self.W(x * k if k != 1 else x)
        if self.bn is not None:
            I = self.bn(I.reshape(B * T, -1)).reshape(B, T, -1)
        al = torch.exp(-dt_ms / self.log_tau_u.exp())
        be = torch.exp(-dt_ms / self.log_tau_w.exp())
        ga, gb = (1 - be) * self.a, (1 - be) * self.b * k
        u = x.new_zeros(B, self.n)
        w = x.new_zeros(B, self.n)
        s = x.new_zeros(B, self.n)
        n_ref = int(round(self.refractory_ms / dt_ms))
        r = x.new_zeros(B, self.n) if n_ref > 1 else None
        out = []
        # unbind, not I[:, t]: the backward of T slices of I would allocate and add T zero tensors
        # of I's full size (O(T^2) memory traffic, ~5x slower at T = 1000); unbind's backward
        # stacks the T slice gradients once. Same values (only exact zeros were added before).
        for it in I.unbind(1):
            if self.V is not None:
                it = it + (self.V(s) * k if k != 1 else self.V(s))
            if r is None:
                u, w, s = _cell_step(it, u, w, al, ga, gb, be)
            else:
                u, w, s = _cell_step_refr(it, u, w, al, ga, gb, be, r <= 0)
                r = torch.where(s > 0, torch.full_like(r, n_ref - 1), r - 1)
            out.append(s)
        return self.drop(torch.stack(out, 1))


class AnagnosiLI(nn.Module):
    """Non-spiking leaky-integrator readout (anagnosi = readout); tau in ms."""

    def __init__(self, n_in: int, n_out: int, tau_ms: float = 20.0):
        super().__init__()
        self.W = nn.Linear(n_in, n_out)
        self.tau_ms = tau_ms
        self.event_scale = True

    def forward(self, s: torch.Tensor, dt_ms: float) -> torch.Tensor:
        k = DT_REF_MS / dt_ms if self.event_scale else 1.0
        return li_filter(self.W(s * k if k != 1 else s), math.exp(-dt_ms / self.tau_ms))


class GraphedForward(nn.Module):
    """Wrapper with a fixed dt returning only the readout, for
    torch.cuda.make_graphed_callables (the Python time loop is launch-bound;
    a CUDA graph replays the same kernels without per-step launch cost)."""

    def __init__(self, model: "Floios", dt_ms: float):
        super().__init__()
        self.model, self.dt_ms = model, dt_ms

    def forward(self, x):
        return self.model(x, self.dt_ms)[0]


class Floios(nn.Module):
    """Stack of SE-adLIF layers + LI readout. forward returns per-step readout
    potentials (B, T, n_out) and the list of per-layer spike tensors."""

    def __init__(self, n_in: int, n_out: int, widths=(512, 512), *, dropout: float = 0.1,
                 recurrent: bool = True, readout_tau_ms: float = 20.0, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        dims = (n_in,) + tuple(widths)
        self.layers = nn.ModuleList(StromaAdLIF(dims[i], dims[i + 1], recurrent=recurrent, dropout=dropout, gen=gen)
                                    for i in range(len(widths)))
        self.readout = AnagnosiLI(dims[-1], n_out, readout_tau_ms)

    def clamp_(self) -> None:
        for l in self.layers:
            l.clamp_()

    def set_transfer(self, event_scale: bool = True, refractory_ms: float = REFRACTORY_MS) -> "Floios":
        """Grid-transfer switches (both are no-ops on the DT_REF_MS grid)."""
        for l in self.layers:
            l.event_scale, l.refractory_ms = event_scale, refractory_ms
        self.readout.event_scale = event_scale
        return self

    def forward(self, x: torch.Tensor, dt_ms: float):
        spikes = []
        for l in self.layers:
            x = l(x, dt_ms)
            spikes.append(x)
        return self.readout(x, dt_ms), spikes
