# SPDX-License-Identifier: MIT
"""Υ7Α Stage 1 (στάδιο 1): nerve, models (SNN / twin / GRU), losses, training loop with exact resume,
and the 200-step speed gate.

Pre-registration: kairos/runs/2026-12-05/upsilon7alpha_stadio1/prereg.md (written 19:38 EET, before
any run). Spec: v2 §Σχέδιο (cortex, onset population, heads, twin, GRU) and §Στάδια (1); v3 §2.6,
§2.11, §2.13 and addenda (Γ streamed on the GPU, Κ streamed in C++, womb on Γ only, 84 channels,
4 ms grid).

- Nerve (prereg §1): the cochlea gives expected spikes per 4 ms bin, lam (B, T, 84, 3). SNN:
  Binomial(n_c, lam / n_c) per bin (n_c = 500/350/250 fibres), input = count / n_c, fresh every
  step from a generator seeded by (arm, seed, step). twin and GRU: log1p(lam).
- Models (prereg §2): `Montelo(kind)`, kind in {"snn", "twin", "gru"}. SNN = 2 x 512 recurrent
  SE-adLIF (`upsilon7alpha_floios`); twin = the same layers with s = sigmoid(4 (u - theta)), no
  reset, no refractory time; GRU = 2-layer nn.GRU with at most the SNN's layer parameters.
  Pretraining heads: one LI readout (tau 20 ms, linear) 512 -> 3 x 252 (horizons 1/3/7 steps).
  Supervised structure (provisional losses, timing only): onset population of 32 LIF (a = b = 0)
  on layer 2, identity / silence / offset heads with stop-gradient.
- Training (prereg §3): Adam + OneCycle (max 2e-3, pct_start 0.1), grad-norm clip 1.0, cortex
  clamp after every step; a CUDA graph of forward + backward (the Python time loop is
  launch-bound). Dropout masks and nerve samples are pure functions of (arm, seed, phase, step) and
  the loader is a pure function of (step, lane), so resuming from a checkpoint is exact.
- Speed gate (prereg §5) and Γ storage rule (prereg §6): `pyli`, `kanonas`. Stored Γ bins
  (`upsilon7alpha_gamma_apothiki`, prereg Δ7): `--gamma-apothiki ROOT` in `pyli` and `ekpaidefsi`
  (womb steps keep streaming Γ).

Privacy: A/B are decoded on demand by the loader; only aggregates (times, losses, counts) are
written. CLI (under `heavy`):
  python upsilon7alpha_stadio1.py pyli --kind snn --koxleias G --phase proaskisi --out F.json
  python upsilon7alpha_stadio1.py gamma-epiloges --out F.json
  python upsilon7alpha_stadio1.py kanonas --dir runs/2026-12-05/upsilon7alpha_stadio1
  python upsilon7alpha_stadio1.py ekpaidefsi ...   (the long run; not started in this step)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import upsilon7alpha_floios as FL
import upsilon7alpha_koxleias as K

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs/2026-12-05/upsilon7alpha_stadio1"

N_CH, N_CLS = 84, 3
N_FEAT = N_CH * N_CLS                        # 252 (84 channels x 3 fibre classes)
N_FIBERS = (500.0, 350.0, 250.0)             # fibres per channel and class (Γ and Κ)
HORIZONS = (1, 3, 7)                         # steps of 4 ms: 4 / 12 / 28 ms (v3 §2.3)
DT_MS = 4.0
WIDTH = 512
N_POP = 32                                   # onset population (v2)
REFRACTORY_POP_STEPS = 7                     # 28 ms (v3 §2.3)
SIGMA_S = 0.010                              # Gaussian onset target (v2)
TWIN_SLOPE = 4.0                             # sigmoid(4 (u - theta)): max derivative 1 = boxcar surrogate
PHONES = ("AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH "
          "UH UW V W Y Z ZH").split()
ID_CLASSES = PHONES + ["spn", "sil"]        # 41 (provisional, prereg §2)
SEED_NEVRO = "20261205:upsilon7alpha:stadio1:nevro"
SEED_DROPOUT = "20261205:upsilon7alpha:stadio1:dropout"
PRE, SUP = "proaskisi", "epivlepomeno"
LR, PCT_START, CLIP_NORM = 2e-3, 0.1, 1.0

# prereg §5
BUDGET_S, BUDGET_SUP_S, MARGIN = 21600.0, 14400.0, 0.95
S_MIN, P_MIN = 20000, 5000
LADDER = ((32, 4.0), (16, 4.0), (32, 2.0), (16, 2.0))
GAMMA_SHARE_MAX = 0.30                       # v3 §2.11


def seed_int(s: str) -> int:
    return K.seed_from(s)


# ---------------------------------------------------------------- nerve

def nevro(lam: torch.Tensor, kind: str, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """(B, T, 84, 3) expected spikes per bin -> (B, T, 252) cortex input (prereg §1)."""
    B, T = lam.shape[:2]
    if kind == "snn":
        n = torch.tensor(N_FIBERS, device=lam.device, dtype=lam.dtype)
        p = (lam / n).clamp(0.0, 1.0)
        cnt = torch.binomial(n.expand_as(p).contiguous(), p.contiguous(), generator=gen)
        x = cnt / n
    else:
        x = torch.log1p(lam)
    return x.reshape(B, T, N_FEAT)


def nevro_gen(kind: str, seed: int, step: int, device) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(seed_int(f"{SEED_NEVRO}:{kind}:{seed}:{step}"))
    return g


# ---------------------------------------------------------------- models

class StromaTwin(FL.StromaAdLIF):
    """Non-spiking twin of the SE-adLIF layer (v2): s = sigmoid(TWIN_SLOPE (u - theta)), no reset,
    no refractory time; everything else (W, V, batch norm, tau_u, tau_w, a, b, init) as the SNN."""

    def forward(self, x: torch.Tensor, dt_ms: float) -> torch.Tensor:
        B, T, _ = x.shape
        k = FL.DT_REF_MS / dt_ms if self.event_scale else 1.0
        I = self.W(x * k if k != 1 else x)
        if self.bn is not None:
            I = self.bn(I.reshape(B * T, -1)).reshape(B, T, -1)
        al = torch.exp(-dt_ms / self.log_tau_u.exp())
        be = torch.exp(-dt_ms / self.log_tau_w.exp())
        ga, gb = (1 - be) * self.a, (1 - be) * self.b * k
        u = x.new_zeros(B, self.n)
        w = x.new_zeros(B, self.n)
        s = x.new_zeros(B, self.n)
        out = []
        for it in I.unbind(1):
            if self.V is not None:
                it = it + (self.V(s) * k if k != 1 else self.V(s))
            u = al * u + (1 - al) * (it - w)
            s = torch.sigmoid(TWIN_SLOPE * (u - FL.THETA))
            w = be * w + ga * u + gb * s
            out.append(s)
        return self.drop(torch.stack(out, 1))


def _lif_population(n_in: int, kind: str, gen: torch.Generator) -> nn.Module:
    cls = FL.StromaAdLIF if kind == "snn" else StromaTwin
    pop = cls(n_in, N_POP, recurrent=False, dropout=0.0, gen=gen)
    with torch.no_grad():                    # plain LIF: no adaptation
        pop.a.zero_()
        pop.b.zero_()
    pop.a.requires_grad_(False)
    pop.b.requires_grad_(False)
    return pop


def snn_layer_params(n_in: int = N_FEAT, widths=(WIDTH, WIDTH)) -> int:
    dims = (n_in,) + tuple(widths)
    tot = 0
    for i in range(len(widths)):
        l = FL.StromaAdLIF(dims[i], dims[i + 1], gen=torch.Generator().manual_seed(0))
        tot += sum(p.numel() for p in l.parameters())
    return tot


def gru_params(H: int, n_in: int = N_FEAT, layers: int = 2) -> int:
    tot = 3 * (n_in * H + H * H + 2 * H)
    tot += (layers - 1) * 3 * (H * H + H * H + 2 * H)
    return tot


def gru_hidden(n_in: int = N_FEAT, widths=(WIDTH, WIDTH)) -> int:
    """Largest H with GRU layer parameters <= the SNN layer parameters (prereg §2)."""
    target = snn_layer_params(n_in, widths)
    H = 1
    while gru_params(H + 1, n_in, len(widths)) <= target:
        H += 1
    return H


class Montelo(nn.Module):
    """kind in {"snn", "twin", "gru"}. core(x) -> (B, T, d); pre(x) -> (B, T, 3 * 252) head outputs;
    sup(x) -> (layer-2 output, onset population output)."""

    def __init__(self, kind: str, seed: int = 0, n_in: int = N_FEAT, widths=(WIDTH, WIDTH),
                 dropout: float = 0.1, n_out_feat: int = N_FEAT):
        super().__init__()
        if kind not in ("snn", "twin", "gru"):
            raise ValueError(kind)
        self.kind, self.seed = kind, seed
        self.n_out_feat = n_out_feat
        gen = torch.Generator().manual_seed(seed)
        if kind == "gru":
            H = gru_hidden(n_in, widths)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                self.gru = nn.GRU(n_in, H, num_layers=len(widths), batch_first=True, dropout=dropout)
            self.drop = nn.Dropout(dropout)
            self.layers = nn.ModuleList()
            d = H
        else:
            cls = FL.StromaAdLIF if kind == "snn" else StromaTwin
            dims = (n_in,) + tuple(widths)
            self.layers = nn.ModuleList(cls(dims[i], dims[i + 1], dropout=dropout, gen=gen)
                                        for i in range(len(widths)))
            d = widths[-1]
        self.d = d
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed_int(f"20261205:upsilon7alpha:stadio1:heads:{seed}"))
            self.kefales = FL.AnagnosiLI(d, len(HORIZONS) * n_out_feat)       # pretraining heads
            self.plithysmos = _lif_population(d, "snn" if kind == "snn" else "twin", gen)
            # linear projection to 384, then a 2-layer MLP (v2)
            self.k_taut = nn.Sequential(nn.Linear(d, 384), nn.Linear(384, 384), nn.ReLU(),
                                        nn.Linear(384, len(ID_CLASSES)))
            self.k_siopi = nn.Linear(d, 1)
            self.k_metat = nn.Linear(d, 1)

    def core(self, x: torch.Tensor, dt_ms: float = DT_MS) -> torch.Tensor:
        if self.kind == "gru":
            return self.drop(self.gru(x)[0])
        for l in self.layers:
            x = l(x, dt_ms)
        return x

    def pre(self, x: torch.Tensor, dt_ms: float = DT_MS) -> torch.Tensor:
        return self.kefales(self.core(x, dt_ms), dt_ms)

    def sup(self, x: torch.Tensor, dt_ms: float = DT_MS):
        h = self.core(x, dt_ms)
        return h, self.plithysmos(h, dt_ms)

    def cortex_parameters(self) -> list:
        return list(self.gru.parameters()) if self.kind == "gru" else list(self.layers.parameters())

    def phase_parameters(self, phase: str) -> list:
        ps = self.cortex_parameters()
        if phase == PRE:
            ps += list(self.kefales.parameters())
        else:
            ps += [p for p in self.plithysmos.parameters() if p.requires_grad]
            for m in (self.k_taut, self.k_siopi, self.k_metat):
                ps += list(m.parameters())
        return ps

    def clamp_(self) -> None:
        for l in self.layers:
            l.clamp_()
        self.plithysmos.clamp_()
        with torch.no_grad():
            self.plithysmos.a.zero_()
            self.plithysmos.b.zero_()


class _GraphPre(nn.Module):
    def __init__(self, m: Montelo):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m.pre(x)


class _GraphSup(nn.Module):
    def __init__(self, m: Montelo):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m.sup(x)


class _GraphPop(nn.Module):
    def __init__(self, m: Montelo):
        super().__init__()
        self.m = m

    def forward(self, h):
        return self.m.plithysmos(h, DT_MS)


# ---------------------------------------------------------------- losses

def apoleia_pre(pred: torch.Tensor, lam: torch.Tensor, n_feat: int = N_FEAT):
    """Mean over horizons of MSE(head_h[t], log1p lam[t + h]), t in [0, T - h) (prereg §3)."""
    B, T = lam.shape[:2]
    y = torch.log1p(lam).reshape(B, T, -1)
    per = []
    for j, h in enumerate(HORIZONS):
        per.append(Fn.mse_loss(pred[:, :T - h, j * n_feat:(j + 1) * n_feat], y[:, h:]))
    return sum(per) / len(per), per


def epimoni(lam: torch.Tensor) -> list:
    """Persistence reference: MSE(log1p lam[t], log1p lam[t + h]) per horizon (descriptive)."""
    B, T = lam.shape[:2]
    y = torch.log1p(lam).reshape(B, T, -1)
    return [Fn.mse_loss(y[:, :T - h], y[:, h:]) for h in HORIZONS]


def stoxoi_tanystes(stoxoi: list, pedia: list, T: int, device, grid_s: float = DT_MS / 1000) -> dict:
    """Grid targets of the loader (`stoxoi_plegmatos`) -> tensors for the provisional supervised loss."""
    B = len(stoxoi)
    c = (np.arange(T) + 0.5) * grid_s
    g = np.zeros((B, T), np.float32)
    care = np.ones((B, T), np.float32)
    N = np.zeros(B, np.float32)
    speech = np.zeros(B, np.float32)
    siopi = np.zeros((B, T), np.float32)
    off = np.zeros((B, T), np.float32)
    offm = np.zeros((B, T), np.float32)
    seg_lane, seg_a, seg_b, seg_y = [], [], [], []
    for l, (st, d) in enumerate(zip(stoxoi, pedia)):
        if st is None:
            continue
        t = np.asarray(st["enarxeis_s"], np.float64)
        if len(t):
            g[l] = np.exp(-(c[None, :] - t[:, None]) ** 2 / (2 * SIGMA_S ** 2)).max(0)
        care[l] = ~np.asarray(st["adiafora"][:T], bool)
        N[l] = float(len(t))
        m = np.isfinite(st["metatopisi"][:T])
        off[l, m] = st["metatopisi"][:T][m]
        offm[l] = m
        if d == "omilia" and st.get("siopi") is not None:
            speech[l] = 1.0
            siopi[l] = st["siopi"][:T]
            b = np.minimum((t / grid_s).astype(np.int64), T - 1)
            labs = st.get("tautotites") or []
            for k, (bk, ph) in enumerate(zip(b, labs)):
                e = int(b[k + 1]) if k + 1 < len(b) else T
                if e > bk:
                    seg_lane.append(l)
                    seg_a.append(int(bk))
                    seg_b.append(e)
                    seg_y.append(ID_CLASSES.index(ph) if ph in ID_CLASSES else ID_CLASSES.index("spn"))
    tt = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=device)
    return {"g": tt(g), "care": tt(care), "N": tt(N), "speech": tt(speech), "siopi": tt(siopi),
            "off": tt(off), "offm": tt(offm), "seg_lane": tt(seg_lane, torch.long),
            "seg_a": tt(seg_a, torch.long), "seg_b": tt(seg_b, torch.long), "seg_y": tt(seg_y, torch.long)}


def apoleia_sup(m: Montelo, h: torch.Tensor, pop: torch.Tensor, st: dict):
    """PROVISIONAL supervised loss (timing only, prereg §2): BCE(population fraction, Gaussian
    target) outside don't-care + quantity loss + stop-gradient heads (identity, silence, offset)."""
    p = pop.mean(-1).clamp(1e-4, 1 - 1e-4)                                   # (B, T)
    care = st["care"]
    l_on = (Fn.binary_cross_entropy(p, st["g"], reduction="none") * care).sum() / care.sum().clamp_min(1)
    l_q = ((p * care).sum(1) - st["N"]).abs().div(st["N"].clamp_min(1)).mean()
    hd = h.detach()
    sp = st["speech"][:, None].expand_as(care)
    l_sil = (Fn.binary_cross_entropy_with_logits(m.k_siopi(hd).squeeze(-1), st["siopi"], reduction="none")
             * sp).sum() / sp.sum().clamp_min(1)
    l_off = ((torch.sigmoid(m.k_metat(hd).squeeze(-1)) - st["off"]) ** 2 * st["offm"]).sum() \
        / st["offm"].sum().clamp_min(1)
    l_id = hd.new_zeros(())
    if len(st["seg_y"]):
        cs = torch.cat([hd.new_zeros(hd.shape[0], 1, hd.shape[2]), hd.cumsum(1)], 1)   # (B, T+1, d)
        la, a, b = st["seg_lane"], st["seg_a"], st["seg_b"]
        mean = (cs[la, b] - cs[la, a]) / (b - a).to(hd.dtype)[:, None]
        l_id = Fn.cross_entropy(m.k_taut(mean), st["seg_y"])
    # 0 * sum(h): every graph output gets an explicit (zero) gradient
    loss = l_on + l_q + l_sil + l_off + l_id + 0.0 * h.sum()
    return loss, {"onset": l_on.detach(), "qty": l_q.detach(), "siopi": l_sil.detach(),
                  "metat": l_off.detach(), "taut": l_id.detach()}


def gegonota(pop_count: torch.Tensor, theta: float, refr: int = REFRACTORY_POP_STEPS) -> list:
    """Events of the onset population: count >= theta, refractory `refr` steps (per lane, CPU)."""
    out = []
    for row in pop_count.detach().cpu().numpy():
        ev, last = [], -10 ** 9
        for t in np.flatnonzero(row >= theta):
            if t - last >= refr:
                ev.append(int(t))
                last = t
        out.append(ev)
    return out


# ---------------------------------------------------------------- trainer

class Ekpaideftis:
    """One phase (PRE or SUP) of one arm. step(lam, global_step, ...) does one optimiser step.

    Every random draw of a step (nerve samples, dropout masks) is seeded from
    (kind, seed, phase, global_step); with the loader a pure function of (step, lane), resuming
    from `state_dict` at any step reproduces the uninterrupted run."""

    def __init__(self, model: Montelo, phase: str, total_steps: int, device, *, graph: bool = True,
                 lr: float = LR, clip: float = CLIP_NORM, B: Optional[int] = None, T: Optional[int] = None):
        self.m, self.phase, self.device = model, phase, torch.device(device)
        self.total = int(total_steps)
        self.params = model.phase_parameters(phase)
        self.opt = torch.optim.Adam(self.params, lr=lr)
        self.sched = torch.optim.lr_scheduler.OneCycleLR(self.opt, max_lr=lr, total_steps=self.total,
                                                         pct_start=PCT_START)
        self.clip = clip
        self.n_done = 0
        # cuDNN's GRU is not launch-bound and is not captured (its dropout RNG is cuDNN's own); for the
        # GRU only the onset population (a Python time loop) is captured, in the supervised phase
        self.graph = bool(graph) and self.device.type == "cuda" and (model.kind != "gru" or phase == SUP)
        self._fwd = None
        self._shape = None

    def _seed(self, step: int) -> None:
        torch.manual_seed(seed_int(f"{SEED_DROPOUT}:{self.m.kind}:{self.m.seed}:{self.phase}:{step}"))

    def _ensure_graph(self, x: torch.Tensor) -> None:
        if not self.graph:
            return
        if self._fwd is None or self._shape != tuple(x.shape):
            # capture: make_graphed_callables warms up with forward/backward passes, which would
            # move batch-norm running statistics; save and restore them (exact resume)
            bufs = {k: v.clone() for k, v in self.m.state_dict().items() if "running" in k or "num_batches" in k}
            if self.m.kind == "gru":
                with torch.no_grad():
                    h0 = self.m.core(x)
                self._fwd = torch.cuda.make_graphed_callables(_GraphPop(self.m), (h0.clone().requires_grad_(),),
                                                              allow_unused_input=True)
            else:
                wrap = _GraphPre(self.m) if self.phase == PRE else _GraphSup(self.m)
                self._fwd = torch.cuda.make_graphed_callables(wrap, (x.clone(),), allow_unused_input=True)
            sd = self.m.state_dict()
            with torch.no_grad():
                for k, v in bufs.items():
                    sd[k].copy_(v)
            for p in self.params:
                p.grad = None
            self._shape = tuple(x.shape)

    def _forward(self, x: torch.Tensor):
        if not self.graph:
            return self.m.pre(x) if self.phase == PRE else self.m.sup(x)
        if self.m.kind == "gru":
            h = self.m.core(x)
            return h, self._fwd(h)
        return self._fwd(x)

    def step(self, lam: torch.Tensor, global_step: int, stoxoi: Optional[list] = None,
             pedia: Optional[list] = None) -> dict:
        if self.n_done >= self.total:
            raise RuntimeError("phase already complete")
        self.m.train()
        lam = lam.to(self.device, torch.float32)
        x = nevro(lam, self.m.kind, nevro_gen(self.m.kind, self.m.seed, global_step, self.device)
                  if self.m.kind == "snn" else None)
        self._ensure_graph(x)          # capture (if any) before seeding: replays then use the step's seed
        self._seed(global_step)
        out = {}
        if self.phase == PRE:
            pred = self._forward(x)
            loss, per = apoleia_pre(pred, lam, self.m.n_out_feat)
            out["per_h"] = per
        else:
            h, pop = self._forward(x)
            st = stoxoi_tanystes(stoxoi, pedia, lam.shape[1], self.device)
            loss, parts = apoleia_sup(self.m, h, pop, st)
            out.update(parts)
            out["pop_rate"] = pop.detach().mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.params, self.clip)
        self.opt.step()
        self.sched.step()
        self.m.clamp_()
        self.n_done += 1
        out["loss"] = loss.detach()
        out["grad_norm"] = gn.detach()
        return out

    def state_dict(self) -> dict:
        return {"model": self.m.state_dict(), "opt": self.opt.state_dict(), "sched": self.sched.state_dict(),
                "n_done": self.n_done, "phase": self.phase, "kind": self.m.kind, "seed": self.m.seed,
                "total": self.total}

    def load_state_dict(self, sd: dict) -> None:
        if (sd["phase"], sd["kind"], sd["seed"], sd["total"]) != (self.phase, self.m.kind, self.m.seed, self.total):
            raise ValueError("checkpoint of another arm/phase/budget")
        self.m.load_state_dict(sd["model"])
        self.opt.load_state_dict(sd["opt"])
        self.sched.load_state_dict(sd["sched"])
        self.n_done = sd["n_done"]


# ---------------------------------------------------------------- P, S, W and the Γ rule

def _floor1000(v: float) -> int:
    return int(max(0.0, v) // 1000) * 1000


def kanonas_P_S(t_P: float, t_S: float, budget: float = BUDGET_S, budget_sup: float = BUDGET_SUP_S,
                margin: float = MARGIN, S_min: int = S_MIN, P_min: int = P_MIN) -> dict:
    """prereg §5: P and S from the measured SNN-Γ step times (s). ok=False -> next rung of the ladder."""
    Tb, Ts = margin * budget, margin * budget_sup
    S = _floor1000(Ts / t_S)
    P = _floor1000((Tb - S * t_S) / t_P)
    case = "1-2"
    if not (S >= S_min and P >= P_min):
        if S_min * t_S + P_min * t_P <= Tb:
            if S < S_min:
                S, case = S_min, "3a"
                P = _floor1000((Tb - S * t_S) / t_P)
            else:
                P, case = P_min, "3b"
                S = _floor1000((Tb - P * t_P) / t_S)
        else:
            return {"ok": False, "case": "4", "t_P": t_P, "t_S": t_S,
                    "need_s": S_min * t_S + P_min * t_P, "budget_s": Tb}
    return {"ok": True, "case": case, "P": P, "S": S, "W": P // 2, "t_P": t_P, "t_S": t_S,
            "snn_run_h": (P * t_P + S * t_S) / 3600, "budget_h": Tb / 3600}


def meridio_gamma(P: int, S: int, t_P: float, t_S: float, t_P0: float, t_S0: float) -> dict:
    """prereg §6: share of a SNN-Γ run that storing Γ would save; t_*0 = step without Γ (bins in GPU memory)."""
    dP, dS = t_P - t_P0, t_S - t_S0
    share = (P * dP + S * dS) / (P * t_P + S * t_S)
    return {"delta_P_s": dP, "delta_S_s": dS, "share_P": dP / t_P, "share_S": dS / t_S, "share_run": share,
            "triggers": bool(share > GAMMA_SHARE_MAX)}


# ---------------------------------------------------------------- data, cochleas and the run loop

def _peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9


def piges_stadio1(phase: str, omilia: str = "synth") -> dict:
    """Sources of a phase. omilia='synth': synthetic speech stand-in (16 kHz) for the gate, so no
    Control A/B audio reaches a model (prereg §4); 'train': train-clean-100 (when local)."""
    import upsilon7alpha_fortotis as F
    if phase == PRE:
        return F.piges_pragmatikes("proaskisi")
    if omilia == "train":
        return F.piges_pragmatikes("epivlepomeno", speech="train")
    om = F.PigiSynthetiki("omilia_synth_pyli", F.OMILIA, [12.0] * 600, sr=16000, onset_every=0.08)
    return {F.OMILIA: [om], F.MOUSIKI: [F.pigi_maestro("train"), F.pigi_idmt("ekpaideusi")],
            F.ALLOI: [F.PigiScaper("ekpaideusi"), F.pigi_dcase("ekpaideusi")]}


class Roi:
    """Batches of cochlea bins (B, T, 84, 3) on the GPU, in step order, from the loader + Γ or Κ.
    overlap=True computes Γ of the next step on a second CUDA stream while the model trains."""

    def __init__(self, programma, koxleias: str, device, *, start_step: int = 0, n_steps: Optional[int] = None,
                 workers: int = 16, block: int = 2400, mitra: Optional[K.ProgrammaMitras] = None,
                 overlap: bool = False, k_threads: int = 32, inline: bool = False, ahead: int = 12,
                 gamma_graph: bool = False):
        import upsilon7alpha_fortotis as F
        self.F, self.kox, self.device = F, koxleias, torch.device(device)
        self.mitra, self.overlap = mitra, overlap and self.device.type == "cuda"
        self.gamma_s = []
        if koxleias == "G":
            import upsilon7alpha_koxleias_gamma as G
            self.f = F.FortotisGamma(programma, workers, ahead, start_step, n_steps, inline=inline)
            self.kg = G.KoxleiasGamma(n_streams=programma.B, block=block, device=self.device,
                                      mitra=mitra is not None and mitra.W > 0,
                                      graph=gamma_graph and self.device.type == "cuda",
                                      params=F.parametroi_gamma())      # calibrated gain (+2.0 dB, PR #57)
            self.gs = torch.cuda.Stream(self.device) if self.overlap else None
            self._next = None
        else:
            self.f = F.FortotisK(programma, workers, k_threads, start_step=start_step, n_steps=n_steps,
                                 inline=inline)

    def _gamma(self, pk):
        sched = self.mitra if (self.mitra is not None and self.mitra.W > 0) else None
        if self.gs is None:
            t0 = time.perf_counter()
            b = self.F.gamma_bins(self.kg, pk, sched)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.gamma_s.append(time.perf_counter() - t0)
            return b, None
        with torch.cuda.stream(self.gs):
            b = self.F.gamma_bins(self.kg, pk, sched)
            ev = torch.cuda.Event()
            ev.record(self.gs)
        return b, ev

    def get(self):
        """-> (bins on device, Paketo)."""
        if self.kox == "K":
            bins, pk = self.f.get()
            return torch.from_numpy(bins).to(self.device, non_blocking=False), pk
        if self._next is None:
            pk = self.f.get()
            self._next = (self._gamma(pk), pk)
        (b, ev), pk = self._next
        if ev is not None:
            torch.cuda.current_stream(self.device).wait_event(ev)
            b.record_stream(torch.cuda.current_stream(self.device))
        self._next = None
        if self.overlap:
            try:                                   # launch Γ of the next step before the model runs
                pk2 = self.f.get()
                self._next = (self._gamma(pk2), pk2)
            except StopIteration:
                self._next = None
        return b, pk

    def stats(self) -> dict:
        return self.f.stats()

    def close(self) -> None:
        self.f.close()


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def cmd_pyli(a) -> dict:
    """One arm of the speed gate (prereg §5): a.warm + a.steps steps of the full pipeline."""
    import upsilon7alpha_fortotis as F
    device = torch.device(a.device)
    t_start = time.time()
    if a.L != F.L_S:
        raise SystemExit(f"L = {a.L} s needs the loader tiled at L (prereg §5 ladder); not implemented yet")
    piges = piges_stadio1(a.phase, a.omilia)
    mode = "proaskisi" if a.phase == PRE else "epivlepomeno"
    pr = F.Programma(piges, a.B, mode)
    total = a.warm + a.steps
    mitra = K.ProgrammaMitras(W=total, mode="random") if a.mitra else None
    T = F.BINS_CLIP
    model = Montelo(a.kind, a.seed).to(device)
    tr = Ekpaideftis(model, a.phase, total_steps=max(total, a.budget_steps), device=device, graph=not a.no_graph)
    rec = {"arm": {"kind": a.kind, "koxleias": a.koxleias, "phase": a.phase, "B": a.B, "L_s": F.L_S,
                   "mitra": bool(a.mitra), "xoris_gamma": bool(a.xoris_gamma), "overlap": bool(a.overlap),
                   "block": a.block, "gamma_graph": bool(a.gamma_graph), "workers": a.workers,
                   "gamma_apothiki": bool(a.gamma_apothiki), "omilia": a.omilia if a.phase == SUP else None},
           "warm": a.warm, "steps": a.steps, "hours_in_plan": pr.hours(), "guard_sources": sorted(pr.elegxoi),
           "n_params": {"total": sum(p.numel() for p in model.parameters()),
                        "cortex": sum(p.numel() for p in model.cortex_parameters())},
           "init_resampled": [l.n_resampled for l in model.layers]}
    if a.gamma_apothiki:                       # stored Γ bins in place of Γ (prereg Δ7); no womb
        import upsilon7alpha_gamma_apothiki as GA
        if a.koxleias != "G" or a.mitra or a.xoris_gamma:
            raise SystemExit("--gamma-apothiki is for SNN/twin/GRU-Γ without womb")
        roi = GA.AnagnostisGamma(pr, device, root=Path(a.gamma_apothiki), n_steps=total)
    else:
        roi = Roi(pr, a.koxleias, device, n_steps=total if not a.xoris_gamma else 1, workers=a.workers,
                  block=a.block, mitra=mitra, overlap=a.overlap, gamma_graph=a.gamma_graph)
    fixed = None
    if a.xoris_gamma:                          # bins (and targets) of one real step kept in GPU memory
        fixed = roi.get()
        roi.close()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times, losses, pers, extra = [], [], [], []
    t_steady = None
    try:
        for s in range(total):
            if s == a.warm:
                _sync(device)
                t_steady = time.perf_counter()
            t0 = time.perf_counter()
            lam, pk = fixed if fixed is not None else roi.get()
            o = tr.step(lam, s, pk.stoxoi, pk.pedia)
            loss = float(o["loss"])                 # syncs the step
            if not math.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {s}")
            times.append(time.perf_counter() - t0)
            losses.append(loss)
            if a.phase == PRE:
                pers.append([float(v) for v in o["per_h"]])
                if s in (0, a.warm, total - 1):
                    extra.append({"step": s, "epimoni": [float(v) for v in epimoni(lam.float())]})
        _sync(device)
        t_end = time.perf_counter()
        st = roi.stats() if fixed is None else {}
    finally:
        if fixed is None:
            roi.close()
    steady = t_end - t_steady
    tt = np.asarray(times[a.warm:])
    rec.update({
        "t_step_mean_s": steady / a.steps, "t_step_median_s": float(np.median(tt)),
        "t_step_p99_s": float(np.quantile(tt, 0.99)), "t_step_max_s": float(tt.max()),
        "warm_steps_s": times[:a.warm], "loss_first20": float(np.mean(losses[:20])),
        "loss_186_205": float(np.mean(losses[186:206])) if len(losses) >= 196 else None,
        "loss_curve_every10": losses[::10], "loader": st,
        "main_peak_rss_gb": _peak_rss_gb(), "plan_and_setup_s": None,
        "audio_x_realtime": a.B * F.L_S / (steady / a.steps)})
    rec["health_loss_decreases"] = (rec["loss_186_205"] < rec["loss_first20"]) if rec["loss_186_205"] else None
    rec["total_peak_rss_gb"] = rec["main_peak_rss_gb"] + st.get("sum_workers", 0.0)
    if pers:
        rec["per_horizon_last20"] = np.mean(pers[-20:], 0).tolist()
        rec["epimoni"] = extra
    if getattr(roi, "gamma_s", None) and fixed is None:
        g = np.asarray(roi.gamma_s[a.warm:]) if len(roi.gamma_s) > a.warm else np.asarray(roi.gamma_s)
        rec["gamma_serial_s_median"] = float(np.median(g))
        rec["gamma_serial_share_of_step"] = float(np.median(g) / (steady / a.steps))
    if device.type == "cuda":
        rec["gpu_peak_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
        rec["gpu_reserved_peak_gb"] = torch.cuda.max_memory_reserved(device) / 1e9
    if a.phase == SUP:
        rec["sup_loss_is_provisional"] = True
    rec["wall_s_total"] = time.time() - t_start
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=float))
    print(json.dumps({k: v for k, v in rec.items() if k not in ("loss_curve_every10", "guard_sources", "warm_steps_s")},
                     indent=1, ensure_ascii=False, default=float), flush=True)
    return rec


def cmd_gamma_epiloges(a) -> dict:
    """prereg §5: Γ options on synthetic input (B streams x 216 000 samples), before the gate."""
    import upsilon7alpha_koxleias_gamma as G
    dev = torch.device(a.device)
    S, N = a.B, 216000
    gen = torch.Generator(device="cpu").manual_seed(0)
    x = (torch.randn(S, N, generator=gen) * 0.05).to(dev)
    xr = x[:2, :48000 * 2].double().cpu().numpy()

    def bench(f, n=5):
        for _ in range(2):
            f()
        _sync(dev)
        t0 = time.perf_counter()
        for _ in range(n):
            f()
        _sync(dev)
        return (time.perf_counter() - t0) / n

    def rel_err(kg):
        kg2 = type(kg)(n_streams=2, block=kg.block, device=dev, dtype=kg.dtype, params=kg.p, graph=kg.graph)
        b = kg2.process(torch.from_numpy(xr).to(dev, kg.dtype)).double().cpu().numpy()
        worst = 0.0
        for i in range(2):
            ref = G.reference_bins(xr[i], params=kg.p)
            n = min(len(ref), b.shape[1])
            worst = max(worst, float(np.max(np.abs(b[i, :n] - ref[:n]) / np.abs(ref[:n]).clip(1e-12))))
        return worst

    rows = []
    for block in (1200, 2400, 4800, 10800):
        kg = G.KoxleiasGamma(n_streams=S, block=block, device=dev)
        rows.append({"option": f"block {block}", "s_per_step": bench(lambda: (kg.reset(), kg.process(x))),
                     "max_rel_err_vs_f64": rel_err(kg), "admissible": "yes (same model)"})
        del kg
    kg = G.KoxleiasGamma(n_streams=S, block=2400, device=dev, graph=True)
    rows.append({"option": "block 2400 + CUDA graph (per block)",
                 "s_per_step": bench(lambda: (kg.reset(), kg.process(x)), n=3),
                 "max_rel_err_vs_f64": rel_err(kg), "admissible": "yes (same model)"})
    del kg
    p_short = G.ParametroiGamma(response_ms=57.5)
    kg = G.KoxleiasGamma(n_streams=S, block=2400, device=dev, params=p_short)
    rows.append({"option": "taps 57.5 ms (half of 115)", "s_per_step": bench(lambda: (kg.reset(), kg.process(x))),
                 "admissible": "no: changes the 115 ms response of v3 §2.6 (needs Στεφ); measured only"})
    del kg
    rows.append({"option": "fp16", "s_per_step": None,
                 "admissible": "not measurable here: cuFFT half precision needs power-of-two sizes; the "
                               "FFT is 2 x block and every block divides 216 000 = 2^6 3^3 5^3"})
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        # with the model: SNN pretraining step alone, + Γ serial, + Γ of the next step on a 2nd stream
        best = min((r for r in rows if r["admissible"].startswith("yes") and "graph" not in r["option"]),
                   key=lambda r: r["s_per_step"])
        blk = int(best["option"].split()[1])
        kg = G.KoxleiasGamma(n_streams=S, block=blk, device=dev)
        tr = Ekpaideftis(Montelo("snn", 0).to(dev), PRE, 10 ** 6, dev)
        import upsilon7alpha_fortotis as F
        warm = F.BINS_WARM                             # 0.5 s of 4 ms bins (125)
        lam0 = (kg.reset(), kg.process(x))[1][:, warm:].contiguous()
        it = [0]

        def model_only():
            float(tr.step(lam0, it[0])["loss"])
            it[0] += 1

        def serial():
            kg.reset()
            lam = kg.process(x)[:, warm:]
            float(tr.step(lam, it[0])["loss"])
            it[0] += 1

        gs = torch.cuda.Stream(dev)
        nxt = {}

        def launch():
            with torch.cuda.stream(gs):
                kg.reset()
                b = kg.process(x)[:, warm:]
                ev = torch.cuda.Event()
                ev.record(gs)
            nxt["b"], nxt["ev"] = b, ev

        def overlap():
            if not nxt:
                launch()
            b, ev = nxt["b"], nxt["ev"]
            torch.cuda.current_stream(dev).wait_event(ev)
            b.record_stream(torch.cuda.current_stream(dev))
            launch()
            float(tr.step(b, it[0])["loss"])
            it[0] += 1

        t_m = bench(model_only, n=20)
        t_s = bench(serial, n=20)
        t_o = bench(overlap, n=20)
        rows.append({"option": f"SNN step alone (block {blk})", "s_per_step": t_m})
        rows.append({"option": f"SNN step + Γ serial (block {blk})", "s_per_step": t_s,
                     "gamma_marginal_share": (t_s - t_m) / t_s, "admissible": "yes (same model)"})
        rows.append({"option": f"SNN step + Γ of the next step on a 2nd CUDA stream (block {blk})", "s_per_step": t_o,
                     "gamma_marginal_share": (t_o - t_m) / t_o, "admissible": "yes (same model, same bins)"})
        rec_gpu = torch.cuda.max_memory_allocated(dev) / 1e9
    rec = {"B": S, "samples_per_stream": N, "rows": rows, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
           "gpu_peak_gb": rec_gpu if dev.type == "cuda" else None}
    Path(a.out).write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


def cmd_kanonas(a) -> dict:
    """prereg §5-§6 from the gate JSON files of one (B, L) rung."""
    d = Path(a.dir)
    ld = lambda n: json.loads((d / n).read_text())
    snnP, snnS = ld(f"pyli_snn_G_{PRE}{a.tag}.json"), ld(f"pyli_snn_G_{SUP}{a.tag}.json")
    r = kanonas_P_S(snnP["t_step_mean_s"], snnS["t_step_mean_s"])
    rec = {"rung": a.tag, "P_S": r}
    if r["ok"]:
        f0P, f0S = d / f"pyli_snn_G_{PRE}_xorisG{a.tag}.json", d / f"pyli_snn_G_{SUP}_xorisG{a.tag}.json"
        if f0P.exists() and f0S.exists():
            rec["gamma_rule"] = meridio_gamma(r["P"], r["S"], snnP["t_step_mean_s"], snnS["t_step_mean_s"],
                                              ld(f0P.name)["t_step_mean_s"], ld(f0S.name)["t_step_mean_s"])
        arms = {}
        for f in sorted(d.glob(f"pyli_*{a.tag}.json")):
            j = json.loads(f.read_text())
            arms[f.stem] = j["t_step_mean_s"]
        rec["arms_t_step_s"] = arms
        hours = {}
        for kind in ("snn", "twin", "gru"):
            for kx in ("G", "K"):
                fp, fs = d / f"pyli_{kind}_{kx}_{PRE}{a.tag}.json", d / f"pyli_{kind}_{kx}_{SUP}{a.tag}.json"
                if fp.exists() and fs.exists():
                    tp, ts = ld(fp.name)["t_step_mean_s"], ld(fs.name)["t_step_mean_s"]
                    hours[f"{kind}-{kx}"] = (r["P"] * tp + r["S"] * ts) / 3600
        fm = d / f"pyli_snn_G_{PRE}_mitra{a.tag}.json"
        if fm.exists():
            tm = ld(fm.name)["t_step_mean_s"]
            ts = snnS["t_step_mean_s"]
            tp = snnP["t_step_mean_s"]
            hours["M-syn"] = (r["W"] * tm + (r["P"] - r["W"]) * tp + r["S"] * ts) / 3600
            hours["M-kath / M-tyx"] = (r["W"] * tm + r["P"] * tp + r["S"] * ts) / 3600
        rec["run_hours"] = hours
    out = d / f"kanonas{a.tag}.json"
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


def cmd_ekpaidefsi(a) -> None:
    """The long run (pretraining P [+ womb W] then supervised S), with checkpoints every
    a.ckpt_every steps and exact resume. Not started in this step (prereg §8)."""
    import upsilon7alpha_fortotis as F
    if not a.i_know:
        raise SystemExit("the long run is not started in this step (prereg §8); pass --i-know to run")
    device = torch.device(a.device)
    ck = Path(a.ckpt_dir)
    ck.mkdir(parents=True, exist_ok=True)
    model = Montelo(a.kind, a.seed).to(device)
    # pretraining = P_womb womb steps (ProgrammaMitras is off after W) + P clean steps, one optimiser
    # and one OneCycle (prereg §3); then the supervised phase (new optimiser, heads from scratch)
    n_pre = a.P_womb + a.P
    mitra = K.ProgrammaMitras(W=a.P_womb, mode=a.womb_mode) if a.P_womb else None
    phases = [(PRE, n_pre, mitra)] + ([(SUP, a.S, None)] if a.S else [])
    g0 = 0
    for ph_i, (phase, n, mitra_ph) in enumerate(phases):
        tr = Ekpaideftis(model, phase, n, device)
        f = ck / f"phase{ph_i}.pt"
        if f.exists():
            tr.load_state_dict(torch.load(f, map_location=device, weights_only=False))
        if tr.n_done >= n:
            g0 += n
            continue
        pr = F.Programma(piges_stadio1(phase, a.omilia), a.B, "proaskisi" if phase == PRE else "epivlepomeno")
        start = tr.n_done
        # loader steps are phase-local (pure function of (step, lane)); seeds use the global step.
        # With --gamma-apothiki the womb steps stream Γ and every other step reads the store (prereg Δ7).
        import upsilon7alpha_gamma_apothiki as GA
        stored = bool(a.gamma_apothiki) and a.koxleias == "G"
        for kind_seg, s_a, s_b in GA.tmimata(start, n, mitra_ph.W if mitra_ph is not None else 0, stored):
            if kind_seg == "apothiki":
                roi = GA.AnagnostisGamma(pr, device, root=Path(a.gamma_apothiki), start_step=s_a, n_steps=s_b - s_a)
            else:
                roi = Roi(pr, a.koxleias, device, start_step=s_a, n_steps=s_b - s_a, workers=a.workers,
                          mitra=mitra_ph, overlap=a.overlap, gamma_graph=a.gamma_graph)
            try:
                for s in range(s_a, s_b):
                    lam, pk = roi.get()
                    if pk.step != s:
                        raise RuntimeError(f"batch of step {pk.step} at step {s}")
                    o = tr.step(lam, g0 + s, pk.stoxoi, pk.pedia)
                    if not math.isfinite(float(o["loss"])):
                        raise RuntimeError(f"non-finite loss at phase {ph_i} step {s}")
                    if (s + 1) % a.ckpt_every == 0 or s + 1 == n:
                        tmp = f.with_suffix(".tmp")
                        torch.save(tr.state_dict(), tmp)
                        os.replace(tmp, f)
            finally:
                roi.close()
        g0 += n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("pyli")
    g.add_argument("--kind", choices=("snn", "twin", "gru"), required=True)
    g.add_argument("--koxleias", choices=("G", "K"), default="G")
    g.add_argument("--phase", choices=(PRE, SUP), required=True)
    g.add_argument("--B", type=int, default=32)
    g.add_argument("--L", type=float, default=4.0)
    g.add_argument("--steps", type=int, default=200)
    g.add_argument("--warm", type=int, default=5)
    g.add_argument("--workers", type=int, default=16)
    g.add_argument("--block", type=int, default=2400)
    g.add_argument("--overlap", action="store_true")
    g.add_argument("--gamma-graph", action="store_true", help="Γ front end as CUDA graph per block")
    g.add_argument("--mitra", action="store_true")
    g.add_argument("--xoris-gamma", action="store_true")
    g.add_argument("--no-graph", action="store_true")
    g.add_argument("--omilia", choices=("synth", "train"), default="synth")
    g.add_argument("--gamma-apothiki", default=None, help="root of a Γ store: read bins instead of Γ (prereg Δ7)")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--budget-steps", type=int, default=25000, help="OneCycle length (realistic lr profile)")
    g.add_argument("--device", default="cuda")
    g.add_argument("--out", required=True)
    e = sub.add_parser("gamma-epiloges")
    e.add_argument("--B", type=int, default=32)
    e.add_argument("--device", default="cuda")
    e.add_argument("--out", required=True)
    k = sub.add_parser("kanonas")
    k.add_argument("--dir", default=str(OUT))
    k.add_argument("--tag", default="")
    t = sub.add_parser("ekpaidefsi")
    t.add_argument("--kind", choices=("snn", "twin", "gru"), required=True)
    t.add_argument("--koxleias", choices=("G", "K"), default="G")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--B", type=int, default=32)
    t.add_argument("--P", type=int, required=True)
    t.add_argument("--P-womb", type=int, default=0)
    t.add_argument("--womb-mode", choices=("ordered", "random"), default="ordered")
    t.add_argument("--S", type=int, default=0)
    t.add_argument("--workers", type=int, default=16)
    t.add_argument("--overlap", action="store_true")
    t.add_argument("--gamma-graph", action="store_true")
    t.add_argument("--omilia", choices=("synth", "train"), default="train")
    t.add_argument("--gamma-apothiki", default=None, help="root of a Γ store for the steps without womb (prereg Δ7)")
    t.add_argument("--ckpt-dir", required=True)
    t.add_argument("--ckpt-every", type=int, default=1000)
    t.add_argument("--device", default="cuda")
    t.add_argument("--i-know", action="store_true")
    a = p.parse_args(argv)
    {"pyli": cmd_pyli, "gamma-epiloges": cmd_gamma_epiloges, "kanonas": cmd_kanonas,
     "ekpaidefsi": cmd_ekpaidefsi}[a.cmd](a)


if __name__ == "__main__":
    main()
