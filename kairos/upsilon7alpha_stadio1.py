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
  Supervised phase (prereg_epivlepsi.md, 22:17 EET, written before any supervised training): onset
  population of 32 LIF (a = b = 0) on layer 2; onset loss per domain = BCE against a Gaussian target
  (sigma 10 ms) outside don't-care + quantity loss normalised by the grid mass of one Gaussian, equal
  weight per domain; stop-gradient heads: identity (onset and silence-start segments, 41 classes),
  silence per bin, sub-bin offset with one output per delay delta = 0..24 ms; separate grad clipping
  for the heads.
- Events, θ and δ (prereg_epivlepsi §2, Δε1-Δε2): count >= θ with a 28 ms refractory time, time =
  4 ms (b - d + o_d(b)); one θ and one δ for all domains, argmax of F̄ (speech F1@20, music and other
  sounds F1@50) on the tuning sets only (`rythmisi`), final checkpoint (no early stopping).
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
  python upsilon7alpha_stadio1.py ekpaidefsi --kind snn --seed 0 --P 15000 --S 25000 --gamma-apothiki \
         --ckpt-dir DIR --i-know                       (the long run, with health checks and exact resume)
  python upsilon7alpha_stadio1.py rythmisi --ckpt DIR/epivlepomeno.pt --out F.json   (θ, δ; tuning sets)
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
GAMMA_ROOT = Path.home() / ".cache/kairos/upsilon7alpha/gamma_bins"      # = upsilon7alpha_gamma_apothiki.ROOT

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
ID_CLASSES = PHONES + ["spn", "sil"]        # 41 (prereg §2; prereg_epivlepsi §1)
SEED_NEVRO = "20261205:upsilon7alpha:stadio1:nevro"
SEED_DROPOUT = "20261205:upsilon7alpha:stadio1:dropout"
SEED_AXIO = "20261205:upsilon7alpha:stadio1:axiologisi"
# supervised phase (prereg_epivlepsi.md, 22:17)
DELAYS_BINS = tuple(range(7))                # delta = 0, 4, ..., 24 ms (v3 §2.6)
Z_GAUSS = SIGMA_S * math.sqrt(2 * math.pi) / (DT_MS / 1000)   # 6.267: grid mass of one Gaussian target
EDGE_START_BINS = 8                          # 32 ms: no onset loss / no scoring at the clip start
EDGE_END_S = 0.028                           # no scoring in the last 28 ms of a clip
LAMBDA_Q = 1.0
THETA_SNN = tuple(float(v) for v in range(1, N_POP + 1))
THETA_TWIN = tuple(0.25 * k for k in range(1, 4 * N_POP + 1))
TOL_TUNE_S = {"omilia": 0.020, "mousiki": 0.050, "alloi": 0.050}   # main tolerances per domain (v2)
POP_DEAD, POP_SAT = 1e-3, 0.9                # supervised health (prereg_epivlepsi §5)
HEALTH_SUP_START, HEALTH_SUP_WINDOW, HEALTH_PRE_WINDOW = 5000, 2000, 1000
GPU_MAX_GB, RSS_MAX_GB = 14.0, 18.0
F_OM_FLOOR = 0.50                            # stop point after SNN-Γ seed 0 (prereg_epivlepsi §5.4)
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
            self.k_metat = nn.Linear(d, len(DELAYS_BINS))           # one offset output per delay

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
        return [p for grp in self.clip_groups(phase) for p in grp]

    def clip_groups(self, phase: str) -> list:
        """Parameter groups clipped separately. Pretraining: one group. Supervised: (cortex +
        population) and the stop-gradient heads (prereg_epivlepsi §1)."""
        ps = self.cortex_parameters()
        if phase == PRE:
            return [ps + list(self.kefales.parameters())]
        ps = ps + [p for p in self.plithysmos.parameters() if p.requires_grad]
        heads = [p for m in (self.k_taut, self.k_siopi, self.k_metat) for p in m.parameters()]
        return [ps, heads]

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


DOMAINS = ("omilia", "mousiki", "alloi")      # = upsilon7alpha_fortotis.PEDIA (loss masks only, never an input)


def _boundaries(t_s: np.ndarray, labs: list, siopi: np.ndarray, T: int, grid_s: float) -> list:
    """Identity-head segments of a speech lane: boundaries = onsets (phone label) and starts of
    silence intervals (label 'sil'); segment k = [b_k, b_{k+1}) (prereg_epivlepsi §1)."""
    sil = ID_CLASSES.index("sil")
    spn = ID_CLASSES.index("spn")
    bd = [(int(min(int(t / grid_s), T - 1)), 0, ID_CLASSES.index(ph) if ph in ID_CLASSES else spn)
          for t, ph in zip(t_s, labs)]
    sv = np.asarray(siopi[:T], bool)
    rise = np.flatnonzero(sv & ~np.concatenate([[False], sv[:-1]]))
    bd += [(int(r), 1, sil) for r in rise]
    bd.sort()
    out = []
    for k, (b0, _, y) in enumerate(bd):
        e = bd[k + 1][0] if k + 1 < len(bd) else T
        if e > b0:
            out.append((b0, e, y))
    return out


def stoxoi_tanystes(stoxoi: list, pedia: list, T: int, device, grid_s: float = DT_MS / 1000) -> dict:
    """Grid targets of the loader (`stoxoi_plegmatos`) -> tensors of the supervised loss
    (prereg_epivlepsi §1): Gaussian onset target g, care mask (don't-care zones and the first
    EDGE_START_BINS bins off), onset count N (bins >= EDGE_START_BINS), domain index, speech
    silence, sub-bin offsets, identity segments (onsets + silence starts)."""
    B = len(stoxoi)
    c = (np.arange(T) + 0.5) * grid_s
    g = np.zeros((B, T), np.float32)
    care = np.ones((B, T), np.float32)
    care[:, :EDGE_START_BINS] = 0.0
    N = np.zeros(B, np.float32)
    dom = np.full(B, -1, np.int64)
    speech = np.zeros(B, np.float32)
    siopi = np.zeros((B, T), np.float32)
    off = np.zeros((B, T), np.float32)
    offm = np.zeros((B, T), np.float32)
    seg_lane, seg_a, seg_b, seg_y = [], [], [], []
    for l, (st, d) in enumerate(zip(stoxoi, pedia)):
        if d in DOMAINS:
            dom[l] = DOMAINS.index(d)
        if st is None:
            continue
        t = np.asarray(st["enarxeis_s"], np.float64)
        if len(t):
            g[l] = np.exp(-(c[None, :] - t[:, None]) ** 2 / (2 * SIGMA_S ** 2)).max(0)
        care[l] *= ~np.asarray(st["adiafora"][:T], bool)
        N[l] = float(np.sum(t >= EDGE_START_BINS * grid_s))
        m = np.isfinite(st["metatopisi"][:T])
        off[l, m] = st["metatopisi"][:T][m]
        offm[l] = m
        if d == "omilia" and st.get("siopi") is not None:
            speech[l] = 1.0
            siopi[l] = st["siopi"][:T]
            for a_, b_, y in _boundaries(t, st.get("tautotites") or [], st["siopi"], T, grid_s):
                seg_lane.append(l)
                seg_a.append(a_)
                seg_b.append(b_)
                seg_y.append(y)
    tt = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=device)
    return {"g": tt(g), "care": tt(care), "N": tt(N), "dom": tt(dom, torch.long), "speech": tt(speech),
            "siopi": tt(siopi), "off": tt(off), "offm": tt(offm), "seg_lane": tt(seg_lane, torch.long),
            "seg_a": tt(seg_a, torch.long), "seg_b": tt(seg_b, torch.long), "seg_y": tt(seg_y, torch.long)}


def apoleia_enarxis(p: torch.Tensor, st: dict):
    """Onset loss (prereg_epivlepsi §1). p (B, T) population fraction. Per lane BCE over care bins +
    quantity |sum care p - Z N| / (Z max(1, N)); mean per domain; mean over the domains present."""
    p = p.clamp(1e-4, 1 - 1e-4)
    care = st["care"]
    g = st["g"]
    # BCE written out (p is clamped, so it equals Fn.binary_cross_entropy) so that a non-finite value
    # reaches the trainer's health check instead of raising inside the loss
    bce = (-(g * torch.log(p) + (1 - g) * torch.log1p(-p)) * care).sum(1) / care.sum(1).clamp_min(1)
    q = ((p * care).sum(1) - Z_GAUSS * st["N"]).abs() / (Z_GAUSS * st["N"].clamp_min(1))
    lane = bce + LAMBDA_Q * q
    dom = st["dom"]
    D = (dom[:, None] == torch.arange(len(DOMAINS), device=dom.device)[None, :]).to(p.dtype)   # (B, 3)
    if float(D.sum()) == 0:                    # no domain labels (pretraining-like test input): one group
        D = torch.ones_like(p[:, :1])
    cnt = D.sum(0)
    present = (cnt > 0).to(p.dtype)
    per_dom = (D * lane[:, None]).sum(0) / cnt.clamp_min(1)
    loss = (per_dom * present).sum() / present.sum()
    return loss, {"bce": (bce[:, None] * D).sum() / cnt.sum(), "qty": (q[:, None] * D).sum() / cnt.sum(),
                  "per_dom": per_dom.detach()}


def apoleia_metatopisis(o: torch.Tensor, off: torch.Tensor, offm: torch.Tensor) -> torch.Tensor:
    """o (B, T, 7) offset-head outputs in [0, 1]; output d at bin b predicts the sub-bin offset of
    the first onset of bin b - d (masked where b - d has none). Mean over d of the masked MSE."""
    T = o.shape[1]
    per = []
    for d in DELAYS_BINS:
        m = offm[:, :T - d]
        per.append(((o[:, d:, d] - off[:, :T - d]) ** 2 * m).sum() / m.sum().clamp_min(1))
    return sum(per) / len(per)


def apoleia_sup(m: Montelo, h: torch.Tensor, pop: torch.Tensor, st: dict):
    """Supervised loss (prereg_epivlepsi §1): onset loss (per domain, with the quantity loss) through
    the population into the cortex, + stop-gradient heads (identity incl. 'sil' segments, silence,
    offset per delay)."""
    l_on, on_parts = apoleia_enarxis(pop.mean(-1), st)
    hd = h.detach()
    sp = st["speech"][:, None].expand_as(st["care"])
    l_sil = (Fn.binary_cross_entropy_with_logits(m.k_siopi(hd).squeeze(-1), st["siopi"], reduction="none")
             * sp).sum() / sp.sum().clamp_min(1)
    l_off = apoleia_metatopisis(torch.sigmoid(m.k_metat(hd)), st["off"], st["offm"])
    l_id = hd.new_zeros(())
    if len(st["seg_y"]):
        cs = torch.cat([hd.new_zeros(hd.shape[0], 1, hd.shape[2]), hd.cumsum(1)], 1)   # (B, T+1, d)
        la, a, b = st["seg_lane"], st["seg_a"], st["seg_b"]
        mean = (cs[la, b] - cs[la, a]) / (b - a).to(hd.dtype)[:, None]
        l_id = Fn.cross_entropy(m.k_taut(mean), st["seg_y"])
    # 0 * sum(h): every graph output gets an explicit (zero) gradient
    loss = l_on + l_sil + l_off + l_id + 0.0 * h.sum()
    parts = {"onset": l_on.detach(), "bce": on_parts["bce"].detach(), "qty": on_parts["qty"].detach(),
             "siopi": l_sil.detach(), "metat": l_off.detach(), "taut": l_id.detach()}
    for k, d in enumerate(DOMAINS):
        parts[f"onset_{d}"] = on_parts["per_dom"][k]
    return loss, parts


def gegonota_row(c: np.ndarray, theta: float, refr: int = REFRACTORY_POP_STEPS) -> np.ndarray:
    """Event bins of one count row: c >= theta, then a refractory time of `refr` bins (greedy, first
    first). Candidate jump pointers + a pointer chase: linear in the number of candidates."""
    idx = np.flatnonzero(np.asarray(c) >= theta)
    if len(idx) == 0:
        return idx
    nxt = np.searchsorted(idx, idx + refr, side="left").tolist()
    out, i, n = [], 0, len(idx)
    while i < n:
        out.append(i)
        i = nxt[i]
    return idx[out]


def gegonota(pop_count: torch.Tensor, theta: float, refr: int = REFRACTORY_POP_STEPS) -> list:
    """Events of the onset population: count >= theta, refractory `refr` steps (per lane, CPU)."""
    return [gegonota_row(row, theta, refr).astype(int).tolist() for row in pop_count.detach().cpu().numpy()]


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
        self.groups = model.clip_groups(phase)
        self.params = [p for g in self.groups for p in g]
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
            out["per_h"] = [v.detach() for v in per]     # no autograd graph may outlive the step (a later
            #                                              CUDA-graph capture would see stale nodes)
        else:
            h, pop = self._forward(x)
            st = stoxoi_tanystes(stoxoi, pedia, lam.shape[1], self.device)
            loss, parts = apoleia_sup(self.m, h, pop, st)
            out.update(parts)
            out["pop_rate"] = pop.detach().mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gns = [torch.nn.utils.clip_grad_norm_(g, self.clip) for g in self.groups]
        gn = gns[0]
        if len(gns) > 1:
            out["grad_norm_heads"] = gns[1].detach()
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


# ---------------------------------------------------------------- tuning sets: events, scoring, θ and δ

CLIP_S = 4.0                                  # loader clip (L)
GAP_S = 10.0                                  # clips are laid end to end GAP_S apart (> any window)


class SynoloAxio:
    """Model outputs on one tuning set, clip by clip (prereg_epivlepsi §2): population count per
    bin (n, T), offset-head outputs (n, T, 7), reference onsets and don't-care zones per clip.
    Clip k is placed at k * GAP_S on one timeline, so one matching call scores the whole set."""

    def __init__(self, onoma: str, pedio: str, counts: np.ndarray, off: np.ndarray, refs: list, zones: list,
                 T: int, grid_s: float = DT_MS / 1000, clip_s: float = CLIP_S):
        self.onoma, self.pedio, self.T, self.grid_s, self.clip_s = onoma, pedio, int(T), grid_s, clip_s
        self.counts = np.asarray(counts, np.float32)
        self.off = np.asarray(off, np.float32)
        self.n = len(self.counts)
        lo, hi = EDGE_START_BINS * grid_s, clip_s - EDGE_END_S
        r = []
        for k, t in enumerate(refs):
            t = np.asarray(t, np.float64)
            r.append(k * GAP_S + t[(t >= lo) & (t < hi)])
        self.ref = np.sort(np.concatenate(r)) if r else np.zeros(0)
        za, zb = [], []
        for k, zz in enumerate(zones):
            for a_, b_ in zz:
                za.append(k * GAP_S + a_)
                zb.append(k * GAP_S + b_)
        self.za, self.zb = _merge_zones(np.asarray(za, np.float64), np.asarray(zb, np.float64))
        self._ev = {}

    def gegonota(self, theta: float) -> tuple:
        """(clip, bin) of every event at threshold theta (cached; independent of the delay)."""
        if theta not in self._ev:
            pad = REFRACTORY_POP_STEPS + 1
            row = np.concatenate([self.counts, np.zeros((self.n, pad), np.float32)], 1).ravel()
            ev = gegonota_row(row, theta)
            self._ev = {theta: divmod(ev, self.T + pad)}
        return self._ev[theta]

    def chronoi(self, theta: float, d: int, offset: bool = True) -> np.ndarray:
        """Event times on the set timeline: t = grid (b - d + o_d(b)), kept in [32 ms, L - 28 ms)."""
        k, b = self.gegonota(theta)
        o = self.off[k, b, d] if offset else np.full(len(b), 0.5)
        t = (b - d + o) * self.grid_s
        keep = (t >= EDGE_START_BINS * self.grid_s) & (t < self.clip_s - EDGE_END_S)
        return k[keep] * GAP_S + t[keep]


def _merge_zones(za: np.ndarray, zb: np.ndarray) -> tuple:
    if len(za) == 0:
        return za, zb
    o = np.argsort(za, kind="stable")
    za, zb = za[o], zb[o]
    A, Bz = [za[0]], [zb[0]]
    for a_, b_ in zip(za[1:], zb[1:]):
        if a_ <= Bz[-1]:
            Bz[-1] = max(Bz[-1], b_)
        else:
            A.append(a_)
            Bz.append(b_)
    return np.asarray(A), np.asarray(Bz)


def _in_zones(x: np.ndarray, za: np.ndarray, zb: np.ndarray) -> np.ndarray:
    if len(za) == 0:
        return np.zeros(len(x), bool)
    i = np.searchsorted(za, x, side="right") - 1
    return (i >= 0) & (x < zb[np.clip(i, 0, None)])


def _near(x: np.ndarray, ref: np.ndarray, w: float) -> np.ndarray:
    if len(ref) == 0:
        return np.zeros(len(x), bool)
    j = np.searchsorted(ref, x)
    dl = np.abs(x - ref[np.clip(j - 1, 0, len(ref) - 1)])
    dr = np.abs(ref[np.clip(j, 0, len(ref) - 1)] - x)
    return np.minimum(dl, dr) <= w + 1e-12


def kratoumena(est: np.ndarray, S: "SynoloAxio", w: float) -> np.ndarray:
    """Estimates that are scored: an estimate inside a don't-care zone with no reference within w can
    never be a hit, and is not counted as a false positive (v2: FP outside the zones only)."""
    drop = _in_zones(est, S.za, S.zb) & ~_near(est, S.ref, w)
    return est[~drop]


def tp_greedy(ref: np.ndarray, est: np.ndarray, w: float, errs: Optional[list] = None) -> int:
    """Maximum-cardinality strict 1:1 matching count with |e - r| <= w (sorted inputs): refs in order,
    each takes the earliest free estimate in its window. Same count as `metrikes.antistoixisi`
    (tested), fast enough for the θ x δ sweep. errs: if given, the signed errors e - r of the pairs
    are appended (for the tie-break of prereg_epivlepsi Δε1)."""
    e = est.tolist()
    j, n, tp = 0, len(e), 0
    for r in ref.tolist():
        lo, hi = r - w, r + w
        while j < n and e[j] < lo:
            j += 1
        if j < n and e[j] <= hi:
            tp += 1
            if errs is not None:
                errs.append(e[j] - r)
            j += 1
    return tp


def vathmos(S: "SynoloAxio", est: np.ndarray, w: float, errs: Optional[list] = None) -> tuple:
    """(TP, N_ref, N_est scored) of one set at window w."""
    est = kratoumena(est, S, w)
    return tp_greedy(S.ref, est, w, errs), len(S.ref), len(est)


def _f(tp: int, nr: int, ne: int) -> float:
    return 0.0 if nr == 0 or ne == 0 else 2.0 * tp / (nr + ne)


def F_bar(per_set: dict, sets: list, domains=DOMAINS) -> tuple:
    """F̄ = mean over the domains present of (mean over the domain's sets of F) (v2)."""
    Fd = {}
    for d in domains:
        fs = [per_set[S.onoma] for S in sets if S.pedio == d]
        if fs:
            Fd[d] = float(np.mean(fs))
    return (float(np.mean(list(Fd.values()))) if Fd else 0.0), Fd


def rythmisi_theta_delta(sets: list, thetas, delays=DELAYS_BINS) -> dict:
    """prereg_epivlepsi §2 and Δε1: one θ and one δ for all domains, argmax of F̄ on the tuning sets at
    the main tolerance of each domain; exact ties -> smaller |median signed error| of the matched
    pairs (all sets pooled, ms rounded to 1e-6), then smaller δ, then smaller θ. Also: best F̄ per δ
    and the speech-only variant (descriptive)."""
    grid = []
    for th in thetas:
        for d in delays:
            per, errs = {}, []
            for S in sets:
                tp, nr, ne = vathmos(S, S.chronoi(th, d), TOL_TUNE_S[S.pedio], errs)
                per[S.onoma] = _f(tp, nr, ne)
            fb, Fd = F_bar(per, sets)
            bias = round(abs(float(np.median(errs))) * 1000, 6) if errs else float("inf")
            grid.append({"theta": float(th), "delta_ms": DT_MS * d, "d": int(d), "F_bar": fb, "F_dom": Fd, "F_set": per,
                         "abs_median_err_ms": bias})
    key = lambda g: (g["F_bar"], -g["abs_median_err_ms"], -g["d"], -g["theta"])
    best = max(grid, key=key)
    per_delta = {}
    for d in delays:
        gd = [g for g in grid if g["d"] == d]
        b = max(gd, key=key)
        per_delta[f"{DT_MS * d:g}"] = {"theta": b["theta"], "F_bar": b["F_bar"], "F_dom": b["F_dom"]}
    out = {"theta": best["theta"], "delta_ms": best["delta_ms"], "d": best["d"], "F_bar": best["F_bar"],
           "F_dom": best["F_dom"], "F_set": best["F_set"], "abs_median_err_ms": best["abs_median_err_ms"],
           "n_tied_F_bar": sum(1 for g in grid if g["F_bar"] == best["F_bar"]), "per_delta": per_delta,
           "delta_at_limit": bool(best["d"] == max(delays)), "n_grid": len(grid)}
    if any(S.pedio == "omilia" for S in sets):
        ko = lambda g: (g["F_dom"].get("omilia", 0.0), -g["abs_median_err_ms"], -g["d"], -g["theta"])
        bo = max(grid, key=ko)
        out["omilia_only"] = {"theta": bo["theta"], "delta_ms": bo["delta_ms"], "F_omilia": bo["F_dom"]["omilia"],
                              "F_bar_at_it": bo["F_bar"]}
    return out


def anafora_synolou(S: "SynoloAxio", theta: float, d: int) -> dict:
    """Full metrics of one set at (θ, δ): P/R/F at ±5/20/25/50 ms (strict 1:1, `metrikes`), timing
    errors, event rate; the same with bin-centre times (no offset head), descriptive."""
    import upsilon7alpha_metrikes as MT
    out = {"n_clips": S.n, "n_ref": int(len(S.ref)), "hours": S.n * S.clip_s / 3600}
    for label, use_off in (("offset_head", True), ("bin_centre", False)):
        est_all = S.chronoi(theta, d, use_off)
        r = {"windows": {}}
        for w in MT.WINDOWS_MS:
            est = kratoumena(est_all, S, w / 1000)
            ri, ei = MT.antistoixisi(S.ref, est, w / 1000)
            tp = len(ri)
            p_, r_, f_ = MT._prf(tp, len(S.ref), len(est))
            r["windows"][f"{w:g}"] = {"tp": tp, "fp": len(est) - tp, "fn": len(S.ref) - tp, "p": p_, "r": r_, "f": f_}
        est = kratoumena(est_all, S, MT.TIMING_WINDOW_MS / 1000)
        ri, ei = MT.antistoixisi(S.ref, est, MT.TIMING_WINDOW_MS / 1000)
        r["timing"] = MT.timing_stats(est[ei] - S.ref[ri])
        r["n_est"] = int(len(est_all))
        out[label] = r
    span = S.n * (S.clip_s - EDGE_END_S - EDGE_START_BINS * S.grid_s)
    out["events_per_s"] = out["offset_head"]["n_est"] / max(span, 1e-9)
    out["events_per_onset"] = out["offset_head"]["n_est"] / max(1, len(S.ref))
    return out


def stoxos_5ms_perigrafika(sets: list, theta: float, d: int) -> dict:
    """The 5 ms target, descriptive here (prereg_epivlepsi §2): latency from MAESTRO validation,
    judged on IDMT tuning, and the reverse."""
    import upsilon7alpha_metrikes as MT
    by = {S.onoma: S for S in sets}
    out = {}
    for a_, b_ in (("maestro_validation", "idmt_rythmisi"), ("idmt_rythmisi", "maestro_validation")):
        if a_ in by and b_ in by:
            A, Bs = by[a_], by[b_]
            try:
                r = MT.stoxos_5ms([(A.ref, A.chronoi(theta, d))], [(Bs.ref, Bs.chronoi(theta, d))],
                                  tune_ids=[a_], judged_ids=[b_])
            except ValueError as e:                  # e.g. no matched pair (dead detector)
                r = {"error": str(e)}
            out[f"L_{a_}__judged_{b_}"] = r
    return out


def ekbasi_rythmisis(sets: list, kind: str, heads: Optional[dict] = None, tune_domains: Optional[tuple] = None) -> dict:
    """θ, δ and the report of prereg_epivlepsi §2, with the stop point of §5.4. tune_domains: θ/δ
    tuned on the sets of these domains only (transfer arm: no speech); every set is still reported."""
    thetas = THETA_SNN if kind == "snn" else THETA_TWIN
    tune = rythmisi_theta_delta([S for S in sets if tune_domains is None or S.pedio in tune_domains], thetas)
    if tune_domains is not None:
        tune["tune_domains"] = list(tune_domains)
    rep = {"tuning": tune, "sets": {S.onoma: {"pedio": S.pedio, **anafora_synolou(S, tune["theta"], tune["d"])}
                                    for S in sets}}
    rep["stoxos_5ms_descriptive"] = stoxos_5ms_perigrafika(sets, tune["theta"], tune["d"])
    om = [S for S in sets if S.pedio == "omilia"]
    if om:
        epo = rep["sets"][om[0].onoma]["events_per_onset"]
        rep["quantity_ratio_omilia"] = epo
        rep["quantity_ratio_in_0.5_2"] = bool(0.5 <= epo <= 2.0)
    if om and "omilia" not in tune["F_dom"]:
        # transfer (no speech in training or tuning): speech is descriptive only, no failure rule, no stop point
        rep["quantity_ratio_in_0.5_2"] = None
        rep["F_omilia_descriptive"] = rep["sets"][om[0].onoma]["offset_head"]["windows"]["20"]["f"]
    elif om:
        F_om = tune["F_dom"]["omilia"]
        rep["stop_point"] = {"F_omilia": F_om, "floor": F_OM_FLOOR, "continue": bool(F_om >= F_OM_FLOOR),
                             "rule": "prereg_epivlepsi §5.4: if F_om < 0.50 after SNN-Γ seed 0, the other runs "
                                     "are not started; reported to Στεφ"}
    rep["F_dom_below_0.5"] = {d: v < 0.5 for d, v in tune["F_dom"].items()}
    if heads:
        rep["heads"] = heads
    return rep


@torch.no_grad()
def exodoi_axiologisis(m: Montelo, lam: torch.Tensor, gen: Optional[torch.Generator]) -> dict:
    """Eval-mode outputs of one batch: population count (B, T), offset heads (B, T, 7), silence
    logits (B, T) and the layer-2 output (for the identity head)."""
    m.eval()
    x = nevro(lam, m.kind, gen if m.kind == "snn" else None)
    h = m.core(x)
    pop = m.plithysmos(h, DT_MS)
    return {"count": pop.sum(-1), "off": torch.sigmoid(m.k_metat(h)), "sil": m.k_siopi(h).squeeze(-1), "h": h}


class SyllektisSynolou:
    """Collects the outputs of the batches of one tuning set into a `SynoloAxio`, with the
    identity-head accuracy on the MFA segments and the per-bin silence accuracy (speech)."""

    def __init__(self, onoma: str, pedio: str):
        self.onoma, self.pedio = onoma, pedio
        self.counts, self.off, self.refs, self.zones = [], [], [], []
        self.id_ok = self.id_n = self.sil_ok = self.sil_n = 0
        self.T = None

    def add(self, m: Montelo, o: dict, stoxoi: list, n_valid: int) -> None:
        T = o["count"].shape[1]
        self.T = T
        grid_s = DT_MS / 1000
        self.counts.append(o["count"][:n_valid].float().cpu().numpy())
        self.off.append(o["off"][:n_valid].float().cpu().numpy())
        for st in stoxoi[:n_valid]:
            self.refs.append(np.asarray(st["enarxeis_s"], np.float64))
            a = np.asarray(st["adiafora"][:T], bool)
            # don't-care bins -> intervals [start, end) in seconds
            edges = np.flatnonzero(np.diff(np.concatenate([[0], a.astype(np.int8), [0]])))
            self.zones.append([(s_ * grid_s, e_ * grid_s) for s_, e_ in zip(edges[::2], edges[1::2])])
        if self.pedio == "omilia":
            st_t = stoxoi_tanystes(stoxoi[:n_valid], [self.pedio] * n_valid, T, o["h"].device)
            if len(st_t["seg_y"]):
                h = o["h"][:n_valid]
                cs = torch.cat([h.new_zeros(h.shape[0], 1, h.shape[2]), h.cumsum(1)], 1)
                la, a_, b_ = st_t["seg_lane"], st_t["seg_a"], st_t["seg_b"]
                mean = (cs[la, b_] - cs[la, a_]) / (b_ - a_).to(h.dtype)[:, None]
                pred = m.k_taut(mean).argmax(-1)
                self.id_ok += int((pred == st_t["seg_y"]).sum())
                self.id_n += int(len(pred))
            sp = st_t["speech"][:, None].expand(-1, T) > 0
            ok = ((o["sil"][:n_valid] > 0) == (st_t["siopi"] > 0.5)) & sp
            self.sil_ok += int(ok.sum())
            self.sil_n += int(sp.sum())

    def synolo(self) -> "SynoloAxio":
        return SynoloAxio(self.onoma, self.pedio, np.concatenate(self.counts), np.concatenate(self.off),
                          self.refs, self.zones, self.T)

    def heads(self) -> dict:
        return {"identity_acc_mfa_segments": self.id_ok / self.id_n if self.id_n else None, "n_segments": self.id_n,
                "silence_bin_acc": self.sil_ok / self.sil_n if self.sil_n else None}


def elegxos_rythmisis(p) -> None:
    """Only tuning sources may enter the tuning (prereg_epivlepsi §4); the source's own guard must pass."""
    if p.rolos != "rythmisi":
        raise RuntimeError(f"source {p.onoma} has role {p.rolos}: only 'rythmisi' sources are allowed in tuning")
    r = p.elegxos()
    if r.get("forbidden_hits", 0) or r.get("list_sha256_ok") is False:
        raise RuntimeError(f"guard failed for tuning source {p.onoma}: {r}")


def piges_rythmisis() -> list:
    """The tuning sets of prereg_epivlepsi §2: [(name, domain, source)], guarded."""
    import upsilon7alpha_fortotis as F
    sets = [("libri_rythmisi", F.OMILIA, F.pigi_libri("rythmisi")),
            ("maestro_validation", F.MOUSIKI, F.pigi_maestro("validation")),
            ("idmt_rythmisi", F.MOUSIKI, F.pigi_idmt("rythmisi")),
            ("fsd50k_rythmisi", F.ALLOI, F.PigiScaper("rythmisi")),
            ("dcase_rythmisi", F.ALLOI, F.pigi_dcase("rythmisi"))]
    for _, _, p in sets:
        elegxos_rythmisis(p)
    return sets


def _clips_of(p, pedio: str) -> list:
    import upsilon7alpha_fortotis as F
    out = []
    for i, dur in enumerate(p.diarkeies()):
        for t in F.plakostrosi(float(dur)):
            s0 = int(round(t * F.FS))
            out.append(F.Apospasma(pedio, 0, i, s0, f"{p.onoma}:{i}:{s0}"))
    return out


def paketa_synolou(p, pedio: str, B: int, workers: int):
    """Batches of the clips of one source in tiling order: lists of `paragogi` results (audio with the
    frozen per-clip augmentation, grid targets). workers = 0: inline."""
    import concurrent.futures as cf
    import multiprocessing as mp
    import upsilon7alpha_fortotis as F
    clips = _clips_of(p, pedio)
    piges = {pedio: [p]}
    if workers <= 0:
        for k in range(0, len(clips), B):
            yield [F.paragogi(piges, a) for a in clips[k:k + B]]
        return
    ex = cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver"), initializer=F._init_worker,
                                initargs=(piges,))
    try:
        futs, nxt = [], 0
        ahead = 4 * B
        for k in range(0, len(clips), B):
            while nxt < len(clips) and nxt < k + ahead:
                futs.append(ex.submit(F._job, clips[nxt]))
                nxt += 1
            yield [futs[i].result() for i in range(k, min(k + B, len(clips)))]
            for i in range(k, min(k + B, len(clips))):
                futs[i] = None
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


class _KoxleiesAxiologisis:
    """Κ for evaluation: B independent cochleas (CARFAC v3 + synapse, same construction as in
    MixaniProfortosis), the shared Κ input gain of the training loader (_PigiK), each clip from rest
    (reset), processed in C++ threads (ctypes releases the GIL). -> (B, T, 84, 3) without warm-up."""

    def __init__(self, B: int, threads: int = 32):
        import concurrent.futures as cf
        import upsilon7alpha_fortotis as F
        self.F = F
        self.g = np.float32(10 ** (F.KERDOS_K_DB / 20))
        self.koxlies = [K.Koxleias() for _ in range(B)]
        self.ex = cf.ThreadPoolExecutor(max(1, min(threads, B)))

    def _one(self, i: int, x: np.ndarray) -> np.ndarray:
        c = self.koxlies[i]
        c.reset()
        return c.process(x * self.g)

    def process(self, audio: np.ndarray) -> np.ndarray:
        bins = list(self.ex.map(self._one, range(len(audio)), list(audio)))
        return np.stack(bins)[:, self.F.BINS_WARM:]

    def close(self) -> None:
        self.ex.shutdown(wait=True)
        for c in self.koxlies:
            c.close()


def axiologisi_rythmisis(m: Montelo, sets: list, device, *, B: int = 32, workers: int = 16, koxleias: str = "G",
                         block: int = 2400, k_threads: int = 32) -> tuple:
    """Run the model over the tuning sets with the cochlea of the run: Γ streamed on the GPU (the
    store holds training clips only) or Κ in C++ threads on the CPU (same gain and reset per clip as
    in training). Everything after the cochlea is the same for both. Returns ([SynoloAxio], heads report)."""
    import upsilon7alpha_fortotis as F
    device = torch.device(device)
    if koxleias == "G":
        import upsilon7alpha_koxleias_gamma as G
        kg = G.KoxleiasGamma(n_streams=B, block=block, device=device, params=F.parametroi_gamma(),
                             graph=device.type == "cuda")

        def kox(audio):
            kg.reset()
            return kg.process(torch.from_numpy(audio).to(device, kg.dtype))[:, F.BINS_WARM:].float()
    elif koxleias == "K":
        kk = _KoxleiesAxiologisis(B, k_threads)

        def kox(audio):
            return torch.from_numpy(kk.process(audio)).to(device)
    else:
        raise ValueError(koxleias)
    out, heads = [], {}
    try:
        for onoma, pedio, p in sets:
            col = SyllektisSynolou(onoma, pedio)
            for bi, rs in enumerate(paketa_synolou(p, pedio, B, workers)):
                n = len(rs)
                audio = np.zeros((B, F.N_SEG), np.float32)
                audio[:n] = np.stack([r["audio"] for r in rs])
                lam = kox(audio)
                gen = None
                if m.kind == "snn":
                    gen = torch.Generator(device=device)
                    gen.manual_seed(seed_int(f"{SEED_AXIO}:{m.kind}:{m.seed}:{onoma}:{bi}"))
                o = exodoi_axiologisis(m, lam, gen)
                col.add(m, o, [r["stoxoi"] for r in rs], n)
            out.append(col.synolo())
            heads[onoma] = col.heads()
    finally:
        if koxleias == "K":
            kk.close()
    return out, heads


# ---------------------------------------------------------------- data, cochleas and the run loop

def _peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9


def piges_stadio1(phase: str, omilia: str = "synth") -> dict:
    """Sources of a phase. omilia='synth': synthetic speech stand-in (16 kHz) for the gate, so no
    Control A/B audio reaches a model (prereg §4); 'train': train-clean-100 (when local);
    'none': the transfer arm (v3 §2.7), supervised on music and other sounds only."""
    import upsilon7alpha_fortotis as F
    if phase == PRE:
        return F.piges_pragmatikes("proaskisi")
    if omilia == "none":
        return {F.MOUSIKI: [F.pigi_maestro("train"), F.pigi_idmt("ekpaideusi")],
                F.ALLOI: [F.PigiScaper("ekpaideusi"), F.pigi_dcase("ekpaideusi")]}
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
        rec["sup_loss"] = "prereg_epivlepsi §1"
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


class ElegxosYgeias(RuntimeError):
    """A health check of prereg §7 / prereg_epivlepsi §5 stopped the run."""


class _Diakopi(Exception):
    """Test hook: simulated interruption (power cut) after a given step."""


def _log_read(f: Path) -> list:
    if not f.exists():
        return []
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()]


def _log_write(f: Path, recs: list) -> None:
    tmp = f.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
    os.replace(tmp, f)


def elegxos_pre(recs: list, n: int, log_every: int, window: int = HEALTH_PRE_WINDOW) -> dict:
    """prereg_epivlepsi §5.3: mean pretraining loss of the last `window` steps below that of the first."""
    w = max(1, min(window, n // 2) // log_every)
    r = [x for x in recs if x.get("phase") == PRE and "loss" in x]
    if len(r) < 2 * w:
        return {"ok": True, "checked": False}
    first, last = float(np.mean([x["loss"] for x in r[:w]])), float(np.mean([x["loss"] for x in r[-w:]]))
    return {"ok": last < first, "checked": True, "first": first, "last": last}


def elegxos_sup(recs: list, step: int, log_every: int, start: int = HEALTH_SUP_START,
                window: int = HEALTH_SUP_WINDOW) -> dict:
    """prereg_epivlepsi §5.3: after `start` steps, the mean population rate over the last `window`
    steps must stay in [POP_DEAD, POP_SAT]."""
    if step < start:
        return {"ok": True, "checked": False}
    w = max(1, window // log_every)
    r = [x["pop_rate"] for x in recs if x.get("phase") == SUP and "pop_rate" in x][-w:]
    if len(r) < w:
        return {"ok": True, "checked": False}
    m = float(np.mean(r))
    return {"ok": POP_DEAD <= m <= POP_SAT, "checked": True, "pop_rate": m}


def trexe_ekpaidefsi(model: Montelo, phases: list, roi_for, ck: Path, device, *, ckpt_every: int = 1000,
                     keep_every: int = 5000, log_every: int = 100, graph: bool = True, stop_after: Optional[int] = None,
                     health: Optional[dict] = None) -> dict:
    """The long run: phases = [(phase, n_steps, womb schedule or None), ...] in order (pretraining
    then supervised), one checkpoint file per phase (`<phase>.pt`, every ckpt_every steps and at the
    end), supervised checkpoints at multiples of keep_every kept (`<phase>_sNNNNN.pt`, descriptive
    only, prereg_epivlepsi §3). roi_for(phase, mitra, start, n) -> object with get() -> (lam, Paketo),
    close(), stats(). A JSONL log of aggregates every log_every steps (`log.jsonl`); on resume the
    records past the checkpoint are dropped, so an interrupted + resumed run gives the same
    parameters and the same log as an uninterrupted one. Health checks raise ElegxosYgeias.
    stop_after: test hook, raises _Diakopi after that many steps of this call."""
    hp = {"sup_start": HEALTH_SUP_START, "sup_window": HEALTH_SUP_WINDOW, "pre_window": HEALTH_PRE_WINDOW,
          **(health or {})}
    device = torch.device(device)
    ck.mkdir(parents=True, exist_ok=True)
    flog = ck / "log.jsonl"
    g0, done_here = 0, 0
    summary = {}
    for phase, n, mitra_ph in phases:
        if n <= 0:
            continue
        tr = Ekpaideftis(model, phase, n, device, graph=graph)
        f = ck / f"{phase}.pt"
        if f.exists():
            tr.load_state_dict(torch.load(f, map_location=device, weights_only=False))
        recs = _log_read(flog)
        keep = [r for r in recs if not (r.get("phase") == phase and r.get("step", 0) > tr.n_done)]
        if len(keep) != len(recs):
            _log_write(flog, keep)
        if phase == SUP:                       # pretraining health before the supervised phase (§5.3)
            pre_n = sum(nn_ for ph, nn_, _ in phases if ph == PRE)
            if pre_n:
                h = elegxos_pre(keep, pre_n, log_every, hp["pre_window"])
                summary["health_pre"] = h
                if not h["ok"]:
                    raise ElegxosYgeias(f"pretraining loss did not decrease: {h}")
        if tr.n_done >= n:
            g0 += n
            continue
        start = tr.n_done
        roi = roi_for(phase, mitra_ph, start, n)
        acc: dict = {}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        try:
            for s in range(start, n):
                t0 = time.perf_counter()
                lam, pk = roi.get()
                if pk.step != s:
                    raise RuntimeError(f"batch of step {pk.step} at step {s}")
                o = tr.step(lam, g0 + s, pk.stoxoi, pk.pedia)
                loss = float(o["loss"])
                if not math.isfinite(loss):
                    raise ElegxosYgeias(f"non-finite loss at {phase} step {s}")
                for k, v in o.items():
                    if k == "per_h":
                        for j, vv in enumerate(v):
                            acc.setdefault(f"loss_h{HORIZONS[j]}", []).append(float(vv))
                    else:
                        acc.setdefault(k, []).append(float(v))
                acc.setdefault("t_step_s", []).append(time.perf_counter() - t0)
                if (s + 1) % log_every == 0 or s + 1 == n:
                    rec = {"phase": phase, "step": s + 1, **{k: float(np.mean(v)) for k, v in acc.items()}}
                    st = roi.stats() if hasattr(roi, "stats") else {}
                    rec["rss_gb"] = _peak_rss_gb() + float(st.get("sum_workers", 0.0))
                    if device.type == "cuda":
                        rec["gpu_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
                    acc = {}
                    with open(flog, "a") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if rec.get("gpu_gb", 0.0) > GPU_MAX_GB or rec["rss_gb"] > RSS_MAX_GB:
                        raise ElegxosYgeias(f"memory: GPU {rec.get('gpu_gb')} GB, RSS {rec['rss_gb']} GB")
                    if phase == SUP:
                        h = elegxos_sup(_log_read(flog), s + 1, log_every, hp["sup_start"], hp["sup_window"])
                        if not h["ok"]:
                            raise ElegxosYgeias(f"onset population dead or saturated at step {s + 1}: {h}")
                if (s + 1) % ckpt_every == 0 or s + 1 == n:
                    tmp = f.with_suffix(".tmp")
                    torch.save(tr.state_dict(), tmp)
                    os.replace(tmp, f)
                    if phase == SUP and ((s + 1) % keep_every == 0 or s + 1 == n):
                        torch.save(tr.state_dict(), ck / f"{phase}_s{s + 1:05d}.pt")
                done_here += 1
                if stop_after is not None and done_here >= stop_after:
                    raise _Diakopi(f"stopped after {done_here} steps (test hook)")
        finally:
            roi.close()
        g0 += n
    summary["log"] = str(flog)
    return summary


class _Alysida:
    """Loader-step segments of one phase as one source: womb steps stream Γ, the rest read the store
    (`upsilon7alpha_gamma_apothiki.tmimata`); segments are opened lazily, in order."""

    def __init__(self, segs: list):
        self.segs, self.cur, self.i = segs, None, 0

    def get(self):
        while True:
            if self.cur is None:
                if self.i >= len(self.segs):
                    raise StopIteration
                self.cur = self.segs[self.i]()
                self.i += 1
            try:
                return self.cur.get()
            except StopIteration:
                self.cur.close()
                self.cur = None

    def stats(self) -> dict:
        return self.cur.stats() if self.cur is not None else {}

    def close(self) -> None:
        if self.cur is not None:
            self.cur.close()
            self.cur = None


PRE_META_KEYS = ("kind", "koxleias", "seed", "B", "P", "P_womb", "womb_mode")


def antigrafi_proaskisis(src: Path, ck: Path, meta: dict) -> None:
    """Start a run from the finished pretraining of another run (the transfer arm reuses the
    pretraining of the main SNN-Γ of the same seed: same P, data and seeds, so only the supervised
    phase differs). Copies <src>/proaskisi.pt and the pretraining records of its log; refuses if the
    source differs in anything that fixes the pretraining or is not finished, or if ck already has
    a different pretraining."""
    import shutil
    sm = json.loads((src / "meta.json").read_text())
    diff = {k: (sm.get(k), meta.get(k)) for k in PRE_META_KEYS if sm.get(k) != meta.get(k)}
    if diff:
        raise SystemExit(f"{src}: pretraining differs from this run: {diff}")
    sd = torch.load(src / f"{PRE}.pt", map_location="cpu", weights_only=False)
    if sd["n_done"] != sd["total"]:
        raise SystemExit(f"{src}: pretraining not finished ({sd['n_done']}/{sd['total']})")
    dst = ck / f"{PRE}.pt"
    if dst.exists():
        if _file_sha256(dst) != _file_sha256(src / f"{PRE}.pt"):
            raise SystemExit(f"{dst} exists and differs from {src}")
        return
    shutil.copyfile(src / f"{PRE}.pt", dst)
    recs = [r for r in _log_read(src / "log.jsonl") if r.get("phase") == PRE]
    _log_write(ck / "log.jsonl", recs)


def _file_sha256(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_ekpaidefsi(a) -> None:
    """The long run (pretraining P [+ womb W] then supervised S), with checkpoints every
    a.ckpt_every steps and exact resume (prereg §3, prereg_epivlepsi §3, §5)."""
    import upsilon7alpha_fortotis as F
    import upsilon7alpha_gamma_apothiki as GA
    if not a.i_know:
        raise SystemExit("the long run needs --i-know (prereg_epivlepsi §5: SNN-Γ seed 0 first)")
    device = torch.device(a.device)
    model = Montelo(a.kind, a.seed).to(device)
    # pretraining = P_womb womb steps (ProgrammaMitras is off after W) + P clean steps, one optimiser
    # and one OneCycle (prereg §3); then the supervised phase (new optimiser, heads from scratch)
    mitra = K.ProgrammaMitras(W=a.P_womb, mode=a.womb_mode) if a.P_womb else None
    phases = [(PRE, a.P_womb + a.P, mitra), (SUP, a.S, None)]
    stored = bool(a.gamma_apothiki) and a.koxleias == "G"
    plans = {}

    def roi_for(phase, mitra_ph, start, n):
        # loader steps are phase-local (pure function of (step, lane)); seeds use the global step.
        # With --gamma-apothiki the womb steps stream Γ and every other step reads the store (prereg Δ7).
        if phase not in plans:
            pg = piges_stadio1(phase, a.omilia)
            plans[phase] = F.Programma(pg, a.B, "proaskisi" if phase == PRE else "epivlepomeno",
                                       pedia=tuple(pg) if (phase == SUP and a.omilia == "none") else None)
        pr = plans[phase]
        segs = []
        for kind_seg, s_a, s_b in GA.tmimata(start, n, mitra_ph.W if mitra_ph is not None else 0, stored):
            if kind_seg == "apothiki":
                segs.append(lambda s_a=s_a, s_b=s_b: GA.AnagnostisGamma(pr, device, root=Path(a.gamma_apothiki),
                                                                        start_step=s_a, n_steps=s_b - s_a))
            else:
                segs.append(lambda s_a=s_a, s_b=s_b: Roi(pr, a.koxleias, device, start_step=s_a, n_steps=s_b - s_a,
                                                         workers=a.workers, mitra=mitra_ph, overlap=a.overlap,
                                                         gamma_graph=a.gamma_graph))
        return _Alysida(segs)

    meta = {"kind": a.kind, "koxleias": a.koxleias, "seed": a.seed, "B": a.B, "P": a.P, "P_womb": a.P_womb,
            "womb_mode": a.womb_mode, "S": a.S, "gamma_apothiki": stored, "omilia": a.omilia,
            "prereg": ["prereg.md", "prereg_epivlepsi.md"], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if a.apo_proaskisi:
        meta["apo_proaskisi"] = str(Path(a.apo_proaskisi).expanduser()).replace(str(Path.home()), "~")
    ck = Path(a.ckpt_dir).expanduser()
    ck.mkdir(parents=True, exist_ok=True)
    if a.apo_proaskisi:
        antigrafi_proaskisis(Path(a.apo_proaskisi).expanduser(), ck, meta)
    fm = ck / "meta.json"
    if fm.exists():
        old = json.loads(fm.read_text())
        diff = {k: (old.get(k), v) for k, v in meta.items() if k != "started" and old.get(k) != v}
        if diff:
            raise SystemExit(f"{ck} belongs to another run: {diff}")
    else:
        fm.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    summ = trexe_ekpaidefsi(model, phases, roi_for, ck, device, ckpt_every=a.ckpt_every)
    summ["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (ck / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(summ, indent=1, ensure_ascii=False, default=float), flush=True)


def cmd_rythmisi(a) -> dict:
    """θ and δ of one run on the tuning sets (prereg_epivlepsi §2), from a supervised checkpoint
    (default: the final one). Writes aggregates only."""
    device = torch.device(a.device)
    ck = Path(a.ckpt).expanduser()
    sd = torch.load(ck, map_location=device, weights_only=False)
    if sd["phase"] != SUP:
        raise SystemExit("θ/δ are tuned on a supervised checkpoint")
    if sd["n_done"] != sd["total"] and not a.intermediate:
        raise SystemExit(f"checkpoint at {sd['n_done']}/{sd['total']}: the selected model is the final one "
                         "(prereg_epivlepsi §3); pass --intermediate for the descriptive curve")
    m = Montelo(sd["kind"], sd["seed"]).to(device)
    m.load_state_dict(sd["model"])
    fm = ck.parent / "meta.json"
    run_meta = json.loads(fm.read_text()) if fm.exists() else {}
    kox_run = run_meta.get("koxleias", "G")
    if kox_run != a.koxleias:
        raise SystemExit(f"the run was trained with cochlea {kox_run}; pass --koxleias {kox_run}")
    xoris_omilia = run_meta.get("omilia") == "none"
    sets = piges_rythmisis()
    t0 = time.time()
    S_list, heads = axiologisi_rythmisis(m, sets, device, B=a.B, workers=a.workers, koxleias=a.koxleias)
    rep = ekbasi_rythmisis(S_list, m.kind, heads, tune_domains=("mousiki", "alloi") if xoris_omilia else None)
    rep["checkpoint"] = {"kind": sd["kind"], "koxleias": a.koxleias, "seed": sd["seed"], "step": sd["n_done"], "total": sd["total"],
                         "final": sd["n_done"] == sd["total"]}
    rep["wall_s"] = time.time() - t0
    rep["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    txt = json.dumps(rep, indent=1, ensure_ascii=False, default=float).replace(str(Path.home()), "~")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt)
    t = rep["tuning"]
    print(json.dumps({"theta": t["theta"], "delta_ms": t["delta_ms"], "F_bar": t["F_bar"], "F_dom": t["F_dom"],
                      "stop_point": rep.get("stop_point")}, indent=1, ensure_ascii=False), flush=True)
    return rep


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
    t.add_argument("--omilia", choices=("synth", "train", "none"), default="train",
                   help="none: transfer arm, supervised on music and other sounds only (v3 §2.7)")
    t.add_argument("--apo-proaskisi", default=None,
                   help="ckpt dir of a finished run whose pretraining this run reuses (same kind, cochlea, seed, P)")
    t.add_argument("--gamma-apothiki", nargs="?", const=str(GAMMA_ROOT), default=None,
                   help="root of a Γ store for the steps without womb (prereg Δ7); bare flag = the default root")
    t.add_argument("--ckpt-dir", required=True)
    t.add_argument("--ckpt-every", type=int, default=1000)
    t.add_argument("--device", default="cuda")
    t.add_argument("--i-know", action="store_true")
    r = sub.add_parser("rythmisi", help="θ and δ on the tuning sets (prereg_epivlepsi §2)")
    r.add_argument("--ckpt", required=True, help="supervised checkpoint (<ckpt-dir>/epivlepomeno.pt)")
    r.add_argument("--koxleias", choices=("G", "K"), default="G")
    r.add_argument("--B", type=int, default=32)
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--intermediate", action="store_true", help="a kept intermediate checkpoint (descriptive)")
    r.add_argument("--device", default="cuda")
    r.add_argument("--out", required=True)
    a = p.parse_args(argv)
    {"pyli": cmd_pyli, "gamma-epiloges": cmd_gamma_epiloges, "kanonas": cmd_kanonas,
     "ekpaidefsi": cmd_ekpaidefsi, "rythmisi": cmd_rythmisi}[a.cmd](a)


if __name__ == "__main__":
    main()
