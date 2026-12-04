# SPDX-License-Identifier: MIT
"""Υ6Φ (upsilon6phi): a phone model that reads and predicts timing.

Design: docs/design/upsilon6phi-2026-12-03.md (approved 3/12/2026). Corpus
format and vocabulary: the Υ6Φ build spec §1–§2 (upsilon6phi_data.py writes
the corpora; this file only reads them).

Units are ARPAbet phones with stress, word-initial and word-internal forms,
plus <spn>; one row of 1024 positions holds [bos] + document + [eos] for one
or more documents (block-diagonal causal mask; the clock restarts per
document; nothing attends across documents). Per unit i: id, duration d_i,
silence before γ_i, onset t_i (t_0 = 0, t_i = t_{i-1} + d_{i-1} + γ_i) and
"now" e_i = t_i + d_i.

Families (same trunk, 384 x 10, 6 heads x 64, pre-LN GPT blocks, tied phones):
  main     staged: γ head on layer 5; layers 6-10 get φ(z(γ_{i+1})) by
           zero-init injection and rotate queries at t_{i+1} = e_i + γ_{i+1};
           phone head on layer 10; δ head gets the teacher-forced p_{i+1}.
  V        everything from the past: γ, phone, δ heads on layer 10.
  without  no timing input at all; the 8 time pairs use pseudo-time i*0.08 s;
           still predicts γ and δ (from phones).
  rotonly  like V without stream injection or read-outs: timing enters only
           through the time-RoPE at τ = e_i (H3).
  vcurr    V-curriculum (H4, spec addendum 7): V plus a zero-init late path
           (layers 6-10) carrying the true γ_{i+1} (U_γ) and δ_{i+1} (U_δ), each added
           only where revealed; δ_{i+1} enters as z(d_{i+1}) - mu_z_all[src], centred by
           ONE mean per source (not the per-unit mu_z, whose value would name the next
           phone, i.e. the phone target); reveal probabilities follow
           `curriculum` over Phase 1 (p_δ <= p_γ; one uniform per position, so δ
           revealed implies γ revealed); a revealed quantity's nats at i are left
           out of the loss. Queries stay at τ̃ (V); Phase 2 and eval: pure V.
  vwomb    V-womb (H5, spec addendum 8): V with input E_class[class] + g E_fine[phone]
           (E_class zero-init; upsilon6phi_data.CLASS_OF) and the phone softmax split
           exactly into class + within-class nats; Phase 1: g = 0 and no within-class
           loss for 30% of the steps, then g ~ Bernoulli(ramp) and within weight =
           ramp, then g = 1 (pure V), as in Phase 2 and eval.
  akroatis online listener during a silence (add-on approved 4/12 07:14): V plus the elapsed
           silence t_i >= 0 at every position: the query of every layer rotates at τ̃_i + t_i
           (keys at τ̃_j) and h += W_t φ(z(t_i)) wherever V injects (W_t zero-init: t = 0 is V).
           Training t ~ q independent of the data (0 w.p. 0.3, else log-uniform 10 ms..3 s),
           floored to the source grid, set to 0 where t > γ_{i+1} or i has no next unit: the
           targets are then P(· | history, γ_{i+1} >= t). γ loss = -log P(bin) / S(t), S(t) =
           P(γ >= t) = mass of the bins from t's bin up (S(0) = 1). Eval: --listen-t (fed t),
           --subset-t (S_T = {i: γ_{i+1} >= T}), --hazard (h(t) per 10 ms from the γ head).

Timing input of every layer l (main, V): τ̃ = e + 0.1 s * w_τ·LN(h),
z̃δ = zc(d) + w_δ·LN(h), z̃γ = z(γ) + w_γ·LN(h); h += W_δ φ(z̃δ) + W_γ φ(z̃γ).
z(x) = sign(x) ln(1 + |x| / 10 ms); zc(d) = z(d) - mu_z[src, unit], one row per
source (0 synthetic, 1 real; design §3: δ centred per phone x position on the
training data of its source). Phase 1 fits row 0 on the synthetic corpus and
copies it to row 1; Phase 2 keeps row 0 from the Phase-1 checkpoint (the replay
inputs stay bit-identical to Phase 1) and fits row 1 on the real base durations.
mu_ln (lastdur override), mu_z_all (vcurr reveal) and mu_zg (inject_mean
override) are fitted the same way and kept in the checkpoint; nothing is fitted
on an evaluation corpus.
φ(z) = [z/4, sin(ω_k z), cos(ω_k z) - 1], k = 1..12, ω_k = 2π/P_k with the
periods P_k log-spaced from 0.3 to 30 (z units; z spans about -3..7), so
φ(0) = 0. All w, W, U start at zero: at init nothing is injected and τ̃ = e.
Attention: per head 32 rotary pairs, 24 index pairs (position in the
document, base 10000) and 8 time pairs (periods 0.05 ... 50 s, angle 2π τ/P).
Angles are computed in float64 (mod 2π) so that 100 s of story keep the
50 ms pair exact.

Likelihoods: γ = P(0) (sigmoid) + (1 - P(0)) x mixture of 4 log-normals,
δ = mixture of 4 log-normals, both interval-censored on the source grid
(real: 10 ms bins from 30 ms; synthetic: 25 ms bins from 25 ms); the first
bin takes all mass below it, the tail bin everything above 10 s (γ) or 1 s (δ).
Scoring (decided here, spec §5): from position i the model predicts unit i+1.
Phone nats wherever i+1 is a unit or the document's <eos>; δ nats wherever
i+1 is a unit; γ nats wherever i and i+1 are units of the same document
(so the first unit's γ is never scored, and a within-word next unit is
scored as the mass P(γ = 0) it receives). Loss = (γ + phone + δ nats) /
number of phone targets.

Attention kernel: on CUDA under bf16/fp16 autocast (training, eval) the packed
rows go to torch.nn.attention.varlen.varlen_attn (causal, one sequence per
document and one per pad tail; no cross-document blocks are computed); otherwise
SDPA with the dense block-diagonal causal mask; `eager=True` is the reference
(T5). KAIROS_UPSILON6PHI_VARLEN=0 forces the mask path.

Warmup: min(--warmup, steps // 10) steps (spec: 1000), so that short runs (a
250k-pool Phase 1, every Phase 2) still get a cosine phase; the value used is
in each record (warmup_steps).

Subcommands: fake (tiny random corpus for development), phase1, phase2,
probe (PC6), eval, compare, compare-akroatis (add-on). Pre-registration comes later (runs/<date>/upsilon6phi/).
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import hashlib
import json
import math
import queue
import statistics
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.varlen import varlen_attn

import upsilon6phi_data as data     # the single source of the vocabulary and of the corpus format (spec §1-§2)

HERE = Path(__file__).resolve().parent
STAGE = "upsilon6phi"

VOCAB, VOCAB_SOURCE = data.VOCAB, "upsilon6phi_data"
PAD, BOS_SYN, BOS_REAL, EOS, SPN = data.PAD, data.BOS_SYN, data.BOS_REAL, data.EOS, data.SPN
NV = data.V
assert NV == 143 and VOCAB[SPN] == "<spn>" and VOCAB[EOS] == "<eos>", (NV, VOCAB[:5])
INITIAL = torch.from_numpy(data.IS_INITIAL.copy())
CACHE = data.CACHE

CTX = 1024
CFG = {"d": 384, "L": 10, "H": 6, "late": 5}          # late: layers 6..10 (0-based 5..9)
TINY = {"d": 64, "L": 4, "H": 1, "late": 2}           # tests: same code paths
FAMILIES = ("main", "V", "without", "rotonly", "vcurr", "vwomb", "akroatis")
CURRICULA = ("vcurr", "vwomb")             # spec addenda 7-8, design §5 (H4, H5)
LISTENERS = ("akroatis",)                  # add-on 4/12: V + elapsed silence t_i
ARMS = ("real", "strat", "shuffled", "stratB", "gstrat", "dshuf", "planted", "planted_strat")
HEAD_DIM, N_IDX = 64, 24
TIME_PERIODS = (0.05, 0.13, 0.36, 0.97, 2.6, 7.0, 19.0, 50.0)
PSEUDO_DT = 0.08
Z_UNIT = 0.010
N_PHI_FREQ = 12
PHI_PERIODS = tuple(0.3 * 100 ** (k / (N_PHI_FREQ - 1)) for k in range(N_PHI_FREQ))
N_PHI = 1 + 2 * N_PHI_FREQ
N_MIX = 4
TAU_SCALE = 0.1
GRID = {1: (0.010, 0.030), 0: (0.025, 0.025)}         # src -> (bin width, first bin centre), seconds
TAIL = {"gamma": 10.0, "delta": 1.0}
MU0 = {"gamma": math.log(0.2), "delta": math.log(0.08)}
E_DELTA = 64
# training (design §6)
BATCH_ROWS, PEAK_LR, MIN_LR, WARMUP, WD, CLIP, TIME_LR = 64, 1e-3, 1e-4, 1000, 0.1, 1.0, 0.3
REPLAY = 0.2
PACK_WINDOW = 64            # open rows in the first-fit packer
VARLEN = os.environ.get("KAIROS_UPSILON6PHI_VARLEN", "1") != "0"
# akroatis (add-on): training draw of the elapsed silence t, eval grid of T (ms), hazard grid
LISTEN_P0, LISTEN_LO, LISTEN_HI = 0.3, 0.010, 3.0
LISTEN_TS = (0, 10, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400)   # dense below 100 ms: closures, junctures (Στεφ 4/12)
HAZARD_STEP, HAZARD_MAX = 0.010, 2.0


# ---------------------------------------------------------------- model

def zfun(x):
    return torch.sign(x) * torch.log1p(x.abs() / Z_UNIT)


def phi(z, omega):
    a = z.float()[..., None] * omega
    return torch.cat([z.float()[..., None] / 4, a.sin(), a.cos() - 1], -1)


def rope(x, c, s):
    x1, x2 = x.float().chunk(2, -1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1).to(x.dtype)


class Block(nn.Module):
    def __init__(self, d, H):
        super().__init__()
        self.H = H
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, h, q_cs, k_cs, mask, eager=False, cu=None):
        B, T, d = h.shape
        q, k, v = self.qkv(self.ln1(h)).view(B, T, 3, self.H, HEAD_DIM).permute(2, 0, 3, 1, 4)
        q, k = rope(q, *q_cs), rope(k, *k_cs)
        if cu is not None:          # flat (B*T, H, 64); causal within each packed sequence
            flat = lambda x: x.transpose(1, 2).reshape(B * T, self.H, HEAD_DIM)  # noqa: E731
            y = varlen_attn(flat(q), flat(k), flat(v).to(q.dtype), cu, cu, T, T, window_size=(-1, 0))
            h = h + self.proj(y.reshape(B, T, d))
            return h + self.out(F.gelu(self.fc(self.ln2(h))))
        if eager:
            att = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(HEAD_DIM)
            att = att.masked_fill(~mask, float("-inf")).softmax(-1)
            y = (att @ v.float()).to(v.dtype)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        h = h + self.proj(y.transpose(1, 2).reshape(B, T, d))
        return h + self.out(F.gelu(self.fc(self.ln2(h))))


class LayerTime(nn.Module):
    """Read-outs (w_τ, w_δ, w_γ) and injections (W_δ, W_γ) of one layer; all zero-init."""

    def __init__(self, d):
        super().__init__()
        self.ln = nn.LayerNorm(d, elementwise_affine=False)
        self.r = nn.Linear(d, 3, bias=False)
        self.Wd, self.Wg = nn.Linear(N_PHI, d, bias=False), nn.Linear(N_PHI, d, bias=False)


class Head(nn.Module):
    def __init__(self, d, extra, nout):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc, self.out = nn.Linear(d + extra, d), nn.Linear(d, nout)

    def forward(self, h, *extra):
        x = torch.cat([self.ln(h), *extra], -1) if extra else self.ln(h)
        return self.out(F.gelu(self.fc(x)))


ZERO_INIT = ("time.", "late_U.", "late_Ud.", "elapsed_W.")


def name_generator(seed, name):
    return torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little"))


class Model(nn.Module):
    def __init__(self, family, seed=0, cfg=CFG):
        super().__init__()
        assert family in FAMILIES and cfg["d"] == HEAD_DIM * cfg["H"]
        self.family, self.cfg = family, dict(cfg)
        d, L = cfg["d"], cfg["L"]
        self.late = cfg["late"]
        self.tok = nn.Embedding(NV, d)
        self.blocks = nn.ModuleList(Block(d, cfg["H"]) for _ in range(L))
        self.ln_f = nn.LayerNorm(d)
        self.timed = family in ("main", "V") + CURRICULA + LISTENERS
        if self.timed:
            self.time = nn.ModuleList(LayerTime(d) for _ in range(L))
        main = family == "main"
        if family in ("main", "vcurr"):
            self.late_U = nn.ModuleList(nn.Linear(N_PHI, d, bias=False) for _ in range(L - self.late))
        if family == "vcurr":       # δ_{i+1} revealed (curriculum only)
            self.late_Ud = nn.ModuleList(nn.Linear(N_PHI, d, bias=False) for _ in range(L - self.late))
        if main:
            self.e_delta = nn.Embedding(NV, E_DELTA)
        if family == "vwomb":       # input = E_class[class] + g * E_fine[phone]; E_class zero-init
            self.class_emb = nn.Embedding(data.N_CLASS, d)
        if family in LISTENERS:     # W_t of every timed layer (elapsed silence t_i); zero-init
            self.elapsed_W = nn.ModuleList(nn.Linear(N_PHI, d, bias=False) for _ in range(L))
        self.gamma_head = Head(d, 0, 1 + 3 * N_MIX)
        self.delta_head = Head(d, E_DELTA + N_PHI if main else 0, 3 * N_MIX)
        self.register_buffer("omega", torch.tensor([2 * math.pi / p for p in PHI_PERIODS]))
        self.register_buffer("idx_freq", 10000.0 ** (-torch.arange(N_IDX, dtype=torch.float64) / N_IDX))
        self.register_buffer("time_freq", torch.tensor([2 * math.pi / p for p in TIME_PERIODS], dtype=torch.float64))
        self.register_buffer("mu_z", torch.zeros(2, NV))   # mean z(d) per (source, unit); see the docstring
        self.register_buffer("mu_ln", torch.zeros(2, NV))  # mean ln d per (source, unit) (eval override lastdur)
        self.register_buffer("mu_z_all", torch.zeros(2))   # mean z(d) over all units per source (vcurr reveal)
        self.register_buffer("mu_zg", torch.zeros(2))      # mean z(γ) at scored word starts per source (inject_mean)
        self.register_buffer("initial", INITIAL.clone())
        self.register_buffer("class_of", torch.from_numpy(data.CLASS_OF.copy()))
        self.init_weights(seed)

    @torch.no_grad()
    def init_weights(self, seed):
        """Every parameter from a generator seeded by (seed, its name): shared names are equal across families (T8)."""
        std_out = 0.02 / math.sqrt(2 * self.cfg["L"])
        for name, p in self.named_parameters():
            g = name_generator(seed, name)
            if name.startswith(ZERO_INIT) or name.startswith("class_emb."):
                p.zero_()
            elif p.dim() == 1:
                p.fill_(1.0 if name.split(".")[-2].startswith("ln") and name.endswith("weight") else 0.0)
            else:
                std = std_out if name.endswith(("proj.weight", "out.weight")) and name.startswith("blocks.") else 0.02
                p.copy_(torch.randn(p.shape, generator=g) * std)

    def time_params(self):
        return [p for n, p in self.named_parameters() if n.startswith(ZERO_INIT)]

    def _cs(self, pos_angle, tau):
        a = torch.cat([pos_angle, torch.remainder(tau[..., None] * self.time_freq, 2 * math.pi)], -1)
        return a.cos().float()[:, None], a.sin().float()[:, None]

    def forward(self, b, ov=None, emb=None, dnext_emb=None, gnext=None, eager=False):
        """b: ids, dur, gap (s), seg (0 = pad), pos (position in the document); optional (curricula):
        rev_g, rev_d (bool: γ_{i+1} / δ_{i+1} revealed at i, vcurr) and gate (float: g of E_fine, vwomb;
        default 1 = pure V); listen_t (float s: elapsed silence t_i,
        akroatis; default 0 = V). ov: eval overrides {name: set of 1-based layers or None for all}.
        Returns head outputs and the trunk."""
        ov = ov or {}

        def on(name, l=None):
            return name in ov and (ov[name] is None or l is None or l in ov[name])
        ids, seg, pos, src = b["ids"], b["seg"], b["pos"], b["src"]
        B, T = ids.shape
        unit = ids >= SPN
        same = seg[:, 1:] == seg[:, :-1]
        has_prev = torch.cat([unit.new_zeros(B, 1), same & unit[:, :-1]], 1) & unit
        has_next = torch.cat([has_prev[:, 1:], unit.new_zeros(B, 1)], 1)
        d = b["dur"] * unit
        g = b["gap"] * has_prev
        if gnext is None:
            gnext = torch.cat([g[:, 1:], g.new_zeros(B, 1)], 1)
        gnext = gnext * has_next
        # document clock in float64: e = sum of (d + γ) since the document start
        inc = d.double() + g.double()
        cs = inc.cumsum(1)
        off = torch.where(pos == 0, cs - inc, torch.full_like(cs, -1.0)).cummax(1).values
        e = cs - off
        pseudo = pos.double() * PSEUDO_DT
        pos_angle = pos.double()[..., None] * self.idx_freq
        zc = (zfun(d) - self.mu_z[src, ids]) * unit
        zg = zfun(g)
        if "inject_mean" in ov:     # γ input -> its training mean at word-initial units, 0 inside words
            zg_mean = torch.where(has_prev & self.initial[ids], self.mu_zg[src].to(zg.dtype), torch.zeros_like(zg))
        pg = phi(zfun(gnext), self.omega)
        cu = mask = None
        if (VARLEN and not eager and ids.is_cuda and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") in (torch.bfloat16, torch.float16)
                and not torch.compiler.is_compiling()):
            new = torch.ones_like(seg, dtype=torch.bool)
            new[:, 1:] = seg[:, 1:] != seg[:, :-1]          # a document start or the start of a pad tail
            cu = torch.cat([new.flatten().nonzero()[:, 0], new.new_full((1,), B * T, dtype=torch.long)]).int()
        else:
            mask = ((seg[:, :, None] == seg[:, None, :]) & torch.ones(T, T, dtype=torch.bool, device=ids.device).tril())[:, None]
        h = self.tok(ids) if emb is None else emb
        if self.family == "vwomb":
            gate = b.get("gate")
            if gate is not None:
                h = h * torch.where(unit, gate.to(h.dtype), torch.ones_like(gate, dtype=h.dtype))[..., None]
            h = h + self.class_emb(self.class_of[ids])
        rev = None
        if self.family == "vcurr" and b.get("rev_g") is not None:
            rg = (b["rev_g"] & has_next).to(h.dtype)[..., None]
            rd = (b["rev_d"] & b["rev_g"] & has_next).to(h.dtype)[..., None]
            # δ_{i+1} centred by one mean per source: no function of the next unit's id (finding: mu_z[ids_{i+1}] leaked it)
            rev = (rg, rd, phi((shift(zfun(d)) - self.mu_z_all[src]) * has_next, self.omega))
        lt_in = b.get("listen_t") if self.family in LISTENERS else None
        pt = tl = None
        if lt_in is not None:       # akroatis: φ(z(t_i)) into the stream, t_i onto the query time
            pt, tl = phi(zfun(lt_in.float()), self.omega), lt_in.double()
        h5 = None
        trace = {"tau": [], "inj": []}
        for l, blk in enumerate(self.blocks):
            L1 = l + 1
            tau = e
            if self.timed:
                lt = self.time[l]
                r = lt.r(lt.ln(h)).float()
                if on("resid_off", L1):
                    r = torch.zeros_like(r)
                tau = e + TAU_SCALE * r[..., 0].double()
                inj = 0
                if not on("inject_off", L1):
                    zd, zgl = (torch.zeros_like(zc), zg_mean) if on("inject_mean", L1) else (zc, zg)
                    inj = lt.Wd(phi(zd + r[..., 1], self.omega)) + lt.Wg(phi(zgl + r[..., 2], self.omega))
                    if pt is not None:
                        inj = inj + self.elapsed_W[l](pt)
                    h = h + inj
                trace["inj"].append(inj)
            if self.family == "without" or on("pseudo_time", L1):
                tau = pseudo
            if on("rot_off", L1):
                tau = torch.zeros_like(e)
            tq = tau
            if rev is not None and l >= self.late and not on("inject_off", L1):
                h = h + rev[0] * self.late_U[l - self.late](pg) + rev[1] * self.late_Ud[l - self.late](rev[2])
            if self.family == "main" and l >= self.late:
                if not on("inject_off", L1):
                    h = h + self.late_U[l - self.late](pg)
                if not (on("query_e", L1) or on("rot_off", L1) or on("pseudo_time", L1)):
                    tq = e + gnext.double()
            if tl is not None and not (on("query_e", L1) or on("rot_off", L1) or on("pseudo_time", L1)):
                tq = tau + tl           # akroatis: the listener's "now" (keys stay at τ̃_j)
            trace["tau"].append(tau)
            k_cs = self._cs(pos_angle, tau)
            q_cs = k_cs if tq is tau else self._cs(pos_angle, tq)
            h = blk(h, q_cs, k_cs, mask, eager, cu)
            if l == self.late - 1:
                h5 = h
        logits = F.linear(self.ln_f(h), self.tok.weight)
        if self.family == "main":
            gp = self.gamma_head(h5)
            pn = torch.cat([torch.where(same, ids[:, 1:], torch.zeros_like(ids[:, 1:])), ids.new_zeros(B, 1)], 1)
            de = self.e_delta(pn) if dnext_emb is None else dnext_emb
            dp = self.delta_head(h, de.to(h.dtype), pg.to(h.dtype))
        else:
            gp, dp = self.gamma_head(h), self.delta_head(h)
        return {"logits": logits, "gp": gp, "dp": dp, "h": h, "h5": h5, "e": e, "gnext": gnext, "trace": trace}


def build(family, seed=0, cfg=CFG):
    return Model(family, seed, cfg)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def flops_per_token(model):
    c = model.cfg
    return 6 * n_params(model) + 6 * c["L"] * CTX * c["d"]


# ---------------------------------------------------------------- likelihood

def log1mexp(x):
    """log(1 - e^x), x < 0. Each branch is evaluated on its own domain only, so the branch torch.where
    drops cannot put a 0/0 into the gradient (exp(x) == 1 in float32 for x just below 0)."""
    ln2 = math.log(2)
    x = x.clamp(max=-1e-12)
    a = torch.log(-torch.expm1(x.clamp(min=-ln2)))
    b = torch.log1p(-torch.exp(x.clamp(max=-ln2)))
    return torch.where(x > -ln2, a, b)


def log_diff_ndtr(a, b):
    """log(Φ(b) - Φ(a)) for a < b, stable in both tails."""
    flip = a > 0
    lo, hi = torch.where(flip, -b, a), torch.where(flip, -a, b)
    lh, ll = torch.special.log_ndtr(hi), torch.special.log_ndtr(lo)
    return lh + log1mexp(ll - lh)


def mix_params(p, kind):
    lw = p[..., :N_MIX].log_softmax(-1)
    mu = p[..., N_MIX:2 * N_MIX] + MU0[kind]
    sig = 0.03 + F.softplus(p[..., 2 * N_MIX:3 * N_MIX] - 0.3)
    return lw, mu, sig


def bin_index(x, src, kind="gamma"):
    """Grid bin index k of x (as in bins)."""
    step = torch.where(src == 1, GRID[1][0], GRID[0][0]).to(x.dtype)
    x0 = torch.where(src == 1, GRID[1][1], GRID[0][1]).to(x.dtype)
    return torch.minimum(torch.round((x - x0) / step).clamp(min=0), torch.round((TAIL[kind] - x0) / step))


def bins(x, src, kind):
    """Interval [lo, hi) (seconds) of the grid bin of x on the grid of src."""
    step = torch.where(src == 1, GRID[1][0], GRID[0][0]).to(x.dtype)
    x0 = torch.where(src == 1, GRID[1][1], GRID[0][1]).to(x.dtype)
    K = torch.round((TAIL[kind] - x0) / step)
    k = torch.round((x - x0) / step).clamp(min=0)
    k = torch.minimum(k, K)
    c = x0 + k * step
    lo = torch.where(k == 0, torch.full_like(c, 1e-30), c - step / 2)
    hi = torch.where(k == K, torch.full_like(c, 1e30), c + step / 2)
    return lo, hi


def log_mix_interval(p, lo, hi, kind):
    lw, mu, sig = mix_params(p, kind)
    a = (lo.log()[..., None] - mu) / sig
    bb = (hi.log()[..., None] - mu) / sig
    return torch.logsumexp(lw + log_diff_ndtr(a, bb), -1)


def gamma_logp(gp, x, src):
    lp_pos = log_mix_interval(gp[..., 1:], *bins(x, src, "gamma"), "gamma") + F.logsigmoid(-gp[..., 0])
    return torch.where(x > 0, lp_pos, F.logsigmoid(gp[..., 0]))


def gamma_log_surv(gp, t, src):
    """log S(t) = log P(γ >= t) on the grid (akroatis): 0 at t = 0; for t > 0 the mass of the bins from
    t's bin up, (1 - P(0)) (1 - F(lo)), lo = lower edge of t's bin (gamma_logp's bins and censoring)."""
    lw, mu, sig = mix_params(gp[..., 1:], "gamma")
    lo, _ = bins(t, src, "gamma")
    a = (lo.log()[..., None] - mu) / sig
    ls = torch.logsumexp(lw + torch.special.log_ndtr(-a), -1) + F.logsigmoid(-gp[..., 0])
    return torch.where(t > 0, ls, torch.zeros_like(ls))


def gamma_logp_given(gp, x, t, src):
    """log P(γ = x | γ >= t) = gamma_logp - log S(t); a distribution over the bins from t's bin up
    (with γ = 0 only at t = 0). Exact on the grid where t and x share it (t <= x, both floored)."""
    return gamma_logp(gp, x, src) - gamma_log_surv(gp, t, src)


def gamma_hazard(gp, src, step=HAZARD_STEP, tmax=HAZARD_MAX):
    """Survival and hazard of the γ head on t_k = k * step, k = 0..tmax/step, on the likelihood's bins
    (as gamma_log_surv / gamma_logp_given, so the curve matches training and the binned empirical hazard):
    S(t_k) = exp gamma_log_surv (S(0) = 1) and h_k = P(γ in t_k's bin | γ >= t_k) (h_0 = P(0)), [..., K + 1].
    The first grid bin is censored (real: (0, 35) ms holds 10, 20, 30 ms): h is constant per bin there, and
    on a coarser grid (synthetic, 25 ms) h_k is the hazard of the whole bin, not per step."""
    K = int(round(tmax / step))
    t = (torch.arange(K + 1, device=gp.device, dtype=torch.float64) * step).float()
    gp = gp[..., None, :].expand(gp.shape[:-1] + (K + 1, gp.shape[-1]))
    t = t.expand(gp.shape[:-1])
    s = src[..., None].expand(gp.shape[:-1])
    return gamma_log_surv(gp, t, s).exp(), gamma_logp_given(gp, t, t, s).exp()


def binned_empirical_hazard(g_ms, src, step=HAZARD_STEP, tmax=HAZARD_MAX):
    """Counts for the empirical hazard on gamma_hazard's bins: ge[k] = #{γ >= t_k's bin}, in_[k] = #{γ in t_k's
    bin} (t_0 = 0: all and γ = 0; t_k > 0: γ > 0 in or above the bin), γ in integer ms. [K + 1] each."""
    K = int(round(tmax / step))
    t = (torch.arange(K + 1, device=g_ms.device, dtype=torch.float64) * step)
    s = src[:, None].expand(-1, K + 1)
    x = (g_ms.double() / 1000.0)[:, None].expand(-1, K + 1)
    kx, kt = bin_index(x, s), bin_index(t[None].expand_as(x), s)
    pos, tp = x > 0, t[None] > 0
    ge = torch.where(tp, pos & (kx >= kt), torch.ones_like(pos))
    in_ = torch.where(tp, pos & (kx == kt), ~pos)
    return ge.double().sum(0), in_.double().sum(0)


def delta_logp(dp, x, src):
    return log_mix_interval(dp, *bins(x, src, "delta"), "delta")


def sample_gamma(gp, src, gen):
    gp = gp.float()
    zero = torch.rand(gp.shape[:-1], generator=gen, device=gp.device) < torch.sigmoid(gp[..., 0])
    lw, mu, sig = mix_params(gp[..., 1:], "gamma")
    k = torch.multinomial(lw.exp().reshape(-1, N_MIX), 1, generator=gen).view(gp.shape[:-1] + (1,))
    z = torch.randn(gp.shape[:-1], generator=gen, device=gp.device)
    x = torch.exp(mu.gather(-1, k)[..., 0] + sig.gather(-1, k)[..., 0] * z)
    lo, hi = bins(x, src, "gamma")
    c = torch.where(lo <= 1e-20, torch.where(src == 1, GRID[1][1], GRID[0][1]).float(), (lo + hi) / 2)
    c = torch.where(hi >= 1e20, torch.full_like(c, TAIL["gamma"]), c)
    return torch.where(zero, torch.zeros_like(c), c)


def masks(b):
    ids, seg = b["ids"], b["seg"]
    unit = ids >= SPN
    same = seg[:, 1:] == seg[:, :-1]
    pad = ids.new_zeros(ids.shape[0], 1, dtype=torch.bool)
    nxt_unit = torch.cat([same & unit[:, 1:], pad], 1)
    nxt_eos = torch.cat([same & (ids[:, 1:] == EOS), pad], 1)
    cur = unit | (ids == BOS_SYN) | (ids == BOS_REAL)
    return {"phone": cur & (nxt_unit | nxt_eos), "delta": cur & nxt_unit, "gamma": unit & nxt_unit}


def shift(x):
    return torch.cat([x[:, 1:], x.new_zeros(x.shape[0], 1)], 1)


def nats(out, b, classes=False):
    """Per-position nats (float32, 0 where not scored) and masks; position i scores unit i+1.
    classes: also the class / within-class split of the phone nats (V-womb)."""
    m = masks(b)
    src = b["src"]
    with torch.autocast(b["ids"].device.type, enabled=False):
        lp = F.cross_entropy(out["logits"].float().transpose(1, 2), shift(b["ids"]), reduction="none")
        lg = -gamma_logp(out["gp"].float(), shift(b["gap"]).float(), src)
        if "listen_t" in b:     # akroatis: conditional on γ_{i+1} >= t_i (0 nats added at t = 0)
            lg = lg + gamma_log_surv(out["gp"].float(), b["listen_t"].float(), src)
        ld = -delta_logp(out["dp"].float(), shift(b.get("dur_tgt", b["dur"])).float(), src)
    z = torch.zeros_like(lp)
    n = {"phone": torch.where(m["phone"], lp, z), "gamma": torch.where(m["gamma"], lg, z),
         "delta": torch.where(m["delta"], ld, z)}
    if classes:     # V-womb: phone nats = class nats + within-class nats, exactly (same softmax)
        lc = torch.where(m["phone"], class_nats(out["logits"], shift(b["ids"])), z)
        n["class"], n["within"] = lc, n["phone"] - lc
    return n, m


CLASS_OF_T = torch.from_numpy(data.CLASS_OF.copy())


def class_logp(logits):
    """log p(class) = log of the summed softmax mass of the class's units, [..., N_CLASS] (float32)."""
    lp = logits.float().log_softmax(-1)
    mx = lp.amax(-1, keepdim=True)
    pc = torch.zeros(lp.shape[:-1] + (data.N_CLASS,), device=lp.device).index_add_(
        -1, CLASS_OF_T.to(lp.device), (lp - mx).exp())
    return pc.clamp_min(1e-30).log() + mx


def class_nats(logits, target):
    with torch.autocast(logits.device.type, enabled=False):
        return -class_logp(logits).gather(-1, CLASS_OF_T.to(target.device)[target][..., None])[..., 0]


# ---------------------------------------------------------------- data

corpus_dir = data.corpus_dir


def open_corpus(name, variant=None, root=None):
    c = data.load_corpus(name, variant, root)
    c["variant"] = c["variant"] or "real"
    return c


def arm_variant(arm, seed):
    return {"real": None, "planted": "planted"}.get(arm, f"{arm}_s{seed}")


def pack(lengths, order, ctx=CTX, window=PACK_WINDOW):
    """Deterministic first-fit packing of documents (+ bos, eos) into rows of ctx positions: each
    document goes into the first of the (at most `window`) open rows with room; when a new row would
    exceed the window the oldest open row is closed. Rows come out in closing order."""
    rows, open_, free = [], [], []
    for k in order:
        n = lengths[k] + 2
        for j, f in enumerate(free):
            if f >= n:
                open_[j].append(k)
                free[j] -= n
                break
        else:
            if len(open_) == window:
                rows.append(open_.pop(0))
                free.pop(0)
            open_.append([k])
            free.append(ctx - n)
    return rows + open_


def doc_lengths(c):
    n = np.diff(np.asarray(c["doc_off"]))
    assert n.max() <= CTX - 2, n.max()
    return n.tolist()


def make_batch(corpora, rows):
    """rows: list of (corpus index, [doc ids]) -> numpy arrays and an index of (row, offset, corpus, doc)."""
    B = len(rows)
    ids = np.zeros((B, CTX), np.int64)
    dur, gap = np.zeros((B, CTX), np.float32), np.zeros((B, CTX), np.float32)
    seg, pos, src = np.zeros((B, CTX), np.int64), np.zeros((B, CTX), np.int64), np.zeros((B, CTX), np.int64)
    index = []
    for r, (ci, docs) in enumerate(rows):
        c, o = corpora[ci], 0
        for j, k in enumerate(docs):
            a, z = int(c["doc_off"][k]), int(c["doc_off"][k + 1])
            n, s = z - a, int(c["doc_src"][k])
            ids[r, o] = BOS_REAL if s else BOS_SYN
            ids[r, o + 1:o + 1 + n] = c["unit"][a:z]
            ids[r, o + 1 + n] = EOS
            dur[r, o + 1:o + 1 + n] = c["dur_ms"][a:z] / 1000.0
            gap[r, o + 1:o + 1 + n] = c["gap_ms"][a:z] / 1000.0
            seg[r, o:o + n + 2] = j + 1
            pos[r, o:o + n + 2] = np.arange(n + 2)
            src[r, o:o + n + 2] = s
            index.append((r, o, ci, k))
            o += n + 2
    return {"ids": ids, "dur": dur, "gap": gap, "seg": seg, "pos": pos, "src": src}, index


def to_device(b, device):
    return {k: (torch.from_numpy(v).pin_memory().to(device, non_blocking=True) if device == "cuda"
                else torch.from_numpy(v)) for k, v in b.items()}


def prefetch(it, n=4):
    q = queue.Queue(n)

    def work():
        for x in it:
            q.put(x)
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (x := q.get()) is not None:
        yield x


def fit_mu(c, chunk=50_000_000):
    """Statistics of a training corpus (its base times), for the input centring:
    mz, ml = mean z(d) and mean ln d per unit id; mz_all = mean z(d) over all units (count-weighted);
    mzg = mean z(γ) over word-initial units that are not first in their document (γ = 0 included)."""
    sz, sl, n = np.zeros(NV), np.zeros(NV), np.zeros(NV)
    sg, ng = 0.0, 0
    first = np.asarray(c["doc_off"][:-1])
    for a in range(0, len(c["unit"]), chunk):
        u = np.asarray(c["unit"][a:a + chunk]).astype(np.int64)
        d = np.asarray(c["dur_ms"][a:a + chunk]).astype(np.float64) / 1000.0
        sz += np.bincount(u, np.log1p(d / Z_UNIT), NV)
        sl += np.bincount(u, np.log(np.maximum(d, 1e-3)), NV)
        n += np.bincount(u, minlength=NV)
        sel = data.IS_INITIAL[u]
        sel[first[(first >= a) & (first < a + len(u))] - a] = False
        sg += float(np.log1p(np.asarray(c["gap_ms"][a:a + chunk])[sel] / 1000.0 / Z_UNIT).sum())
        ng += int(sel.sum())
    mz_all = float(sz.sum() / max(1.0, n.sum()))
    seen = n > 0
    mz, ml = np.zeros(NV), np.zeros(NV)
    mz[seen], ml[seen] = sz[seen] / n[seen], sl[seen] / n[seen]
    units = seen & (np.arange(NV) >= SPN)
    mz[~seen & (np.arange(NV) >= SPN)] = mz[units].mean() if units.any() else 0.0
    ml[~seen & (np.arange(NV) >= SPN)] = ml[units].mean() if units.any() else math.log(0.08)
    return {"mu_z": torch.tensor(mz, dtype=torch.float32), "mu_ln": torch.tensor(ml, dtype=torch.float32),
            "mu_z_all": mz_all, "mu_zg": sg / max(1, ng)}


@torch.no_grad()
def set_mu(model, fit, rows):
    """Write the fit_mu statistics into the given source rows of the model's buffers."""
    for r in rows:
        model.mu_z[r], model.mu_ln[r] = fit["mu_z"], fit["mu_ln"]
        model.mu_z_all[r], model.mu_zg[r] = fit["mu_z_all"], fit["mu_zg"]


def mu_summary(model):
    return {"mu_z_all": model.mu_z_all.tolist(), "mu_zg": model.mu_zg.tolist(),
            "mu_z_sha256": [hashlib.sha256(model.mu_z[r].cpu().numpy().tobytes()).hexdigest()[:16] for r in (0, 1)]}


def phase1_batches(c, seed, epochs):
    L = doc_lengths(c)
    rows = []
    for ep in range(epochs):
        rows += pack(L, np.random.default_rng([seed, 1, ep]).permutation(len(L)).tolist())
    return [[(0, r) for r in rows[i:i + BATCH_ROWS]] for i in range(0, len(rows) - BATCH_ROWS + 1, BATCH_ROWS)]


def phase2_batches(real, syn, seed, passes=3, replay=REPLAY):
    """Each batch: round(64 * 0.2) synthetic rows + the rest real. Both streams depend only on the
    seed and the document lengths, so they are identical across arms (same units, other times)."""
    n_syn = round(BATCH_ROWS * replay)
    n_real = BATCH_ROWS - n_syn
    Lr, Ls = doc_lengths(real), doc_lengths(syn)
    rr = []
    for p in range(passes):
        rr += pack(Lr, np.random.default_rng([seed, 2, p]).permutation(len(Lr)).tolist())
    steps = len(rr) // n_real
    rs, ep = [], 0
    while len(rs) < steps * n_syn:
        rs += pack(Ls, np.random.default_rng([seed, 3, ep]).permutation(len(Ls)).tolist())
        ep += 1
    return [[(0, r) for r in rr[i * n_real:(i + 1) * n_real]] + [(1, r) for r in rs[i * n_syn:(i + 1) * n_syn]]
            for i in range(steps)]


def write_corpus(d, unit, dur, gap, doc_off, doc_src, extra=None, meta=None):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    arrs = {"unit": unit.astype(np.uint8), "dur_ms": dur.astype(np.uint16), "gap_ms": gap.astype(np.uint16),
            "doc_off": doc_off.astype(np.int64), "doc_src": doc_src.astype(np.uint8), **(extra or {})}
    for k, v in arrs.items():
        np.save(d / f"{k}.npy", v)
    (d / "meta.json").write_text(json.dumps({"fake": True, **(meta or {})}, indent=1))


def fake_corpus(d, docs, real, seed, max_len=1022, variants=("shuffled_s0", "strat_s0", "dshuf_s0")):
    """A tiny random corpus in the §2 format (development and tests only; marked fake in meta.json).
    Variants: dshuf_* permute durations within unit ids per document (dur_ms.<v>.npy only); the
    others permute word-boundary gaps per document (gap_ms.<v>.npy only)."""
    rng = np.random.default_rng(seed)
    U, Dm, G, off, W, mark, utt, wdoc = [], [], [], [0], [0], [], [], []
    step = 10 if real else 25
    for k in range(docs):
        n_target = int(rng.integers(8, max_len + 1))
        n = 0
        while True:
            wl = int(rng.integers(1, 6))
            if n + wl > n_target:
                break
            ph = rng.integers(0, 69, wl)
            ids = 6 + 2 * ph
            ids[0] -= 1
            if rng.random() < 0.02:
                ids, wl = np.array([SPN]), 1
            U += ids.tolist()
            Dm += (step * np.maximum(rng.lognormal(math.log(80 / step), 0.4, wl).round(), 3 if real else 1)).astype(int).tolist()
            g = [0] * wl
            if n > 0 and rng.random() < 0.3:
                g[0] = int(step * max(1, round(rng.lognormal(math.log(250 / step), 0.8))))
            G += g
            n += wl
            W.append(len(U))
            mark.append(int(rng.integers(0, 8)))
            utt.append(bool(rng.random() < 0.05))
            wdoc.append(k)
        off.append(len(U))
    U, Dm, G, off = np.array(U), np.array(Dm), np.minimum(np.array(G), 65535), np.array(off)
    extra = {"word_off": np.array(W, np.int64), "w_mark": np.array(mark, np.uint8),
             "w_utt_end": np.array(utt, bool), "w_doc": np.array(wdoc, np.int32)} if real else None
    write_corpus(d, U, Dm, G, off, np.full(docs, int(real)), extra, {"docs": docs, "units": len(U), "seed": seed})
    for v in variants:
        r = np.random.default_rng([seed, zlib.crc32(v.encode())])
        if v.startswith("dshuf"):
            dv = Dm.copy() if isinstance(Dm, np.ndarray) else np.array(Dm)
            for k in range(docs):
                for x in np.unique(U[off[k]:off[k + 1]]):
                    if x != SPN:
                        idx = off[k] + np.flatnonzero(U[off[k]:off[k + 1]] == x)
                        dv[idx] = dv[r.permutation(idx)]
            np.save(Path(d) / f"dur_ms.{v}.npy", dv.astype(np.uint16))
            continue
        gv = G.copy()
        for k in range(docs):
            a, z = off[k], off[k + 1]
            idx = a + 1 + np.flatnonzero(np.isin(U[a + 1:z], np.r_[SPN, np.arange(5, NV, 2)]))
            gv[idx] = gv[r.permutation(idx)]
        np.save(Path(d) / f"gap_ms.{v}.npy", gv.astype(np.uint16))
    return d


# ---------------------------------------------------------------- training

def make_opt(model, device):
    tp = {id(p) for p in model.time_params()}
    dec, nodec, tim = [], [], []
    for p in model.parameters():
        (tim if id(p) in tp else dec if p.dim() >= 2 else nodec).append(p)
    groups = [{"params": dec, "weight_decay": WD, "lr": PEAK_LR}, {"params": nodec, "weight_decay": 0.0, "lr": PEAK_LR}]
    if tim:
        groups.append({"params": tim, "weight_decay": 0.0, "lr": PEAK_LR * TIME_LR})
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=device == "cuda")


def lr_factor(s, steps, warmup):
    if s < warmup:
        return (s + 1) / warmup
    p = (s - warmup) / max(1, steps - warmup)
    return MIN_LR / PEAK_LR + (1 - MIN_LR / PEAK_LR) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def curriculum(family, frac):
    """Schedule of the curriculum families at fraction frac of the Phase-1 steps (Phase 2 and
    eval: frac = 1, pure V). vcurr -> (p_γ, p_δ) reveal probabilities (p_δ <= p_γ); vwomb ->
    (P(g = 1), weight of the within-class phone loss). None for the other families."""
    if family == "vcurr":
        if frac < 0.3:
            return 1.0, 1.0
        if frac < 0.6:
            return 1.0, 1.0 - (frac - 0.3) / 0.3
        if frac < 0.9:
            return 1.0 - (frac - 0.6) / 0.3, 0.0
        return 0.0, 0.0
    if family == "vwomb":
        if frac < 0.3:
            return 0.0, 0.0
        if frac < 0.6:
            return (frac - 0.3) / 0.3, (frac - 0.3) / 0.3
        return 1.0, 1.0
    return None


def curriculum_inputs(family, sched, shape, seed, step, micro_index):
    """Per-position draws for one micro-batch, deterministic per (seed, step, micro-batch). One uniform
    per position for both vcurr draws, so δ revealed implies γ revealed."""
    if sched is None or (family == "vcurr" and sched[0] == 0) or (family == "vwomb" and sched[0] == 1):
        return {}
    u = np.random.default_rng([seed, 11, step, micro_index]).random(shape, dtype=np.float32)
    if family == "vcurr":
        return {"rev_g": u < sched[0], "rev_d": u < sched[1]}
    return {"gate": (u < sched[0]).astype(np.float32)}


def next_gap_ms(ids, seg, gap):
    """γ_{i+1} in integer ms where i and i+1 are units of the same document (the γ mask), else -1 (numpy)."""
    unit = ids >= SPN
    has = np.zeros_like(unit)
    has[:, :-1] = unit[:, :-1] & unit[:, 1:] & (seg[:, 1:] == seg[:, :-1])
    g = np.zeros(ids.shape, np.int64)
    g[:, :-1] = np.round(gap[:, 1:].astype(np.float64) * 1000)
    return np.where(has, g, -1)


def grid_ms(src):
    return np.where(src == 1, data.GRID_OF_SRC[1][0], data.GRID_OF_SRC[0][0])


def listen_draw(shape, seed, step, micro_index):
    """akroatis: t ~ q per position, independent of the data (seconds, float64): 0 with probability
    LISTEN_P0, else log-uniform on [LISTEN_LO, LISTEN_HI]; deterministic per (seed, step, micro-batch)."""
    r = np.random.default_rng([seed, 13, step, micro_index])
    u, v = r.random(shape), r.random(shape)
    lo, hi = math.log(LISTEN_LO), math.log(LISTEN_HI)
    return np.where(u < LISTEN_P0, 0.0, np.exp(lo + (hi - lo) * v))


def listen_cdf(x_s):
    """P(listen_draw < x) (x in seconds, numpy): the point mass LISTEN_P0 at 0 plus the log-uniform part."""
    lo, hi = math.log(LISTEN_LO), math.log(LISTEN_HI)
    with np.errstate(divide="ignore"):
        u = np.clip((np.log(np.maximum(x_s, 1e-300)) - lo) / (hi - lo), 0.0, 1.0)
    return LISTEN_P0 + (1 - LISTEN_P0) * u


def listen_p_zero(g_ms, gr_ms):
    """π(γ) = P(t_fed = 0 | γ_{i+1} = g) under listen_inputs: draw floored to 0 (draw < one grid step) or
    floored above g (draw >= (floor(g / gr) + 1) gr); g < 0 = no next unit in the document: γ = inf."""
    above = np.where(g_ms < 0, 0.0, 1.0 - listen_cdf((np.floor(np.maximum(g_ms, 0) / gr_ms) + 1) * gr_ms / 1000.0))
    return listen_cdf(gr_ms / 1000.0) + above


def listen_inputs(family, mb, seed, step, micro_index):
    """akroatis training inputs: listen_t (float32 s) = listen_draw floored to the source grid
    (upsilon6phi_data.GRID_OF_SRC), set to 0 where it exceeds γ_{i+1}; at a unit whose document ends next
    (EOS target) γ = inf (the draw is fed); at non-unit positions t = 0. For t > 0, P(t_fed = t | data)
    ∝ 1[γ_{i+1} >= t], so the targets follow P(· | history, γ_{i+1} >= t). For t = 0 the selection is
    π(γ) = listen_p_zero (1 at γ = 0, falling with γ): listen_w = 1 / π(γ_{i+1}) at t = 0 (1 where t > 0)
    weights that position's loss terms, so the model at t = 0 learns the unconditional P(·) (as V),
    without dropping positions (π >= LISTEN_P0: w <= 1 / LISTEN_P0). {} for the other families (no draw)."""
    if family not in LISTENERS:
        return {}
    ids, seg = mb["ids"], mb["seg"]
    gr = grid_ms(mb["src"])
    t_ms = np.floor(listen_draw(ids.shape, seed, step, micro_index) * 1000 / gr).astype(np.int64) * gr
    g = next_gap_ms(ids, seg, mb["gap"])
    unit = ids >= SPN
    eos = np.zeros_like(unit)
    eos[:, :-1] = unit[:, :-1] & (ids[:, 1:] == EOS) & (seg[:, 1:] == seg[:, :-1])
    t_ms = np.where((unit & (g >= 0) & (t_ms <= g)) | eos, t_ms, 0)
    w = np.where((t_ms == 0) & (unit & ((g >= 0) | eos)), 1.0 / listen_p_zero(np.where(eos, -1, g), gr), 1.0)
    return {"listen_t": (t_ms / 1000.0).astype(np.float32), "listen_w": w.astype(np.float32)}


def train_loop(model, corpora, batches, a, device, fwd=None, log_every=50):
    """Returns curve, seconds, tokens. fwd: a compiled model (or None).
    Curricula (vcurr, vwomb) follow `curriculum` over the Phase-1 steps; Phase 2 is pure V.
    akroatis: listen_inputs in both phases (its γ nats are conditional on γ >= t)."""
    fwd = model if fwd is None else fwd
    steps = len(batches)
    fam, phase, seed = model.family, getattr(a, "phase", 1), getattr(a, "seed", 0)
    sched_of = lambda si: curriculum(fam, si / steps if phase == 1 else 1.0)  # noqa: E731
    warm = warmup_steps(a, steps)
    opt = make_opt(model, device)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, steps, warm))
    micro = a.micro
    model.train()

    def gen():      # built and pinned in a worker thread; no GPU sync inside a step
        for si, rows in enumerate(batches):
            mbs = [make_batch(corpora, rows[i:i + micro])[0] for i in range(0, len(rows), micro)]
            mbs = [{**mb, **curriculum_inputs(fam, sched_of(si), mb["ids"].shape, seed, si, mi),
                    **listen_inputs(fam, mb, seed, si, mi)} for mi, mb in enumerate(mbs)]
            # phone targets = positions bos..last unit of every document = units + docs
            cnt = sum(int((mb["seg"] > 0).sum() - ((mb["pos"] == 0) & (mb["seg"] > 0)).sum()) for mb in mbs)
            real = sum(int((mb["seg"] > 0).sum()) for mb in mbs)
            if device == "cuda":
                mbs = [{k: torch.from_numpy(v).pin_memory() for k, v in mb.items()} for mb in mbs]
            yield mbs, cnt, real
    curve, t0, toks, toks_real = [], time.time(), 0, 0
    zero = lambda: {k: torch.zeros((), device=device, dtype=torch.float64)  # noqa: E731
                    for k in ("phone", "gamma", "delta", "n", "n_gamma", "n_delta", "loss")}
    acc, times = zero(), []
    params = [p for p in model.parameters() if p.requires_grad]
    gbuf = [torch.zeros_like(p) for p in params] if fwd is not model else None
    for step, (mbs, cnt, real) in enumerate(prefetch(gen()), 1):
        ts = time.time()
        cur = sched_of(step - 1)
        for mi, mb in enumerate(mbs):
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else torch.from_numpy(v)) for k, v in mb.items()}
            if fwd is not model:
                torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                out = fwd(b)
            n, m = nats(out, b, classes=fam == "vwomb")
            lg, ld, lph = n["gamma"], n["delta"], n["phone"]
            mg, md = m["gamma"], m["delta"]
            if "rev_g" in b:                # revealed at i: its nats at i are left out of the loss (and of the curve)
                lg = torch.where(b["rev_g"], 0.0, lg)
                ld = torch.where(b["rev_g"] & b["rev_d"], 0.0, ld)
                mg, md = mg & ~b["rev_g"], md & ~(b["rev_g"] & b["rev_d"])
            if fam == "vwomb":
                lph = n["class"] + cur[1] * n["within"]
            if "listen_w" in b:             # akroatis: 1 / π(γ) at t = 0 (listen_inputs); curve stays unweighted
                w = b["listen_w"]
                loss = ((lph * w).sum() + (lg * w).sum() + (ld * w).sum()) / cnt
            else:
                loss = (lph.sum() + lg.sum() + ld.sum()) / cnt
            loss.backward()
            if gbuf is not None:            # cudagraphs: graph outputs are reused, so accumulate outside them
                gs = [p.grad for p in params]
                torch._foreach_add_(gbuf, gs) if mi else torch._foreach_copy_(gbuf, gs)
                for p in params:
                    p.grad = None
            acc["phone"] += n["phone"].detach().sum()
            acc["gamma"] += lg.detach().sum()
            acc["delta"] += ld.detach().sum()
            acc["loss"] += loss.detach() * cnt
            acc["n"] += m["phone"].sum()
            acc["n_gamma"] += mg.sum()
            acc["n_delta"] += md.sum()
            toks += b["ids"].numel()
        toks_real += real
        if gbuf is not None:
            for p, g in zip(params, gbuf):
                p.grad = g
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        if not torch.isfinite(gn):
            raise SystemExit(f"non-finite gradient at step {step}")
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=gbuf is None)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - ts)
        if step % log_every == 0 or step == steps:
            per = lambda k, nk: float(acc[k]) / max(1.0, float(acc[nk]))  # noqa: E731
            # nats per scored position of each quantity (vcurr: revealed positions are not scored);
            # loss = the training loss (sum of the three / phone targets)
            row = {"step": step, "lr": sched.get_last_lr()[0], "grad_norm": float(gn),
                   "phone_nats": per("phone", "n"), "gamma_nats": per("gamma", "n_gamma"),
                   "delta_nats": per("delta", "n_delta"), "loss": per("loss", "n"),
                   "seconds": round(time.time() - t0, 1), **({"curriculum": cur} if cur else {})}
            curve.append(row)
            print(json.dumps(row), flush=True)
            acc = zero()
    return curve, time.time() - t0, toks, toks_real, times


def warmup_steps(a, steps):
    return min(a.warmup, max(1, steps // 10))


COMPILE_MODES = {0: "eager", 1: "torch.compile (inductor; needs a C compiler for triton)",
                 2: "torch.compile(backend='cudagraphs') (no codegen)"}


def compiled(model, mode):
    if mode == 1:
        return torch.compile(model)
    if mode == 2:
        return torch.compile(model, backend="cudagraphs")
    return model


def out_dir(date):
    d = Path(os.environ.get("KAIROS_RUNS_UPSILON6PHI", HERE / "runs")) / date / STAGE
    d.mkdir(parents=True, exist_ok=True)
    return d


def ckpt_path(tag):
    return CACHE / "ckpt" / f"{tag}.pt"


def p1_tag(family, seed):
    return f"p1_{family}_s{seed}"


def p2_tag(family, arm, base, seed):
    return f"p2_{family}_{arm}_b{base}_s{seed}"


def save_ckpt(model, tag, extra):
    p = ckpt_path(tag)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"family": model.family, "cfg": model.cfg, "state_dict": model.state_dict(), **extra}, p)
    return p


def load_ckpt(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = Model(ck["family"], ck.get("seed", 0), ck["cfg"])
    sd = dict(ck["state_dict"])
    for k in ("mu_z", "mu_ln"):         # checkpoints before the per-source centring: one row for both sources
        if sd[k].dim() == 1:
            sd[k] = sd[k][None].repeat(2, 1)
    for k in ("mu_z_all", "mu_zg"):     # not fitted then: NaN (the reveal / inject_mean paths refuse it)
        sd.setdefault(k, torch.full((2,), float("nan")))
    m.load_state_dict(sd)
    return m.to(device), ck


def corpus_info(c):
    return {"name": c["name"], "variant": c["variant"], "dir": str(c["dir"]), "docs": len(c["doc_off"]) - 1,
            "units": int(len(c["unit"])), "meta_sha256": hashlib.sha256(
                json.dumps(c["meta"], sort_keys=True).encode()).hexdigest() if c["meta"] else None}


def run_phase(a, phase):
    import stage0
    device = "cuda"
    a.phase = phase
    torch.manual_seed(a.seed)
    t0 = time.time()
    cfg = TINY if a.tiny else CFG
    if phase == 1:
        tag = p1_tag(a.family, a.seed)
        c = open_corpus(a.corpus, root=a.root)
        corpora = [c]
        model = build(a.family, a.seed, cfg)
        set_mu(model, fit_mu(c), (0, 1))     # row 1 (real) = the Phase-1 fit until Phase 2 refits it
        batches = phase1_batches(c, a.seed, a.epochs)
        data = {"train": corpus_info(c), "epochs": a.epochs,
                "mu_rows": {"0": f"fit on {a.corpus}", "1": f"copy of row 0 ({a.corpus})"}}
    else:
        tag = p2_tag(a.family, a.arm, a.base_seed, a.seed)
        base = ckpt_path(p1_tag(a.family, a.base_seed)) if not a.base_ckpt else Path(a.base_ckpt)
        model, bck = load_ckpt(base)
        real_base = open_corpus(a.corpus, root=a.root)
        real = open_corpus(a.corpus, arm_variant(a.arm, a.seed), root=a.root)
        syn = open_corpus(a.replay_corpus, root=a.root)
        corpora = [real, syn]
        assert (np.asarray(real_base["doc_src"]) == 1).all() and (np.asarray(syn["doc_src"]) == 0).all(), "sources"
        set_mu(model, fit_mu(real_base), (1,))   # row 0 (synthetic replay) stays as in the Phase-1 checkpoint
        batches = phase2_batches(real, syn, a.seed, a.passes)
        data = {"train": corpus_info(real), "replay": corpus_info(syn), "passes": a.passes, "replay_fraction": REPLAY,
                "base_checkpoint": {"path": str(base), "sha256": stage0.sha256(base)},
                "mu_rows": {"0": "kept from the base checkpoint", "1": f"fit on {a.corpus} (base times)"}}
    data["mu"] = mu_summary(model)
    model = model.to(device)
    if a.max_steps:
        batches = batches[:a.max_steps]
    fwd = compiled(model, a.compile)
    valid = None
    if a.valid:
        vc = open_corpus(a.valid, a.valid_variant, root=a.root)
        valid = {"step0": summary(evaluate(model, vc, device=device, max_docs=a.valid_docs))}
        print("valid step 0", json.dumps(valid["step0"]), flush=True)
    torch.cuda.reset_peak_memory_stats()
    curve, secs, toks, toks_real, _ = train_loop(model, corpora, batches, a, device, fwd)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    if a.valid:
        valid["final"] = summary(evaluate(model, vc, device=device, max_docs=a.valid_docs))
        print("valid final", json.dumps(valid["final"]), flush=True)
    if a.smoke:
        print(f"smoke {tag}: {len(batches)} steps, {secs / max(1, len(batches)):.3f} s/step, "
              f"{toks_real / secs:.0f} unit-positions/s, peak {peak:.2f} GiB")
        return
    ck = save_ckpt(model, tag, {"seed": a.seed, "phase": phase, "arm": getattr(a, "arm", None),
                                "base_seed": getattr(a, "base_seed", None), "steps": len(batches)})
    out = out_dir(a.date)
    stage0.write_csv(out / f"curve_{tag}.csv", [{"tag": tag, **r} for r in curve])
    rec = {"id": f"{a.date}/{STAGE}/{tag}", "phase": phase, "family": a.family, "seed": a.seed,
           "arm": getattr(a, "arm", None), "base_seed": getattr(a, "base_seed", None),
           "prereg_commit": a.prereg_commit, "config": cfg, "parameters": n_params(model),
           "flops_per_token": flops_per_token(model), "steps": len(batches), "batch_rows": BATCH_ROWS,
           "micro": a.micro, "compile": bool(a.compile), "warmup_steps": warmup_steps(a, len(batches)),
           "attention": "varlen" if VARLEN else "sdpa_mask", "data": data, "vocab_source": VOCAB_SOURCE,
           "results": {"final_curve": curve[-1] if curve else None, "valid": valid},
           "checkpoint": {"path": str(ck), "sha256": stage0.sha256(ck)},
           "train_seconds": round(secs, 1), "positions": toks, "unit_positions": toks_real,
           "peak_allocated_gib": round(peak, 2),
           "environment": {**stage0.environment(device), "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")},
           "wall_seconds": round(time.time() - t0, 1)}
    (out / f"record_{tag}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rec["results"], indent=1))


def cmd_phase1(a):
    run_phase(a, 1)


def cmd_phase2(a):
    run_phase(a, 2)


# ---------------------------------------------------------------- probe (PC6)

def cmd_probe(a):
    device = "cuda"
    cfg = TINY if a.tiny else CFG
    if a.corpus:
        c = open_corpus(a.corpus, root=a.root)
    else:
        d = Path(a.scratch or (CACHE / "probe_fake"))
        c = open_corpus("syn", root=d) if (d / "syn" / "unit.npy").exists() else \
            open_corpus("syn", root=fake_corpus(d / "syn", 3000, False, 0).parent)
    one = phase1_batches(c, 0, 1)
    batches = phase1_batches(c, 0, math.ceil(a.steps / max(1, len(one))))[:a.steps]
    res = []
    for comp in [int(x) for x in a.compile_modes.split(",")]:
        model = build(a.family, 0, cfg).to(device)
        fwd = compiled(model, comp)
        torch.cuda.reset_peak_memory_stats()
        _, secs, toks, toks_real, times = train_loop(model, [c], batches, a, device, fwd, log_every=max(1, a.steps // 4))
        skip = min(len(times) // 4, 20)
        tt = sum(times[skip:])
        per = toks / len(times)
        tps = per * (len(times) - skip) / tt
        tps_real = toks_real / len(times) * (len(times) - skip) / tt
        r = {"family": a.family, "config": cfg, "compile": comp, "micro": a.micro, "steps": len(times),
             "timed_steps": len(times) - skip, "s_per_step": tt / (len(times) - skip),
             "positions_per_s": tps, "unit_positions_per_s": tps_real, "fill": toks_real / toks,
             "parameters": n_params(model), "flops_per_token": flops_per_token(model),
             "mfu": flops_per_token(model) * tps / a.peak, "mfu_unit_positions": flops_per_token(model) * tps_real / a.peak,
             "peak_flops": a.peak,
             "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
             "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30, "first_step_s": times[0],
             "wall_s": secs}
        print(json.dumps(r), flush=True)
        res.append(r)
        del model, fwd
        torch.cuda.empty_cache()
    if a.date:
        (out_dir(a.date) / f"probe_{a.family}.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- eval

def parse_override(s):
    """'inject_off,rot_off@6+7' -> {'inject_off': None, 'rot_off': {6, 7}}."""
    ov = {}
    for part in filter(None, (s or "").split(",")):
        name, _, layers = part.partition("@")
        ov[name] = {int(x) for x in layers.split("+")} if layers else None
    return ov


def listen_eval_inputs(b, listen_ms, subset_ms):
    """akroatis eval (torch): fed t_i = listen_ms floored to the source grid wherever i has a next unit in
    its document with γ_{i+1} >= listen_ms, else 0; subset S_T = {i: next unit in the document,
    γ_{i+1} >= subset_ms} (T unfloored; γ in integer ms)."""
    ids, seg, src = b["ids"], b["seg"], b["src"]
    unit = ids >= SPN
    has = unit & torch.cat([(seg[:, 1:] == seg[:, :-1]) & unit[:, 1:], unit.new_zeros(ids.shape[0], 1)], 1)
    g = torch.round(shift(b["gap"]).double() * 1000)
    gr = torch.where(src == 1, data.GRID_OF_SRC[1][0], data.GRID_OF_SRC[0][0]).double()
    fed = torch.floor(listen_ms / gr) * gr
    t = torch.where(has & (g >= listen_ms) & (fed > 0), fed / 1000.0, torch.zeros_like(fed)).float()
    return t, has & (g >= subset_ms)


@torch.no_grad()
def evaluate(model, c, ov=None, device="cuda", micro=16, max_docs=None, samples=4, seed=0, eager=False,
             reveal="none", listen_ms=None, subset_ms=None, hazard=False):
    """Per-unit nats over a corpus (NaN where not scored): unit j's γ/phone/δ nats are scored at position j-1.
    reveal (vcurr only): none (H4), gamma (γ_{j} revealed when predicting unit j) or gamma_delta
    (descriptive). V-womb is always evaluated as pure V; its phone nats are also split into class + within.
    akroatis add-on: listen_ms = fed elapsed silence (default 0; > 0 only for akroatis, whose γ nats are
    then conditional), subset_ms = S_T (default listen_ms; any family) -> res["subset"] (bool per unit j:
    position j-1 in S_T); hazard -> res["hazard"] (γ head as fed: means over the γ-scored positions)."""
    ov = dict(ov or {})
    model.eval()
    assert reveal == "none" or model.family == "vcurr", "reveal needs the vcurr family"
    listen = model.family in LISTENERS
    assert not listen_ms or listen, "listen_ms > 0 needs the akroatis family"
    sub = subset_ms if subset_ms is not None else listen_ms
    N = len(c["unit"])
    keys = ("phone", "gamma", "delta") + (("class", "within") if model.family == "vwomb" else ())
    res = {k: np.full(N, np.nan, np.float32) for k in keys}
    D = len(c["doc_off"]) - 1 if not max_docs else min(max_docs, len(c["doc_off"]) - 1)
    # inject_mean uses the training mean mu_zg (checkpoint), the vcurr reveal mu_z_all; never the eval corpus
    assert "inject_mean" not in ov or torch.isfinite(model.mu_zg).all(), "checkpoint without mu_zg"
    assert reveal == "none" or torch.isfinite(model.mu_z_all).all(), "checkpoint without mu_z_all"
    gen = torch.Generator(device=device).manual_seed(seed)
    if sub is not None:
        res["subset"] = np.zeros(N, bool)
    if hazard:
        K = int(round(HAZARD_MAX / HAZARD_STEP)) + 1
        hz = {k: torch.zeros(K, dtype=torch.float64, device=device) for k in ("h", "S", "drop", "ge", "in")}
        n_hz = n_bd = 0
    rows = pack(doc_lengths(c)[:D], range(D))
    for i in range(0, len(rows), micro):
        nb, index = make_batch([c], [(0, r) for r in rows[i:i + micro]])
        b = to_device(nb, device)
        if reveal != "none":
            b["rev_g"] = torch.ones_like(b["ids"], dtype=torch.bool)
            b["rev_d"] = torch.full_like(b["rev_g"], reveal == "gamma_delta")
        if listen or sub is not None:
            t_fed, in_sub = listen_eval_inputs(b, listen_ms or 0, sub or 0)
            if listen:
                b["listen_t"] = t_fed
        if "lastdur" in ov:
            b["dur_tgt"] = b["dur"]
            b = {**b, "dur": torch.where(b["ids"] >= SPN, model.mu_ln[b["src"], b["ids"]].exp(), b["dur"])}
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            out = model(b, ov, eager=eager)
        n, m = nats(out, b, classes=model.family == "vwomb")
        if "head_pathway" in ov:
            assert model.family == "main", "head_pathway needs the main family"
            acc = {k: torch.zeros_like(n[k]) for k in ("phone", "delta")}
            for _ in range(samples):
                gs = sample_gamma(out["gp"], b["src"], gen)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    o2 = model(b, ov, gnext=gs, eager=eager)
                n2, _ = nats(o2, b)
                for k in acc:
                    acc[k] += n2[k] / samples
            n = {**n, **acc}
        if hazard:      # mean over boundaries (γ_{i+1} > 0): inside a word the mixture gets no likelihood
            sel = m["gamma"]
            g = torch.round(shift(b["gap"]).double()[sel] * 1000)
            Sk, hk = gamma_hazard(out["gp"].float()[sel], b["src"][sel])
            bd = g > 0
            hz["h"] += hk[bd].double().sum(0)
            hz["S"] += Sk.double().sum(0)
            hz["drop"] += (Sk * hk).double().sum(0)
            ge, in_ = binned_empirical_hazard(g, b["src"][sel])
            hz["ge"] += ge
            hz["in"] += in_
            n_hz += int(sel.sum())
            n_bd += int(bd.sum())
        nn_ = {k: v.float().cpu().numpy() for k, v in n.items()}
        mm = {k: v.cpu().numpy() for k, v in m.items()}
        if sub is not None:
            mm["subset"] = in_sub.cpu().numpy()
        for r, o, _, k in index:
            a_, z_ = int(c["doc_off"][k]), int(c["doc_off"][k + 1])
            ln = z_ - a_
            sl = slice(o, o + ln)               # positions bos..last unit predict units 0..n-1
            for key in keys:
                v = np.where(mm["phone" if key in ("class", "within") else key][r, sl], nn_[key][r, sl], np.nan)
                res[key][a_:z_] = v
            if sub is not None:
                res["subset"][a_:z_] = mm["subset"][r, sl]
    if hazard:
        f = lambda x: x.cpu().tolist()  # noqa: E731
        res["hazard"] = {"t_s": [k * HAZARD_STEP for k in range(len(hz["h"]))], "n_positions": n_hz,
                         "fed_listen_ms": listen_ms or 0,
                         "n_boundaries": n_bd, "mean_hazard": f(hz["h"] / max(1, n_bd)),
                         "mean_survival": f(hz["S"] / max(1, n_hz)),
                         "pooled_hazard": f(hz["drop"] / hz["S"].clamp(min=1e-300)),
                         "empirical_hazard": f(hz["in"] / hz["ge"].clamp(min=1)), "empirical_at_risk": f(hz["ge"]),
                         "note": "h(t) = P(γ in t's grid bin | γ >= t) from the γ head on the likelihood's bins "
                                 "(gamma_hazard; h(0) = P(0); first bin censored, h constant there); pooled = "
                                 "sum S_i(t) h_i(t) / sum S_i(t) over γ-scored positions (the descriptive curve); "
                                 "mean = mean of h_i(t) over word boundaries (true γ > 0) only; survival = mean "
                                 "S_i(t) over γ-scored positions; empirical = the corpus γ on the same bins"}
    return res


SUMMARY_SKIP = ("subset", "hazard")


def summary(res):
    res = {k: v for k, v in res.items() if k not in SUMMARY_SKIP}
    return {k: float(np.nanmean(v)) if np.isfinite(v).any() else None for k, v in res.items()} | \
        {f"n_{k}": int(np.isfinite(v).sum()) for k, v in res.items()}


def subset_summary(res, word_phone=None, stratum=None, word_subset=None):
    """Phone (and γ) nats on S_T: per phone target, and per word (words whose first unit is in S_T and that
    are not first in their document) as in word_tables."""
    sel = res["subset"] & np.isfinite(res["phone"])
    r = {"n_units": int(sel.sum()), "phone": float(res["phone"][sel].mean()) if sel.any() else None,
         "gamma": float(np.nanmean(res["gamma"][res["subset"]])) if np.isfinite(res["gamma"][res["subset"]]).any() else None}
    if word_phone is not None:
        w = word_subset & (stratum >= 0)
        r |= {"n_words": int(w.sum()), "word_phone_mean": float(word_phone[w].mean()) if w.any() else None}
    return r


def word_tables(c, res):
    """Per-word phone nats (sum over its units) and the stratum before each word
    (upsilon6phi_data.strata: mark x utterance change; -1 for a document's first word)."""
    wo = np.asarray(c["word_off"])
    ph = np.nan_to_num(res["phone"].astype(np.float64), nan=0.0)
    cs = np.concatenate([[0.0], np.cumsum(ph)])
    return cs[wo[1:]] - cs[wo[:-1]], data.strata(c).astype(np.int8)


def eval_tag(ckpt_tag, corpus, variant, ov="", listen_ms=None, subset_ms=None):
    """listen_ms / subset_ms (akroatis add-on): suffix __listen<fed>_subset<T> when either is given."""
    t = f"{ckpt_tag}__{corpus}_{variant or 'real'}" + (f"__{ov.replace(',', '-').replace('@', 'L').replace('+', '_')}" if ov else "")
    if listen_ms is not None or subset_ms is not None:
        t += f"__listen{listen_ms or 0}_subset{subset_ms if subset_ms is not None else listen_ms}"
    return t


def cmd_eval(a):
    import stage0
    t0 = time.time()
    model, ck = load_ckpt(a.ckpt, a.device)
    if a.listen_t and ck["family"] not in LISTENERS:
        raise SystemExit("--listen-t > 0 needs the akroatis family (others: --subset-t with t = 0)")
    if a.hazard and a.listen_t:
        raise SystemExit("--hazard is the γ head at t = 0")
    c = open_corpus(a.corpus, a.variant, root=a.root)
    ov = parse_override(a.override)
    res = evaluate(model, c, ov, device=a.device, micro=a.micro, max_docs=a.max_docs, eager=a.eager, reveal=a.reveal,
                   listen_ms=a.listen_t, subset_ms=a.subset_t, hazard=a.hazard)
    hz = res.pop("hazard", None)
    ctag = Path(a.ckpt).stem
    tag = eval_tag(ctag, a.corpus, a.variant, a.override, a.listen_t, a.subset_t) + \
        ("" if a.reveal == "none" else f"__reveal_{a.reveal}") + ("__hazard" if a.hazard else "")
    save = {k: torch.from_numpy(v) for k, v in res.items()}
    if "word_off" in c and not a.max_docs:
        wp, st = word_tables(c, res)
        save["word_phone"], save["stratum"] = torch.from_numpy(wp), torch.from_numpy(st)
        if "subset" in res:     # a word is in S_T when its first unit is
            save["word_subset"] = torch.from_numpy(res["subset"][np.asarray(c["word_off"])[:-1]].copy())
    if "subset" in res:         # classes of the next unit and of the unit before the silence (descriptive, by class)
        u = np.asarray(c["unit"]).astype(np.int64)
        save["next_class"] = torch.from_numpy(data.CLASS_OF[u].astype(np.int8))
        save["prev_class"] = torch.from_numpy(data.CLASS_OF[np.concatenate([[0], u[:-1]])].astype(np.int8))
    p = CACHE / "eval" / f"{tag}.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(save, p)
    rec = {"id": f"{a.date}/{STAGE}/eval_{tag}", "checkpoint": {"path": a.ckpt, "sha256": stage0.sha256(Path(a.ckpt))},
           "family": ck["family"], "corpus": corpus_info(c), "override": a.override, "reveal": a.reveal,
           "summary": summary(res),
           "word_phone_mean": float(save["word_phone"][save["stratum"] >= 0].mean()) if "word_phone" in save else None,
           "nats": {"path": str(p), "sha256": stage0.sha256(p)}, "prereg_commit": a.prereg_commit,
           "wall_seconds": round(time.time() - t0, 1)}
    if a.listen_t is not None or a.subset_t is not None:
        sub = a.subset_t if a.subset_t is not None else a.listen_t
        rec |= {"listen_t_ms": a.listen_t or 0, "subset_t_ms": sub,
                "subset_summary": subset_summary(res, *((wp, st, save["word_subset"].numpy()) if "word_subset" in save else ()))}
    if hz is not None:
        rec["hazard"] = hz
        if a.date:
            (out_dir(a.date) / f"hazard_{tag}.json").write_text(json.dumps(hz, indent=1))
    if a.date:
        (out_dir(a.date) / f"eval_{tag}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- compare (fixed by the prereg, runs/2026-12-03/upsilon6phi/prereg.md)

# One eval = (phase, family, arm, eval corpus, eval variant, override). "own" = the arm's own variant at that seed.
# d = value(a) - value(b) per pair; value = mean phone nats per word over the slice (words not first in their document).
# Pairs: H1 and H3_rotation_off_full over base seeds x seeds (V and WITHOUT have 2 Phase-1 bases, design §6);
# H3_rotonly_vs_without and the rest over seeds at base seed 0 (main, ROTONLY, vcurr, vwomb have 1 base).
# Family of the Υ4Σ-style tests (P0/P1/PC2/PC2'/PC3): main, fixed by the prereg (runs/2026-12-03/upsilon6phi/
# prereg.md): like the Υ4Σ model, main's phone head sees the silence before the unit it predicts. The
# family is written into every test spec below. H3_rotation_off_full is the eval ablation on V (design: "the full
# model"; V is the H1 family).
H2_FAMILY = "main"
TESTS = {
    "H1_V_vs_without": {"a": ("without", "real", "control_a", "real", ""), "b": ("V", "real", "control_a", "real", ""),
                        "pairs": "base_x_seed", "rule": "house"},
    "H1_F2_harm": {"a": ("V", "real", "control_a", "real", ""), "b": ("without", "real", "control_a", "real", ""),
                   "pairs": "base_x_seed", "rule": "house"},
    "H1_beyond_lastdur": {"a": ("without", "real", "control_a", "real", ""), "b": ("V", "real", "control_a", "real", "lastdur"),
                          "pairs": "base_x_seed", "rule": "house"},
    "P1_info": {"a": (H2_FAMILY, "strat", "control_a", "real", ""), "b": (H2_FAMILY, "real", "control_a", "real", ""),
                "pairs": "seed", "rule": "house"},
    "P1_total": {"a": (H2_FAMILY, "strat", "control_a", "own", ""), "b": (H2_FAMILY, "real", "control_a", "real", ""),
                 "pairs": "seed", "rule": "report"},
    "P0_info": {"a": (H2_FAMILY, "shuffled", "control_a", "real", ""), "b": (H2_FAMILY, "real", "control_a", "real", ""),
                "pairs": "seed", "rule": "report"},
    "P0_total": {"a": (H2_FAMILY, "shuffled", "control_a", "own", ""), "b": (H2_FAMILY, "real", "control_a", "real", ""),
                 "pairs": "seed", "rule": "report"},
    "P1_gamma_only_info": {"a": (H2_FAMILY, "gstrat", "control_a", "real", ""), "b": (H2_FAMILY, "real", "control_a", "real", ""),
                           "pairs": "seed", "rule": "report"},
    "P1_delta_shuffled_info": {"a": (H2_FAMILY, "dshuf", "control_a", "real", ""), "b": (H2_FAMILY, "real", "control_a", "real", ""),
                               "pairs": "seed", "rule": "report"},
    "H4_vcurr_vs_V": {"a": ("V", "real", "control_a", "real", ""), "b": ("vcurr", "real", "control_a", "real", ""),
                      "pairs": "seed", "rule": "house"},
    "H5_vwomb_vs_V": {"a": ("V", "real", "control_a", "real", ""), "b": ("vwomb", "real", "control_a", "real", ""),
                      "pairs": "seed", "rule": "house"},
    "H3_rotonly_vs_without": {"a": ("without", "real", "control_a", "real", ""), "b": ("rotonly", "real", "control_a", "real", ""),
                              "pairs": "seed", "rule": "house"},
    "H3_rotation_off_full": {"a": ("V", "real", "control_a", "real", "rot_off"), "b": ("V", "real", "control_a", "real", ""),
                             "pairs": "base_x_seed", "rule": "house"},
    "PC2_planted": {"a": (H2_FAMILY, "planted_strat", "control_b", "planted", ""), "b": (H2_FAMILY, "planted", "control_b", "planted", ""),
                    "pairs": "seed", "rule": "house"},
    "PC2p_negative": {"a": (H2_FAMILY, "stratB", "control_b", "real", ""), "b": (H2_FAMILY, "strat", "control_b", "real", ""),
                      "pairs": "seed", "rule": "null"},
}
GATES = {"PC1_min_nats_per_word": 0.02, "PC3_max_two_sigma": 0.002}
# Gates computed by compare (design §8). PC1: Phase-1 checkpoint p1_<family>_s<base> scored on control_b
# (γ-only shuffle gstrat_s<base> minus real; design §8 "shuffling γ"), phone nats per word; pass if d >= PC1_min_nats_per_word for every
# family and base present. Step-0: every Phase-2 arm of a (family, base) starts from the same Phase-1 checkpoint
# (sha256 in the records), so strat - real = 0 at step 0 by construction; T6 covers an untrained WITHOUT model.
GATE_TESTS = {"PC1_liveness": {"families": ("main", "V"), "bases": {"main": (0,), "V": (0, 1)}, "corpus": "control_b",
                                "a": "gstrat_s{base}", "b": "real"},
              "Step0_same_base": {"records": "record_p2_*.json"}}
BASES, SEEDS = (0, 1), (0, 1, 2)


def house(d, va, vb):
    sigma = max(statistics.stdev(va), statistics.stdev(vb)) if len(va) > 1 else float("nan")
    mean = statistics.fmean(d)
    return {"values_a": va, "values_b": vb, "d": d, "d_mean": mean, "sigma": sigma,
            "passes": mean > 0 and mean > 2 * sigma and all(x > 0 for x in d)}


def word_value(ckpt_tag, corpus, var, ov=""):
    """Mean phone nats per word (words not first in their document) of a saved eval, or None."""
    p = CACHE / "eval" / f"{eval_tag(ckpt_tag, corpus, None if var == 'real' else var, ov)}.pt"
    if not p.exists():
        return None
    e = torch.load(p)
    return float(e["word_phone"][e["stratum"] >= 0].mean())


def gate_pc1(suffix, bases):
    g = GATE_TESTS["PC1_liveness"]
    rows = []
    for fam in g["families"]:
        for base in [b for b in bases if b in g["bases"][fam]]:
            va = word_value(p1_tag(fam, base), g["corpus"] + suffix, g["a"].format(base=base))
            vb = word_value(p1_tag(fam, base), g["corpus"] + suffix, g["b"])
            rows.append({"family": fam, "base": base, "shuffled": va, "real": vb,
                         "d": None if va is None or vb is None else va - vb})
    # every expected (family, base) row must be present: a missing eval is a failure, not a pass
    return {"rows": rows, "passes": bool(rows) and all(r["d"] is not None and r["d"] >= GATES["PC1_min_nats_per_word"]
                                                       for r in rows), "on_fail": "stop"}


def gate_step0(out, listeners=False):
    """Same Phase-1 base across a base's Phase-2 arms. The pre-registered check leaves out the add-on's
    families (LISTENERS share the runs dir); listeners=True checks only those (cmd_compare_akroatis)."""
    groups = {}
    for f in sorted(out.glob(GATE_TESTS["Step0_same_base"]["records"])):
        r = json.loads(f.read_text(encoding="utf-8"))
        if (r["family"] in LISTENERS) != listeners:
            continue
        groups.setdefault(f"{r['family']}_b{r['base_seed']}", {})[f"{r['arm']}_s{r['seed']}"] = \
            r["data"]["base_checkpoint"]["sha256"]
    res = {k: {"arms": sorted(v), "same_base": len(set(v.values())) == 1} for k, v in groups.items()}
    return {"groups": res, "passes": None if not res else all(x["same_base"] for x in res.values()), "on_fail": "bug"}


def cmd_compare(a):
    out = out_dir(a.date)

    def value(spec, base, seed):
        fam, arm, corpus, var, ov = spec
        var = arm_variant(arm, seed) if var == "own" else var
        return word_value(p2_tag(fam, arm, base, seed), corpus + a.suffix, var, ov)

    res = {}
    for name, t in TESTS.items():
        pairs = [(b, s) for b in a.bases for s in a.seeds] if t["pairs"] == "base_x_seed" else [(a.bases[0], s) for s in a.seeds]
        va = [value(t["a"], b, s) for b, s in pairs]
        vb = [value(t["b"], b, s) for b, s in pairs]
        if None in va or None in vb:
            res[name] = {"status": "missing", "pairs": pairs}
            continue
        r = house([x - y for x, y in zip(va, vb)], va, vb)
        if t["rule"] == "null":
            r["passes"] = abs(r["d_mean"]) < 2 * r["sigma"]
        res[name] = {"pairs": pairs, "rule": t["rule"], **r}
    if all(res[k].get("d_mean") is not None for k in ("P1_info", "P0_info")):
        res["R_info"] = {"ratio_of_means": res["P1_info"]["d_mean"] / res["P0_info"]["d_mean"]}
    for k, (tot, info) in {"P1_damage": ("P1_total", "P1_info"), "P0_damage": ("P0_total", "P0_info")}.items():
        if "d" in res[tot] and "d" in res[info]:
            res[k] = {"d": [x - y for x, y in zip(res[tot]["d"], res[info]["d"])]}
    real_b = [value((H2_FAMILY, "real", "control_b", "real", ""), a.bases[0], s) for s in a.seeds[:2]]
    res["PC3_seed_noise"] = {"values": real_b, "passes": None if None in real_b or len(real_b) < 2 else
                             2 * statistics.stdev(real_b) <= GATES["PC3_max_two_sigma"]}
    res["PC1_liveness"] = gate_pc1(a.suffix, a.bases)
    res["Step0_same_base"] = gate_step0(out)
    (out / f"decision{a.suffix}.json").write_text(json.dumps(
        {"tests": TESTS, "gates": GATES, "gate_tests": GATE_TESTS, "prereg_commit": a.prereg_commit,
         "corpus_suffix": a.suffix, "bases": a.bases, "seeds": a.seeds, "results": res},
        ensure_ascii=False, indent=1))
    for k, v in res.items():
        print(f"{k:28} " + (f"d {v['d_mean']:+.4f}  2σ {2 * v['sigma']:.4f}  {'περνά' if v['passes'] else '—'}"
                            if "d_mean" in v else json.dumps(v)[:120]))


# ---------------------------------------------------------------- compare, akroatis add-on (approved 4/12 07:14)

# value(listen, subset) = mean phone nats per word over the words of S_T (first unit in S_T, not first in the
# document) of akroatis fed t = listen ms there; Phase 2 at base seed 0, eval corpus control_a.
# HA1 (confirmatory, house rule): d = value(25, 200) - value(200, 200), akroatis real, per seed.
AKRO_HA1 = {"family": "akroatis", "arm": "real", "corpus": "control_a", "listen_a": 25, "listen_b": 200, "subset": 200}
AKRO_ARMS = ("real", "gstrat")


def akro_value(ckpt_tag, corpus, listen_ms, subset_ms):
    p = CACHE / "eval" / f"{eval_tag(ckpt_tag, corpus, None, '', listen_ms, subset_ms)}.pt"
    if not p.exists():
        return None
    e = torch.load(p)
    w = e["word_subset"] & (e["stratum"] >= 0)
    return float(e["word_phone"][w].mean()) if bool(w.any()) else None


def akro_by_class(ckpt_tag, corpus, listen_ms, subset_ms):
    """Descriptive: phone nats per target on S_T by the class (upsilon6phi_data.CLASS_OF) of the next unit and of
    the unit before the silence (end of the previous word)."""
    p = CACHE / "eval" / f"{eval_tag(ckpt_tag, corpus, None, '', listen_ms, subset_ms)}.pt"
    if not p.exists():
        return None
    e = torch.load(p)
    ph, sub = e["phone"].numpy(), e["subset"].numpy()
    sel = sub & np.isfinite(ph)
    nxt, prv = e["next_class"].numpy(), e["prev_class"].numpy()   # j-1 is in j's document when j is in S_T
    out = {}
    for name, cl in (("next", nxt), ("prev", prv)):
        out[name] = {data.CLASS_NAMES[k]: {"n": int((sel & (cl == k)).sum()), "phone": float(ph[sel & (cl == k)].mean())}
                     for k in np.unique(cl[sel])}
    return out


def cmd_compare_akroatis(a):
    out = out_dir(a.date)
    corpus = AKRO_HA1["corpus"] + a.suffix
    tag = lambda fam, arm, s: p2_tag(fam, arm, 0, s)  # noqa: E731
    val = lambda fam, arm, L, T: [akro_value(tag(fam, arm, s), corpus, L, T) for s in a.seeds]  # noqa: E731
    mean = lambda x: None if not x or None in x else statistics.fmean(x)  # noqa: E731
    res = {}
    va = val("akroatis", AKRO_HA1["arm"], AKRO_HA1["listen_a"], AKRO_HA1["subset"])
    vb = val("akroatis", AKRO_HA1["arm"], AKRO_HA1["listen_b"], AKRO_HA1["subset"])
    res["HA1_listen_200_vs_25_on_S200"] = ({"status": "missing", "values_a": va, "values_b": vb}
                                           if None in va + vb else
                                           {"rule": "house", **house([x - y for x, y in zip(va, vb)], va, vb)})
    curves = {}
    for arm in AKRO_ARMS:   # d(T) = value(t = 0) - value(t = T) on S_T (> 0: listening helps)
        rows = []
        for T in LISTEN_TS:
            v0, vT = val("akroatis", arm, 0, T), val("akroatis", arm, T, T)
            d = None if None in v0 + vT else [x - y for x, y in zip(v0, vT)]
            rows.append({"T_ms": T, "t0": v0, "tT": vT, "d": d, "d_mean": mean(d)})
        curves[arm] = rows
    res["curve_d_T"] = curves
    frac = []               # main's gain on S_T (V - main, t = 0 for both) and akroatis' share of it
    for T in LISTEN_TS:
        vV, vm = val("V", "real", None, T), val("main", "real", None, T)
        g = None if None in vV + vm else [x - y for x, y in zip(vV, vm)]
        dT = next(r["d"] for r in curves["real"] if r["T_ms"] == T)
        v0 = val("akroatis", "real", 0, T)
        frac.append({"T_ms": T, "V": vV, "main": vm, "main_gain": g, "main_gain_mean": mean(g),
                     "akroatis_d_mean": mean(dT),
                     "fraction_of_main_gain": None if mean(g) in (None, 0) or mean(dT) is None else mean(dT) / mean(g),
                     "akroatis_t0_minus_V": None if None in v0 + vV else mean([x - y for x, y in zip(v0, vV)])})
    res["main_gain_fraction"] = frac
    bycls = {}              # descriptive: d(T) per class of the next unit / of the unit before the silence
    for arm in AKRO_ARMS:
        rows = []
        for T in LISTEN_TS[1:]:
            per = [(akro_by_class(tag("akroatis", arm, s), corpus, 0, T),
                    akro_by_class(tag("akroatis", arm, s), corpus, T, T)) for s in a.seeds]
            row = {"T_ms": T}
            if all(x and y for x, y in per):
                for side in ("next", "prev"):
                    row[side] = {k: {"n": per[0][1][side][k]["n"],
                                     "d_mean": float(np.mean([x[side][k]["phone"] - y[side][k]["phone"] for x, y in per]))}
                                 for k in per[0][1][side]}
            else:
                row["status"] = "missing"
            rows.append(row)
        bycls[arm] = rows
    res["curve_d_T_by_class"] = bycls
    hz = {}
    for fam in ("V", "akroatis"):
        per = {}
        for s in a.seeds:
            f = out / f"hazard_{eval_tag(tag(fam, 'real', s), corpus, None)}__hazard.json"
            per[s] = json.loads(f.read_text()) if f.exists() else None
        ok = [x for x in per.values() if x]
        hz[fam] = {"seeds_present": [s for s, x in per.items() if x],
                   **({"t_s": ok[0]["t_s"], "empirical_hazard": ok[0]["empirical_hazard"],
                       **{k: np.mean([x[k] for x in ok], 0).tolist() for k in ("mean_hazard", "pooled_hazard", "mean_survival")}}
                      if ok else {})}
    res["hazard_real_base0"] = hz
    res["same_base"] = gate_step0(out, listeners=True)
    (out / f"decision_akroatis{a.suffix}.json").write_text(json.dumps(
        {"ha1": AKRO_HA1, "listen_ts_ms": LISTEN_TS, "arms": AKRO_ARMS, "prereg_commit": a.prereg_commit,
         "corpus_suffix": a.suffix, "base": 0, "seeds": a.seeds, "results": res}, ensure_ascii=False, indent=1))
    r = res["HA1_listen_200_vs_25_on_S200"]
    print("HA1 " + (f"d {r['d_mean']:+.4f}  2σ {2 * r['sigma']:.4f}  {'περνά' if r['passes'] else '—'}"
                    if "d_mean" in r else "missing"))
    for arm, rows in curves.items():
        print(arm, " ".join(f"{r['T_ms']}:{'-' if r['d_mean'] is None else format(r['d_mean'], '+.4f')}" for r in rows))


# ---------------------------------------------------------------- main

def cmd_fake(a):
    root = Path(a.root or (CACHE / "fake"))
    fake_corpus(root / a.name, a.docs, a.real, a.seed, a.max_len)
    print(json.dumps(corpus_info(open_corpus(a.name, root=root))))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--date", default=time.strftime("%Y-%m-%d"))
        q.add_argument("--root", default=None, help="corpus root (default CACHE/corpus)")
        q.add_argument("--micro", type=int, default=32, help="rows per micro-batch (64 / micro accumulation steps)")
        q.add_argument("--prereg-commit", default="")
    for name in ("phase1", "phase2"):
        q = sub.add_parser(name)
        common(q)
        q.add_argument("--family", choices=FAMILIES, required=True)
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--corpus", default="tinystories_train" if name == "phase1" else "train")
        q.add_argument("--epochs", type=int, default=1)
        q.add_argument("--max-steps", type=int, default=0)
        q.add_argument("--warmup", type=int, default=WARMUP)
        q.add_argument("--compile", type=int, default=0, choices=sorted(COMPILE_MODES), help=str(COMPILE_MODES))
        q.add_argument("--valid", default=None)
        q.add_argument("--valid-variant", default=None)
        q.add_argument("--valid-docs", type=int, default=2000)
        q.add_argument("--smoke", action="store_true")
        q.add_argument("--tiny", action="store_true")
        if name == "phase2":
            q.add_argument("--arm", choices=ARMS, required=True)
            q.add_argument("--base-seed", type=int, default=0)
            q.add_argument("--base-ckpt", default=None)
            q.add_argument("--replay-corpus", default="tinystories_train")
            q.add_argument("--passes", type=int, default=3)
    q = sub.add_parser("probe")
    common(q)
    q.add_argument("--family", choices=FAMILIES, default="main")
    q.add_argument("--corpus", default=None, help="corpus name (default: a fake synthetic corpus)")
    q.add_argument("--scratch", default=None)
    q.add_argument("--steps", type=int, default=200)
    q.add_argument("--warmup", type=int, default=WARMUP)
    q.add_argument("--compile-modes", default="0,1,2", help=str(COMPILE_MODES))
    q.add_argument("--peak", type=float, default=88e12)
    q.add_argument("--tiny", action="store_true")
    q = sub.add_parser("eval")
    common(q)
    q.add_argument("--ckpt", required=True)
    q.add_argument("--corpus", required=True)
    q.add_argument("--variant", default=None)
    q.add_argument("--override", default="")
    q.add_argument("--max-docs", type=int, default=0)
    q.add_argument("--eager", action="store_true")
    q.add_argument("--reveal", default="none", choices=("none", "gamma", "gamma_delta"),
                   help="vcurr only: none for H4; the others are descriptive")
    q.add_argument("--listen-t", type=int, default=None, metavar="MS",
                   help="akroatis: fed elapsed silence T (floored to the grid) where γ_{i+1} >= T (default 0)")
    q.add_argument("--subset-t", type=int, default=None, metavar="MS",
                   help="subset S_T = {i: γ_{i+1} >= T} (default --listen-t; any family, t = 0 unless akroatis)")
    q.add_argument("--hazard", action="store_true", help="also the mean hazard curve of the γ head (t = 0), JSON")
    q.add_argument("--device", default="cuda")
    q = sub.add_parser("compare")
    q.add_argument("--date", required=True)
    q.add_argument("--suffix", default="", help="eval corpus suffix (e.g. _lim4 for development corpora)")
    q.add_argument("--bases", type=int, nargs="+", default=list(BASES))
    q.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    q.add_argument("--prereg-commit", default="")
    q = sub.add_parser("compare-akroatis")
    q.add_argument("--date", required=True)
    q.add_argument("--suffix", default="")
    q.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    q.add_argument("--prereg-commit", default="")
    q = sub.add_parser("fake")
    q.add_argument("--root", default=None)
    q.add_argument("--name", required=True)
    q.add_argument("--docs", type=int, default=200)
    q.add_argument("--real", type=int, default=0)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--max-len", type=int, default=1022)
    a = p.parse_args()
    {"phase1": cmd_phase1, "phase2": cmd_phase2, "probe": cmd_probe, "eval": cmd_eval,
     "compare": cmd_compare, "compare-akroatis": cmd_compare_akroatis, "fake": cmd_fake}[a.cmd](a)


if __name__ == "__main__":
    main()
