# SPDX-License-Identifier: MIT
"""Υ5Τ: event time that the model decides.

In every layer l the model reads its own residual stream h^l and decides, per
unit, three things about the event the unit belongs to:

  tau^l   WHEN it happened in the story (not monotone: flashbacks may go back)
  delta^l HOW LONG it lasted
  gamma^l the story-time analogue of silence: tau^l_i - tau^l_{i-1}

tau^l rotates one plane of every attention head of layer l (RoPE on
tau_i - tau_j, Rubato-Split style: the plane is borrowed, no new attention
parameters). delta^l and gamma^l enter the residual stream before the block
through zero-initialised projections of sinusoidal features (the per-layer
injection of Υ6Φ). Nothing tells the model what tau, delta or gamma mean;
the only loss is next-unit prediction.

Step 0 equals the base exactly: every read-out (w) and every projection (P)
starts at zero, so the rotation is the identity and nothing is added.

Arms (all fine-tune every parameter of TinyStories-3M on the same data):
  A0  no time read-out (the plain fine-tune)
  A1  the mechanism above
  A2  control: tau, delta read along FIXED random directions of the
      stop-gradient stream, with learnable scale (alpha, zero at start)
  A4  control: monotone clock, tau_i = alpha * sum_{j<=i} sigmoid(g . LN h_j)
      (a forward-only reading clock, CoPE-like); delta as in A1

Subcommands: data, gate, pilot, train, eval, compare.
Pre-registration: runs/<date>/y5t/prereg.md. Design: docs/design/y5t-2026-12-02.md.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import chrono_stories as cs
import stage0
import stage1

HERE = Path(__file__).resolve().parent
STAGE = "y5t"
CACHE = Path(os.environ.get("KAIROS_CACHE_Y5T", Path.home() / ".cache" / "kairos" / "y5t"))
ARMS = ("A0", "A1", "A2", "A4")
SEEDS = {"A0": (0, 1, 2), "A1": (0, 1, 2, 3, 4), "A2": (0, 1, 2, 3, 4), "A4": (0, 1, 2)}
N_TS = 120_000            # TinyStories stories per seed (from the stage1 pool of 250k)
N_SYN = 20_000            # synthetic chronology stories per seed
N_DEV, N_TEST = 1_500, 4_000
N_FREQ = 16               # sinusoids for delta and gamma
P_LO, P_HI = 0.5, 512.0
LN_EPS = 1e-5


# ---------------------------------------------------------------- model

def pe_features(x):
    """[sin(nu x), cos(nu x), 1] with log-spaced periods; x (..., ) -> (..., 2F+1)."""
    periods = P_LO * (P_HI / P_LO) ** (torch.arange(N_FREQ, device=x.device, dtype=torch.float32) / (N_FREQ - 1))
    ang = x.float()[..., None] * (2 * math.pi / periods)
    return torch.cat([ang.sin(), ang.cos(), torch.ones_like(ang[..., :1])], -1)


class LayerTime(nn.Module):
    """The time read-out and injection of one layer."""

    def __init__(self, d, arm, gen):
        super().__init__()
        self.arm = arm
        nf = 2 * N_FREQ + 1
        self.p_delta = nn.Linear(nf, d, bias=False)
        self.p_gamma = nn.Linear(nf, d, bias=False)
        nn.init.zeros_(self.p_delta.weight)
        nn.init.zeros_(self.p_gamma.weight)
        # delta's read-out starts small but NOT zero: with both the read-out and
        # p_delta at zero, every gradient reaching delta is exactly zero (a saddle).
        # Step 0 is still the base model, because p_delta is zero.
        w_delta0 = 0.01 * torch.randn(d, generator=gen)
        if arm == "A1":
            self.w_tau = nn.Parameter(torch.zeros(d))
            self.w_delta = nn.Parameter(w_delta0)
        elif arm == "A2":
            r = torch.randn(2, d, generator=gen)
            self.register_buffer("r", r / r.norm(dim=1, keepdim=True))
            self.alpha = nn.Parameter(torch.tensor([0.0, float(w_delta0.norm())]))
        elif arm == "A4":
            self.g = nn.Parameter(torch.zeros(d))
            self.alpha = nn.Parameter(torch.zeros(()))
            self.w_delta = nn.Parameter(w_delta0)
        else:
            raise ValueError(arm)

    def read(self, h, mask):
        """tau, delta: (B, T) from the stream h (B, T, d)."""
        u = F.layer_norm(h, h.shape[-1:], eps=LN_EPS)
        if self.arm == "A1":
            return u @ self.w_tau, u @ self.w_delta
        if self.arm == "A2":
            ud = F.layer_norm(h.detach(), h.shape[-1:], eps=LN_EPS)
            return self.alpha[0] * (ud @ self.r[0]), self.alpha[1] * (ud @ self.r[1])
        step = torch.sigmoid(u @ self.g) * mask
        return self.alpha * step.cumsum(1), u @ self.w_delta

    def inject(self, h, delta, gamma):
        return h + self.p_delta(pe_features(delta)) + self.p_gamma(pe_features(gamma))


class TimeModel(nn.Module):
    """GPT-Neo run block by block (eager attention, as the HF eager path), with
    the time read-out of every layer. arm A0 is the unchanged loop."""

    def __init__(self, base, arm, seed=0):
        super().__init__()
        self.base = base
        self.arm = arm
        cfg = base.config
        self.d = cfg.hidden_size
        self.n_head = cfg.num_heads
        self.head_dim = self.d // self.n_head
        assert self.head_dim % 2 == 0 and self.head_dim >= 4
        # per-head angular speeds: some heads never wrap, whatever scale tau settles on
        self.register_buffer("omega", 2.0 ** (-torch.arange(self.n_head, dtype=torch.float32) / 2))
        gen = torch.Generator().manual_seed(10_000 + seed)
        self.time = nn.ModuleList([LayerTime(self.d, arm, gen) for _ in base.transformer.h]) if arm != "A0" else None
        self.head = nn.Identity()
        self.tau_hook = None      # eval-time intervention: f(layer, tau) -> tau
        self.record = False       # keep per-layer tau, delta in self.trace

    def _attn(self, blk, x, tau):
        att = blk.attn.attention
        B, T, _ = x.shape
        H, Dh = self.n_head, self.head_dim

        def split(t):
            return t.view(B, T, H, Dh).permute(0, 2, 1, 3)

        q, k, v = split(att.q_proj(x)), split(att.k_proj(x)), split(att.v_proj(x))
        if tau is not None:
            th = self.omega[None, :, None] * tau[:, None, :]          # (B, H, T)
            c, s = th.cos()[..., None], th.sin()[..., None]

            def rot(t):
                a, b = t[..., -2:-1], t[..., -1:]
                return torch.cat([t[..., :-2], a * c - b * s, a * s + b * c], -1)
            q, k = rot(q), rot(k)
        q, k = q.float(), k.float()
        w = q @ k.transpose(-1, -2)
        causal = att.bias[:, :, :T, :T]
        w = torch.where(causal, w, torch.tensor(torch.finfo(w.dtype).min, dtype=w.dtype, device=w.device))
        w = att.attn_dropout(F.softmax(w, -1).to(v.dtype))
        o = (w @ v).permute(0, 2, 1, 3).reshape(B, T, self.d)
        return att.resid_dropout(att.out_proj(o))

    def hidden(self, ids, mask, x=None):
        tr = self.base.transformer
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device)[None]
        h = tr.drop(tr.wte(ids) + tr.wpe(pos))
        m = mask.to(h.dtype)
        self.trace = [] if self.record else None
        for l, blk in enumerate(tr.h):
            tau = None
            if self.time is not None:
                tau, delta = self.time[l].read(h, m)
                if self.tau_hook is not None:
                    tau = self.tau_hook(l, tau)
                gamma = torch.cat([torch.zeros_like(tau[:, :1]), tau[:, 1:] - tau[:, :-1]], 1)
                if self.record:
                    self.trace.append((tau.detach(), delta.detach()))
                h = self.time[l].inject(h, delta, gamma)
            if self.record and self.time is None:
                self.trace.append(h.detach())
            h = h + self._attn(blk, blk.ln_1(h), tau)
            h = h + blk.mlp(blk.ln_2(h))
        return tr.ln_f(h)

    def lm_logits(self, h):
        return self.base.lm_head(h)


def base_model():
    m = stage1.base_model()
    m.config._attn_implementation = "eager"
    m.config.use_cache = False
    from transformers.models.gpt_neo.modeling_gpt_neo import GPTNeoSelfAttention
    for blk in m.transformer.h:
        assert type(blk.attn.attention) is GPTNeoSelfAttention, type(blk.attn.attention)
    return m


def build(arm, seed=0):
    return TimeModel(base_model(), arm, seed)


# ---------------------------------------------------------------- data

def flat(rows):
    """List of id lists -> {"ids", "u_off"} as in stage1 (prefix not included)."""
    lens = torch.tensor([len(r) for r in rows], dtype=torch.int64)
    off = torch.zeros(len(rows) + 1, dtype=torch.int64)
    off[1:] = lens.cumsum(0)
    return {"ids": torch.tensor([t for r in rows for t in r], dtype=torch.int32), "u_off": off}


def cmd_data(a):
    """Synthetic stories (train per seed, dev, test in both lexicons, matched sets),
    TinyStories subsets per seed, and the checks of the generator."""
    tok = stage1.tokenizer()
    CACHE.mkdir(parents=True, exist_ok=True)
    out = out_dir(a.date)
    man = {"generator": "chrono_stories.py", "n_ts": N_TS, "n_syn": N_SYN, "n_dev": N_DEV, "n_test": N_TEST}
    dev = cs.generate("dev", N_DEV, 0)
    test = {lex: cs.generate("test", N_TEST, 0, lexicon=lex) for lex in ("train", "heldout")}
    for s in (dev, test["train"], test["heldout"]):
        cs.checker(s)
    cs.write_jsonl(CACHE / "dev.jsonl", dev)
    for lex, s in test.items():
        cs.write_jsonl(CACHE / f"test_{lex}.jsonl", s)
    pool = stage1.load("train")
    n_pool = len(pool["u_off"]) - 1
    seeds = sorted({s for v in SEEDS.values() for s in v})
    syn_counts = {}
    for seed in seeds:
        syn = cs.generate("train", N_SYN, seed)
        cs.checker(syn)
        hits = cs.contamination_check(test["train"] + test["heldout"] + dev, [x["text"] for x in syn])
        assert hits == 0, f"contamination: {hits}"
        rows = [tok(x["text"])["input_ids"] for x in syn]
        g = torch.Generator().manual_seed(500 + seed)
        pick = torch.randperm(n_pool, generator=g)[:N_TS].sort().values
        ts = [pool["ids"][int(pool["u_off"][i]):int(pool["u_off"][i + 1])].tolist() for i in pick]
        d = flat(ts + rows)
        d["is_syn"] = torch.tensor([0] * len(ts) + [1] * len(rows), dtype=torch.bool)
        torch.save(d, CACHE / f"train_s{seed}.pt")
        syn_counts[seed] = {"ts_tokens": int(sum(len(r) for r in ts)), "syn_tokens": int(sum(len(r) for r in rows))}
        print(f"seed {seed}: {syn_counts[seed]}", flush=True)
    man["tokens"] = syn_counts
    (out / "data_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


def load(name):
    return torch.load(CACHE / f"{name}.pt", weights_only=False)


def out_dir(date, sub=""):
    d = HERE / "runs" / date / STAGE / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


def make_batch(d, idx, pre, device):
    """Right-padded batch of texts; targets after the prefix."""
    keep = stage1.CONTEXT - len(pre)
    rows = [pre + d["ids"][int(d["u_off"][i]):int(d["u_off"][i + 1])][:keep].tolist() for i in idx]
    W = max(map(len, rows))
    ids = torch.full((len(rows), W), pre[0], dtype=torch.long)
    mask = torch.zeros((len(rows), W), dtype=torch.long)
    for r, row in enumerate(rows):
        ids[r, :len(row)] = torch.tensor(row)
        mask[r, :len(row)] = 1
    score = mask.clone()
    score[:, :len(pre)] = 0
    tgt = torch.zeros_like(mask)
    tgt[:, :-1] = score[:, 1:]
    return {"ids": ids.to(device), "mask": mask.to(device), "tgt_mask": tgt.to(device)}


def lm_nats(model, b):
    h = model.hidden(b["ids"], b["mask"])
    sel = b["tgt_mask"].bool()
    logits = model.lm_logits(h[sel])
    return F.cross_entropy(logits.float(), b["ids"][:, 1:][sel[:, :-1]], reduction="none")


def batches(d, seed):
    n = len(d["u_off"]) - 1
    g = torch.Generator().manual_seed(1000 * seed)
    order = torch.randperm(n, generator=g).tolist()
    bs = []
    for c in range(0, n, stage1.POOL_CHUNK):
        bs += stage1.token_batches(d, order[c:c + stage1.POOL_CHUNK], stage1.TOKEN_BUDGET)
    random.Random(1000 * seed).shuffle(bs)
    return bs


@torch.no_grad()
def valid_nats(model, d, pre, device, n=None):
    model.eval()
    idx = list(range(len(d["u_off"]) - 1))[:n]
    tot, cnt = 0.0, 0
    for bi in stage1.token_batches(d, idx, stage1.EVAL_BUDGET):
        x = lm_nats(model, make_batch(d, bi, pre, device))
        tot += float(x.double().sum())
        cnt += x.numel()
    return tot / cnt, cnt


# ---------------------------------------------------------------- train

def cmd_train(a):
    torch.manual_seed(a.seed)
    device = "cuda"
    tok = stage1.tokenizer()
    pre = stage0.prefix(tok)
    model = build(a.arm, a.seed).to(device)
    dt = load(f"train_s{a.seed}")
    dv = stage1.load("valid")
    tag = f"{a.arm}_seed{a.seed}"
    t0 = time.time()
    v0 = valid_nats(model, dv, pre, device, n=2000)
    bs = batches(dt, a.seed)
    steps = len(bs)                  # the schedule always spans the full run
    if a.max_steps:
        bs = bs[:a.max_steps]
    lr_time = stage1.LR * (a.time_lr_mult or 1.0)
    time_params = [p for n, p in model.named_parameters() if n.startswith("time.") and not n.split(".")[-2].startswith("p_")]
    tp_ids = {id(p) for p in time_params}
    groups = [{"params": [p for p in model.parameters() if id(p) not in tp_ids], "lr": stage1.LR}]
    if time_params:
        groups.append({"params": time_params, "lr": lr_time})
    opt = torch.optim.AdamW(groups, betas=stage1.BETAS, eps=1e-8, weight_decay=0.0)
    Wm = stage1.WARMUP
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / Wm if s < Wm else 0.5 * (1 + math.cos(math.pi * (s - Wm) / max(1, steps - Wm))))
    curve = []
    torch.cuda.reset_peak_memory_stats()
    model.train()
    t_train = time.time()
    for step, bi in enumerate(bs, 1):
        b = make_batch(dt, bi, pre, device)
        loss = lm_nats(model, b).mean()
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), stage1.CLIP)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == len(bs):
            row = {"step": step, "loss": float(loss.detach()), "seconds": round(time.time() - t_train, 1)}
            row.update(time_diagnostics(model, dt, pre, device))
            model.train()
            curve.append(row)
            print(json.dumps(row), flush=True)
    train_s = time.time() - t_train
    peak = torch.cuda.max_memory_reserved() / 2 ** 30
    if a.pilot:
        pj = {"pilot": tag, "steps_run": len(bs), "schedule_steps": steps,
              "ms_per_step": round(1000 * train_s / len(bs), 1), "peak_gib": round(peak, 2), "curve": curve}
        (out_dir(a.date) / f"pilot_{tag}.json").write_text(json.dumps(pj, indent=1), encoding="utf-8")
        print(json.dumps({k: pj[k] for k in ("steps_run", "schedule_steps", "ms_per_step", "peak_gib")} | {"last": curve[-1]}))
        return
    v1 = valid_nats(model, dv, pre, device)
    (CACHE / "runs").mkdir(parents=True, exist_ok=True)
    ck = CACHE / "runs" / f"ckpt_{tag}.pt"
    torch.save(model.state_dict(), ck)
    out = out_dir(a.date)
    stage0.write_csv(out / f"curve_{tag}.csv", [{"arm": a.arm, "seed": a.seed, **c} for c in curve])
    rec = {"id": f"{a.date}/{STAGE}/{tag}", "arm": a.arm, "seed": a.seed, "prereg_commit": a.prereg_commit,
           "steps": steps, "time_lr_mult": a.time_lr_mult or 1.0,
           "parameters": sum(p.numel() for p in model.parameters()),
           "valid_nats_step0_first2000": v0[0], "valid_nats_final": v1[0], "valid_units": v1[1],
           "checkpoint": {"path": str(ck), "sha256": stage0.sha256(ck)},
           "train_seconds": round(train_s, 1), "peak_reserved_gib": round(peak, 2),
           "environment": stage0.environment(device), "wall_seconds": round(time.time() - t0, 1)}
    (out / f"record_{tag}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("valid_nats_step0_first2000", "valid_nats_final", "steps")}))


@torch.no_grad()
def time_diagnostics(model, d, pre, device, n=64):
    """Within-story spread of tau (rad at the fastest head) and |Spearman(tau, index)| per layer, on synthetic stories."""
    if model.time is None:
        return {}
    model.eval()
    syn = d["is_syn"].nonzero()[:, 0][:n].tolist()
    b = make_batch(d, syn, pre, device)
    model.record = True
    model.hidden(b["ids"], b["mask"])
    model.record = False
    out = {}
    for l, (tau, delta) in enumerate(model.trace):
        sds, rhos = [], []
        for r in range(len(syn)):
            t = tau[r, :int(b["mask"][r].sum())].float()
            sds.append(float(t.std()))
            rhos.append(abs(spearman(t.cpu(), torch.arange(len(t), dtype=torch.float32))))
        out[f"L{l}_sd_rad"] = round(statistics.median(sds) * float(model.omega[0]), 5)
        out[f"L{l}_rho_idx"] = round(statistics.fmean(rhos), 3)
    return out


def avg_ranks(x):
    x = x.double().flatten()
    order = x.argsort()
    r = torch.empty_like(x)
    xs = x[order]
    i, n = 0, len(xs)
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    """Spearman with average ranks for ties; 0 if either side is constant."""
    ra = avg_ranks(torch.as_tensor(a))
    rb = avg_ranks(torch.as_tensor(b))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = float((ra.norm() * rb.norm()))
    return float((ra * rb).sum()) / den if den > 0 else 0.0


# ---------------------------------------------------------------- eval

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def span_tokens(offsets, span, shift):
    a, b = span
    return [i + shift for i, (x, y) in enumerate(offsets) if y > a and x < b and y > x]


def kendall_pairs(vals, pairs):
    """Mean over determinable pairs of sign agreement in [-1, 1]; pairs = (i, j, sign)."""
    s = [(1.0 if (vals[j] - vals[i]) * sg > 0 else -1.0 if (vals[j] - vals[i]) * sg < 0 else 0.0) for i, j, sg in pairs]
    return sum(s) / len(s) if s else float("nan")


@torch.no_grad()
def story_trace(model, stories, tok, pre, device, field="story_text", batch=64):
    """Per story and layer: clause-pooled tau and delta (primary pooling: object-phrase
    tokens), plus the pooled hidden states for A0 (for the PC baseline)."""
    model.eval()
    model.record = True
    res = []
    for c in range(0, len(stories), batch):
        chunk = stories[c:c + batch]
        enc = [tok(s[field], return_offsets_mapping=True) for s in chunk]
        rows = [pre + e["input_ids"] for e in enc]
        W = max(map(len, rows))
        ids = torch.full((len(rows), W), pre[0], dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, row in enumerate(rows):
            ids[r, :len(row)] = torch.tensor(row)
            mask[r, :len(row)] = 1
        model.hidden(ids.to(device), mask.to(device))
        for r, (s, e) in enumerate(zip(chunk, enc)):
            spans = [span_tokens(e["offset_mapping"], ev["spans"]["object"], len(pre)) for ev in s["events"]]
            dspans = [span_tokens(e["offset_mapping"], ev["spans"]["duration"], len(pre)) for ev in s["events"]]
            assert all(spans) and all(dspans), "an object or duration phrase has no token"
            per_layer = []
            for l, t in enumerate(model.trace):
                if isinstance(t, tuple):
                    tau, delta = t
                    per_layer.append({"tau": [float(tau[r, sp].mean()) for sp in spans],
                                      "delta": [float(delta[r, sp].mean()) for sp in dspans]})
                else:
                    per_layer.append({"h": torch.stack([t[r, sp].mean(0) for sp in spans]).cpu()})
            res.append(per_layer)
    model.record = False
    return res


TRAIN_CUE_WORDS = {"before", "after", "earlier", "later", "next", "then", "first"}


def clean_heldout(s):
    """A held-out story none of whose words is a training cue word (the F3 subset)."""
    return not (set(w.strip(".,").lower() for w in s["story_text"].split()) & TRAIN_CUE_WORDS)


def nonadjacent(pairs):
    return [p for p in pairs if abs(p[1] - p[0]) > 1]


def marker_tau(s, cumulative=False):
    """Baselines from the connective alone: the sign of the clause's relation to the
    clause narrated before it (0 for the first), or its running sum."""
    sig = [0.0] * len(s["events"])
    for a_, b_, _kind, v in s["relations"]:
        v = v[0] if isinstance(v, list) else v      # "a few days earlier": a range of days, one sign
        sig[b_] = float((v > 0) - (v < 0))
    if cumulative:
        out, t = [], 0.0
        for x in sig:
            t += x
            out.append(t)
        return out
    return sig


def clause_metrics(stories, vals_fn):
    """M1 (pairwise chronology agreement, all and non-adjacent pairs), duration Spearman, gap Spearman."""
    m1 = [kendall_pairs(vals_fn(i, "tau"), s["gold_pairs"]) for i, s in enumerate(stories)]
    m1 = [x for x in m1 if x == x]
    m1n = [kendall_pairs(vals_fn(i, "tau"), nonadjacent(s["gold_pairs"])) for i, s in enumerate(stories)]
    m1n = [x for x in m1n if x == x]
    dl, dg = [], []
    gap_x, gap_y = [], []
    for i, s in enumerate(stories):
        dv = vals_fn(i, "delta")
        if dv is not None:
            dl += dv
            dg += [ev["log_dur"] for ev in s["events"]]
        tv = vals_fn(i, "tau")
        for a_, b_, days in s.get("gold_gaps", []) or []:
            if days is None:
                continue
            gap_x.append(tv[b_] - tv[a_])
            gap_y.append(days)
    T = torch.tensor
    return {"M1": statistics.fmean(m1) if m1 else float("nan"),
            "M1_nonadj": statistics.fmean(m1n) if m1n else float("nan"),
            "dur_rho": spearman(T(dl), T(dg)) if dl else float("nan"),
            "gap_rho": spearman(T(gap_x), T(gap_y)) if gap_x else float("nan")}


def clause_shuffle_hook(s, tok, pre, device):
    """Design intervention: within the story span only, clause k's tau becomes
    tau - mean_k + mean_pi(k), with one fixed permutation pi per story (seeded by its
    id), shared by every layer and every candidate. Tokens outside clauses (the
    question and the candidates) keep their tau, so no later tau reaches a scored position."""
    enc = tok(s["story_text"], return_offsets_mapping=True)
    cl = [torch.tensor(span_tokens(enc["offset_mapping"], ev["spans"]["clause"], len(pre)), device=device)
          for ev in s["events"]]
    rng = random.Random(f"y5t:shuffle:{s['id']}")
    k = len(cl)
    perm = list(range(k))
    while perm == list(range(k)):
        rng.shuffle(perm)

    def hook(l, tau):
        means = [tau[:, c].mean(1, keepdim=True) for c in cl]
        out = tau.clone()
        for i, c in enumerate(cl):
            out[:, c] = tau[:, c] - means[i] + means[perm[i]]
        return out
    return hook


@torch.no_grad()
def qa_accuracy(model, stories, tok, pre, device, kind="yesno", shuffle=False):
    model.eval()
    hits, n = 0, 0
    for s in stories:
        if shuffle:
            model.tau_hook = clause_shuffle_hook(s, tok, pre, device)
        for q in s["qa"]:
            if q["kind"] not in ({"first", "last"} if kind == "firstlast" else {kind}):
                continue
            assert q["prompt"].startswith(s["story_text"])
            scores = []
            for cand in q["candidates"]:
                p_ids = tok(q["prompt"])["input_ids"]
                c_ids = tok(cand)["input_ids"]
                ids = torch.tensor([pre + p_ids + c_ids], device=device)
                lp = F.log_softmax(model.lm_logits(model.hidden(ids, torch.ones_like(ids))).float(), -1)
                L = len(pre) + len(p_ids)
                tgt = ids[0, L:]
                scores.append(float(lp[0, L - 1:L - 1 + len(c_ids)].gather(-1, tgt[:, None]).sum()) / len(c_ids))
            hits += int(max(range(len(scores)), key=scores.__getitem__) == q["answer"])
            n += 1
    if shuffle:
        model.tau_hook = None
    return hits / n if n else float("nan")


def cmd_eval(a):
    """Per-layer clause metrics on dev and test, QA, interventions; for one checkpoint."""
    device = "cuda"
    tok = stage1.tokenizer()
    pre = stage0.prefix(tok)
    model = build(a.arm, a.seed).to(device)
    ck = CACHE / "runs" / f"ckpt_{a.arm}_seed{a.seed}.pt"
    model.load_state_dict(torch.load(ck, map_location=device))
    sets = {"dev": read_jsonl(CACHE / "dev.jsonl"),
            "test": read_jsonl(CACHE / "test_train.jsonl"),
            "test_heldout": read_jsonl(CACHE / "test_heldout.jsonl")}
    primary = {"F-adv", "F-sub", "F-chain"}
    res = {"arm": a.arm, "seed": a.seed, "layers": {}}
    traces = {k: story_trace(model, v, tok, pre, device) for k, v in sets.items()}
    if a.arm != "A0":
        L = len(traces["dev"][0])
        for l in range(L):
            res["layers"][l] = {}
            for k, v in sets.items():
                for fam in ("primary", "clean", "F-chain", "F-tense", "D", "L"):
                    if fam == "clean" and k != "test_heldout":
                        continue
                    sel = [i for i, s in enumerate(v) if (s["family"] in primary if fam == "primary"
                                                          else (s["family"] in primary and clean_heldout(s)) if fam == "clean"
                                                          else s["family"] == fam)]
                    if not sel:
                        continue
                    sub = [v[i] for i in sel]
                    m = clause_metrics(sub, lambda j, key, l=l, k=k, sel=sel: traces[k][sel[j]][l][key])
                    res["layers"][l][f"{k}:{fam}"] = m
        # layer and sign chosen on dev (primary pool), applied to test
        dev_m1 = {l: res["layers"][l]["dev:primary"]["M1"] for l in res["layers"]}
        best = max(dev_m1, key=lambda l: abs(dev_m1[l]))
        sign = 1.0 if dev_m1[best] >= 0 else -1.0
        res["chosen"] = {"layer": best, "sign": sign,
                         "M1": sign * res["layers"][best]["test:primary"]["M1"],
                         "M1_nonadj": sign * res["layers"][best]["test:primary"]["M1_nonadj"],
                         "M1_held": sign * res["layers"][best]["test_heldout:clean"]["M1"],
                         "M1_held_all": sign * res["layers"][best]["test_heldout:primary"]["M1"],
                         "M1_chain": sign * res["layers"][best].get("test:F-chain", {}).get("M1", float("nan"))}
        dev_dur = {l: res["layers"][l]["dev:primary"]["dur_rho"] for l in res["layers"]}
        bd = max(dev_dur, key=lambda l: abs(dev_dur[l]))
        sd = 1.0 if dev_dur[bd] >= 0 else -1.0
        res["chosen"]["dur_layer"] = bd
        res["chosen"]["dur_rho"] = sd * res["layers"][bd]["test:primary"]["dur_rho"]
        res["chosen"]["dur_rho_held"] = sd * res["layers"][bd]["test_heldout:primary"]["dur_rho"]
        res["chosen"]["gap_rho"] = sign * res["layers"][best]["test:primary"]["gap_rho"]
        tp = [i for i, s_ in enumerate(sets["test"]) if s_["family"] in primary]
        res["chosen"]["rho_narr"] = statistics.fmean(
            abs(spearman(torch.tensor(traces["test"][i][best]["tau"]),
                         torch.tensor([float(e["narr_index"]) for e in sets["test"][i]["events"]]))) for i in tp)
    # QA, and the cost of shuffling tau between clauses (every layer)
    test_p = [s for s in sets["test"] if s["family"] in primary]
    res["qa_yesno"] = qa_accuracy(model, test_p, tok, pre, device, "yesno")
    res["qa_first_last"] = qa_accuracy(model, test_p, tok, pre, device, "firstlast")
    res["qa_duration"] = qa_accuracy(model, test_p, tok, pre, device, "duration")
    if a.arm != "A0":
        res["qa_yesno_tau_shuffled"] = qa_accuracy(model, test_p, tok, pre, device, "yesno", shuffle=True)
        model.tau_hook = lambda l, tau: torch.zeros_like(tau)
        res["qa_yesno_tau_zero"] = qa_accuracy(model, test_p, tok, pre, device, "yesno")
        model.tau_hook = None
        res["shuffle_cost"] = res["qa_yesno"] - res["qa_yesno_tau_shuffled"]
    else:
        torch.save(traces, CACHE / "runs" / f"a0_traces_seed{a.seed}.pt")
    out = out_dir(a.date, "eval")
    (out / f"eval_{a.arm}_seed{a.seed}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: res.get(k) for k in ("chosen", "qa_yesno", "qa_yesno_tau_shuffled", "shuffle_cost")}, default=float))


# ---------------------------------------------------------------- compare

def house(a_vals, b_vals):
    d = [x - y for x, y in zip(a_vals, b_vals)]
    sig = max(statistics.stdev(a_vals), statistics.stdev(b_vals))
    m = statistics.fmean(d)
    return {"a": a_vals, "b": b_vals, "d": d, "d_mean": m, "sigma": sig,
            "passes": m > 0 and m > 2 * sig and all(x > 0 for x in d)}


def unpaired(a_vals, b_vals):
    """A1 (5 seeds) against an arm with fewer seeds: mean difference, same 2σ rule, no per-seed condition."""
    sig = max(statistics.stdev(a_vals), statistics.stdev(b_vals))
    m = statistics.fmean(a_vals) - statistics.fmean(b_vals)
    return {"a": a_vals, "b": b_vals, "d_mean": m, "sigma": sig, "passes": m > 0 and m > 2 * sig}


def baselines(seed):
    """Non-trained baselines on the test primary pool: narration position, and the
    best of the top-8 principal components of A0's per-layer stream (layer, PC and
    sign chosen on dev)."""
    sets = {"dev": read_jsonl(CACHE / "dev.jsonl"), "test": read_jsonl(CACHE / "test_train.jsonl"),
            "test_heldout": read_jsonl(CACHE / "test_heldout.jsonl")}
    primary = {"F-adv", "F-sub", "F-chain"}
    sel = {k: [i for i, s in enumerate(v) if s["family"] in primary] for k, v in sets.items()}
    out = {}
    for name, fn in (("position", lambda s: [float(e["narr_index"]) for e in s["events"]]),
                     ("marker_local", lambda s: marker_tau(s)),
                     ("marker_cumulative", lambda s: marker_tau(s, cumulative=True))):
        out[name] = {}
        for k in ("test", "test_heldout"):
            m = clause_metrics([sets[k][i] for i in sel[k]],
                               lambda j, key, k=k, fn=fn: fn(sets[k][sel[k][j]]) if key == "tau" else None)
            out[name][k] = m["M1"]
            out[name][k + "_nonadj"] = m["M1_nonadj"]
    tr = torch.load(CACHE / "runs" / f"a0_traces_seed{seed}.pt", weights_only=False)
    best = None
    for l in range(len(tr["dev"][0])):
        X = torch.cat([tr["dev"][i][l]["h"] for i in sel["dev"]]).double()
        mu = X.mean(0)
        _, _, V = torch.linalg.svd(X - mu, full_matrices=False)
        for pc in range(8):
            v = V[pc]

            def vals(j, key, k="dev", l=l, v=v):
                return ((tr[k][sel[k][j]][l]["h"].double() - mu) @ v).tolist() if key == "tau" else None
            m = clause_metrics([sets["dev"][i] for i in sel["dev"]], vals)["M1"]
            if best is None or abs(m) > abs(best[0]):
                best = (m, l, pc, v, mu)
    m, l, pc, v, mu = best
    sg = 1.0 if m >= 0 else -1.0
    for k in ("test", "test_heldout"):
        def vals(j, key, k=k):
            return ((tr[k][sel[k][j]][l]["h"].double() - mu) @ v).tolist() if key == "tau" else None
        out[f"pc_a0_{k}"] = sg * clause_metrics([sets[k][i] for i in sel[k]], vals)["M1"]
    out["pc_a0_choice"] = {"layer": l, "pc": pc, "dev_M1": m}
    return out


def cmd_compare(a):
    ev = out_dir(a.date, "eval")
    E = {(arm, s): json.loads((ev / f"eval_{arm}_seed{s}.json").read_text()) for arm in ARMS for s in SEEDS[arm]
         if (ev / f"eval_{arm}_seed{s}.json").exists()}
    rec = {(arm, s): json.loads((out_dir(a.date) / f"record_{arm}_seed{s}.json").read_text()) for arm, s in E}

    def col(arm, key, sub="chosen"):
        return [E[(arm, s)][sub][key] if sub else E[(arm, s)][key] for s in SEEDS[arm]]
    r = {}
    r["C1"] = house(col("A1", "M1"), col("A2", "M1"))
    r["C1_vs_A4"] = unpaired(col("A1", "M1"), col("A4", "M1"))
    r["C1_held"] = house(col("A1", "M1_held"), col("A2", "M1_held"))
    r["Cdur"] = house(col("A1", "dur_rho"), col("A2", "dur_rho"))
    r["Cdur_held"] = house(col("A1", "dur_rho_held"), col("A2", "dur_rho_held"))
    r["Cgap"] = house(col("A1", "gap_rho"), col("A2", "gap_rho"))
    r["C2"] = house(col("A1", "shuffle_cost", None), col("A2", "shuffle_cost", None))
    r["C2b_qa_vs_A0"] = unpaired(col("A1", "qa_yesno", None), col("A0", "qa_yesno", None))
    nA1 = [rec[("A1", s)]["valid_nats_final"] for s in SEEDS["A1"]]
    nA0 = [rec[("A0", s)]["valid_nats_final"] for s in SEEDS["A0"]]
    dn = statistics.fmean(nA1) - statistics.fmean(nA0)
    r["C3"] = {"delta_nats": dn, "sigma": max(statistics.stdev(nA1), statistics.stdev(nA0)),
               "passes": dn < 0.01 and dn <= 2 * max(statistics.stdev(nA1), statistics.stdev(nA0))}
    base = [baselines(sd) for sd in SEEDS["A0"]]
    r["baselines"] = base
    r["C1plus_vs_pc_a0"] = unpaired(col("A1", "M1"), [b["pc_a0_test"] for b in base])
    def beats(vals, bar):
        return {"bar": bar, "values": vals,
                "passes": all(x > bar for x in vals) and statistics.fmean(vals) - 2 * statistics.stdev(vals) > bar}
    r["vs_position"] = beats(col("A1", "M1"), base[0]["position"]["test"])
    r["C1c"] = beats(col("A1", "M1_nonadj"), base[0]["marker_local"]["test_nonadj"])
    r["vs_marker_cumulative"] = beats(col("A1", "M1"), base[0]["marker_cumulative"]["test"])
    m1 = statistics.fmean(col("A1", "M1"))
    held_sig = max(statistics.stdev(col("A1", "M1_held")), statistics.stdev(col("A2", "M1_held")))
    falsified = {
        "F1": (not r["C1"]["passes"]) or m1 <= 0.05,
        "F3": r["C1"]["passes"] and abs(statistics.fmean(col("A1", "M1_held"))) <= 2 * held_sig,
        "F4": statistics.fmean(col("A1", "shuffle_cost", None)) <= statistics.fmean(col("A2", "shuffle_cost", None)),
        "F5": abs(r["C1"]["d_mean"]) <= 2 * r["C1"]["sigma"],
        "F6": not r["C3"]["passes"],
        "F2": statistics.fmean(col("A1", "rho_narr")) > 0.9,
    }
    c1, c1c, c2, c3 = (r[k]["passes"] for k in ("C1", "C1c", "C2", "C3"))
    if c1 and c1c and c2 and c3:
        verdict = "στηρίζεται: το μοντέλο αποφασίζει χρόνο γεγονότος, με σύνθεση, και τον χρησιμοποιεί"
    elif c1 and c1c:
        verdict = "εν μέρει: χρόνος γεγονότος με σύνθεση, χωρίς επιβεβαιωμένη χρήση ή με βλάβη στο γλωσσικό μοντέλο"
    elif c1:
        verdict = "εν μέρει: το τ φέρει τοπική χρονολογική πληροφορία (επίπεδο λέξης σύνδεσης), χωρίς σύνθεση"
    else:
        verdict = "δεν στηρίζεται: το τ δεν ακολουθεί τη χρονολογία καλύτερα από τον έλεγχο"
    if r["C1"]["passes"] and falsified["F3"]:
        verdict += " (δεμένο με τις λέξεις σύνδεσης της εκπαίδευσης: F3)"
    dec = {"verdict": verdict, "tests": r, "falsified": falsified}
    (out_dir(a.date) / "decision.json").write_text(json.dumps(dec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(dec, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- gate

def cmd_gate(a):
    """Step 0: every arm equals the HF eager model; gradients reach the read-outs."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = stage1.tokenizer()
    pre = stage0.prefix(tok)
    dv = stage1.load("valid")
    ref = base_model().to(device).eval()
    for arm in ARMS:
        model = build(arm, 0).to(device).eval()
        worst = 0.0
        with torch.no_grad():
            for bi in stage1.token_batches(dv, list(range(200)), 2048):
                b = make_batch(dv, bi, pre, device)
                m = b["mask"].bool()
                x = F.log_softmax(model.lm_logits(model.hidden(b["ids"], b["mask"])[m]).float(), -1)
                y = F.log_softmax(ref(input_ids=b["ids"], attention_mask=b["mask"]).logits[m].float(), -1)
                worst = max(worst, float((x - y).abs().max()))
                del x, y
        print(f"gate {arm}: max |Δ log p| = {worst:.2e}")
        assert worst <= 1e-4, arm
        if arm != "A0":
            model.train()
            b = make_batch(dv, list(range(8)), pre, device)
            lm_nats(model, b).mean().backward()
            names = {"A1": "w_tau", "A2": "alpha", "A4": "alpha"}[arm]
            gn = sum(float(getattr(t, names).grad.norm()) for t in model.time)
            print(f"  step-0 grad |{names}| = {gn:.3e}")
            assert gn > 0, arm
            # delta: after a few steps p_delta's sin columns move and the delta read-out gets a gradient
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            for _ in range(3):
                opt.step()
                opt.zero_grad()
                lm_nats(model, b).mean().backward()
            dn = "alpha" if arm == "A2" else "w_delta"
            gd = sum(float((getattr(t, dn).grad[1] if arm == "A2" else getattr(t, dn).grad).norm()) for t in model.time)
            print(f"  delta read-out grad after 3 steps = {gd:.3e}")
            assert gd > 0, arm
    print("gate ok")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["data", "gate", "train", "eval", "compare"])
    p.add_argument("--date", required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--time-lr-mult", type=float, default=0.0)
    p.add_argument("--prereg-commit", default="")
    a = p.parse_args()
    if a.command in ("train", "eval") and not a.arm:
        p.error(f"{a.command} needs --arm")
    {"data": cmd_data, "gate": cmd_gate, "train": cmd_train, "eval": cmd_eval, "compare": cmd_compare}[a.command](a)


if __name__ == "__main__":
    main()
