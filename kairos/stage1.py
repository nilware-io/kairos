# SPDX-License-Identifier: MIT
"""Stage 1 (v0): position in real time against position by index.

prototypo.md line 61; frozen v0 threshold, «Καιρός Ο5γ.md» line 1629.
Pre-registration: runs/<date>/stage1/prereg.md (committed before any run).

Arms (the only difference is the scalar fed to the position encoding):
  time   x = 2 + C_T * (time of the unit in seconds)
  index  x = 2 + index of the unit
  wpe    the original learned position table (reference only)

Subcommands, in order:
  data       timed TinyStories (train pool, valid) and the five stories
  baselines  plain interval predictors and the floor (CPU)
  oracle     lexical oracle check (frozen base model)
  train      --arm {time,index,wpe} --seed S
  compare    gates, paired differences, decision
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import csv
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import stage0
import timing
from metrics import orthonormality
from stories import STORIES, split_words

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("KAIROS_CACHE", Path.home() / ".cache" / "kairos" / "stage1"))

TRAIN_FILE = {"file": "TinyStories-train.txt",
              "sha256": "c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f"}
TRAIN_READ_BYTES = 400_000_000   # the pool comes from the start of the file
POOL = 250_000
PER_SEED = 200_000
CONTEXT = 512
C_T = 3.125                       # position units per second (frozen)
N_FREQ, P_MIN, P_MAX = 64, 0.25, 2048.0
FIT_MIN_PERIOD = 2.0
RIDGE = 1e-2
N_BINS, BIN_LO, BIN_SPAN = 64, 0.05, 160.0   # head bins 0.05 .. 8 s, log-spaced
LAMBDA_TIME = 1.0
LR, BETAS, WARMUP, CLIP = 2e-4, (0.9, 0.95), 200, 1.0
POOL_CHUNK, TOKEN_BUDGET, EVAL_BUDGET = 2048, 8192, 16384
CURVE_EVERY, CURVE_STORIES = 500, 1000
STAGE0_NATS, STAGE0_N, STAGE0_PPL = 1.790117964892285, 4584152, 5.990159053173554
MODEL_ID = "roneneldan/TinyStories-3M"


# ---------------------------------------------------------------- utilities

def out_dir(date):
    d = HERE / "runs" / date / "stage1"
    d.mkdir(parents=True, exist_ok=True)
    return d


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(stage0.TOKENIZER[0], revision=stage0.TOKENIZER[1])


def base_model():
    from transformers import AutoModelForCausalLM
    pin = stage0.MODELS[MODEL_ID]
    stage0.fetch(MODEL_ID, "pytorch_model.bin", pin["revision"], pin["sha256"])
    return AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=pin["revision"], use_safetensors=False)


def write_csv(path, rows):
    if rows:
        stage0.write_csv(path, rows)


def bin_of(delta):
    """Head bin of an interval (tensor, seconds)."""
    k = torch.floor(N_BINS * torch.log(delta / BIN_LO) / math.log(BIN_SPAN))
    return k.clamp(0, N_BINS - 1).long()


def bin_edges(device=None):
    return BIN_LO * BIN_SPAN ** (torch.arange(N_BINS + 1, dtype=torch.float64, device=device) / N_BINS)


def decode(logits, delta=None):
    """Median of the head's distribution, and (if delta given) the PIT value
    of the true interval and its bin NLL."""
    p = torch.softmax(logits.double(), -1)
    cdf = p.cumsum(-1)
    e = bin_edges(logits.device)
    ratio = BIN_SPAN ** (1 / N_BINS)
    k = (cdf < 0.5).sum(-1).clamp(max=N_BINS - 1)
    below = torch.where(k > 0, cdf.gather(-1, (k - 1).clamp(min=0)[:, None])[:, 0], torch.zeros_like(k, dtype=p.dtype))
    pk = p.gather(-1, k[:, None])[:, 0]
    f = ((0.5 - below) / pk).clamp(0, 1)
    med = e[k] * ratio ** f
    if delta is None:
        return med
    kt = bin_of(delta)
    frac = (torch.log(delta / e[kt]) / math.log(ratio)).clamp(0, 1)
    below_t = torch.where(kt > 0, cdf.gather(-1, (kt - 1).clamp(min=0)[:, None])[:, 0], torch.zeros_like(med))
    pit = below_t + p.gather(-1, kt[:, None])[:, 0] * frac
    nll = -torch.log(p.gather(-1, kt[:, None])[:, 0].clamp_min(1e-300))
    return med, pit, nll


# ---------------------------------------------------------------- data

def read_train_pool(path, valid_texts):
    with open(path, encoding="utf-8") as f:
        head = f.read(TRAIN_READ_BYTES)
    segs = [s.strip() for s in head.split(stage0.SEPARATOR)]
    segs = segs[1:-1]           # first may start mid-story, last is cut by the read
    valid = set(valid_texts)
    bodies = [" ".join(split_words(b)[0].split()) for _, _, b in STORIES]
    pool, dup = [], 0
    for s in segs:
        if not s:
            continue
        if s in valid:
            dup += 1
            continue
        flat = " ".join(s.split())
        if any(b in flat for b in bodies):
            raise SystemExit("a test story is in the training text")
        pool.append(s)
        if len(pool) == POOL:
            break
    if len(pool) < POOL:
        raise SystemExit(f"train pool has {len(pool)} < {POOL} stories; read more bytes")
    return pool, dup


def build(texts, tok, split):
    """Timed, tokenised stories as flat tensors with offsets."""
    keep = CONTEXT - 2
    ids, tau, uflag, u_off = [], [], [], [0]
    hp, hd, hcls, hlong, hidx, hsyl, hlet, hrate, hps, h_off = [], [], [], [], [], [], [], [], [], [0]
    rates, pscales, ties = [], [], 0
    for i0 in range(0, len(texts), 2000):
        chunk = texts[i0:i0 + 2000]
        enc = tok(chunk, return_offsets_mapping=True)
        for j, text in enumerate(chunk):
            si = i0 + j
            g = timing.generate(text, f"{timing.DATA_SEED}:{split}:{si}")
            own = timing.unit_owners(text, enc["offset_mapping"][j], g["spans"])
            t = timing.unit_times(own, g["onset"])
            n = min(len(own), keep)
            ties += sum(t[i] <= t[i - 1] for i in range(1, n))
            ids.extend(enc["input_ids"][j][:n])
            tau.extend(t[:n])
            # LM slice of each unit: by the gap before its word
            for o in own[:n]:
                if o == 0:
                    uflag.append(0)
                elif g["is_long"][o - 1]:
                    uflag.append(2)
                elif g["cls"][o - 1] >= timing.SENTENCE:
                    uflag.append(1)
                else:
                    uflag.append(0)
            u_off.append(len(ids))
            last = {}
            for i, o in enumerate(own[:n]):
                last[o] = i
            for w in range(len(g["onset"]) - 1):
                # the head reads the last unit of word w; the next unit must be inside the context
                if w in last and last[w] + 1 < n:
                    hp.append(last[w])
                    hd.append(g["onset"][w + 1] - g["onset"][w])
                    hcls.append(g["cls"][w])
                    hlong.append(g["is_long"][w])
                    hidx.append(w)
                    hsyl.append(g["n_syl"][w])
                    hlet.append(g["n_let"][w])
                    hrate.append(g["rate"])
                    hps.append(g["pause_scale"])
            h_off.append(len(hp))
            rates.append(g["rate"])
            pscales.append(g["pause_scale"])
    T = torch.tensor
    return {
        "ids": T(ids, dtype=torch.int32), "tau": T(tau, dtype=torch.float64),
        "uflag": T(uflag, dtype=torch.int8), "u_off": T(u_off, dtype=torch.int64),
        "hpos": T(hp, dtype=torch.int32), "hdelta": T(hd, dtype=torch.float64),
        "hcls": T(hcls, dtype=torch.int8), "hlong": T(hlong, dtype=torch.int8),
        "hidx": T(hidx, dtype=torch.int32), "hsyl": T(hsyl, dtype=torch.int16),
        "hlet": T(hlet, dtype=torch.int16), "hrate": T(hrate, dtype=torch.float64),
        "hps": T(hps, dtype=torch.float64), "h_off": T(h_off, dtype=torch.int64),
        "rate": T(rates, dtype=torch.float64), "pscale": T(pscales, dtype=torch.float64),
        "ties": ties,
    }


def build_five(tok):
    """The five stories at two speeds: per (story, speed) a one-story set."""
    sets, rows = {}, []
    for key, _, body in STORIES:
        text, spans, flags = split_words(body)
        words = text.split()
        pause_after = [flags[i + 1] if i + 1 < len(flags) else False for i in range(len(words))]
        enc = tok(text, return_offsets_mapping=True)
        own = timing.unit_owners(text, enc["offset_mapping"], spans)
        for speed in ("slow", "fast"):
            g = timing.generate_test(words, pause_after, speed, f"{timing.DATA_SEED}:five:{key}:{speed}")
            t = timing.unit_times(own, g["onset"])
            sets[(key, speed)] = {"ids": enc["input_ids"], "tau": t, "own": own, "g": g, "words": words}
            for w, word in enumerate(words):
                rows.append({"story": key, "speed": speed, "word_index": w, "word": word,
                             "onset_s": g["onset"][w], "dur_s": g["dur"][w], "gap_s": g["gap"][w],
                             "after_pause": int(flags[w])})
    return sets, rows


def cmd_data(a):
    tok = tokenizer()
    valid_path = stage0.fetch(stage0.DATASET["repo"], stage0.DATASET["file"], stage0.DATASET["revision"],
                              stage0.DATASET["sha256"], "dataset")
    train_path = stage0.fetch(stage0.DATASET["repo"], TRAIN_FILE["file"], stage0.DATASET["revision"],
                              TRAIN_FILE["sha256"], "dataset")
    valid = [s.strip() for s in Path(valid_path).read_text(encoding="utf-8").split(stage0.SEPARATOR)]
    valid = [s for s in valid[1:] if s]
    pool, dup = read_train_pool(train_path, valid)
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.reuse and (CACHE / "train.pt").exists() and (CACHE / "valid.pt").exists():
        dv, dt = load("valid"), load("train")   # built by this same code; only the manifest is redone
    else:
        dv = build(valid, tok, "valid")
        dt = build(pool, tok, "train")
        torch.save(dv, CACHE / "valid.pt")
        torch.save(dt, CACHE / "train.pt")
    five, rows = build_five(tok)
    torch.save(five, CACHE / "five.pt")
    out = out_dir(a.date)
    write_csv(out / "stories_timed.csv", rows)

    n_units, seconds = 0, 0.0
    for i in range(0, POOL, 50):
        a_, b_ = int(dt["u_off"][i]), int(dt["u_off"][i + 1])
        if b_ - a_ > 1:
            n_units += b_ - a_ - 1
            seconds += float(dt["tau"][b_ - 1] - dt["tau"][a_])
    tokens_per_s = n_units / seconds
    cls = dt["hcls"].long()
    manifest = {
        "constants": {k: getattr(timing, k) for k in dir(timing) if k.isupper() and not k.startswith("_")},
        "stage1": {"C_T": C_T, "context": CONTEXT, "pool": POOL, "per_seed": PER_SEED,
                   "train_read_bytes": TRAIN_READ_BYTES},
        "train_file": {**TRAIN_FILE, "revision": stage0.DATASET["revision"]},
        "valid_file": stage0.DATASET,
        "train_dropped_as_in_valid": dup,
        "valid_stories": len(valid), "train_stories": len(pool),
        "units": {"valid": int(dv["u_off"][-1]), "train": int(dt["u_off"][-1])},
        "heads": {"valid": len(dv["hpos"]), "train": len(dt["hpos"])},
        "tied_unit_times": {"valid": dv["ties"], "train": dt["ties"]},
        "units_per_second_train_sample": tokens_per_s,
        "head_class_fraction_train": {timing.CLASS_NAMES[c]: float((cls == c).double().mean()) for c in range(4)},
        "long_silences_per_story_train": float(dt["hlong"].double().sum() / POOL),
        "interval_s_train": {"mean": float(dt["hdelta"].mean()), "median": float(dt["hdelta"].median()),
                             "min": float(dt["hdelta"].min()), "max": float(dt["hdelta"].max())},
        "wall_seconds": round(time.time() - t0, 1),
    }
    (out / "data_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("train_dropped_as_in_valid", "units", "heads", "tied_unit_times",
                                               "units_per_second_train_sample")}, indent=1))
    if abs(tokens_per_s / C_T - 1) > 0.03:
        raise SystemExit(f"unit rate {tokens_per_s:.3f}/s is not within 3% of C_T={C_T}: stop")


def load(name):
    return torch.load(CACHE / f"{name}.pt", weights_only=False)


# ---------------------------------------------------------------- baselines

def table_fit(syl, cls, delta):
    key = syl.clamp(max=6).long() * 4 + cls.long()
    med = torch.full((7 * 4,), float(delta.median()), dtype=torch.float64)
    for k in key.unique():
        med[k] = delta[key == k].median()
    return med


def table_pred(med, syl, cls):
    return med[syl.clamp(max=6).long() * 4 + cls.long()]


def first_stories_heads(d, n):
    return int(d["h_off"][n])


def cmd_baselines(a):
    dt, dv = load("train"), load("valid")
    nfit = first_stories_heads(dt, 20000)
    fit = {k: dt[k][:nfit] for k in ("hdelta", "hsyl", "hlet", "hcls")}
    y = dv["hdelta"]

    def feats(d):
        c = d["hcls"].long()
        return torch.stack([torch.ones_like(d["hdelta"]), d["hsyl"].double(), d["hlet"].double(),
                            (c == 1).double(), (c == 2).double(), (c == 3).double()], 1)
    X = feats(fit)
    beta = torch.linalg.lstsq(X, fit["hdelta"][:, None]).solution[:, 0]
    med = table_fit(fit["hsyl"], fit["hcls"], fit["hdelta"])
    b3 = table_pred(med, dv["hsyl"], dv["hcls"])
    # causal narrator tracker: B3 times the running median of past ratio within the story
    h = torch.empty_like(y)
    off = dv["h_off"].tolist()
    ratio = (y / b3).tolist()
    b3l = b3.tolist()
    for s in range(len(off) - 1):
        past = []
        for i in range(off[s], off[s + 1]):
            h[i] = b3l[i] * (statistics.median(past) if past else 1.0)
            past.append(ratio[i])
    L = torch.where(dv["hcls"] > 0, timing.FINAL_LENGTHEN, 1.0)
    pm = torch.tensor([0.0] + [timing.PAUSE_MEDIAN_S[c] for c in (1, 2, 3)], dtype=torch.float64)
    floor = dv["hsyl"].double() / dv["hrate"] * L + pm[dv["hcls"].long()] * dv["hps"]
    preds = {"B1_mean": torch.full_like(y, float(fit["hdelta"].mean())),
             "B1m_median": torch.full_like(y, float(fit["hdelta"].median())),
             "B2_ols": feats(dv) @ beta, "B3_table": b3, "H_tracker": h, "F_floor": floor}
    rows = []
    for name, p in preds.items():
        rows.append({"stage": 1, "control": "baseline", "model": "none", "seed": "", "metric": f"timing_mae_ms:{name}",
                     "value": float((p - y).abs().mean()) * 1000, "unit": "ms", "n": len(y)})
    mae = {r["metric"].split(":")[1]: r["value"] for r in rows}
    best = min(mae[k] for k in ("B1_mean", "B1m_median", "B2_ols", "B3_table"))
    gate = (mae["B3_table"] - mae["F_floor"]) / mae["B3_table"]
    rows.append({"stage": 1, "control": "baseline", "model": "none", "seed": "", "metric": "best_plain_ms",
                 "value": best, "unit": "ms", "n": len(y)})
    rows.append({"stage": 1, "control": "baseline", "model": "none", "seed": "", "metric": "data_gate_(B3-F)/B3",
                 "value": gate, "unit": "", "n": len(y)})
    write_csv(out_dir(a.date) / "baselines.csv", rows)
    torch.save({"beta": beta, "table": med}, CACHE / "baselines.pt")
    for r in rows:
        print(f'{r["metric"]:28} {r["value"]:.4f}')
    if gate < 0.15:
        raise SystemExit("data gate failed: (B3-F)/B3 < 0.15")


# ---------------------------------------------------------------- model

class SinPos(nn.Module):
    """PE(x) = [sin(nu x), cos(nu x), 1] W, periods log-spaced P_MIN..P_MAX."""

    def __init__(self, d):
        super().__init__()
        periods = P_MIN * (P_MAX / P_MIN) ** (torch.arange(N_FREQ, dtype=torch.float64) / (N_FREQ - 1))
        self.register_buffer("nu", 2 * math.pi / periods, persistent=False)
        self.register_buffer("periods", periods, persistent=False)
        self.proj = nn.Linear(2 * N_FREQ + 1, d, bias=False)

    def features(self, x):
        ang = x.double()[..., None] * self.nu
        return torch.cat([ang.sin(), ang.cos(), torch.ones_like(ang[..., :1])], -1).float()

    def forward(self, x):
        return self.proj(self.features(x))

    @torch.no_grad()
    def fit(self, wpe):
        """Least squares to wpe[0:CONTEXT] on periods >= FIT_MIN_PERIOD; the rest start at zero."""
        x = torch.arange(CONTEXT, dtype=torch.float64)
        Phi = self.features(x).double()
        cols = torch.cat([self.periods >= FIT_MIN_PERIOD, self.periods >= FIT_MIN_PERIOD,
                          torch.tensor([True])])
        A = Phi[:, cols]
        Y = wpe[:CONTEXT].double()
        W = torch.linalg.solve(A.T @ A + RIDGE * torch.eye(A.shape[1], dtype=torch.float64), A.T @ Y)
        full = torch.zeros(2 * N_FREQ + 1, Y.shape[1], dtype=torch.float64)
        full[cols] = W
        self.proj.weight.copy_(full.T.float())
        return float((A @ W - Y).norm() / Y.norm()), int(cols.sum())


class TablePos(nn.Module):
    def __init__(self, wpe):
        super().__init__()
        self.wpe = wpe

    def forward(self, x):
        return self.wpe(x.round().long())


class ZeroPos(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, position_ids):
        return torch.zeros(*position_ids.shape, self.d, device=position_ids.device)


class Model(nn.Module):
    """Base GPT-Neo with the position term moved outside: the transformer gets
    wte(ids) + pos(x) as input embeddings and its own wpe returns zero."""

    def __init__(self, base, arm):
        super().__init__()
        d = base.config.hidden_size
        self.arm = arm
        wpe = base.transformer.wpe
        base.transformer.wpe = ZeroPos(d)
        self.base = base
        if arm == "wpe":
            self.pos = TablePos(wpe)
            self.fit_residual, self.fit_cols = 0.0, 0
        else:
            self.pos = SinPos(d)
            self.fit_residual, self.fit_cols = self.pos.fit(wpe.weight)
        self.head = nn.Linear(d, N_BINS)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def hidden(self, ids, mask, x):
        emb = self.base.transformer.wte(ids) + self.pos(x)
        return self.base.transformer(inputs_embeds=emb, attention_mask=mask).last_hidden_state

    def lm_logits(self, h):
        return self.base.lm_head(h)


def positions(d, i, arm, npre=2):
    a, b = int(d["u_off"][i]), int(d["u_off"][i + 1])
    if arm == "time":
        return [0.0, 1.0] + (npre + C_T * d["tau"][a:b]).tolist()
    return [float(j) for j in range(npre + b - a)]


def make_batch(d, idx, arm, pre, device):
    """Right-padded batch of stories; LM targets and head targets."""
    rows = [pre + d["ids"][int(d["u_off"][i]):int(d["u_off"][i + 1])].tolist() for i in idx]
    W = max(map(len, rows))
    ids = torch.full((len(rows), W), pre[0], dtype=torch.long)
    mask = torch.zeros((len(rows), W), dtype=torch.long)
    x = torch.zeros((len(rows), W), dtype=torch.float64)
    uflag = torch.zeros((len(rows), W), dtype=torch.long)
    hb, hp, hd, hsel = [], [], [], []
    for r, (i, row) in enumerate(zip(idx, rows)):
        n = len(row)
        ids[r, :n] = torch.tensor(row)
        mask[r, :n] = 1
        x[r, :n] = torch.tensor(positions(d, i, arm), dtype=torch.float64)
        a = int(d["u_off"][i])
        uflag[r, len(pre):n] = d["uflag"][a:a + n - len(pre)].long()
        h0, h1 = int(d["h_off"][i]), int(d["h_off"][i + 1])
        hb += [r] * (h1 - h0)
        hp += (d["hpos"][h0:h1].long() + len(pre)).tolist()
        hd.append(d["hdelta"][h0:h1])
        hsel += list(range(h0, h1))
    # LM: input positions 1..n-2 predict ids 2..n-1 (prefix targets are not scored)
    score = mask.clone()
    score[:, :len(pre)] = 0
    tgt_mask = torch.zeros_like(mask)
    tgt_mask[:, :-1] = score[:, 1:]
    return {"ids": ids.to(device), "mask": mask.to(device), "x": x.to(device),
            "tgt_mask": tgt_mask.to(device), "uflag": uflag.to(device),
            "hb": torch.tensor(hb, dtype=torch.long, device=device),
            "hp": torch.tensor(hp, dtype=torch.long, device=device),
            "hd": (torch.cat(hd) if hd else torch.zeros(0, dtype=torch.float64)).to(device),
            "hsel": torch.tensor(hsel, dtype=torch.long)}


def forward(model, b):
    h = model.hidden(b["ids"], b["mask"], b["x"])
    sel = b["tgt_mask"].bool()
    logits = model.lm_logits(h[sel])
    tgt = b["ids"][:, 1:][sel[:, :-1]]
    nats = F.cross_entropy(logits.float(), tgt, reduction="none")
    tlog = model.head(h[b["hb"], b["hp"]])
    return nats, tlog, sel


def lengths(d, idx):
    return [min(int(d["u_off"][i + 1] - d["u_off"][i]), CONTEXT - 2) + 2 for i in idx]


def token_batches(d, idx, budget):
    """Longest first; a batch grows while (n+1) * longest <= budget."""
    lens = dict(zip(idx, lengths(d, idx)))
    order = sorted(idx, key=lambda i: (-lens[i], i))
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lens[cur[0]] > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def train_batches(d, seed):
    g = torch.Generator().manual_seed(seed)
    sub = torch.randperm(POOL, generator=g)[:PER_SEED].tolist()
    batches = []
    for c in range(0, len(sub), POOL_CHUNK):
        batches += token_batches(d, sub[c:c + POOL_CHUNK], TOKEN_BUDGET)
    random.Random(seed).shuffle(batches)
    return batches


@torch.no_grad()
def evaluate(model, d, arm, pre, device, stories=None, keep_heads=False):
    model.eval()
    idx = list(range(len(d["u_off"]) - 1)) if stories is None else list(range(stories))
    tot = torch.zeros(3, dtype=torch.float64)
    cnt = torch.zeros(3, dtype=torch.long)
    med, pit, nll, hsel = [], [], [], []
    for bidx in token_batches(d, idx, EVAL_BUDGET):
        b = make_batch(d, bidx, arm, pre, device)
        nats, tlog, sel = forward(model, b)
        fl = b["uflag"][:, 1:][sel[:, :-1]]
        for f in range(3):
            m = fl == f
            tot[f] += nats[m].double().sum().cpu()
            cnt[f] += int(m.sum())
        if len(b["hd"]):
            m_, p_, n_ = decode(tlog, b["hd"])
            med.append(m_.cpu()); pit.append(p_.cpu()); nll.append(n_.cpu()); hsel.append(b["hsel"])
    model.train()
    med, pit, nll, hsel = (torch.cat(v) for v in (med, pit, nll, hsel))
    order = hsel.argsort()
    med, pit, nll, hsel = med[order], pit[order], nll[order], hsel[order]
    true = d["hdelta"][hsel]
    err = (med - true).abs() * 1000
    N = int(cnt.sum())
    res = {"N": N, "nats": float(tot.sum() / N), "ppl": math.exp(float(tot.sum() / N)),
           "slices": {name: {"n": int(cnt[f]), "nats": float(tot[f] / max(int(cnt[f]), 1)),
                             "ppl": math.exp(float(tot[f] / max(int(cnt[f]), 1)))}
                      for f, name in enumerate(["rest", "after_pause", "after_long_silence"])},
           "mae_ms": float(err.mean()), "median_ae_ms": float(err.median()), "head_nll": float(nll.mean()),
           "cover50": float(((pit >= 0.25) & (pit <= 0.75)).double().mean()),
           "cover90": float(((pit >= 0.05) & (pit <= 0.95)).double().mean()), "heads": len(err)}
    cls, lng, widx = d["hcls"][hsel].long(), d["hlong"][hsel].bool(), d["hidx"][hsel].long()
    by = {}
    for c, name in enumerate(timing.CLASS_NAMES):
        m = (cls == c) & ~lng
        by[f"class:{name}"] = (float(err[m].mean()) if m.any() else None, int(m.sum()))
    by["class:long"] = (float(err[lng].mean()) if lng.any() else None, int(lng.sum()))
    for lo, hi in ((0, 4), (5, 19), (20, 49), (50, 10 ** 9)):
        m = (widx >= lo) & (widx <= hi)
        by[f"word:{lo}-{hi if hi < 10 ** 9 else ''}"] = (float(err[m].mean()) if m.any() else None, int(m.sum()))
    res["mae_by"] = by
    if keep_heads:
        res["err_ms"] = err
    return res


@torch.no_grad()
def five_stories(model, five, arm, pre, device):
    model.eval()
    words_rows, summary, preds = [], {}, {}
    for (key, speed), s in five.items():
        n = len(s["ids"])
        ids = torch.tensor([pre + s["ids"]], device=device)
        if arm == "time":
            x = [0.0, 1.0] + [2 + C_T * t for t in s["tau"]]
        else:
            x = [float(j) for j in range(n + 2)]
        x = torch.tensor([x], dtype=torch.float64, device=device)
        h = model.hidden(ids, torch.ones_like(ids), x)
        logp = torch.log_softmax(model.lm_logits(h[0, 1:-1]).double(), -1)
        surp = (-logp.gather(-1, ids[0, 2:, None])[:, 0]).tolist()
        own, g, words = s["own"], s["g"], s["words"]
        last = {}
        for i, o in enumerate(own):
            last[o] = i
        hpos = [last[w] + 2 for w in range(len(words) - 1)]
        true = torch.tensor([g["onset"][w + 1] - g["onset"][w] for w in range(len(words) - 1)], dtype=torch.float64)
        med = decode(model.head(h[0, hpos])).cpu()
        preds[(key, speed)] = med
        for w, word in enumerate(words):
            mine = [surp[i] for i, o in enumerate(own) if o == w]
            row = {"story": key, "speed": speed, "word_index": w, "word": word, "n_units": len(mine),
                   "surprisal_nats": math.fsum(mine), "after_pause": int(w > 0 and g["is_long"][w - 1]),
                   "onset_s": g["onset"][w], "interval_true_s": "", "interval_pred_s": "", "abs_err_ms": ""}
            if w < len(words) - 1:
                row.update(interval_true_s=float(true[w]), interval_pred_s=float(med[w]),
                           abs_err_ms=float((med[w] - true[w]).abs()) * 1000)
            words_rows.append(row)
    model.train()
    for speed in ("slow", "fast"):
        rows = [r for r in words_rows if r["speed"] == speed]
        errs = [r["abs_err_ms"] for r in rows if r["abs_err_ms"] != ""]
        ap = [r["surprisal_nats"] for r in rows if r["after_pause"]]
        summary[f"five:{speed}:surprisal_mean"] = (statistics.fmean(r["surprisal_nats"] for r in rows), len(rows))
        summary[f"five:{speed}:surprisal_after_pause"] = (statistics.fmean(ap), len(ap))
        summary[f"five:{speed}:interval_mae_ms"] = (statistics.fmean(errs), len(errs))
        for key, _, _ in STORIES:
            r2 = [r["surprisal_nats"] for r in rows if r["story"] == key]
            summary[f"five:{speed}:surprisal_mean:{key}"] = (statistics.fmean(r2), len(r2))
    logs = [torch.log(preds[(k, "slow")] / preds[(k, "fast")]) for k, _, _ in STORIES]
    lr = torch.cat(logs)
    summary["five:slow_fast_pred_ratio_geomean"] = (float(lr.mean().exp()), len(lr))
    return words_rows, summary


def cmd_train(a):
    torch.manual_seed(a.seed)
    device = "cuda"
    tok = tokenizer()
    pre = stage0.prefix(tok)
    dt, dv, five = load("train"), load("valid"), load("five")
    model = Model(base_model(), a.arm).to(device)
    params = sum(p.numel() for p in model.parameters())
    out = out_dir(a.date)
    tag = f"{a.arm}_seed{a.seed}"
    t0 = time.time()
    step0 = evaluate(model, dv, a.arm, pre, device)
    print(f"step 0: ppl {step0['ppl']:.4f} N {step0['N']} mae {step0['mae_ms']:.1f} ms", flush=True)
    batches = train_batches(dt, a.seed)
    if a.max_steps:
        batches = batches[:a.max_steps]
    steps = len(batches)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, eps=1e-8, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / WARMUP if s < WARMUP else 0.5 * (1 + math.cos(math.pi * (s - WARMUP) / max(1, steps - WARMUP))))
    curve = []
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    for step, bidx in enumerate(batches, 1):
        b = make_batch(dt, bidx, a.arm, pre, device)
        nats, tlog, _ = forward(model, b)
        l_lm = nats.mean()
        l_t = F.cross_entropy(tlog.float(), bin_of(b["hd"]))
        loss = l_lm + LAMBDA_TIME * l_t
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        sched.step()
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        if step % CURVE_EVERY == 0 or step == steps:
            e = evaluate(model, dv, a.arm, pre, device, stories=CURVE_STORIES)
            curve.append({"step": step, "train_lm_nats": float(l_lm), "train_time_nats": float(l_t),
                          "valid1000_ppl": e["ppl"], "valid1000_mae_ms": e["mae_ms"],
                          "seconds": round(time.time() - t_train, 1)})
            print(json.dumps(curve[-1]), flush=True)
    train_seconds = time.time() - t_train
    peak = torch.cuda.max_memory_reserved() / 2 ** 30
    if a.smoke:
        print(f"smoke: {steps} steps, {1000 * train_seconds / steps:.0f} ms/step, peak {peak:.2f} GiB")
        return
    final = evaluate(model, dv, a.arm, pre, device)
    words, five_sum = five_stories(model, five, a.arm, pre, device)

    CACHE.mkdir(parents=True, exist_ok=True)
    ckpt = CACHE / f"ckpt_{tag}.pt"
    torch.save(model.state_dict(), ckpt)

    common = {"stage": 1, "control": a.arm, "model": MODEL_ID, "seed": a.seed}
    rows = []

    def add(metric, value, unit="", n=""):
        rows.append({**common, "metric": metric, "value": value, "unit": unit, "n": n})
    for name, r in (("step0", step0), ("final", final)):
        add(f"{name}:validation_perplexity", r["ppl"], "per unit", r["N"])
        add(f"{name}:validation_nats_per_unit", r["nats"], "nat", r["N"])
        add(f"{name}:timing_mae_ms", r["mae_ms"], "ms", r["heads"])
    for sl, v in final["slices"].items():
        add(f"final:perplexity:{sl}", v["ppl"], "per unit", v["n"])
    add("final:timing_median_ae_ms", final["median_ae_ms"], "ms", final["heads"])
    add("final:head_nll", final["head_nll"], "nat", final["heads"])
    add("final:cover50", final["cover50"], "", final["heads"])
    add("final:cover90", final["cover90"], "", final["heads"])
    for k, (v, n) in final["mae_by"].items():
        add(f"final:timing_mae_ms:{k}", "" if v is None else v, "ms", n)
    for k, (v, n) in five_sum.items():
        add(k, v, "", n)
    add("steps", steps)
    add("train_seconds", round(train_seconds, 1), "s")
    add("peak_reserved_gib", round(peak, 2), "GiB")
    add("parameters", params)
    write_csv(out / f"summary_{tag}.csv", rows)
    write_csv(out / f"curve_{tag}.csv", [{**common, **c} for c in curve])
    write_csv(out / f"surprisal_words_{tag}.csv", [{**common, **r} for r in words])

    K, units = stage0.concept_matrix(model.base, tok)
    ortho = orthonormality(K, stage0.CONCEPTS)
    opath = HERE / "runs" / a.date / "metrics" / "orthonormality.json"
    opath.parent.mkdir(parents=True, exist_ok=True)
    doc = json.loads(opath.read_text(encoding="utf-8")) if opath.exists() else {}
    doc.setdefault(MODEL_ID, {}).setdefault("stage1", {})[tag] = {"token_embedding": {
        "column": "row of the input token-embedding matrix (wte, raw scale; tied to the output head) for the unit ' <concept>'",
        "units": units, "vectors": {c: K[:, j].tolist() for j, c in enumerate(stage0.CONCEPTS)}, **ortho}}
    opath.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")

    record = {
        "id": f"{a.date}/stage1/{tag}", "article": "T00 (v0, στάδιο 1)", "arm": a.arm, "seed": a.seed,
        "prereg": "runs/<date>/stage1/prereg.md", "prereg_commit": a.prereg_commit,
        "settings": {"C_T": C_T, "periods": [P_MIN, P_MAX, N_FREQ], "fit_min_period": FIT_MIN_PERIOD,
                     "ridge": RIDGE, "bins": [N_BINS, BIN_LO, BIN_SPAN], "lambda_time": LAMBDA_TIME,
                     "lr": LR, "betas": BETAS, "warmup": WARMUP, "clip": CLIP, "token_budget": TOKEN_BUDGET,
                     "per_seed": PER_SEED, "pool": POOL, "context": CONTEXT},
        "init_fit": {"relative_residual": model.fit_residual, "columns": model.fit_cols},
        "parameters": params, "steps": steps,
        "results": {"step0": {k: v for k, v in step0.items() if k != "mae_by"},
                    "final": {k: v for k, v in final.items() if k != "mae_by"},
                    "orthonormality_total_error": ortho["total_error"]},
        "checkpoint": {"path": str(ckpt), "sha256": stage0.sha256(ckpt)},
        "environment": {**stage0.environment(device),
                        "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")},
        "wall_seconds": round(time.time() - t0, 1),
    }
    (out / f"record_{tag}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(record["results"]["final"], indent=1))


# ---------------------------------------------------------------- oracle

@torch.no_grad()
def collect(model, d, stories, pre, device):
    """Hidden state at head positions, the next unit there, and the interval."""
    H, Y, D = [], [], []
    for bidx in token_batches(d, list(range(stories)), EVAL_BUDGET):
        b = make_batch(d, bidx, "wpe", pre, device)
        h = model.hidden(b["ids"], b["mask"], b["x"])
        H.append(h[b["hb"], b["hp"]].cpu())
        Y.append(b["ids"][b["hb"], b["hp"] + 1].cpu())
        D.append(b["hd"].cpu())
    return torch.cat(H), torch.cat(Y), torch.cat(D)


def cmd_oracle(a, stage=1):
    device = "cuda"
    tok = tokenizer()
    pre = stage0.prefix(tok)
    dt, dv = load("train"), load("valid")
    model = Model(base_model(), "wpe").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    Ht, Yt, Dt = collect(model, dt, 20000, pre, device)
    Hv, Yv, Dv = collect(model, dv, len(dv["u_off"]) - 1, pre, device)
    edges = torch.quantile(Dt.float(), torch.tensor([i / 8 for i in range(1, 8)])).double()
    bt, bv = torch.bucketize(Dt, edges), torch.bucketize(Dv, edges)
    W = model.base.lm_head.weight
    gen = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(Ht), generator=gen)
    res = {}
    for name in ("comparator", "oracle"):
        B = torch.zeros(8 if name == "oracle" else 1, W.shape[0], device=device, requires_grad=True)
        opt = torch.optim.Adam([B], lr=1e-2)
        for i in range(0, len(perm), 8192):
            j = perm[i:i + 8192]
            h, y = Ht[j].to(device), Yt[j].to(device)
            k = bt[j].to(device) if name == "oracle" else torch.zeros(len(j), dtype=torch.long, device=device)
            loss = F.cross_entropy(h @ W.T + B[k], y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        tot = 0.0
        with torch.no_grad():
            for i in range(0, len(Hv), 8192):
                h, y = Hv[i:i + 8192].to(device), Yv[i:i + 8192].to(device)
                k = bv[i:i + 8192].to(device) if name == "oracle" else torch.zeros(len(y), dtype=torch.long, device=device)
                tot += float(F.cross_entropy(h @ W.T + B[k], y, reduction="sum"))
        res[name] = tot / len(Hv)
    with torch.no_grad():
        base = sum(float(F.cross_entropy(Hv[i:i + 8192].to(device) @ W.T, Yv[i:i + 8192].to(device), reduction="sum"))
                   for i in range(0, len(Hv), 8192)) / len(Hv)
    G = (res["comparator"] - res["oracle"]) / res["comparator"]
    common = {"stage": stage, "control": "oracle", "model": MODEL_ID, "seed": 0}
    rows = [{**common, "metric": "nats_at_word_end:base", "value": base, "unit": "nat", "n": len(Hv)},
            {**common, "metric": "nats_at_word_end:comparator", "value": res["comparator"], "unit": "nat", "n": len(Hv)},
            {**common, "metric": "nats_at_word_end:oracle", "value": res["oracle"], "unit": "nat", "n": len(Hv)},
            {**common, "metric": "oracle_gain_G", "value": G, "unit": "", "n": len(Hv)}]
    write_csv(out_dir(a.date) / "oracle.csv", rows)
    for r in rows:
        print(f'{r["metric"]:32} {r["value"]:.6f}')


# ---------------------------------------------------------------- compare

def read_summary(path):
    with open(path, encoding="utf-8") as f:
        return {r["metric"]: r for r in csv.DictReader(f)}


def cmd_compare(a):
    out = out_dir(a.date)
    base = {r["metric"]: float(r["value"]) for r in csv.DictReader(open(out / "baselines.csv", encoding="utf-8"))}
    orc = {r["metric"]: float(r["value"]) for r in csv.DictReader(open(out / "oracle.csv", encoding="utf-8"))}
    seeds = [0, 1, 2]
    S = {(arm, s): read_summary(out / f"summary_{arm}_seed{s}.csv") for arm in ("time", "index") for s in seeds}
    v = lambda arm, s, m: float(S[(arm, s)][m]["value"])
    M = {arm: [v(arm, s, "final:timing_mae_ms") for s in seeds] for arm in ("time", "index")}
    P = {arm: [v(arm, s, "final:validation_perplexity") for s in seeds] for arm in ("time", "index")}
    d = [M["index"][i] - M["time"][i] for i in range(3)]
    sigma = max(statistics.stdev(M["index"]), statistics.stdev(M["time"]))
    dmean = statistics.fmean(d)
    B3, Fl, best = base["timing_mae_ms:B3_table"], base["timing_mae_ms:F_floor"], base["best_plain_ms"]
    gates = {
        "data_gate": base["data_gate_(B3-F)/B3"] >= 0.15,
        "leak_index_ge_0.97_B3": all(m >= 0.97 * B3 for m in M["index"]),
        "leak_time_ge_0.95_F": all(m >= 0.95 * Fl for m in M["time"]),
        "step0_ppl_le_1.10_stage0": all(v(arm, s, "step0:validation_perplexity") <= 1.10 * STAGE0_PPL
                                        for arm in ("time", "index") for s in seeds),
    }
    flags = {"index_head_undertrained_gt_1.15_B3": any(m > 1.15 * B3 for m in M["index"])}
    wpe = out / "summary_wpe_seed0.csv"
    if wpe.exists():
        pw = float(read_summary(wpe)["final:validation_perplexity"]["value"])
        flags["index_ppl_gt_1.10_wpe"] = any(p > 1.10 * pw for p in P["index"])
    passed = dmean > 0 and dmean > 2 * sigma and all(x > 0 for x in d)
    sl = lambda arm, name: [v(arm, s, f"final:perplexity:{name}") for s in seeds]
    pdiff = [(P["time"][i] - P["index"][i]) / P["index"][i] for i in range(3)]
    psigma = max(statistics.stdev(P["index"]), statistics.stdev(P["time"]))
    guard = statistics.fmean(pdiff) > 0.01 and statistics.fmean(P["time"]) - statistics.fmean(P["index"]) > 2 * psigma
    G = orc["oracle_gain_G"]
    proposals = {
        "time_mae_le_0.8_best_plain": statistics.fmean(M["time"]) <= 0.8 * best,
        "time_mae_le_100ms": statistics.fmean(M["time"]) <= 100,
        "ppl_minus_1pct_overall": statistics.fmean(pdiff) <= -0.01 if G >= 0.01 else "μη ελέγξιμο (G < 1%)",
        "ppl_minus_5pct_after_long_silence": (
            statistics.fmean([(a_ - b_) / b_ for a_, b_ in zip(sl("time", "after_long_silence"), sl("index", "after_long_silence"))]) <= -0.05
            if G >= 0.01 else "μη ελέγξιμο (G < 1%)"),
    }
    if not all(gates.values()):
        decision = "μη ερμηνεύσιμο"
    elif passed:
        decision = "περιορισμός" if guard else "διατήρηση"
    else:
        decision = "αναθεώρηση"
    rows = []
    for i, s in enumerate(seeds):
        rows.append({"seed": s, "mae_index_ms": M["index"][i], "mae_time_ms": M["time"][i], "d_ms": d[i],
                     "ppl_index": P["index"][i], "ppl_time": P["time"][i], "ppl_rel_diff": pdiff[i]})
    rows.append({"seed": "mean", "mae_index_ms": statistics.fmean(M["index"]), "mae_time_ms": statistics.fmean(M["time"]),
                 "d_ms": dmean, "ppl_index": statistics.fmean(P["index"]), "ppl_time": statistics.fmean(P["time"]),
                 "ppl_rel_diff": statistics.fmean(pdiff)})
    write_csv(out / "comparison.csv", rows)
    dec = {"decision": decision, "v0_threshold_passed": passed, "d_ms": d, "d_mean_ms": dmean,
           "sigma_ms": sigma, "two_sigma_ms": 2 * sigma, "gates": gates, "flags": flags,
           "cost_guard_triggered": guard, "oracle_gain_G": G, "proposals": proposals,
           "baselines_ms": {"best_plain": best, "B3": B3, "H_tracker": base["timing_mae_ms:H_tracker"], "F_floor": Fl},
           "captured_fraction": [(M["index"][i] - M["time"][i]) / (M["index"][i] - Fl) for i in range(3)]}
    (out / "decision.json").write_text(json.dumps(dec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(dec, ensure_ascii=False, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["data", "baselines", "oracle", "train", "compare"])
    p.add_argument("--date", required=True)
    p.add_argument("--arm", choices=["time", "index", "wpe"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--prereg-commit", default="")
    p.add_argument("--reuse", action="store_true", help="data: reuse cached tensors")
    a = p.parse_args()
    {"data": cmd_data, "baselines": cmd_baselines, "oracle": cmd_oracle,
     "train": cmd_train, "compare": cmd_compare}[a.command](a)


if __name__ == "__main__":
    main()
