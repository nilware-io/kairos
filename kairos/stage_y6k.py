# SPDX-License-Identifier: MIT
"""Υ6Κ: does the information in silence beyond punctuation (Υ4Σ) survive scale?

Υ4Σ (stage4p) found, with TinyStories-3M and 3 passes, that real silences
before a word lower its surprisal by about 0.015 nat per unit beyond the
book's punctuation (stratified-shuffle null), about 14% of the Υ3 gain on
bare text. Here the same four arms run on larger and longer-trained models:

  backends   py14m, py70m, py160m   EleutherAI Pythia (GPT-NeoX, RoPE, the Pile)
             ts3m10                 TinyStories-3M, 10 passes instead of 3
             ts8m, ts33m            larger TinyStories (GPT-Neo, same tokenizer as Υ4Σ)
  arms       nopunct_next, nopunct_next_shuffled, punct_next, punct_next_strat

The data are exactly those of Υ4Σ (same utterances, segments, words, times
and per-seed shuffles); for Pythia they are rebuilt with its tokenizer.

Pythia has no position table: its positions are rotary, inside attention.
The "next" model therefore adds only the two zero-initialised channels of
stage3.Next to the token embedding: PE_time(x_i) + PE_gap(x_{i+1} - x_i).
At step 0 every arm is the unchanged base model.

Subcommands: data, train, compare. Pre-registration: runs/<date>/y6k/prereg.md.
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

import stage0
import stage1
import stage1b
import stage3
import stage3_probe
import stage4p

HERE = Path(__file__).resolve().parent
STAGE = "y6k"
ROOT = Path(os.environ.get("KAIROS_CACHE_Y6K", Path.home() / ".cache" / "kairos" / "y6k"))
BACKENDS = {
    "py14m": {"repo": "EleutherAI/pythia-14m", "revision": "cf967c0a9a04383db6f7b1108d86b2962634b4ac", "family": "pythia", "passes": 3},
    "py70m": {"repo": "EleutherAI/pythia-70m", "revision": "a39f36b100fe8a5377810d56c3f4789b9c53ac42", "family": "pythia", "passes": 3},
    "py160m": {"repo": "EleutherAI/pythia-160m", "revision": "50f5173d932e8e61f858120bcb800b97af589f46", "family": "pythia", "passes": 3},
    "ts3m10": {"repo": "roneneldan/TinyStories-3M", "revision": "cfaf26ec85ecdfc1bd7c2638104cce55cb67f894", "family": "neo", "passes": 10},
    "ts8m": {"repo": "roneneldan/TinyStories-8M", "revision": "8612e3b15c66ffa94eaa6ee0de5c96edd2d630af", "family": "neo", "passes": 3},
    "ts33m": {"repo": "roneneldan/TinyStories-33M", "revision": "2ad0a164221b7c4d21cac7c46aec74f6f98dbfc8", "family": "neo", "passes": 3},
}
PYTHIA_TOKENIZER = ("EleutherAI/pythia-70m", "a39f36b100fe8a5377810d56c3f4789b9c53ac42")
ARMS = ("nopunct_next", "nopunct_next_shuffled", "punct_next", "punct_next_strat")
SEEDS = (0, 1, 2)


def tokenizer(family):
    if family == "neo":
        return stage1.tokenizer()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(PYTHIA_TOKENIZER[0], revision=PYTHIA_TOKENIZER[1])


def data_dir(family):
    # the GPT-Neo data are those of Υ4Σ, byte for byte
    return stage4p.CACHE if family == "neo" else ROOT / "data_pythia"


def load(family, name):
    return torch.load(data_dir(family) / f"{name}.pt", weights_only=False)


def out_dir(date, sub=""):
    d = HERE / "runs" / date / STAGE / sub
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- data

def cmd_data(a):
    """Rebuild the Υ4Σ data with the Pythia tokenizer (stage4p.cmd_data, other tokenizer and folder)."""
    tok = tokenizer("pythia")
    stage1.tokenizer = lambda: tok
    stage4p.CACHE = data_dir("pythia")
    stage4p.CACHE.mkdir(parents=True, exist_ok=True)
    stage4p.out_dir = lambda date: out_dir(date, "data_pythia")
    stage4p.cmd_data(a)


# ---------------------------------------------------------------- models

class PyNext(nn.Module):
    """Pythia + the two zero-initialised channels of stage3.Next on the token embedding."""

    def __init__(self, base):
        super().__init__()
        d = base.config.hidden_size
        self.base = base
        self.tpos = stage1.SinPos(d)
        self.gpos = stage1.SinPos(d)
        nn.init.zeros_(self.tpos.proj.weight)
        nn.init.zeros_(self.gpos.proj.weight)
        self.head = nn.Linear(d, stage1.N_BINS)      # the timing head is off (lambda 0); kept for stage1.forward
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def hidden(self, ids, mask, x):
        nxt = torch.cat([x[:, 1:], x[:, -1:]], 1)
        gap = (nxt - x).clamp(min=0)
        emb = self.base.gpt_neox.embed_in(ids) + self.tpos(x) + self.gpos(gap)
        return self.base.gpt_neox(inputs_embeds=emb, attention_mask=mask).last_hidden_state

    def lm_logits(self, h):
        return self.base.get_output_embeddings()(h)


def base_model(backend):
    from transformers import AutoModelForCausalLM
    b = BACKENDS[backend]
    m = AutoModelForCausalLM.from_pretrained(b["repo"], revision=b["revision"],
                                             use_safetensors=(b["family"] == "pythia"))
    m.config.use_cache = False
    return m


def build(backend):
    base = base_model(backend)
    if BACKENDS[backend]["family"] == "pythia":
        return PyNext(base), "time"
    return stage3.Next(base), "time"     # the Υ4Σ "next" model, on this base


def batches_for(d, seed, passes):
    """stage1b.batches_for with a number of passes."""
    n = len(d["u_off"]) - 1
    out = []
    for p in range(passes):
        g = torch.Generator().manual_seed(1000 * seed + p)
        order = torch.randperm(n, generator=g).tolist()
        bs = []
        for c in range(0, n, stage1.POOL_CHUNK):
            bs += stage1.token_batches(d, order[c:c + stage1.POOL_CHUNK], stage1.TOKEN_BUDGET)
        random.Random(1000 * seed + p).shuffle(bs)
        out += bs
    return out


def data_name(split, arm, seed):
    cond, model = arm.split("_", 1)
    own = {"next_shuffled": f"_shuffled_s{seed}", "next_strat": f"_strat_s{seed}"}.get(model, "")
    return f"{split}_{cond}{own}"


# ---------------------------------------------------------------- train

def cmd_train(a):
    torch.manual_seed(a.seed)
    device = "cuda"
    b = BACKENDS[a.backend]
    fam = b["family"]
    tok = tokenizer(fam)
    pre = stage0.prefix(tok)
    model, pa = build(a.backend)
    model = model.to(device)
    dt = load(fam, data_name("train", a.arm, a.seed))
    dv = load(fam, data_name("valid", a.arm, a.seed))
    params = sum(p.numel() for p in model.parameters())
    tag = f"{a.backend}_{a.arm}_seed{a.seed}"
    t0 = time.time()
    nats0 = stage3_probe.unit_nats(model, dv, pa, pre, device)
    print(f"step 0: nats/unit {float(nats0.nanmean()):.6f} N {int((~nats0.isnan()).sum())}", flush=True)
    cond = a.arm.split("_", 1)[0]
    batches = batches_for(load(fam, f"train_{cond}"), a.seed, b["passes"])
    if a.max_steps:
        batches = batches[:a.max_steps]
    steps = len(batches)
    opt = torch.optim.AdamW(model.parameters(), lr=stage1.LR, betas=stage1.BETAS, eps=1e-8, weight_decay=0.0)
    Wm = stage1.WARMUP
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / Wm if s < Wm else 0.5 * (1 + math.cos(math.pi * (s - Wm) / max(1, steps - Wm))))
    curve = []
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t_train = time.time()
    for step, bidx in enumerate(batches, 1):
        bt = stage1.make_batch(dt, bidx, pa, pre, device)
        nats, _, _ = stage1.forward(model, bt)
        loss = nats.mean()
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), stage1.CLIP)
        opt.step()
        sched.step()
        if step % stage1.CURVE_EVERY == 0 or step == steps:
            row = {"step": step, "train_lm_nats": float(loss.detach()), "seconds": round(time.time() - t_train, 1)}
            if step % (4 * stage1.CURVE_EVERY) == 0 or step == steps:
                sub = {k: dv[k] for k in ("ids", "tau", "uflag")}
                cut = int(dv["u_off"][200])
                hc = int(dv["h_off"][200])
                sub = {"ids": dv["ids"][:cut], "tau": dv["tau"][:cut], "uflag": dv["uflag"][:cut],
                       "u_off": dv["u_off"][:201], "h_off": dv["h_off"][:201], "hpos": dv["hpos"][:hc],
                       "hdelta": dv["hdelta"][:hc]}
                row["valid200_nats"] = float(stage3_probe.unit_nats(model, sub, pa, pre, device).nanmean())
                model.train()
            curve.append(row)
            print(json.dumps(row), flush=True)
    train_seconds = time.time() - t_train
    peak = torch.cuda.max_memory_reserved() / 2 ** 30
    if a.smoke:
        print(f"smoke: {steps} steps, {1000 * train_seconds / steps:.0f} ms/step, peak {peak:.2f} GiB, params {params}")
        return
    nats = stage3_probe.unit_nats(model, dv, pa, pre, device)
    cache = ROOT / "runs"
    cache.mkdir(parents=True, exist_ok=True)
    npath = cache / f"nats_{tag}.pt"
    torch.save({"step0": nats0.float(), "final": nats.float()}, npath)
    ckpt = cache / f"ckpt_{tag}.pt"
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("base.") or a.keep_base}, ckpt)
    out = out_dir(a.date)
    common = {"stage": STAGE, "backend": a.backend, "control": a.arm, "model": b["repo"], "seed": a.seed}
    stage0.write_csv(out / f"curve_{tag}.csv", [{**common, **c} for c in curve])
    record = {
        "id": f"{a.date}/{STAGE}/{tag}", "backend": a.backend, "arm": a.arm, "seed": a.seed,
        "prereg_commit": a.prereg_commit, "model": {k: b[k] for k in ("repo", "revision", "family")},
        "passes": b["passes"], "steps": steps, "parameters": params, "lambda_time": 0.0,
        "data": {"dir": str(data_dir(fam)), "alignments": stage1b.ALIGN_SOURCE,
                 "text": stage4p.PC_SOURCE if cond == "punct" else "LibriSpeech transcripts"},
        "results": {"step0_nats_per_unit": float(nats0.nanmean()), "final_nats_per_unit": float(nats.nanmean()),
                    "projection_norms": {k: float(getattr(model, k).proj.weight.norm()) for k in ("tpos", "gpos")}},
        "unit_nats": {"path": str(npath), "sha256": stage0.sha256(npath)},
        "checkpoint": {"path": str(ckpt), "note": "added channels only (base weights not stored)" if not a.keep_base else "full"},
        "train_seconds": round(train_seconds, 1), "peak_reserved_gib": round(peak, 2),
        "environment": {**stage0.environment(device), "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")},
        "wall_seconds": round(time.time() - t0, 1),
    }
    (out / f"record_{tag}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(record["results"], indent=1))


# ---------------------------------------------------------------- compare

def compare_backend(backend):
    fam = BACKENDS[backend]["family"]
    meta = {c: load(fam, f"valid_{c}_meta") for c in stage4p.CONDS}
    N = {(arm, s): torch.load(ROOT / "runs" / f"nats_{backend}_{arm}_seed{s}.pt") for arm in ARMS for s in SEEDS}
    W = meta["nopunct"]["words"]
    cls = torch.full((W,), -1, dtype=torch.int8)
    cls[meta["nopunct"]["wid"]] = meta["nopunct"]["cls_before"]
    gap = torch.full((W,), float("nan"), dtype=torch.float64)
    gap[meta["nopunct"]["wid"]] = meta["nopunct"]["gap_before"]
    scored = cls >= 0
    for c in stage4p.CONDS:
        bad = torch.zeros(W, dtype=torch.bool)
        bad[meta[c]["wid"][N[(f"{c}_next", 0)]["final"].isnan()]] = True
        scored &= ~bad
    slices = {"all": scored, "no_utterance_change": scored & (cls != 3),
              "no_utterance_change_or_long": scored & (cls != 3) & ~(gap >= stage1b.LONG_S)}
    units = torch.zeros(W, dtype=torch.float64)
    units.index_add_(0, meta["nopunct"]["wid"], torch.ones(len(meta["nopunct"]["wid"]), dtype=torch.float64))

    def wn(arm, s):
        c = arm.split("_", 1)[0]
        return stage4p.per_word(N[(arm, s)]["final"], meta[c], meta[c]["content"])

    def paired(a_, b_, sl):
        va = [float(wn(a_, s)[slices[sl]].mean()) for s in SEEDS]
        vb = [float(wn(b_, s)[slices[sl]].mean()) for s in SEEDS]
        d = [x - y for x, y in zip(va, vb)]
        sigma = max(statistics.stdev(va), statistics.stdev(vb))
        mean = statistics.fmean(d)
        per_unit = mean * int(slices[sl].sum()) / float(units[slices[sl]].sum())
        return {"a": a_, "b": b_, "slice": sl, "values_a": va, "values_b": vb, "d": d, "d_mean": mean,
                "sigma": sigma, "per_bare_unit": per_unit,
                "passes": mean > 0 and mean > 2 * sigma and all(x > 0 for x in d)}
    tests = {
        "P1": paired("punct_next_strat", "punct_next", "all"),
        "P1u": paired("punct_next_strat", "punct_next", "no_utterance_change"),
        "P1ul": paired("punct_next_strat", "punct_next", "no_utterance_change_or_long"),
        "P0": paired("nopunct_next_shuffled", "nopunct_next", "all"),
        "P0u": paired("nopunct_next_shuffled", "nopunct_next", "no_utterance_change"),
        "P0ul": paired("nopunct_next_shuffled", "nopunct_next", "no_utterance_change_or_long"),
    }
    R = {k: tests[p]["d_mean"] / tests[q]["d_mean"] for k, (p, q) in
         {"R": ("P1", "P0"), "Ru": ("P1u", "P0u"), "Rul": ("P1ul", "P0ul")}.items()}
    gate = 0.0
    for c in stage4p.CONDS:
        arms_c = [x for x in ARMS if x.startswith(c)]
        for s in SEEDS:
            ref = N[(arms_c[0], s)]["step0"]
            for x in arms_c[1:]:
                y = N[(x, s)]["step0"]
                assert torch.equal(y.isnan(), ref.isnan())
                gate = max(gate, float(torch.nan_to_num((y - ref).abs(), nan=0.0).max()))
    final = {arm: statistics.fmean(float(N[(arm, s)]["final"].nanmean()) for s in SEEDS) for arm in ARMS}
    return {"backend": backend, "step0_gate_nats": gate, "words": {k: int(v.sum()) for k, v in slices.items()},
            "tests": tests, "remaining": R, "final_nats_per_unit": final}


def cmd_compare(a):
    out = out_dir(a.date)
    done = [bk for bk in BACKENDS if all((ROOT / "runs" / f"nats_{bk}_{arm}_seed{s}.pt").exists() for arm in ARMS for s in SEEDS)]
    res = {bk: compare_backend(bk) for bk in done}
    order = [bk for bk in ("py14m", "py70m", "py160m") if bk in res]
    verdict = None
    if "py160m" in res:
        r = res["py160m"]
        if r["step0_gate_nats"] > 1e-4:
            verdict = "άκυρο: στο βήμα 0 οι βραχίονες δεν ταυτίζονται"
        elif not r["tests"]["P0"]["passes"]:
            verdict = "μη ελέγξιμο στο py160m: το P0 δεν περνά"
        elif r["tests"]["P1"]["passes"] and r["tests"]["P1u"]["passes"] and r["remaining"]["R"] >= 0.10:
            verdict = "στηρίζεται: η πληροφορία της σιωπής πέρα από τη στίξη επιβιώνει στο py160m"
        elif r["tests"]["P1"]["passes"] and r["tests"]["P1u"]["passes"]:
            verdict = "στηρίζεται, αλλά πρακτικά καλύπτεται από τη στίξη στο py160m (R < 0,10)"
        elif r["tests"]["P1"]["passes"]:
            verdict = "στηρίζεται εν μέρει στο py160m: μόνο μαζί με τις αλλαγές εκφωνήματος"
        else:
            verdict = "δεν στηρίζεται: στο py160m η σιωπή δεν φέρνει μετρήσιμη πληροφορία πέρα από τη στίξη"
    trend = None
    if len(order) >= 2:
        logp = {"py14m": math.log(14.07e6), "py70m": math.log(70.43e6), "py160m": math.log(162.3e6)}
        xs = [logp[bk] for bk in order]
        ys = [res[bk]["tests"]["P1"]["d_mean"] for bk in order]
        mx, my = statistics.fmean(xs), statistics.fmean(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        trend = {"backends": order, "P1_per_word": ys, "R": [res[bk]["remaining"]["R"] for bk in order],
                 "slope_P1_per_ln_params": slope}
    dec = {"verdict_py160m": verdict, "pythia_trend": trend, "backends": res}
    (out / "decision.json").write_text(json.dumps(dec, ensure_ascii=False, indent=1), encoding="utf-8")
    for bk, r in res.items():
        t = r["tests"]
        print(f"{bk:7} gate {r['step0_gate_nats']:.1e}  P0 {t['P0']['d_mean']:+.4f}  P1 {t['P1']['d_mean']:+.4f} "
              f"(2σ {2 * t['P1']['sigma']:.4f}, {'περνά' if t['P1']['passes'] else '—'})  P1u {t['P1u']['d_mean']:+.4f}  "
              f"R {r['remaining']['R']:.3f}  Ru {r['remaining']['Ru']:.3f}")
    print(json.dumps({"verdict_py160m": verdict, "pythia_trend": trend}, ensure_ascii=False, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["data", "train", "compare"])
    p.add_argument("--date", required=True)
    p.add_argument("--backend", choices=list(BACKENDS))
    p.add_argument("--arm", choices=list(ARMS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--keep-base", action="store_true")
    p.add_argument("--prereg-commit", default="")
    a = p.parse_args()
    if a.command == "train" and not (a.arm and a.backend):
        p.error("train needs --backend and --arm")
    {"data": cmd_data, "train": cmd_train, "compare": cmd_compare}[a.command](a)


if __name__ == "__main__":
    main()
