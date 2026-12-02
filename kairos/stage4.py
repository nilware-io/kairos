# SPDX-License-Identifier: MIT
"""Stage 4: what in the timing carries the information: silence, word duration, or both?

Stage 3 gave the model, at position i, the interval to the next unit. That
interval mixes three things: whether the next unit starts a new word (a
boundary bit, an artefact of the +10 ms in-word convention), the rest of the
current word's duration, and the silence after the word. Here they are
separate inputs, at the last unit of each word (zero elsewhere):

    wte + PE_index(i) + b_i * e_b + b_i * PE_dur(C_T * dur) + b_i * PE_sil(C_T * sil)

b_i = 1 when unit i+1 starts a new word; dur = the word's duration; sil = the
silence after it. A listener knows all three when the next word begins. All
added terms start at zero, so every arm is the index model at step 0. No
absolute time (Stages 2-3 showed it does not help) and no time head (lambda 0).

Arms (Stage 1b data, same batches per seed):
  bnd                  boundary bit only (the reference: carries the leak)
  bnd_dur              + duration
  bnd_sil              + silence
  bnd_dur_sil          + both
  bnd_dur_sil_uttshuf  + both, silences permuted only *within an utterance*
                       (utterance-final silences stay); a different
                       permutation per seed; trained and evaluated on it

Subcommands: data, train, compare. Pre-registration: runs/<date>/stage4/prereg.md.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import csv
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
import stage2
import timing
from metrics import orthonormality

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("KAIROS_CACHE_4", Path.home() / ".cache" / "kairos" / "stage4"))
STAGE = "stage4"
ARMS = ("bnd", "bnd_dur", "bnd_sil", "bnd_dur_sil", "bnd_dur_sil_uttshuf")
CHANNELS = {"bnd": (), "bnd_dur": ("dur",), "bnd_sil": ("sil",), "bnd_dur_sil": ("dur", "sil"),
            "bnd_dur_sil_uttshuf": ("dur", "sil")}
SEEDS = (0, 1, 2)


def out_dir(date):
    d = HERE / "runs" / date / STAGE
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- data

def shuffle_within_utterance(seg, rng):
    """Silences after words that are not utterance-final are permuted among the
    words of the same utterance (inside this segment); everything else stays."""
    gaps = [w[3] for w in seg]
    for ui in sorted({w[5] for w in seg}):
        idx = [i for i in range(len(seg) - 1) if seg[i][5] == ui and seg[i + 1][5] == ui]
        vals = [gaps[i] for i in idx]
        rng.shuffle(vals)
        for i, v in zip(idx, vals):
            gaps[i] = v
    return gaps


def unit_features(segs, tok, gaps_per_seg=None):
    """Per unit: boundary bit, duration and silence of its word at the word's last unit."""
    keep = stage1.CONTEXT - 2
    b, dur, sil, ids = [], [], [], []
    for si, seg in enumerate(segs):
        text = " ".join(w[0] for w in seg)
        enc = tok(text, return_offsets_mapping=True)
        own = timing.unit_owners(text, enc["offset_mapping"], timing.word_spans(text))
        n = min(len(own), keep)
        gaps = gaps_per_seg[si] if gaps_per_seg is not None else [w[3] for w in seg]
        ids.extend(enc["input_ids"][:n])
        for u in range(n):
            o = own[u]
            last = u + 1 >= len(own) or own[u + 1] != o
            b.append(1.0 if last else 0.0)
            dur.append(seg[o][2] - seg[o][1] if last else 0.0)
            sil.append(gaps[o] if last and o + 1 < len(seg) else 0.0)
    T = torch.tensor
    return T(b, dtype=torch.float32), T(dur, dtype=torch.float32), T(sil, dtype=torch.float32), T(ids, dtype=torch.int32)


def cmd_data(a):
    tok = stage1.tokenizer()
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    man = {}
    for split, names in (("valid", stage1b.VALID_SETS), ("train", stage1b.TRAIN_SETS)):
        segs, _ = stage1b.load_split(names, tok)
        b, dur, sil, ids = unit_features(segs, tok)
        ref = stage1b.load(split)
        assert torch.equal(ids, ref["ids"]), f"{split}: units differ from the Stage 1b cache"
        out = {"b": b, "dur": dur, "sil": sil}
        for s in SEEDS:
            rng = random.Random(f"{timing.DATA_SEED}:uttshuf:{split}:{s}")
            g = [shuffle_within_utterance(seg, rng) for seg in segs]
            _, _, sil_s, _ = unit_features(segs, tok, g)
            out[f"sil_us{s}"] = sil_s
        torch.save(out, CACHE / f"{split}_feat.pt")
        last = b == 1
        man[split] = {"units": len(b), "word_ends": int(last.sum()),
                      "dur_s": {"mean": float(dur[last].mean()), "median": float(dur[last].median())},
                      "sil_s": {"mean": float(sil[last].mean()), "frac_zero": float((sil[last] == 0).double().mean())},
                      "uttshuf_changed_fraction": {s: float((out[f"sil_us{s}"] != sil)[last].double().mean()) for s in SEEDS}}
        print(split, json.dumps(man[split]), flush=True)
    man["wall_seconds"] = round(time.time() - t0, 1)
    (out_dir(a.date) / "data_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")


def with_feat(d, split, sil_key="sil"):
    f = torch.load(CACHE / f"{split}_feat.pt")
    d = dict(d)
    d["feat"] = torch.stack([f["b"], f["dur"], f[sil_key]], 1)
    return d


# ---------------------------------------------------------------- model

_orig_make_batch = stage1.make_batch


def make_batch(d, idx, arm, pre, device):
    """stage1.make_batch with the index positions, plus per-unit features
    (b, dur, sil) packed as x[..., 1:4]; the prefix gets zeros."""
    if "feat" not in d:
        return _orig_make_batch(d, idx, arm, pre, device)   # not Stage 4 data: unchanged behaviour
    bt = _orig_make_batch(d, idx, "index", pre, device)
    B, W = bt["ids"].shape
    F = torch.zeros(B, W, 3)
    for r, i in enumerate(idx):
        a, e = int(d["u_off"][i]), int(d["u_off"][i + 1])
        n = min(e - a, W - len(pre))
        F[r, len(pre):len(pre) + n] = d["feat"][a:a + n]
    bt["x"] = torch.cat([bt["x"][..., None], F.to(device, torch.float64)], -1)
    return bt


stage1.make_batch = make_batch          # evaluate() and forward() pick it up


class Feat(stage1.Model):
    def __init__(self, base, channels):
        super().__init__(base, "index")
        d = base.config.hidden_size
        self.channels = channels
        self.eb = nn.Parameter(torch.zeros(d))
        self.dpos = stage1.SinPos(d)
        self.spos = stage1.SinPos(d)
        nn.init.zeros_(self.dpos.proj.weight)
        nn.init.zeros_(self.spos.proj.weight)

    def hidden(self, ids, mask, x):
        xi, b, dur, sil = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
        bf = b.float()[..., None]
        emb = self.base.transformer.wte(ids) + self.pos(xi) + bf * self.eb
        if "dur" in self.channels:
            emb = emb + bf * self.dpos(stage1.C_T * dur)
        if "sil" in self.channels:
            emb = emb + bf * self.spos(stage1.C_T * sil)
        return self.base.transformer(inputs_embeds=emb, attention_mask=mask).last_hidden_state


def train_valid(arm, seed):
    key = f"sil_us{seed}" if arm == "bnd_dur_sil_uttshuf" else "sil"
    return (with_feat(stage1b.load("train"), "train", key), with_feat(stage1b.load("valid"), "valid", key))


# ---------------------------------------------------------------- train

def cmd_train(a):
    torch.manual_seed(a.seed)
    device = "cuda"
    tok = stage1.tokenizer()
    pre = stage0.prefix(tok)
    model = Feat(stage1.base_model(), CHANNELS[a.arm]).to(device)
    dt, dv = train_valid(a.arm, a.seed)
    params = sum(p.numel() for p in model.parameters())
    out = out_dir(a.date)
    tag = f"{a.arm}_seed{a.seed}"
    t0 = time.time()
    step0 = stage1.evaluate(model, dv, "index", pre, device)
    print(f"step 0: ppl {step0['ppl']:.4f} N {step0['N']}", flush=True)
    batches = stage1b.batches_for(stage1b.load("train"), a.seed)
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
        b = make_batch(dt, bidx, "index", pre, device)
        nats, _, _ = stage1.forward(model, b)
        loss = nats.mean()
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), stage1.CLIP)
        opt.step()
        sched.step()
        if step % stage1.CURVE_EVERY == 0 or step == steps:
            e = stage1.evaluate(model, dv, "index", pre, device, stories=min(stage1.CURVE_STORIES, len(dv["u_off"]) - 1))
            curve.append({"step": step, "train_lm_nats": float(loss.detach()), "valid1000_ppl": e["ppl"],
                          "seconds": round(time.time() - t_train, 1)})
            print(json.dumps(curve[-1]), flush=True)
    train_seconds = time.time() - t_train
    peak = torch.cuda.max_memory_reserved() / 2 ** 30
    if a.smoke:
        print(f"smoke: {steps} steps, {1000 * train_seconds / steps:.0f} ms/step, peak {peak:.2f} GiB")
        return
    final = stage1.evaluate(model, dv, "index", pre, device)
    norms = {"eb": float(model.eb.norm()), "dpos": float(model.dpos.proj.weight.norm()),
             "spos": float(model.spos.proj.weight.norm())}
    ckpt = CACHE / f"ckpt_{tag}.pt"
    torch.save(model.state_dict(), ckpt)
    common = {"stage": "4", "control": a.arm, "model": stage1.MODEL_ID, "seed": a.seed}
    rows, add = stage2.summary_rows(common, step0, final, [])
    for k, v in norms.items():
        add(f"norm:{k}", v)
    add("steps", steps)
    add("train_seconds", round(train_seconds, 1), "s")
    add("peak_reserved_gib", round(peak, 2), "GiB")
    add("parameters", params)
    stage0.write_csv(out / f"summary_{tag}.csv", rows)
    stage0.write_csv(out / f"curve_{tag}.csv", [{**common, **c} for c in curve])
    K, units = stage0.concept_matrix(model.base, tok)
    ortho = orthonormality(K, stage0.CONCEPTS)
    opath = HERE / "runs" / a.date / "metrics" / "orthonormality.json"
    doc = json.loads(opath.read_text(encoding="utf-8")) if opath.exists() else {}
    doc.setdefault(stage1.MODEL_ID, {}).setdefault(STAGE, {})[tag] = {"token_embedding": {
        "column": "row of the input token-embedding matrix (wte, raw scale; tied to the output head) for the unit ' <concept>'",
        "units": units, "vectors": {c: K[:, j].tolist() for j, c in enumerate(stage0.CONCEPTS)}, **ortho}}
    opath.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    record = {
        "id": f"{a.date}/{STAGE}/{tag}", "article": "T00 (v0, σιωπή και διάρκεια ως χωριστά κανάλια)", "arm": a.arm,
        "channels": list(CHANNELS[a.arm]), "seed": a.seed, "prereg_commit": a.prereg_commit,
        "passes": stage1b.PASSES, "steps": steps, "parameters": params, "lambda_time": 0.0,
        "data": {"alignments": stage1b.ALIGN_SOURCE, "train_sets": stage1b.TRAIN_SETS, "valid_sets": stage1b.VALID_SETS},
        "results": {"step0": {k: v for k, v in step0.items() if k != "mae_by"},
                    "final": {k: v for k, v in final.items() if k != "mae_by"},
                    "norms": norms, "orthonormality_total_error": ortho["total_error"]},
        "checkpoint": {"path": str(ckpt), "sha256": stage0.sha256(ckpt)},
        "environment": {**stage0.environment(device), "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")},
        "wall_seconds": round(time.time() - t0, 1),
    }
    (out / f"record_{tag}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(record["results"]["final"], indent=1))


# ---------------------------------------------------------------- compare

def cmd_compare(a):
    out = out_dir(a.date)
    S = {}
    for arm in ARMS:
        for s in SEEDS:
            with open(out / f"summary_{arm}_seed{s}.csv", encoding="utf-8") as f:
                r = {x["metric"]: (float(x["value"]) if x["value"] != "" else None, x["n"]) for x in csv.DictReader(f)}
            m = {k: v[0] for k, v in r.items()}
            # nats without the units after a long silence or an utterance change (uflag 2)
            n0, n1 = float(r["final:nats:rest"][1]), float(r["final:nats:after_pause"][1])
            m["final:nats:no_utterance"] = (m["final:nats:rest"] * n0 + m["final:nats:after_pause"] * n1) / (n0 + n1)
            S[(arm, s)] = m

    def paired(metric, a_, b_):
        va = [S[(a_, s)][metric] for s in SEEDS]
        vb = [S[(b_, s)][metric] for s in SEEDS]
        d = [x - y for x, y in zip(va, vb)]
        sigma = max(statistics.stdev(va), statistics.stdev(vb))
        mean = statistics.fmean(d)
        return {"a": a_, "b": b_, "metric": metric, "values_a": va, "values_b": vb, "d": d, "d_mean": mean,
                "sigma": sigma, "passes": mean > 0 and mean > 2 * sigma and all(x > 0 for x in d)}
    N = "final:validation_nats_per_unit"
    tests = {
        "Q1_silence_beyond_duration": paired(N, "bnd_dur", "bnd_dur_sil"),
        "Q2_duration_beyond_silence": paired(N, "bnd_sil", "bnd_dur_sil"),
        "Q3_silence_alone": paired(N, "bnd", "bnd_sil"),
        "Q4_within_utterance_placement": paired(N, "bnd_dur_sil_uttshuf", "bnd_dur_sil"),
        "Q1u_silence_beyond_duration_no_utterance": paired("final:nats:no_utterance", "bnd_dur", "bnd_dur_sil"),
        "Q4u_within_utterance_placement_no_utterance": paired("final:nats:no_utterance", "bnd_dur_sil_uttshuf", "bnd_dur_sil"),
        "Q5_duration_alone": paired(N, "bnd", "bnd_dur"),
    }
    rel = {k: v["d_mean"] / statistics.fmean(v["values_a"]) for k, v in tests.items()}
    step0_gap = max(abs(S[(arm, s)]["step0:validation_nats_per_unit"] - S[("bnd", s)]["step0:validation_nats_per_unit"])
                    for arm in ARMS for s in SEEDS)
    q1, q4 = tests["Q1_silence_beyond_duration"]["passes"], tests["Q4_within_utterance_placement"]["passes"]
    if step0_gap > 1e-4:
        verdict = "άκυρο: κάποιος βραχίονας στο βήμα 0 δεν ταυτίζεται με το bnd"
    elif q1 and q4:
        verdict = "στηρίζεται: η σιωπή φέρνει πληροφορία πέρα από τη διάρκεια, και η θέση των παύσεων μέσα στο εκφώνημα μετρά"
    elif q1:
        verdict = "στηρίζεται εν μέρει: η σιωπή φέρνει πληροφορία πέρα από τη διάρκεια, αλλά η θέση των παύσεων μέσα στο εκφώνημα δεν φαίνεται να μετρά"
    else:
        verdict = "δεν στηρίζεται: η σιωπή δεν φέρνει πληροφορία πέρα από τη διάρκεια της λέξης"
    ppl = {arm: statistics.fmean(math.exp(S[(arm, s)][N]) for s in SEEDS) for arm in ARMS}
    dec = {"verdict": verdict, "step0_max_gap_nats": step0_gap, "tests": tests, "relative_gain": rel,
           "mean_perplexity": ppl}
    (out / "decision.json").write_text(json.dumps(dec, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [{"test": k, "metric": v["metric"], "a": v["a"], "b": v["b"],
             "d_seed0": v["d"][0], "d_seed1": v["d"][1], "d_seed2": v["d"][2], "d_mean": v["d_mean"],
             "two_sigma": 2 * v["sigma"], "relative": rel[k], "passes": v["passes"]} for k, v in tests.items()]
    stage0.write_csv(out / "comparison.csv", rows)
    print(json.dumps(dec, ensure_ascii=False, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["data", "train", "compare"])
    p.add_argument("--date", required=True)
    p.add_argument("--arm", choices=list(ARMS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--prereg-commit", default="")
    a = p.parse_args()
    if a.command == "train" and not a.arm:
        p.error("train needs --arm")
    {"data": cmd_data, "train": cmd_train, "compare": cmd_compare}[a.command](a)


if __name__ == "__main__":
    main()
