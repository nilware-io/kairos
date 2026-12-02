# SPDX-License-Identifier: MIT
"""Stage 2: two clocks. Order and time together, not one instead of the other.

Stage 1 and 1b put time *in place of* the index. Time then blurs the order of
the units inside a word (they are 10 ms apart) and costs perplexity, which can
hide any information the timing brings. Here the input is

    wte(ids) + PE_index(i) + PE_time(2 + C_T * tau)

PE_index is the Stage 1 index encoding (SinPos fitted to wpe). PE_time is a
second SinPos whose projection starts at zero, so at step 0 the dual model *is*
the index model, and it can only add what the timing carries.

Data: the Stage 1b LibriSpeech segments (same cache, same batches per seed).
Arms:
  index          the Stage 1b index arm, re-run with this code
  dual           two clocks, real times
  dual_shuffled  two clocks, silences shuffled within each segment (train and
                 its own evaluation); also evaluated on the real times
Oracle v2: a frozen, domain-adapted model (1b index, seed 0) with a residual
adapter at word ends, with and without the interval octile.

Subcommands: oracle, train, compare. Pre-registration: runs/<date>/stage2/prereg.md.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import stage0
import stage1
import stage1b
from metrics import orthonormality

HERE = Path(__file__).resolve().parent
STAGE = "stage2"
ARMS = ("index", "dual", "dual_shuffled")
ORACLE_ROWS = 3_000_000          # word ends from the training split (first rows in segment order)
ORACLE_EPOCHS = 2
ORACLE_LR = 1e-3
ORACLE_BATCH = 8192


def out_dir(date):
    d = HERE / "runs" / date / STAGE
    d.mkdir(parents=True, exist_ok=True)
    return d


class Dual(stage1.Model):
    """The index model plus a time clock whose projection starts at zero."""

    def __init__(self, base):
        super().__init__(base, "index")
        self.tpos = stage1.SinPos(base.config.hidden_size)
        nn.init.zeros_(self.tpos.proj.weight)

    def hidden(self, ids, mask, x):
        # x carries the time positions (make_batch with arm "time"); the index
        # positions are 0..W-1 for every right-padded row, as in the index arm
        xi = torch.arange(ids.shape[1], device=ids.device, dtype=torch.float64).expand(ids.shape[0], -1)
        emb = self.base.transformer.wte(ids) + self.pos(xi) + self.tpos(x)
        return self.base.transformer(inputs_embeds=emb, attention_mask=mask).last_hidden_state


def build(arm):
    """Model and the positions arm that make_batch/evaluate must use."""
    if arm == "index":
        return stage1.Model(stage1.base_model(), "index"), "index"
    return Dual(stage1.base_model()), "time"


def train_data(arm):
    return stage1b.load("train_shuffled" if arm == "dual_shuffled" else "train")


# ---------------------------------------------------------------- oracle v2

class Adapter(nn.Module):
    """h' = h + h A + [octile terms]; logits = h' W^T + b + [octile bias]. All zero at start."""

    def __init__(self, d, vocab, octiles):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(d, d))
        self.b = nn.Parameter(torch.zeros(vocab))
        self.octiles = octiles
        if octiles:
            self.Ak = nn.Parameter(torch.zeros(octiles, d, d))
            self.ek = nn.Parameter(torch.zeros(octiles, d))
            self.bk = nn.Parameter(torch.zeros(octiles, vocab))

    def forward(self, h, W, k):
        x = h + h @ self.A
        logit_b = self.b
        if self.octiles:
            x = x + torch.einsum("nd,nde->ne", h, self.Ak[k]) + self.ek[k]
            logit_b = logit_b + self.bk[k]
        return x @ W.T + logit_b


def cmd_oracle(a):
    device = "cuda"
    tok = stage1.tokenizer()
    pre = stage0.prefix(tok)
    ckpt = stage1b.CACHE / "ckpt_index_seed0.pt"
    model = stage1.Model(stage1.base_model(), "index")
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dt, dv = stage1b.load("train"), stage1b.load("valid")
    # enough segments for ORACLE_ROWS word ends
    cum = dt["h_off"].long()
    n_seg = int(torch.searchsorted(cum, torch.tensor(ORACLE_ROWS)).item())
    n_seg = min(max(n_seg, 1), len(dt["u_off"]) - 1)
    with torch.no_grad():
        Ht, Yt, Dt = stage1.collect(model, dt, n_seg, pre, device)
        Hv, Yv, Dv = stage1.collect(model, dv, len(dv["u_off"]) - 1, pre, device)
    edges = torch.quantile(Dt.float()[:1_000_000], torch.tensor([i / 8 for i in range(1, 8)])).double()
    bt, bv = torch.bucketize(Dt, edges), torch.bucketize(Dv, edges)
    W = model.base.lm_head.weight
    res = {}
    with torch.no_grad():
        res["frozen"] = sum(float(F.cross_entropy(Hv[i:i + 8192].to(device) @ W.T, Yv[i:i + 8192].to(device),
                                                  reduction="sum")) for i in range(0, len(Hv), 8192)) / len(Hv)
    for name, octs in (("comparator", 0), ("oracle", 8)):
        torch.manual_seed(0)
        ad = Adapter(W.shape[1], W.shape[0], octs).to(device)
        opt = torch.optim.Adam(ad.parameters(), lr=ORACLE_LR)
        for ep in range(ORACLE_EPOCHS):
            perm = torch.randperm(len(Ht), generator=torch.Generator().manual_seed(ep))
            for i in range(0, len(perm), ORACLE_BATCH):
                j = perm[i:i + ORACLE_BATCH]
                loss = F.cross_entropy(ad(Ht[j].to(device), W, bt[j].to(device)), Yt[j].to(device))
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            tot = sum(float(F.cross_entropy(ad(Hv[i:i + 8192].to(device), W, bv[i:i + 8192].to(device)),
                                            Yv[i:i + 8192].to(device), reduction="sum"))
                      for i in range(0, len(Hv), 8192))
        res[name] = tot / len(Hv)
        print(name, res[name], flush=True)
    G = (res["comparator"] - res["oracle"]) / res["comparator"]
    common = {"stage": 2, "control": "oracle_v2", "model": stage1.MODEL_ID, "seed": 0}
    rows = [{**common, "metric": f"nats_at_word_end:{k}", "value": v, "unit": "nat", "n": len(Hv)} for k, v in res.items()]
    rows.append({**common, "metric": "oracle_gain_G2", "value": G, "unit": "", "n": len(Hv)})
    rows.append({**common, "metric": "train_rows", "value": len(Ht), "unit": "", "n": n_seg})
    rows.append({**common, "metric": "frozen_checkpoint_sha256", "value": stage0.sha256(ckpt), "unit": "", "n": ""})
    stage0.write_csv(out_dir(a.date) / "oracle.csv", rows)
    for r in rows:
        print(f'{r["metric"]:34} {r["value"]}')


# ---------------------------------------------------------------- train

def summary_rows(common, step0, final, extra):
    rows = []

    def add(metric, value, unit="", n=""):
        rows.append({**common, "metric": metric, "value": value, "unit": unit, "n": n})
    for name, r in (("step0", step0), ("final", final), *extra):
        add(f"{name}:validation_perplexity", r["ppl"], "per unit", r["N"])
        add(f"{name}:validation_nats_per_unit", r["nats"], "nat", r["N"])
        add(f"{name}:timing_mae_ms", r["mae_ms"], "ms", r["heads"])
        for sl, v in r["slices"].items():
            add(f"{name}:perplexity:{sl}", v["ppl"], "per unit", v["n"])
            add(f"{name}:nats:{sl}", v["nats"], "nat", v["n"])
    add("final:timing_median_ae_ms", final["median_ae_ms"], "ms", final["heads"])
    add("final:head_nll", final["head_nll"], "nat", final["heads"])
    add("final:cover50", final["cover50"], "", final["heads"])
    add("final:cover90", final["cover90"], "", final["heads"])
    return rows, add


def cmd_train(a):
    torch.manual_seed(a.seed)
    device = "cuda"
    tok = stage1.tokenizer()
    pre = stage0.prefix(tok)
    model, pa = build(a.arm)
    model = model.to(device)
    dt = train_data(a.arm)
    dv = stage1b.load("valid")                         # real times
    dv_own = stage1b.load("valid_shuffled") if a.arm == "dual_shuffled" else None
    params = sum(p.numel() for p in model.parameters())
    out = out_dir(a.date)
    tag = f"{a.arm}_seed{a.seed}"
    t0 = time.time()
    step0 = stage1.evaluate(model, dv, pa, pre, device)
    print(f"step 0: ppl {step0['ppl']:.4f} N {step0['N']} mae {step0['mae_ms']:.1f} ms", flush=True)
    batches = stage1b.batches_for(stage1b.load("train"), a.seed)   # same batches for every arm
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
        b = stage1.make_batch(dt, bidx, pa, pre, device)
        nats, tlog, _ = stage1.forward(model, b)
        l_lm = nats.mean()
        l_t = F.cross_entropy(tlog.float(), stage1.bin_of(b["hd"]))
        loss = l_lm + stage1.LAMBDA_TIME * l_t
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), stage1.CLIP)
        opt.step()
        sched.step()
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        if step % stage1.CURVE_EVERY == 0 or step == steps:
            e = stage1.evaluate(model, dv, pa, pre, device, stories=min(stage1.CURVE_STORIES, len(dv["u_off"]) - 1))
            curve.append({"step": step, "train_lm_nats": float(l_lm.detach()), "train_time_nats": float(l_t.detach()),
                          "valid1000_ppl": e["ppl"], "valid1000_mae_ms": e["mae_ms"],
                          "seconds": round(time.time() - t_train, 1)})
            print(json.dumps(curve[-1]), flush=True)
    train_seconds = time.time() - t_train
    peak = torch.cuda.max_memory_reserved() / 2 ** 30
    if a.smoke:
        print(f"smoke: {steps} steps, {1000 * train_seconds / steps:.0f} ms/step, peak {peak:.2f} GiB")
        return
    final = stage1.evaluate(model, dv, pa, pre, device)
    extra = []
    if dv_own is not None:
        extra.append(("final_own", stage1.evaluate(model, dv_own, pa, pre, device)))
    tnorm = float(model.tpos.proj.weight.norm()) if hasattr(model, "tpos") else 0.0
    stage1b.CACHE.mkdir(parents=True, exist_ok=True)
    ckpt = stage1b.CACHE / f"ckpt_s2_{tag}.pt"
    torch.save(model.state_dict(), ckpt)
    common = {"stage": "2", "control": a.arm, "model": stage1.MODEL_ID, "seed": a.seed}
    rows, add = summary_rows(common, step0, final, extra)
    add("time_projection_norm", tnorm)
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
        "id": f"{a.date}/{STAGE}/{tag}", "article": "T00 (v0, δύο ρολόγια)", "arm": a.arm,
        "seed": a.seed, "prereg_commit": a.prereg_commit, "passes": stage1b.PASSES, "steps": steps,
        "parameters": params, "data": {"alignments": stage1b.ALIGN_SOURCE, "train_sets": stage1b.TRAIN_SETS,
                                       "valid_sets": stage1b.VALID_SETS},
        "init_fit": {"relative_residual": model.fit_residual, "columns": model.fit_cols},
        "results": {"step0": {k: v for k, v in step0.items() if k != "mae_by"},
                    "final": {k: v for k, v in final.items() if k != "mae_by"},
                    **{k: {kk: vv for kk, vv in v.items() if kk != "mae_by"} for k, v in extra},
                    "time_projection_norm": tnorm, "orthonormality_total_error": ortho["total_error"]},
        "checkpoint": {"path": str(ckpt), "sha256": stage0.sha256(ckpt)},
        "environment": {**stage0.environment(device), "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")},
        "wall_seconds": round(time.time() - t0, 1),
    }
    (out / f"record_{tag}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(record["results"]["final"], indent=1))


# ---------------------------------------------------------------- compare

def cmd_compare(a):
    out = out_dir(a.date)
    seeds = [0, 1, 2]
    S = {}
    for arm in ARMS:
        for s in seeds:
            with open(out / f"summary_{arm}_seed{s}.csv", encoding="utf-8") as f:
                S[(arm, s)] = {r["metric"]: float(r["value"]) if r["value"] != "" else None for r in csv.DictReader(f)}
    orc = {r["metric"]: r["value"] for r in csv.DictReader(open(out / "oracle.csv", encoding="utf-8"))}

    def paired(ma, a_, b_, mb=None):
        """d_s = m(a_) - m(b_); passes when all d_s > 0 and mean d > 2 sigma (Stage 1 rule)."""
        va = [S[(a_, s)][ma] for s in seeds]
        vb = [S[(b_, s)][mb or ma] for s in seeds]
        d = [x - y for x, y in zip(va, vb)]
        sigma = max(statistics.stdev(va), statistics.stdev(vb))
        mean = statistics.fmean(d)
        return {"a": a_, "b": b_, "metric": ma if mb is None else f"{ma} vs {mb}", "values_a": va, "values_b": vb,
                "d": d, "d_mean": mean, "sigma": sigma,
                "passes": mean > 0 and mean > 2 * sigma and all(x > 0 for x in d)}
    tests = {
        "P1_nats_index_minus_dual": paired("final:validation_nats_per_unit", "index", "dual"),
        "P2_nats_after_pause_index_minus_dual": paired("final:nats:after_pause", "index", "dual"),
        "P3_nats_after_long_index_minus_dual": paired("final:nats:after_long_silence", "index", "dual"),
        "S1_nats_shuffled_own_minus_dual": paired("final_own:validation_nats_per_unit", "dual_shuffled", "dual",
                                                  "final:validation_nats_per_unit"),
        "S2_nats_after_pause_shuffled_own_minus_dual": paired("final_own:nats:after_pause", "dual_shuffled", "dual",
                                                              "final:nats:after_pause"),
        "T1_mae_index_minus_dual": paired("final:timing_mae_ms", "index", "dual"),
    }
    rel = {k: v["d_mean"] / statistics.fmean(v["values_a"]) for k, v in tests.items()}
    # validity: dual at step 0 is the index model
    step0_gap = max(abs(S[("dual", s)]["step0:validation_nats_per_unit"] - S[("index", s)]["step0:validation_nats_per_unit"])
                    for s in seeds)
    p1, s1 = tests["P1_nats_index_minus_dual"]["passes"], tests["S1_nats_shuffled_own_minus_dual"]["passes"]
    if step0_gap > 1e-4:
        verdict = "άκυρο: το dual στο βήμα 0 δεν ταυτίζεται με το index"
    elif p1 and s1:
        verdict = "η βασική υπόθεση στηρίζεται: ο πραγματικός χρόνος, πάνω από τη σειρά, μειώνει την έκπληξη, και οι ανακατεμένες σιωπές όχι"
    elif p1:
        verdict = "αμφίσημο: το dual κερδίζει, αλλά δεν φαίνεται ότι το κέρδος έρχεται από τις πραγματικές σιωπές"
    else:
        verdict = "η βασική υπόθεση δεν στηρίζεται σε αυτή την κλίμακα: ο χρόνος πάνω από τη σειρά δεν μειώνει την έκπληξη"
    ppl = {arm: statistics.fmean(math.exp(S[(arm, s)]["final:validation_nats_per_unit"]) for s in seeds) for arm in ARMS}
    dec = {"verdict": verdict, "oracle_gain_G2": float(orc["oracle_gain_G2"]), "step0_max_gap_nats": step0_gap,
           "tests": tests, "relative_gain": rel, "mean_perplexity": ppl}
    (out / "decision.json").write_text(json.dumps(dec, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [{"test": k, "metric": v["metric"], "a": v["a"], "b": v["b"],
             "d_seed0": v["d"][0], "d_seed1": v["d"][1], "d_seed2": v["d"][2], "d_mean": v["d_mean"],
             "two_sigma": 2 * v["sigma"], "relative": rel[k], "passes": v["passes"]} for k, v in tests.items()]
    stage0.write_csv(out / "comparison.csv", rows)
    print(json.dumps(dec, ensure_ascii=False, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["oracle", "train", "compare"])
    p.add_argument("--date", required=True)
    p.add_argument("--arm", choices=list(ARMS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--prereg-commit", default="")
    a = p.parse_args()
    {"oracle": cmd_oracle, "train": cmd_train, "compare": cmd_compare}[a.command](a)


if __name__ == "__main__":
    main()
