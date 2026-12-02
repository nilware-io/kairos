# SPDX-License-Identifier: MIT
"""Stage 3: the listener hears *when* the next unit starts before it hears *what* it is.

Stages 1-2 never gave the model the start time of the unit it predicts, so the
silence before a word reached it only after that word was predicted. Here,
at position i the input also carries the interval to the next unit:

    wte(ids) + PE_index(i) + PE_time(x_i) + PE_gap(x_{i+1} - x_i)

PE_time and PE_gap start at zero, so every arm is the index model at step 0.
The time head would see its own target, so the timing loss is off (lambda = 0)
in every arm of this stage.

Arms (Stage 1b data, same batches per seed):
  index          lambda 0
  dual           two clocks (Stage 2) with lambda 0
  next           dual + the gap to the next unit, real times
  next_shuffled  the same with silences shuffled within each segment
                 (trained and evaluated on its own data; also on real times)
The unit-time convention (+10 ms per unit inside a word) makes the gap reveal
whether the next unit starts a word; that leaks equally into next and
next_shuffled, which differ only in where the silences fall.

Subcommands: train, compare. Pre-registration: runs/<date>/stage3/prereg.md.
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
import stage2
from metrics import orthonormality

HERE = Path(__file__).resolve().parent
STAGE = "stage3"
ARMS = ("index", "dual", "next", "next_shuffled")
LAMBDA = 0.0


def out_dir(date):
    d = HERE / "runs" / date / STAGE
    d.mkdir(parents=True, exist_ok=True)
    return d


class Next(stage2.Dual):
    """Dual plus the interval to the next unit's position (zero at start)."""

    def __init__(self, base):
        super().__init__(base)
        self.gpos = stage1.SinPos(base.config.hidden_size)
        nn.init.zeros_(self.gpos.proj.weight)

    def hidden(self, ids, mask, x):
        xi = torch.arange(ids.shape[1], device=ids.device, dtype=torch.float64).expand(ids.shape[0], -1)
        nxt = torch.cat([x[:, 1:], x[:, -1:]], 1)
        # the last real position of a padded row sees the padding (x = 0); that position is never scored
        gap = (nxt - x).clamp(min=0)
        emb = self.base.transformer.wte(ids) + self.pos(xi) + self.tpos(x) + self.gpos(gap)
        return self.base.transformer(inputs_embeds=emb, attention_mask=mask).last_hidden_state


def build(arm):
    if arm == "index":
        return stage1.Model(stage1.base_model(), "index"), "index"
    if arm == "dual":
        return stage2.Dual(stage1.base_model()), "time"
    return Next(stage1.base_model()), "time"


def data(arm, split):
    return stage1b.load(f"{split}_shuffled" if arm == "next_shuffled" else split)


def cmd_train(a):
    torch.manual_seed(a.seed)
    device = "cuda"
    tok = stage1.tokenizer()
    pre = stage0.prefix(tok)
    model, pa = build(a.arm)
    model = model.to(device)
    dt = data(a.arm, "train")
    dv = stage1b.load("valid")
    dv_own = stage1b.load("valid_shuffled") if a.arm == "next_shuffled" else None
    params = sum(p.numel() for p in model.parameters())
    out = out_dir(a.date)
    tag = f"{a.arm}_seed{a.seed}"
    t0 = time.time()
    step0 = stage1.evaluate(model, dv, pa, pre, device)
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
        b = stage1.make_batch(dt, bidx, pa, pre, device)
        nats, tlog, _ = stage1.forward(model, b)
        loss = nats.mean()
        if LAMBDA:
            loss = loss + LAMBDA * F.cross_entropy(tlog.float(), stage1.bin_of(b["hd"]))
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
            e = stage1.evaluate(model, dv_own if dv_own is not None else dv, pa, pre, device,
                                stories=min(stage1.CURVE_STORIES, len(dv["u_off"]) - 1))
            curve.append({"step": step, "train_lm_nats": float(loss.detach()), "valid1000_ppl": e["ppl"],
                          "seconds": round(time.time() - t_train, 1)})
            print(json.dumps(curve[-1]), flush=True)
    train_seconds = time.time() - t_train
    peak = torch.cuda.max_memory_reserved() / 2 ** 30
    if a.smoke:
        print(f"smoke: {steps} steps, {1000 * train_seconds / steps:.0f} ms/step, peak {peak:.2f} GiB")
        return
    final = stage1.evaluate(model, dv, pa, pre, device)
    extra = [("final_own", stage1.evaluate(model, dv_own, pa, pre, device))] if dv_own is not None else []
    norms = {k: float(getattr(model, k).proj.weight.norm()) for k in ("tpos", "gpos") if hasattr(model, k)}
    ckpt = stage1b.CACHE / f"ckpt_s3_{tag}.pt"
    torch.save(model.state_dict(), ckpt)
    common = {"stage": "3", "control": a.arm, "model": stage1.MODEL_ID, "seed": a.seed}
    rows, add = stage2.summary_rows(common, step0, final, extra)
    for k, v in norms.items():
        add(f"{k}_projection_norm", v)
    add("lambda_time", LAMBDA)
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
        "id": f"{a.date}/{STAGE}/{tag}", "article": "T00 (v0, χρόνος της επόμενης μονάδας)", "arm": a.arm,
        "seed": a.seed, "prereg_commit": a.prereg_commit, "passes": stage1b.PASSES, "steps": steps,
        "parameters": params, "lambda_time": LAMBDA,
        "data": {"alignments": stage1b.ALIGN_SOURCE, "train_sets": stage1b.TRAIN_SETS, "valid_sets": stage1b.VALID_SETS},
        "results": {"step0": {k: v for k, v in step0.items() if k != "mae_by"},
                    "final": {k: v for k, v in final.items() if k != "mae_by"},
                    **{k: {kk: vv for kk, vv in v.items() if kk != "mae_by"} for k, v in extra},
                    "projection_norms": norms, "orthonormality_total_error": ortho["total_error"]},
        "checkpoint": {"path": str(ckpt), "sha256": stage0.sha256(ckpt)},
        "environment": {**stage0.environment(device), "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")},
        "wall_seconds": round(time.time() - t0, 1),
    }
    (out / f"record_{tag}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(record["results"]["final"], indent=1))


def cmd_compare(a):
    out = out_dir(a.date)
    seeds = [0, 1, 2]
    S = {}
    for arm in ARMS:
        for s in seeds:
            with open(out / f"summary_{arm}_seed{s}.csv", encoding="utf-8") as f:
                S[(arm, s)] = {r["metric"]: float(r["value"]) if r["value"] != "" else None for r in csv.DictReader(f)}

    def paired(ma, a_, b_, mb=None):
        va = [S[(a_, s)][ma] for s in seeds]
        vb = [S[(b_, s)][mb or ma] for s in seeds]
        d = [x - y for x, y in zip(va, vb)]
        sigma = max(statistics.stdev(va), statistics.stdev(vb))
        mean = statistics.fmean(d)
        return {"a": a_, "b": b_, "metric": ma if mb is None else f"{ma} vs {mb}", "values_a": va, "values_b": vb,
                "d": d, "d_mean": mean, "sigma": sigma,
                "passes": mean > 0 and mean > 2 * sigma and all(x > 0 for x in d)}
    N = "final:validation_nats_per_unit"
    tests = {
        "N1_nats_next_shuffled_own_minus_next": paired("final_own:validation_nats_per_unit", "next_shuffled", "next", N),
        "N2_nats_index_minus_next": paired(N, "index", "next"),
        "N3_nats_after_pause_index_minus_next": paired("final:nats:after_pause", "index", "next"),
        "N4_nats_after_long_index_minus_next": paired("final:nats:after_long_silence", "index", "next"),
        "C1_nats_dual_minus_index": paired(N, "dual", "index"),
        "C2_nats_index_minus_dual": paired(N, "index", "dual"),
    }
    rel = {k: v["d_mean"] / statistics.fmean(v["values_a"]) for k, v in tests.items()}
    step0_gap = max(abs(S[(arm, s)]["step0:validation_nats_per_unit"] - S[("index", s)]["step0:validation_nats_per_unit"])
                    for arm in ARMS for s in seeds)
    if step0_gap > 1e-4:
        verdict = "άκυρο: κάποιος βραχίονας στο βήμα 0 δεν ταυτίζεται με το index"
    elif tests["N1_nats_next_shuffled_own_minus_next"]["passes"]:
        verdict = "η βασική υπόθεση στηρίζεται: όταν ακούγεται η σιωπή πριν από τη λέξη, οι πραγματικές σιωπές μειώνουν την έκπληξη σε σχέση με ανακατεμένες"
    else:
        verdict = "η βασική υπόθεση δεν στηρίζεται σε αυτή την κλίμακα: ούτε η σιωπή πριν από τη λέξη, ως είσοδος, μειώνει την έκπληξη"
    cost = ("εικασία κόστους κεφαλής διαψεύδεται: το dual με λ=0 είναι ακόμη χειρότερο από το index"
            if tests["C1_nats_dual_minus_index"]["passes"] else "εικασία κόστους κεφαλής δεν διαψεύδεται")
    ppl = {arm: statistics.fmean(math.exp(S[(arm, s)][N]) for s in seeds) for arm in ARMS}
    dec = {"verdict": verdict, "cost_conjecture": cost, "step0_max_gap_nats": step0_gap,
           "tests": tests, "relative_gain": rel, "mean_perplexity": ppl}
    (out / "decision.json").write_text(json.dumps(dec, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [{"test": k, "metric": v["metric"], "a": v["a"], "b": v["b"],
             "d_seed0": v["d"][0], "d_seed1": v["d"][1], "d_seed2": v["d"][2], "d_mean": v["d_mean"],
             "two_sigma": 2 * v["sigma"], "relative": rel[k], "passes": v["passes"]} for k, v in tests.items()]
    stage0.write_csv(out / "comparison.csv", rows)
    print(json.dumps(dec, ensure_ascii=False, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train", "compare"])
    p.add_argument("--date", required=True)
    p.add_argument("--arm", choices=list(ARMS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--prereg-commit", default="")
    a = p.parse_args()
    {"train": cmd_train, "compare": cmd_compare}[a.command](a)


if __name__ == "__main__":
    main()
