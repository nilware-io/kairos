# SPDX-License-Identifier: MIT
"""Stage 1b: the semantic time test, with real human reading times.

prototypo.md line 116: «Δύο δοκιμές χρόνου: η δομική ... και η σημασιολογική με
ανθρώπινη ομιλία». Stage 1 is the structural test (synthetic times). Here the
times are word alignments of LibriSpeech (read audiobooks, CC BY 4.0), made
with the Montreal Forced Aligner. The transcripts are lower-cased and carry no
punctuation, so phrase and sentence boundaries are visible only in the timing.

Same model, position encoding, head and training code as Stage 1 (stage1.py).
Arms: index, time, and time_shuffled (the silences of each segment permuted
among its word boundaries; word durations kept).

Subcommands: data, baselines, oracle, train, compare.
Pre-registration: runs/<date>/stage1b/prereg.md.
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
import torch.nn.functional as F

import stage0
import stage1
import timing
from metrics import orthonormality

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("KAIROS_CACHE_1B", Path.home() / ".cache" / "kairos" / "stage1b"))
ALIGN = Path(os.environ.get("KAIROS_LIBRISPEECH_ALIGN",
                            Path.home() / ".cache" / "kairos" / "librispeech-alignments" / "holger" / "LibriSpeech"))
ALIGN_SOURCE = {"repo": "Holger1997/LibriSpeech-Alignments", "revision": "89e76f7abc5f43123505452b253a995713377be0",
                "origin": "https://github.com/CorentinJ/librispeech-alignments (MFA word alignments of LibriSpeech)"}
TRAIN_SETS = ["train-clean-100", "train-clean-360", "train-other-500"]
VALID_SETS = ["dev-clean", "dev-other", "test-clean", "test-other"]
PASSES = 3
PAUSE_S = 0.30      # a silence of at least this long is a pause
LONG_S = 1.00       # a long silence
# gap classes after a word (reporting only; the model never sees them as text)
GAP_NAMES = ["none", "short", "pause", "utterance"]
STAGE = "stage1b"
ARMS = ("index", "time", "time_shuffled")


# ---------------------------------------------------------------- data

SKIPPED = {"files": 0, "lines": 0}


def read_chapter(path):
    """Utterances of one chapter in order: list of [(word or "", start, end)].
    Malformed lines (not three fields, or words and times of unequal length)
    are skipped and counted."""
    utts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(" ", 2)
        if len(parts) != 3:
            SKIPPED["lines"] += 1
            continue
        uid, words, ends = parts
        words = words.strip('"').split(",")
        try:
            ends = [float(x) for x in ends.strip().strip('"').split(",")]
        except ValueError:
            SKIPPED["lines"] += 1
            continue
        if len(words) != len(ends) or not uid.startswith(path.name.split(".")[0] + "-"):
            SKIPPED["lines"] += 1
            continue
        items, start = [], 0.0
        for w, e in zip(words, ends):
            items.append((w.lower(), start, e))
            start = e
        utts.append((uid, items))
    utts.sort(key=lambda u: u[0])
    return utts


def chapter_words(utts):
    """Words of a chapter on one clock: (word, onset, end, gap_after, cls_after).
    Between utterances the clock advances by the trailing silence of one and
    the leading silence of the next (the audio between them is not known)."""
    out, clock = [], 0.0
    for ui, (_, items) in enumerate(utts):
        for w, s, e in items:
            if w:
                out.append([w, clock + s, clock + e, 0.0, 0, ui])
        clock += items[-1][2]
    for i in range(len(out) - 1):
        gap = out[i + 1][1] - out[i][2]
        out[i][3] = max(gap, 0.0)
        if out[i + 1][5] != out[i][5]:
            out[i][4] = 3
        elif gap >= PAUSE_S:
            out[i][4] = 2
        elif gap > 1e-6:
            out[i][4] = 1
    return out


def segments(words, tok, keep):
    """Cut a chapter into consecutive segments of at most `keep` units, at
    utterance boundaries when possible."""
    segs, cur, cur_units = [], [], 0
    n_units = [len(tok(" " + w[0])["input_ids"]) for w in words]
    for i, w in enumerate(words):
        boundary = i == 0 or words[i - 1][5] != w[5]
        if cur and (cur_units + n_units[i] > keep or (boundary and cur_units > keep * 0.8)):
            segs.append(cur)
            cur, cur_units = [], 0
        cur.append(w)
        cur_units += n_units[i]
    if cur:
        segs.append(cur)
    return segs


def shuffle_gaps(seg, rng):
    """Same words and durations; the silences after words are permuted."""
    gaps = [w[3] for w in seg[:-1]]
    cls = [w[4] for w in seg[:-1]]
    order = list(range(len(gaps)))
    rng.shuffle(order)
    out, t = [], seg[0][1]
    for i, w in enumerate(seg):
        dur = w[2] - w[1]
        g, c = (gaps[order[i]], cls[order[i]]) if i < len(seg) - 1 else (0.0, 0)
        out.append([w[0], t, t + dur, g, c, w[5]])
        t += dur + g
    return out


def build_real(segs, tok):
    """Same tensor layout as stage1.build, from real word times."""
    keep = stage1.CONTEXT - 2
    T = torch.tensor
    ids, tau, uflag, u_off = [], [], [], [0]
    hp, hd, hcls, hlong, hidx, hsyl, hlet, h_off = [], [], [], [], [], [], [], [0]
    ties = 0
    for i0 in range(0, len(segs), 2000):
        chunk = segs[i0:i0 + 2000]
        texts = [" ".join(w[0] for w in seg) for seg in chunk]
        enc = tok(texts, return_offsets_mapping=True)
        for j, (seg, text) in enumerate(zip(chunk, texts)):
            spans = timing.word_spans(text)
            assert len(spans) == len(seg)
            t0 = seg[0][1]
            onset = [w[1] - t0 for w in seg]
            own = timing.unit_owners(text, enc["offset_mapping"][j], spans)
            t = timing.unit_times(own, onset)
            n = min(len(own), keep)
            ties += sum(t[i] <= t[i - 1] for i in range(1, n))
            ids.extend(enc["input_ids"][j][:n])
            tau.extend(t[:n])
            for o in own[:n]:
                if o == 0:
                    uflag.append(0)
                else:
                    c, g = seg[o - 1][4], seg[o - 1][3]
                    uflag.append(2 if (c == 3 or g >= LONG_S) else 1 if g >= PAUSE_S else 0)
            u_off.append(len(ids))
            last = {}
            for i, o in enumerate(own[:n]):
                last[o] = i
            for w in range(len(seg) - 1):
                if w in last and last[w] + 1 < n:
                    hp.append(last[w])
                    hd.append(onset[w + 1] - onset[w])
                    hcls.append(seg[w][4])
                    hlong.append(int(seg[w][3] >= LONG_S))
                    hidx.append(w)
                    hsyl.append(timing.syllables(seg[w][0]))
                    hlet.append(timing.letters(seg[w][0]))
            h_off.append(len(hp))
    zeros = T([0.0] * len(hp), dtype=torch.float64)
    return {
        "ids": T(ids, dtype=torch.int32), "tau": T(tau, dtype=torch.float64),
        "uflag": T(uflag, dtype=torch.int8), "u_off": T(u_off, dtype=torch.int64),
        "hpos": T(hp, dtype=torch.int32), "hdelta": T(hd, dtype=torch.float64),
        "hcls": T(hcls, dtype=torch.int8), "hlong": T(hlong, dtype=torch.int8),
        "hidx": T(hidx, dtype=torch.int32), "hsyl": T(hsyl, dtype=torch.int16),
        "hlet": T(hlet, dtype=torch.int16), "hrate": zeros, "hps": zeros,
        "h_off": T(h_off, dtype=torch.int64), "ties": ties,
    }


def load_split(names, tok):
    segs, chapters = [], 0
    for name in names:
        for path in sorted((ALIGN / name).glob("*/*/*.alignment.txt")):
            # the mirror holds stray copies under wrong names in one folder
            if path.name != f"{path.parent.parent.name}-{path.parent.name}.alignment.txt":
                SKIPPED["files"] += 1
                continue
            words = chapter_words(read_chapter(path))
            if len(words) < 2:
                continue
            chapters += 1
            segs += segments(words, tok, stage1.CONTEXT - 2)
    return segs, chapters


def cmd_data(a):
    tok = stage1.tokenizer()
    t0 = time.time()
    tr, ch_tr = load_split(TRAIN_SETS, tok)
    va, ch_va = load_split(VALID_SETS, tok)
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, segs in (("train", tr), ("valid", va)):
        d = build_real(segs, tok)
        torch.save(d, CACHE / f"{name}.pt")
        rng = random.Random(f"{timing.DATA_SEED}:shuffle:{name}")
        ds = build_real([shuffle_gaps(s, rng) for s in segs], tok)
        assert torch.equal(ds["ids"], d["ids"]) and torch.equal(ds["u_off"], d["u_off"])
        torch.save(ds, CACHE / f"{name}_shuffled.pt")
        cls = d["hcls"].long()
        n_words = sum(len(s) for s in segs)
        dur = sum(s[-1][2] - s[0][1] for s in segs)
        out[name] = {"segments": len(segs), "words": n_words, "units": int(d["u_off"][-1]),
                     "heads": len(d["hpos"]), "hours": dur / 3600, "units_per_second": int(d["u_off"][-1]) / dur,
                     "tied_unit_times": d["ties"],
                     "gap_class_fraction": {GAP_NAMES[c]: float((cls == c).double().mean()) for c in range(4)},
                     "long_silences": int(d["hlong"].sum()),
                     "interval_s": {"mean": float(d["hdelta"].mean()), "median": float(d["hdelta"].median()),
                                    "min": float(d["hdelta"].min()), "max": float(d["hdelta"].max())}}
    out["chapters"] = {"train": ch_tr, "valid": ch_va}
    out["skipped"] = dict(SKIPPED)
    out["sources"] = {"alignments": ALIGN_SOURCE, "train_sets": TRAIN_SETS, "valid_sets": VALID_SETS,
                      "speakers": "LibriSpeech splits have disjoint speakers"}
    out["settings"] = {"pause_s": PAUSE_S, "long_s": LONG_S, "C_T": stage1.C_T, "context": stage1.CONTEXT}
    out["wall_seconds"] = round(time.time() - t0, 1)
    od = out_dir(a.date)
    (od / "data_manifest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def out_dir(date):
    d = HERE / "runs" / date / STAGE
    d.mkdir(parents=True, exist_ok=True)
    return d


def load(name):
    return torch.load(CACHE / f"{name}.pt", weights_only=False)


def data_for(arm, split):
    return load(f"{split}_shuffled" if arm == "time_shuffled" else split)


def pos_arm(arm):
    return "time" if arm.startswith("time") else arm


# ---------------------------------------------------------------- baselines (text only)

def cmd_baselines(a):
    dt, dv = load("train"), load("valid")
    y = dv["hdelta"]

    def X(d):
        return torch.stack([torch.ones_like(d["hdelta"]), d["hsyl"].double(), d["hlet"].double()], 1)
    beta = torch.linalg.lstsq(X(dt), dt["hdelta"][:, None]).solution[:, 0]
    key_t, key_v = dt["hsyl"].clamp(max=6).long(), dv["hsyl"].clamp(max=6).long()
    med = torch.tensor([float(dt["hdelta"][key_t == k].median()) for k in range(7)], dtype=torch.float64)
    b3 = med[key_v]
    h = torch.empty_like(y)
    off, ratio, b3l = dv["h_off"].tolist(), (y / b3).tolist(), b3.tolist()
    for s in range(len(off) - 1):
        past = []
        for i in range(off[s], off[s + 1]):
            h[i] = b3l[i] * (statistics.median(past) if past else 1.0)
            past.append(ratio[i])
    preds = {"B1_mean": torch.full_like(y, float(dt["hdelta"].mean())),
             "B1m_median": torch.full_like(y, float(dt["hdelta"].median())),
             "B2_ols": X(dv) @ beta, "B3_table": b3, "H_tracker": h}
    rows = [{"stage": "1b", "control": "baseline", "model": "none", "seed": "", "metric": f"timing_mae_ms:{k}",
             "value": float((p - y).abs().mean()) * 1000, "unit": "ms", "n": len(y)} for k, p in preds.items()]
    best = min(r["value"] for r in rows if r["metric"].split(":")[1] in ("B1_mean", "B1m_median", "B2_ols", "B3_table"))
    rows.append({"stage": "1b", "control": "baseline", "model": "none", "seed": "", "metric": "best_plain_ms",
                 "value": best, "unit": "ms", "n": len(y)})
    stage0.write_csv(out_dir(a.date) / "baselines.csv", rows)
    for r in rows:
        print(f'{r["metric"]:28} {r["value"]:.3f}')


# ---------------------------------------------------------------- oracle

def cmd_oracle(a):
    stage1.CACHE = CACHE
    stage1.out_dir = out_dir
    stage1.cmd_oracle(a, stage="1b")


# ---------------------------------------------------------------- train

def batches_for(d, seed):
    n = len(d["u_off"]) - 1
    out = []
    for p in range(PASSES):
        g = torch.Generator().manual_seed(1000 * seed + p)
        order = torch.randperm(n, generator=g).tolist()
        bs = []
        for c in range(0, n, stage1.POOL_CHUNK):
            bs += stage1.token_batches(d, order[c:c + stage1.POOL_CHUNK], stage1.TOKEN_BUDGET)
        random.Random(1000 * seed + p).shuffle(bs)
        out += bs
    return out


def cmd_train(a):
    torch.manual_seed(a.seed)
    device = "cuda"
    tok = stage1.tokenizer()
    pre = stage0.prefix(tok)
    pa = pos_arm(a.arm)
    dt, dv = data_for(a.arm, "train"), load("valid")      # evaluation always on the real times
    dt_real = load("train")
    model = stage1.Model(stage1.base_model(), pa).to(device)
    params = sum(p.numel() for p in model.parameters())
    out = out_dir(a.date)
    tag = f"{a.arm}_seed{a.seed}"
    t0 = time.time()
    step0 = stage1.evaluate(model, dv, pa, pre, device)
    print(f"step 0: ppl {step0['ppl']:.4f} N {step0['N']} mae {step0['mae_ms']:.1f} ms", flush=True)
    batches = batches_for(dt_real, a.seed)   # same batches for every arm
    if a.max_steps:
        batches = batches[:a.max_steps]
    steps = len(batches)
    opt = torch.optim.AdamW(model.parameters(), lr=stage1.LR, betas=stage1.BETAS, eps=1e-8, weight_decay=0.0)
    W = stage1.WARMUP
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / W if s < W else 0.5 * (1 + math.cos(math.pi * (s - W) / max(1, steps - W))))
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
    CACHE.mkdir(parents=True, exist_ok=True)
    ckpt = CACHE / f"ckpt_{tag}.pt"
    torch.save(model.state_dict(), ckpt)
    common = {"stage": "1b", "control": a.arm, "model": stage1.MODEL_ID, "seed": a.seed}
    rows = []

    def add(metric, value, unit="", n=""):
        rows.append({**common, "metric": metric, "value": value, "unit": unit, "n": n})
    for name, r in (("step0", step0), ("final", final)):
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
    names = dict(zip(timing.CLASS_NAMES, GAP_NAMES))
    for k, (v, n) in final["mae_by"].items():
        if k.startswith("class:") and k[6:] in names:
            k = "gap:" + names[k[6:]]
        add(f"final:timing_mae_ms:{k}", "" if v is None else v, "ms", n)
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
        "id": f"{a.date}/{STAGE}/{tag}", "article": "T00 (v0, σημασιολογική δοκιμή χρόνου)", "arm": a.arm,
        "seed": a.seed, "prereg_commit": a.prereg_commit, "passes": PASSES, "steps": steps, "parameters": params,
        "data": {"alignments": ALIGN_SOURCE, "train_sets": TRAIN_SETS, "valid_sets": VALID_SETS},
        "init_fit": {"relative_residual": model.fit_residual, "columns": model.fit_cols},
        "results": {"step0": {k: v for k, v in step0.items() if k != "mae_by"},
                    "final": {k: v for k, v in final.items() if k != "mae_by"},
                    "orthonormality_total_error": ortho["total_error"]},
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
    orc = {r["metric"]: float(r["value"]) for r in csv.DictReader(open(out / "oracle.csv", encoding="utf-8"))}
    base = {r["metric"]: float(r["value"]) for r in csv.DictReader(open(out / "baselines.csv", encoding="utf-8"))}

    def paired(m, a_, b_):
        """d_s = value(a_) - value(b_); returns d, mean, 2-sigma, passes (all d_s > 0, mean > 2 sigma)."""
        va = [S[(a_, s)][m] for s in seeds]
        vb = [S[(b_, s)][m] for s in seeds]
        d = [x - y for x, y in zip(va, vb)]
        sigma = max(statistics.stdev(va), statistics.stdev(vb))
        mean = statistics.fmean(d)
        return {"a": a_, "b": b_, "metric": m, "values_a": va, "values_b": vb, "d": d, "d_mean": mean,
                "sigma": sigma, "passes": mean > 0 and mean > 2 * sigma and all(x > 0 for x in d)}
    G = orc["oracle_gain_G"]
    tests = {
        # primary (semantic): nats per unit, lower is better -> index - time > 0
        "P1_nats_index_minus_time": paired("final:validation_nats_per_unit", "index", "time"),
        "P2_nats_after_pause_index_minus_time": paired("final:nats:after_pause", "index", "time"),
        "P3_nats_after_long_index_minus_time": paired("final:nats:after_long_silence", "index", "time"),
        # placement of the silences: shuffled - time > 0
        "S1_nats_shuffled_minus_time": paired("final:validation_nats_per_unit", "time_shuffled", "time"),
        "S2_nats_after_pause_shuffled_minus_time": paired("final:nats:after_pause", "time_shuffled", "time"),
        # structural, on real times
        "T1_mae_index_minus_time": paired("final:timing_mae_ms", "index", "time"),
    }
    rel = {k: v["d_mean"] / statistics.fmean(v["values_a"]) for k, v in tests.items()}
    ppl = {arm: statistics.fmean(math.exp(S[(arm, s)]["final:validation_nats_per_unit"]) for s in seeds) for arm in ARMS}
    if G < 0.01:
        verdict = "μη ελέγξιμο: το μαντείο δεν δείχνει πληροφορία στον χρόνο (G < 1%)"
    elif tests["P1_nats_index_minus_time"]["passes"]:
        verdict = ("η βασική υπόθεση στηρίζεται: ο πραγματικός χρόνος ως θέση μειώνει την έκπληξη"
                   + ("· και η θέση των σιωπών μετρά" if tests["S1_nats_shuffled_minus_time"]["passes"]
                      else "· αλλά οι ανακατεμένες σιωπές δεν υστερούν σημαντικά"))
    else:
        verdict = "η βασική υπόθεση δεν στηρίζεται σε αυτή τη ρύθμιση"
    dec = {"verdict": verdict, "oracle_gain_G": G, "tests": tests, "relative_gain": rel,
           "mean_perplexity": ppl, "baselines_ms": base}
    (out / "decision.json").write_text(json.dumps(dec, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [{"test": k, "metric": v["metric"], "a": v["a"], "b": v["b"],
             "d_seed0": v["d"][0], "d_seed1": v["d"][1], "d_seed2": v["d"][2], "d_mean": v["d_mean"],
             "two_sigma": 2 * v["sigma"], "relative": rel[k], "passes": v["passes"]} for k, v in tests.items()]
    stage0.write_csv(out / "comparison.csv", rows)
    print(json.dumps(dec, ensure_ascii=False, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["data", "baselines", "oracle", "train", "compare"])
    p.add_argument("--date", required=True)
    p.add_argument("--arm", choices=list(ARMS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--prereg-commit", default="")
    a = p.parse_args()
    {"data": cmd_data, "baselines": cmd_baselines, "oracle": cmd_oracle,
     "train": cmd_train, "compare": cmd_compare}[a.command](a)


if __name__ == "__main__":
    main()
