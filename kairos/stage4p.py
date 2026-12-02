# SPDX-License-Identifier: MIT
"""Stage 4Σ (stage4p): does the silence before a word still help when the text has punctuation?

Stage 3 found that real silences before a word, heard as input before the word,
lower its surprisal by 0.112 nat per unit against silences shuffled within the
segment. The LibriSpeech transcripts carry no punctuation, so the silences may
only be standing in for commas and full stops. Here the same Stage 3 arms run
twice on the same words and times: once on the bare transcripts, once on the
LibriSpeech-PC text (NVIDIA 2023, CC BY 4.0: the original punctuation and
capitals restored).

Arms (condition x model, same batches per seed within a condition):
  {nopunct, punct} x {index, next, next_shuffled, next_strat}
"next" is stage3.Next (index + time + gap to the next unit, lambda 0).
next_shuffled: silences permuted over the segment (Stage 3's N1).
next_strat: silences permuted only among words with the same written mark
after them (one of MARKS) and the same utterance-change
status. If silence were only a noisy copy of the punctuation, real and
stratified-shuffled silences would be exchangeable and next_strat would do as
well as next: the null of the primary test is zero.
Shuffles differ per seed and are the same in both conditions. Shuffled arms
train and are evaluated on their own data.

Words are matched utterance by utterance: an utterance is used only if the
words of its PC text, lower-cased and stripped of everything but letters and
inner apostrophes, equal the aligned words. Unused utterances break a chapter
into runs; each run is cut into segments like Stage 1b. Both conditions use
the very same segments, words, times and shuffles.

The primary metric is per word: the sum of the surprisal of the word's
content units (units with a letter or digit), so punctuation units are not
counted and both conditions score the same words.

Subcommands: data, train, compare. Pre-registration: runs/<date>/stage4p/prereg.md.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import csv
import json
import math
import random
import re
import statistics
import time
from pathlib import Path

import torch

import stage0
import stage1
import stage1b
import stage3
import stage3_probe
import timing

HERE = Path(__file__).resolve().parent
STAGE = "stage4p"
CACHE = Path(os.environ.get("KAIROS_CACHE_4P", Path.home() / ".cache" / "kairos" / "stage4p"))
PC_DIR = Path(os.environ.get("KAIROS_LIBRISPEECH_PC", Path.home() / ".cache" / "kairos" / "stage5" / "librispeech_pc" / "x"))
PC_SOURCE = {"name": "LibriSpeech-PC", "url": "https://www.openslr.org/145/", "file": "manifests.tar.gz",
             "sha256": "96d4eae2222b29b66437a21959252419bcd4762e5042e71e023790171054d1c0",
             "license": "CC BY 4.0 (NVIDIA)", "field": "text_raw"}
CONDS = ("nopunct", "punct")
MODELS = ("index", "next", "next_shuffled", "next_strat")
KINDS = ("shuffled", "strat")
ARMS = tuple(f"{c}_{m}" for c in CONDS for m in MODELS)
SEEDS = (0, 1, 2)
MARGIN = 16                 # segments are cut this many units short of the context, so neither text is truncated
CONTENT = re.compile(r"[A-Za-z0-9]")


def norm(t):
    return re.sub(r"[^a-z']", "", t.lower()).strip("'")


def display_words(text, aligned):
    """PC tokens mapped one to one onto the aligned words, or None. A token
    with nothing left after norm() (a dash, a lone quote) sticks to its
    neighbour, so every display word holds exactly one aligned word."""
    out, pend = [], ""
    for t in text.split():
        if norm(t):
            out.append(pend + t)
            pend = ""
        elif out:
            out[-1] += t
        else:
            pend += t
    if pend:
        if not out:
            return None
        out[-1] += pend
    return out if [norm(o) for o in out] == aligned else None


def read_pc(name):
    pc = {}
    with open(PC_DIR / f"{name}.json", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            pc[Path(r["audio_filepath"]).stem] = r[PC_SOURCE["field"]]
    return pc


def segments2(words, tok, keep):
    """stage1b.segments with the unit count of the longer of the two texts."""
    segs, cur, cur_units = [], [], 0
    n_units = [max(len(tok(" " + w[0])["input_ids"]), len(tok(" " + w[6])["input_ids"])) for w in words]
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


def load_split(names, tok, stats):
    """Segments of [word, onset, end, gap_after, cls_after, utt, display]."""
    segs = []
    for name in names:
        pc = read_pc(name)
        for path in sorted((stage1b.ALIGN / name).glob("*/*/*.alignment.txt")):
            if path.name != f"{path.parent.parent.name}-{path.parent.name}.alignment.txt":
                continue
            runs, cur = [], []
            for uid, items in stage1b.read_chapter(path):
                stats["utterances"] += 1
                aligned = [w for w, _, _ in items if w]
                disp = display_words(pc[uid], aligned) if uid in pc else None
                if uid not in pc:
                    stats["not_in_pc"] += 1
                elif disp is None:
                    stats["word_mismatch"] += 1
                if disp is None:
                    if cur:
                        runs.append(cur)
                    cur = []
                    continue
                stats["used"] += 1
                cur.append((uid, items, disp))
            if cur:
                runs.append(cur)
            for run in runs:
                words = stage1b.chapter_words([(u, it) for u, it, _ in run])
                disp = [d for _, _, ds in run for d in ds]
                assert len(disp) == len(words)
                if len(words) < 2:
                    continue
                stats["runs"] += 1
                for w, d in zip(words, disp):
                    w.append(d)
                segs += segments2(words, tok, stage1.CONTEXT - 2 - MARGIN)
    return segs


def as_cond(seg, cond):
    return [([w[6]] if cond == "punct" else [w[0]]) + w[1:6] for w in seg]


MARKS = ("none", "comma", "semicolon", "dash", "period", "exclamation", "question", "other")


def mark_class(display):
    """The written mark after a word, strongest first: question, exclamation,
    period (incl. ellipsis), dash, semicolon or colon, comma, other (quotes,
    brackets only) or none."""
    tail = re.sub(r"^.*[A-Za-z0-9]", "", display)
    for name, pat in (("question", r"\?"), ("exclamation", "!"), ("period", r"\.|\u2026"),
                      ("dash", r"-|\u2013|\u2014"), ("semicolon", "[;:]"), ("comma", ",")):
        if re.search(pat, tail):
            return name
    return "other" if tail.strip("'") else "none"


def permute_gaps(seg, strata, rng):
    """stage1b.shuffle_gaps, but the silence after a word moves only among words of the same stratum."""
    n = len(seg) - 1
    order = list(range(n))
    groups = {}
    for i in range(n):
        groups.setdefault(strata[i], []).append(i)
    for g in groups.values():
        p = g[:]
        rng.shuffle(p)
        for i, j in zip(g, p):
            order[i] = j
    out, t = [], seg[0][1]
    for i, w in enumerate(seg):
        dur = w[2] - w[1]
        g, c = (seg[order[i]][3], seg[order[i]][4]) if i < n else (0.0, 0)
        out.append([w[0], t, t + dur, g, c, w[5], w[6]])
        t += dur + g
    return out


def shuffled(segs, name, seed, kind):
    """kind "shuffled": silences permuted over the whole segment (Stage 3).
    kind "strat": permuted only among words with the same written mark after them
    and the same utterance-change status, so the link mark <-> silence is kept.
    The permutation depends on the split, the seed and the kind, never on the condition."""
    rng = random.Random(f"{timing.DATA_SEED}:{kind}4p:{name}:{seed}")
    out = []
    for seg in segs:
        if kind == "shuffled":
            strata = [0] * (len(seg) - 1)
        else:
            strata = [(mark_class(w[6]), w[4] == 3) for w in seg[:-1]]
        out.append(permute_gaps(seg, strata, rng))
    return out


def unit_meta(segs, tok, cond):
    """Per unit: global word id, content flag, class and gap of the silence before its word."""
    keep = stage1.CONTEXT - 2
    wid, content, cls_b, gap_b, first = [], [], [], [], []
    base = 0
    for seg in segs:
        text = " ".join(w[0] for w in as_cond(seg, cond))
        enc = tok(text, return_offsets_mapping=True)
        own = timing.unit_owners(text, enc["offset_mapping"], timing.word_spans(text))
        assert len(own) <= keep, "segment truncated"
        prev = -1
        for (a, b), o in zip(enc["offset_mapping"], own):
            wid.append(base + o)
            content.append(bool(CONTENT.search(text[a:b])))
            cls_b.append(seg[o - 1][4] if o > 0 else -1)
            gap_b.append(seg[o - 1][3] if o > 0 else float("nan"))
            first.append(o != prev)
            prev = o
        base += len(seg)
    T = torch.tensor
    return {"wid": T(wid, dtype=torch.int64), "content": T(content), "cls_before": T(cls_b, dtype=torch.int8),
            "gap_before": T(gap_b, dtype=torch.float64), "first": T(first), "words": base}


def cmd_data(a):
    tok = stage1.tokenizer()
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {"source": PC_SOURCE, "alignments": stage1b.ALIGN_SOURCE, "margin_units": MARGIN}
    for name, sets in (("train", stage1b.TRAIN_SETS), ("valid", stage1b.VALID_SETS)):
        stats = {"utterances": 0, "not_in_pc": 0, "word_mismatch": 0, "used": 0, "runs": 0}
        segs = load_split(sets, tok, stats)
        info = {**stats, "segments": len(segs), "words": sum(map(len, segs)),
                "hours": sum(s[-1][2] - s[0][1] for s in segs) / 3600}
        for cond in CONDS:
            d = stage1b.build_real([as_cond(s, cond) for s in segs], tok)
            full = [len(x) for x in tok([" ".join(w[0] for w in as_cond(s, cond)) for s in segs])["input_ids"]]
            assert (d["u_off"][1:] - d["u_off"][:-1]).tolist() == full, "a segment was truncated"
            torch.save(d, CACHE / f"{name}_{cond}.pt")
            for kind in KINDS:
                for seed in SEEDS:
                    ds = stage1b.build_real([as_cond(s, cond) for s in shuffled(segs, name, seed, kind)], tok)
                    assert torch.equal(d["ids"], ds["ids"]) and torch.equal(d["u_off"], ds["u_off"])
                    torch.save(ds, CACHE / f"{name}_{cond}_{kind}_s{seed}.pt")
            info[cond] = {"units": int(d["u_off"][-1]), "ties": d["ties"]}
            if name == "valid":
                m = unit_meta(segs, tok, cond)
                assert len(m["wid"]) == int(d["u_off"][-1]) and m["words"] == info["words"]
                torch.save(m, CACHE / f"valid_{cond}_meta.pt")
                info[cond]["content_units"] = int(m["content"].sum())
        # punctuation after words, and how often an utterance change follows a sentence-final mark
        marks, utt_end, utt_end_final = {}, 0, 0
        for seg in segs:
            for w in seg:
                tail = re.sub(r"[A-Za-z0-9']+$", "", re.sub(r"^.*[A-Za-z0-9]", "", w[6]))
                key = tail or "none"
                marks[key] = marks.get(key, 0) + 1
                if w[4] == 3:
                    utt_end += 1
                    utt_end_final += bool(re.search(r"[.!?]", tail))
        info["mark_class_after_word"] = {}
        for seg in segs:
            for w in seg[:-1]:
                k = f"{mark_class(w[6])}{'+utt' if w[4] == 3 else ''}"
                info["mark_class_after_word"][k] = info["mark_class_after_word"].get(k, 0) + 1
        info["mark_after_word"] = dict(sorted(marks.items(), key=lambda kv: -kv[1])[:15])
        info["utterance_changes"] = utt_end
        info["utterance_changes_after_sentence_mark"] = utt_end_final
        out[name] = info
        print(name, json.dumps(info, ensure_ascii=False), flush=True)
    out["wall_seconds"] = round(time.time() - t0, 1)
    (out_dir(a.date) / "data_manifest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def out_dir(date):
    d = HERE / "runs" / date / STAGE
    d.mkdir(parents=True, exist_ok=True)
    return d


def load(name):
    return torch.load(CACHE / f"{name}.pt", weights_only=False)


def split_arm(arm):
    cond, model = arm.split("_", 1)
    return cond, model


def cmd_train(a):
    torch.manual_seed(a.seed)
    device = "cuda"
    tok = stage1.tokenizer()
    pre = stage0.prefix(tok)
    cond, mname = split_arm(a.arm)
    model, pa = stage3.build(mname)
    model = model.to(device)
    own = {"next_shuffled": f"_shuffled_s{a.seed}", "next_strat": f"_strat_s{a.seed}"}.get(mname, "")
    dt = load(f"train_{cond}{own}")
    dv = load(f"valid_{cond}{own}")
    params = sum(p.numel() for p in model.parameters())
    tag = f"{a.arm}_seed{a.seed}"
    t0 = time.time()
    nats0 = stage3_probe.unit_nats(model, dv, pa, pre, device)
    print(f"step 0: nats/unit {float(nats0.nanmean()):.6f} N {int((~nats0.isnan()).sum())}", flush=True)
    batches = stage1b.batches_for(load(f"train_{cond}"), a.seed)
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
            curve.append({"step": step, "train_lm_nats": float(loss.detach()), "seconds": round(time.time() - t_train, 1)})
            print(json.dumps(curve[-1]), flush=True)
    train_seconds = time.time() - t_train
    peak = torch.cuda.max_memory_reserved() / 2 ** 30
    if a.smoke:
        print(f"smoke: {steps} steps, {1000 * train_seconds / steps:.0f} ms/step, peak {peak:.2f} GiB")
        return
    nats = stage3_probe.unit_nats(model, dv, pa, pre, device)
    npath = CACHE / f"nats_{tag}.pt"
    torch.save({"step0": nats0.float(), "final": nats.float()}, npath)
    ckpt = CACHE / f"ckpt_{tag}.pt"
    torch.save(model.state_dict(), ckpt)
    out = out_dir(a.date)
    common = {"stage": "4p", "control": a.arm, "model": stage1.MODEL_ID, "seed": a.seed}
    stage0.write_csv(out / f"curve_{tag}.csv", [{**common, **c} for c in curve])
    record = {
        "id": f"{a.date}/{STAGE}/{tag}", "arm": a.arm, "seed": a.seed, "prereg_commit": a.prereg_commit,
        "passes": stage1b.PASSES, "steps": steps, "parameters": params, "lambda_time": 0.0,
        "data": {"alignments": stage1b.ALIGN_SOURCE, "text": PC_SOURCE if cond == "punct" else "LibriSpeech transcripts",
                 "train_sets": stage1b.TRAIN_SETS, "valid_sets": stage1b.VALID_SETS},
        "results": {"step0_nats_per_unit": float(nats0.nanmean()), "final_nats_per_unit": float(nats.nanmean()),
                    "projection_norms": {k: float(getattr(model, k).proj.weight.norm())
                                         for k in ("tpos", "gpos") if hasattr(model, k)}},
        "unit_nats": {"path": str(npath), "sha256": stage0.sha256(npath)},
        "checkpoint": {"path": str(ckpt), "sha256": stage0.sha256(ckpt)},
        "train_seconds": round(train_seconds, 1), "peak_reserved_gib": round(peak, 2),
        "environment": {**stage0.environment(device), "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")},
        "wall_seconds": round(time.time() - t0, 1),
    }
    (out / f"record_{tag}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(record["results"], indent=1))


# ---------------------------------------------------------------- compare

def per_word(nats, meta, sel_units=None):
    """Sum of nats over the selected units of each word -> (word ids, sums)."""
    m = ~nats.isnan()
    if sel_units is not None:
        m &= sel_units
    s = torch.zeros(meta["words"], dtype=torch.float64)
    s.index_add_(0, meta["wid"][m], nats[m].double())
    return s


def cmd_compare(a):
    out = out_dir(a.date)
    meta = {c: load(f"valid_{c}_meta") for c in CONDS}
    N = {}
    for arm in ARMS:
        for s in SEEDS:
            N[(arm, s)] = torch.load(CACHE / f"nats_{arm}_seed{s}.pt")
    W = meta["nopunct"]["words"]
    assert meta["punct"]["words"] == W
    cls = torch.full((W,), -1, dtype=torch.int8)
    cls[meta["nopunct"]["wid"]] = meta["nopunct"]["cls_before"]
    gap = torch.full((W,), float("nan"), dtype=torch.float64)
    gap[meta["nopunct"]["wid"]] = meta["nopunct"]["gap_before"]
    scored = torch.ones(W, dtype=torch.bool)
    for c in CONDS:
        bad = torch.zeros(W, dtype=torch.bool)
        bad[meta[c]["wid"][N[(f"{c}_index", 0)]["final"].isnan()]] = True
        scored &= ~bad
    scored &= cls >= 0
    slices = {"all": scored, "no_utterance_change": scored & (cls != 3),
              "no_utterance_change_or_long": scored & (cls != 3) & ~(gap >= stage1b.LONG_S),
              "after_none": scored & (cls == 0), "after_short": scored & (cls == 1),
              "after_pause": scored & (cls == 2), "after_utterance_change": scored & (cls == 3)}

    def word_nats(arm, s, part="content", when="final"):
        c = split_arm(arm)[0]
        u = meta[c]["content"] if part == "content" else (~meta[c]["content"] if part == "punct" else None)
        return per_word(N[(arm, s)][when], meta[c], u)

    def mean_on(v, sl):
        return float(v[slices[sl]].mean())

    def rule(d, va, vb):
        sigma = max(statistics.stdev(va), statistics.stdev(vb))
        mean = statistics.fmean(d)
        return {"values_a": va, "values_b": vb, "d": d, "d_mean": mean, "sigma": sigma,
                "passes": mean > 0 and mean > 2 * sigma and all(x > 0 for x in d)}

    def paired(arm_a, arm_b, sl, part="content"):
        va = [mean_on(word_nats(arm_a, s, part), sl) for s in SEEDS]
        vb = [mean_on(word_nats(arm_b, s, part), sl) for s in SEEDS]
        return {"a": arm_a, "b": arm_b, "slice": sl, "part": part,
                **rule([x - y for x, y in zip(va, vb)], va, vb)}

    def N1(c, kind, sl, part="content"):
        return paired(f"{c}_next_{kind}", f"{c}_next", sl, part)
    tests = {
        # primary: silences permuted only among words with the same written mark and utterance status
        "P1_punct_strat_all": N1("punct", "strat", "all"),
        "P1u_punct_strat_no_utt": N1("punct", "strat", "no_utterance_change"),
        "P1ul_punct_strat_no_utt_or_long": N1("punct", "strat", "no_utterance_change_or_long"),
        # replication of Stage 3 (full shuffle, bare text) and the full-shuffle totals
        "P0_nopunct_full_all": N1("nopunct", "shuffled", "all"),
        "P0u_nopunct_full_no_utt": N1("nopunct", "shuffled", "no_utterance_change"),
        "P0ul_nopunct_full_no_utt_or_long": N1("nopunct", "shuffled", "no_utterance_change_or_long"),
        "T1_punct_full_all": N1("punct", "shuffled", "all"),
        "T1u_punct_full_no_utt": N1("punct", "shuffled", "no_utterance_change"),
        "T0s_nopunct_strat_all": N1("nopunct", "strat", "all"),
        "T0su_nopunct_strat_no_utt": N1("nopunct", "strat", "no_utterance_change"),
        "M1_punctuation_gain_index": paired("nopunct_index", "punct_index", "all"),
        "M2_time_gain_nopunct_leaky": paired("nopunct_index", "nopunct_next", "all"),
        "M3_time_gain_punct_leaky": paired("punct_index", "punct_next", "all"),
        "M5_punct_strat_all_units": N1("punct", "strat", "all", part="all"),
    }
    for sl in ("after_none", "after_short", "after_pause", "after_utterance_change"):
        for c in CONDS:
            tests[f"S_{c}_strat_{sl}"] = N1(c, "strat", sl)
    remaining = {}
    for key, (tp, tn) in {"R_strat_all": ("P1_punct_strat_all", "P0_nopunct_full_all"),
                          "R_strat_no_utterance_change": ("P1u_punct_strat_no_utt", "P0u_nopunct_full_no_utt"),
                          "R_strat_no_utterance_change_or_long": ("P1ul_punct_strat_no_utt_or_long", "P0ul_nopunct_full_no_utt_or_long"),
                          "R_full_all": ("T1_punct_full_all", "P0_nopunct_full_all"),
                          "R_full_no_utterance_change": ("T1u_punct_full_no_utt", "P0u_nopunct_full_no_utt")}.items():
        r = [p / n for p, n in zip(tests[tp]["d"], tests[tn]["d"])]
        remaining[key] = {"ratio_of_means": tests[tp]["d_mean"] / tests[tn]["d_mean"], "per_seed": r}
    # the same differences on the Stage 3 scale: nats per (bare-text) unit
    units_nop = torch.zeros(W, dtype=torch.float64)
    units_nop.index_add_(0, meta["nopunct"]["wid"], torch.ones(len(meta["nopunct"]["wid"]), dtype=torch.float64))
    per_unit = {}
    for k in ("P0_nopunct_full_all", "P0u_nopunct_full_no_utt", "P1_punct_strat_all", "P1u_punct_strat_no_utt",
              "T1_punct_full_all", "T1u_punct_full_no_utt"):
        sl = tests[k]["slice"]
        per_unit[k] = tests[k]["d_mean"] * int(slices[sl].sum()) / float(units_nop[slices[sl]].sum())
    per_unit["stage3_N1_on_this_subset"] = statistics.fmean(
        float(N[("nopunct_next_shuffled", s)]["final"].nanmean() - N[("nopunct_next", s)]["final"].nanmean()) for s in SEEDS)
    # where the remaining information sits: share of each slice in the punct strat difference
    share = {}
    diff = [word_nats("punct_next_strat", s) - word_nats("punct_next", s) for s in SEEDS]
    tot = sum(float(d[slices["all"]].sum()) for d in diff)
    for sl in ("after_none", "after_short", "after_pause", "after_utterance_change"):
        share[sl] = sum(float(d[slices[sl]].sum()) for d in diff) / tot if tot else None
    # validity gate: within a condition every arm equals its index arm at step 0 (shuffled arms: own data)
    gate = 0.0
    for c in CONDS:
        for s in SEEDS:
            ref = N[(f"{c}_index", s)]["step0"]
            for m in MODELS[1:]:
                x = N[(f"{c}_{m}", s)]["step0"]
                assert torch.equal(x.isnan(), ref.isnan())
                gate = max(gate, float(torch.nan_to_num((x - ref).abs(), nan=0.0).max()))
    if gate > 1e-4:
        verdict = "άκυρο: κάποιος βραχίονας στο βήμα 0 δεν ταυτίζεται με το index"
    elif not tests["P0_nopunct_full_all"]["passes"]:
        verdict = "μη ελέγξιμο: το αποτέλεσμα του Σταδίου 3 δεν αναπαράγεται χωρίς στίξη σε αυτό το υποσύνολο"
    elif tests["P1_punct_strat_all"]["passes"] and tests["P1u_punct_strat_no_utt"]["passes"]:
        verdict = "στηρίζεται: η σιωπή πριν από τη λέξη φέρνει πληροφορία και όταν το κείμενο έχει στίξη, και χωρίς τις αλλαγές εκφωνήματος"
    elif tests["P1_punct_strat_all"]["passes"]:
        verdict = "στηρίζεται εν μέρει: με στίξη η σιωπή βοηθά μόνο μαζί με τις αλλαγές εκφωνήματος"
    else:
        verdict = "δεν στηρίζεται: με στίξη η σιωπή πριν από τη λέξη δεν φέρνει μετρήσιμη πληροφορία· το κέρδος του Σταδίου 3 το δίνει και η στίξη"
    # prereg: «Αν το P1 περνά με R < 0,10, γράφεται "στηρίζεται, αλλά πρακτικά καλύπτεται από τη στίξη"»
    if tests["P1_punct_strat_all"]["passes"] and gate <= 1e-4 and tests["P0_nopunct_full_all"]["passes"] \
            and remaining["R_strat_all"]["ratio_of_means"] < 0.10:
        verdict = "στηρίζεται, αλλά πρακτικά καλύπτεται από τη στίξη (R < 0,10): " + verdict
    counts = {k: int(v.sum()) for k, v in slices.items()}
    dec = {"verdict": verdict, "step0_max_gap_nats": gate, "words": counts, "remaining_fraction": remaining,
           "nats_per_unit_stage3_scale": per_unit, "punct_strat_share_by_slice": share, "tests": tests}
    (out / "decision.json").write_text(json.dumps(dec, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [{"test": k, "a": v["a"], "b": v["b"], "slice": v["slice"], "part": v["part"],
             "d_seed0": v["d"][0], "d_seed1": v["d"][1], "d_seed2": v["d"][2], "d_mean": v["d_mean"],
             "two_sigma": 2 * v["sigma"], "passes": v["passes"]} for k, v in tests.items()]
    stage0.write_csv(out / "comparison.csv", rows)
    print(json.dumps({k: dec[k] for k in ("verdict", "step0_max_gap_nats", "words", "remaining_fraction",
                                          "nats_per_unit_stage3_scale", "punct_strat_share_by_slice")}, ensure_ascii=False, indent=1))
    for k, v in tests.items():
        print(f"{k:36} d {v['d_mean']:+.4f}  2σ {2 * v['sigma']:.4f}  {'περνά' if v['passes'] else '—'}")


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
