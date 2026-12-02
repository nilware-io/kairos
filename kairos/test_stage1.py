# SPDX-License-Identifier: MIT
"""Run: python test_stage1.py          (CPU: timing generator)
        python test_stage1.py --gpu    (also model checks; needs `stage1.py data` first)"""

import csv
import math
import sys

import timing
from stories import STORIES, split_words, units_to_words

# ------------------------------------------------------------- generator
text = "Tom has a red ball. He likes it,\n\nand the cat runs!\nThe end."
a = timing.generate(text, "x:1")
assert a == timing.generate(text, "x:1"), "not deterministic"
assert a != timing.generate(text, "x:2")
assert all(b > c for b, c in zip(a["onset"][1:], a["onset"])), "onsets must increase"
assert [timing.CLASS_NAMES[c] for c in a["cls"]] == [
    "none", "none", "none", "none", "sentence", "none", "none", "comma",
    "none", "none", "none", "paragraph", "none", "sentence"]
assert min(a["dur"]) >= timing.MIN_WORD_S
assert timing.syllables("ball.") == 1 and timing.syllables("apples") == 2 and timing.syllables("together") == 3
assert timing.SUB_CAP * timing.SUB_STEP_S < timing.MIN_WORD_S

# unit times depend on onsets only: changing the duration or gap of word w
# leaves the times of all units of words <= w unchanged
own = [0, 0, 1, 2, 2, 2, 3]
on = [0.0, 0.5, 0.9, 1.7]
t = timing.unit_times(own, on)
assert t == [0.0, 0.01, 0.5, 0.9, 0.91, 0.92, 1.7]
for w in range(4):
    on2 = on[:w + 1] + [x + 1.0 for x in on[w + 1:]]
    t2 = timing.unit_times(own, on2)
    assert all(t2[i] == t[i] for i, o in enumerate(own) if o <= w)
assert all(b >= c for b, c in zip(t[1:], t))

# a whitespace-only unit belongs to the preceding word
spans = timing.word_spans("ab.\n\ncd")
assert timing.unit_owners("ab.\n\ncd", [(0, 2), (2, 3), (3, 5), (5, 7)], spans) == [0, 0, 0, 1]

# the five stories: owners equal Stage 0's mapping; pauses exactly 2 s; slow/fast
try:
    from transformers import AutoTokenizer
    import stage0
    tok = AutoTokenizer.from_pretrained(stage0.TOKENIZER[0], revision=stage0.TOKENIZER[1])
except Exception as e:  # noqa: BLE001
    tok = None
    print("tokenizer unavailable, skipping five-story owner check:", e)
for key, _, body in STORIES:
    clean, spans, flags = split_words(body)
    words = clean.split()
    after = [flags[i + 1] if i + 1 < len(flags) else False for i in range(len(words))]
    slow = timing.generate_test(words, after, "slow", f"{timing.DATA_SEED}:five:{key}:slow")
    fast = timing.generate_test(words, after, "fast", f"{timing.DATA_SEED}:five:{key}:fast")
    for g in (slow, fast):
        assert [g["gap"][i] for i in range(len(words)) if after[i]] == [2.0] * sum(after)
        assert sum(g["is_long"]) == sum(after)
    assert abs(slow["pause_scale"] / fast["pause_scale"] - 1.3 / 0.7) < 1e-12
    if tok is not None:
        enc = tok(clean, return_offsets_mapping=True)
        assert timing.unit_owners(clean, enc["offset_mapping"], spans) == units_to_words(enc["offset_mapping"], spans)
pause_words = []
for key, _, body in STORIES:
    clean, spans, flags = split_words(body)
    pause_words += [clean.split()[i] for i, f in enumerate(flags) if f]
assert pause_words == ["It", "The", "Everyone", "and"]
print("cpu ok")

if "--gpu" not in sys.argv:
    sys.exit(0)

# ------------------------------------------------------------- model
import torch

import stage1

dv = stage1.load("valid")
five = stage1.load("five")
pre = stage0.prefix(tok)
dev = "cuda"

# decoder: one-hot logits at the true bin give the bin-quantisation error only
d = dv["hdelta"][:200000]
onehot = torch.full((len(d), stage1.N_BINS), -1e4, dtype=torch.float64)
onehot[torch.arange(len(d)), stage1.bin_of(d)] = 0.0
med, pit, nll = stage1.decode(onehot, d)
q_ms = float((med - d).abs().mean() * 1000)
assert q_ms < 12, q_ms
e = stage1.bin_edges()
assert bool((e[1:] > e[:-1]).all())
print(f"decoder floor {q_ms:.2f} ms")

# T1: the wpe arm at step 0 is Stage 0
m = stage1.Model(stage1.base_model(), "wpe").to(dev)
r = stage1.evaluate(m, dv, "wpe", pre, dev)
assert r["N"] == stage1.STAGE0_N, r["N"]
assert abs(r["nats"] - stage1.STAGE0_NATS) < 1e-5, r["nats"]
words, _ = stage1.five_stories(m, five, "wpe", pre, dev)
ref = {}
with open(stage0.HERE / "runs" / "2026-12-01" / "stage0" / "surprisal_words_TinyStories-3M.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        ref[(row["story"], int(row["word_index"]))] = float(row["surprisal_nats"])
worst = max(abs(w["surprisal_nats"] - ref[(w["story"], w["word_index"])]) for w in words)
assert worst < 1e-4, worst
print(f"T1 ok: stage 0 reproduced, nats {r['nats']:.9f}, five stories max diff {worst:.2e}")

# T4: initialisation
mt = stage1.Model(stage1.base_model(), "time").to(dev)
mi = stage1.Model(stage1.base_model(), "index").to(dev)
W = mt.pos.proj.weight.detach().cpu()
small = (mt.pos.periods < stage1.FIT_MIN_PERIOD).cpu()
assert small.sum() == 15
assert W[:, :stage1.N_FREQ][:, small].abs().max() == 0 and W[:, stage1.N_FREQ:2 * stage1.N_FREQ][:, small].abs().max() == 0
assert torch.equal(W, mi.pos.proj.weight.detach().cpu())
n_par = sum(p.numel() for p in mt.parameters())
assert n_par == 8041024, n_par
rt = stage1.evaluate(mt, dv, "time", pre, dev, stories=1000)
ri = stage1.evaluate(mi, dv, "index", pre, dev, stories=1000)
rw = stage1.evaluate(m, dv, "wpe", pre, dev, stories=1000)
print(f"T4 ok: step-0 ppl on 1000 stories wpe {rw['ppl']:.3f} index {ri['ppl']:.3f} time {rt['ppl']:.3f}; "
      f"fit residual {mt.fit_residual:.3f}")

# T2: causality in the time arm. T3: the index arm does not see time.
for model, arm in ((mt, "time"), (mi, "index")):
    model.eval()
    s = five[("door", "slow")]
    ids = torch.tensor([pre + s["ids"]], device=dev)
    own = s["own"]
    with torch.no_grad():
        for w in (3, 20, 33):
            on = list(s["g"]["onset"])
            on2 = on[:w + 1] + [x + 1.0 for x in on[w + 1:]]
            outs = []
            for onset in (on, on2):
                tau = timing.unit_times(own, onset)
                x = [0.0, 1.0] + [2 + stage1.C_T * t for t in tau] if arm == "time" else [float(j) for j in range(len(own) + 2)]
                h = model.hidden(ids, torch.ones_like(ids), torch.tensor([x], dtype=torch.float64, device=dev))
                outs.append(torch.cat([model.lm_logits(h), model.head(h)], -1)[0])
            cut = max(i for i, o in enumerate(own) if o == w) + 2 + 1
            diff_before = float((outs[0][:cut] - outs[1][:cut]).abs().max())
            diff_after = float((outs[0][cut:] - outs[1][cut:]).abs().max())
            assert diff_before < 1e-4, (arm, w, diff_before)
            if arm == "index":
                assert diff_after == 0.0, (arm, w, diff_after)
            else:
                assert diff_after > 1e-3, (arm, w, diff_after)
print("T2/T3 ok: no look-ahead in time; index arm blind to time")

# T5: both arms get the same stories, units and targets
b1 = stage1.make_batch(dv, [0, 5, 9], "time", pre, "cpu")
b2 = stage1.make_batch(dv, [0, 5, 9], "index", pre, "cpu")
for k in ("ids", "mask", "tgt_mask", "uflag", "hb", "hp", "hd"):
    assert torch.equal(b1[k], b2[k]), k
assert not torch.equal(b1["x"], b2["x"])
print("T5 ok")
print("gpu ok")
