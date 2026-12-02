# SPDX-License-Identifier: MIT
"""Run: python test_stage4.py   (GPU; needs `stage4.py data`)"""

import random

import torch

import stage0
import stage1
import stage1b
import stage4

dev = "cuda"
tok = stage1.tokenizer()
pre = stage0.prefix(tok)
dv = stage1b.load("valid")
f = torch.load(stage4.CACHE / "valid_feat.pt")
U = int(dv["u_off"][-1])
assert all(len(f[k]) == U for k in f), {k: len(v) for k, v in f.items()}

# F1: features sit only at the last unit of a word; the boundary bit matches the unit times
last = f["b"] == 1
assert bool((f["dur"][~last] == 0).all()) and bool((f["sil"][~last] == 0).all())
for s in stage4.SEEDS:
    assert bool((f[f"sil_us{s}"][~last] == 0).all())
tau = dv["tau"]
for i in range(len(dv["u_off"]) - 1):
    a, e = int(dv["u_off"][i]), int(dv["u_off"][i + 1])
    t = tau[a:e]
    # inside a word the next unit is exactly 10 ms later; the last unit of a segment has b = 1
    step = t[1:] - t[:-1]
    # inside a word: +10 ms, or +0 once the unit index passes timing.SUB_CAP
    inside = ((step - 0.01).abs() < 1e-9) | (step.abs() < 1e-12)
    assert torch.equal(~inside, last[a:e - 1]), i
    assert bool(last[e - 1])
    if i > 50:
        break
assert float(f["dur"][last].min()) > 0
print("F1 ok: features only at word ends; boundary bit consistent with unit times")

# F2: within-utterance shuffle keeps the multiset of silences and the utterance-final ones
segs = [[["a", 0.0, 0.2, 0.0, 0, 0], ["b", 0.2, 0.5, 0.4, 2, 0], ["c", 0.9, 1.0, 0.1, 1, 0],
         ["d", 1.1, 1.3, 0.8, 3, 0], ["e", 2.1, 2.4, 0.3, 2, 1], ["f", 2.7, 2.9, 0.0, 0, 1], ["g", 2.9, 3.0, 0.0, 0, 1]]]
rng = random.Random(0)
seen = set()
for _ in range(50):
    g = stage4.shuffle_within_utterance(segs[0], rng)
    assert g[3] == 0.8 and g[6] == 0.0                       # utterance-final silence and segment end stay
    assert sorted(g[0:3]) == sorted([0.0, 0.4, 0.1]) and sorted(g[4:6]) == sorted([0.3, 0.0])
    seen.add(tuple(g))
assert len(seen) > 3
print("F2 ok: within-utterance shuffle")

# X1: every arm is the index model at step 0
mi = stage1.Model(stage1.base_model(), "index").to(dev).eval()
dvf = stage4.with_feat(dv, "valid")
idx = [0, 3, 7, 11]
bi = stage4._orig_make_batch(dv, idx, "index", pre, dev)
bf = stage4.make_batch(dvf, idx, "index", pre, dev)
assert torch.equal(bf["x"][..., 0], bi["x"])
for k in ("ids", "mask", "tgt_mask", "uflag"):
    assert torch.equal(bi[k], bf[k]), k
with torch.no_grad():
    hi = mi.hidden(bi["ids"], bi["mask"], bi["x"])
    m = bi["mask"].bool()
    for arm in stage4.ARMS:
        mf = stage4.Feat(stage1.base_model(), stage4.CHANNELS[arm]).to(dev).eval()
        hf = mf.hidden(bf["ids"], bf["mask"], bf["x"])
        assert float((hi[m] - hf[m]).abs().max()) == 0.0, arm
print("X1 ok: all arms equal the index model at step 0")

# X2: position i sees no identity of unit i+1 and no feature of later positions
mf = stage4.Feat(stage1.base_model(), ("dur", "sil")).to(dev).eval()
with torch.no_grad():
    for p in (mf.eb,):
        p.normal_(0, 0.05)
    mf.dpos.proj.weight.normal_(0, 0.05)
    mf.spos.proj.weight.normal_(0, 0.05)
    b = stage4.make_batch(dvf, [5], "index", pre, dev)
    base = mf.lm_logits(mf.hidden(b["ids"], b["mask"], b["x"]))[0]
    n = int(b["mask"].sum())
    for c in (10, n // 2, n - 20):
        ids2 = b["ids"].clone()
        ids2[0, c] = (ids2[0, c] + 1) % 50257
        o = mf.lm_logits(mf.hidden(ids2, b["mask"], b["x"]))[0]
        assert float((o[:c] - base[:c]).abs().max()) < 1e-4, ("id leak", c)
        x2 = b["x"].clone()
        x2[0, c:, 2:] += 0.5
        o = mf.lm_logits(mf.hidden(b["ids"], b["mask"], x2))[0]
        assert float((o[:c] - base[:c]).abs().max()) < 1e-4, ("feature look-ahead", c)
print("X2 ok: no identity leak, no feature look-ahead")
print("stage 4 tests ok")
