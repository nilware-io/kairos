# SPDX-License-Identifier: MIT
"""Run: python test_stage4p.py   (GPU; needs `stage4p.py data`)"""

import torch

import stage0
import stage1
import stage3
import stage3_probe
import stage4p

# W1: PC words map one to one onto the aligned words
D = stage4p.display_words
assert D("He said, 'Greek, after all, ' and left.", ["he", "said", "greek", "after", "all", "and", "left"]) == \
    ["He", "said,", "'Greek,", "after", "all,'", "and", "left."]
assert D("Well -- no.", ["well", "no"]) == ["Well--", "no."]
assert D("I'm here.", ["i'm", "here"]) == ["I'm", "here."]
assert D("MacConnell's box", ["mac", "connell's", "box"]) is None
assert D("the girls' skirts", ["the", "girls", "skirts"]) == ["the", "girls'", "skirts"]
print("W1 ok: word mapping")

# W2: both conditions hold the same words, segments and word onsets
tok = stage1.tokenizer()
pre = stage0.prefix(tok)
dn, dp = stage4p.load("valid_nopunct"), stage4p.load("valid_punct")
mn, mp = stage4p.load("valid_nopunct_meta"), stage4p.load("valid_punct_meta")
assert len(dn["u_off"]) == len(dp["u_off"]) and mn["words"] == mp["words"]
# bare text: only whitespace-only units (a GPT-2 split, owned by the previous word) and lone apostrophes lack a letter
nc = (~mn["content"]).sum()
assert int(nc) < 1e-3 * len(mn["content"]), int(nc)
assert int((~mp["content"]).sum()) > 0
fn, fp = mn["first"], mp["first"]
assert torch.equal(mn["wid"][fn], mp["wid"][fp])
# the first unit of a word may be a punctuation unit (an opening quote); its time is still the word onset
assert torch.allclose(dn["tau"][fn], dp["tau"][fp], atol=1e-9)
assert torch.equal(mn["cls_before"][fn], mp["cls_before"][fp])
print("W2 ok: same words, segments and onsets in both conditions;",
      f"punctuation units {int((~mp['content']).sum())} of {len(mp['content'])}")

# W3: shuffled data keep ids; shuffles differ per seed, match across conditions, and strat keeps mark <-> silence
for c in stage4p.CONDS:
    d = stage4p.load(f"valid_{c}")
    for kind in stage4p.KINDS:
        taus = []
        for s in stage4p.SEEDS:
            ds = stage4p.load(f"valid_{c}_{kind}_s{s}")
            assert torch.equal(d["ids"], ds["ids"]) and torch.equal(d["u_off"], ds["u_off"])
            assert not torch.equal(d["tau"], ds["tau"])
            taus.append(ds["tau"])
        assert not torch.equal(taus[0], taus[1])
for kind in stage4p.KINDS:
    a_ = stage4p.load(f"valid_nopunct_{kind}_s0")["tau"][mn["first"]]
    b_ = stage4p.load(f"valid_punct_{kind}_s0")["tau"][mp["first"]]
    assert torch.allclose(a_, b_, atol=1e-9), kind
import random
seg = [["a", 0.0, 0.2, 0.0, 0, 0, "A"], ["b", 0.2, 0.5, 0.4, 2, 0, "b,"], ["c", 0.9, 1.0, 0.1, 1, 0, "c"],
       ["d", 1.0, 1.3, 0.7, 3, 0, "d."], ["e", 2.0, 2.4, 0.3, 2, 1, "e,"], ["f", 2.7, 2.9, 0.05, 1, 1, "f"],
       ["g", 2.95, 3.1, 0.6, 3, 1, "g."], ["h", 3.7, 3.9, 0.0, 0, 2, "h"]]
strata = [(stage4p.mark_class(w[6]), w[4] == 3) for w in seg[:-1]]
seen = set()
for i in range(200):
    g = stage4p.permute_gaps(seg, strata, random.Random(i))
    for k, w in enumerate(g[:-1]):
        assert (stage4p.mark_class(w[6]), w[4] == 3) == strata[k]
    assert sorted(w[3] for w, st in zip(g, strata) if st == ("comma", False)) == [0.3, 0.4]
    assert all(abs((g[k + 1][1] - g[k][2]) - g[k][3]) < 1e-9 for k in range(len(g) - 1))
    seen.add(tuple(w[3] for w in g))
assert len(seen) > 4
assert [stage4p.mark_class(x) for x in ("word", "word,", "word.'", "word--", "word'", 'word?"', "(word)", "word;", "word!", "word...")] == \
    ["none", "comma", "period", "dash", "none", "question", "other", "semicolon", "exclamation", "period"]
print("W3 ok: per-seed shuffles, same in both conditions; strat keeps the mark of every silence")

# X1: at step 0 next equals index within each condition
dev = "cuda"
for c in stage4p.CONDS:
    d = stage4p.load(f"valid_{c}")
    n_seg = 40
    cut, hcut = int(d["u_off"][n_seg]), int(d["h_off"][n_seg])
    sub = {"ids": d["ids"][:cut], "tau": d["tau"][:cut], "uflag": d["uflag"][:cut], "u_off": d["u_off"][:n_seg + 1],
           "h_off": d["h_off"][:n_seg + 1], "hpos": d["hpos"][:hcut], "hdelta": d["hdelta"][:hcut]}
    mi, pa_i = stage3.build("index")
    mx, pa_x = stage3.build("next")
    a = stage3_probe.unit_nats(mi.to(dev), sub, pa_i, pre, dev)
    b = stage3_probe.unit_nats(mx.to(dev), sub, pa_x, pre, dev)
    assert torch.equal(a.isnan(), b.isnan())
    assert float(torch.nan_to_num((a - b).abs(), nan=0.0).max()) < 1e-4, c
print("X1 ok: next equals index at step 0 in both conditions")
print("stage 4p tests ok")
