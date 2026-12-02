# SPDX-License-Identifier: MIT
"""Stage 4Σ audit: where P1 (punct_next_strat - punct_next, content units per word) comes from.
Run: heavy /home/skmp/projects/kairos/kairos/.venv/bin/python runs/2026-12-01/stage4p/audit/lp_shares.py
 a. share of the P1 mean at strat fixed points (silence before the word unchanged) vs moved, per seed,
    and the R one would get from moved words only (P1 restricted / P0 on all words).
 b. within stratum 'none' (no mark after the previous word, no utterance change): P1 by the mark
    AFTER the scored word (not yet visible when its content is predicted) -> does silence
    anticipate upcoming punctuation?
"""
import os
import sys
from collections import defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, "/home/skmp/projects/kairos/kairos")
import torch

import stage1
import stage4p

C = stage4p.CACHE
L = lambda n: torch.load(C / f"{n}.pt", weights_only=False)
tok = stage1.tokenizer()
SEEDS = (0, 1, 2)
meta = {c: L(f"valid_{c}_meta") for c in stage4p.CONDS}
W = meta["punct"]["words"]
d = L("valid_punct")
wid = meta["punct"]["wid"]
idx = torch.arange(len(wid))
first = torch.full((W,), -1, dtype=torch.int64)
first.scatter_reduce_(0, wid, idx, "amin", include_self=False)
pieces = defaultdict(list)
for i, w in zip(d["ids"].tolist(), wid.tolist()):
    pieces[w].append(i)
mark = [stage4p.mark_class(tok.decode(pieces[w]).strip()) for w in range(W)]
gap = torch.full((W,), float("nan"), dtype=torch.float64)
gap[wid] = meta["punct"]["gap_before"]
cls = torch.full((W,), -1, dtype=torch.int64)
cls[wid] = meta["punct"]["cls_before"].long()
scored = cls >= 0
for c in stage4p.CONDS:
    nat = torch.load(C / f"nats_{c}_index_seed0.pt")["final"]
    bad = torch.zeros(W, dtype=torch.bool)
    bad[meta[c]["wid"][nat.isnan()]] = True
    scored &= ~bad
N = int(scored.sum())
wi = torch.nonzero(cls >= 0)[:, 0]
dur = (d["tau"][first[wi]] - d["tau"][first[wi - 1]]) - gap[wi]


def pw(arm, s):
    c = stage4p.split_arm(arm)[0]
    return stage4p.per_word(torch.load(C / f"nats_{arm}_seed{s}.pt")["final"].double(), meta[c], meta[c]["content"])


P1 = {s: pw("punct_next_strat", s) - pw("punct_next", s) for s in SEEDS}
P0 = {s: pw("nopunct_next_shuffled", s) - pw("nopunct_next", s) for s in SEEDS}
print("a. fixed points")
for s in SEEDS:
    ds = L(f"valid_punct_strat_s{s}")
    sil = (ds["tau"][first[wi]] - ds["tau"][first[wi - 1]]) - dur
    fixed = torch.zeros(W, dtype=torch.bool)
    fixed[wi[(sil - gap[wi]).abs() < 1e-6]] = True
    tot = float(P1[s][scored].sum()) / N
    fx = float(P1[s][scored & fixed].sum()) / N
    mv = float(P1[s][scored & ~fixed].sum()) / N
    p0 = float(P0[s][scored].mean())
    dsh = L(f"valid_punct_shuffled_s{s}")   # same onsets as nopunct shuffled (checked in lp_leaks [3])
    silh = (dsh["tau"][first[wi]] - dsh["tau"][first[wi - 1]]) - dur
    fixh = torch.zeros(W, dtype=torch.bool)
    fixh[wi[(silh - gap[wi]).abs() < 1e-6]] = True
    p0mv = float(P0[s][scored & ~fixh].sum()) / N
    print(f"  s{s}: P0={p0:.5f} = fixed {p0-p0mv:.5f} ({(p0-p0mv)/p0:.3f}) + moved {p0mv:.5f}; R_moved/moved={mv/p0mv:.4f}")
    print(f"  s{s}: P1={tot:.5f} = fixed {fx:.5f} ({fx/tot:.3f}) + moved {mv:.5f} ({mv/tot:.3f});"
          f" P0={p0:.5f}; R={tot/p0:.4f}; R_moved_only={mv/p0:.4f}; fixed frac of words={float(fixed[scored].double().mean()):.3f}")
print("b. stratum none (prev word unmarked, no utt change): P1 by mark AFTER the scored word")
sel0 = scored & (cls != 3) & torch.tensor([w > 0 and mark[w - 1] == "none" for w in range(W)])
tot = sum(float(P1[s][scored].sum()) for s in SEEDS) / 3 / N
for mk in stage4p.MARKS:
    sel = sel0 & torch.tensor([m == mk for m in mark])
    n = int(sel.sum())
    if n:
        dm = [float(P1[s][sel].mean()) for s in SEEDS]
        share = sum(float(P1[s][sel].sum()) for s in SEEDS) / 3 / N / tot
        print(f"  next-mark {mk:12} n={n:7} d/word={sum(dm)/3:+.4f} {[round(x, 4) for x in dm]} share of P1={share:.3f}"
              f" mean real silence before={float(gap[sel].mean()):.4f}")
