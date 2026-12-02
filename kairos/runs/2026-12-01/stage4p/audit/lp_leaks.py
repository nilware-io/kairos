# SPDX-License-Identifier: MIT
"""Stage 4Σ audit (leaks-and-prereg). Valid data only; no model is loaded.

Run: heavy /home/skmp/projects/kairos/kairos/.venv/bin/python runs/2026-12-01/stage4p/audit/lp_leaks.py
Checks
 1. ids/u_off identical across real / shuffled / strat (each cond, seed).
 2. within-word tau steps (the 10 ms convention) identical across real / shuffled / strat,
    and equal in nopunct vs punct where both words have the same unit count.
 3. word onsets identical across conditions (real, strat_s, shuffled_s): same shuffle in both conds.
 4. strat silences: per segment and stratum (mark after word, utt change), the multiset of
    silences is kept; durations kept (IOI_strat - sil_strat == IOI_real - sil_real).
 5. what the gap channel can carry: the gap at the last unit of word w equals
    onset(w+1) - onset(w) - k*10ms, so it depends only on w's duration and its silence,
    never on w+1's text. Fraction of strat fixed points (silence unchanged).
 6. text_raw check: characters only text_raw has (; : ! quotes) occur in the punct tokens.
 7. P1 per word split by: stratum of the silence before the word, opening punctuation on the
    word, fixed points, real-silence bins.
"""
import os
import sys
from collections import Counter, defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, "/home/skmp/projects/kairos/kairos")
import torch

import stage1
import stage4p

C = stage4p.CACHE
L = lambda n: torch.load(C / f"{n}.pt", weights_only=False)
tok = stage1.tokenizer()
SEEDS = (0, 1, 2)


def words_of(d, meta):
    """per word: first unit index, last unit index, onset, text (decoded), segment id."""
    wid = meta["wid"]
    W = meta["words"]
    first = torch.full((W,), -1, dtype=torch.int64)
    last = torch.full((W,), -1, dtype=torch.int64)
    idx = torch.arange(len(wid))
    last.scatter_reduce_(0, wid, idx, "amax")
    first.scatter_reduce_(0, wid, idx, "amin", include_self=False)
    seg_of_unit = torch.bucketize(idx, d["u_off"][1:], right=True)
    return first, last, seg_of_unit


out = {}
real, meta, info = {}, {}, {}
for c in stage4p.CONDS:
    real[c] = L(f"valid_{c}")
    meta[c] = L(f"valid_{c}_meta")
    info[c] = words_of(real[c], meta[c])
W = meta["nopunct"]["words"]

# 1 + 2: ids, u_off, within-word steps
for c in stage4p.CONDS:
    m = meta[c]
    same_word = m["wid"][1:] == m["wid"][:-1]
    same_seg = info[c][2][1:] == info[c][2][:-1]
    ww = same_word & same_seg
    step_r = real[c]["tau"][1:] - real[c]["tau"][:-1]
    vals = Counter(round(float(x), 6) for x in step_r[ww])
    print(f"[2] {c}: within-word steps in real: {dict(vals)} (n={int(ww.sum())})")
    for kind in stage4p.KINDS:
        for s in SEEDS:
            d = L(f"valid_{c}_{kind}_s{s}")
            assert torch.equal(d["ids"], real[c]["ids"]) and torch.equal(d["u_off"], real[c]["u_off"])
            st = d["tau"][1:] - d["tau"][:-1]
            dmax = float((st[ww] - step_r[ww]).abs().max())
            print(f"[1,2] {c} {kind} s{s}: ids/u_off equal; max |within-word step - real| = {dmax:.2e}")

# 3: onsets per word across conditions
def onsets(d, c):
    return d["tau"][info[c][0]]

for tag in ["real"] + [f"{k}_s{s}" for k in stage4p.KINDS for s in SEEDS]:
    on = {}
    for c in stage4p.CONDS:
        d = real[c] if tag == "real" else L(f"valid_{c}_{tag}")
        # onset relative to segment start
        seg = info[c][2][info[c][0]]
        on[c] = onsets(d, c) - d["tau"][d["u_off"][:-1]][seg]
    print(f"[3] {tag}: max |onset_nopunct - onset_punct| = {float((on['nopunct'] - on['punct']).abs().max()):.2e}")

# per word marks from punct text
c = "punct"
ids = real[c]["ids"].tolist()
wid = meta[c]["wid"].tolist()
pieces = defaultdict(list)
for i, w in zip(ids, wid):
    pieces[w].append(i)
disp = [tok.decode(pieces[w]).strip() for w in range(W)]
mark = [stage4p.mark_class(x) for x in disp]
lead = [bool(__import__("re").match(r"^[^A-Za-z0-9]", x)) for x in disp]

# 6: text_raw characters
allc = Counter(ch for x in disp for ch in x if not ch.isalnum())
print("[6] non-alnum chars in punct display words:", dict(allc.most_common(20)))
print("[6] words with opening (leading) punctuation:", sum(lead), "of", W)

# 4 + 5: strat silences
fp, n_b = Counter(), Counter()
first, last, segu = info[c]
segw = segu[first]
gap_real = torch.full((W,), float("nan"), dtype=torch.float64)
gap_real[meta[c]["wid"]] = meta[c]["gap_before"]          # silence before word w (after w-1)
cls_b = torch.full((W,), -1, dtype=torch.int64)
cls_b[meta[c]["wid"]] = meta[c]["cls_before"].long()
has_prev = cls_b >= 0
wi = torch.nonzero(has_prev)[:, 0]                       # word w with predecessor w-1 in the segment
ioi_r = (real[c]["tau"][first[wi]] - real[c]["tau"][first[wi - 1]])
dur = ioi_r - gap_real[wi]
sil_strat = {}
for s in SEEDS:
    for kind in stage4p.KINDS:
        d = L(f"valid_{c}_{kind}_s{s}")
        ioi = d["tau"][first[wi]] - d["tau"][first[wi - 1]]
        sil = ioi - dur
        if kind == "strat":
            sil_strat[s] = sil
        bad = 0
        groups_r, groups_s = defaultdict(list), defaultdict(list)
        for j, w in enumerate(wi.tolist()):
            key = (int(segw[w]), mark[w - 1], int(cls_b[w]) == 3) if kind == "strat" else int(segw[w])
            groups_r[key].append(round(float(gap_real[w]), 4))
            groups_s[key].append(round(float(sil[j]), 4))
        for k in groups_r:
            if sorted(groups_r[k]) != sorted(groups_s[k]):
                bad += 1
        same = (sil - gap_real[wi]).abs() < 1e-6
        print(f"[4] {kind} s{s}: strata/segments whose silence multiset differs: {bad} of {len(groups_r)};"
              f" min silence {float(sil.min()):.4f}; fixed points {float(same.double().mean()):.3f}")
        if kind == "strat" and s == 0:
            for mk in stage4p.MARKS:
                sel = torch.tensor([mark[w - 1] == mk for w in wi.tolist()])
                if sel.any():
                    print(f"     stratum {mk:12} n={int(sel.sum()):7} fixed-point frac={float(same[sel].double().mean()):.3f}"
                          f" mean real sil={float(gap_real[wi][sel].mean()):.3f}s")

# 5: does the strat silence after w carry anything about w+1's own mark? (should not beyond w's stratum)
print("[5] gap at last unit of w = onset(w+1) - tau(last unit of w); depends on dur(w), silence(w), k only.")
# mutual information style check: mean real vs strat silence by mark of NEXT word, within stratum of w ('none', no utt)
for s in (0,):
    rows = defaultdict(lambda: [0, 0.0, 0.0])
    for j, w in enumerate(wi.tolist()):
        if mark[w - 1] != "none" or int(cls_b[w]) == 3:
            continue
        r = rows[mark[w]]
        r[0] += 1; r[1] += float(gap_real[w]); r[2] += float(sil_strat[s][j])
    for k, (n, a, b) in sorted(rows.items(), key=lambda kv: -kv[1][0]):
        print(f"     stratum none, mark after NEXT word={k:12} n={n:7} mean sil real={a/n:.4f} strat={b/n:.4f}")

# 7: where P1 lives
def word_nats(arm, s):
    cc = stage4p.split_arm(arm)[0]
    nat = torch.load(C / f"nats_{arm}_seed{s}.pt")["final"].double()
    return stage4p.per_word(nat, meta[cc], meta[cc]["content"])

scored = has_prev.clone()
for cc in stage4p.CONDS:
    nat = torch.load(C / f"nats_{cc}_index_seed0.pt")["final"]
    bad = torch.zeros(W, dtype=torch.bool)
    bad[meta[cc]["wid"][nat.isnan()]] = True
    scored &= ~bad
D = {s: word_nats("punct_next_strat", s) - word_nats("punct_next", s) for s in SEEDS}
D0 = {s: word_nats("nopunct_next_shuffled", s) - word_nats("nopunct_next", s) for s in SEEDS}
N = int(scored.sum())
print(f"[7] scored words {N}; P1 per word mean over seeds "
      f"{sum(float(D[s][scored].mean()) for s in SEEDS)/3:.5f}; P0 {sum(float(D0[s][scored].mean()) for s in SEEDS)/3:.5f}")
prev_mark = ["" for _ in range(W)]
for w in wi.tolist():
    prev_mark[w] = mark[w - 1]
pm = prev_mark


def report(name, sel):
    sel = sel & scored
    n = int(sel.sum())
    if n == 0:
        return
    per = [float(D[s][sel].sum()) / N for s in SEEDS]       # contribution to the P1 mean
    mean = [float(D[s][sel].mean()) for s in SEEDS]
    print(f"     {name:38} n={n:7} share of P1 mean={sum(per)/3/0.01646267:.3f} "
          f"d/word={sum(mean)/3:+.4f} per seed {[round(x, 4) for x in mean]}")


print("[7a] by stratum of the silence before the word (mark after previous word):")
for mk in stage4p.MARKS:
    for u in (False, True):
        report(f"{mk}{'+utt' if u else ''}", torch.tensor([p == mk for p in pm]) & ((cls_b == 3) == u))
print("[7b] by opening punctuation on the scored word:")
report("leading punct", torch.tensor(lead))
report("no leading punct", ~torch.tensor(lead))
print("[7c] strat fixed points (seed-specific; silence unchanged):")
for s in SEEDS:
    fpw = torch.zeros(W, dtype=torch.bool)
    fpw[wi[(sil_strat[s] - gap_real[wi]).abs() < 1e-6]] = True
    sel = fpw & scored
    nfp = ~fpw & scored
    print(f"     s{s}: fixed n={int(sel.sum())} d/word={float(D[s][sel].mean()):+.4f};"
          f" moved n={int(nfp.sum())} d/word={float(D[s][nfp].mean()):+.4f}")
    sel0 = sel & (gap_real == 0)
    nfp0 = nfp & (gap_real == 0)
    print(f"         real silence 0: fixed n={int(sel0.sum())} d/word={float(D[s][sel0].mean()):+.4f};"
          f" moved n={int(nfp0.sum())} d/word={float(D[s][nfp0].mean()):+.4f}")
