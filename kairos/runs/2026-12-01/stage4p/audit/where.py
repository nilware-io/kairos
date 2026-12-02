# SPDX-License-Identifier: MIT
"""Stage 4Σ audit (exploratory, after the runs): WHERE does the P1 gain
(punct_next_strat - punct_next, 0.015 nat per bare-text unit) sit?

Per word: sum of content-unit nats (as cmd_compare), difference a - b per seed,
then averaged over seeds. Breakdowns: mark after the previous word, gap before
the word, the predicted word (function/content, train frequency rank),
position in the sentence, words since the last silence >= 0.1 s, and the
same tables for the other shuffle contrasts (T1, T0s, P0) so the silence side
can be compared in every layer. Top-10 consistent examples with context.

Run: heavy .venv/bin/python runs/2026-12-01/stage4p/audit/where.py
Writes: runs/2026-12-01/stage4p/audit/where.json, where.out (stdout), where_words.csv.gz
"""
import csv
import gzip
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path("/home/skmp/projects/kairos/kairos")
sys.path.insert(0, str(REPO))
import torch  # noqa: E402

import stage1  # noqa: E402
import stage1b  # noqa: E402
from stage4p import CACHE, mark_class, norm, per_word, SEEDS, CONTENT  # noqa: E402

OUT = REPO / "runs/2026-12-01/stage4p/audit"
LAYERS = {  # name: (a, b, condition of the word text)
    "P1_punct_strat": ("punct_next_strat", "punct_next"),
    "T1_punct_full": ("punct_next_shuffled", "punct_next"),
    "T0s_nopunct_strat": ("nopunct_next_strat", "nopunct_next"),
    "P0_nopunct_full": ("nopunct_next_shuffled", "nopunct_next"),
}

FUNCTION = set("""a an the and or but nor so yet for if then than because as while although though unless until
since when whenever where wherever whether that which who whom whose what whatever whoever how why
i me my mine myself you your yours yourself yourselves he him his himself she her hers herself it its itself
we us our ours ourselves they them their theirs themselves one ones this these those there here
am is are was were be been being have has had having do does did done doing will would shall should can could
may might must ought not no to of in on at by with from up down out over under into onto upon about above below
after before between through during without within against among toward towards across along around behind
beyond off near like unto all any some each every both either neither such own same other another much many
more most few less least only just very too also even still again ever never now then once
s t d ll ve re o oh ah""".split())


def main():
    tok = stage1.tokenizer()
    meta = {c: torch.load(CACHE / f"valid_{c}_meta.pt", weights_only=False) for c in ("nopunct", "punct")}
    W = meta["punct"]["words"]
    arms = sorted({x for ab in LAYERS.values() for x in ab})
    N = {(a, s): torch.load(CACHE / f"nats_{a}_seed{s}.pt")["final"] for a in arms for s in SEEDS}

    # word-level info (same construction as cmd_compare)
    mp, mn = meta["punct"], meta["nopunct"]
    cls = torch.full((W,), -1, dtype=torch.int8); cls[mn["wid"]] = mn["cls_before"]
    gap = torch.full((W,), float("nan"), dtype=torch.float64); gap[mn["wid"]] = mn["gap_before"]
    scored = torch.ones(W, dtype=torch.bool)
    for c in ("nopunct", "punct"):
        bad = torch.zeros(W, dtype=torch.bool)
        bad[meta[c]["wid"][torch.load(CACHE / f"nats_{c}_index_seed0.pt")["final"].isnan()]] = True
        scored &= ~bad
    scored &= cls >= 0
    units_nop = torch.zeros(W, dtype=torch.float64)
    units_nop.index_add_(0, mn["wid"], torch.ones(len(mn["wid"]), dtype=torch.float64))
    U_all = float(units_nop[scored].sum())

    # display text of each word from the punct ids
    dv = torch.load(CACHE / "valid_punct.pt", weights_only=False)
    ids = dv["ids"].tolist(); wid = mp["wid"].tolist()
    per = [[] for _ in range(W)]
    for u, w in enumerate(wid):
        per[w].append(ids[u])
    disp = [tok.decode(p).strip() for p in per]
    bare = [norm(d) for d in disp]
    mark_after = [mark_class(d) for d in disp]
    mark_before = ["<seg>"] + mark_after[:-1]
    for w in range(W):
        if cls[w] < 0:
            mark_before[w] = "<seg>"

    # shuffled gap seen at each word in the strat arms (durations are kept by the shuffle)
    nonfirst = (cls >= 0).nonzero()[:, 0]
    hd_real = dv["hdelta"]
    assert len(hd_real) == len(nonfirst)
    gap_strat = {}
    for s in SEEDS:
        ds = torch.load(CACHE / f"valid_punct_strat_s{s}.pt", weights_only=False)
        g = torch.full((W,), float("nan"), dtype=torch.float64)
        g[nonfirst] = (ds["hdelta"] - hd_real + gap[nonfirst]).clamp(min=0)
        gap_strat[s] = g

    # train word frequencies from the alignment text (no torch data)
    freq = Counter()
    for name in stage1b.TRAIN_SETS:
        for path in (stage1b.ALIGN / name).glob("*/*/*.alignment.txt"):
            for line in path.read_text(encoding="utf-8").splitlines():
                parts = line.split(" ", 2)
                if len(parts) == 3:
                    freq.update(x.lower() for x in parts[1].strip('"').split(",") if x)
    rank = {w: i + 1 for i, (w, _) in enumerate(freq.most_common())}

    # per-word differences
    D = {}
    for L, (a, b) in LAYERS.items():
        c = a.split("_")[0]
        u = meta[c]["content"]
        D[L] = [per_word(N[(a, s)], meta[c], u) - per_word(N[(b, s)], meta[c], u) for s in SEEDS]
    # check: reproduces decision.json
    dec = json.loads((REPO / "runs/2026-12-01/stage4p/decision.json").read_text())
    chk = {}
    for L, key in (("P1_punct_strat", "P1_punct_strat_all"), ("T1_punct_full", "T1_punct_full_all"),
                   ("T0s_nopunct_strat", "T0s_nopunct_strat_all"), ("P0_nopunct_full", "P0_nopunct_full_all")):
        mine = [float(d[scored].mean()) for d in D[L]]
        chk[L] = {"mine": mine, "decision": dec["tests"][key]["d"]}
        assert all(abs(x - y) < 1e-9 for x, y in zip(mine, dec["tests"][key]["d"])), chk[L]
    p1_unit = sum(float(d[scored].sum()) for d in D["P1_punct_strat"]) / 3 / U_all
    print(f"check: per-word d reproduces decision.json; P1 per bare unit = {p1_unit:.5f}")

    # breakdown keys per word
    def gbin(g):
        if g <= 1e-6: return "0"
        if g < 0.1: return "(0,0.1)"
        if g < 0.3: return "[0.1,0.3)"
        if g < 1.0: return "[0.3,1)"
        return ">=1"
    def fbin(w):
        r = rank.get(w)
        if r is None: return "6 unseen"
        return "1 rank<=10" if r <= 10 else "2 11-100" if r <= 100 else "3 101-1k" if r <= 1000 else "4 1k-10k" if r <= 10000 else "5 >10k"
    sent_final = {"period", "exclamation", "question"}
    pos = [0] * W; k = 0
    for w in range(W):
        k = 1 if (cls[w] < 0 or mark_before[w] in sent_final) else k + 1
        pos[w] = k
    def pbin(p):
        return "1" if p == 1 else "2" if p == 2 else "3" if p == 3 else "4-5" if p <= 5 else "6-10" if p <= 10 else "11-20" if p <= 20 else ">20"
    lag = [0] * W; k = 99
    for w in range(W):
        if cls[w] < 0: k = 99
        elif gap[w] >= 0.1: k = 0
        else: k += 1
        lag[w] = k
    def lbin(x):
        return "0 (gap>=0.1 right before)" if x == 0 else "1" if x == 1 else "2" if x == 2 else "3-5" if x <= 5 else "6-10" if x <= 10 else ">10/none in seg"
    utt = ["utt" if c == 3 else "same" for c in cls.tolist()]
    gl = gap.tolist()
    keys = {
        "mark_before": [mark_before[w] for w in range(W)],
        "mark_before_x_utt": [f"{mark_before[w]}|{utt[w]}" for w in range(W)],
        "gap_bin": [gbin(gl[w]) if cls[w] >= 0 else "-" for w in range(W)],
        "mark_x_gap": [f"{'none' if mark_before[w] == 'none' else 'comma' if mark_before[w] == 'comma' else 'sent' if mark_before[w] in sent_final else 'other'}|{gbin(gl[w]) if cls[w] >= 0 else '-'}{'|utt' if cls[w] == 3 else ''}" for w in range(W)],
        "word_type": ["function" if bare[w] in FUNCTION else "content" for w in range(W)],
        "freq_rank": [fbin(bare[w]) for w in range(W)],
        "type_x_markgroup": [f"{'function' if bare[w] in FUNCTION else 'content'}|{'none' if mark_before[w] == 'none' else 'marked'}" for w in range(W)],
        "pos_in_sentence": [pbin(pos[w]) for w in range(W)],
        "words_since_gap>=0.1": [lbin(lag[w]) for w in range(W)],
    }
    sc = scored.tolist()
    res = {"check": chk, "P1_per_bare_unit": p1_unit, "U_all": U_all, "n_scored": int(scored.sum()), "tables": {}}
    for L in LAYERS:
        Ds = [d.tolist() for d in D[L]]
        tot = sum(sum(Ds[s][w] for w in range(W) if sc[w]) for s in range(3)) / 3
        res["tables"][L] = {"total_nat_per_unit": tot / U_all}
        for kname, kv in keys.items():
            acc = {}
            for w in range(W):
                if not sc[w]: continue
                a = acc.setdefault(kv[w], [0, [0.0, 0.0, 0.0], 0.0, 0.0])
                a[0] += 1
                m = 0.0
                for s in range(3):
                    a[1][s] += Ds[s][w]; m += Ds[s][w] / 3
                a[2] += m; a[3] += m * m
            rows = {}
            for kk, (n, ss, sm, sq) in sorted(acc.items()):
                mean = sm / n
                se = math.sqrt(max(sq / n - mean * mean, 0) / n) if n > 1 else float("nan")
                rows[kk] = {"n": n, "frac_words": n / res["n_scored"], "mean_per_word": mean, "se_words": se,
                            "per_seed_mean": [x / n for x in ss], "share": sm / tot if tot else None,
                            "nat_per_unit_contrib": sm / U_all,
                            "seeds_same_sign": all((x > 0) == (mean > 0) for x in ss)}
            res["tables"][L][kname] = rows

    # printing
    for L in LAYERS:
        print(f"\n######## {L}: {LAYERS[L][0]} - {LAYERS[L][1]}   total {res['tables'][L]['total_nat_per_unit']:.5f} nat/bare unit")
        for kname in keys:
            print(f"--- by {kname}")
            print(f"{'bin':34} {'n':>7} {'%w':>6} {'d/word':>8} {'±se':>7} {'seed0':>8} {'seed1':>8} {'seed2':>8} {'share':>7} {'nat/u':>8}")
            for kk, r in res["tables"][L][kname].items():
                ps = r["per_seed_mean"]
                print(f"{kk:34} {r['n']:7d} {100*r['frac_words']:6.2f} {r['mean_per_word']:+8.4f} {r['se_words']:7.4f} "
                      f"{ps[0]:+8.4f} {ps[1]:+8.4f} {ps[2]:+8.4f} {100*r['share']:6.1f}% {r['nat_per_unit_contrib']:+8.5f}")

    # top-10 consistent examples (P1): largest min over seeds
    P = [d.tolist() for d in D["P1_punct_strat"]]
    cand = sorted((min(P[0][w], P[1][w], P[2][w]), w) for w in range(W) if sc[w])[::-1]
    base_nats = sum(per_word(N[("punct_next", s)], mp, mp["content"]) for s in SEEDS) / 3
    ex = []
    for mn_, w in cand[:10]:
        lo = w
        while lo > 0 and cls[lo] >= 0 and w - lo < 12: lo -= 1
        ctx = " ".join(disp[lo:w]) + f" [[{disp[w]}]] " + " ".join(disp[w + 1:w + 4])
        ex.append({"word_id": w, "word": disp[w], "context": ctx, "gap_before_s": gl[w], "mark_before": mark_before[w],
                   "utt_change": bool(cls[w] == 3), "d_per_seed": [P[s][w] for s in range(3)], "min_d": mn_,
                   "strat_gap_per_seed": [float(gap_strat[s][w]) for s in SEEDS],
                   "nats_punct_next_mean": float(base_nats[w])})
    # and the 10 most consistent losses (strat better than real)
    cand_l = sorted((max(P[0][w], P[1][w], P[2][w]), w) for w in range(W) if sc[w])[:10]
    exl = []
    for mx, w in cand_l:
        lo = w
        while lo > 0 and cls[lo] >= 0 and w - lo < 12: lo -= 1
        exl.append({"word_id": w, "context": " ".join(disp[lo:w]) + f" [[{disp[w]}]] " + " ".join(disp[w + 1:w + 4]),
                    "gap_before_s": gl[w], "mark_before": mark_before[w], "d_per_seed": [P[s][w] for s in range(3)],
                    "strat_gap_per_seed": [float(gap_strat[s][w]) for s in SEEDS]})
    res["top10_gains"] = ex; res["top10_losses"] = exl
    # concentration: share of the total from top x% words by seed-mean d
    m = sorted(((P[0][w] + P[1][w] + P[2][w]) / 3 for w in range(W) if sc[w]), reverse=True)
    tot = sum(m)
    conc = {}
    for q in (0.001, 0.01, 0.05, 0.1, 0.5):
        conc[f"top{q*100:g}%"] = sum(m[:int(q * len(m))]) / tot
    conc["frac_words_d>0"] = sum(x > 0 for x in m) / len(m)
    res["concentration_P1"] = conc
    # seed-to-seed agreement of per-word d (is the per-word pattern reproducible?)
    Pt = [D["P1_punct_strat"][s][scored] for s in range(3)]
    res["per_word_seed_corr_P1"] = {f"{i}{j}": float(torch.corrcoef(torch.stack([Pt[i], Pt[j]]))[0, 1]) for i, j in ((0, 1), (0, 2), (1, 2))}
    print("\nconcentration P1:", json.dumps(conc))
    print("per-word seed correlation P1:", json.dumps(res["per_word_seed_corr_P1"]))
    print("\n--- top 10 consistent gains (P1, ranked by min over seeds)")
    for e in ex:
        print(json.dumps(e, ensure_ascii=False))
    print("\n--- top 10 consistent losses (P1, ranked by max over seeds)")
    for e in exl:
        print(json.dumps(e, ensure_ascii=False))
    (OUT / "where.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with gzip.open(OUT / "where_words.csv.gz", "wt", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["word_id", "word", "gap_before", "mark_before", "cls_before", "pos_in_sentence", "words_since_gap01",
                     "freq_rank", "P1_s0", "P1_s1", "P1_s2", "strat_gap_s0", "strat_gap_s1", "strat_gap_s2"])
        for w in range(W):
            if sc[w]:
                wr.writerow([w, disp[w], f"{gl[w]:.3f}", mark_before[w], int(cls[w]), pos[w], lag[w], rank.get(bare[w], ""),
                             *(f"{P[s][w]:.5f}" for s in range(3)), *(f"{float(gap_strat[s][w]):.3f}" for s in SEEDS)])


if __name__ == "__main__":
    main()
