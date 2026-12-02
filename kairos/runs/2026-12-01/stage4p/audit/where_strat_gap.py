# SPDX-License-Identifier: MIT
"""Stage 4Σ audit: split the P1 per-word gain by (real gap before, gap the strat
arm saw at the same word, per seed). Reads where_words.csv.gz (from where.py); no torch.
Run: python3 runs/2026-12-01/stage4p/audit/where_strat_gap.py"""
import csv, gzip
from pathlib import Path
F = Path(__file__).with_name("where_words.csv.gz")
rows = list(csv.DictReader(gzip.open(F, "rt", encoding="utf-8")))
nw = len(rows)
U_all = 241487  # placeholder, rescaled below with total
def gb(g):
    g = float(g)
    return "0" if g <= 1e-6 else "<0.1" if g < 0.1 else "0.1-0.3" if g < 0.3 else "0.3-1" if g < 1 else ">=1"
tot = sum(float(r[f"P1_s{s}"]) for r in rows for s in range(3)) / 3
for grp in ("none", "comma", "all"):
    acc = {}
    for r in rows:
        if grp != "all" and r["mark_before"] != grp:
            continue
        for s in range(3):
            k = (gb(r["gap_before"]), gb(r[f"strat_gap_s{s}"]))
            a = acc.setdefault(k, [0, 0.0])
            a[0] += 1; a[1] += float(r[f"P1_s{s}"])
    print(f"\n=== mark_before={grp}: real gap -> strat gap (pooled over seeds; n = word-seeds/3)")
    print(f"{'real':8} {'strat':8} {'n':>8} {'d/word':>8} {'share of P1':>11}")
    for k in sorted(acc):
        n, sm = acc[k]
        print(f"{k[0]:8} {k[1]:8} {n/3:8.0f} {sm/n:+8.4f} {100*sm/3/tot:10.1f}%")
