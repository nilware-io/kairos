# SPDX-License-Identifier: MIT
"""Stage 4Σ audit: how much of P1 sits at a probable missing mark in the PC text:
previous mark none, word capitalised and a function word other than I (He, But, And, The...).
Reads where_words.csv.gz; no torch. Run: python3 runs/2026-12-01/stage4p/audit/where_missing_mark.py"""
import csv, gzip, re
from pathlib import Path
import sys
sys.path.insert(0, "/home/skmp/projects/kairos/kairos/runs/2026-12-01/stage4p/audit")
F = Path(__file__).with_name("where_words.csv.gz")
FUNC = set("he she it they we you but and though then so the a an there his her their this that when if as or yet now what how why where".split())
rows = list(csv.DictReader(gzip.open(F, "rt", encoding="utf-8")))
tot = sum(float(r[f"P1_s{s}"]) for r in rows for s in range(3)) / 3
def word(r): return re.sub(r"^[^A-Za-z0-9]+", "", r["word"])
groups = {}
for r in rows:
    w = word(r)
    cap = w[:1].isupper() and w.lower() != "i" and not w.lower().startswith("i'")
    if r["mark_before"] == "none" and cap and re.sub(r"[^a-z']", "", w.lower()) in FUNC:
        g = "none+Cap function word (missing mark?)"
    elif r["mark_before"] == "none" and cap:
        g = "none+Cap other (names...)"
    else:
        g = "rest"
    m = sum(float(r[f"P1_s{s}"]) for s in range(3)) / 3
    a = groups.setdefault(g, [0, 0.0, [0.0] * 3])
    a[0] += 1; a[1] += m
    for s in range(3): a[2][s] += float(r[f"P1_s{s}"])
for g, (n, sm, ps) in groups.items():
    print(f"{g:42} n {n:7d}  d/word {sm/n:+.4f}  per-seed {[round(x/n,4) for x in ps]}  share {100*sm/tot:.1f}%")
