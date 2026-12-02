# SPDX-License-Identifier: MIT
"""Independent recomputation of Stage 4Σ primary tests from raw per-unit nats.
Does not import stage4p. numpy float64 + math.fsum throughout.
Run: heavy .venv/bin/python runs/2026-12-01/stage4p/audit/recompute_primary.py"""
import json, math, statistics
from pathlib import Path
import numpy as np
import torch

C = Path.home() / ".cache/kairos/stage4p"
REPO = Path("/home/skmp/projects/kairos/kairos")
DEC = json.loads((REPO / "runs/2026-12-01/stage4p/decision.json").read_text())
CONDS = ("nopunct", "punct"); MODELS = ("index", "next", "next_shuffled", "next_strat"); SEEDS = (0, 1, 2)
LONG = 1.0

meta = {}
for c in CONDS:
    m = torch.load(C / f"valid_{c}_meta.pt", weights_only=False)
    meta[c] = {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in m.items()}
N = {}
for c in CONDS:
    for m in MODELS:
        for s in SEEDS:
            d = torch.load(C / f"nats_{c}_{m}_seed{s}.pt", weights_only=False)
            N[(c, m, s)] = {k: d[k].double().numpy() for k in ("step0", "final")}

out = {"checks": {}, "tests": {}, "R": {}, "discrepancies": []}
ck = out["checks"]
W = meta["nopunct"]["words"]
ck["words_equal_across_conds"] = (W == meta["punct"]["words"])
for c in CONDS:
    wid = meta[c]["wid"]
    ck[f"{c}_units"] = int(len(wid))
    ck[f"{c}_wid_monotone"] = bool(np.all(np.diff(wid) >= 0))
    ck[f"{c}_all_words_covered"] = bool(len(np.unique(wid)) == W)
    for k in N:
        if k[0] == c:
            for w in ("step0", "final"):
                assert len(N[k][w]) == len(wid), (k, w)

# per-word cls/gap must agree between conditions (same word set, same silences)
def per_word_first(c, key):
    wid = meta[c]["wid"]; v = meta[c][key]
    _, idx = np.unique(wid, return_index=True)
    return v[idx]
for key in ("cls_before", "gap_before"):
    a, b = per_word_first("nopunct", key), per_word_first("punct", key)
    if key == "gap_before":
        ck[f"{key}_agree"] = bool(np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)]))
    else:
        ck[f"{key}_agree"] = bool(np.array_equal(a, b))
    # within a word all units must carry the same value
    for c in CONDS:
        wid = meta[c]["wid"]; v = meta[c][key].astype(np.float64)
        first = per_word_first(c, key).astype(np.float64)[wid]
        same = np.where(np.isnan(v), np.isnan(first), v == first)
        ck[f"{c}_{key}_constant_within_word"] = bool(same.all())

# NaN patterns: identical across every arm and seed, step0 and final, within a condition
for c in CONDS:
    ref = np.isnan(N[(c, "index", 0)]["final"])
    ok = all(np.array_equal(np.isnan(N[(c, m, s)][w]), ref) for m in MODELS for s in SEEDS for w in ("step0", "final"))
    ck[f"{c}_nan_pattern_identical_all_24x2"] = bool(ok)
    ck[f"{c}_nan_units"] = int(ref.sum())
    ck[f"{c}_nan_content_units"] = int((ref & meta[c]["content"]).sum())

# words: fully scored (no NaN unit in either cond), has a previous word
cls = per_word_first("nopunct", "cls_before").astype(int)
gap = per_word_first("nopunct", "gap_before")
full = np.ones(W, bool)
for c in CONDS:
    bad = np.zeros(W, bool); bad[meta[c]["wid"][np.isnan(N[(c, "index", 0)]["final"])]] = True
    full &= ~bad
scored = full & (cls >= 0)
ck["words_with_nan_unit_excluded"] = int((~full).sum())
ck["words_with_nan_unit_but_prev_word"] = int((~full & (cls >= 0)).sum())
# content-unit counts per word per cond
ncont = {c: np.bincount(meta[c]["wid"], weights=meta[c]["content"].astype(float), minlength=W) for c in CONDS}
ck["scored_words_zero_content_units"] = {c: int(((ncont[c] == 0) & scored).sum()) for c in CONDS}
ck["scored_words_content_count_differs"] = int(((ncont["nopunct"] != ncont["punct"]) & scored).sum())
slices = {"all": scored, "no_utterance_change": scored & (cls != 3),
          "no_utterance_change_or_long": scored & (cls != 3) & ~(gap >= LONG)}
ck["word_counts"] = {k: int(v.sum()) for k, v in slices.items()}
for k, v in ck["word_counts"].items():
    if DEC["words"][k] != v:
        out["discrepancies"].append(f"word count {k}: mine {v} vs {DEC['words'][k]}")

def wsum(c, m, s, part="content", when="final"):
    x = N[(c, m, s)][when]; wid = meta[c]["wid"]
    sel = ~np.isnan(x)
    if part == "content":
        sel &= meta[c]["content"]
    return np.bincount(wid[sel], weights=x[sel], minlength=W)

def mean(v, sl):
    return math.fsum(v[slices[sl]]) / int(slices[sl].sum())

def test(c, ma, mb, sl):
    va = [mean(wsum(c, ma, s), sl) for s in SEEDS]
    vb = [mean(wsum(c, mb, s), sl) for s in SEEDS]
    d = [x - y for x, y in zip(va, vb)]
    sig = max(float(np.std(va, ddof=1)), float(np.std(vb, ddof=1)))
    dm = math.fsum(d) / 3
    # alternative: sd of paired differences (not the house rule; reported for robustness)
    sd_d = float(np.std(d, ddof=1))
    return {"va": va, "vb": vb, "d": d, "d_mean": dm, "sigma": sig, "passes": dm > 0 and dm > 2 * sig and min(d) > 0,
            "z_house": dm / sig, "sd_paired_d": sd_d, "min_d": min(d)}

spec = {"P1_punct_strat_all": ("punct", "next_strat", "next", "all"),
        "P1u_punct_strat_no_utt": ("punct", "next_strat", "next", "no_utterance_change"),
        "P1ul_punct_strat_no_utt_or_long": ("punct", "next_strat", "next", "no_utterance_change_or_long"),
        "P0_nopunct_full_all": ("nopunct", "next_shuffled", "next", "all"),
        "P0u_nopunct_full_no_utt": ("nopunct", "next_shuffled", "next", "no_utterance_change"),
        "P0ul_nopunct_full_no_utt_or_long": ("nopunct", "next_shuffled", "next", "no_utterance_change_or_long"),
        "T1_punct_full_all": ("punct", "next_shuffled", "next", "all"),
        "T1u_punct_full_no_utt": ("punct", "next_shuffled", "next", "no_utterance_change")}
for k, (c, a, b, sl) in spec.items():
    t = test(c, a, b, sl); out["tests"][k] = t
    D = DEC["tests"][k]
    for f1, f2 in (("va", "values_a"), ("vb", "values_b"), ("d", "d")):
        for i, (x, y) in enumerate(zip(t[f1], D[f2])):
            if abs(x - y) > 1e-9:
                out["discrepancies"].append(f"{k} {f2}[{i}] mine {x!r} dec {y!r}")
    for f in ("d_mean", "sigma"):
        if abs(t[f] - D[f]) > 1e-9:
            out["discrepancies"].append(f"{k} {f} mine {t[f]!r} dec {D[f]!r}")
    if t["passes"] != D["passes"]:
        out["discrepancies"].append(f"{k} passes mine {t['passes']} dec {D['passes']}")
    t["max_abs_diff_vs_decision"] = max([abs(x - y) for f1, f2 in (("va", "values_a"), ("vb", "values_b"), ("d", "d"))
                                         for x, y in zip(t[f1], D[f2])] + [abs(t["d_mean"] - D["d_mean"]), abs(t["sigma"] - D["sigma"])])

T = out["tests"]
for key, (p, n) in {"R_strat_all": ("P1_punct_strat_all", "P0_nopunct_full_all"),
                    "R_strat_no_utterance_change": ("P1u_punct_strat_no_utt", "P0u_nopunct_full_no_utt"),
                    "R_strat_no_utterance_change_or_long": ("P1ul_punct_strat_no_utt_or_long", "P0ul_nopunct_full_no_utt_or_long"),
                    "R_full_all": ("T1_punct_full_all", "P0_nopunct_full_all"),
                    "R_full_no_utterance_change": ("T1u_punct_full_no_utt", "P0u_nopunct_full_no_utt")}.items():
    r = T[p]["d_mean"] / T[n]["d_mean"]; ps = [x / y for x, y in zip(T[p]["d"], T[n]["d"])]
    out["R"][key] = {"ratio_of_means": r, "per_seed": ps}
    D = DEC["remaining_fraction"][key]
    diff = max([abs(r - D["ratio_of_means"])] + [abs(x - y) for x, y in zip(ps, D["per_seed"])])
    out["R"][key]["max_abs_diff_vs_decision"] = diff
    if diff > 1e-9:
        out["discrepancies"].append(f"{key} diff {diff}")

# step-0 gate: every next* equals its index arm at step 0, per cond and seed
gate = 0.0; per = {}
for c in CONDS:
    for s in SEEDS:
        ref = N[(c, "index", s)]["step0"]
        for m in MODELS[1:]:
            x = N[(c, m, s)]["step0"]; ok = ~np.isnan(ref)
            g = float(np.max(np.abs(x[ok] - ref[ok]))); per[f"{c}_{m}_s{s}"] = g; gate = max(gate, g)
    # index step0 identical across seeds? (same pretrained init + new layers seeded)
    per[f"{c}_index_step0_seed_spread"] = float(max(np.nanmax(np.abs(N[(c, "index", s)]["step0"] - N[(c, "index", 0)]["step0"])) for s in SEEDS))
    # training moved the models
    per[f"{c}_min_final_vs_step0_meanabs"] = float(min(np.nanmean(np.abs(N[(c, m, s)]["final"] - N[(c, m, s)]["step0"])) for m in MODELS for s in SEEDS))
    # arms are not byte-identical copies of each other at final
    per[f"{c}_min_final_strat_vs_next_meanabs"] = float(min(np.nanmean(np.abs(N[(c, "next_strat", s)]["final"] - N[(c, "next", s)]["final"])) for s in SEEDS))
ck["step0_gate_max"] = gate; ck["step0_gate_detail"] = per
if abs(gate - DEC["step0_max_gap_nats"]) > 1e-9:
    out["discrepancies"].append(f"gate mine {gate} dec {DEC['step0_max_gap_nats']}")
print(json.dumps(out, indent=1, ensure_ascii=False))
(REPO / "runs/2026-12-01/stage4p/audit/recompute_primary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
