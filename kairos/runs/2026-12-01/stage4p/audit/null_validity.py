# SPDX-License-Identifier: MIT
# Stage 4Σ audit (exploratory, after the runs, no training): is the stratified null a null for
# "punctuation only"?  (a) within-stratum dependence of the silence on other visible covariates and
# where P1 sits along them; (b) P1 = information (strat model on real silences) + damage.
# Needs cross_eval.py first. Run:
#   heavy /home/skmp/projects/kairos/kairos/.venv/bin/python runs/2026-12-01/stage4p/audit/null_validity.py
# Writes runs/2026-12-01/stage4p/audit/null_validity.json
import sys, json, math, random, statistics as st, collections
sys.path.insert(0, "/home/skmp/projects/kairos/kairos")
import torch
import stage1, stage1b, stage4p

C = stage4p.CACHE; X = C / "audit"
OUTJ = stage4p.HERE / "runs" / "2026-12-01" / "stage4p" / "audit" / "null_validity.json"
SEEDS = (0, 1, 2)
tok = stage1.tokenizer()
stats = collections.Counter()
segs = stage4p.load_split(stage1b.VALID_SETS, tok, stats)
meta = {c: stage4p.load(f"valid_{c}_meta") for c in stage4p.CONDS}
W = meta["punct"]["words"]
assert sum(map(len, segs)) == W

# ---------------------------------------------------------------- per-word covariates
G = lambda: [float("nan")] * W
gap, cls, strat_mark, strat_utt, pos, seglen, tstart, prevdur, since_utt, since_mark, to_utt_end = (G() for _ in range(11))
word_norm = [""] * W
base = 0
for seg in segs:
    n = len(seg)
    su, sm = 0, 0
    # words to the end of the utterance (not visible to the model; for reference)
    ends = [0] * n
    k = 0
    for i in range(n - 1, -1, -1):
        ends[i] = k
        k = 0 if (i > 0 and seg[i - 1][4] == 3) else k + 1
    for i, w in enumerate(seg):
        g = base + i
        word_norm[g] = stage4p.norm(w[0])
        pos[g] = i; seglen[g] = n; tstart[g] = w[1] - seg[0][1]; to_utt_end[g] = ends[i]
        if i > 0:
            p = seg[i - 1]
            gap[g] = p[3]; cls[g] = p[4]; strat_mark[g] = stage4p.MARKS.index(stage4p.mark_class(p[6])); strat_utt[g] = int(p[4] == 3)
            prevdur[g] = p[2] - p[1]
            su = 0 if p[4] == 3 else su + 1
            sm = 0 if stage4p.mark_class(p[6]) != "none" else sm + 1
        since_utt[g] = su; since_mark[g] = sm
    base += n
T = lambda v, dt=torch.float64: torch.tensor(v, dtype=dt)
gap, cls, pos, seglen, tstart, prevdur, since_utt, since_mark, to_utt_end = map(T, (gap, cls, pos, seglen, tstart, prevdur, since_utt, since_mark, to_utt_end))
strat_mark, strat_utt = T(strat_mark), T(strat_utt)
# sanity against the stored meta
mg = torch.full((W,), float("nan"), dtype=torch.float64); mg[meta["punct"]["wid"]] = meta["punct"]["gap_before"]
assert torch.allclose(torch.nan_to_num(mg, -1.0), torch.nan_to_num(gap, -1.0)), "segments differ from stored meta"

# shuffled silences (exactly as stage4p.cmd_data built them) and a check against the stored data
gap_sh = {}
for s in SEEDS:
    sh = stage4p.shuffled(segs, "valid", s, "strat")
    v = G(); b = 0
    for seg in sh:
        for i in range(1, len(seg)):
            v[b + i] = seg[i - 1][3]
        b += len(seg)
    gap_sh[s] = T(v)
    dS = stage4p.load(f"valid_punct_strat_s{s}"); m = meta["punct"]
    fu = m["first"].nonzero()[:, 0]
    seg_of_unit = torch.searchsorted(dS["u_off"], fu, right=True) - 1
    # onset of each word relative to its segment start, recomputed from the shuffled segments
    ons = G(); b = 0
    for seg in sh:
        for i, w in enumerate(seg):
            ons[b + i] = w[1] - seg[0][1]
        b += len(seg)
    ons = T(ons)
    assert torch.allclose(dS["tau"][fu].double(), ons[m["wid"][fu]], atol=1e-3), f"shuffle s{s} does not reproduce stored tau"

# word frequency (valid counts, log), content units per word (punct condition)
cnt = collections.Counter(word_norm)
logf = T([math.log(cnt[w]) for w in word_norm])
units = torch.zeros(W, dtype=torch.float64)
mp = meta["punct"]
units.index_add_(0, mp["wid"][mp["content"]], torch.ones(int(mp["content"].sum()), dtype=torch.float64))
prev_units = torch.full((W,), float("nan"), dtype=torch.float64); prev_logf = prev_units.clone()
b = 0
for seg in segs:
    prev_units[b + 1:b + len(seg)] = units[b:b + len(seg) - 1]
    prev_logf[b + 1:b + len(seg)] = logf[b:b + len(seg) - 1]
    b += len(seg)

# ---------------------------------------------------------------- per-word nats
def pw(nats, c="punct"):
    m = meta[c]
    return stage4p.per_word(nats.float(), m, m["content"])
L = lambda p: torch.load(p, weights_only=False)
N = {}
for s in SEEDS:
    for arm in ("punct_index", "punct_next", "punct_next_strat", "punct_next_shuffled", "nopunct_next", "nopunct_next_shuffled", "nopunct_next_strat", "nopunct_index"):
        z = L(C / f"nats_{arm}_seed{s}.pt")
        c = arm.split("_")[0]
        N[(arm, s, "final")] = pw(z["final"], c); N[(arm, s, "step0")] = pw(z["step0"], c)
    for arm, dn in (("punct_next", "valid_punct"), ("punct_next_strat", "valid_punct"), ("punct_next", f"valid_punct_strat_s{s}"),
                    ("punct_next_shuffled", "valid_punct"), ("nopunct_next_shuffled", "valid_nopunct"), ("nopunct_next_strat", "valid_nopunct")):
        c = dn.split("_")[1]
        N[(arm, s, "on_" + dn.replace(f"_s{s}", ""))] = pw(L(X / f"x_{arm}_seed{s}_on_{dn}.pt"), c)

# scored words, exactly as cmd_compare
scored = torch.ones(W, dtype=torch.bool)
for c in stage4p.CONDS:
    bad = torch.zeros(W, dtype=torch.bool)
    bad[meta[c]["wid"][L(C / f"nats_{c}_index_seed0.pt")["final"].isnan()]] = True
    scored &= ~bad
scored &= ~cls.isnan()
noutt = scored & (cls != 3)
R = {"n_scored": int(scored.sum())}
fm = lambda v, m: float(v[m].mean())
def triple(f):
    v = [f(s) for s in SEEDS]
    return {"seeds": [round(x, 5) for x in v], "mean": round(st.fmean(v), 5), "sd": round(st.stdev(v), 5)}

# ---------------------------------------------------------------- (b) information vs damage
dec = {}
for nm, m in (("all", scored), ("no_utt", noutt)):
    chg = {s: (gap_sh[s] != gap) for s in SEEDS}
    r = {
        "sanity_next_reeval_maxdiff": max(float((N[("punct_next", s, "on_valid_punct")] - N[("punct_next", s, "final")])[m].abs().max()) for s in SEEDS),
        "P1 = strat_own - next": triple(lambda s: fm(N[("punct_next_strat", s, "final")] - N[("punct_next", s, "final")], m)),
        "info = strat_on_real - next": triple(lambda s: fm(N[("punct_next_strat", s, "on_valid_punct")] - N[("punct_next", s, "final")], m)),
        "damage = strat_own - strat_on_real": triple(lambda s: fm(N[("punct_next_strat", s, "final")] - N[("punct_next_strat", s, "on_valid_punct")], m)),
        "next_on_strat - next (real model fed strat silences)": triple(lambda s: fm(N[("punct_next", s, "on_valid_punct_strat")] - N[("punct_next", s, "final")], m)),
        "strat_on_real - index (strat model's own use of real silences+time)": triple(lambda s: fm(N[("punct_next_strat", s, "on_valid_punct")] - N[("punct_index", s, "final")], m)),
        "strat_own - index": triple(lambda s: fm(N[("punct_next_strat", s, "final")] - N[("punct_index", s, "final")], m)),
        "next - index (M3, leaky)": triple(lambda s: fm(N[("punct_next", s, "final")] - N[("punct_index", s, "final")], m)),
        "step0 strat - next (gate)": triple(lambda s: fm(N[("punct_next_strat", s, "step0")] - N[("punct_next", s, "step0")], m)),
        "T1 = shuffled_own - next": triple(lambda s: fm(N[("punct_next_shuffled", s, "final")] - N[("punct_next", s, "final")], m)),
        "T1 info = shuffled_on_real - next": triple(lambda s: fm(N[("punct_next_shuffled", s, "on_valid_punct")] - N[("punct_next", s, "final")], m)),
        "T1 damage": triple(lambda s: fm(N[("punct_next_shuffled", s, "final")] - N[("punct_next_shuffled", s, "on_valid_punct")], m)),
        "P0 = nopunct shuffled_own - next": triple(lambda s: fm(N[("nopunct_next_shuffled", s, "final")] - N[("nopunct_next", s, "final")], m)),
        "P0 info": triple(lambda s: fm(N[("nopunct_next_shuffled", s, "on_valid_nopunct")] - N[("nopunct_next", s, "final")], m)),
        "P0 damage": triple(lambda s: fm(N[("nopunct_next_shuffled", s, "final")] - N[("nopunct_next_shuffled", s, "on_valid_nopunct")], m)),
        "T0s = nopunct strat_own - next": triple(lambda s: fm(N[("nopunct_next_strat", s, "final")] - N[("nopunct_next", s, "final")], m)),
        "T0s info": triple(lambda s: fm(N[("nopunct_next_strat", s, "on_valid_nopunct")] - N[("nopunct_next", s, "final")], m)),
        "T0s damage": triple(lambda s: fm(N[("nopunct_next_strat", s, "final")] - N[("nopunct_next_strat", s, "on_valid_nopunct")], m)),
        "frac words whose gap_before moved": triple(lambda s: float(chg[s][m].double().mean())),
        "P1 on words with gap moved": triple(lambda s: fm(N[("punct_next_strat", s, "final")] - N[("punct_next", s, "final")], m & chg[s])),
        "P1 on words with gap unchanged": triple(lambda s: fm(N[("punct_next_strat", s, "final")] - N[("punct_next", s, "final")], m & ~chg[s])),
        "info on words with gap unchanged": triple(lambda s: fm(N[("punct_next_strat", s, "on_valid_punct")] - N[("punct_next", s, "final")], m & ~chg[s])),
        "share of P1 sum on unchanged-gap words": triple(lambda s: float((N[("punct_next_strat", s, "final")] - N[("punct_next", s, "final")])[m & ~chg[s]].sum() / (N[("punct_next_strat", s, "final")] - N[("punct_next", s, "final")])[m].sum())),
    }
    dec[nm] = r
R["b_decomposition_nats_per_word"] = dec

# ---------------------------------------------------------------- (a) within-stratum dependence
lg = torch.log(gap + 0.01)
stratum = strat_mark * 2 + strat_utt
sid = torch.full((W,), -1, dtype=torch.int64)
b = 0
for k, seg in enumerate(segs):
    sid[b:b + len(seg)] = k; b += len(seg)
covs = {"pos_in_segment": pos, "segment_len_words": seglen, "time_from_seg_start": tstart, "prev_word_dur": prevdur,
        "prev_word_units": prev_units, "prev_word_logfreq": prev_logf, "words_since_utt_start": since_utt,
        "words_since_last_mark": since_mark, "words_to_utt_end(not visible)": to_utt_end,
        "target_units": units, "target_logfreq": logf}
idx_nats = sum(N[("punct_index", s, "final")] for s in SEEDS) / 3
covs["target_index_surprisal"] = idx_nats

def rank(v):
    # average ranks for ties (gaps are exactly 0 for ~83% of words; index-order tie breaking would fake correlations)
    sv, order = v.sort()
    _, inv, cnt = torch.unique_consecutive(sv, return_inverse=True, return_counts=True)
    start = torch.cumsum(cnt, 0) - cnt
    avg = start.double() + (cnt.double() - 1) / 2
    r = torch.empty_like(v); r[order] = avg[inv]; return r
def demean(v, grp):
    u, inv = torch.unique(grp, return_inverse=True)
    s = torch.zeros(len(u), dtype=torch.float64).index_add_(0, inv, v)
    c = torch.zeros(len(u), dtype=torch.float64).index_add_(0, inv, torch.ones_like(v))
    return v - (s / c)[inv]
def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / (a.norm() * b.norm()))
m = scored
grp_s = stratum[m].long()
grp_ss = (sid[m] * 100 + stratum[m].long())          # the permutation unit: segment x stratum
y = lg[m]
var_tot = float(y.var())
R["a_gap_variance"] = {"var_log_gap": var_tot,
                       "explained_by_stratum": 1 - float(demean(y, grp_s).var()) / var_tot,
                       "explained_by_segment_x_stratum": 1 - float(demean(y, grp_ss).var()) / var_tot}
cc = {}
for k, v in covs.items():
    x = v[m]
    ok = ~x.isnan()
    # Spearman within stratum (ranks pooled after demeaning within stratum) and within segment x stratum
    rx, ry = rank(x[ok]), rank(y[ok])
    cc[k] = {"spearman_raw": round(corr(rx, ry), 4),
             "spearman_within_stratum": round(corr(demean(rx, grp_s[ok]), demean(ry, grp_s[ok])), 4),
             "spearman_within_seg_x_stratum": round(corr(demean(rx, grp_ss[ok]), demean(ry, grp_ss[ok])), 4)}
R["a_corr_gap_vs_covariate"] = cc
# per main stratum, within segment
per = {}
for sv in torch.unique(stratum[m]).tolist():
    mm = m & (stratum == sv)
    if int(mm.sum()) < 500:
        continue
    nm = f"{stage4p.MARKS[int(sv) // 2]}{'+utt' if int(sv) % 2 else ''}"
    yy = lg[mm]; gg = sid[mm]
    per[nm] = {"n": int(mm.sum()), "sd_log_gap": round(float(yy.std()), 3)}
    for k in ("pos_in_segment", "prev_word_units", "prev_word_logfreq", "words_since_last_mark", "words_since_utt_start", "target_logfreq", "target_units", "target_index_surprisal"):
        x = covs[k][mm]; ok = ~x.isnan()
        per[nm][k] = round(corr(demean(rank(x[ok]), gg[ok]), demean(rank(yy[ok]), gg[ok])), 3)
R["a_corr_within_segment_by_stratum"] = per
# multivariate: incremental R^2 of log gap from visible pre-word covariates within segment x stratum (OLS)
vis = ["pos_in_segment", "time_from_seg_start", "prev_word_dur", "prev_word_units", "prev_word_logfreq", "words_since_utt_start", "words_since_last_mark"]
tgt = ["target_units", "target_logfreq", "target_index_surprisal"]
def r2(names):
    Xm = torch.stack([covs[k][m] for k in names], 1)
    ok = ~Xm.isnan().any(1)
    Xd = torch.stack([demean(Xm[ok, j], grp_ss[ok]) for j in range(Xm.shape[1])], 1)
    yd = demean(y[ok], grp_ss[ok])
    beta = torch.linalg.lstsq(Xd, yd.unsqueeze(1)).solution
    return 1 - float((yd - (Xd @ beta)[:, 0]).var()) / float(yd.var())
R["a_R2_log_gap_within_seg_x_stratum"] = {"visible_pre_word": r2(vis), "target_word": r2(tgt), "both": r2(vis + tgt)}

# ---------------------------------------------------------------- (a) where P1 sits along covariates
dP1 = sum(N[("punct_next_strat", s, "final")] - N[("punct_next", s, "final")] for s in SEEDS) / 3
dI = sum(N[("punct_next_strat", s, "on_valid_punct")] - N[("punct_next", s, "final")] for s in SEEDS) / 3
tot = float(dP1[m].sum())
bins = {}
for k, v in list(covs.items()) + [("log_gap_real", lg)]:
    x = v[m]
    ok = ~x.isnan()
    qs = torch.quantile(x[ok], torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=torch.float64))
    bi = torch.bucketize(x, qs)
    rows = []
    for q in range(5):
        mm = ok & (bi == q)
        if int(mm.sum()) == 0:
            continue
        rows.append({"bin": q, "lo": round(float(x[mm].min()), 3), "hi": round(float(x[mm].max()), 3), "n": int(mm.sum()),
                     "P1_per_word": round(float(dP1[m][mm].mean()), 4), "info_per_word": round(float(dI[m][mm].mean()), 4),
                     "share_P1": round(float(dP1[m][mm].sum()) / tot, 3)})
    bins[k] = rows
R["a_P1_by_covariate_quintile"] = bins
# by stratum
bs = {}
for sv in torch.unique(stratum[m]).tolist():
    mm = (stratum[m] == sv)
    nm = f"{stage4p.MARKS[int(sv) // 2]}{'+utt' if int(sv) % 2 else ''}"
    bs[nm] = {"n": int(mm.sum()), "P1_per_word": round(float(dP1[m][mm].mean()), 4), "share_P1": round(float(dP1[m][mm].sum()) / tot, 3),
              "info_per_word": round(float(dI[m][mm].mean()), 4)}
R["a_P1_by_stratum"] = bs

# ---------------------------------------------------------------- (a) bound: finer null via a lookup of d on (stratum, real gap bin, given gap bin)
# d_hat(cell) = mean per-word P1 difference of words in that cell under the actual strat shuffle. A finer null
# (permutation within segment x stratum x covariate bin) is simulated and scored with the same lookup.
# Caveat: models are fixed (a finer-null model would be trained on finer data); this is a first-order bound.
GB = torch.tensor([-4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0], dtype=torch.float64)   # log(gap+0.01) edges
coarse = strat_mark.clone(); coarse[strat_utt == 1] = 8
def cell(gr, gs):
    return coarse.long() * 100 + torch.bucketize(torch.log(gr + 0.01), GB) * 10 + torch.bucketize(torch.log(gs + 0.01), GB)
def fine_perm(keys, seed):
    rng = random.Random(f"audit:{seed}")
    out = gap.clone()
    b = 0
    for seg in segs:
        n = len(seg)
        groups = collections.defaultdict(list)
        for i in range(1, n):
            groups[keys[b + i]].append(b + i)
        for g in groups.values():
            p = g[:]; rng.shuffle(p)
            for i, j in zip(g, p):
                out[i] = gap[j]
        b += n
    return out
bound = {}
for s in SEEDS:
    d = (N[("punct_next_strat", s, "final")] - N[("punct_next", s, "final")])
    ce = cell(gap, gap_sh[s])
    u, inv = torch.unique(ce[m], return_inverse=True)
    sm_ = torch.zeros(len(u), dtype=torch.float64).index_add_(0, inv, d[m]); cn = torch.zeros(len(u), dtype=torch.float64).index_add_(0, inv, torch.ones(int(m.sum()), dtype=torch.float64))
    table = dict(zip(u.tolist(), (sm_ / cn).tolist())); counts = dict(zip(u.tolist(), cn.tolist()))
    # fallback for unseen cells: mean d of the coarse stratum
    fb = {}
    for c in torch.unique(coarse[m]).tolist():
        fb[int(c)] = float(d[m & (coarse == c)].mean())
    def score(gs):
        ce2 = cell(gap, gs)[m].tolist(); co = coarse[m].long().tolist()
        miss = 0; acc = 0.0
        for c, cc_ in zip(ce2, co):
            if c in table and counts[c] >= 20:
                acc += table[c]
            else:
                acc += fb[cc_]; miss += 1
        return acc / len(ce2), miss / len(ce2)
    r = {"observed_P1": float(d[m].mean()), "lookup_actual_shuffle": score(gap_sh[s]), "lookup_identity": score(gap)}
    base_key = [None] * W
    for i in range(W):
        if not math.isnan(float(stratum[i])):
            base_key[i] = int(stratum[i])
    for k in ["pos_in_segment", "prev_word_units", "prev_word_logfreq", "words_since_last_mark", "words_since_utt_start", "prev_word_dur", "time_from_seg_start"]:
        v = covs[k]
        ok = ~v.isnan()
        qs = torch.quantile(v[ok & m], torch.tensor([1 / 3, 2 / 3], dtype=torch.float64))
        bi = torch.bucketize(v, qs).tolist()
        keys = [(base_key[i], bi[i]) for i in range(W)]
        r[f"finer_by_{k}_terciles"] = score(fine_perm(keys, s))
    # all visible pre-word covariates jointly (terciles of 3 strongest)
    tri = {}
    for k in ["pos_in_segment", "prev_word_units", "words_since_last_mark"]:
        v = covs[k]; ok = ~v.isnan()
        qs = torch.quantile(v[ok & m], torch.tensor([1 / 3, 2 / 3], dtype=torch.float64)); tri[k] = torch.bucketize(v, qs).tolist()
    keys = [(base_key[i], tri["pos_in_segment"][i], tri["prev_word_units"][i], tri["words_since_last_mark"][i]) for i in range(W)]
    r["finer_by_pos_x_prevunits_x_sincemark"] = score(fine_perm(keys, s))
    # same-stratum control: a fresh strat shuffle (no finer key) with another rng, to see lookup noise
    r["fresh_strat_shuffle"] = score(fine_perm(base_key, s + 100))
    bound[s] = r
R["a_finer_null_lookup_bound"] = bound
OUTJ.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R, indent=1, ensure_ascii=False))
