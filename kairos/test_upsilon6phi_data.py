# SPDX-License-Identifier: MIT
"""Run: python test_upsilon6phi_data.py   (CPU, seconds)

Needs the Zenodo TextGrids and the LibriSpeech metadata in the cache. The
last group runs only if a small corpus was built
(`upsilon6phi_data.py build --subsets dev-clean train-clean-100 train-other-500 --limit-chapters 4`
then `variants --corpora train_lim4 control_b_lim4 control_a_lim4`)."""

import random
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

import stage4p
import upsilon6phi_data as U

# U1: vocabulary
assert len(U.PHONES) == 69 and U.V == 143 and len(set(U.PHONES)) == 69
ids = [U.phone_id(p, f) for p in U.PHONES for f in (True, False)]
assert sorted(ids) == list(range(5, 143))
assert all(U.is_initial(U.phone_id(p, True)) and not U.is_initial(U.phone_id(p, False)) for p in U.PHONES)
assert all(U.base_phone(U.phone_id(p, f)) == p for p in U.PHONES for f in (True, False))
assert U.is_initial(U.SPN) and not U.is_initial(U.PAD) and U.unit_name(U.phone_id("AA1", True)) == "^AA1"
assert U.IS_VOWEL.sum() == 2 * 45 and not U.IS_VOWEL[U.SPN]
assert len(U.VOCAB) == U.V and U.VOCAB[:5] == U.SPECIALS and U.VOCAB[U.phone_id("T", False)] == "T"
assert np.array_equal(U.IS_INITIAL, [bool(U.is_initial(i)) for i in range(U.V)])
# V-womb classes: specials alone, then (class, word position); every phone of a class shares its position
assert U.N_CLASS == 25 and list(U.CLASS_OF[:5]) == [0, 1, 2, 3, 4] and U.CLASS_OF.max() == U.N_CLASS - 1
assert all((U.CLASS_OF[i] % 2 == 1) == bool(U.is_initial(i)) for i in range(5, U.V))
assert U.CLASS_NAMES[U.CLASS_OF[U.phone_id("ER1", True)]] == "^vowel1" and U.CLASS_NAMES[U.CLASS_OF[U.phone_id("HH", False)]] == "HH"
print("U1 ok: 69 phones, V = 143, VOCAB, 25 V-womb classes")

# U2: parsing three real TextGrids
CH = U.ZENODO / "dev-clean" / "1272" / "128104"
paths = [CH / f"1272-128104-{k:04d}.TextGrid" for k in range(3)]
utts = []
for path in paths:
    u = U.parse_utterance(path)
    words, phones, xmax = U.read_textgrid(path)
    assert u["xmax"] == xmax
    real = [w for w in words if w[2]]
    assert [w[0] for w in u["words"]] == [w[2] for w in real]
    n_ph = 0
    for (t, a, b, units), (a2, b2, _) in zip(u["words"], real):
        assert (a, b) == (a2, b2) and sum(d for _, d in units) == b - a
        assert U.is_initial(units[0][0]) and not any(U.is_initial(x) for x, _ in units[1:])
        assert all(d >= U.MIN_MS and d % U.GRID_MS == 0 for _, d in units)
        n_ph += len(units)
    assert n_ph == sum(p[2] not in U.SILENCE for p in phones)
    utts.append(u)
w0 = utts[0]["words"][0]
assert w0[:3] == ["mister", 500, 800]
assert [(U.unit_name(x), d) for x, d in w0[3]] == [("^M", 100), ("IH1", 30), ("S", 50), ("T", 70), ("ER0", 50)]
print("U2 ok: 3 TextGrids parsed; phones tile words; stress kept")

# U3: spn, silence inside a word, apostrophe splits, PC matching
TG = '''File type = "ooTextFile"
Object class = "TextGrid"
xmin = 0.0
xmax = 2.000
tiers? <exists>
size = 2
item []:
\titem [1]:
\t\tclass = "IntervalTier"
\t\tname = "words"
\t\txmin = 0.0
\t\txmax = 2.000
\t\tintervals: size = 6
''' + "".join(f'\t\t\tintervals [{i}]:\n\t\t\t\txmin = {a}\n\t\t\t\txmax = {b}\n\t\t\t\ttext = "{t}"\n' for i, (a, b, t) in enumerate(
    [(0.0, 0.2, ""), (0.2, 0.5, "quilter"), (0.5, 0.6, "s"), (0.6, 0.9, "<unk>"), (0.9, 1.5, "a"), (1.5, 2.0, "")], 1)) + '''\titem [2]:
\t\tclass = "IntervalTier"
\t\tname = "phones"
\t\txmin = 0.0
\t\txmax = 2.000
\t\tintervals: size = 8
''' + "".join(f'\t\t\tintervals [{i}]:\n\t\t\t\txmin = {a}\n\t\t\t\txmax = {b}\n\t\t\t\ttext = "{t}"\n' for i, (a, b, t) in enumerate(
    [(0.0, 0.2, "sil"), (0.2, 0.3, "K"), (0.3, 0.4, "sp"), (0.4, 0.5, "ER0"), (0.5, 0.6, "Z"), (0.6, 0.9, "spn"),
     (0.9, 1.5, "AH0"), (1.5, 2.0, "sil")], 1))
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "x.TextGrid"
    p.write_text(TG, encoding="utf-8")
    st = Counter()
    u = U.parse_utterance(p, st)
assert st["silence_inside_word"] == 1 and st["spn_words"] == 1
assert [(U.unit_name(x), d) for x, d in u["words"][0][3]] == [("^K", 200), ("ER0", 100)]   # inner sp -> phone before
assert u["words"][2][3] == [(U.SPN, 300)]
m = U.match_pc("Quilter's Bozzle, a.", [w[0] for w in u["words"]])
assert m == (["Quilter's", "Bozzle,", "a."], [[0, 1], [2], [3]])
mw = U.merge_words(u["words"], m[1])
assert mw[0][:3] == ["quilters", 200, 600]
assert [(U.unit_name(x), d) for x, d in mw[0][3]] == [("^K", 200), ("ER0", 100), ("Z", 100)]
assert U.merge_words([["d", 0, 100, [(U.phone_id("D", True), 100)]], ["<unk>", 100, 400, [(U.SPN, 300)]]],
                     [[0, 1]])[0][3] == [(U.SPN, 400)]
assert U.match_pc("D'Avrigny ran.", ["d", "<unk>", "ran"]) == (["D'Avrigny", "ran."], [[0, 1], [2]])
assert U.match_pc("He ran.", ["he", "<unk>"]) == (["He", "ran."], [[0], [1]])
assert U.match_pc("He ran.", ["he", "walked"]) is None and U.match_pc("He ran.", ["he"]) is None
assert U.match_pc("Well -- no.", ["well", "no"])[0] == stage4p.display_words("Well -- no.", ["well", "no"])
print("U3 ok: spn word, inner silence, apostrophe splits, PC matching")

# U4: clock reconstruction (one clock per run; documents restart at 0)
pc = stage4p.read_pc("dev-clean")
run = []
for path, u in zip(paths, utts):
    m = U.match_pc(pc[path.stem], [w[0] for w in u["words"]])
    assert m is not None
    run.append((dict(u, words=U.merge_words(u["words"], m[1])), m[0]))
true_on, off, prev = [], 0, None
for u, _ in run:        # across an utterance change the constructed gap (trailing + leading) is on the 10 ms grid
    if prev is not None:
        end, a0 = prev["words"][-1][2], u["words"][0][1]
        off += end + U.grid_round(prev["xmax"] - end + a0) - a0
    true_on += [off + w[1] for w in u["words"]]
    prev = u
words = U.run_words(run)
assert len(words) == len(true_on) and sum(w[4] for w in words) == 3
for keep in (U.MAX_DOC, 40):
    docs = U.cut_docs(words, keep)
    assert sum(map(len, docs)) == len(words) and all(sum(len(w[0]) for w in d) <= keep for d in docs)
    p = U.pack_docs(docs)
    doff = np.concatenate([[0], np.cumsum(p["doc_len"])])
    woff = np.concatenate([[0], np.cumsum(p["word_len"])])
    wdoc = np.repeat(np.arange(len(docs)), p["doc_nw"])
    t_all = []
    for d in range(len(docs)):
        lo, hi = doff[d], doff[d + 1]
        g, du = p["gap_ms"][lo:hi].astype(np.int64), p["dur_ms"][lo:hi].astype(np.int64)
        assert g[0] == 0
        t = np.concatenate([[0], np.cumsum(du[:-1] + g[1:])])  # t_i = t_{i-1} + d_{i-1} + gamma_i
        t_all.append(t + true_on[int(np.flatnonzero(wdoc == d)[0])])
    t_all = np.concatenate(t_all)
    assert np.array_equal(t_all[woff[:-1]], np.array(true_on)), "word onsets"
    within = np.ones(len(t_all), bool)
    within[woff[:-1]] = False
    assert (p["gap_ms"][within] == 0).all()
    if keep == 40:
        assert len(docs) > 3
print(f"U4 ok: onsets rebuilt exactly from durations and gaps ({len(words)} words, with and without cuts)")


# U5: joint block rules on a hand-made corpus
def corpus(docs):
    """docs: lists of words; a word is (units, durs, gap_before, mark, utt_end)."""
    p = U.pack_docs([[[list(u), list(d), g, m, e] for u, d, g, m, e in doc] for doc in docs])
    return {"unit": p["unit"], "dur_ms": p["dur_ms"], "gap_ms": p["gap_ms"],
            "doc_off": np.concatenate([[0], np.cumsum(p["doc_len"])]),
            "word_off": np.concatenate([[0], np.cumsum(p["word_len"])]),
            "w_mark": p["w_mark"], "w_utt_end": p["w_utt_end"],
            "w_doc": np.repeat(np.arange(len(docs), dtype=np.int32), p["doc_nw"])}


P = lambda s, f=False: U.phone_id(s, f)
A = ([P("AH0", True), P("N")], [50, 60], 0, 0, False)             # 2 units
b = ([P("T", True)], [70], 100, 0, False)                           # 1 unit
C = ([P("K", True), P("AE1"), P("T")], [80, 90, 100], 200, 0, False)
D = ([U.SPN], [400], 300, 0, False)                                 # spn word
E = ([P("IY1", True), P("T")], [110, 120], 0, 0, False)
c = corpus([[A, b, C, D, E]])
wi = U.word_index(c)
st = U.strata(c, wi)
assert st.tolist() == [-1, 0, 0, 0, 0]
mu = np.zeros(U.V)
rng = np.random.default_rng(0)
mu[5:] = rng.normal(-2.5, 0.3, U.V - 5)
bw, bdoc, bst = U.boundaries(c, wi, st)
gap, dur = np.asarray(c["gap_ms"]), np.asarray(c["dur_ms"])
g2, d2, _ = U.joint_block(c, wi, mu, bw, np.arange(4), gap, dur)
assert np.array_equal(g2, gap) and np.array_equal(d2, dur), "identity order must rebuild durations exactly"
# boundaries: k0 before b, k1 before C, k2 before D, k3 before E. Swap k0 <-> k1.
g2, d2, n = U.joint_block(c, wi, mu, bw, np.array([1, 0, 2, 3]), gap, dur)
# units: 0 ^AH0, 1 N, 2 ^T(b), 3 ^K, 4 AE1, 5 T, 6 spn, 7 ^IY1, 8 T
r = np.log(dur / 1000) - mu[c["unit"]]
reb = lambda i, j: U.rebuild_ms(mu[c["unit"][i]] + r[j])
assert g2[2] == gap[3] and g2[3] == gap[2]
assert d2[1] == reb(1, 2) and d2[2] == reb(2, 1)          # last-of slots swapped (b's unit is a last-of slot)
assert d2[3] == dur[3], "k0 has no first-of slot (b has 1 unit): C's first unit keeps its own"
assert d2[0] == dur[0] and (d2[4:] == dur[4:]).all() and n == 4   # rebuilt slots, incl. the unmoved k2, k3
# swap k1 <-> k3: C's first unit takes E's first resid; b (last of k1) takes D's last (spn: slot empty, keeps own)
g2, d2, _ = U.joint_block(c, wi, mu, bw, np.array([0, 3, 2, 1]), gap, dur)
assert d2[2] == dur[2] and d2[6] == dur[6], "spn never in a block"
assert d2[3] == reb(3, 7) and d2[7] == reb(7, 3)
assert g2[3] == gap[7] and g2[7] == gap[3]
# swap k2 <-> k3: D (spn, target last-of slot of k3) keeps its duration; C's last (k2) gets nothing from spn
g2, d2, _ = U.joint_block(c, wi, mu, bw, np.array([0, 1, 3, 2]), gap, dur)
assert d2[6] == dur[6] and d2[5] == dur[5] and d2[7] == dur[7] and g2[6] == gap[7] and g2[7] == gap[6]
print("U5 ok: joint block (single-unit words, spn, identity rebuild)")

# U6: all variants on a random corpus keep the invariants
R = random.Random(5)
docs = []
for di in range(30):
    doc = []
    for wj in range(R.randint(2, 60)):
        if R.random() < 0.03:
            doc.append(([U.SPN], [R.choice([300, 500])], 0, 0, False))
            continue
        n = R.choice([1, 1, 2, 3, 4])
        u = [P(R.choice(U.PHONES), k == 0) for k in range(n)]
        doc.append((u, [R.randrange(30, 200, 10) for _ in u], 0, R.randrange(8), R.random() < 0.1))
    doc = [(u, d, 0 if i == 0 else R.choice([0, 0, 0, 30, 50, 120, 400]), m, e) for i, (u, d, g, m, e) in enumerate(doc)]
    docs.append(doc)
c = corpus(docs)
out = U.variants_of(c, mu, "test", seeds=(0, 1), planted_f=1.0)
assert set(out) >= {"shuffled_s0", "strat_s1", "stratB_s0", "gstrat_s0", "dshuf_s1", "planted", "planted_strat_s0"}
assert not np.array_equal(out["strat_s0"][0], out["stratB_s0"][0])
assert np.array_equal(out["planted_strat_s0"][1], out["strat_s0"][1]), "same permutation stream as strat"
wi = U.word_index(c)
st = U.strata(c, wi)
bw = np.flatnonzero(st >= 0)
fu = wi["w_first"][bw]
spn = np.asarray(c["unit"]) == U.SPN
for v, (g2, d2, _) in out.items():
    assert (d2[spn] == c["dur_ms"][spn]).all(), v
    assert (d2 >= U.MIN_MS).all() and (d2 % U.GRID_MS == 0).all(), v
    sv = np.zeros_like(st) if v.startswith("shuffled") else st   # shuffled: one stratum per document
    for s in range(U.N_STRATA):          # multiset per (document, stratum), checked independently here
        for d in range(len(docs)):
            m = (sv[bw] == s) & (c["w_doc"][bw] == d)
            assert sorted(g2[fu[m]]) == sorted(c["gap_ms"][fu[m]]), (v, s, d)
    assert (g2[c["doc_off"][:-1]] == 0).all()
assert np.array_equal(out["gstrat_s0"][1], c["dur_ms"]) and np.array_equal(out["dshuf_s0"][0], c["gap_ms"])
# planted with f = 1: inside every (document, stratum), vowel-initial words hold the largest positive gaps
gp = out["planted"][0]
vow = U.IS_VOWEL[c["unit"][fu]]
for s in range(U.N_STRATA):
    for d in range(len(docs)):
        m = (st[bw] == s) & (c["w_doc"][bw] == d) & (c["gap_ms"][fu] > 0)
        if (m & vow).any() and (m & ~vow).any():
            assert gp[fu[m & vow]].min() >= gp[fu[m & ~vow]].max()
assert U.rng_string("train", "strat", 0) == f"{U.timing.DATA_SEED}:strat6phi:train:0"       # spec §3.7
assert out["strat_s0"][2]["rng"] == U.rng_string("test", "strat", 0)
print(f"U6 ok: {len(out)} variants keep units, multisets per stratum, spn durations, grid; planted ranks vowels first")

# U7: splits are disjoint
sp = U.make_splits()
cm = U.chapter_meta()
spk = {k: {c.split("/")[1] for c in sp[k]} for k in U.SPLITS}
book = {k: {cm[c.split("/")[2]]["book"] for c in sp[k]} for k in U.SPLITS}
chs = {k: set(sp[k]) for k in U.SPLITS}
assert not (chs["control_a"] & chs["train"]) and not (chs["control_b"] & chs["train"]) and not (chs["control_a"] & chs["control_b"])
assert not (spk["control_b"] & spk["train"]) and not (spk["control_a"] & spk["train"])
assert not (book["control_b"] & book["train"]) and not (book["control_a"] & book["train"])
assert all(c.startswith("train-other-500/") for c in sp["control_b"])
assert 99 <= sp["report"]["hours_metadata"]["control_b"] < 102
assert len(chs["control_a"]) == 365 and sp["report"]["book_overlap"]["train_all_chapters_sharing_book_with_control_a"] == 1175
assert U.make_splits()["control_b"] == sp["control_b"], "deterministic"
print("U7 ok: splits disjoint in chapters, speakers and books;", sp["report"]["chapters"])

# U7b: control_a is the Υ4Σ utterance set (design §4.3); build may use no other control_a utterance
pc = stage4p.read_pc("dev-clean")
pcc = {k: v for k, v in pc.items() if k.startswith("1272-128104-")}
st0, st1, st2 = Counter(), Counter(), Counter()
full = U.chapter_docs("dev-clean", "1272", "128104", pcc, st0)
assert U.chapter_docs("dev-clean", "1272", "128104", pcc, st1, allowed=set()) == [] and st1["not_in_y4s_set"] > 0
assert U.chapter_docs("dev-clean", "1272", "128104", pcc, st2, allowed=set(pcc)) == full
y4s = U.y4s_control_a_uids(("dev-clean",))
splits_file = U.CACHE / "splits.json"
if splits_file.exists() and "control_a_uids" in U.load_splits():
    ca = U.load_splits()["control_a_uids"]
    assert len(ca) == 10_423 and set(y4s) <= set(ca) and all(u.split("-")[0] for u in ca)
    print(f"U7b ok: control_a restricted to the Υ4Σ set ({len(ca)} utterances; dev-clean {len(y4s)})")
else:
    print("U7b ok without splits.json control_a_uids: rerun `splits`")

# U8: the small real corpus, if built
name = "train_lim4"
if (U.corpus_dir(name) / "meta.json").exists():
    c = U.load_corpus(name)
    wi = U.word_index(c)
    st = U.strata(c, wi)
    dl = np.diff(c["doc_off"])
    assert dl.max() <= U.MAX_DOC and (c["gap_ms"][c["doc_off"][:-1]] == 0).all()
    assert (c["gap_ms"][~wi["first"]] == 0).all() and (c["unit"] < U.V).all() and (c["unit"] >= 4).all()
    assert np.array_equal(U.is_initial(c["unit"]), wi["first"]), "initial ids exactly at word starts"
    assert (c["dur_ms"] >= U.MIN_MS).all() and (c["dur_ms"] % U.GRID_MS == 0).all()
    assert st.min() == -1 and st.max() < U.N_STRATA and len(np.unique(st[st >= 0])) >= 12
    assert (st == -1).sum() == len(dl)
    for v in c["meta"].get("variants", {}):
        cv = U.load_corpus(name, v)
        assert len(cv["gap_ms"]) == len(c["unit"]) and len(cv["dur_ms"]) == len(c["unit"])
    assert U.stage0.sha256(U.corpus_dir(name) / "unit.npy") == c["meta"]["sha256"]["unit.npy"]
    U.check_corpus(c, sorted(c["meta"].get("variants", {})))      # the §2 contract, base and every variant
    U.check_corpus(c, sorted(c["meta"].get("variants", {})), chunk=3000)   # streamed over many document ranges
    mu = np.load(U.corpus_dir(name) / "dur_mu.npy")
    assert mu.shape == (U.V,) and np.isfinite(mu).all()
    print(f"U8 ok: {name}: {len(dl)} documents, {len(c['unit'])} units, {len(c['meta'].get('variants', {}))} variants;",
          f"strata used {len(np.unique(st[st >= 0]))} of {U.N_STRATA}")
else:
    print("U8 skipped: no small corpus built")
print("all upsilon6phi_data tests passed")
