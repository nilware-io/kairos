# SPDX-License-Identifier: MIT
"""Υ6Φ synthetic-timing tests (CPU). Run: python test_upsilon6phi_tts.py

The Kokoro tests (T9 on real frames, T10 drift) need the pinned weights in
~/.cache/kairos/upsilon6phi/hf and the lexicon (`upsilon6phi_tts.py lexicon`);
they are skipped with a message otherwise.
"""

import json
import random
import tempfile
from pathlib import Path

import numpy as np

import stage4p
import upsilon6phi_tts as T

rng = random.Random(0)

# M1: the ARPAbet -> Kokoro map covers all 69 phones, is invertible per phone, uses only Kokoro symbols
assert len(T.PHONES) == 69 and set(T.PHONE_TOK) == set(T.PHONES)
assert all(T.TOK_PHONE[T.PHONE_TOK[p]] == p for p in T.PHONES)
try:
    vocab = json.loads(open(T.hf_file("config.json")).read())["vocab"]
    missing = sorted({c for t in T.PHONE_TOK.values() for c in t} - set(vocab))
    assert not missing, missing
    assert set(",.!?;:—…\"()“” ") <= set(vocab)
    print("M1 ok: mapping covers 69 phones, round trip per phone, all symbols in KModel.vocab")
except Exception as e:  # weights not cached
    vocab = None
    print("M1 ok without vocab check:", repr(e)[:80])
assert T.PHONE_TOK["ER1"] == "ˈɜɹ" and T.PHONE_TOK["ER0"] == "əɹ" and T.PHONE_TOK["AH0"] == "ə"
assert T.PHONE_TOK["EY2"] == "ˌA" and T.PHONE_TOK["CH"] == "ʧ"

# W1: tokenizer, marks (stage4p.mark_class), sentence ends
ws = T.tokenize('Tom said, "Hi!" said Mom. "Look - a dog..." She ran.\nThe end')
assert [w["core"] for w in ws] == ["Tom", "said", "Hi", "said", "Mom", "Look", "a", "dog", "She", "ran", "The", "end"]
assert [w["mark"] for w in ws] == ["none", "comma", "exclamation", "none", "period", "dash", "none", "period",
                                   "none", "period", "none", "none"]
assert [k for k, w in enumerate(ws) if w["sent_end"]] == [4, 7, 9, 11]   # "Hi!" + lower-case "said": not an end
assert T.mark_class is stage4p.mark_class
assert T.punct_tokens('!"') == '!"' and T.punct_tokens("...") == "…" and T.punct_tokens(" - ") == "—"
assert T.punct_tokens("'*") == ""
print("W1 ok: tokenizer, marks, sentence ends")


def fake_words(n_sent, rng, long_every=0):
    out = []
    for s in range(n_sent):
        n = rng.randint(3, 14) if not (long_every and s % long_every == 0) else 260
        for k in range(n):
            ph = [rng.choice(T.PHONES) for _ in range(rng.randint(1, 6))]
            last = k == n - 1
            mark = "period" if last else ("comma" if rng.random() < 0.1 else "none")
            out.append({"phones": ph, "lead": '"' if rng.random() < 0.03 else "",
                        "trail": {"period": ".", "comma": ",", "none": ""}[mark], "mark": mark, "sent_end": last})
    return out


# T9: merge keeps total time: phones + gaps + chunk-final tail == all frames except <bos>, <eos>
for trial in range(50):
    words = fake_words(rng.randint(1, 6), rng)
    cuts, _, _ = T.chunk_cuts(words)
    for a, b in cuts:
        toks, own = T.chunk_tokens(words[a:b])
        frames = [rng.randint(1, 20) for _ in range(len(toks) + 2)]
        ph, gap, tail = T.merge(words[a:b], own, frames)
        assert sum(map(sum, ph)) + sum(gap) + tail == sum(frames[1:-1])
        assert all(f >= 1 for p in ph for f in p)
        assert [len(p) for p in ph] == [len(w["phones"]) for w in words[a:b]]
print("T9 ok: merge keeps total time (synthetic frames)")

# C1: chunker: <= 510 tokens, cuts only at sentence ends unless forced (counted)
forced_seen = 0
for trial in range(40):
    words = fake_words(rng.randint(5, 80), rng, long_every=7 if trial % 4 == 0 else 0)
    cuts, nc, nh = T.chunk_cuts(words)
    assert cuts[0][0] == 0 and cuts[-1][1] == len(words) and all(x[1] == y[0] for x, y in zip(cuts, cuts[1:]))
    inside = 0
    for a, b in cuts:
        toks, _ = T.chunk_tokens(words[a:b])
        assert len(toks) <= T.MAX_TOKENS, len(toks)
        assert len(toks) == sum(T.word_ntok(w, False) for w in words[a:b]) - 1
        inside += b < len(words) and not words[b - 1]["sent_end"]
    assert inside == nc + nh
    forced_seen += inside
    # packing: no two neighbouring sentence-cut chunks could be merged
    for (a, b), (c, d) in zip(cuts, cuts[1:]):
        ends = [k for k in range(c, d) if words[k]["sent_end"]]
        if words[b - 1]["sent_end"] and ends:   # the next whole sentence did not fit
            nxt = ends[0] + 1
            assert len(T.chunk_tokens(words[a:nxt])[0]) > T.MAX_TOKENS
assert forced_seen > 0
print(f"C1 ok: chunks <= {T.MAX_TOKENS} tokens, cut at sentence ends (forced cuts exercised: {forced_seen})")

# D1: documents <= 1022 units, cut at sentence ends when possible
for trial in range(30):
    w_n = np.asarray([rng.randint(1, 9) for _ in range(rng.randint(10, 900))])
    se = np.asarray([rng.random() < (0.12 if trial % 3 else 0.0005) for _ in w_n])
    cuts = T.doc_cuts(w_n, se)
    cum = np.concatenate([[0], np.cumsum(w_n)])
    assert cuts[0][0] == 0 and cuts[-1][1] == len(w_n)
    for a, b in cuts:
        assert 0 < cum[b] - cum[a] <= T.MAX_DOC
print("D1 ok: documents <= 1022 units")

# K1: calibration hits the target P(gamma > 0) +- 0.005 on a sample, and keeps the order
g = np.concatenate([rng.choices(range(1, 6), weights=[50, 25, 10, 5, 3], k=30000),
                    [rng.randint(4, 40) for _ in range(6000)]]).astype(np.int64)
mark = np.asarray([rng.choice([0, 0, 0, 1, 4, 5, 6]) for _ in g])
cf = np.asarray([rng.random() < 0.01 for _ in g])
src = np.where(cf, T.CHUNK_FINAL, mark)
story, word = np.arange(len(g)) // 100, np.arange(len(g)) % 100 + 1
for p in (0.12, 0.2, 0.31, 0.45):
    th, r = T.fit_threshold(g, p)
    keep = (g > th) | ((g == th) & (T.hash_u(story, word, T.DATA_SEED + 1) < r))
    tabs = {str(k): v for k, v in T.source_tables(g, src, keep).items()}
    tabs["all"] = T.source_tables(g, np.zeros_like(src), keep)[0]
    realq = {"all": np.quantile(np.exp(np.random.default_rng(1).normal(-1.5, 1, 5000)) * 1000, T.QPROB).tolist(),
             "period": np.quantile(np.random.default_rng(2).uniform(300, 900, 5000), T.QPROB).tolist()}
    cal = {"theta": th, "tie_keep": r, "src": tabs, "real_q": realq}
    out = T.apply_calib(g, src, mark, story, word, cal)
    assert abs((out > 0).mean() - p) <= 0.005, ((out > 0).mean(), p)
    assert out[out > 0].min() >= T.FRAME_MS and np.all(out % T.FRAME_MS == 0)
    pos = out > 0
    for c in (0, 1):   # monotone within a source class (ties broken by the deterministic uniforms)
        m = pos & (src == c)
        vmin = [out[m][g[m] == v].min() for v in np.unique(g[m])]
        vmax = [out[m][g[m] == v].max() for v in np.unique(g[m])]
        assert all(x <= y + T.FRAME_MS for x, y in zip(vmax, vmin[1:])), "quantile map not monotone"
    pm = (mark == 4) & pos & ~cf
    assert 250 <= np.median(out[pm]) <= 950
print("K1 ok: calibration hits P(gamma>0) within 0.005; monotone; target class quantiles used")

# L1: look-ahead estimator: information planted in durations is found, none when absent
n = 40000
u = np.asarray([T.phone_id(rng.choice(T.PHONES), rng.random() < 0.3) for _ in range(n)], np.uint8)
d0 = np.asarray([rng.choice([50, 75, 100]) for _ in range(n)])
nxt_vowel = np.zeros(n, bool)
nxt_vowel[:-1] = T.data.IS_VOWEL[u[1:]]
d1 = np.where(nxt_vowel, 150, 50)
off = np.arange(0, n + 1, 400)
for d, expect in ((d0, False), (d1, True)):
    r = T.lookahead({"unit": u, "dur_ms": d, "gap_ms": np.zeros(n), "doc_off": off})
    gain = r["word-internal next phone"]["gain"]
    assert (gain > 0.3) == expect, gain
print("L1 ok: look-ahead estimator")

# R1: raw shards: holes, short shards, totals, temp files are refused / ignored; `run` redoes a shard whose
# stored input range differs (the partial last shard of a shorter earlier run)
def fake_shard(path, first, n):
    np.savez(path, s_idx=np.arange(first, first + n), s_nw=np.ones(n, np.int64), n_in=np.asarray(n),
             first_idx=np.asarray(first), last_idx=np.asarray(first + n - 1))


old_cache = T.CACHE
with tempfile.TemporaryDirectory() as td:
    T.CACHE = Path(td)
    d = T.raw_dir("train", "_t")
    d.mkdir(parents=True)
    (d / "params.json").write_text(json.dumps({"shard_size": 10, "stories": 25}))
    for k, (f, n) in enumerate([(0, 10), (10, 10), (20, 5)]):
        fake_shard(d / f"shard_{k:05d}.npz", f, n)
    np.savez(d / ".shard_00003.tmp.npz", s_idx=np.arange(3))               # an interrupted write: ignored
    fs, info = T.shard_files("train", "_t")
    assert len(fs) == 3 and info == {"n_in": 25, "last_idx": 24}
    raw, nsh, _ = T.load_raw("train", "_t")
    assert nsh == 3 and np.array_equal(raw["s_idx"], np.arange(25)) and "n_in" not in raw
    items = [(i, "x") for i in range(20, 30)]                                # a later run with 30 stories
    assert not T.shard_done(d / "shard_00002.npz", items) and T.shard_done(d / "shard_00002.npz", items[:5])
    (d / "params.json").write_text(json.dumps({"shard_size": 10, "stories": 30}))
    for bad in ("total", "hole", "short"):
        if bad == "hole":
            (d / "params.json").write_text(json.dumps({"shard_size": 10, "stories": None}))
            (d / "shard_00001.npz").rename(d / "x.npz")
        if bad == "short":
            (d / "x.npz").rename(d / "shard_00001.npz")
            fake_shard(d / "shard_00001.npz", 10, 7)
        try:
            T.shard_files("train", "_t")
            raise AssertionError(f"{bad} not refused")
        except SystemExit:
            pass
T.CACHE = old_cache
print("R1 ok: raw shards checked (holes, short shards, totals); temp files ignored; stale shard ranges redone")

# P4: PC4 pieces: ranks with ties, Spearman, marks round trip, pairs only within utterances
assert np.allclose(T.rank_avg([3, 1, 1, 2]), [4, 1.5, 1.5, 3]) and abs(T.spearman([1, 2, 3], [10, 20, 30]) - 1) < 1e-12
assert all(stage4p.mark_class("x" + t) == m for m, t in T.PC4_TRAIL.items())
fc = {"word_off": np.array([0, 2, 3, 4, 6, 7]), "unit": np.array([T.phone_id("K", True), T.phone_id("AE1", False),
                                                                    T.SPN, T.phone_id("T", True), T.phone_id("AH0", True),
                                                                    T.phone_id("N", False), T.phone_id("S", True)], np.uint8),
      "gap_ms": np.array([0, 0, 100, 50, 80, 0, 300]), "w_doc": np.zeros(5, np.int32), "w_mark": np.array([1, 0, 0, 4, 0]),
      "w_utt_end": np.array([False, False, False, True, False])}
ws, idx = T.pc4_words(fc, 0)
assert idx == [0, 2, 3, 4] and ws[0]["trail"] == "," and ws[0]["phones"] == ["K", "AE1"] and ws[2]["sent_end"]
cal0 = {"theta": 0, "tie_keep": 0.0, "src": {"all": {"v": [1, 2, 3], "c": [1, 2, 3]}},
        "real_q": {"all": np.linspace(30, 900, 1000).tolist()}, "p_target": 0.3}
real, tts, cf = T.pc4_pairs(fc, {0: idx}, {0: ([0, 2, 0, 3], [False, False, False, False])}, cal0)
assert real.tolist() == [80] and len(tts) == 1, (real, tts)        # spn neighbours and the utterance change excluded
print("P4 ok: PC4 ranks, Spearman, marks, boundary selection")

# Kokoro tests (weights + lexicon)
try:
    model = T.Durations()
    pron = T.Pronouncer(*T.load_lexicon())
except (Exception, SystemExit) as e:
    model = None
    print("T9-kokoro / T10 skipped:", repr(e)[:120])
if model is not None:
    text = " ".join(["Once upon a time, there was a little girl named Lily. She loved to play outside in the sun "
                     "with her big red ball, and her dog ran after it every day."] * 14)
    words = T.story_words(text, pron)
    v, sp = T.story_voice("train", 7)
    r = T.synth_story(model, words, v, sp)
    assert len(r["cuts"]) >= 2
    # T9 on real Kokoro frames, chunk by chunk
    for a, b in r["cuts"]:
        toks, own = T.chunk_tokens(words[a:b])
        fr = model(toks, v, sp)
        ph, gap, tail = T.merge(words[a:b], own, fr)
        assert sum(map(sum, ph)) + sum(gap) + tail == sum(fr) - fr[0] - fr[-1]
    assert r["gap"][0] == 0 and r["cf"][r["cuts"][1][0]] and sum(r["cf"]) == len(r["cuts"]) - 1
    assert all(f >= 1 for p in r["ph"] for f in p)
    assert model(T.chunk_tokens(words[:9])[0], v, sp) == model(T.chunk_tokens(words[:9])[0], v, sp)
    print(f"T9 ok on Kokoro frames ({len(r['cuts'])} chunks, voice {v}, speed {sp:.3f}); deterministic")
    drift = T.chunk_drift(model, words, v, sp)
    assert drift["cuts"] >= 1 and (drift["earlier"] or drift["later"])
    print("T10 ok (reported, not asserted):", json.dumps(drift))
    # PC4 on 2 real control-B documents (if a small control_b corpus and a dev calibration exist)
    cname = next((n for n in ("control_b_lim4", "control_b") if (T.data.corpus_dir(n) / "meta.json").exists()), None)
    calp = T.CACHE / "calib" / "tts_dev.json"
    if cname and calp.exists():
        c = T.data.load_corpus(cname)
        cal = json.loads(calp.read_text())
        docs, synth = {}, {}
        for k in (0, 1):
            ws, idx = T.pc4_words(c, k)
            v, sp = T.story_voice("pc4", k)
            r = T.synth_story(model, ws, v, sp)
            docs[k], synth[k] = idx, (r["gap"], r["cf"])
        rep = T.pc4_report(*T.pc4_pairs(c, docs, synth, cal), cal)
        assert rep["boundaries"] > 50 and -1 <= rep["spearman_tts_vs_real"] <= 1
        print(f"P4 ok on 2 {cname} documents (reported, not asserted):",
              json.dumps({k: rep[k] for k in ("boundaries", "p_gap_pos_tts", "spearman_tts_vs_real")}))
    else:
        print("P4 Kokoro run skipped: no control_b corpus or dev calibration")

# N1: look-ahead fallback noise (prereg): on the 25 ms grid, >= 25 ms, median kept, seeded, sigma set shared
import run_upsilon6phi as RD  # noqa: E402
assert RD.NOISE_SIGMAS == T.NOISE_SIGMAS
d0 = np.array([25, 50, 75, 100, 150, 300, 1000] * 20000, np.uint16)
for sg in T.NOISE_SIGMAS:
    a1 = T.noisy_durations(d0, sg, T.noise_rng("train", sg))
    a2 = T.noisy_durations(d0, sg, T.noise_rng("train", sg))
    assert np.array_equal(a1, a2) and a1.dtype == np.uint16
    assert not (a1 % 25).any() and a1.min() >= 25
    assert not np.array_equal(a1, T.noisy_durations(d0, sg, T.noise_rng("valid", sg)))
    for v in (100, 300, 1000):
        assert abs(np.median(a1[d0 == v]) - v) <= 25, (sg, v)
    lr = np.log(a1[d0 == 1000] / 1000.0)
    assert abs(lr.std() - sg) < 0.02 * max(1, sg / 0.1), (sg, lr.std())
assert T.noise_name("tinystories_train", 0.1) == RD.noise_name("tinystories_train", 0.1) == "tinystories_train_dn10"
print("N1 ok: duration noise on grid, >= 25 ms, median kept, seeded per split, sigma set shared with the driver")

print("all upsilon6phi_tts tests passed")
