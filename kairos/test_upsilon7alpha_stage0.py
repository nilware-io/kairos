# SPDX-License-Identifier: MIT
"""CPU tests of upsilon7alpha_stage0.py (Υ7Α ΣΝ1 and the Stage-0 tolerance gate), on tiny synthetic data only
(no Control A, no Control B, no real checkpoint). Run: python test_upsilon7alpha_stage0.py  (or pytest)."""

import argparse
import itertools
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import stage_upsilon6phi as S
import upsilon6phi_data as data
import upsilon7alpha_stage0 as Z

torch.set_num_threads(8)
_TMP = tempfile.TemporaryDirectory()
TMP = Path(_TMP.name)


def fake_real(name="fake_b", docs=12, seed=0, max_len=300):
    root = TMP / "corpus"
    if not (root / name / "unit.npy").exists():
        S.fake_corpus(root / name, docs, True, seed, max_len=max_len, variants=())
    c = data.load_corpus(name, root=root)
    return Z.sub_corpus(c, range(len(c["doc_off"]) - 1), name)


def test_conditions_grid():
    cs = Z.conditions()
    assert len(cs) == 30
    kinds = [(corr, al) for _, corr, al in cs]
    assert sum(1 for (s, p, sh), al in kinds if al == "oracle" and p == 0 and sh == 0) == 6
    assert sum(1 for (s, p, sh), al in kinds if al == "oracle" and s == 0 and p > 0) == 3
    assert sum(1 for (s, p, sh), al in kinds if al == "oracle" and s > 0 and p > 0) == 18
    assert sum(1 for (s, p, sh), al in kinds if sh == Z.SHIFT_MS) == 1
    assert [n for n, _, al in cs if al == "blind"] == ["blind:n0_p0", "blind:n15_p10"]
    assert "n15_p10" in [n for n, _, _ in cs]
    assert Z.rng_string("jitter", "n15_p10", 2) == "20261205:upsilon7alpha:jitter:n15_p10:2"
    assert Z.rng_of("x").random() == Z.rng_of("x").random() != Z.rng_of("y").random()
    # the stops: B D G K P T in both word forms, nothing else
    names = {data.base_phone(i) for i in np.flatnonzero(Z.STOPS)}
    assert names == {"B", "D", "G", "K", "P", "T"} and Z.STOPS.sum() == 12


def test_speech_time_and_inverse():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = np.sort(rng.uniform(0, 5000, 8))
        sil = Z.clean_silences(a, a + rng.uniform(-50, 400, 8), 0.0, 5000.0)
        x = np.sort(rng.uniform(-100, 5100, 200))
        ref = x.copy()
        for lo, hi in sil:
            ref = ref - np.clip(np.minimum(x, hi) - lo, 0, hi - lo)
        assert np.allclose(Z.speech_time(x, sil, 0.0), np.maximum(ref, 0))
        # outside silences the inverse is exact
        inside = np.zeros(len(x), bool)
        for lo, hi in sil:
            inside |= (x >= lo) & (x <= hi)
        xs = x[(~inside) & (x > 0) & (x < 5000)]
        assert np.allclose(Z.real_time(Z.speech_time(xs, sil, 0.0), sil, 0.0), xs)
    assert np.all(np.diff(Z.clean_silences(np.array([0, 50, 10.]), np.array([60, 70, 20.]), 0, 100), axis=0) >= 0)
    assert Z.clean_silences(np.array([0, 50, 10.]), np.array([60, 70, 20.]), 0, 100).tolist() == [[0, 70]]


def test_clean_oracle_and_blind_are_identity():
    """σ = 0, p = 0: the oracle gives back the MFA durations and gaps exactly; so does the blind DP."""
    c = fake_real()
    for align, variant in (("oracle", None), ("blind", "anchored"), ("blind", "unanchored"), ("blind_alt", "anchored")):
        pens = {"primary": {"pen_ins": 4.0, "pen_del": 4.0}, "fallback": {"pen_ins": 4.0, "pen_del": 4.0}}
        ln = Z.fit_lognormal(c)
        dur, gap, st = Z.condition_times(c, (0, 0, 0), align, 0, pens, ln, blind_variant=variant or Z.BLIND_VARIANT)
        g0 = np.asarray(c["gap_ms"]).astype(np.int64).copy()
        g0[np.asarray(c["doc_off"])[:-1]] = 0
        assert np.array_equal(dur, np.asarray(c["dur_ms"])), align
        assert np.array_equal(gap, g0), align
        assert st["raised"] == 0 and st["silence_moved"] == 0 and st["silence_dropped"] == 0
        assert st["f1_events_at_20ms"] == 1.0 and st["f1_reconstructed_at_20ms"] == 1.0
        if align != "oracle":
            assert st["identity_accuracy"] == 1.0 and st["dp_retried"] == 0 and st["blind_variant"] == variant
    for rule in Z.SILENCE_RULES:                 # every silence rule is the identity on clean times
        dur, gap, _ = Z.condition_times(c, (0, 0, 0), "oracle", 0, silence_rule=rule)
        assert np.array_equal(dur, np.asarray(c["dur_ms"])) and np.array_equal(gap, g0), rule


def test_silence_to_its_own_word():
    """Deletions only (σ = 0): every silence becomes γ of its own word (the nearest rule anchors a deleted
    word-initial onset at the silence end); with noise the nearest rule misplaces far fewer than 'next'."""
    c = fake_real("fake_sil", docs=40, seed=0, max_len=900)
    g0 = np.asarray(c["gap_ms"]).astype(np.int64).copy()
    g0[np.asarray(c["doc_off"])[:-1]] = 0
    wrong = {}
    for corr in ((0, 10, 0), (0, 30, 0), (15, 10, 0)):
        for rule in ("nearest", "next"):
            _, gap, st = Z.condition_times(c, corr, "oracle", 0, silence_rule=rule)
            wrong[(corr, rule)] = int(((gap > 0) & (g0 == 0)).sum())
        assert wrong[(corr, "nearest")] < wrong[(corr, "next")] / 3, wrong
    n_sil = int((g0 > 0).sum())
    assert wrong[((0, 10, 0), "nearest")] <= 0.002 * n_sil and wrong[((0, 30, 0), "nearest")] <= 0.01 * n_sil, wrong


def test_realistic_condition_f1():
    """σ = 15 ms, p_del = p_ins = 10%: event F1@20 near the analytic 0.74 (§2.4); quantised, ≥ 30 ms."""
    c = fake_real("fake_big", docs=30, seed=3, max_len=900)
    dur, gap, st = Z.condition_times(c, (15, 10, 0), "oracle", 0)
    assert 0.70 < st["f1_events_at_20ms"] < 0.80, st["f1_events_at_20ms"]
    assert abs(st["n_kept"] / st["units"] - 0.9) < 0.03 and abs(st["n_ins"] / st["units"] - 0.1) < 0.03
    assert (dur % 10 == 0).all() and dur.min() >= 30 and (gap % 10 == 0).all()
    assert gap[np.asarray(c["doc_off"])[:-1]].max() == 0
    # gaps only at word-initial units
    assert (gap[~data.IS_INITIAL[np.asarray(c["unit"]).astype(int)]] == 0).all()
    # deterministic per RNG string, different across LM seeds
    d2, g2, _ = Z.condition_times(c, (15, 10, 0), "oracle", 0)
    d3, _, _ = Z.condition_times(c, (15, 10, 0), "oracle", 1)
    assert np.array_equal(dur, d2) and np.array_equal(gap, g2) and not np.array_equal(dur, d3)


def test_class_shift():
    """+10 ms on the onsets of stops only: a stop's duration grows by 10, the unit before it shrinks by 10
    (within words; on the 10 ms grid, at least 30 ms)."""
    c = fake_real()
    dur, gap, st = Z.condition_times(c, (10 * 0, 0, 10), "oracle", 0)
    u = np.asarray(c["unit"]).astype(int)
    d0 = np.asarray(c["dur_ms"]).astype(int)
    off = np.asarray(c["doc_off"])
    first = np.zeros(len(u), bool)
    first[off[:-1]] = True
    stop = Z.STOPS[u] & ~first
    nxt_stop = np.concatenate([stop[1:], [False]])
    last = np.zeros(len(u), bool)
    last[off[1:] - 1] = True
    nxt_stop &= ~last
    g0 = np.asarray(c["gap_ms"]).astype(int)
    nxt_gap0 = np.concatenate([g0[1:] == 0, [True]])
    sel = nxt_stop & ~stop & nxt_gap0 & (d0 >= 40)
    assert sel.any()
    assert np.array_equal(dur[sel], d0[sel] + 10)


def brute_cost(tau, tend, mu, sg, pi, pd, A, B, sil=None, ini=None):
    """Minimum DP cost by enumeration of every monotone assignment of units 1..n-1 to events (or none); with sil /
    ini (anchored): every silence point matched, and only to a word-initial unit."""
    n, m = len(mu), len(tau)
    E = np.concatenate([[0.0], tau, [tend]])
    best = math.inf
    for k in range(0, min(n - 1, m) + 1):
        for us in itertools.combinations(range(1, n), k):
            for es in itertools.combinations(range(1, m + 1), k):
                nodes = [(0, 0)] + list(zip(us, es)) + [(n, m + 1)]
                cost, ok = 0.0, True
                if sil is not None:
                    hit = dict(zip(es, us))
                    ok = all((j + 1) in hit and ini[hit[j + 1]] for j in np.flatnonzero(sil))
                for (i0, j0), (i1, j1) in zip(nodes, nodes[1:]):
                    a, b = i1 - i0, j1 - j0
                    if not ok or a > A or b > B:
                        ok = False
                        break
                    x = max((E[j1] - E[j0]) / a, Z.X_MIN_MS)
                    lx = math.log(x)
                    for q in range(i0, i1):
                        cost += lx + math.log(sg[q]) + 0.5 * math.log(2 * math.pi) + (lx - mu[q]) ** 2 / (2 * sg[q] ** 2)
                    cost += (a - 1) * pd + (b - 1) * pi
                if ok:
                    best = min(best, cost)
    return best


def path_cost(ev, tau, tend, mu, sg, pi, pd):
    n = len(mu)
    E = np.concatenate([[0.0], tau, [tend]])
    nodes = [(0, 0)] + [(i, int(ev[i]) + 1) for i in range(1, n) if ev[i] >= 0] + [(n, len(tau) + 1)]
    cost = 0.0
    for (i0, j0), (i1, j1) in zip(nodes, nodes[1:]):
        a, b = i1 - i0, j1 - j0
        lx = math.log(max((E[j1] - E[j0]) / a, Z.X_MIN_MS))
        for q in range(i0, i1):
            cost += lx + math.log(sg[q]) + 0.5 * math.log(2 * math.pi) + (lx - mu[q]) ** 2 / (2 * sg[q] ** 2)
        cost += (a - 1) * pd + (b - 1) * pi
    return cost


def test_blind_dp_matches_brute_force():
    rng = np.random.default_rng(1)
    docs, want, pens = [], [], []
    for t in range(40):
        n, m = int(rng.integers(2, 6)), int(rng.integers(1, 6))
        tau = np.sort(rng.uniform(5, 600, m))
        tend = float(tau[-1] + rng.uniform(20, 200))
        mu = rng.normal(math.log(80), 0.3, n)
        sg = rng.uniform(0.3, 0.7, n)
        pi, pd = float(rng.choice([0.0, 1.0, 3.0])), float(rng.choice([0.0, 2.0, 5.0]))
        docs.append((tau, tend, mu, sg))
        pens.append((pi, pd))
        want.append(brute_cost(tau, tend, mu, sg, pi, pd, 3, 3))
    for (tau, tend, mu, sg), (pi, pd), w in zip(docs, pens, want):
        ev = Z.blind_align([(tau, tend, mu, sg)], pi, pd, A=3, B=3, W=16)[0]
        if not math.isfinite(w):
            continue
        assert ev is not None
        assert abs(path_cost(ev, tau, tend, mu, sg, pi, pd) - w) < 1e-6, (path_cost(ev, tau, tend, mu, sg, pi, pd), w)
        h = ev[ev >= 0]
        assert ev[0] == -1 and (np.diff(h) > 0).all()


def test_blind_dp_anchored_matches_brute_force():
    """Anchored DP = the brute-force optimum under the anchor constraints (silence points all matched, each to a
    word-initial unit)."""
    rng = np.random.default_rng(2)
    seen = 0
    for t in range(60):
        n, m = int(rng.integers(2, 7)), int(rng.integers(1, 6))
        tau = np.sort(rng.uniform(5, 600, m))
        tend = float(tau[-1] + rng.uniform(20, 200))
        mu, sg = rng.normal(math.log(80), 0.3, n), rng.uniform(0.3, 0.7, n)
        sil = rng.random(m) < 0.3
        ini = rng.random(n) < 0.5
        ini[0] = True
        pi, pd = float(rng.choice([0.0, 1.0, 3.0])), float(rng.choice([0.0, 2.0, 5.0]))
        w = brute_cost(tau, tend, mu, sg, pi, pd, 3, 3, sil, ini)
        ev = Z.blind_align([(tau, tend, mu, sg, sil, ini)], pi, pd, A=3, B=3, W=16)[0]
        if not math.isfinite(w):
            assert ev is None, "a path where the brute force has none"
            continue
        seen += 1
        assert ev is not None
        assert abs(path_cost(ev, tau, tend, mu, sg, pi, pd) - w) < 1e-6
        for j in np.flatnonzero(sil):
            assert j in ev and ini[int(np.flatnonzero(ev == j)[0])]
    assert seen >= 20, seen


def test_anchored_silences_only_word_initial():
    """Realistic condition: every silence point is matched, only to a word-initial unit i >= 1."""
    c = fake_real("fake_big", docs=30, seed=3, max_len=900)
    ln = Z.fit_lognormal(c)
    rng = Z.rng_of("anc")
    n_sil = 0
    for k in range(10):
        tr = Z.doc_truth(c, k)
        bi = Z.blind_inputs(Z.corrupt(tr, (15, 10, 0), rng), "anchored")
        ev = Z.blind_align([Z.dp_input(bi, *Z.unit_params(tr["unit"], ln, "primary"), tr["initial"])], 4.0, 4.0)[0]
        assert ev is not None
        for j in np.flatnonzero(bi["sil"]):
            n_sil += 1
            units = np.flatnonzero(ev == j)
            assert len(units) == 1 and units[0] >= 1 and tr["initial"][units[0]], (k, j)
    assert n_sil > 50


def test_anchored_identity_improves():
    """On fake data in the realistic condition the anchors raise the identity accuracy well above the
    unanchored DP (same draw, same penalties), for the primary and the fallback."""
    c = fake_real("fake_big", docs=30, seed=3, max_len=900)
    ln = Z.fit_lognormal(c)
    pens = {m: {"pen_ins": 4.0, "pen_del": 4.0} for m in ("primary", "fallback")}
    for al in ("blind", "blind_alt"):
        ia = {v: Z.condition_times(c, (15, 10, 0), al, 0, pens, ln, blind_variant=v)[2]["identity_accuracy"]
              for v in Z.BLIND_VARIANTS}
        assert ia["anchored"] > ia["unanchored"] + 0.2, (al, ia)


def test_blind_batched_equals_single():
    """Batching (documents of different lengths in one banded DP) does not change any alignment."""
    c = fake_real("fake_big", docs=30, seed=3, max_len=900)
    ln = Z.fit_lognormal(c)
    rng = Z.rng_of("t")
    ins = []
    for k in range(8):
        tr = Z.doc_truth(c, k)
        det = Z.corrupt(tr, (15, 20, 0), rng)
        bi = Z.blind_inputs(det, "anchored" if k % 2 else "unanchored")
        ins.append(Z.dp_input(bi, *Z.unit_params(tr["unit"], ln, "fallback"), tr["initial"],
                              "anchored" if k % 2 else "unanchored"))
    batch = Z.blind_align(ins, 2.0, 3.0)
    for x, b in zip(ins, batch):
        assert np.array_equal(Z.blind_align([x], 2.0, 3.0)[0], b)


def test_dp_single_widening():
    """A document with no path even after the one widening gets None (no crash, counted)."""
    rng = np.random.default_rng(1)
    tau = np.sort(rng.uniform(1, 2000, 200))
    mu, sg = np.full(3, 4.3), np.full(3, 0.5)
    st = {}
    r = Z.blind_align([(tau, 2001.0, mu, sg)], 2.0, 2.0, stats=st)
    assert r == [None] and st["dp_retried"] == 1


def test_penalty_sum_only():
    """Only pen_ins + pen_del matters: (1, 5), (3, 3), (5, 1) give the same alignment of every document."""
    c = fake_real("fake_big", docs=30, seed=3, max_len=900)
    ln = Z.fit_lognormal(c)
    rng = Z.rng_of("p")
    ins = []
    for k in range(3):
        tr = Z.doc_truth(c, k)
        bi = Z.blind_inputs(Z.corrupt(tr, (15, 20, 0), rng), "unanchored" if k else "anchored")
        ins.append(Z.dp_input(bi, *Z.unit_params(tr["unit"], ln, "primary"), tr["initial"],
                              "unanchored" if k else "anchored"))
    r = [Z.blind_align(ins, pi, pd) for pi, pd in ((1.0, 5.0), (3.0, 3.0), (5.0, 1.0))]
    assert all(np.array_equal(x, y) for x, y in zip(r[0], r[1])) and all(np.array_equal(x, y) for x, y in zip(r[0], r[2]))
    r2 = Z.blind_align(ins, 0.0, 0.0)
    assert not all(np.array_equal(x, y) for x, y in zip(r[0], r2))


def test_f1_and_house():
    assert Z.f1_events([0, 100, 200], [10, 125, 400]) == (1, 3, 3)
    assert Z.f1_events([0, 15, 30], [10]) == (1, 3, 1)
    assert Z.f1_events([], [1]) == (0, 0, 1)
    h = Z.house_G([0.1, 0.11, 0.09, 0.1, 0.12, 0.1])
    assert h["passes"] and abs(h["sigma"] - np.std([0.1, 0.11, 0.09, 0.1, 0.12, 0.1], ddof=1)) < 1e-12
    assert not Z.house_G([0.1, 0.11, -0.01, 0.1, 0.12, 0.1])["passes"]
    assert not Z.house_G([0.01, 0.2, 0.01, 0.2, 0.01, 0.2])["passes"]      # mean < 2σ


def gate_vals(d_mfa, d_real, d_blind, d_alt=None):
    pairs = [(b, s) for b in Z.BASES for s in Z.SEEDS]
    v = {}
    for q, (b, s) in enumerate(pairs):
        v[("without", b, s)] = 3.0
        v[("mfa", b, s)] = 3.0 - d_mfa[q]
        v[("real", b, s)] = 3.0 - d_real[q]
        v[("blind", b, s)] = 3.0 - d_blind[q]
        if d_alt is not None:
            v[("blind_alt", b, s)] = 3.0 - d_alt[q]
    return v, pairs


def test_gate_decision():
    m = [0.47, 0.471, 0.469, 0.472, 0.47, 0.468]
    v, pairs = gate_vals(m, [0.3] * 3 + [0.31] * 3, [0.2] * 3 + [0.21] * 3)
    r = Z.gate_decision(v, pairs)
    assert r["gate_passes"] and r["blind_status"] == "pass"
    assert abs(r["G"]["mean"] - (0.305 - 0.25 * np.mean(m))) < 1e-9
    v, pairs = gate_vals(m, [0.1] * 6, [0.05] * 6)                           # G < 0 -> gate fails
    r = Z.gate_decision(v, pairs)
    assert not r["gate_passes"] and r["blind_status"] == "needs_fallback"
    v, pairs = gate_vals(m, [0.3] * 6, [0.05] * 6, [0.2, 0.21, 0.2, 0.2, 0.22, 0.2])
    assert Z.gate_decision(v, pairs)["blind_status"] == "pass_fallback"
    v, pairs = gate_vals(m, [0.3] * 6, [0.05] * 6, [0.05] * 6)
    r = Z.gate_decision(v, pairs)
    assert r["blind_status"] == "untestable" and r["gate_passes"]
    v, pairs = gate_vals([0.01, -0.02, 0.03, 0.0, 0.02, -0.01], [0.3] * 6, [0.3] * 6)   # d_MFA < 2σ
    assert not Z.gate_decision(v, pairs)["gate_passes"]


def test_half_sigma():
    assert Z.half_sigma(0.4, [(5, 0.39), (10, 0.3), (15, 0.1)]) == 10 + (0.3 - 0.2) * 5 / 0.2
    assert Z.half_sigma(0.4, [(5, 0.39), (10, 0.3)]) is None


def test_select_gate_docs():
    cm = {str(k): {"book": "A" if k % 3 == 0 else f"B{k}", "subset": "train-other-500"} for k in range(30)}
    chap = np.arange(30) % 30
    h = np.full(30, 1.0)
    docs, elig, rest = Z.select_gate_docs(chap, h, {"A"}, cm, target_h=5.0, rng_str="t")
    assert len(docs) == 5 and all(cm[str(c)]["book"] != "A" for c in chap[docs])
    assert len(rest) == 15 and not set(rest) & set(docs) and all(elig[rest])
    assert elig.sum() == 20 and (np.diff(docs) > 0).all()
    d2, _, _ = Z.select_gate_docs(chap, h, {"A"}, cm, target_h=5.0, rng_str="t")
    assert np.array_equal(docs, d2)
    d3, _, _ = Z.select_gate_docs(chap, h, {"A"}, cm, target_h=100.0, rng_str="t")
    assert len(d3) == 20


def test_sub_corpus_words():
    c = fake_real()
    s = Z.sub_corpus(c, [5, 1, 3], "x")
    off, wo = s["doc_off"], s["word_off"]
    assert wo[-1] == off[-1] == len(s["unit"]) and (np.diff(off) > 0).all()
    st = data.strata(s)
    assert (st[np.searchsorted(s["w_doc"], np.arange(3))] == -1).all()
    assert data.IS_INITIAL[s["unit"][wo[:-1]].astype(int)].all()
    data.check_corpus(s)


def tiny_ckpts(d):
    d.mkdir(parents=True, exist_ok=True)
    for fam, b, s in [("V", b, s) for b in Z.BASES for s in Z.SEEDS] + [("without", b, s) for b in Z.BASES for s in Z.SEEDS]:
        p = d / f"{S.p2_tag(fam, 'real', b, s)}.pt"
        if not p.exists():
            m = S.build(fam, 10 * b + s, S.TINY)
            with torch.no_grad():                    # a little life in the timing path (zero-init otherwise)
                for n, q in m.named_parameters():
                    if n.startswith("time."):
                        q.normal_(0, 0.05, generator=torch.Generator().manual_seed(b * 7 + s))
            torch.save({"family": fam, "cfg": m.cfg, "state_dict": m.state_dict(), "seed": s}, p)
    return d


def test_ablator():
    torch.manual_seed(0)
    c = fake_real()
    tiny_ckpts(TMP / "ckpt")
    m, _ = S.load_ckpt(TMP / "ckpt" / f"{S.p2_tag('V', 'real', 0, 0)}.pt")
    ref = Z.run_eval(m, c, "cpu", 8)
    rot = Z.run_eval(m, c, "cpu", 8, S.parse_override("rot_off"))
    ab = Z.Ablator(m, "t")
    ab.set({})
    same = Z.run_eval(m, c, "cpu", 8)
    for k in ("phone", "delta", "gamma"):
        assert np.allclose(same[k], ref[k], atol=1e-5)
    ab.set({"zero_angle": set(range(Z.N_IDX, Z.N_IDX + Z.N_TIME))})            # θ = 0 on every time pair = rot_off
    z = Z.run_eval(m, c, "cpu", 8)
    for k in ("phone", "delta", "gamma"):
        assert np.allclose(z[k], rot[k], atol=1e-4), k
    ab.set({"parity50": True, "key_angle": {Z.N_IDX: math.pi}})
    par = Z.run_eval(m, c, "cpu", 8)
    assert np.abs(par["phone"] - ref["phone"]).max() > 0
    ab.set({"key_angle": {Z.N_IDX: 2 * math.pi}})                               # a full turn changes nothing
    full = Z.run_eval(m, c, "cpu", 8)
    assert np.allclose(full["phone"], ref["phone"], atol=1e-5)
    ab.set({"zero_angle": {3}, "layers": {2}})
    one = Z.run_eval(m, c, "cpu", 8)
    assert np.abs(one["phone"] - ref["phone"]).max() > 0
    seg = torch.tensor([[1, 1, 1, 2, 2, 2, 2, 0, 0]])
    ab.set({"shuffle_time": True})
    p = ab._perm(seg)
    assert (seg[0][p[0]] == seg[0]).all() and sorted(p[0].tolist()) == list(range(9))


def test_rope_global_shift_is_identity():
    """Why ΣΝ1's parity test shifts only the keys: adding the same 25 ms to every τ (queries and keys)
    leaves every q·k unchanged (RoPE is relative), so it cannot invert any parity."""
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 6, 64), torch.randn(1, 1, 6, 64)
    tau = torch.tensor([0.0, 0.025, 0.05, 0.075, 0.1, 0.125], dtype=torch.float64)
    m = S.build("V", 0, S.TINY)
    pos = torch.zeros(1, 6, 1, dtype=torch.float64).expand(1, 6, Z.N_IDX) * 0
    def att(t):
        c, s = m._cs(pos, t[None])
        return S.rope(q, c, s) @ S.rope(k, c, s).transpose(-1, -2)
    assert torch.allclose(att(tau), att(tau + 0.025), atol=1e-5)


def test_gate_end_to_end_cpu():
    """tune (tiny grid) -> gate on a fake 'Control B' with tiny V / WITHOUT checkpoints, all on CPU."""
    t0 = time.time()
    out = TMP / "runs"
    os.environ["KAIROS_RUNS_UPSILON7ALPHA"] = str(out)
    os.environ["KAIROS_CACHE_UPSILON7ALPHA"] = str(TMP / "cache")
    os.environ["KAIROS_CKPT_UPSILON6PHI"] = str(tiny_ckpts(TMP / "ckpt"))
    c = fake_real("fake_gate", docs=6, seed=5, max_len=200)
    tune_c = fake_real("fake_tune", docs=6, seed=6, max_len=200)
    ln = Z.fit_lognormal(tune_c)
    pen = {m: Z.tune_penalties(tune_c, ln, m, grid=(8.0, 16.0)) for m in ("primary", "fallback")}
    assert all(p["blind_variant"] == "anchored" and 0 <= p["identity_accuracy"] <= 1 for p in pen.values())
    # the blind DP is the identity on clean times only with a large enough penalty sum (sanity check (i))
    low = Z.sanity_clean(c, {"primary": {"pen_ins": 1.0, "pen_del": 1.0}, "lognormal": ln})
    assert low["oracle"]["passes"] and not low["blind"]["passes"]
    assert all(0 <= p["f1_at_20ms"] <= 1 for p in pen.values())
    Z.out_dir()
    Z.write_json(out / "blind_penalties.json", {"lognormal": ln, **pen, "blind_variant": "anchored"})
    Z.write_json(out / "subset.json", {"docs": []})
    orig = Z.load_gate_corpus
    Z.load_gate_corpus = lambda max_docs=0: c

    def refused(f, *x):
        try:
            f(*x)
        except SystemExit:
            return True
        return False
    try:
        a = argparse.Namespace(device="cpu", micro=8, max_docs=0, bases=list(Z.BASES), seeds=list(Z.SEEDS),
                               prereg_commit="test", silence_rule=Z.SILENCE_RULE, kinds="", blind_variant="anchored")
        assert refused(Z.cmd_gate, a)                       # penalties not from a full tune
        Z.write_json(out / "blind_penalties.json", {"lognormal": ln, **pen, "full_tuning": True})
        assert refused(Z.cmd_gate, a)                       # penalties without a variant (= unanchored, legacy)
        Z.write_json(out / "blind_penalties.json", {"lognormal": ln, **pen, "full_tuning": True,
                                                    "blind_variant": "anchored"})
        assert refused(Z.cmd_gate, argparse.Namespace(**{**vars(a), "silence_rule": "next"}))   # smoke only
        assert refused(Z.cmd_gate, argparse.Namespace(**{**vars(a), "blind_variant": "unanchored"}))   # smoke only
        Z.cmd_gate(a)
        g = json.loads((out / "gate.json").read_text())
        r = g["decision"]
        assert r["blind_status"] in ("pass", "pass_fallback", "untestable")
        assert r["readable"] and r["blind_readable"] and r["sanity_clean"]["blind"]["passes"]
        assert r["sanity_clean"]["blind_alt"]["passes"] and g["blind_variant"] == Z.BLIND_VARIANT
        pdc = r["primary_decision"]
        assert pdc["threshold"] == 0.5 and pdc["blind_variant"] == "anchored"
        if r["blind_status"] in ("pass", "pass_fallback"):
            assert pdc["meets"] == (pen[pdc["alignment_in_use"]]["identity_accuracy"] >= 0.5)
        assert all(json.loads(p.read_text()).get("blind_variant") == "anchored"
                   for p in (out / "evals").glob("gate_*blind*.json"))
        assert len(g["values_phone_per_word"]) >= 24
        assert len(list((out / "evals").glob("gate_*.json"))) >= 24
        assert len(list((out / "evals").glob(f"times_gate_{c['name']}_*.json"))) >= 6
        # resume: a second run reads every record and evaluates nothing
        t1 = time.time()
        Z.cmd_gate(a)
        assert time.time() - t1 < 10
        # the penalties are frozen once records exist: tune refuses even with --force
        assert refused(Z.cmd_tune, argparse.Namespace(force=True, max_docs=0, grid=""))
        a2 = argparse.Namespace(device="cpu", micro=8, max_docs=0, seeds=[0], prereg_commit="test", blind_variant="anchored",
                                only="n5_p0,n80_p0,cls10,blind:n0_p0,blind:n15_p10")
        Z.cmd_curve(a2)
        cv = json.loads((out / "curve.json").read_text())
        assert {r["condition"] for r in cv["rows"]} == {"n5_p0", "n80_p0", "cls10", "blind:n0_p0", "blind:n15_p10"}
        assert cv["sanity_blind_clean_vs_mfa"]["passes"]
        # a record of another blind variant (same penalties file): resuming is refused
        bp = sorted((out / "evals").glob("gate_*blind-n15*.json"))[0]
        keep = bp.read_text()
        rb = json.loads(keep)
        rb["times"]["blind_variant"] = "unanchored"
        bp.write_text(json.dumps(rb))
        assert refused(Z.cmd_gate, a)
        bp.write_text(keep)
        # other penalties: resuming from the old blind records is refused
        Z.write_json(out / "blind_penalties.json", {"lognormal": ln, **pen, "full_tuning": True,
                                                    "blind_variant": "anchored", "x": 1})
        assert refused(Z.cmd_gate, a)
    finally:
        Z.load_gate_corpus = orig
    assert time.time() - t0 < 90


def test_sn1_cpu():
    os.environ["KAIROS_RUNS_UPSILON7ALPHA"] = str(TMP / "runs_sn1")
    os.environ["KAIROS_CACHE_UPSILON7ALPHA"] = str(TMP / "cache_sn1")
    os.environ["KAIROS_CKPT_UPSILON6PHI"] = str(tiny_ckpts(TMP / "ckpt"))
    c = fake_real("fake_gate", docs=6, seed=5, max_len=200)
    sy = fake_real("fake_syn", docs=5, seed=9, max_len=200)        # stands in for the synthetic dev (word arrays)
    orig = (Z.sn1_corpora, Z.sn1_checkpoints)
    Z.sn1_corpora = lambda max_docs: {"control_b_gate": c, "syn_dev": sy}
    Z.sn1_checkpoints = lambda: [(S.p2_tag("V", "real", 0, s), "V", 2) for s in (0, 1)]
    try:
        a = argparse.Namespace(device="cpu", micro=8, max_docs=0, prereg_commit="test", ckpts="",
                               ablations="base,pair24,pair30,pair31,parity50,content_k20_23,shuffle_tau")
        Z.cmd_sn1(a)
        r = json.loads((TMP / "runs_sn1" / "sn1.json").read_text())
        assert {g["ablation"] for g in r["families"]} == {"pair24", "pair30", "pair31", "parity50", "content_k20_23",
                                                          "shuffle_tau"}
        assert "alpha_slow_pairs_small" in r["predictions"] and "gamma_k20_23_expendable" in r["predictions"]
        assert all(math.isfinite(x["total"]["se"]) for x in r["rows"])
        assert r["predictions"]["verdicts"]["S2_runs"] is None          # no main checkpoint in this test
        assert r["predictions"]["verdicts"]["alpha_falls"] is None
        for g in r["families"]:                                          # house rule: every checkpoint > 0
            if g["harm_2sigma"]:
                assert all(x > 0 for x in g["d_total"])
    finally:
        Z.sn1_corpora, Z.sn1_checkpoints = orig


def test_guard():
    for bad in ("control_a", "control_a_lim4", "test_clean"):
        try:
            Z.guard_corpus(bad)
            raise AssertionError(bad)
        except SystemExit:
            pass
    Z.guard_corpus("control_b")


if __name__ == "__main__":
    t0 = time.time()
    fails = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            t = time.time()
            try:
                f()
                print(f"ok   {name} ({time.time() - t:.1f} s)", flush=True)
            except Exception as e:      # noqa: BLE001
                fails += 1
                import traceback
                traceback.print_exc()
                print(f"FAIL {name}: {e!r}", flush=True)
    print(f"{'all passed' if not fails else f'{fails} failed'} in {time.time() - t0:.1f} s")
    raise SystemExit(1 if fails else 0)
