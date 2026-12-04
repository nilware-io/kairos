# SPDX-License-Identifier: MIT
"""CPU tests T1-T8 of the Υ6Φ model (design §8), on the tiny config (d=64, L=4,
1 head, late layers 3-4) with the same code paths as the full model; A1-A6: the
akroatis add-on (approved 4/12 07:14).

Run: python test_upsilon6phi.py   (or pytest test_upsilon6phi.py)
"""

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import stage_upsilon6phi as U

torch.set_num_threads(8)
CFG = U.TINY


def rand_doc(rng, n, real=1):
    """n units in words of 1-4 units: (ids, dur s, gap s, src); every boundary gap > 0 (z'(0) = 0 would hide a dependence)."""
    ids, dur, gap = [], [], []
    while len(ids) < n:
        w = min(int(rng.integers(1, 5)), n - len(ids))
        ph = rng.integers(0, 69, w)
        x = 6 + 2 * ph
        x[0] -= 1
        ids += x.tolist()
        dur += (rng.uniform(0.03, 0.2, w)).tolist()
        gap += [float(rng.uniform(0.02, 0.8))] + [0.0] * (w - 1)
    gap[0] = 0.0
    return np.array(ids), np.array(dur, np.float32), np.array(gap, np.float32), real


def row_batch(rows, T):
    """rows: list of lists of docs -> batch tensors of width T (pads after)."""
    B = len(rows)
    b = {k: np.zeros((B, T), np.int64) for k in ("ids", "seg", "pos", "src")}
    b["dur"], b["gap"] = np.zeros((B, T), np.float32), np.zeros((B, T), np.float32)
    for r, docs in enumerate(rows):
        o = 0
        for j, (ids, dur, gap, src) in enumerate(docs):
            n = len(ids)
            b["ids"][r, o] = U.BOS_REAL if src else U.BOS_SYN
            b["ids"][r, o + 1:o + 1 + n], b["ids"][r, o + 1 + n] = ids, U.EOS
            b["dur"][r, o + 1:o + 1 + n], b["gap"][r, o + 1:o + 1 + n] = dur, gap
            b["seg"][r, o:o + n + 2], b["pos"][r, o:o + n + 2], b["src"][r, o:o + n + 2] = j + 1, np.arange(n + 2), src
            o += n + 2
        assert o <= T
    return {k: torch.from_numpy(v) for k, v in b.items()}


def randomize_time(m, seed=1, scale=0.3):
    """Make every zero-init time parameter (and V-womb's zero-init class embedding) non-zero, so each
    pathway is live."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.time_params() + ([m.class_emb.weight] if hasattr(m, "class_emb") else []):
            p.copy_(torch.randn(p.shape, generator=g) * scale)
    return m


def model(family, seed=0, live=True, scale=0.3):
    m = U.build(family, seed, CFG).eval()
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        m.mu_z.copy_(torch.randn(2, U.NV, generator=g) * 0.3 + 2.0)
        m.mu_z_all.copy_(torch.randn(2, generator=g) * 0.3 + 2.0)
        m.mu_zg.copy_(torch.randn(2, generator=g) * 0.3 + 2.0)
    return randomize_time(m, scale=scale) if live else m


def test_T1_identity_at_init():
    rng = np.random.default_rng(0)
    b = row_batch([[rand_doc(rng, 20), rand_doc(rng, 9, 0)], [rand_doc(rng, 30)]], 40)
    outs = {}
    for fam in ("main", "V"):
        m = model(fam, live=False)
        with torch.no_grad():
            o = m(b)
        for inj in o["trace"]["inj"]:
            assert torch.count_nonzero(inj) == 0, fam
        for tau in o["trace"]["tau"]:
            assert torch.equal(tau, o["e"]), fam
        outs[fam] = (m, o)
    m_main = outs["main"][0]
    with torch.no_grad():
        o_q = m_main(b, {"query_e": None})
    oV = outs["V"][1]
    assert torch.equal(o_q["h"], oV["h"]) and torch.equal(o_q["logits"], oV["logits"])
    assert torch.equal(outs["main"][1]["h5"], oV["h5"])
    # sanity: with the true next onset as query time the late layers do differ
    assert not torch.allclose(outs["main"][1]["h"], oV["h"])
    # curricula: vcurr with everything revealed but U = 0, and vwomb at g = 1 (E_class = 0), are V at init;
    # vcurr with nothing revealed is V even with live parameters
    rev = {"rev_g": torch.ones_like(b["ids"], dtype=torch.bool), "rev_d": torch.ones_like(b["ids"], dtype=torch.bool)}
    with torch.no_grad():
        oc, ow = model("vcurr", live=False)({**b, **rev}), model("vwomb", live=False)(b)
        oc2, oV2 = model("vcurr")(b), model("V")(b)
    for o in (oc, ow):
        assert torch.equal(o["h"], oV["h"]) and torch.equal(o["logits"], oV["logits"])
    assert torch.equal(oc2["logits"], oV2["logits"]) and torch.equal(oc2["gp"], oV2["gp"])
    print("T1 ok: injections add exactly 0, τ̃ == e; main with U = 0 and query time e == V's trunk; "
          "vcurr (U = 0 or nothing revealed) and vwomb (g = 1) == V")


def dependence(m, b, outs=("gp", "logits", "dp", "h5"), extra=None):
    """dep[out][inp] = bool [k, m]: does out at position k depend on inp at position m (autograd, one row)."""
    T = b["ids"].shape[1]
    dur = b["dur"].clone().requires_grad_()
    gap = b["gap"].clone().requires_grad_()
    emb = m.tok(b["ids"]).detach().requires_grad_()
    ins = {"dur": dur, "gap": gap, "emb": emb}
    kw = {"emb": emb}
    if m.family == "main":
        same = b["seg"][:, 1:] == b["seg"][:, :-1]
        pn = torch.cat([torch.where(same, b["ids"][:, 1:], 0), b["ids"].new_zeros(1, 1)], 1)
        ins["pnext"] = kw["dnext_emb"] = m.e_delta(pn).detach().requires_grad_()
    o = m({**b, "dur": dur, "gap": gap, **(extra or {})}, **kw)
    g = torch.Generator().manual_seed(3)
    dep = {}
    for name in outs:
        R = torch.randn(o[name].shape[-1], generator=g)
        dep[name] = {k: torch.zeros(T, T, dtype=torch.bool) for k in ins}
        for k in range(T):
            gr = torch.autograd.grad((o[name][0, k] * R).sum(), list(ins.values()), retain_graph=True, allow_unused=True)
            for (iname, _), x in zip(ins.items(), gr):
                if x is not None:
                    s = x[0].abs()
                    dep[name][iname][k] = (s.sum(-1) if s.dim() == 2 else s) > 0
    return dep


def test_T2_causality():
    rng = np.random.default_rng(1)
    b = row_batch([[rand_doc(rng, 14)]], 16)
    T = 16
    k_ = torch.arange(T)[:, None]
    m_ = torch.arange(T)[None, :]
    for fam in ("main", "V", "rotonly", "without", "vcurr", "vwomb"):
        m = model(fam)
        dep = dependence(m, b)
        # nothing at k depends on δ_m or p_m (token embedding) for k < m
        for out in ("gp", "logits", "dp", "h5"):
            for inp in ("dur", "emb"):
                assert not (dep[out][inp] & (k_ < m_)).any(), (fam, out, inp)
        # γ head_k never on γ_m for k < m; layers <= 5 likewise
        assert not (dep["gp"]["gap"] & (k_ < m_)).any(), fam
        assert not (dep["h5"]["gap"] & (k_ < m_)).any(), fam
        late = 1 if fam == "main" else 0      # main: phone/δ heads_k may read γ_{k+1}
        for out in ("logits", "dp"):
            assert not (dep[out]["gap"] & (k_ < m_ - late)).any(), (fam, out)
        if fam == "main":
            # δ head_k reads p_{k+1} only through the teacher-forced E_δ[p_{k+1}] at k itself
            assert not (dep["dp"]["pnext"] & (k_ != m_)).any()
            assert not dep["logits"]["pnext"].any() and not dep["gp"]["pnext"].any()
            # sensitivity: the late pathway really reads γ_{k+1}, and the δ head the teacher-forced phone
            assert dep["logits"]["gap"][3, 4] and dep["dp"]["gap"][3, 4] and dep["dp"]["pnext"][3, 3]
        if fam in ("main", "V", "vcurr", "vwomb"):
            assert dep["gp"]["gap"][5, 5] and dep["logits"]["dur"][5, 5], fam
        if fam == "without":
            assert not dep["logits"]["gap"].any() and not dep["logits"]["dur"].any()
    # vcurr with γ_{k+1} and δ_{k+1} revealed everywhere: revealed values reach outputs at k and later only
    m = model("vcurr")
    rev = {"rev_g": torch.ones_like(b["ids"], dtype=torch.bool), "rev_d": torch.ones_like(b["ids"], dtype=torch.bool)}
    dep = dependence(m, b, extra=rev)
    for out in ("gp", "logits", "dp"):
        for inp in ("gap", "dur"):
            assert not (dep[out][inp] & (k_ < m_ - 1)).any(), ("vcurr reveal", out, inp)
        assert not (dep[out]["emb"] & (k_ < m_)).any(), ("vcurr reveal", out)
    for inp in ("gap", "dur", "emb"):
        assert not (dep["h5"][inp] & (k_ < m_)).any(), ("vcurr reveal h5", inp)
    assert dep["logits"]["gap"][2, 3] and dep["logits"]["dur"][3, 4] and dep["gp"]["dur"][3, 4]  # gap 3 > 0 (z'(0) = 0)
    print("T2 ok: autograd Jacobian block spec holds on the SDPA path (main, V, rotonly, without, vcurr, vwomb; "
          "vcurr with reveal: only k >= m - 1)")


def test_T2_finite_perturbation():
    """T2 by finite perturbation, on the training layout (two packed documents + pads), for every family:
    ids (±2, same word position), durations (x1.3) and gaps (x1.3 where > 0) of unit m change no output
    (bit-identical) at k < m - lag in its document, nor anything in the other document. Unlike the Jacobian
    (d/d embedding) this also sees paths that read ids directly (mu_z[src, ids], class_of[ids], E_δ)."""
    rng = np.random.default_rng(11)
    b = row_batch([[rand_doc(rng, 12), rand_doc(rng, 9, 0)]], 28)
    T = 28
    seg = b["seg"][0]
    units = [m for m in range(T) if b["ids"][0, m] >= U.SPN]
    cases = [(f, None) for f in U.FAMILIES] + [("vcurr", "reveal")]
    for fam, rv in cases:
        m = model(fam)
        extra = {"rev_g": torch.ones_like(b["ids"], dtype=torch.bool),
                 "rev_d": torch.ones_like(b["ids"], dtype=torch.bool)} if rv else {}
        with torch.no_grad():
            o = m({**b, **extra})
        reveal = rv is not None
        for mpos in units:
            for inp in ("ids", "dur", "gap"):
                b2 = {k: v.clone() for k, v in b.items()}
                if inp == "ids":
                    x = int(b["ids"][0, mpos])
                    if x == U.SPN:
                        continue
                    b2["ids"][0, mpos] = x + 2 if x + 2 < U.NV else x - 2
                elif inp == "dur":
                    b2["dur"][0, mpos] *= 1.3
                else:
                    if b["gap"][0, mpos] <= 0:
                        continue
                    b2["gap"][0, mpos] *= 1.3
                with torch.no_grad():
                    o2 = m({**b2, **extra})
                for out in ("logits", "gp", "dp"):
                    lag = 0
                    if inp == "gap" and ((fam == "main" and out != "gp") or reveal):
                        lag = 1
                    if inp == "dur" and reveal:
                        lag = 1
                    if inp == "ids" and fam == "main" and out == "dp":     # teacher-forced E_δ[p_{k+1}]
                        lag = 1
                    k = torch.arange(T)
                    must = ((seg == seg[mpos]) & (k < mpos - lag)) | (seg != seg[mpos])
                    assert torch.equal(o[out][0, must], o2[out][0, must]), (fam, rv, inp, mpos, out)
                if inp == "ids" and fam in ("main", "V", "vcurr", "vwomb"):     # sensitivity at k = m
                    assert not torch.equal(o["logits"][0, mpos], o2["logits"][0, mpos]), (fam, inp, mpos)
        # pads: their times never reach a document
        b2 = {k: v.clone() for k, v in b.items()}
        pad = seg == 0
        b2["dur"][0, pad], b2["gap"][0, pad] = 0.7, 0.9
        with torch.no_grad():
            o2 = m({**b2, **extra})
        for out in ("logits", "gp", "dp", "h"):
            assert torch.equal(o[out][0, ~pad], o2[out][0, ~pad]), (fam, rv, "pads", out)
    print("T2b ok: finite perturbations of ids / durations / gaps (two documents + pads, all families, vcurr "
          "with reveal: ids lag 0) change nothing before the allowed lag; pads change nothing")


def test_mu_rows():
    """Per-source centring: the Phase-2 refit of row 1 (real) leaves every synthetic input bit-identical,
    and the synthetic zc is centred (mean 0) in both phases."""
    with tempfile.TemporaryDirectory() as tmp:
        U.fake_corpus(Path(tmp) / "s", 30, False, 3, max_len=200, variants=())
        U.fake_corpus(Path(tmp) / "r", 30, True, 4, max_len=200, variants=())
        cs, cr = U.open_corpus("s", root=tmp), U.open_corpus("r", root=tmp)
        fs, fr = U.fit_mu(cs), U.fit_mu(cr)
        m = model("V")
        U.set_mu(m, fs, (0, 1))
        nb, _ = U.make_batch([cs, cr], [(0, [0, 1]), (1, [0, 1])])
        b = {k: torch.from_numpy(v) for k, v in nb.items()}
        with torch.no_grad():
            o1 = m(b)
        U.set_mu(m, fr, (1,))
        with torch.no_grad():
            o2 = m(b)
        syn = b["src"][0] == 0
        assert torch.equal(o1["h"][0], o2["h"][0]) and not torch.equal(o1["h"][1], o2["h"][1])
        assert fs["mu_z_all"] != fr["mu_z_all"] and abs(fs["mu_zg"] - fr["mu_zg"]) > 0
        u = torch.from_numpy(np.asarray(cs["unit"]).astype(np.int64))
        z = U.zfun(torch.from_numpy(np.asarray(cs["dur_ms"]) / 1000.0).float())
        assert abs(float((z - m.mu_z[0, u]).mean())) < 1e-4
        assert syn.any()
    print("mu rows ok: Phase-2 refit of the real row leaves synthetic inputs bit-identical; synthetic zc mean 0")


def test_T3_packing_padding():
    rng = np.random.default_rng(2)
    A, B_ = rand_doc(rng, 25), rand_doc(rng, 17, 0)
    b1 = row_batch([[A]], 32)
    b2 = row_batch([[B_, A]], 64)
    b3 = row_batch([[A], [B_, A]], 64)
    off = len(B_[0]) + 2
    for fam in U.FAMILIES:
        # time parameters live but moderate: at scale 0.3 the read-outs amplify float32 rounding
        # (BLAS blocking differs with the row shape) to ~1e-3 in h; 2e-5 in the logits.
        m = model(fam, scale=0.05)
        with torch.no_grad():
            o1, o2, o3 = m(b1), m(b2), m(b3)
        n = len(A[0]) + 2
        for key in ("logits", "gp", "dp", "h"):
            x = o1[key][0, :n]
            assert (x - o2[key][0, off:off + n]).abs().max() <= 1e-5, (fam, key)
            assert (x - o3[key][0, :n]).abs().max() <= 1e-5, (fam, key)
            assert (x - o3[key][1, off:off + n]).abs().max() <= 1e-5, (fam, key)
        n1, _ = U.nats(o1, b1)
        n2, _ = U.nats(o2, b2)
        for k in n1:
            assert (n1[k][0, :n] - n2[k][0, off:off + n]).abs().max() <= 1e-5, (fam, k)
    print("T3 ok: outputs and nats of a document do not depend on packing or padding (<= 1e-5)")


def test_T4_document_isolation():
    rng = np.random.default_rng(3)
    A, B_ = rand_doc(rng, 20), rand_doc(rng, 18)
    nA = len(A[0]) + 2
    b = row_batch([[A, B_]], 48)
    A2 = (rng.integers(5, U.NV, len(A[0])), A[1] * 1.7, A[2] * 0 + 0.5, 1)
    B2 = (rng.integers(5, U.NV, len(B_[0])), B_[1] * 0.6, B_[2] + 0.9, 0)
    bA2 = row_batch([[A2, B_]], 48)
    bB2 = row_batch([[A, B2]], 48)
    for fam in U.FAMILIES:
        m = model(fam)
        with torch.no_grad():
            o, oa, ob = m(b), m(bA2), m(bB2)
        for key in ("logits", "gp", "dp", "h"):
            assert torch.equal(o[key][0, nA:nA + len(B_[0]) + 2], oa[key][0, nA:nA + len(B_[0]) + 2]), (fam, key)
            assert torch.equal(o[key][0, :nA], ob[key][0, :nA]), (fam, key)
        if fam == "vcurr":      # the revealed late path does not cross documents either
            rev = {"rev_g": torch.ones_like(b["ids"], dtype=torch.bool), "rev_d": torch.ones_like(b["ids"], dtype=torch.bool)}
            with torch.no_grad():
                o_, oa_, ob_ = m({**b, **rev}), m({**bA2, **rev}), m({**bB2, **rev})
            assert torch.equal(o_["h"][0, nA:], oa_["h"][0, nA:]) and torch.equal(o_["h"][0, :nA], ob_["h"][0, :nA])
        # no γ_{i+1} at the last unit (next is <eos>), at <eos>, at pads; the clock restarts at each <bos>
        g = o["gnext"][0]
        assert g[nA - 2] == 0 and g[nA - 1] == 0 and (g[nA + len(B_[0]) + 1:] == 0).all()
        assert o["e"][0, nA] == 0 and abs(float(o["e"][0, nA + 1]) - float(B_[1][0])) < 1e-6
    print("T4 ok: no attention, clock or late injection across <eos> / document boundaries")


def test_T5_sdpa_vs_eager():
    rng = np.random.default_rng(4)
    b = row_batch([[rand_doc(rng, 30), rand_doc(rng, 12, 0)], [rand_doc(rng, 50)]], 64)
    for fam in U.FAMILIES:
        m = model(fam, scale=0.05)      # see T3 on the scale
        with torch.no_grad():
            o, oe = m(b), m(b, eager=True)
        for key in ("logits", "gp", "dp", "h"):
            assert (o[key] - oe[key]).abs().max() <= 1e-4, (fam, key, float((o[key] - oe[key]).abs().max()))
    print("T5 ok: SDPA == eager (<= 1e-4)")


def test_T6_without_identical_across_arms():
    with tempfile.TemporaryDirectory() as tmp:
        U.fake_corpus(Path(tmp) / "c", 12, True, 5, max_len=300)
        cr = U.open_corpus("c", root=tmp)
        cs = U.open_corpus("c", "strat_s0", root=tmp)        # gap-only variant
        cd = U.open_corpus("c", "dshuf_s0", root=tmp)        # duration-only variant
        assert np.array_equal(cr["unit"], cs["unit"]) and not np.array_equal(cr["gap_ms"], cs["gap_ms"])
        assert np.array_equal(cr["gap_ms"], cd["gap_ms"]) and not np.array_equal(cr["dur_ms"], cd["dur_ms"])
        r = {}
        for fam in ("without", "V"):
            m = model(fam)
            r[fam] = [U.evaluate(m, c, device="cpu", micro=4) for c in (cr, cs, cd)]
        a, s, dd = r["without"]
        assert np.array_equal(a["phone"], s["phone"], equal_nan=True) and np.array_equal(a["phone"], dd["phone"], equal_nan=True)
        assert np.array_equal(np.isnan(a["gamma"]), np.isnan(s["gamma"])) and not np.array_equal(a["gamma"], s["gamma"], equal_nan=True)
        assert not np.array_equal(a["delta"], dd["delta"], equal_nan=True)
        for k in (1, 2):
            assert not np.array_equal(r["V"][0]["phone"], r["V"][k]["phone"], equal_nan=True)
        # scoring counts: phone and δ at every unit, γ at every unit but the first of its document
        N, D = len(cr["unit"]), len(cr["doc_off"]) - 1
        assert np.isfinite(a["phone"]).sum() == N and np.isfinite(a["delta"]).sum() == N
        assert np.isfinite(a["gamma"]).sum() == N - D
        wp, st = U.word_tables(cr, a)
        assert len(wp) == len(cr["word_off"]) - 1 and (st >= -1).all() and st.max() < 16
        assert abs(wp.sum() - np.nansum(a["phone"])) < 1e-3 * abs(wp.sum())
    print("T6 ok: WITHOUT phone nats bit-identical across arms (gap-only and duration-only variants; V differs)")


def test_T7_likelihood_mass():
    g = torch.Generator().manual_seed(0)
    for src in (0, 1):
        step, x0 = U.GRID[src]
        for kind, ncol in (("gamma", 13), ("delta", 12)):
            p = torch.randn(6, ncol, generator=g, dtype=torch.float64) * 1.5
            K = int(round((U.TAIL[kind] - x0) / step))
            x = torch.tensor([x0 + k * step for k in range(K + 1)], dtype=torch.float64)
            pp = p[:, None, :].expand(-1, K + 1, -1)
            s = torch.full((6, K + 1), src)
            xx = x[None].expand(6, -1)
            lp = U.gamma_logp(pp, xx, s) if kind == "gamma" else U.delta_logp(pp, xx, s)
            tot = lp.exp().sum(1)
            if kind == "gamma":
                tot = tot + torch.sigmoid(p[:, 0])
            assert (tot - 1).abs().max() <= 1e-6, (src, kind, tot)
            # off-grid, below-support and tail values land in the end bins
            lo = U.delta_logp(p[:, :12], torch.full((6,), 0.004, dtype=torch.float64), torch.full((6,), src))
            assert torch.allclose(lo, U.delta_logp(p[:, :12], torch.full((6,), x0, dtype=torch.float64), torch.full((6,), src)))
    # float32 path (training) also sums to 1 within 1e-5
    p = torch.randn(3, 13, generator=g)
    K = int(round((10 - 0.03) / 0.01))
    x = (0.03 + 0.01 * torch.arange(K + 1, dtype=torch.float64)).float()
    lp = U.gamma_logp(p[:, None].expand(-1, K + 1, -1), x[None].expand(3, -1), torch.ones(3, K + 1, dtype=torch.long))
    assert ((lp.exp().sum(1) + torch.sigmoid(p[:, 0])) - 1).abs().max() < 1e-5
    # log1mexp: finite gradients also where exp(x) rounds to 1 (the branch torch.where drops)
    x = torch.tensor([-1e-12, -1e-8, -1e-6, -0.5, -0.7, -3.0], requires_grad=True)
    U.log1mexp(x).sum().backward()
    assert torch.isfinite(x.grad).all(), x.grad
    print("T7 ok: γ and δ masses sum to 1 ± 1e-6 on both grids")


def test_T8_shared_init():
    ms = {f: U.build(f, 7, CFG) for f in U.FAMILIES}
    sd = {f: m.state_dict() for f, m in ms.items()}
    for f in U.FAMILIES:
        for k, v in sd[f].items():
            for f2 in U.FAMILIES:
                if k in sd[f2] and sd[f2][k].shape == v.shape:
                    assert torch.equal(v, sd[f2][k]), (f, f2, k)
    shared = set.intersection(*(set(s) for s in sd.values()))
    assert any(k.startswith("blocks.") for k in shared) and "tok.weight" in shared and "gamma_head.fc.weight" in shared
    assert "delta_head.fc.weight" in set(sd["V"]) & set(sd["without"]) & set(sd["rotonly"])
    assert not torch.equal(U.build("V", 8, CFG).state_dict()["tok.weight"], sd["V"]["tok.weight"])
    print(f"T8 ok: {len(shared)} shared tensors equal at init across families for the same seed")


def test_batching():
    with tempfile.TemporaryDirectory() as tmp:
        U.fake_corpus(Path(tmp) / "r", 60, True, 1, variants=("strat_s0",))
        U.fake_corpus(Path(tmp) / "s", 80, False, 2, variants=())
        r, rs, s = U.open_corpus("r", root=tmp), U.open_corpus("r", "strat_s0", root=tmp), U.open_corpus("s", root=tmp)
        b1, b2 = U.phase2_batches(r, s, 0, passes=3), U.phase2_batches(rs, s, 0, passes=3)
        assert b1 == b2 and len(b1) > 0 and all(len(x) == U.BATCH_ROWS for x in b1)
        assert sum(ci == 1 for ci, _ in b1[0]) == round(U.BATCH_ROWS * U.REPLAY)
        assert U.phase2_batches(r, s, 1, passes=3) != b1
        nb, idx = U.make_batch([r, s], b1[0][:4])
        assert (nb["seg"] > 0).sum(1).max() <= U.CTX
        L = U.doc_lengths(r)
        assert all(sum(L[k] + 2 for k in row) <= U.CTX for row in U.pack(L, range(len(L))))
        f = U.fit_mu(r)
        assert f["mu_z"][:U.SPN].abs().sum() == 0 and (f["mu_z"][U.SPN:] > 0).all() and f["mu_zg"] > 0
    print("batching ok: Phase-2 batches identical across arms, 20% replay rows, rows ≤ 1024")


def test_curricula():
    """Schedules (spec addenda 7-8), vcurr draws, and the exact class factorisation of V-womb."""
    S = U.curriculum
    assert S("vcurr", 0.0) == (1, 1) and S("vcurr", 0.29) == (1, 1) and S("vcurr", 0.45)[0] == 1 and abs(S("vcurr", 0.45)[1] - 0.5) < 1e-9
    assert abs(S("vcurr", 0.75)[0] - 0.5) < 1e-9 and S("vcurr", 0.75)[1] == 0 and S("vcurr", 0.95) == (0, 0)
    assert S("vcurr", 1.0) == (0, 0) and S("V", 0.1) is None
    for f in np.linspace(0, 1, 101):
        pg, pd = S("vcurr", f)
        assert 0 <= pd <= pg <= 1
        g, w = S("vwomb", f)
        assert g == w and (f >= 0.3 or g == 0) and (f < 0.6 or g == 1)
    assert abs(S("vwomb", 0.45)[0] - 0.5) < 1e-9
    d = U.curriculum_inputs("vcurr", (0.8, 0.3), (4, 1000), 0, 5, 1)
    assert (d["rev_d"] <= d["rev_g"]).all() and abs(d["rev_g"].mean() - 0.8) < 0.03 and abs(d["rev_d"].mean() - 0.3) < 0.03
    assert np.array_equal(d["rev_g"], U.curriculum_inputs("vcurr", (0.8, 0.3), (4, 1000), 0, 5, 1)["rev_g"])
    assert U.curriculum_inputs("vcurr", (0.0, 0.0), (2, 3), 0, 0, 0) == {}
    assert U.curriculum_inputs("vwomb", (1.0, 1.0), (2, 3), 0, 0, 0) == {}
    assert U.curriculum_inputs("vwomb", (0.0, 0.0), (2, 3), 0, 0, 0)["gate"].sum() == 0
    # V-womb: class probabilities sum to 1, within-class distributions sum to 1, class + within == phone nats
    rng = np.random.default_rng(6)
    b = row_batch([[rand_doc(rng, 20), rand_doc(rng, 9, 0)]], 40)
    m = model("vwomb")
    with torch.no_grad():
        o = m({**b, "gate": torch.zeros(b["ids"].shape)})
        o1 = m(b)
    lc = U.class_logp(o["logits"])
    assert (lc.exp().sum(-1) - 1).abs().max() < 1e-5
    lp = o["logits"].log_softmax(-1)
    within = lp - lc[..., U.CLASS_OF_T]
    for k in range(U.data.N_CLASS):
        sel = U.CLASS_OF_T == k
        assert (within[..., sel].exp().sum(-1) - 1).abs().max() < 1e-5
    n, _ = U.nats(o, b, classes=True)
    assert (n["class"] + n["within"] - n["phone"]).abs().max() < 1e-6 and (n["within"] >= -1e-5).all()
    assert not torch.equal(o["h"], o1["h"])      # g = 0 hides the fine identity (E_fine dropped at units)
    print("curricula ok: vcurr / vwomb schedules, p_δ <= p_γ draws, class factorisation exact")


def test_varlen_cuda():
    """The varlen attention path (CUDA, bf16 autocast) against the masked SDPA path, all families.
    Skipped without a GPU (run under `heavy`)."""
    if not torch.cuda.is_available():
        print("varlen skipped: no CUDA")
        return
    rng = np.random.default_rng(12)
    b = row_batch([[rand_doc(rng, 30), rand_doc(rng, 12, 0)], [rand_doc(rng, 50)], [rand_doc(rng, 7)]], 64)
    b = {k: v.cuda() for k, v in b.items()}
    for fam in U.FAMILIES:
        m = model(fam, scale=0.05).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ov = m(b)
            U.VARLEN = False
            try:
                om = m(b)
            finally:
                U.VARLEN = True
        live = b["seg"] > 0
        for key in ("logits", "gp", "dp"):
            d = (ov[key].float() - om[key].float())[live].abs().max()
            assert d <= 5e-2, (fam, key, float(d))
    print("varlen ok: CUDA varlen == masked SDPA in bf16 (<= 5e-2 on logits/heads)")


# ---------------------------------------------------------------- akroatis add-on (A1-A6)

OLD_FAMILIES = ("main", "V", "without", "rotonly", "vcurr", "vwomb")
ORIG_REF = "72bb684dc3ff08cf24fd456c30f8a69dda17650d"     # main just before the akroatis add-on


def listen_batch(b, listen_ms, subset_ms=None):
    t, sub = U.listen_eval_inputs(b, listen_ms, listen_ms if subset_ms is None else subset_ms)
    return {**b, "listen_t": t}, sub


def test_A1_akroatis_is_V_at_t0():
    rng = np.random.default_rng(20)
    b = row_batch([[rand_doc(rng, 20), rand_doc(rng, 9, 0)], [rand_doc(rng, 30)]], 40)
    z = {"listen_t": torch.zeros(b["ids"].shape)}
    mV0, mA0 = model("V", live=False), model("akroatis", live=False)
    mV = model("V")
    mA = model("akroatis", live=False)
    missing, unexpected = mA.load_state_dict(mV.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("elapsed_W.") for k in missing) and missing
    with torch.no_grad():
        for mv, ma in ((mV0, mA0), (mV, mA)):
            oV = mv(b)
            for bb in (b, {**b, **z}):
                oA = ma(bb)
                for key in ("logits", "gp", "dp", "h", "h5"):
                    assert torch.equal(oV[key], oA[key]), key
            nV, _ = U.nats(oV, b)
            nA, _ = U.nats(ma({**b, **z}), {**b, **z})
            for k in nV:
                assert torch.equal(nV[k], nA[k]), k
        # W_t = 0 but t > 0: the query rotation alone moves the outputs (t reaches every layer's query)
        bt, _ = listen_batch(b, 100)
        assert (bt["listen_t"] > 0).any() and not torch.equal(mA(bt)["logits"], mV(b)["logits"])
    print("A1 ok: akroatis with W_t = 0 and t = 0 == V bitwise (outputs and nats, init and live V weights)")


def test_A2_akroatis_causality():
    rng = np.random.default_rng(21)
    b = row_batch([[rand_doc(rng, 14)]], 16)
    T = 16
    k_, m_ = torch.arange(T)[:, None], torch.arange(T)[None, :]
    m = model("akroatis")
    bt, _ = listen_batch(b, 50)
    assert (bt["listen_t"] > 0).sum() >= 3
    dep = dependence(m, b, extra={"listen_t": bt["listen_t"]})
    for out in ("gp", "logits", "dp", "h5"):
        for inp in ("dur", "emb", "gap"):
            assert not (dep[out][inp] & (k_ < m_)).any(), (out, inp)
    assert dep["gp"]["gap"][5, 5] and dep["logits"]["dur"][5, 5]
    # finite perturbations, two documents + pads: t_m reaches outputs at k >= m of its own document only;
    # γ_{i+1} beyond the event γ_{i+1} >= T changes nothing at i (nor before)
    rng = np.random.default_rng(22)
    b = row_batch([[rand_doc(rng, 12), rand_doc(rng, 9, 0)]], 28)
    seg, kk = b["seg"][0], torch.arange(28)
    bt, sub = listen_batch(b, 100)
    with torch.no_grad():
        o = m(bt)
        for mpos in torch.nonzero(bt["listen_t"][0] > 0)[:, 0].tolist():
            b2 = {**bt, "listen_t": bt["listen_t"].clone()}
            b2["listen_t"][0, mpos] *= 2.5
            o2 = m(b2)
            must = ((seg == seg[mpos]) & (kk < mpos)) | (seg != seg[mpos])
            for out in ("logits", "gp", "dp", "h"):
                assert torch.equal(o[out][0, must], o2[out][0, must]), (mpos, out)
            assert not torch.equal(o["logits"][0, mpos], o2["logits"][0, mpos]), mpos
            # γ_{i+1} (i = mpos) changed but still >= T: the fed t is the same and nothing at k <= i moves
            b3 = {k: v.clone() for k, v in b.items()}
            b3["gap"][0, mpos + 1] += 0.4
            b3t, sub3 = listen_batch(b3, 100)
            assert torch.equal(b3t["listen_t"], bt["listen_t"]) and torch.equal(sub3, sub)
            o3 = m(b3t)
            keep = ((seg == seg[mpos]) & (kk <= mpos)) | (seg != seg[mpos])
            for out in ("logits", "gp", "dp", "h"):
                assert torch.equal(o[out][0, keep], o3[out][0, keep]), (mpos, out)
        b2 = {k: v.clone() for k, v in bt.items()}
        pad = seg == 0
        b2["listen_t"][0, pad] = 0.7
        o2 = m(b2)
        for out in ("logits", "gp", "dp", "h"):
            assert torch.equal(o[out][0, ~pad], o2[out][0, ~pad]), ("pads", out)
    print("A2 ok: akroatis causal (Jacobian + finite perturbations of t); γ_{i+1} beyond γ >= T never reaches i")


def test_A3_conditional_gamma_mass():
    g = torch.Generator().manual_seed(23)
    for src in (0, 1):
        step, x0 = U.GRID[src]
        gr = U.data.GRID_OF_SRC[src][0]
        K = int(round((U.TAIL["gamma"] - x0) / step))
        x = torch.tensor([x0 + k * step for k in range(K + 1)], dtype=torch.float64)
        p = torch.randn(6, 13, generator=g, dtype=torch.float64) * 1.5
        pp, s = p[:, None, :].expand(-1, K + 1, -1), torch.full((6, K + 1), src)
        for t_ms in (0, 10, 20, 30, 50, 75, 200, 1000, 2990, 3000):
            t_ms = t_ms // gr * gr
            t = torch.full((6, K + 1), t_ms / 1000.0, dtype=torch.float64)
            lp = U.gamma_logp_given(pp, x[None].expand(6, -1), t, s)
            kt = max(0, int(round((t_ms / 1000.0 - x0) / step)))
            tot = lp[:, kt:].exp().sum(1)
            if t_ms == 0:
                tot = tot + torch.sigmoid(p[:, 0])
                assert torch.equal(lp, U.gamma_logp(pp, x[None].expand(6, -1), s))
            assert (tot - 1).abs().max() <= 1e-4, (src, t_ms, tot)
            assert (tot - 1).abs().max() <= 1e-9, (src, t_ms, tot)          # float64: exact
        # float32 (training) and the t = 0 outcome γ = 0
        pf = p.float()[:, None, :].expand(-1, K + 1, -1)
        t = torch.full((6, K + 1), 0.2)
        lp = U.gamma_logp_given(pf, x.float()[None].expand(6, -1), t, s)
        kt = int(round((0.2 - x0) / step))
        assert (lp[:, kt:].exp().sum(1) - 1).abs().max() <= 1e-4
        z = torch.zeros(6)
        assert torch.equal(U.gamma_logp_given(p, z.double(), z.double(), torch.full((6,), src)),
                           U.gamma_logp(p, z.double(), torch.full((6,), src)))
    # finite gradients through log S(t)
    p = torch.randn(5, 13, generator=g, requires_grad=True)
    t = torch.tensor([0.0, 0.01, 0.2, 1.0, 3.0])
    U.gamma_logp_given(p, t + 0.05, t, torch.ones(5, dtype=torch.long)).sum().backward()
    assert torch.isfinite(p.grad).all()
    # the hazard on the likelihood's bins: S(0) = 1, S non-increasing, h in [0, 1], h(0) = P(0), and on the
    # real grid h(g) = P(γ in g's bin | γ >= g) = exp gamma_logp_given(g, g); the binned empirical hazard of
    # γ values drawn on the grid agrees with the model's (no half-bin offset)
    for src in (0, 1):
        s5 = torch.full((5,), src)
        S_, h = U.gamma_hazard(p.detach(), s5)
        assert torch.equal(S_[:, 0], torch.ones(5)) and (S_[:, 1:] <= S_[:, :-1] + 1e-6).all()
        assert ((h >= -1e-6) & (h <= 1 + 1e-6)).all() and h.shape[-1] == 201
        assert torch.allclose(h[:, 0], torch.sigmoid(p.detach()[:, 0]))
    S_, h = U.gamma_hazard(p.detach(), torch.ones(5, dtype=torch.long))
    for k in (4, 10, 57):
        t = torch.full((5,), k * 0.01)
        want = U.gamma_logp_given(p.detach(), t, t, torch.ones(5, dtype=torch.long)).exp()
        assert torch.allclose(h[:, k], want, atol=1e-6), k
        assert torch.allclose(S_[:, k], U.gamma_log_surv(p.detach(), t, torch.ones(5, dtype=torch.long)).exp())
    # empirical: γ ~ the head of row 0 on the real grid (bin centres), many draws -> close to the model curve
    q = p.detach()[:1]
    K = int(round((U.TAIL["gamma"] - 0.03) / 0.01))
    xs = torch.tensor([0.0] + [0.03 + 0.01 * k for k in range(K + 1)], dtype=torch.float64)
    lp = U.gamma_logp(q.double().expand(len(xs), -1), xs, torch.ones(len(xs), dtype=torch.long))
    gs = xs[torch.multinomial(lp.exp().float(), 200000, replacement=True, generator=g)]
    ge, in_ = U.binned_empirical_hazard(torch.round(gs * 1000), torch.ones(len(gs), dtype=torch.long))
    emp = in_ / ge.clamp(min=1)
    ok = ge > 10000
    assert (emp[ok] - h[0][ok].double()).abs().max() < 0.02, (emp[ok] - h[0][ok].double()).abs().max()
    print("A3 ok: P(bin | γ >= t) sums to 1 over the bins from t's bin up (both grids, 1e-9 in float64, 1e-4 float32); "
          "t = 0 is gamma_logp exactly")


def fake_corpora(tmp):
    U.fake_corpus(Path(tmp) / "r", 20, True, 31, max_len=300, variants=())
    U.fake_corpus(Path(tmp) / "s", 20, False, 32, max_len=300, variants=())
    return U.open_corpus("r", root=tmp), U.open_corpus("s", root=tmp)


def test_A4_listen_sampler():
    raw = U.listen_draw((200, 1000), 0, 3, 1)
    assert np.array_equal(raw, U.listen_draw((200, 1000), 0, 3, 1))
    assert not np.array_equal(raw, U.listen_draw((200, 1000), 0, 4, 1))
    assert not np.array_equal(raw, U.listen_draw((200, 1000), 1, 3, 1))
    assert abs((raw == 0).mean() - U.LISTEN_P0) < 0.005
    pos = raw[raw > 0]
    assert pos.min() >= U.LISTEN_LO and pos.max() <= U.LISTEN_HI
    u = (np.log(pos) - math.log(U.LISTEN_LO)) / (math.log(U.LISTEN_HI) - math.log(U.LISTEN_LO))
    assert np.abs(np.quantile(u, np.linspace(0.1, 0.9, 9)) - np.linspace(0.1, 0.9, 9)).max() < 0.01
    with tempfile.TemporaryDirectory() as tmp:
        cr, cs = fake_corpora(tmp)
        nb, _ = U.make_batch([cr, cs], [(0, [0, 1, 2]), (1, [0, 1, 2]), (0, [3, 4]), (1, [3])])
        for fam in OLD_FAMILIES:
            assert U.listen_inputs(fam, nb, 0, 5, 0) == {}
        d = U.listen_inputs("akroatis", nb, 0, 5, 0)
        assert np.array_equal(d["listen_t"], U.listen_inputs("akroatis", nb, 0, 5, 0)["listen_t"])
        t_ms = np.round(d["listen_t"].astype(np.float64) * 1000).astype(np.int64)
        gr = np.where(nb["src"] == 1, 10, 25)
        g = U.next_gap_ms(nb["ids"], nb["seg"], nb["gap"])
        unit = nb["ids"] >= U.SPN
        eos = np.zeros_like(unit)
        eos[:, :-1] = unit[:, :-1] & (nb["ids"][:, 1:] == U.EOS) & (nb["seg"][:, 1:] == nb["seg"][:, :-1])
        assert eos.sum() == 9
        assert (t_ms % gr == 0).all() and (t_ms[g >= 0] <= g[g >= 0]).all() and (t_ms[(g < 0) & ~eos] == 0).all()
        # exactly: floor(raw) on the grid where that is <= γ_{i+1} (γ = inf before EOS), else 0
        r = U.listen_draw(nb["ids"].shape, 0, 5, 0)
        f = np.floor(r * 1000 / gr).astype(np.int64) * gr
        assert np.array_equal(t_ms, np.where((unit & (g >= 0) & (f <= g)) | eos, f, 0))
        # the weights: 1 where t > 0 or no target; 1 / π(γ) at t = 0
        w = d["listen_w"]
        assert np.array_equal(w[t_ms > 0], np.ones((t_ms > 0).sum(), np.float32))
        assert (w >= 1).all() and (w <= 1 / U.LISTEN_P0 + 1e-5).all() and (w[(g == 0) & (t_ms == 0)] == 1).all()
        assert (t_ms > 0).sum() > 20 and ((t_ms > 0) & (nb["src"] == 0)).any() and ((t_ms > 0) & (nb["src"] == 1)).any()
        # the fed value equals the γ input bit for bit when t = γ (same float32 conversion of integer ms)
        eq = (t_ms == g) & (t_ms > 0)
        if eq.any():
            assert np.array_equal(d["listen_t"][:, :-1][eq[:, :-1]], nb["gap"][:, 1:][eq[:, :-1]])
        # π(γ) is the selection at t = 0: by simulation P(t_fed = 0 | γ) == listen_p_zero, so the weighted count
        # of t = 0 positions, E[1[t = 0] / π(γ) | γ] = 1, does not depend on γ (t = 0 learns P(·), not short γ)
        for src_, grs in ((1, 10), (0, 25)):
            for gv in (0, 10, 25, 50, 200, 1000, 2990, 5000, -1):
                if gv > 0 and gv % grs:
                    continue
                ids = np.full((1000, 64), U.SPN, np.int64)
                ids[:, -1] = U.EOS if gv < 0 else U.SPN
                seg = np.ones_like(ids)
                gap = np.full(ids.shape, max(gv, 0) / 1000.0, np.float32)
                mb = {"ids": ids, "seg": seg, "gap": gap, "src": np.full_like(ids, src_)}
                if gv < 0:          # one unit then EOS per row: γ = inf
                    ids[:, :] = U.EOS
                    ids[:, ::2] = U.SPN
                dd = U.listen_inputs("akroatis", mb, 0, 1, gv + 1)
                pos = (ids >= U.SPN)[:, :-1]
                z = (dd["listen_t"][:, :-1] == 0)[pos]
                pi = float(U.listen_p_zero(np.array(gv), grs))
                assert abs(z.mean() - pi) < 0.01, (src_, gv, z.mean(), pi)
                assert np.allclose(dd["listen_w"][:, :-1][pos][z], 1 / pi, rtol=1e-6)
                assert abs((z * dd["listen_w"][:, :-1][pos]).mean() - 1) < 0.03, (src_, gv)
        assert U.listen_p_zero(np.array(0), 10) == 1.0 and U.listen_p_zero(np.array(0), 25) == 1.0
        # Phase 1 on CPU, two steps: the draws reach the loss and W_t learns; finite
        m = model("akroatis", live=False)
        a = argparse.Namespace(micro=2, warmup=1, phase=1, seed=0)
        batches = [[(0, [0, 1, 2]), (1, [0, 1, 2])], [(0, [3, 4]), (1, [3, 4])]]
        curve, *_ = U.train_loop(m, [cr, cs], batches, a, "cpu", log_every=1)
        assert all(math.isfinite(r_["loss"]) for r_ in curve)
        assert any(p.abs().sum() > 0 for p in m.elapsed_W.parameters())
    print("A4 ok: t sampler on the grid, t <= γ_{i+1}, P(0) and log-uniform part as specified, deterministic; "
          "two CPU training steps move W_t")


def test_A5_eval_listen_subset():
    with tempfile.TemporaryDirectory() as tmp:
        U.fake_corpus(Path(tmp) / "corpus" / "control_a", 10, True, 33, max_len=200, variants=())
        root = Path(tmp) / "corpus"
        c = U.open_corpus("control_a", root=root)
        gap = np.asarray(c["gap_ms"]).astype(np.int64)
        first = np.zeros(len(gap), bool)
        first[np.asarray(c["doc_off"])[:-1]] = True
        mA, mV = model("akroatis"), model("V")
        r0 = U.evaluate(mV, c, device="cpu", micro=4)
        for T in (0, 25, 200):
            want = ~first & (gap >= T)
            ra = U.evaluate(mA, c, device="cpu", micro=4, listen_ms=T)
            rb = U.evaluate(mA, c, device="cpu", micro=4, listen_ms=0, subset_ms=T)
            rv = U.evaluate(mV, c, device="cpu", micro=4, subset_ms=T)
            for r in (ra, rb, rv):
                assert np.array_equal(r["subset"], want), T
            for k in ("phone", "gamma", "delta"):       # the subset flag never changes V's nats
                assert np.array_equal(rv[k], r0[k], equal_nan=True)
            if T > 0:
                assert not np.allclose(ra["phone"][want], rb["phone"][want])
                assert np.isfinite(ra["gamma"][want]).all()
        try:
            U.evaluate(mV, c, device="cpu", listen_ms=100)
            raise AssertionError("V accepted listen_ms > 0")
        except AssertionError as e:
            assert "akroatis" in str(e)
        # end to end: checkpoints, the driver's eval list, cmd_eval on CPU and compare-akroatis, all in tmp
        old_cache, old_env = U.CACHE, os.environ.get("KAIROS_RUNS_UPSILON6PHI")
        U.CACHE = Path(tmp) / "cache"
        os.environ["KAIROS_RUNS_UPSILON6PHI"] = str(Path(tmp) / "runs")
        try:
            import run_upsilon6phi as R
            seeds = [0, 1]
            for s in seeds:
                for fam, arm in (("akroatis", "real"), ("akroatis", "gstrat"), ("V", "real"), ("main", "real")):
                    mm = model(fam, seed=s)
                    U.save_ckpt(mm, U.p2_tag(fam, arm, 0, s), {"seed": s})
            date = "2099-01-01"
            for tag, listen, subset, hz in R.akroatis_evals(seeds):
                U.cmd_eval(argparse.Namespace(ckpt=str(U.ckpt_path(tag)), corpus="control_a", variant=None, root=root,
                                              override="", micro=4, max_docs=0, eager=False, reveal="none",
                                              listen_t=listen, subset_t=subset, hazard=hz, device="cpu", date=date,
                                              prereg_commit=""))
            tag = U.p2_tag("akroatis", "real", 0, 0)
            e = torch.load(U.CACHE / "eval" / f"{U.eval_tag(tag, 'control_a', None, '', 25, 200)}.pt")
            wo = np.asarray(c["word_off"])
            assert np.array_equal(e["word_subset"].numpy(), (~first & (gap >= 200))[wo[:-1]])
            rec = json.loads((U.out_dir(date) / f"eval_{U.eval_tag(tag, 'control_a', None, '', 25, 200)}.json").read_text())
            assert rec["listen_t_ms"] == 25 and rec["subset_t_ms"] == 200 and rec["subset_summary"]["n_words"] > 0
            U.cmd_compare_akroatis(argparse.Namespace(date=date, suffix="", seeds=seeds, prereg_commit=""))
            d = json.loads((U.out_dir(date) / "decision_akroatis.json").read_text())["results"]
            ha1 = d["HA1_listen_200_vs_25_on_S200"]
            bc = d["curve_d_T_by_class"]["real"]
            assert [r["T_ms"] for r in bc] == list(U.LISTEN_TS[1:]) and all("next" in r and "prev" in r for r in bc)
            assert len(ha1["d"]) == 2 and isinstance(ha1["passes"], bool)
            assert d["curve_d_T"]["gstrat"][0]["d_mean"] == 0 and d["curve_d_T"]["real"][-1]["d_mean"] is not None
            assert all(r["main_gain_mean"] is not None for r in d["main_gain_fraction"])
            for fam in ("V", "akroatis"):
                h = d["hazard_real_base0"][fam]
                assert h["seeds_present"] == seeds and len(h["mean_hazard"]) == 201 and len(h["empirical_hazard"]) == 201
            assert d["same_base"]["passes"] is None          # no Phase-2 records here (A7 covers them)
        finally:
            U.CACHE = old_cache
            if old_env is None:
                os.environ.pop("KAIROS_RUNS_UPSILON6PHI", None)
            else:
                os.environ["KAIROS_RUNS_UPSILON6PHI"] = old_env
    print("A5 ok: --listen-t / --subset-t: S_T == {γ >= T} exactly (akroatis and V), V's nats unchanged by the "
          "subset; driver eval list + cmd_eval (CPU) + compare-akroatis end to end")


def original_module():
    """stage_upsilon6phi.py as of ORIG_REF (before the add-on), imported under another name; None without git."""
    here = Path(U.__file__).resolve().parent
    try:
        src = subprocess.run(["git", "-C", str(here), "show", f"{ORIG_REF}:kairos/stage_upsilon6phi.py"],
                             capture_output=True, check=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    d = Path(tempfile.mkdtemp())
    (d / "stage_upsilon6phi_orig.py").write_text(src, encoding="utf-8")
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    spec = importlib.util.spec_from_file_location("stage_upsilon6phi_orig", d / "stage_upsilon6phi_orig.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_A6_old_families_unchanged():
    """Every pre-add-on family against the original code (git ORIG_REF), same weights: forward, nats, evaluate
    and two CPU training steps (curriculum draws, optimiser, loss) are bit-identical."""
    O = original_module()
    if O is None:
        print("A6 skipped: no git history")
        return
    nt = torch.get_num_threads()
    torch.set_num_threads(1)    # multi-threaded CPU kernels are not bitwise reproducible run to run (first call)
    try:
        _old_families_vs(O)
    finally:
        torch.set_num_threads(nt)
    print("A6 ok: main, V, without, rotonly, vcurr, vwomb bit-identical to the pre-add-on code (forward, nats, "
          "evaluate, two training steps)")


def _old_families_vs(O):
    assert set(O.FAMILIES) == set(OLD_FAMILIES)
    rng = np.random.default_rng(24)
    b = row_batch([[rand_doc(rng, 20), rand_doc(rng, 9, 0)], [rand_doc(rng, 30)]], 40)
    with tempfile.TemporaryDirectory() as tmp:
        cr, cs = fake_corpora(tmp)
        for fam in OLD_FAMILIES:
            mn = model(fam)
            mo = O.build(fam, 0, CFG).eval()
            mo.load_state_dict(mn.state_dict())         # strict: the same parameter and buffer names
            extras = [{}]
            if fam == "vcurr":
                extras.append({"rev_g": b["ids"] % 2 == 0, "rev_d": b["ids"] % 3 == 0})
            if fam == "vwomb":
                extras.append({"gate": (b["ids"] % 2).float()})
            with torch.no_grad():
                for ex in extras:
                    on, oo = mn({**b, **ex}), mo({**b, **ex})
                    for key in ("logits", "gp", "dp", "h"):
                        assert torch.equal(on[key], oo[key]), (fam, key)
                    nn_, _ = U.nats(on, b, classes=fam == "vwomb")
                    no, _ = O.nats(oo, b, classes=fam == "vwomb")
                    assert nn_.keys() == no.keys() and all(torch.equal(nn_[k], no[k]) for k in nn_), fam
            rn, ro = U.evaluate(mn, cr, device="cpu", micro=4), O.evaluate(mo, cr, device="cpu", micro=4)
            assert rn.keys() == ro.keys() and all(np.array_equal(rn[k], ro[k], equal_nan=True) for k in rn), fam
            assert U.summary(rn) == O.summary(ro)
            a = argparse.Namespace(micro=1, warmup=1, phase=1, seed=0)
            batches = [[(0, [0, 1]), (1, [0])], [(1, [1, 2]), (0, [2])]]
            curves = []
            for M, mm in ((U, mn), (O, mo)):
                mm.train()
                cv, *_ = M.train_loop(mm, [cr, cs], batches, a, "cpu", log_every=1)
                curves.append([{k: v for k, v in r.items() if k != "seconds"} for r in cv])
            assert curves[0] == curves[1], fam
            sn, so = mn.state_dict(), mo.state_dict()
            assert all(torch.equal(sn[k], so[k]) for k in sn), fam
        assert U.eval_tag("x", "control_a", None, "rot_off") == O.eval_tag("x", "control_a", None, "rot_off")


def test_A7_step0_excludes_listeners():
    """The pre-registered Step0_same_base check ignores the add-on's Phase-2 records (same runs dir); the
    add-on checks its own (cmd_compare_akroatis -> same_base)."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)

        def rec(fam, arm, seed, sha):
            (out / f"record_p2_{fam}_{arm}_b0_s{seed}.json").write_text(json.dumps(
                {"family": fam, "arm": arm, "seed": seed, "base_seed": 0, "data": {"base_checkpoint": {"sha256": sha}}}))
        for s_ in (0, 1):
            rec("V", "real", s_, "a")
            rec("V", "strat", s_, "a")
        ref = U.gate_step0(out)
        O = original_module()
        if O is not None:
            assert ref == O.gate_step0(out)
        rec("akroatis", "real", 0, "b")
        rec("akroatis", "gstrat", 0, "c")       # a retrained add-on base: the pre-registered check is untouched
        assert U.gate_step0(out) == ref and ref["passes"] is True and list(ref["groups"]) == ["V_b0"]
        la = U.gate_step0(out, listeners=True)
        assert list(la["groups"]) == ["akroatis_b0"] and la["passes"] is False
    print("A7 ok: Step0_same_base ignores the akroatis records; the add-on has its own same-base check")


ALL = [test_T1_identity_at_init, test_T2_causality, test_T2_finite_perturbation, test_T3_packing_padding,
       test_T4_document_isolation, test_T5_sdpa_vs_eager, test_T6_without_identical_across_arms, test_T7_likelihood_mass,
       test_T8_shared_init, test_batching, test_curricula, test_mu_rows, test_varlen_cuda,
       test_A1_akroatis_is_V_at_t0, test_A2_akroatis_causality, test_A3_conditional_gamma_mass, test_A4_listen_sampler,
       test_A5_eval_listen_subset, test_A6_old_families_unchanged, test_A7_step0_excludes_listeners]

if __name__ == "__main__":
    print("vocabulary:", U.VOCAB_SOURCE)
    for t in ALL:
        t()
