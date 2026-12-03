# SPDX-License-Identifier: MIT
"""CPU tests T1-T8 of the Υ6Φ model (design §8), on the tiny config (d=64, L=4,
1 head, late layers 3-4) with the same code paths as the full model.

Run: python test_upsilon6phi.py   (or pytest test_upsilon6phi.py)
"""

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


ALL = [test_T1_identity_at_init, test_T2_causality, test_T2_finite_perturbation, test_T3_packing_padding,
       test_T4_document_isolation, test_T5_sdpa_vs_eager, test_T6_without_identical_across_arms, test_T7_likelihood_mass,
       test_T8_shared_init, test_batching, test_curricula, test_mu_rows, test_varlen_cuda]

if __name__ == "__main__":
    print("vocabulary:", U.VOCAB_SOURCE)
    for t in ALL:
        t()
