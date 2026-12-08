# SPDX-License-Identifier: MIT
"""Υ7Α Stage 1 tests, synthetic data only. Run: python test_upsilon7alpha_stadio1.py

S1 nerve: shapes, Binomial counts / n_c with mean lam / n_c, log1p for twin/GRU, seeded per step;
S2 the cortex time loop with unbind gives bit-identical outputs and gradients to the I[:, t] loop;
S3 twin layer against a plain reference (sigmoid, no reset), gradients flow;
S4 GRU hidden size: largest H with GRU layer parameters <= SNN layer parameters;
S5 pretraining loss aligns horizons (shifted truth -> 0), persistence reference;
S6 provisional supervised loss: finite, heads are stop-gradient (no cortex gradient from them);
S7 exact resume on the CPU: k steps + checkpoint + fresh objects + (n - k) steps == n steps,
   bit for bit, for snn / twin / gru and both phases;
S8 the P/S rule of prereg §5 (all branches) and the Γ storage share of §6;
S9 onset-population events with the 28 ms refractory time;
S10 (GPU) CUDA graph step == eager step (GRU: population graph, bit-identical); exact resume with graphs; loader + Γ + trainer on
    synthetic sources, with and without the second-stream overlap (identical bins).
Supervised phase (prereg_epivlepsi.md, 22:17):
S11 onset loss: Gaussian grid mass Z, quantity loss 0 at p = g for isolated onsets, care mask (first 32 ms,
    don't-care zones), N counts onsets >= 32 ms only, equal weight per domain;
S12 offset head: output d at bin b is trained on the offset of bin b - d (and nowhere else);
S13 identity segments: onsets and silence starts ('sil'), silence at the clip start;
S14 scoring: greedy TP count == metrikes.antistoixisi count; estimates dropped only inside don't-care zones
    and away from every reference; the edge window [32 ms, L - 28 ms);
S15 θ/δ tuning on synthetic outputs: recovers δ = 12 ms and a θ just above the noise, F̄ = 1, zero timing
    error with the offset head; flag at the 24 ms limit; stop point of a dead detector;
S16 tuning guard: only 'rythmisi' sources;
S17 the whole run loop (pretraining -> supervised): interrupted + resumed == uninterrupted (parameters and
    log), kept checkpoints, health checks (non-finite loss, pretraining loss, dead/saturated population);
S18 evaluation pieces on the CPU: eval outputs, collector (identity / silence accuracy), report end to end;
S19 (GPU) tuning-set evaluation through Γ on synthetic tuning sources (deterministic); the run loop with
    CUDA graphs, interrupted + resumed == uninterrupted.
"""

import copy
import math

import numpy as np
import torch

import upsilon7alpha_floios as FL
import upsilon7alpha_stadio1 as S1

CUDA = torch.cuda.is_available()


def lam_for(step: int, B: int, T: int, seed: str = "x") -> torch.Tensor:
    """Synthetic cochlea output, a pure function of the step (stands in for the loader)."""
    r = np.random.default_rng(S1.seed_int(f"test:{seed}:{step}"))
    base = r.gamma(2.0, 0.5, size=(B, T, S1.N_CH, S1.N_CLS))
    scale = np.array([100.0, 10.0, 2.0])
    return torch.from_numpy((base * scale).astype(np.float32))


def stoxoi_for(step: int, B: int, T: int):
    import upsilon7alpha_fortotis as F
    r = np.random.default_rng(S1.seed_int(f"test:st:{step}"))
    sts, ped = [], []
    for l in range(B):
        d = F.PEDIA[(l + step) % 3]
        t = np.sort(r.uniform(0, T * 0.004, size=6))
        st = F.Stoxoi(t, [(a + 0.05, a + 0.08) for a in t] if d == F.ALLOI else [])
        if d == F.OMILIA:
            st.siopi, st.tautotites = [(0.0, 0.03)], [S1.PHONES[i % 39] for i in range(len(t))]
        sts.append(F.stoxoi_plegmatos(st, 0.0, n_bins=T))
        ped.append(d)
    return sts, ped


def test_s1_nevro():
    lam = lam_for(0, 2, 30)
    g = torch.Generator().manual_seed(1)
    x = S1.nevro(lam, "snn", g)
    assert x.shape == (2, 30, 252)
    n = torch.tensor(S1.N_FIBERS)
    cnt = x.reshape(2, 30, 84, 3) * n
    assert torch.allclose(cnt, cnt.round(), atol=1e-3) and (x >= 0).all() and (x <= 1).all()
    big = lam_for(1, 8, 200)
    xs = S1.nevro(big, "snn", torch.Generator().manual_seed(2)).reshape(8, 200, 84, 3)
    want = (big / n).clamp(0, 1)
    assert abs(float(xs.mean() - want.mean())) / float(want.mean()) < 0.01
    x1 = S1.nevro(lam, "snn", torch.Generator().manual_seed(1))
    assert torch.equal(x, x1)
    assert torch.allclose(S1.nevro(lam, "twin"), torch.log1p(lam).reshape(2, 30, 252))
    assert torch.equal(S1.nevro(lam, "gru"), S1.nevro(lam, "twin"))
    print("S1 ok")


def _old_forward(self, x, dt_ms):
    """The pre-unbind loop of StromaAdLIF.forward (I[:, t]), as reference."""
    B, T, _ = x.shape
    k = FL.DT_REF_MS / dt_ms if self.event_scale else 1.0
    I = self.W(x * k if k != 1 else x)
    if self.bn is not None:
        I = self.bn(I.reshape(B * T, -1)).reshape(B, T, -1)
    al = torch.exp(-dt_ms / self.log_tau_u.exp())
    be = torch.exp(-dt_ms / self.log_tau_w.exp())
    ga, gb = (1 - be) * self.a, (1 - be) * self.b * k
    u = x.new_zeros(B, self.n)
    w = x.new_zeros(B, self.n)
    s = x.new_zeros(B, self.n)
    n_ref = int(round(self.refractory_ms / dt_ms))
    r = x.new_zeros(B, self.n) if n_ref > 1 else None
    out = []
    for t in range(T):
        it = I[:, t]
        if self.V is not None:
            it = it + (self.V(s) * k if k != 1 else self.V(s))
        if r is None:
            u, w, s = FL._cell_step(it, u, w, al, ga, gb, be)
        else:
            u, w, s = FL._cell_step_refr(it, u, w, al, ga, gb, be, r <= 0)
            r = torch.where(s > 0, torch.full_like(r, n_ref - 1), r - 1)
        out.append(s)
    return self.drop(torch.stack(out, 1))


def test_s2_unbind_identical():
    for dt in (4.0, 1.0):
        torch.manual_seed(0)
        l = FL.StromaAdLIF(20, 24, dropout=0.0, gen=torch.Generator().manual_seed(3))
        l2 = copy.deepcopy(l)
        x = torch.rand(3, 50, 20) * 3
        y = l(x, dt)
        y2 = _old_forward(l2, x, dt)
        assert torch.equal(y, y2)
        (y * torch.linspace(0, 1, 24)).sum().backward()
        (y2 * torch.linspace(0, 1, 24)).sum().backward()
        for (n, p), (_, q) in zip(l.named_parameters(), l2.named_parameters()):
            assert torch.equal(p.grad, q.grad), n
    print("S2 ok")


def test_s3_twin():
    l = S1.StromaTwin(10, 12, dropout=0.0, gen=torch.Generator().manual_seed(4))
    x = torch.rand(2, 30, 10)
    y = l(x, 4.0)
    I = l.bn(l.W(x).reshape(60, -1)).reshape(2, 30, -1)
    al = torch.exp(-4.0 / l.log_tau_u.exp())
    be = torch.exp(-4.0 / l.log_tau_w.exp())
    u = torch.zeros(2, 12)
    w = torch.zeros(2, 12)
    s = torch.zeros(2, 12)
    ref = []
    for t in range(30):
        it = I[:, t] + l.V(s)
        u = al * u + (1 - al) * (it - w)
        s = torch.sigmoid(4 * (u - 1.0))
        w = be * w + (1 - be) * l.a * u + (1 - be) * l.b * s
        ref.append(s)
    assert torch.allclose(y, torch.stack(ref, 1), atol=1e-6)
    assert ((y > 0) & (y < 1)).all()
    y.sum().backward()
    assert l.W.weight.grad.abs().sum() > 0 and l.a.grad.abs().sum() > 0
    print("S3 ok")


def test_s4_gru_size():
    H = S1.gru_hidden()
    tgt = S1.snn_layer_params()
    assert S1.gru_params(H) <= tgt < S1.gru_params(H + 1)
    g = torch.nn.GRU(252, H, num_layers=2, batch_first=True)
    assert sum(p.numel() for p in g.parameters()) == S1.gru_params(H)
    m = S1.Montelo("gru", 0)
    assert sum(p.numel() for p in m.cortex_parameters()) <= tgt
    print(f"S4 ok (H = {H}, SNN layers {tgt}, GRU {S1.gru_params(H)})")


def test_s5_pre_loss():
    lam = lam_for(3, 2, 40)
    y = torch.log1p(lam).reshape(2, 40, 252)
    pred = torch.zeros(2, 40, 3 * 252)
    for j, h in enumerate(S1.HORIZONS):
        pred[:, :40 - h, j * 252:(j + 1) * 252] = y[:, h:]
    loss, per = S1.apoleia_pre(pred, lam)
    assert float(loss) == 0.0 and all(float(p) == 0.0 for p in per)
    ep = S1.epimoni(lam)
    for e, h in zip(ep, S1.HORIZONS):
        assert torch.isclose(e, ((y[:, :40 - h] - y[:, h:]) ** 2).mean())
    print("S5 ok")


def test_s6_sup_loss_stop_gradient():
    m = S1.Montelo("snn", 0, widths=(16, 16))
    lam = lam_for(4, 3, 60)
    x = S1.nevro(lam, "snn", torch.Generator().manual_seed(0))
    sts, ped = stoxoi_for(4, 3, 60)
    st = S1.stoxoi_tanystes(sts, ped, 60, "cpu")
    assert len(st["seg_y"]) > 0 and float(st["speech"].sum()) == 1.0
    h, pop = m.sup(x)
    loss, parts = S1.apoleia_sup(m, h, pop, st)
    assert math.isfinite(float(loss.detach())) and all(math.isfinite(float(v)) for v in parts.values())
    # heads only (population output detached): no gradient may reach the cortex
    m.zero_grad()
    h, pop = m.sup(x)
    lh, _ = S1.apoleia_sup(m, h, pop.detach(), st)
    lh.backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0.0 for p in m.cortex_parameters())
    assert m.k_taut[0].weight.grad.abs().sum() > 0 and m.k_siopi.weight.grad.abs().sum() > 0
    print("S6 ok")


def _run(kind, phase, steps, B, T, start=0, sd=None, device="cpu", graph=False, total=6):
    torch.manual_seed(12345)            # global RNG must not matter
    m = S1.Montelo(kind, 1, widths=(16, 16)).to(device)
    tr = S1.Ekpaideftis(m, phase, total, device, graph=graph)
    if sd is not None:
        tr.load_state_dict(sd)
    losses = []
    for s in range(start, start + steps):
        st, pe = stoxoi_for(s, B, T) if phase == S1.SUP else (None, None)
        o = tr.step(lam_for(s, B, T), s, st, pe)
        losses.append(float(o["loss"]))
    return tr, losses


def _params_equal(a, b):
    sa, sb = a.m.state_dict(), b.m.state_dict()
    return all(torch.equal(sa[k], sb[k]) for k in sa)


def test_s7_exact_resume_cpu():
    for kind in ("snn", "twin", "gru"):
        for phase in (S1.PRE, S1.SUP):
            full, lf = _run(kind, phase, 6, 3, 40)
            first, l1 = _run(kind, phase, 3, 3, 40)
            sd = copy.deepcopy(first.state_dict())
            torch.manual_seed(999)
            second, l2 = _run(kind, phase, 3, 3, 40, start=3, sd=sd)
            assert l1 + l2 == lf, (kind, phase, lf, l1 + l2)
            assert _params_equal(full, second), (kind, phase)
            assert second.n_done == 6
    print("S7 ok")


def test_s8_rules():
    r = S1.kanonas_P_S(0.5, 0.5)
    # 0.95 * 14400 / 0.5 = 27360 -> 27000; (20520 - 13500) / 0.5 = 14040 -> 14000
    assert r["ok"] and r["case"] == "1-2" and (r["S"], r["P"], r["W"]) == (27000, 14000, 7000)
    r = S1.kanonas_P_S(0.6, 0.75)        # S* = 18000 < 20000; 20000 * 0.75 + 5000 * 0.6 = 18000 <= 20520
    assert r["ok"] and r["case"] == "3a" and r["S"] == 20000 and r["P"] == 9000      # (20520 - 15000) / 0.6 = 9200
    r = S1.kanonas_P_S(2.0, 0.5)         # S* = 27000, P* = (20520 - 13500) / 2 = 3510 -> 3000 < 5000
    assert r["ok"] and r["case"] == "3b" and r["P"] == 5000 and r["S"] == 21000      # (20520 - 10000) / 0.5 = 21040
    r = S1.kanonas_P_S(1.0, 1.0)         # 25000 s > 20520 s
    assert not r["ok"] and r["case"] == "4"
    g = S1.meridio_gamma(10000, 20000, 0.5, 0.6, 0.25, 0.45)
    assert abs(g["share_run"] - (10000 * 0.25 + 20000 * 0.15) / (10000 * 0.5 + 20000 * 0.6)) < 1e-12
    assert g["triggers"] and not S1.meridio_gamma(1000, 1000, 1.0, 1.0, 0.8, 0.8)["triggers"]
    print("S8 ok")


def test_s9_events():
    c = torch.tensor([[0, 5, 5, 0, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 5]], dtype=torch.float32)
    assert S1.gegonota(c, 4) == [[1, 8, 15]]
    assert S1.gegonota(c, 6) == [[8]]
    print("S9 ok")


def test_s10_gpu():
    if not CUDA:
        print("S10 skipped (no CUDA)")
        return
    dev = "cuda"
    # graph == eager (same seeds); then exact resume with graphs
    for kind in ("snn", "twin"):
        for phase in (S1.PRE, S1.SUP):
            e, le = _run(kind, phase, 3, 4, 40, device=dev, graph=False)
            g, lg = _run(kind, phase, 3, 4, 40, device=dev, graph=True)
            assert np.allclose(le, lg, rtol=1e-4, atol=1e-5), (kind, phase, le, lg)
            full, lf = _run(kind, phase, 6, 4, 40, device=dev, graph=True)
            first, l1 = _run(kind, phase, 3, 4, 40, device=dev, graph=True)
            sd = copy.deepcopy(first.state_dict())
            second, l2 = _run(kind, phase, 3, 4, 40, start=3, sd=sd, device=dev, graph=True)
            assert l1 + l2 == lf and _params_equal(full, second), (kind, phase, lf, l1 + l2)
    # GRU: only the onset population is captured (supervised phase): identical to eager
    e, le = _run("gru", S1.SUP, 3, 4, 40, device=dev, graph=False)
    g, lg = _run("gru", S1.SUP, 3, 4, 40, device=dev, graph=True)
    assert le == lg and _params_equal(e, g), (le, lg)
    # loader + Γ + trainer on synthetic sources (one clip per lane per step); overlap gives the same bins
    import upsilon7alpha_fortotis as F
    piges = {F.OMILIA: [F.PigiSynthetiki("s_om", F.OMILIA, [5.0, 9.3], sr=16000)],
             F.MOUSIKI: [F.PigiSynthetiki("s_mo", F.MOUSIKI, [12.0], sr=44100)],
             F.ALLOI: [F.PigiSynthetiki("s_al", F.ALLOI, [10.0, 10.0], sr=44100)]}
    pr = F.Programma(piges, B=3)
    outs = {}
    for ov in (False, True):
        roi = S1.Roi(pr, "G", dev, n_steps=3, inline=True, overlap=ov)
        m = S1.Montelo("snn", 0, widths=(32, 32)).to(dev)
        tr = S1.Ekpaideftis(m, S1.SUP, 3, dev)
        bins = []
        try:
            for s in range(3):
                lam, pk = roi.get()
                assert tuple(lam.shape) == (3, F.BINS_CLIP, 84, 3) and pk.step == s
                bins.append(lam.clone())
                o = tr.step(lam, s, pk.stoxoi, pk.pedia)
                assert math.isfinite(float(o["loss"]))
        finally:
            roi.close()
        outs[ov] = bins
    assert all(torch.equal(a, b) for a, b in zip(outs[False], outs[True]))
    prp = F.Programma({F.PROASKISI: [F.PigiSynthetiki("A", F.PROASKISI, [40.0])]}, B=2, mode="proaskisi")
    roi = S1.Roi(prp, "G", dev, n_steps=2, inline=True, mitra=__import__("upsilon7alpha_koxleias").ProgrammaMitras(W=2))
    tr = S1.Ekpaideftis(S1.Montelo("gru", 0).to(dev), S1.PRE, 2, dev)
    try:
        for s in range(2):
            lam, pk = roi.get()
            assert math.isfinite(float(tr.step(lam, s)["loss"]))
        assert roi.kg.cutoff_hz is not None
    finally:
        roi.close()
    print("S10 ok")


def _st_manual(B, T, onsets, dom, zones=None):
    """Loader-like grid targets (stoxoi_plegmatos) of lanes with given onsets (s) and domains."""
    import upsilon7alpha_fortotis as F
    sts = []
    for l in range(B):
        st = F.Stoxoi(np.asarray(onsets[l]), (zones or {}).get(l, []))
        if dom[l] == F.OMILIA:
            st.siopi, st.tautotites = [], ["AH"] * len(onsets[l])
        sts.append(F.stoxoi_plegmatos(st, 0.0, n_bins=T))
    return sts


def test_s11_onset_loss():
    import upsilon7alpha_fortotis as F
    T = 200
    c = (np.arange(T) + 0.5) * 0.004
    g = np.exp(-(c - 0.4012) ** 2 / (2 * S1.SIGMA_S ** 2))
    assert abs(g.sum() - S1.Z_GAUSS) < 1e-3, g.sum()
    dom = [F.OMILIA, F.OMILIA, F.MOUSIKI]
    on = [[0.2012, 0.5013], [0.3], [0.010, 0.4]]           # lane 2: one onset inside the first 32 ms
    sts = _st_manual(3, T, on, dom, zones={2: [(0.45, 0.6)]})
    st = S1.stoxoi_tanystes(sts, dom, T, "cpu")
    assert st["N"].tolist() == [2.0, 1.0, 1.0]
    assert float(st["care"][:, :S1.EDGE_START_BINS].sum()) == 0.0
    zb = (c >= 0.45) & (c < 0.6)
    assert float(st["care"][2][torch.from_numpy(zb)].sum()) == 0.0 and float(st["care"][1][torch.from_numpy(zb)].sum()) == zb.sum()
    assert st["dom"].tolist() == [0, 0, 1]
    # p = g: the quantity loss of lanes with isolated onsets inside the care region is ~0
    loss, parts = S1.apoleia_enarxis(st["g"].clone(), st)
    p = st["g"].clamp(1e-4, 1 - 1e-4)
    q = ((p * st["care"]).sum(1) - S1.Z_GAUSS * st["N"]).abs() / (S1.Z_GAUSS * st["N"].clamp_min(1))
    assert float(q[0]) < 5e-3 and float(q[1]) < 5e-3, q          # residual: the 1e-4 clamp over 200 bins
    # equal weight per domain: mean of the two domain means (not of the three lanes)
    bce = (torch.nn.functional.binary_cross_entropy(p, st["g"], reduction="none") * st["care"]).sum(1) / st["care"].sum(1)
    lane = bce + q
    want = 0.5 * (0.5 * (lane[0] + lane[1]) + lane[2])
    assert torch.isclose(loss, want, rtol=1e-5), (loss, want)
    assert abs(float(want) - float(lane.mean())) > 1e-6        # the weighting matters here
    print("S11 ok")


def test_s12_offset_per_delay():
    B, T = 2, 40
    off = torch.zeros(B, T)
    offm = torch.zeros(B, T)
    off[0, 10], offm[0, 10] = 0.3, 1.0
    off[1, 20], offm[1, 20] = 0.7, 1.0
    o = torch.full((B, T, len(S1.DELAYS_BINS)), 0.5)
    for d in S1.DELAYS_BINS:
        o[0, 10 + d, d] = 0.3
        o[1, 20 + d, d] = 0.7
    assert float(S1.apoleia_metatopisis(o, off, offm)) == 0.0
    o2 = o.clone()
    o2[0, 5, 3] = 0.9                       # bin 5 - 3 = 2 has no onset: no effect
    assert float(S1.apoleia_metatopisis(o2, off, offm)) == 0.0
    o2[0, 12, 2] = 0.9                      # bin 12 - 2 = 10 has the onset: counted
    v = float(S1.apoleia_metatopisis(o2, off, offm))
    assert abs(v - (0.6 ** 2 / 2) / len(S1.DELAYS_BINS)) < 1e-6, v
    print("S12 ok")


def test_s13_segments():
    import upsilon7alpha_fortotis as F
    T = 250
    st = F.Stoxoi(np.array([0.1, 0.2]), [])
    st.siopi, st.tautotites = [(0.0, 0.05), (0.3, 0.5)], ["AA", "ZH"]
    g = F.stoxoi_plegmatos(st, 0.0, n_bins=T)
    t = S1.stoxoi_tanystes([g], [F.OMILIA], T, "cpu")
    segs = list(zip(t["seg_a"].tolist(), t["seg_b"].tolist(), [S1.ID_CLASSES[y] for y in t["seg_y"].tolist()]))
    assert segs == [(0, 25, "sil"), (25, 50, "AA"), (50, 75, "ZH"), (75, 250, "sil")], segs
    # music lanes: no segments
    t2 = S1.stoxoi_tanystes([F.stoxoi_plegmatos(F.Stoxoi(np.array([0.1]), []), 0.0, n_bins=T)], [F.MOUSIKI], T, "cpu")
    assert len(t2["seg_y"]) == 0 and float(t2["speech"].sum()) == 0
    print("S13 ok")


def _synolo(name, pedio, n, T=1000, lag=3, peak=20.0, noise=5, seed=0, zones=False):
    """Synthetic tuning set: population counts peak `lag` bins after each onset; offset output d = lag
    carries the true sub-bin offset; integer noise <= `noise` elsewhere."""
    r = np.random.default_rng(seed)
    counts = r.integers(0, noise + 1, size=(n, T)).astype(np.float32)
    off = np.full((n, T, len(S1.DELAYS_BINS)), 0.5, np.float32)
    refs, zz = [], []
    for k in range(n):
        t = np.sort(r.uniform(0.05, 3.9, size=12))
        t = t[np.concatenate([[True], np.diff(t) > 0.045])]             # > refractory + margin apart
        b = (t / 0.004).astype(int)
        counts[k, b + lag] = peak
        off[k, b + lag, lag] = t / 0.004 - b
        refs.append(t)
        zz.append([(t[0] + 0.05, t[0] + 0.06)] if zones else [])
    return S1.SynoloAxio(name, pedio, counts, off, refs, zz, T)


def test_s14_scoring():
    import upsilon7alpha_metrikes as MT
    r = np.random.default_rng(5)
    for _ in range(30):
        ref = np.sort(r.uniform(0, 20, r.integers(0, 80)))
        hit = ref[r.random(len(ref)) < 0.8]
        est = np.sort(np.concatenate([hit + r.normal(0, 0.015, len(hit)), r.uniform(0, 20, r.integers(0, 30))]))
        for w in (0.005, 0.02, 0.05):
            assert S1.tp_greedy(ref, est, w) == len(MT.antistoixisi(ref, est, w)[0])
    S = S1.SynoloAxio("x", "alloi", np.zeros((2, 1000), np.float32), np.zeros((2, 1000, 7), np.float32),
                      [np.array([0.01, 1.0, 1.2, 3.99]), np.array([2.0])], [[(1.05, 1.5)], []], 1000)
    assert np.allclose(S.ref, [1.0, 1.2, S1.GAP_S + 2.0])       # edge window drops 0.01 s and 3.99 s
    est = np.array([1.004, 1.21, 1.3, 2.5, S1.GAP_S + 2.0])
    kept = S1.kratoumena(est, S, 0.05)
    # 1.3: in the zone, no reference within 50 ms -> not scored; 1.21: in the zone but next to the onset
    # at 1.2 (an overlapping event) -> scored; 2.5: outside the zones -> a false positive
    assert np.allclose(kept, [1.004, 1.21, 2.5, S1.GAP_S + 2.0])
    assert S1.vathmos(S, est, 0.05) == (3, 3, 4)
    print("S14 ok")


def test_s15_tuning():
    sets = [_synolo("libri_rythmisi", "omilia", 6, seed=1), _synolo("maestro_validation", "mousiki", 5, seed=2),
            _synolo("idmt_rythmisi", "mousiki", 5, seed=3), _synolo("fsd50k_rythmisi", "alloi", 5, seed=4, zones=True),
            _synolo("dcase_rythmisi", "alloi", 4, seed=5)]
    tune = S1.rythmisi_theta_delta(sets, S1.THETA_SNN)
    # at ±20/±50 ms every δ gives F̄ = 1 here (latency 12 ms): the tie-break by |median error| (Δε1)
    # picks δ = 12 ms; "smaller δ" alone would have kept a 12 ms bias
    assert tune["delta_ms"] == 12.0 and tune["F_bar"] == 1.0 and tune["abs_median_err_ms"] == 0.0, tune
    assert tune["n_tied_F_bar"] > 7
    assert tune["theta"] == 6.0                     # smallest θ above the noise (ties -> smaller θ)
    assert not tune["delta_at_limit"] and tune["omilia_only"]["F_omilia"] == 1.0
    assert tune["per_delta"]["12"]["F_bar"] == 1.0
    rep = S1.ekbasi_rythmisis(sets, "snn")
    s0 = rep["sets"]["maestro_validation"]
    assert s0["offset_head"]["timing"]["median_abs_ms"] < 1e-6
    assert s0["bin_centre"]["timing"]["median_abs_ms"] > 0.1
    assert s0["offset_head"]["windows"]["5"]["f"] == 1.0
    assert rep["stop_point"]["continue"] and rep["quantity_ratio_in_0.5_2"]
    assert set(rep["stoxos_5ms_descriptive"]) == {"L_maestro_validation__judged_idmt_rythmisi",
                                                  "L_idmt_rythmisi__judged_maestro_validation"}
    # a detector at the 24 ms limit is flagged; a dead detector fails the stop point
    late = [_synolo(S.onoma, S.pedio, 3, lag=6, seed=9) for S in sets]
    assert S1.rythmisi_theta_delta(late, S1.THETA_SNN)["delta_at_limit"]
    dead = [_synolo(S.onoma, S.pedio, 3, peak=0.0, noise=0, seed=9) for S in sets]
    r2 = S1.ekbasi_rythmisis(dead, "snn")
    assert not r2["stop_point"]["continue"] and r2["tuning"]["F_bar"] == 0.0
    print("S15 ok")


def test_s16_tuning_guard():
    import upsilon7alpha_fortotis as F
    S1.elegxos_rythmisis(F.PigiSynthetiki("t", F.MOUSIKI, [5.0], rolos="rythmisi"))
    for rolos in ("ekpaideusi", "dokimi"):
        try:
            S1.elegxos_rythmisis(F.PigiSynthetiki("t", F.MOUSIKI, [5.0], rolos=rolos))
        except RuntimeError:
            continue
        raise AssertionError(rolos)
    print("S16 ok")


class _RoiSynth:
    """Synthetic loader: lam_for / stoxoi_for of the phase-local step, in order (as Roi.get)."""

    class _Pk:
        def __init__(self, step, st, pe):
            self.step, self.stoxoi, self.pedia = step, st, pe

    def __init__(self, phase, start, n, B, T, nan_at=None):
        self.phase, self.s, self.n, self.B, self.T, self.nan_at = phase, start, n, B, T, nan_at

    def get(self):
        if self.s >= self.n:
            raise StopIteration
        s = self.s
        self.s += 1
        lam = lam_for(s + (1000 if self.phase == S1.SUP else 0), self.B, self.T)
        if self.nan_at is not None and s == self.nan_at:
            lam[:] = float("nan")
        st, pe = stoxoi_for(s, self.B, self.T) if self.phase == S1.SUP else (None, None)
        return lam, self._Pk(s, st, pe)

    def stats(self):
        return {"sum_workers": 0.0}

    def close(self):
        pass


def _loop(ck, kind="snn", stop_after=None, device="cpu", graph=False, nan_at=None, health=None):
    torch.manual_seed(4321)
    m = S1.Montelo(kind, 2, widths=(16, 16)).to(device)
    phases = [(S1.PRE, 4, None), (S1.SUP, 6, None)]
    rf = lambda ph, mi, a, n: _RoiSynth(ph, a, n, 3, 40, nan_at if ph == S1.SUP else None)
    return m, S1.trexe_ekpaidefsi(m, phases, rf, ck, device, ckpt_every=2, keep_every=4, log_every=2, graph=graph,
                                  stop_after=stop_after, health=health or {"sup_start": 10 ** 9})


def _log_det(ck):
    keys = lambda r: {k: v for k, v in r.items() if k not in ("t_step_s", "rss_gb", "gpu_gb")}
    return [keys(r) for r in S1._log_read(ck / "log.jsonl")]


def _loop_resume_check(tmp, device="cpu", graph=False, kinds=("snn", "twin", "gru")):
    from pathlib import Path
    for kind in kinds:
        a, b = Path(tmp) / f"{kind}_a", Path(tmp) / f"{kind}_b"
        ma, _ = _loop(a, kind, device=device, graph=graph)
        try:
            _loop(b, kind, stop_after=7, device=device, graph=graph)     # PRE 4 + SUP 3: resume from SUP step 2
            raise AssertionError("no interruption")
        except S1._Diakopi:
            pass
        assert len(S1._log_read(b / "log.jsonl")) == 2 + 1          # PRE: 2 records, SUP: 1 (step 2)
        mb, summ = _loop(b, kind, device=device, graph=graph)
        sa, sb = ma.state_dict(), mb.state_dict()
        assert all(torch.equal(sa[k], sb[k]) for k in sa), kind
        assert _log_det(a) == _log_det(b), kind
        assert summ["health_pre"]["checked"] is not None
        assert sorted(p.name for p in b.glob("*.pt")) == ["epivlepomeno.pt", "epivlepomeno_s00004.pt",
                                                          "epivlepomeno_s00006.pt", "proaskisi.pt"]


def test_s17_run_loop():
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        _loop_resume_check(tmp)
        try:                                       # non-finite loss stops the run
            _loop(Path(tmp) / "nan", "twin", nan_at=1)
            raise AssertionError("NaN not caught")
        except S1.ElegxosYgeias:
            pass
    pre = [{"phase": S1.PRE, "step": 100 * (k + 1), "loss": 5.0 - 0.1 * k} for k in range(30)]
    assert S1.elegxos_pre(pre, 3000, 100)["ok"]
    assert not S1.elegxos_pre([dict(r, loss=1.0 + 0.1 * i) for i, r in enumerate(pre)], 3000, 100)["ok"]
    sup = lambda v, n: [{"phase": S1.SUP, "step": 100 * (k + 1), "pop_rate": v} for k in range(n)]
    assert S1.elegxos_sup(sup(0.0, 40), 4000, 100) == {"ok": True, "checked": False}     # before step 5000
    assert not S1.elegxos_sup(sup(1e-4, 60), 6000, 100)["ok"]
    assert not S1.elegxos_sup(sup(0.95, 60), 6000, 100)["ok"]
    assert S1.elegxos_sup(sup(0.1, 60), 6000, 100)["ok"]
    print("S17 ok")


def test_s18_eval_cpu():
    import upsilon7alpha_fortotis as F
    m = S1.Montelo("snn", 0, widths=(16, 16))
    T = 120
    lam = lam_for(7, 3, T)
    sts, ped = stoxoi_for(0, 3, T)                  # lane 0 speech (domain rotation of step 0)
    o = S1.exodoi_axiologisis(m, lam, torch.Generator().manual_seed(0))
    assert o["count"].shape == (3, T) and o["off"].shape == (3, T, 7) and float(o["count"].max()) <= 32
    assert ((o["off"] >= 0) & (o["off"] <= 1)).all()
    cols = {}
    for l, d in enumerate(ped):
        col = cols.setdefault(d, S1.SyllektisSynolou(f"s_{d}", d))
        col.add(m, {k: v[l:l + 1] for k, v in o.items()}, [sts[l]], 1)
    sets = [c.synolo() for c in cols.values()]
    rep = S1.ekbasi_rythmisis(sets, "snn", {d: c.heads() for d, c in cols.items()})
    assert rep["heads"][F.OMILIA]["n_segments"] > 0 and 0 <= rep["heads"][F.OMILIA]["silence_bin_acc"] <= 1
    assert set(rep["sets"]) == {f"s_{d}" for d in ped} and "stop_point" in rep
    __import__("json").dumps(rep, default=float)
    print("S18 ok")


def test_s19_gpu_eval_and_loop():
    if not CUDA:
        print("S19 skipped (no CUDA)")
        return
    import tempfile
    import upsilon7alpha_fortotis as F
    dev = "cuda"
    sets = [("s_om", F.OMILIA, F.PigiSynthetiki("s_om", F.OMILIA, [5.0, 9.3], sr=16000, rolos="rythmisi")),
            ("s_mo", F.MOUSIKI, F.PigiSynthetiki("s_mo", F.MOUSIKI, [12.0], sr=44100, rolos="rythmisi")),
            ("s_al", F.ALLOI, F.PigiSynthetiki("s_al", F.ALLOI, [10.0], sr=44100, rolos="rythmisi"))]
    for _, _, p in sets:
        S1.elegxos_rythmisis(p)
    m = S1.Montelo("snn", 0, widths=(32, 32)).to(dev)
    S_list, heads = S1.axiologisi_rythmisis(m, sets, dev, B=3, workers=0)
    assert [S.n for S in S_list] == [len(S1._clips_of(p, d)) for _, d, p in sets]
    assert all(S.counts.shape[1] == F.BINS_CLIP for S in S_list)
    again, _ = S1.axiologisi_rythmisis(m, sets, dev, B=3, workers=0)
    assert all(np.array_equal(a.counts, b.counts) for a, b in zip(S_list, again))       # deterministic
    rep = S1.ekbasi_rythmisis(S_list, "snn", heads)
    assert "tuning" in rep and rep["heads"]["s_om"]["n_segments"] > 0
    with tempfile.TemporaryDirectory() as tmp:
        _loop_resume_check(tmp, device=dev, graph=True, kinds=("snn", "gru"))
    print("S19 ok")



def test_s20_k_eval_matches_training_cochlea():
    """Κ in evaluation = Κ in training: same gain, reset per clip, same bins as MixaniProfortosis."""
    import upsilon7alpha_fortotis as F
    import upsilon7alpha_koxleias as K
    rng = np.random.default_rng(20)
    B = 3
    audio = (rng.standard_normal((B, F.N_SEG)) * 0.05).astype(np.float32)
    audio[1, : F.N_SEG // 2] = 0.0
    kk = S1._KoxleiesAxiologisis(B, threads=2)
    a = kk.process(audio)
    b = kk.process(audio[::-1].copy())[::-1]          # other order, other lanes: reset per clip
    kk.close()
    g = np.float32(10 ** (F.KERDOS_K_DB / 20))
    eng = K.MixaniProfortosis(lambda lane, step: (audio[lane] * g, True) if step == 0 else None, B,
                              n_steps=1, workers=2)
    d = eng.get()
    eng.close()
    ref = np.stack(d.bins)[:, F.BINS_WARM:]
    assert a.shape == (B, F.BINS_CLIP, 84, 3), a.shape
    assert np.array_equal(a, ref) and np.array_equal(a, b)
    print("S20 ok")


def test_s21_k_eval_loop():
    import upsilon7alpha_fortotis as F
    sets = [("s_om", F.OMILIA, F.PigiSynthetiki("s_om", F.OMILIA, [5.0], sr=16000, rolos="rythmisi")),
            ("s_al", F.ALLOI, F.PigiSynthetiki("s_al", F.ALLOI, [6.0], sr=44100, rolos="rythmisi"))]
    for _, _, p in sets:
        S1.elegxos_rythmisis(p)
    m = S1.Montelo("snn", 0, widths=(32, 32))
    S_list, heads = S1.axiologisi_rythmisis(m, sets, "cpu", B=2, workers=0, koxleias="K", k_threads=2)
    assert [S.n for S in S_list] == [len(S1._clips_of(p, d)) for _, d, p in sets]
    again, _ = S1.axiologisi_rythmisis(m, sets, "cpu", B=2, workers=0, koxleias="K", k_threads=2)
    assert all(np.array_equal(x.counts, y.counts) for x, y in zip(S_list, again))
    print("S21 ok")


def test_s22_transfer_plan_without_speech():
    """Transfer arm (v3 §2.7): a supervised plan over music and other sounds only."""
    import upsilon7alpha_fortotis as F
    piges = {F.MOUSIKI: [F.PigiSynthetiki("m", F.MOUSIKI, [12.0] * 3, sr=44100)],
             F.ALLOI: [F.PigiSynthetiki("a", F.ALLOI, [12.0] * 3, sr=44100)]}
    pr = F.Programma(piges, 4, "epivlepomeno", pedia=(F.ALLOI, F.MOUSIKI))
    assert pr.pedia == (F.MOUSIKI, F.ALLOI)                       # canonical order
    assert {pr.pedio_of(s, l) for s in range(3) for l in range(4)} == {F.MOUSIKI, F.ALLOI}
    ks = {}
    for s in range(6):
        for l in range(4):
            ks.setdefault(pr.pedio_of(s, l), []).append(pr.k_of(s, l))
    assert all(sorted(v) == list(range(len(v))) for v in ks.values())          # each draw once, in order
    for bad in ((F.OMILIA, "x"), ()):
        try:
            F.Programma(piges, 4, "epivlepomeno", pedia=bad)
            raise AssertionError("accepted bad pedia")
        except ValueError:
            pass
    try:
        F.Programma(piges, 4, "epivlepomeno")                    # without pedia: speech required
        raise AssertionError("accepted a plan without speech")
    except ValueError:
        pass
    print("S22 ok")


def test_s23_reuse_pretraining():
    import json
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "src", Path(tmp) / "dst"
        src.mkdir()
        meta = {"kind": "snn", "koxleias": "G", "seed": 1, "B": 32, "P": 10, "P_womb": 0, "womb_mode": "ordered",
                "S": 20, "omilia": "train"}
        (src / "meta.json").write_text(json.dumps(meta))
        torch.save({"n_done": 10, "total": 10, "x": 1}, src / f"{S1.PRE}.pt")
        S1._log_write(src / "log.jsonl", [{"phase": S1.PRE, "step": 5}, {"phase": S1.PRE, "step": 10},
                                         {"phase": S1.SUP, "step": 5}])
        dst.mkdir()
        new = dict(meta, omilia="none")
        S1.antigrafi_proaskisis(src, dst, new)
        assert (dst / f"{S1.PRE}.pt").read_bytes() == (src / f"{S1.PRE}.pt").read_bytes()
        assert [r["phase"] for r in S1._log_read(dst / "log.jsonl")] == [S1.PRE, S1.PRE]
        S1.antigrafi_proaskisis(src, dst, new)                    # idempotent
        for k, v in (("seed", 2), ("koxleias", "K"), ("P", 11)):
            try:
                S1.antigrafi_proaskisis(src, Path(tmp) / f"x_{k}", dict(new, **{k: v}))
                raise AssertionError(f"accepted a different {k}")
            except SystemExit:
                pass
        torch.save({"n_done": 9, "total": 10}, src / f"{S1.PRE}.pt")
        try:
            S1.antigrafi_proaskisis(src, Path(tmp) / "unfinished", new)
            raise AssertionError("accepted an unfinished pretraining")
        except SystemExit:
            pass
    print("S23 ok")


def test_s24_tuning_on_domains():
    m = S1.Montelo("snn", 0, widths=(16, 16))
    T = 120
    lam = lam_for(7, 3, T)
    sts, ped = stoxoi_for(0, 3, T)
    o = S1.exodoi_axiologisis(m, lam, torch.Generator().manual_seed(0))
    cols = {}
    for l, d in enumerate(ped):
        col = cols.setdefault(d, S1.SyllektisSynolou(f"s_{d}", d))
        col.add(m, {k: v[l:l + 1] for k, v in o.items()}, [sts[l]], 1)
    sets = [c.synolo() for c in cols.values()]
    rep = S1.ekbasi_rythmisis(sets, "snn", tune_domains=("mousiki", "alloi"))
    assert set(rep["tuning"]["F_dom"]) <= {"mousiki", "alloi"} and rep["tuning"]["tune_domains"] == ["mousiki", "alloi"]
    assert set(rep["sets"]) == {f"s_{d}" for d in ped}            # every set still reported
    if "omilia" in ped:                                           # transfer: speech descriptive, no stop point
        assert "stop_point" not in rep and rep["quantity_ratio_in_0.5_2"] is None
        assert rep["F_omilia_descriptive"] == rep["sets"]["s_omilia"]["offset_head"]["windows"]["20"]["f"]
    print("S24 ok")

if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
