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


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
