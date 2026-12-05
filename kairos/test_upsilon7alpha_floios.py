# SPDX-License-Identifier: MIT
"""Υ7Α cortex cell tests (CPU). Run: python test_upsilon7alpha_floios.py

F1 Nyquist rule examples (§2.3; (β) = ±2% of one step, also on the 1 ms grid); F2 resonance period formula against a
simulated free response; F3 initial periods pass the rule on the 4 ms and
1 ms grids; F4 ms time constants: sub-threshold response on a 4 ms and a
1 ms grid agree; F5 LI readout matmul == loop; F6 boxcar surrogate;
F7 the layer equations step by step against a plain reference;
F8 SHD validation split is stratified, disjoint and deterministic (needs the
SHD file; skipped if absent); F9 grid transfer: the layer and readout on 1 and
2 ms grids against a plain reference with event scaling and the refractory
time, a single input event gives the same charge (integral of u) on the 4 ms
and 1 ms grids, no inter-spike interval below REFRACTORY_MS, and
set_transfer(False, 0) switches both off.
"""

import math

import numpy as np
import torch

import upsilon7alpha_floios as FL


def test_f1_rule():
    cases = {7.0: "a", 20.0: "b", 50.0: "b", 18.0: "a", 45.0: "a", 30.0: "b", 100.0: "b", 100.07: "b", 8.0: "a", 2.0: "c", 1.0: "c", 5.0: "c",
             67.5: None, 61.5: None, 13.5: None, 101.5: None, 67.03: None, float("inf"): None,
             # (β) also on the 1 ms grid (Στεφ 15:12): whole ms +-0.02 ms are multiples of the 1 ms step
             67.0: "b", 61.0: "b", 13.0: "b", 101.0: "b", 67.01: "b"}
    for p, want in cases.items():
        got = FL.nyquist_forbidden(p)
        assert (got is None and want is None) or (got is not None and got[0] == want), (p, got, want)
    print("F1 ok")


def test_f2_period():
    for tu, tw, a, dt in ((10.0, 30.0, 1.0, 1.0), (20.0, 40.0, 0.9, 4.0), (15.0, 35.0, 0.8, 1.0)):
        per = float(FL.resonance_periods_ms(tu, tw, a, dt))
        assert math.isfinite(per)
        al, be = math.exp(-dt / tu), math.exp(-dt / tw)
        u, w, us = 1.0, 0.0, []
        for _ in range(int(20 * per / dt)):
            u = al * u + (1 - al) * (0 - w)
            w = be * w + (1 - be) * a * u
            us.append(u)
        us = np.array(us)
        z = np.flatnonzero(np.diff(np.sign(us)) != 0)          # zero crossings, half periods
        # interpolate crossing positions
        pos = z + us[z] / (us[z] - us[z + 1])
        sim = 2 * np.mean(np.diff(pos)) * dt
        assert abs(sim - per) / per < 0.01, (sim, per)
    assert not np.isfinite(FL.resonance_periods_ms(20.0, 300.0, 0.0, 4.0))
    print("F2 ok")


def test_f3_init():
    m = FL.Floios(258, 4, (256, 256), seed=3)
    for l in m.layers:
        p = l.neuron_params()
        for dt in (4.0, 1.0):
            per = FL.resonance_periods_ms(p["tau_u_ms"], p["tau_w_ms"], p["a"], dt)
            assert all(FL.nyquist_forbidden(x) is None for x in per)
    print("F3 ok, resampled", [l.n_resampled for l in m.layers])


def test_f4_dt():
    torch.manual_seed(0)
    lay = FL.StromaAdLIF(3, 16, recurrent=False, dropout=0.0, batchnorm=False)
    with torch.no_grad():
        lay.W.weight.fill_(0.2)
        lay.W.bias.zero_()
        lay.a.abs_()  # a >= 0 keeps the steady state I/(1+a) below threshold
    # sub-threshold: drive at 0.5 (theta = 1), record u through a hook-free copy
    def run(dt):
        T = int(400 / dt)
        x = torch.ones(1, T, 3) * 0.5 / 0.6  # I = 0.5
        al = torch.exp(-dt / lay.log_tau_u.exp())
        be = torch.exp(-dt / lay.log_tau_w.exp())
        u = torch.zeros(16); w = torch.zeros(16); us = []
        I = lay.W(x)[0]
        for t in range(T):
            u, w, s = FL._cell_step(I[t], u, w, al, (1 - be) * lay.a, (1 - be) * lay.b, be)
            assert s.sum() == 0
            us.append(u)
        return torch.stack(us).detach().numpy()
    u4, u1 = run(4.0), run(1.0)
    d = np.abs(u4 - u1[3::4]).max()
    assert d < 0.06, d       # first-order discretisation, same continuous system
    print(f"F4 ok: max |u_4ms - u_1ms| = {d:.4f} (input 0.5, theta 1)")


def test_f5_li():
    I = torch.randn(3, 50, 5)
    al = 0.8
    u, out = torch.zeros(3, 5), []
    for t in range(50):
        u = al * u + (1 - al) * I[:, t]
        out.append(u)
    assert torch.allclose(FL.li_filter(I, al), torch.stack(out, 1), atol=1e-5)
    print("F5 ok")


def test_f6_surrogate():
    v = torch.tensor([-1.0, -0.4, 0.0, 0.3, 0.6], requires_grad=True)
    s = FL.spike(v)
    s.sum().backward()
    assert s.tolist() == [0, 0, 0, 1, 1]
    assert v.grad.tolist() == [0, 1, 1, 1, 0]
    print("F6 ok")


def test_f7_equations():
    torch.manual_seed(1)
    lay = FL.StromaAdLIF(4, 6, recurrent=True, dropout=0.0, batchnorm=False)
    x = torch.rand(2, 30, 4) * 20
    out = lay(x, 4.0).detach()
    al = torch.exp(-4.0 / lay.log_tau_u.exp()); be = torch.exp(-4.0 / lay.log_tau_w.exp())
    u = torch.zeros(2, 6); w = torch.zeros(2, 6); s = torch.zeros(2, 6)
    for t in range(30):
        I = lay.W(x[:, t]) + lay.V(s)
        u = al * u + (1 - al) * (I - w)
        s = (u > 1.0).float()
        u = u - s
        w = be * w + (1 - be) * (lay.a * u + lay.b * s)
        assert torch.equal(s, out[:, t]), t
    assert out.sum() > 0
    print("F7 ok")


def test_f8_split():
    try:
        import upsilon7alpha_shd as S
        if not (S.SHD_DIR / "shd_train.h5").exists():
            raise FileNotFoundError
    except (ImportError, FileNotFoundError):
        print("F8 skipped (no SHD)")
        return
    _, lab, spk, _ = S.load("train", 4.0, check=False)
    tr, va = S.val_split(lab, spk)
    tr2, va2 = S.val_split(lab, spk)
    assert np.array_equal(va, va2) and len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == len(lab)
    frac = len(va) / len(lab)
    assert 0.09 < frac < 0.11
    print(f"F8 ok: train {len(tr)}, validation {len(va)}")


def test_f9_transfer():
    torch.manual_seed(2)
    # (a) forward == plain reference, with k = 4/dt and the refractory counter
    for dt in (1.0, 2.0):
        lay = FL.StromaAdLIF(4, 6, recurrent=True, dropout=0.0, batchnorm=False)
        x = (torch.rand(2, 120, 4) < 0.3).float() * 3
        out = lay(x, dt).detach()
        k = FL.DT_REF_MS / dt
        n_ref = round(FL.REFRACTORY_MS / dt)
        al = torch.exp(-dt / lay.log_tau_u.exp()); be = torch.exp(-dt / lay.log_tau_w.exp())
        u = torch.zeros(2, 6); w = torch.zeros(2, 6); s = torch.zeros(2, 6)
        last = torch.full((2, 6), -10 ** 6)
        for t in range(120):
            I = lay.W(k * x[:, t]) + k * lay.V(s)
            u = al * u + (1 - al) * (I - w)
            s = ((u > 1.0) & (t - last >= n_ref)).float()
            last = torch.where(s > 0, torch.full_like(last, t), last)
            u = u - s
            w = be * w + (1 - be) * (lay.a * u + k * lay.b * s)
            assert torch.equal(s, out[:, t]), (dt, t)
        assert out.sum() > 0
        # no inter-spike interval shorter than the refractory time
        for b in range(2):
            for n in range(6):
                ts = torch.nonzero(out[b, :, n]).flatten()
                assert len(ts) < 2 or torch.diff(ts).min() * dt >= FL.REFRACTORY_MS - 1e-9, (dt, ts)
    # (b) one input event: same charge on the 4 ms and 1 ms grids
    lay = FL.StromaAdLIF(1, 8, recurrent=False, dropout=0.0, batchnorm=False)
    with torch.no_grad():
        lay.W.weight.fill_(0.3); lay.W.bias.zero_(); lay.a.zero_(); lay.b.zero_()
    rec = []
    orig = FL._cell_step
    FL._cell_step = lambda *a: (lambda r: (rec.append(r[0].detach()), r)[1])(orig(*a))
    try:
        def charge(dt, scale):
            lay.event_scale, lay.refractory_ms = scale, 0.0
            rec.clear()
            T = int(400 / dt)
            x = torch.zeros(1, T, 1); x[0, 0, 0] = 1.0
            assert lay(x, dt).sum() == 0
            return (torch.stack(rec).sum(0) * dt).flatten()
        q4, q1 = charge(4.0, True), charge(1.0, True)
        assert torch.allclose(q4, q1, rtol=1e-3) and torch.allclose(q4, torch.full_like(q4, 0.3 * 4.0), rtol=1e-3), (q4, q1)
        q1_off = charge(1.0, False)
        assert torch.allclose(q1_off * 4, q4, rtol=1e-3)
    finally:
        FL._cell_step = orig
    # readout: same charge per event; set_transfer switches everything off
    m = FL.Floios(3, 2, (5,), dropout=0.0)
    for dt in (4.0, 1.0):
        sp = torch.zeros(1, int(400 / dt), 5); sp[0, 0] = 1.0
        y = m.readout(sp, dt) - m.readout(torch.zeros_like(sp), dt)
        if dt == 4.0:
            y4 = y.sum(1) * dt
        else:
            assert torch.allclose(y.sum(1) * dt, y4, rtol=1e-3, atol=1e-6)
    m.set_transfer(event_scale=False, refractory_ms=0.0)
    assert not m.readout.event_scale and all(not l.event_scale and l.refractory_ms == 0 for l in m.layers)
    m.set_transfer()
    assert m.readout.event_scale and all(l.refractory_ms == FL.REFRACTORY_MS for l in m.layers)
    print(f"F9 ok: charge per event 4 ms {q4.mean():.4f}, 1 ms {q1.mean():.4f}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all cortex tests passed")
