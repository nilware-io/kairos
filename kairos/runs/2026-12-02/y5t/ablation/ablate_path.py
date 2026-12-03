# SPDX-License-Identifier: MIT
"""Υ5Τ exploratory ablation (not pre-registered): which path carries the τ effect?
'norot' keeps γ = Δτ injection but removes the q/k rotation; 'gamma0' keeps the rotation
but injects γ = 0; 'gamma_mean' injects each layer's mean γ (over real tokens of the same
sequences, from a first pass), a neutral replacement that keeps the bias PE(γ) would give on average. Validation nats on the first N valid sequences, CPU; differences from normal."""
import sys, json, torch
sys.path.insert(0, __file__.rsplit("/runs/", 1)[0])
import stage0, stage1, stage_y5t as y
torch.set_num_threads(8)
tok = stage1.tokenizer(); pre = stage0.prefix(tok); dv = stage1.load("valid")
N = int(sys.argv[1]); out = {}
for r in sys.argv[2:]:
    arm, s = r.split(":")[0], int(r.split(":")[1])
    m = y.build(arm, s); m.load_state_dict(torch.load(y.CACHE/"runs"/f"ckpt_{arm}_seed{s}.pt", map_location="cpu")); m.eval()
    nats = lambda: y.valid_nats(m, dv, pre, "cpu", n=N)[0]
    with torch.no_grad():
        res = {"normal": nats()}
        attn = m._attn
        m._attn = lambda blk, x, tau: attn(blk, x, None); res["norot"] = nats(); m._attn = attn
        inj = [t.inject for t in m.time]
        for t, f in zip(m.time, inj):
            t.inject = (lambda f: lambda h, d, g: f(h, d, torch.zeros_like(g)))(f)
        res["gamma0"] = nats()
        acc = [[0.0, 0] for _ in m.time]
        for i, (t, f) in enumerate(zip(m.time, inj)):
            def rec(h, d, g, f=f, i=i):
                acc[i][0] += float(g.double().sum()); acc[i][1] += g.numel()
                return f(h, d, g)
            t.inject = rec
        nats()
        mu = [a / n for a, n in acc]
        for t, f, c in zip(m.time, inj, mu):
            t.inject = (lambda f, c: lambda h, d, g: f(h, d, torch.full_like(g, c)))(f, c)
        res["gamma_mean"] = nats()
        for t, f in zip(m.time, inj): t.inject = f
    res = {k: (v if k == "normal" else v - res["normal"]) for k, v in res.items()}
    out[r] = res; print(r, json.dumps({k: round(v, 5) for k, v in res.items()}), flush=True)
json.dump(out, open(__file__.rsplit("/", 1)[0] + f"/abl_path_{N}.json", "w"), indent=1)
