# SPDX-License-Identifier: MIT
"""Run: python test_stage3.py   (GPU; needs the Stage 1b data cache)"""

import torch

import stage0
import stage1
import stage1b
import stage3

dev = "cuda"
tok = stage1.tokenizer()
pre = stage0.prefix(tok)
dv = stage1b.load("valid")

# X1: every arm is the index model at step 0
mi = stage1.Model(stage1.base_model(), "index").to(dev).eval()
mn = stage3.Next(stage1.base_model()).to(dev).eval()
idx = [0, 3, 7, 11]
bi = stage1.make_batch(dv, idx, "index", pre, dev)
bt = stage1.make_batch(dv, idx, "time", pre, dev)
with torch.no_grad():
    hi = mi.hidden(bi["ids"], bi["mask"], bi["x"])
    hn = mn.hidden(bt["ids"], bt["mask"], bt["x"])
m = bi["mask"].bool()
assert float((hi[m] - hn[m]).abs().max()) == 0.0
print("X1 ok: next == index at step 0")

# X2: position i sees the time of unit i+1 but not its identity, and nothing later
with torch.no_grad():
    mn.tpos.proj.weight.normal_(0, 0.05)
    mn.gpos.proj.weight.normal_(0, 0.05)
    a, b = int(dv["u_off"][5]), int(dv["u_off"][6])
    ids = torch.tensor([pre + dv["ids"][a:b].tolist()], device=dev)
    tau = dv["tau"][a:b].clone()
    n = b - a

    def run(ids_, tau_):
        x = torch.tensor([[0.0, 1.0] + (2 + stage1.C_T * tau_).tolist()], dtype=torch.float64, device=dev)
        return mn.lm_logits(mn.hidden(ids_, torch.ones_like(ids_), x))[0]
    base = run(ids, tau)
    for cut in (10, n // 2, n - 20):
        c = cut + 2                       # sequence position of unit `cut`
        # identity of unit `cut` does not reach positions < c
        ids2 = ids.clone()
        ids2[0, c] = (ids2[0, c] + 1) % 50257
        o = run(ids2, tau)
        assert float((o[:c] - base[:c]).abs().max()) < 1e-4, ("id leak", cut)
        # time of unit `cut` reaches position c-1 (the gap) and not earlier
        tau2 = tau.clone()
        tau2[cut:] += 1.0
        o = run(ids, tau2)
        assert float((o[:c - 1] - base[:c - 1]).abs().max()) < 1e-4, ("time look-ahead", cut)
        assert float((o[c - 1] - base[c - 1]).abs().max()) > 1e-3, ("gap not seen", cut)
print("X2 ok: the gap to the next unit is seen, its identity and later times are not")
n_i = sum(p.numel() for p in mi.parameters())
n_n = sum(p.numel() for p in mn.parameters())
assert n_n - n_i == 2 * (2 * stage1.N_FREQ + 1) * 128
print(f"X3 ok: parameters index {n_i}, next {n_n}")
print("stage 3 tests ok")
