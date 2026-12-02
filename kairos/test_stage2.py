# SPDX-License-Identifier: MIT
"""Run: python test_stage2.py   (GPU; needs the Stage 1b data cache)"""

import torch

import stage0
import stage1
import stage1b
import stage2

dev = "cuda"
tok = stage1.tokenizer()
pre = stage0.prefix(tok)
dv, dvs = stage1b.load("valid"), stage1b.load("valid_shuffled")

# shuffled validation: same text and units, different times
for k in ("ids", "u_off", "h_off", "hpos"):
    assert torch.equal(dv[k], dvs[k]), k
assert not torch.equal(dv["tau"], dvs["tau"])
assert not torch.equal(dv["hdelta"], dvs["hdelta"])
# durations kept: the sum of intervals of a segment is preserved only if silences are permuted;
# check the multiset of intervals differs but the total per segment equals
i0, i1 = int(dv["h_off"][0]), int(dv["h_off"][1])
assert abs(float(dv["hdelta"][i0:i1].sum() - dvs["hdelta"][i0:i1].sum())) < 1e-6
print("shuffled validation ok")

# D1: dual at step 0 is the index model, exactly
torch.manual_seed(0)
mi = stage1.Model(stage1.base_model(), "index").to(dev).eval()
md = stage2.Dual(stage1.base_model()).to(dev).eval()
assert torch.equal(mi.pos.proj.weight, md.pos.proj.weight)
assert md.tpos.proj.weight.abs().max() == 0
idx = [0, 3, 7, 11]
bi = stage1.make_batch(dv, idx, "index", pre, dev)
bt = stage1.make_batch(dv, idx, "time", pre, dev)
with torch.no_grad():
    hi = mi.hidden(bi["ids"], bi["mask"], bi["x"])
    hd = md.hidden(bt["ids"], bt["mask"], bt["x"])
m = bi["mask"].bool()
diff = float((hi[m] - hd[m]).abs().max())
assert diff == 0.0, diff
for k in ("ids", "mask", "tgt_mask", "uflag", "hb", "hp", "hd"):
    assert torch.equal(bi[k], bt[k]), k
print("D1 ok: dual == index at step 0")

# D2: causality of the time clock: moving later onsets leaves earlier outputs unchanged
with torch.no_grad():
    md.tpos.proj.weight.normal_(0, 0.05)
    md.head.weight.normal_(0, 0.05)
    a, b = int(dv["u_off"][5]), int(dv["u_off"][6])
    ids = torch.tensor([pre + dv["ids"][a:b].tolist()], device=dev)
    tau = dv["tau"][a:b].clone()
    n = b - a
    for cut in (10, n // 2, n - 20):
        tau2 = tau.clone()
        tau2[cut:] += 1.0
        outs = []
        for t in (tau, tau2):
            x = torch.tensor([[0.0, 1.0] + (2 + stage1.C_T * t).tolist()], dtype=torch.float64, device=dev)
            h = md.hidden(ids, torch.ones_like(ids), x)
            outs.append(torch.cat([md.lm_logits(h), md.head(h)], -1)[0])
        c = cut + 2
        before = float((outs[0][:c] - outs[1][:c]).abs().max())
        after = float((outs[0][c:] - outs[1][c:]).abs().max())
        assert before < 1e-4, (cut, before)
        assert after > 1e-3, (cut, after)
print("D2 ok: no look-ahead in the time clock")

# D3: parameter count = index + one projection
n_i = sum(p.numel() for p in mi.parameters())
n_d = sum(p.numel() for p in md.parameters())
assert n_d - n_i == (2 * stage1.N_FREQ + 1) * 128, (n_i, n_d)
print(f"D3 ok: parameters index {n_i}, dual {n_d}")

# O1: oracle adapters start at the frozen model
ad = stage2.Adapter(128, 50257, 8).to(dev)
h = torch.randn(5, 128, device=dev)
W = mi.base.lm_head.weight
k = torch.tensor([0, 1, 2, 7, 3], device=dev)
with torch.no_grad():
    assert torch.allclose(ad(h, W, k), h @ W.T)
print("O1 ok")
print("stage 2 tests ok")
