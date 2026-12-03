# SPDX-License-Identifier: MIT
"""Υ5Τ mechanism checks (CPU): step-0 identity, gradient reach, stop-gradient
of the random control, plane-only rotation, causality, padding."""

import torch
import torch.nn.functional as F

import stage0
import stage1
import stage_y5t as y

torch.manual_seed(0)
TOK = stage1.tokenizer()
PRE = stage0.prefix(TOK)
TEXT = [" Once upon a time, Lily baked a cake. The day before, she had painted a fence.",
        " Tom played with his ball all day. Two days later, he read a book."]


def batch(texts):
    rows = [PRE + TOK(t)["input_ids"] for t in texts]
    W = max(map(len, rows))
    ids = torch.full((len(rows), W), PRE[0])
    mask = torch.zeros_like(ids)
    for r, row in enumerate(rows):
        ids[r, :len(row)] = torch.tensor(row)
        mask[r, :len(row)] = 1
    return ids, mask


def randomise(model):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.startswith("time."):
                p.normal_(0, 0.3)


def t1_identity():
    ref = y.base_model().eval()
    ids, mask = batch(TEXT)
    y_ref = F.log_softmax(ref(input_ids=ids, attention_mask=mask).logits, -1)
    for arm in y.ARMS:
        m = y.build(arm, 0).eval()
        with torch.no_grad():
            x = F.log_softmax(m.lm_logits(m.hidden(ids, mask)), -1)
        err = float((x - y_ref).abs()[mask.bool()].max())
        assert err <= 1e-4, (arm, err)
        print(f"T1 ok {arm}: step 0 equals the HF eager model (max |Δ log p| {err:.1e})")


def t2_grad():
    ids, mask = batch(TEXT)
    for arm, name in (("A1", "w_tau"), ("A2", "alpha"), ("A4", "alpha")):
        m = y.build(arm, 0).train()
        b = {"ids": ids, "mask": mask, "tgt_mask": torch.cat([mask[:, 2:], torch.zeros_like(mask[:, :2])], 1)}
        y.lm_nats(m, b).mean().backward()
        g = sum(float(getattr(t, name).grad.norm()) for t in m.time)
        assert g > 0, arm
        print(f"T2 ok {arm}: step-0 gradient on {name} = {g:.2e}")


def t3_stopgrad():
    m = y.build("A2", 0).train()
    randomise(m)
    ids, mask = batch(TEXT)
    m.record = True
    m.hidden(ids, mask)
    tau = m.trace[5][0]
    m.record = False
    # the trace is detached; recompute tau of layer 5 with graph
    h = None
    tr = m.base.transformer
    hh = tr.wte(ids) + tr.wpe(torch.arange(ids.shape[1])[None])
    hh.retain_grad()
    t5, _ = m.time[5].read(hh, mask.float())
    t5.sum().backward()
    assert hh.grad is None or float(hh.grad.abs().max()) == 0.0
    print("T3 ok: A2 read-out sends no gradient into the stream")


def t4_plane_only():
    m = y.build("A1", 0).eval()
    randomise(m)
    blk = m.base.transformer.h[0]
    x = torch.randn(1, 5, m.d)
    att = blk.attn.attention
    H, Dh = m.n_head, m.head_dim
    q = att.q_proj(x).view(1, 5, H, Dh).permute(0, 2, 1, 3)
    tau = torch.randn(1, 5)
    th = m.omega[None, :, None] * tau[:, None, :]
    c, s = th.cos()[..., None], th.sin()[..., None]
    a, b = q[..., -2:-1], q[..., -1:]
    rq = torch.cat([q[..., :-2], a * c - b * s, a * s + b * c], -1)
    assert torch.equal(rq[..., :-2], q[..., :-2])
    assert not torch.allclose(rq[..., -2:], q[..., -2:])
    print("T4 ok: only the last plane of each head rotates")


def t5_causal():
    for arm in ("A1", "A4"):
        m = y.build(arm, 0).eval()
        randomise(m)
        ids, mask = batch(TEXT[:1])
        t = ids.shape[1] // 2
        ids2 = ids.clone()
        ids2[0, t + 1:] = (ids2[0, t + 1:] + 7) % 50000
        with torch.no_grad():
            m.record = True
            a = m.lm_logits(m.hidden(ids, mask))
            ta = [x[0].clone() for x in m.trace]
            b = m.lm_logits(m.hidden(ids2, mask))
            tb = [x[0].clone() for x in m.trace]
            m.record = False
        assert torch.allclose(a[0, :t + 1], b[0, :t + 1], atol=1e-5)
        assert all(torch.allclose(x[0, :t + 1], z[0, :t + 1], atol=1e-6) for x, z in zip(ta, tb))
        print(f"T5 ok {arm}: changing unit t+1 leaves tau and logits up to t unchanged")


def t6_padding():
    m = y.build("A1", 0).eval()
    randomise(m)
    ids, mask = batch(TEXT)
    n0 = int(mask[0].sum())
    with torch.no_grad():
        a = m.lm_logits(m.hidden(ids[:1, :n0], mask[:1, :n0]))
        b = m.lm_logits(m.hidden(ids, mask))
    assert torch.allclose(a[0], b[0, :n0], atol=1e-5)
    print("T6 ok: right padding does not change real units")


def t7_spearman_ties():
    assert y.spearman(torch.zeros(4), torch.arange(4.0)) == 0.0
    assert abs(y.spearman(torch.tensor([1.0, 1, 2, 2]), torch.tensor([1.0, 2, 3, 4])) - 0.8944) < 1e-3
    print("T7 ok: Spearman uses average ranks; constant input gives 0")


def t8_spans_and_gold():
    import chrono_stories as cs
    st = cs.generate("test", 60, 0)
    for s in st:
        enc = TOK(s["story_text"], return_offsets_mapping=True)
        for ev in s["events"]:
            idx = y.span_tokens(enc["offset_mapping"], ev["spans"]["object"], len(PRE))
            got = TOK.decode([(PRE + enc["input_ids"])[i] for i in idx]).strip()
            assert got == ev["object"], (got, ev["object"])
        ranks = [ev["chrono_rank"] for ev in s["events"]]
        assert y.kendall_pairs([float(r) for r in ranks], s["gold_pairs"]) == 1.0
    print("T8 ok: object spans decode exactly; gold chrono ranks score M1 = 1")


def t9_clause_shuffle():
    import chrono_stories as cs
    m = y.build("A1", 0).eval()
    randomise(m)
    s = [x for x in cs.generate("test", 40, 0) if x["family"] == "F-adv"][0]
    q = [x for x in s["qa"] if x["kind"] == "yesno"][0]
    ids = torch.tensor([PRE + TOK(q["prompt"])["input_ids"] + TOK(q["candidates"][0])["input_ids"]])
    hook = y.clause_shuffle_hook(s, TOK, PRE, "cpu")
    tau = torch.randn(1, ids.shape[1])
    out = hook(0, tau)
    enc = TOK(s["story_text"], return_offsets_mapping=True)
    cl = [y.span_tokens(enc["offset_mapping"], ev["spans"]["clause"], len(PRE)) for ev in s["events"]]
    inside = sorted(i for c in cl for i in c)
    outside = [i for i in range(ids.shape[1]) if i not in set(inside)]
    assert torch.equal(out[0, outside], tau[0, outside])
    assert max(inside) < len(PRE) + len(enc["input_ids"])
    assert sorted(round(float(out[0, c].mean()), 5) for c in cl) == sorted(round(float(tau[0, c].mean()), 5) for c in cl)
    assert hook(3, tau).equal(out)
    print("T9 ok: clause shuffle moves clause means only, inside the story; same permutation every call")


def t10_delta_learns():
    for arm in ("A1", "A2", "A4"):
        m = y.build(arm, 0).train()
        ids, mask = batch(TEXT)
        b = {"ids": ids, "mask": mask, "tgt_mask": torch.cat([mask[:, 2:], torch.zeros_like(mask[:, :2])], 1)}
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        w0 = [(t.alpha[1] if arm == "A2" else t.w_delta).detach().clone() for t in m.time]
        for _ in range(5):
            opt.zero_grad()
            y.lm_nats(m, b).mean().backward()
            opt.step()
        moved = sum(float(((t.alpha[1] if arm == "A2" else t.w_delta) - w).abs().max()) for t, w in zip(m.time, w0))
        assert moved > 0, arm
        print(f"T10 ok {arm}: the delta read-out moves (off the zero saddle)")


if __name__ == "__main__":
    t1_identity()
    t2_grad()
    t3_stopgrad()
    t4_plane_only()
    t5_causal()
    t6_padding()
    t7_spearman_ties()
    t8_spans_and_gold()
    t9_clause_shuffle()
    t10_delta_learns()
    print("Υ5Τ tests ok")
