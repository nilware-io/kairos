# SPDX-License-Identifier: MIT
"""Υ6Κ checks: every backend's 'next' model equals its unchanged base at step 0;
the Pythia data hold the same words as the Υ4Σ data."""

import sys

import torch

import stage0
import stage_y6k as y


def x1(backend, device):
    tok = y.tokenizer(y.BACKENDS[backend]["family"])
    model, pa = y.build(backend)
    model = model.to(device).eval()
    base = y.base_model(backend).to(device).eval()
    ids = torch.tensor([stage0.prefix(tok) + tok(" Once upon a time, there was a little dog.")["input_ids"]], device=device)
    mask = torch.ones_like(ids)
    x = torch.cumsum(torch.rand(ids.shape, device=device, dtype=torch.float64), 1)
    with torch.no_grad():
        a = model.lm_logits(model.hidden(ids, mask, x)).float()
        b = base(input_ids=ids, attention_mask=mask).logits.float()
    err = float((a - b).abs().max())
    assert err < 2e-3, (backend, err)
    print(f"X1 ok {backend}: step-0 next == base (max |Δlogit| {err:.1e})")


def w1():
    for c in ("nopunct", "punct"):
        a = y.load("neo", f"valid_{c}_meta")
        b = y.load("pythia", f"valid_{c}_meta")
        assert a["words"] == b["words"]
        wa = torch.unique(a["wid"][a["content"]])
        wb = torch.unique(b["wid"][b["content"]])
        assert torch.equal(wa, wb), c
    print("W1 ok: Pythia data have the same scored words as Υ4Σ")


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for bk in (sys.argv[1:] or list(y.BACKENDS)):
        if bk == "w1":
            w1()
        else:
            x1(bk, dev)
    print("Υ6Κ tests ok")
