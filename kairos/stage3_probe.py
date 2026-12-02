# SPDX-License-Identifier: MIT
"""Stage 3, exploratory (not pre-registered): per-unit surprisal of every arm
and seed on the validation set, with the word, the real and shuffled silence
before it, for the leak checks of runs/<date>/stage3/NOTE.md.

Writes ~/.cache/kairos/stage1b/s3_probe.pt (a dict of tensors and lists).
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import random

import torch
import torch.nn.functional as F

import stage0
import stage1
import stage1b
import stage3
import timing


@torch.no_grad()
def unit_nats(model, d, pa, pre, device):
    """nats[u] for every unit u of d (NaN for units that are not scored)."""
    model.eval()
    out = torch.full((int(d["u_off"][-1]),), float("nan"), dtype=torch.float64)
    n_seg = len(d["u_off"]) - 1
    for bidx in stage1.token_batches(d, list(range(n_seg)), stage1.EVAL_BUDGET):
        b = stage1.make_batch(d, bidx, pa, pre, device)
        h = model.hidden(b["ids"], b["mask"], b["x"])
        logits = model.lm_logits(h).float()
        lp = F.cross_entropy(logits[:, :-1].transpose(1, 2), b["ids"][:, 1:], reduction="none")
        tm = b["tgt_mask"][:, :-1].bool()
        for r, i in enumerate(bidx):
            a = int(d["u_off"][i])
            pos = tm[r].nonzero()[:, 0]            # input position p predicts sequence position p+1
            units = a + (pos + 1 - len(pre)).cpu()
            out[units] = lp[r, pos].double().cpu()
    return out


def main():
    device = "cuda"
    tok = stage1.tokenizer()
    pre = stage0.prefix(tok)
    segs, _ = stage1b.load_split(stage1b.VALID_SETS, tok)
    rng = random.Random(f"{timing.DATA_SEED}:shuffle:valid")
    segs_s = [stage1b.shuffle_gaps(s, rng) for s in segs]
    dv, dvs = stage1b.load("valid"), stage1b.load("valid_shuffled")
    keep = stage1.CONTEXT - 2
    # per-unit word info
    word, prev_word, k_in_word, w_idx, seg_of = [], [], [], [], []
    gap_real, gap_shuf, cls_real, cls_shuf, dur_prev = [], [], [], [], []
    for si, (seg, sseg) in enumerate(zip(segs, segs_s)):
        text = " ".join(w[0] for w in seg)
        enc = tok(text, return_offsets_mapping=True)
        own = timing.unit_owners(text, enc["offset_mapping"], timing.word_spans(text))[:keep]
        last = -1
        k = 0
        for o in own:
            k = k + 1 if o == last else 0
            last = o
            word.append(seg[o][0])
            prev_word.append(seg[o - 1][0] if o > 0 else "")
            k_in_word.append(k)
            w_idx.append(o)
            seg_of.append(si)
            gap_real.append(seg[o - 1][3] if o > 0 else float("nan"))
            gap_shuf.append(sseg[o - 1][3] if o > 0 else float("nan"))
            cls_real.append(seg[o - 1][4] if o > 0 else -1)
            cls_shuf.append(sseg[o - 1][4] if o > 0 else -1)
            dur_prev.append(seg[o - 1][2] - seg[o - 1][1] if o > 0 else float("nan"))
    assert len(word) == int(dv["u_off"][-1]), (len(word), int(dv["u_off"][-1]))
    res = {"word": word, "prev_word": prev_word, "k": torch.tensor(k_in_word), "w_idx": torch.tensor(w_idx),
           "seg": torch.tensor(seg_of), "gap_real": torch.tensor(gap_real, dtype=torch.float64),
           "gap_shuf": torch.tensor(gap_shuf, dtype=torch.float64), "cls_real": torch.tensor(cls_real),
           "cls_shuf": torch.tensor(cls_shuf), "dur_prev": torch.tensor(dur_prev, dtype=torch.float64),
           "ids": dv["ids"].clone(), "tau_real": dv["tau"].clone(), "tau_shuf": dvs["tau"].clone(), "nats": {}}
    for arm in stage3.ARMS:
        for s in (0, 1, 2):
            model, pa = stage3.build(arm)
            model.load_state_dict(torch.load(stage1b.CACHE / f"ckpt_s3_{arm}_seed{s}.pt", map_location="cpu"))
            model = model.to(device)
            evals = [("real", dv)] + ([("own", dvs)] if arm == "next_shuffled" else [])
            for name, d in evals:
                n = unit_nats(model, d, pa, pre, device)
                res["nats"][f"{arm}:{s}:{name}"] = n
                print(arm, s, name, float(n[~n.isnan()].mean()), flush=True)
            del model
            torch.cuda.empty_cache()
    torch.save(res, stage1b.CACHE / "s3_probe.pt")
    print("saved", stage1b.CACHE / "s3_probe.pt")


if __name__ == "__main__":
    main()
