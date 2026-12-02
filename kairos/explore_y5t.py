# SPDX-License-Identifier: MIT
"""Υ5Τ exploratory measure (not a pre-registered test): prediction quality only
where story time matters.

E1  Yes/No answer: surprisal of the correct answer token, and the margin
    log p(correct) - log p(wrong), on the test primary pool and on the clean
    held-out subset; plus the same under the clause shuffle of tau.
E2  Token nats inside the chronology stories (story text of the prompt), split
    by region: connective (cue) tokens, duration-phrase tokens, everything else.

One forward pass per story on its Yes/No prompt gives both E1 and E2.

Usage:
  explore_y5t.py run --date D --arm A1 --seed 0
  explore_y5t.py summary --date D
  explore_y5t.py selftest
"""

import argparse
import json
import statistics

import torch
import torch.nn.functional as F

import stage0
import stage1
import stage_y5t as y

PRIMARY = {"F-adv", "F-sub", "F-chain"}


def regions(enc_offsets, story, shift):
    """Token index -> 'cue' | 'duration' | 'other', for tokens inside the story text."""
    n = len(story["story_text"])
    cue, dur = set(), set()
    for ev in story["events"]:
        if ev["spans"].get("cue"):
            cue.update(y.span_tokens(enc_offsets, ev["spans"]["cue"], shift))
        dur.update(y.span_tokens(enc_offsets, ev["spans"]["duration"], shift))
    out = {}
    for i, (a, b) in enumerate(enc_offsets):
        if b <= n and b > a:
            j = i + shift
            out[j] = "cue" if j in cue else "duration" if j in dur else "other"
    return out


@torch.no_grad()
def measure(model, stories, tok, pre, device, shuffle):
    model.eval()
    yes, no = tok(" Yes")["input_ids"], tok(" No")["input_ids"]
    assert len(yes) == 1 and len(no) == 1
    cand_ids = [yes[0], no[0]]
    e1 = {"surprisal": [], "margin": [], "correct": []}
    e1s = {"surprisal": [], "margin": [], "correct": []}
    e2 = {"cue": [0.0, 0], "duration": [0.0, 0], "other": [0.0, 0]}
    for s in stories:
        q = [x for x in s["qa"] if x["kind"] == "yesno"][0]
        assert q["prompt"].startswith(s["story_text"]) and q["candidates"] == [" Yes", " No"]
        enc = tok(q["prompt"], return_offsets_mapping=True)
        ids = torch.tensor([pre + enc["input_ids"]], device=device)
        mask = torch.ones_like(ids)
        for hooked in ([False, True] if shuffle else [False]):
            model.tau_hook = y.clause_shuffle_hook(s, tok, pre, device) if hooked else None
            lp = F.log_softmax(model.lm_logits(model.hidden(ids, mask)).float(), -1)[0]
            last = lp[-1, cand_ids]
            c, w = last[q["answer"]], last[1 - q["answer"]]
            tgt = e1s if hooked else e1
            tgt["surprisal"].append(-float(c))
            tgt["margin"].append(float(c - w))
            tgt["correct"].append(float(c > w))
            if not hooked:
                for j, r in regions(enc["offset_mapping"], s, len(pre)).items():
                    e2[r][0] += -float(lp[j - 1, ids[0, j]])
                    e2[r][1] += 1
        model.tau_hook = None
    mean = lambda d: {k: statistics.fmean(v) for k, v in d.items()} if d["surprisal"] else None
    return {"E1": mean(e1), "E1_shuffled": mean(e1s),
            "E2": {k: (v[0] / v[1] if v[1] else float("nan")) for k, v in e2.items()},
            "E2_counts": {k: v[1] for k, v in e2.items()}, "n": len(stories)}


def cmd_run(a):
    device = "cuda"
    tok = stage1.tokenizer()
    pre = stage0.prefix(tok)
    model = y.build(a.arm, a.seed).to(device)
    model.load_state_dict(torch.load(y.CACHE / "runs" / f"ckpt_{a.arm}_seed{a.seed}.pt", map_location=device))
    test = [s for s in y.read_jsonl(y.CACHE / "test_train.jsonl") if s["family"] in PRIMARY]
    held = [s for s in y.read_jsonl(y.CACHE / "test_heldout.jsonl") if s["family"] in PRIMARY and y.clean_heldout(s)]
    sh = a.arm != "A0"
    res = {"arm": a.arm, "seed": a.seed, "exploratory": True,
           "test": measure(model, test, tok, pre, device, sh),
           "heldout_clean": measure(model, held, tok, pre, device, sh)}
    out = y.out_dir(a.date, "explore")
    (out / f"explore_{a.arm}_seed{a.seed}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k]["E1"] for k in ("test", "heldout_clean")}))


def cmd_summary(a):
    ex = y.out_dir(a.date, "explore")
    R = {(arm, s): json.loads((ex / f"explore_{arm}_seed{s}.json").read_text())
         for arm in y.ARMS for s in y.SEEDS[arm]}

    def col(arm, path):
        out = []
        for s in y.SEEDS[arm]:
            v = R[(arm, s)]
            for p in path:
                v = v[p]
            out.append(v)
        return out
    S = {"note": "exploratory, not a pre-registered test; house rule reported for description only",
         "means": {}, "A1_vs_A2": {}, "A1_vs_A0": {}}
    # (path, higher is better?)
    metrics = {}
    for pool in ("test", "heldout_clean"):
        metrics[f"{pool}:E1_surprisal"] = ([pool, "E1", "surprisal"], False)
        metrics[f"{pool}:E1_margin"] = ([pool, "E1", "margin"], True)
        metrics[f"{pool}:E1_acc"] = ([pool, "E1", "correct"], True)
        for r in ("cue", "duration", "other"):
            metrics[f"{pool}:E2_{r}"] = ([pool, "E2", r], False)
    for name, (path, hib) in metrics.items():
        S["means"][name] = {arm: statistics.fmean(col(arm, path)) for arm in y.ARMS}
        a1, a2, a0 = col("A1", path), col("A2", path), col("A0", path)
        S["A1_vs_A2"][name] = y.house(a1, a2) if hib else y.house(a2, a1)
        S["A1_vs_A0"][name] = y.unpaired(a1, a0) if hib else y.unpaired(a0, a1)
    for pool in ("test", "heldout_clean"):
        S["means"][f"{pool}:shuffle_cost_margin"] = {
            arm: statistics.fmean([x - z for x, z in zip(col(arm, [pool, "E1", "margin"]), col(arm, [pool, "E1_shuffled", "margin"]))])
            for arm in ("A1", "A2", "A4")}
    (ex / "explore_summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, m in S["means"].items():
        print(f"{name:32}", " ".join(f"{arm} {v:+.4f}" for arm, v in m.items()))


def cmd_selftest(a):
    import chrono_stories as cs
    tok = stage1.tokenizer()
    pre = stage0.prefix(tok)
    st = [s for s in cs.generate("test", 80, 0) if s["family"] in PRIMARY][:20]
    for s in st:
        q = [x for x in s["qa"] if x["kind"] == "yesno"][0]
        enc = tok(q["prompt"], return_offsets_mapping=True)
        reg = regions(enc["offset_mapping"], s, len(pre))
        full = pre + enc["input_ids"]
        cues = [ev["spans"]["cue"] for ev in s["events"] if ev["spans"].get("cue")]
        got = tok.decode([full[j] for j in sorted(reg) if reg[j] == "cue"]).replace(" ", "").lower()
        want = "".join(s["story_text"][x:z] for x, z in cues).replace(" ", "").lower()
        assert got == want, (got, want)
        assert max(reg) < len(pre) + len(tok(s["story_text"])["input_ids"]) + 1
    m = y.build("A1", 0).eval()
    r = measure(m, st[:4], tok, pre, "cpu", True)
    assert r["E1"]["surprisal"] == r["E1_shuffled"]["surprisal"]  # tau is 0 at step 0: shuffle changes nothing
    print("selftest ok:", json.dumps(r["E2_counts"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["run", "summary", "selftest"])
    p.add_argument("--date")
    p.add_argument("--arm", choices=y.ARMS)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    {"run": cmd_run, "summary": cmd_summary, "selftest": cmd_selftest}[a.command](a)


if __name__ == "__main__":
    main()
