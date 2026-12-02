# SPDX-License-Identifier: MIT
"""Υ5Τ generator checks (CPU, standard library). Run: python test_chrono_stories.py"""

import itertools
import re
import time
from functools import lru_cache

import chrono_stories as cs


@lru_cache(maxsize=None)
def data(split, n, seed, lexicon="train"):
    return cs.generate(split, n, seed, lexicon)


def test_sets():
    return data("test", 4000, 0) + data("test", 4000, 0, "heldout")


# ------------------------------------------------ 1. brute-force partial order

def parse(story):
    """Constraints (anchor, k, kind, value) read from the text: each cue
    string is looked up in the marker table; F-tense clauses without a cue
    follow the last simple-past clause."""
    text, evs = story["text"], story["events"]
    out, main = [], 0
    for k in range(1, len(evs)):
        cue = evs[k]["spans"]["cue"]
        if cue is None:
            assert story["family"] == "F-tense"
            out.append((main, k, "order", 1))
            main = k
            continue
        word = text[cue[0]:cue[1]].lower().replace("once he was", "once she was")
        _, kind, val = cs.MARKERS[word]
        if kind == "sub":
            sub_first = cue[0] < evs[k - 1]["spans"]["clause"][0]
            after = val == "after"
            out.append((k - 1, k, "order", 1 if after == sub_first else -1))
        elif kind == "pp":
            assert text[evs[k]["spans"]["clause"][0]:].split()[1] == "had"
            out.append((k - 1, k, "order", -1))
            continue
        else:
            out.append((k - 1, k, kind, val))
        main = k
    return out


def holds(con, pos, day):
    p, c, kind, val = con
    s = (pos[c] > pos[p]) - (pos[c] < pos[p])
    d = day[c] - day[p]
    if kind == "order":
        return s == val
    if kind == "day":
        return d == val
    if kind == "same":
        return d == 0 and s == val
    if kind == "range":
        return val[0] <= d <= val[1]
    raise ValueError(kind)


def brute(story):
    """Enumerate every world: a time order of the events plus day gaps 0..4
    between time-consecutive events (a world with a larger gap satisfies the
    same constraints after the gap is cut to 4, since no marker spans more
    than 3 days). Return the pairs and consecutive gaps fixed in all worlds."""
    n = len(story["events"])
    cons = parse(story)
    signs, gaps, worlds = {}, {}, 0
    for sigma in itertools.permutations(range(n)):
        pos = [0] * n
        for t, e in enumerate(sigma):
            pos[e] = t
        for g in itertools.product(range(5), repeat=n - 1):
            day = [0] * n
            acc = 0
            for t in range(1, n):
                acc += g[t - 1]
                day[sigma[t]] = acc
            if not all(holds(c, pos, day) for c in cons):
                continue
            worlds += 1
            for i in range(n):
                for j in range(i + 1, n):
                    signs.setdefault((i, j), set()).add(1 if pos[j] > pos[i] else -1)
            for k in range(1, n):
                gaps.setdefault(k, set()).add(day[k] - day[k - 1])
    assert worlds > 0, story["id"]
    pairs = [[i, j, next(iter(s))] for (i, j), s in sorted(signs.items()) if len(s) == 1]
    gg = [[k - 1, k, next(iter(s))] for k, s in sorted(gaps.items()) if len(s) == 1]
    return pairs, gg


def test_bruteforce():
    sample = (data("test", 4000, 0)[:400] + data("test", 4000, 0, "heldout")[:200]
              + [s for s in data("train", 20000, 0)[:300] if len(s["events"]) < 5][:150]
              + [s for s in data("train", 20000, 0) if len(s["events"]) == 5][:40])
    sample += cs.matched(cs.EVENT_SPLIT["test"][:4], seed=3)
    for s in sample:
        pairs, gaps = brute(s)
        assert pairs == s["gold_pairs"], (s["id"], pairs, s["gold_pairs"], s["text"])
        assert gaps == s["gold_gaps"], (s["id"], gaps, s["gold_gaps"], s["text"])
        rank = [sum(1 for i, j, g in pairs if (j == k and g > 0) or (i == k and g < 0))
                for k in range(len(s["events"]))]
        assert rank == [e["chrono_rank"] for e in s["events"]], s["id"]
    print(f"1 ok: brute-force partial order and gaps == gold on {len(sample)} stories")


# ------------------------------------------------ 2. displacement balance

def test_displacement():
    for lex in ("train", "heldout"):
        pool = [s for s in data("test", 4000, 0, lex) if s["family"] in cs.PRIMARY]
        assert len(pool) >= 2000
        m = sum(cs.kendall(s) for s in pool) / len(pool)
        assert abs(m) < 0.02, (lex, m)
        perms = {tuple(e["true_rank"] for e in s["events"]) for s in pool}
        assert (0, 1, 2, 3) not in perms and (3, 2, 1, 0) not in perms
        print(f"2 ok: test/{lex} primary pool n={len(pool)}, mean Kendall(position, gold) = {m:+.4f}")
    summary = cs.checker(data("test", 4000, 0))
    assert summary["kendall:test:train"][1] >= 2000


# ------------------------------------------------ 3. Q/A balance

def qa_balance(stories):
    yes, match, eq = [], [], []
    for s in stories:
        for q in s["qa"]:
            if q["kind"] == "yesno":
                yes.append(q["answer"] == 0)
                match.append(q["match"])
            elif q["kind"] in ("first", "last") and s["family"] in cs.DISCORDANT:
                eq.append(q["eq"])
    return [sum(v) / len(v) for v in (yes, match, eq)]


def test_qa_balance():
    for name, st in (("test/train", data("test", 4000, 0)), ("test/heldout", data("test", 4000, 0, "heldout")),
                     ("train", data("train", 20000, 0))):
        fr = qa_balance(st)
        assert all(abs(f - 0.5) <= 0.01 for f in fr), (name, fr)
        prim = qa_balance([s for s in st if s["family"] in cs.PRIMARY])
        assert all(abs(f - 0.5) <= 0.01 for f in prim), (name, prim)
        # Yes/No answers are not predictable from question order within discordant stories
        cell = {}
        for s in st:
            if s["family"] in cs.DISCORDANT:
                q = s["qa"][0]
                cell.setdefault(q["match"], []).append(q["answer"] == 0)
        within = {m: sum(v) / len(v) for m, v in cell.items()}
        assert all(abs(f - 0.5) <= 0.02 for f in within.values()), within
        print(f"3 ok: {name}: yes {fr[0]:.4f}, order-matches {fr[1]:.4f}, "
              f"first/last == narrated extreme (discordant) {fr[2]:.4f}")
    for s in data("test", 4000, 0)[:200]:
        assert "Question" not in s["text"]
        kinds = [q["kind"] for q in s["qa"]]
        assert kinds[0] == "yesno" and kinds[1] in ("first", "last") and kinds[2] == "duration"
        assert len(s["qa"][1]["candidates"]) == 4 and len(s["qa"][2]["candidates"]) == 5
    for s in data("train", 20000, 0)[:200]:
        assert s["text"].count("\nQuestion: ") == 2 and s["text"].endswith(".")
        assert "How long" not in s["text"]


# ------------------------------------------------ 4. spans

def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def test_spans():
    n = 0
    for s in test_sets() + data("train", 20000, 0)[:4000]:
        t = s["text"]
        lex_d = cs.DUR_PHRASES[cs.LEXICONS[s["lexicon"]][1]]
        for e in s["events"]:
            sp = e["spans"]
            verb = e["participle"] if e["past_perfect"] else e["verb_past"]
            assert t[slice(*sp["object"])] == e["object"]
            assert t[slice(*sp["content"])] == verb + " " + e["object"]
            assert t[slice(*sp["duration"])] == lex_d[cs.DUR_CATS.index(e["dur_cat"])]
            clause = t[slice(*sp["clause"])]
            assert clause.split()[0] in (s["name"], s["pronoun"], s["pronoun"].capitalize())
            assert clause.endswith(e["object"] + " " + t[slice(*sp["duration"])])
            if sp["cue"]:
                assert cs.marker_key(t[slice(*sp["cue"])]) in cs.MARKERS
            blocked = [x["spans"][k] for x in s["events"] for k in ("cue", "duration") if x["spans"][k]]
            blocked += [x["spans"]["object"] for x in s["events"] if x is not e]
            if s["decoy"]:
                blocked.append(s["decoy"]["span"])
            assert not any(overlap(sp["object"], b) for b in blocked), s["id"]
            n += 1
    print(f"4 ok: all spans of {n} events slice the text; objects never overlap cues/durations")


# ------------------------------------------------ 5. disjoint splits

def test_splits():
    ev = cs.EVENT_SPLIT
    assert not (set(ev["train"]) & set(ev["dev"]) or set(ev["train"]) & set(ev["test"])
                or set(ev["dev"]) & set(ev["test"]))
    assert sorted(ev["train"] + ev["dev"] + ev["test"]) == list(range(len(cs.EVENTS)))
    nm = {k: {x for x, _ in v} for k, v in cs.NAME_SPLIT.items()}
    assert not (nm["train"] & nm["dev"] or nm["train"] & nm["test"] or nm["dev"] & nm["test"])
    assert len({e[3] for e in cs.EVENTS}) == len(cs.EVENTS), "object strings must be unique"
    for e in cs.EVENTS:
        assert not set(re.findall(r"\w+", e[3].lower())) & cs.BANNED, e
    train_c = {k for k, v in cs.MARKERS.items() if v[0] == "train"}
    held_c = {k for k, v in cs.MARKERS.items() if v[0] == "heldout"}
    assert not train_c & held_c and not set(cs.DUR_PHRASES["train"]) & set(cs.DUR_PHRASES["heldout"])
    for split, lex in (("train", "heldout"), ("dev", "heldout"), ("train", "heldout-dur")):
        try:
            cs.generate(split, 1, 0, lex)
        except ValueError:
            pass
        else:
            raise AssertionError("held-out lexicon allowed outside test")
    for s in data("train", 20000, 0):
        assert s["name"] in nm["train"] and all(e["id"] in ev["train"] for e in s["events"])
        low = s["text"].lower()
        assert not any(h in low for h in ("the previous day", "a little while before",
                                          "the following morning", "a few days earlier",
                                          "was done", "for a second", "for ten minutes",
                                          "for two hours", "the whole morning", "sunrise"))
    for s in test_sets():
        assert s["name"] in nm["test"] and all(e["id"] in ev["test"] for e in s["events"])
    print("5 ok: event, name, object and lexicon splits are disjoint; held-out lexicon is test-only")


# ------------------------------------------------ 6. contamination

def test_contamination():
    t0 = time.time()
    bad = cs.test_only_tokens()
    assert len(bad) > 20, bad
    trains = [s["text"] for seed in range(5) for s in data("train", 20000, seed)]
    hits = cs.contamination_check(test_sets(), trains)
    assert hits == 0, hits
    # the check does fire on a leak
    assert cs.contamination_check(test_sets()[:5], [s["text"] for s in test_sets()[:5]]) > 0
    print(f"6 ok: 0 13-gram hits with a test-only token ({len(bad)} tokens) between test (2x4000) "
          f"and train seeds 0-4 ({len(trains)} stories), {time.time() - t0:.0f}s")


# ------------------------------------------------ 7. determinism

def test_determinism():
    a = cs.digest(cs.generate("test", 300, 7))
    assert a == cs.digest(cs.generate("test", 300, 7))
    assert a != cs.digest(cs.generate("test", 300, 8))
    assert cs.digest(cs.generate("test", 300, 7, "heldout")) == cs.digest(cs.generate("test", 300, 7, "heldout"))
    assert cs.digest(data("train", 20000, 0)) == cs.digest(cs.generate("train", 20000, 0))
    ids = cs.EVENT_SPLIT["test"][5:9]
    assert cs.digest(cs.matched(ids, seed=1)) == cs.digest(cs.matched(ids, seed=1))
    print(f"7 ok: identical output hash for identical arguments ({a[:12]})")


# ------------------------------------------------ 8. decoys, matched

def test_decoys():
    cues = {"recap_pp": " had ", "poss_had": " had ", "spatial": "in front of", "first": "first"}
    n = 0
    for s in test_sets() + data("train", 20000, 0):
        if s["family"] != "D":
            continue
        k = len(s["events"])
        assert s["gold_pairs"] == [[i, j, 1] for i in range(k) for j in range(i + 1, k)], s["id"]
        assert [e["chrono_rank"] for e in s["events"]] == list(range(k))
        dec = s["text"][slice(*s["decoy"]["span"])]
        assert cues[s["decoy"]["type"]] in " " + dec, dec
        n += 1
    print(f"8 ok: {n} decoy stories have linear gold")


def test_matched():
    ids = cs.EVENT_SPLIT["test"][:4]
    for lex in ("train", "heldout"):
        group = cs.matched(ids, seed=2, lexicon=lex)
        cs.checker(group)
        assert [s["family"] for s in group] == list(cs.FAMILIES)
        for s in group:
            by_rank = sorted(s["events"], key=lambda e: e["true_rank"])
            assert [e["id"] for e in by_rank] == ids
            assert [e["object"] for e in by_rank] == [cs.EVENTS[i][3] for i in ids]
            assert [e["dur_cat"] for e in by_rank] == [e["dur_cat"] for e in
                                                        sorted(group[0]["events"], key=lambda e: e["true_rank"])]
            assert s["name"] == group[0]["name"]
    print("8b ok: matched() narrates one event set in all six families with identical objects")


# ------------------------------------------------ 9. durations vs position

def ranks(v):
    order = sorted(range(len(v)), key=v.__getitem__)
    r, i = [0.0] * len(v), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return cov / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5


def test_durations():
    for lex in ("train", "heldout"):
        ev = [e for s in data("test", 4000, 0, lex) for e in s["events"]]
        r = spearman([e["narr_index"] for e in ev], [cs.DUR_CATS.index(e["dur_cat"]) for e in ev])
        assert abs(r) < 0.05, (lex, r)
        print(f"9 ok: test/{lex}: Spearman(duration, narration position) = {r:+.4f}")


def test_checker():
    for st in (data("test", 4000, 0), data("test", 4000, 0, "heldout"), data("train", 20000, 0),
               cs.generate("dev", 1500, 0)):
        cs.checker(st)
    bad = [dict(s) for s in data("test", 4000, 0)[:3]]
    bad[1]["gold_pairs"] = [[i, j, -g] for i, j, g in bad[1]["gold_pairs"]]
    try:
        cs.checker(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("checker missed a flipped gold")
    print("10 ok: checker passes test/heldout/train/dev and catches a flipped gold")


def show_samples():
    print("\n--- samples ---")
    st = data("test", 4000, 0)
    for fam in cs.FAMILIES:
        s = next(x for x in st if x["family"] == fam)
        print(f"[{fam}] {s['story_text']}")
        print(f"    chrono_rank={[e['chrono_rank'] for e in s['events']]} gaps={s['gold_gaps']}")
    s = next(x for x in data("test", 4000, 0, "heldout") if x["family"] == "F-adv")
    print(f"[F-adv, held-out] {s['story_text']}")
    s = next(x for x in data("train", 20000, 0) if x["family"] == "F-sub")
    print(f"[train F-sub with Q/A] {s['text']}")


if __name__ == "__main__":
    t0 = time.time()
    test_splits()
    test_bruteforce()
    test_displacement()
    test_qa_balance()
    test_spans()
    test_determinism()
    test_decoys()
    test_matched()
    test_durations()
    test_checker()
    test_contamination()
    show_samples()
    print(f"\nchrono_stories tests ok ({time.time() - t0:.0f}s)")
