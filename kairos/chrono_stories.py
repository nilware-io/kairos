# SPDX-License-Identifier: MIT
"""Υ5Τ synthetic chronology stories (design y5t-2026-12-02.md §3 + ADDENDUM).

Deterministic, CPU only, standard library only. Each story narrates n events
(train 3-5, dev/test 4) of one protagonist. Every event has a start DAY, a
DURATION category and a known place in the chronology. The generator stores
the gold partial order (only text-determinable pairs), the gold day gaps
between consecutive narrated clauses (only where the text fixes them), char
spans for pooling, and Q/A.

Day model (the gold semantics)
------------------------------
A world gives each event a day d (an integer) and a time order inside the day.
Time order is lexicographic in (day, place in the day). Latent days come from
gaps in {0, 1, 2, 3} between chronologically consecutive events. Gap 0 (two
events on one day) is allowed only if the later of the two is not long
(`morning`/`day`): a long event is always the first event of its day. So day
slots are distinct except where a same-day reading is possible; the text only
asserts a same day through the "same" markers below.

Each narrated clause k > 0 is related to an ANCHOR clause that was narrated
earlier. The anchor is clause k-1, except in F-tense (below). Marker table
(MARKERS), with C = clause k and P = its anchor:

  kind   meaning                                         phrases
  order  C after P (+1) / before P (-1); day gap free    then, after that (+1); before that (-1)
  day k  d_C - d_P = k exactly (k != 0)                  the day before (-1), the next day (+1),
                                                         two/three days before (-2/-3), two/three days later (+2/+3)
                                                         held-out: the previous day (-1), the following morning (+1)
  same   d_C = d_P, C before (-1) / after (+1) P         earlier that day (-1), later (+1)
                                                         held-out: a little while before (-1), once she/he was done (+1)
  range  d_C - d_P in [-3, -2] (C before P)              held-out: a few days earlier

  "the following morning" fixes only the day (+1); the gold ignores that C
  starts in the morning. "once she was done" is used only when C directly
  follows P in the chronology, but the gold uses only "same day, after".
  "a few days earlier" is a range, so its gap is never stored as exact.
  "later" means "later that day": it mirrors "earlier that day", so that the
  train lexicon has the same exact options in both directions (an asymmetry
  here biases the gold Kendall of partial stories). The generator uses "a
  little while before" only for chronologically adjacent events, which
  mirrors "once she was done".
  "first" (L, D) opens a story and relates nothing.

Families
--------
  L        "First, A. Then/After that/Later, B. ..." (held-out lexicon: "The
           following morning," / "Once she was done,"; no "First"). Narration
           order = chronology. "Later" fixes a same-day gap; other gaps
           are not determinable.
  F-adv    every clause k > 0 opens with a marker relating it to clause k-1:
           exact day adverbials (p = 0.75 when one fits; 1.0 after 8 failed
           tries) or the order-only markers. The gold can be partial.
  F-chain  as F-adv, but exact markers only (day, same). The gold must be
           total, and at least one pair must be determinable only by adding
           the signed day offsets (the order-only reading of the same markers
           leaves it open): the global rank needs >= 2 composed markers.
  F-sub    1-2 subordinate sentences plus adverbial links. At the start of a
           story: "After P, C." (C after P) / "Before P, C." (C before P).
           At the end: "P before C." (C after P) / "P after C." (C before P).
           A subordinate relation is order-only. A sentence with a subordinate
           clause never has both an incoming and an outgoing adverbial link,
           so every link joins consecutive narrated clauses.
  F-tense  plain simple-past clauses with no connective. One displaced clause
           in past perfect ("she had ...") is before the clause narrated just
           before it (order -1, anchor k-1). A simple-past clause is after the
           most recent simple-past clause (order +1; its anchor skips the
           past-perfect clause). Secondary.
  D        L plus one decoy sentence with no event in it (types: recap past
           perfect, possessive "had", spatial "in front of", non-temporal
           "first"). The gold is linear.

Gold
----
gold_pairs: (i, j, sign) for narration indices i < j, sign = +1 if event j is
after event i, -1 if before. Only pairs whose order holds in every world that
satisfies the text are listed. The order is computed by a difference-bound
closure on days (Floyd-Warshall) plus the transitive closure of the strict
order. gold_gaps: (k-1, k, d_k - d_{k-1}) where the day difference is fixed
by the text. chrono_rank = the number of events determinably before the event.
Ties therefore occur only between undeterminable pairs. true_rank is the
latent total order the generator used; it agrees with every gold pair.

Durations: categories moment < minutes < hour < morning < day. The gold
minutes are 0.5, 10, 60, 240 and 720; log_dur = ln(minutes). These are
category-level values: the held-out phrase "for two hours" is still category
`hour`, 60 min. Durations are drawn i.i.d. per event, before the narration.
If the lexicon cannot express the chosen chronology with those durations (a
long event must start its day), the durations are redrawn and the permutation
is kept (`durs_redrawn` counts this). With the train lexicon this is rare
(about 0.3% of test stories, 2% of train stories). With the held-out lexicon
it is common (about 18% of test stories, mostly F-chain), because its only
forward markers are "the following morning" (+1) and "once she was done" (0).

Displacement balance and Q/A balance
------------------------------------
Each story gets flags from a per-family schedule that is exactly balanced:
Yes/No answer x question-order-matches-narration (x, in discordant families,
whether the first/last answer equals the first/last-narrated clause). In the
primary pool the permutation is drawn uniformly from E (pi[0] = 0 or
pi[-1] = n-1, minus identity) when that clause must be equal, and from R(E)
(E with the narration reversed) when it must not. R(E) and E are disjoint,
and R negates Kendall, so the pool is closed under reversal and
E[Kendall] = 0. For n = 4 the 4 permutations whose first and last clauses
are both interior ranks (in neither E nor R(E)) are never used: uniform
S4 \\ {id, rev} can reach at most 9/22 "equal" answers, below the required
50%. E is further restricted, per family and lexicon, to the permutations
whose "equal" question can be realised and whose reversal can be realised
with the mirrored unequal question (_perm_sets). For n = 4 the sizes of E are
F-adv 9 / F-sub 5 / F-chain 9 (train lexicon) and 7 / 3 / 5 (held-out). An
unequal story asks "first" only if rank 0 is narrated last, and "last" only
if rank n-1 is narrated first: this mirrors the equal case, so the accepted
stories stay closed under reversal. F-sub with 3 events cannot give an equal
answer, so such train stories use 4 events.

Q/A text: "\nQuestion: Did NAME X before she Y? Answer: Yes." and
"\nQuestion: What did NAME do first? Answer: NAME baked a cake." follow the
story in train text only. Each qa item has a prompt (story_text + the question,
ending in "Answer:"), its candidates (continuations without the final period)
and the index of the correct one. Dev/test also get a duration question
("How long did NAME X? Answer:"), whose candidates are the five duration
phrases of the story's lexicon.
"""

import hashlib
import itertools
import json
import math
import random
import re
from functools import lru_cache

SPLITS = ("train", "dev", "test")
FAMILIES = ("L", "F-adv", "F-sub", "F-chain", "F-tense", "D")
PRIMARY = ("F-adv", "F-sub", "F-chain")
DISCORDANT = PRIMARY + ("F-tense",)
TRAIN_MIX = {"L": 6, "F-adv": 4, "F-sub": 4, "F-chain": 4, "F-tense": 3, "D": 3}   # L 25%
EVAL_MIX = {"L": 6, "F-adv": 8, "F-sub": 8, "F-chain": 8, "F-tense": 5, "D": 5}    # L 15%, primary 60%
P_EXACT = 0.75

DUR_CATS = ("moment", "minutes", "hour", "morning", "day")
DUR_MIN = (0.5, 10.0, 60.0, 240.0, 720.0)
LONG = 3                                   # categories >= LONG start their day
DUR_PHRASES = {
    "train": ("for a moment", "for a few minutes", "for an hour", "all morning", "all day"),
    "heldout": ("for a second", "for ten minutes", "for two hours", "the whole morning",
                "from sunrise to sunset"),
}
LEXICONS = {   # lexicon -> (connective lexicon, duration lexicon)
    "train": ("train", "train"),
    "heldout": ("heldout", "heldout"),
    "heldout-conn": ("heldout", "train"),
    "heldout-dur": ("train", "heldout"),
}

# phrase -> (lexicon, kind, value); see the module docstring
MARKERS = {
    "first": ("train", "start", 0),
    "then": ("train", "order", 1),
    "after that": ("train", "order", 1),
    "later": ("train", "same", 1),
    "before that": ("train", "order", -1),
    "earlier that day": ("train", "same", -1),
    "the day before": ("train", "day", -1),
    "the next day": ("train", "day", 1),
    "two days before": ("train", "day", -2),
    "two days later": ("train", "day", 2),
    "three days before": ("train", "day", -3),
    "three days later": ("train", "day", 3),
    "the previous day": ("heldout", "day", -1),
    "the following morning": ("heldout", "day", 1),
    "a little while before": ("heldout", "same", -1),
    "once she was done": ("heldout", "same", 1),
    "a few days earlier": ("heldout", "range", (-3, -2)),
    "after": ("sub", "sub", "after"),
    "before": ("sub", "sub", "before"),
    "had": ("tense", "pp", -1),
}
EXACT = ("day", "same")
_ADV_TRAIN = ["before that", "after that", "later", "earlier that day", "the day before",
              "the next day", "two days before", "two days later", "three days before",
              "three days later"]
_ADV_HELD = ["the previous day", "the following morning", "a little while before",
             "once she was done", "a few days earlier"]
LINK_SETS = {
    ("L", "train"): ["then", "after that", "later"],
    ("L", "heldout"): ["the following morning", "once she was done"],
    ("F-adv", "train"): _ADV_TRAIN,
    ("F-adv", "heldout"): _ADV_HELD,
    ("F-chain", "train"): [p for p in _ADV_TRAIN if MARKERS[p][1] in EXACT],
    ("F-chain", "heldout"): [p for p in _ADV_HELD if MARKERS[p][1] in EXACT],
}
SUB_STRUCTS = {3: ((0,), (1,)), 4: ((0,), (2,), (0, 2)), 5: ((0,), (3,), (0, 3))}

# (base, simple past, past participle, object phrase)
EVENTS = [
    ("bake", "baked", "baked", "a cake"), ("bake", "baked", "baked", "some cookies"),
    ("draw", "drew", "drawn", "a big red flower"), ("draw", "drew", "drawn", "a funny cat"),
    ("paint", "painted", "painted", "a blue boat"), ("paint", "painted", "painted", "the fence"),
    ("build", "built", "built", "a sand castle"), ("build", "built", "built", "a block tower"),
    ("read", "read", "read", "a book about frogs"), ("read", "read", "read", "a story about a bear"),
    ("ride", "rode", "ridden", "a green bike"), ("ride", "rode", "ridden", "a pony"),
    ("sing", "sang", "sung", "a happy song"), ("sing", "sang", "sung", "a song about bees"),
    ("write", "wrote", "written", "a letter to Grandma"), ("write", "wrote", "written", "a poem about rain"),
    ("eat", "ate", "eaten", "a big apple"), ("eat", "ate", "eaten", "a bowl of soup"),
    ("drink", "drank", "drunk", "a glass of milk"), ("throw", "threw", "thrown", "a yellow ball"),
    ("catch", "caught", "caught", "a tiny fish"), ("catch", "caught", "caught", "a butterfly"),
    ("feed", "fed", "fed", "the cat"), ("feed", "fed", "fed", "the ducks"),
    ("wash", "washed", "washed", "the dishes"), ("wash", "washed", "washed", "the car"),
    ("clean", "cleaned", "cleaned", "the toy box"), ("clean", "cleaned", "cleaned", "the playroom"),
    ("fix", "fixed", "fixed", "a broken chair"), ("fix", "fixed", "fixed", "a toy truck"),
    ("make", "made", "made", "a paper crown"), ("make", "made", "made", "a necklace"),
    ("pick", "picked", "picked", "red berries"), ("pick", "picked", "picked", "some tulips"),
    ("plant", "planted", "planted", "some carrot seeds"), ("water", "watered", "watered", "the plants"),
    ("climb", "climbed", "climbed", "a tall tree"), ("kick", "kicked", "kicked", "a soccer ball"),
    ("hug", "hugged", "hugged", "a teddy bear"), ("brush", "brushed", "brushed", "the horse"),
    ("fold", "folded", "folded", "the clean towels"), ("carry", "carried", "carried", "a basket of eggs"),
    ("push", "pushed", "pushed", "a toy cart"), ("pull", "pulled", "pulled", "a red sled"),
    ("color", "colored", "colored", "a picture of a dog"), ("cut", "cut", "cut", "paper hearts"),
    ("dig", "dug", "dug", "a deep hole"), ("find", "found", "found", "a shiny shell"),
    ("hide", "hid", "hidden", "a toy mouse"), ("knit", "knitted", "knitted", "a warm scarf"),
    ("sew", "sewed", "sewn", "a doll dress"), ("mix", "mixed", "mixed", "the cake batter"),
    ("pour", "poured", "poured", "the lemonade"), ("stack", "stacked", "stacked", "the wooden blocks"),
    ("sort", "sorted", "sorted", "the crayons"), ("count", "counted", "counted", "the buttons"),
    ("visit", "visited", "visited", "Grandpa"), ("visit", "visited", "visited", "the zoo"),
    ("watch", "watched", "watched", "the birds"), ("watch", "watched", "watched", "a puppet show"),
    ("chase", "chased", "chased", "the chickens"), ("pet", "petted", "petted", "the bunny"),
    ("walk", "walked", "walked", "the dog"), ("blow", "blew", "blown", "big bubbles"),
    ("hum", "hummed", "hummed", "a quiet tune"), ("tell", "told", "told", "a silly joke"),
    ("learn", "learned", "learned", "a fun dance"), ("practice", "practiced", "practiced", "the piano"),
    ("decorate", "decorated", "decorated", "a cookie jar"), ("wrap", "wrapped", "wrapped", "a gift box"),
    ("fill", "filled", "filled", "a bucket of water"), ("sweep", "swept", "swept", "the porch"),
    ("dry", "dried", "dried", "the cups"), ("polish", "polished", "polished", "the silver spoons"),
    ("shake", "shook", "shaken", "a jar of beans"), ("spin", "spun", "spun", "a wooden top"),
    ("swing", "swung", "swung", "a jump rope"), ("bounce", "bounced", "bounced", "a rubber ball"),
    ("roll", "rolled", "rolled", "a ball of clay"), ("grow", "grew", "grown", "tomatoes"),
    ("cook", "cooked", "cooked", "some pancakes"), ("stir", "stirred", "stirred", "the soup pot"),
    ("peel", "peeled", "peeled", "an orange"), ("chop", "chopped", "chopped", "the carrots"),
    ("comb", "combed", "combed", "the doll's hair"), ("tie", "tied", "tied", "a pretty bow"),
    ("sell", "sold", "sold", "cups of lemonade"), ("buy", "bought", "bought", "a jar of honey"),
    ("bring", "brought", "brought", "a pie to a neighbor"), ("hold", "held", "held", "a baby chick"),
    ("eat", "ate", "eaten", "a slice of pizza"), ("drink", "drank", "drunk", "a cup of cocoa"),
    ("build", "built", "built", "a fort of pillows"), ("play", "played", "played", "a card game"),
    ("play", "played", "played", "a board game"), ("throw", "threw", "thrown", "a frisbee"),
]
FEMALE = ["Lily", "Mia", "Sue", "Anna", "Lucy", "Emma", "Zoe", "Ella", "Amy", "Kate", "Ruby",
          "Ivy", "Molly", "Daisy", "Jane", "Nora", "Lola", "Rita", "Tina", "Hana", "Sara",
          "Maya", "Rose"]
MALE = ["Tom", "Ben", "Tim", "Max", "Sam", "Jack", "Leo", "Jake", "Bob", "Dan", "Finn", "Joe",
        "Ned", "Sid", "Ted", "Paul", "Ravi", "Omar", "Luke", "Eli", "Noah", "Kai"]

# words an object phrase must not contain (temporal, duration, cue and decoy words)
BANNED = set("""morning day days night time first last later before after then once done
second seconds minute minutes hour hours moment week year early earlier previous following
next sunrise sunset sun whole all few while little ten two three front had that today
tomorrow yesterday noon evening long short new old for from present oak house kite drum
puppy wagon garden gate pip""".split())

DECOYS = {   # type -> templates; {P}/{p} pronoun, {Q}/{q} possessive
    "recap_pp": ["{P} had worked hard, and {p} was happy.", "{P} had tried hard, and {p} felt proud."],
    "poss_had": ["{P} had a puppy named Pip.", "{P} had a toy wagon.", "{P} had a big garden."],
    "spatial": ["There was a tall oak in front of {q} house.", "A puppy sat in front of {q} gate."],
    "first": ["{P} loved {q} first kite.", "{Q} first drum was red."],
}
DECOY_TYPES = tuple(DECOYS)
POSS = {"she": "her", "he": "his"}


def _split(items, tag):
    """Fixed seeded 60/20/20 split of indices."""
    idx = list(range(len(items)))
    random.Random(f"chrono:split:{tag}").shuffle(idx)
    a, b = round(0.6 * len(idx)), round(0.2 * len(idx))
    return {"train": sorted(idx[:a]), "dev": sorted(idx[a:a + b]), "test": sorted(idx[a + b:])}


EVENT_SPLIT = _split(EVENTS, "events")
NAME_SPLIT = {s: [(FEMALE[i], "she") for i in _split(FEMALE, "female")[s]]
              + [(MALE[i], "he") for i in _split(MALE, "male")[s]] for s in SPLITS}


# ------------------------------------------------------------------ gold

def _sign(x):
    return (x > 0) - (x < 0)


def gold_order(n, cons):
    """Return (before, D): before[i][j] iff i is determinably before j;
    D[i][j] = tight upper bound on d_j - d_i (None = unbounded)."""
    inf = float("inf")
    D = [[0 if i == j else inf for j in range(n)] for i in range(n)]
    before = [[False] * n for _ in range(n)]

    def up(i, j, w):
        D[i][j] = min(D[i][j], w)

    for p, c, kind, val in cons:
        if kind == "day" or kind == "same":
            k = val if kind == "day" else 0
            up(p, c, k)
            up(c, p, -k)
            s = _sign(val)
        elif kind == "order":
            s = val
            up(c, p, 0) if s > 0 else up(p, c, 0)
        elif kind == "range":
            lo, hi = val
            up(p, c, hi)
            up(c, p, -lo)
            s = -1 if hi < 0 else 1
        else:
            raise ValueError(kind)
        if s > 0:
            before[p][c] = True
        else:
            before[c][p] = True
    for k in range(n):
        for i in range(n):
            for j in range(n):
                if D[i][k] + D[k][j] < D[i][j]:
                    D[i][j] = D[i][k] + D[k][j]
    if any(D[i][i] < 0 for i in range(n)):
        raise ValueError("inconsistent constraints")
    for i in range(n):
        for j in range(n):
            if i != j and D[j][i] <= -1:          # d_i - d_j <= -1
                before[i][j] = True
    for k in range(n):
        for i in range(n):
            if before[i][k]:
                for j in range(n):
                    if before[k][j]:
                        before[i][j] = True
    if any(before[i][i] for i in range(n)):
        raise ValueError("cyclic order")
    return before, [[None if x == inf else x for x in row] for row in D]


def gold_lists(n, before, D):
    """gold_pairs, gold_gaps and chrono ranks from gold_order output."""
    pairs = [(i, j, 1 if before[i][j] else -1) for i in range(n) for j in range(i + 1, n)
             if before[i][j] or before[j][i]]
    gaps = [(k - 1, k, D[k - 1][k]) for k in range(1, n)
            if D[k - 1][k] is not None and D[k][k - 1] is not None and D[k - 1][k] == -D[k][k - 1]]
    ranks = [sum(before[j][i] for j in range(n)) for i in range(n)]
    return pairs, gaps, ranks


def relations(story):
    """Re-derive the constraints (anchor, k, kind, value) from the story text,
    the cue spans and MARKERS."""
    text, evs = story["text"], story["events"]
    out, main = [], 0
    for k in range(1, len(evs)):
        cue = evs[k]["spans"]["cue"]
        if cue is None:
            if story["family"] != "F-tense":
                raise ValueError(f"clause {k} has no cue")
            out.append((main, k, "order", 1))
            main = k
            continue
        ph = marker_key(text[cue[0]:cue[1]])
        _, kind, val = MARKERS[ph]
        if kind == "sub":
            pre = cue[0] < evs[k - 1]["spans"]["clause"][0]     # "After P, C" vs "P after C"
            s = 1 if (val == "after") == pre else -1
            out.append((k - 1, k, "order", s))
        elif kind == "pp":
            out.append((k - 1, k, "order", -1))
        elif kind == "start":
            raise ValueError("'first' relates nothing")
        else:
            out.append((k - 1, k, kind, val))
        if kind != "pp":
            main = k
    return out


def marker_key(s):
    """Normalise a cue string to its MARKERS key."""
    s = s.lower()
    return "once she was done" if s == "once he was done" else s


def kendall(story):
    """Mean sign agreement of narration order and gold over determinable pairs."""
    g = story["gold_pairs"]
    return sum(s for _, _, s in g) / len(g) if g else 0.0


# ------------------------------------------------------------- realising

def _struct_feasible(fam, perm, clex, eq):
    """Can the family narrate perm in this lexicon (all durations short, exact
    markers preferred) with the first/last flag eq?"""
    n = len(perm)
    linkfam = "F-adv" if fam == "F-sub" else fam
    for subs in (SUB_STRUCTS[n] if fam == "F-sub" else ((),)):
        for g in itertools.product(range(4), repeat=n - 1):
            day = [0]
            for x in g:
                day.append(day[-1] + x)
            cons = []
            for k in range(1, n):
                p, c = perm[k - 1], perm[k]
                if k - 1 in subs:
                    cons.append((k - 1, k, "order", _sign(c - p)))
                    continue
                opts = _options(linkfam, clex, p, c, day[p], day[c])
                if not opts:
                    break
                ex = [o for o in opts if MARKERS[o][1] in EXACT]
                cons.append((k - 1, k) + MARKERS[(ex or opts)[0]][1:])
            if len(cons) < n - 1:
                continue
            before, _ = gold_order(n, cons)
            if fam == "F-chain" and not (
                    all(before[i][j] or before[j][i] for i in range(n) for j in range(i + 1, n))
                    and _magnitude_needed(n, cons, before)):
                continue
            if _qa_plan(n, before, fam, (True, True, eq), random.Random(0), perm) is not None:
                return True
    return False


@lru_cache(maxsize=None)
def _perm_sets(fam, n, clex):
    """(E, R(E)) for a primary family. E holds the permutations whose
    first/last answer can equal the first/last-narrated clause and whose
    reversal can be narrated with an unequal answer (the mirror question)."""
    ident, rev = tuple(range(n)), tuple(range(n))[::-1]
    allp = [p for p in itertools.permutations(range(n)) if p not in (ident, rev)]
    e = [p for p in allp if (p[0] == 0 or p[-1] == n - 1)
         and _struct_feasible(fam, p, clex, True) and _struct_feasible(fam, p[::-1], clex, False)]
    re_ = [p[::-1] for p in e]
    assert not set(e) & set(re_)
    return e, re_


@lru_cache(maxsize=None)
def _feasible_gaps(durs):
    """Chronological day gaps such that a long event always starts its day."""
    n = len(durs)
    return tuple(g for g in itertools.product(range(4), repeat=n - 1)
                 if all(not (g[r - 1] == 0 and durs[r] >= LONG) for r in range(1, n)))


def _options(fam, clex, rp, rc, dp, dc):
    d, s = dc - dp, (1 if rc > rp else -1)
    out = []
    for ph in LINK_SETS[(fam, clex)]:
        _, kind, val = MARKERS[ph]
        if kind == "order":
            ok = val == s
        elif kind == "day":
            ok = val == d
        elif kind == "same":
            adj = ph not in ("once she was done", "a little while before") or abs(rc - rp) == 1
            ok = d == 0 and val == s and adj
        else:
            ok = val[0] <= d <= val[1]
        if ok:
            out.append(ph)
    return out


def _pick(opts, rng, p_exact=P_EXACT):
    ex = [o for o in opts if MARKERS[o][1] in EXACT]
    oo = [o for o in opts if MARKERS[o][1] not in EXACT]
    if ex and (not oo or rng.random() < p_exact):
        return rng.choice(ex)
    return rng.choice(oo)


def _holds(con, rank, day):
    p, c, kind, val = con
    s, d = _sign(rank[c] - rank[p]), day[c] - day[p]
    if kind == "order":
        return s == val
    if kind == "day":
        return d == val
    if kind == "same":
        return d == 0 and s == val
    return val[0] <= d <= val[1]


def _qa_plan(n, before, fam, flags, rng, perm):
    """Choose the Yes/No pair and the first/last question for the flags, or None."""
    ans, match, third = flags
    conc, disc = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if before[i][j]:
                conc.append((i, j))
            elif before[j][i]:
                disc.append((i, j))
    want = conc if ans == match else disc
    if not want:
        return None
    i, j = rng.choice(want)
    x, y = (i, j) if match else (j, i)
    opts = []
    for q, ext, edge in (("first", 0, 0), ("last", 1, n - 1)):
        m = [a for a in range(n) if all((before[a][b] if ext == 0 else before[b][a])
                                        for b in range(n) if b != a)]
        if m:
            opts.append((q, m[0], m[0] == edge))
    if fam in ("L", "D"):
        opts = [o for o in opts if o[0] == third]
    else:
        opts = [o for o in opts if o[2] == third]
    if fam in PRIMARY and not third:
        # mirror of the eq case under narration reversal, so that the accepted
        # stories stay closed under reversal (otherwise the gold Kendall drifts)
        ok = {"first"} if perm[-1] == 0 else set()
        ok |= {"last"} if perm[0] == n - 1 else set()
        opts = [o for o in opts if o[0] in ok]
    if not opts:
        return None
    return (x, y, ans), rng.choice(opts)


def _magnitude_needed(n, cons, before):
    """True if some pair is determinable only through the day offsets."""
    loose = [(p, c, "order", _sign(v if k != "range" else v[1]) if k != "same" else v)
             for p, c, k, v in cons]
    b2, _ = gold_order(n, loose)
    return any((before[i][j] or before[j][i]) and not (b2[i][j] or b2[j][i])
               for i in range(n) for j in range(i + 1, n))


def _realize(fam, perm, durs, clex, flags, rng, tense_p=None):
    """Pick latent days and markers for a narration; None if nothing fits."""
    n = len(perm)
    gaps = _feasible_gaps(tuple(durs))
    linkfam = {"F-sub": "F-adv", "D": "L"}.get(fam, fam)
    tries, feasible = 0, False
    order = None
    for attempt in range(len(gaps) + 24):
        if attempt < 24:
            g = rng.choice(gaps)
        else:
            if order is None:
                order = list(gaps)
                rng.shuffle(order)
            g = order[attempt - 24]
        day = [0]
        for x in g:
            day.append(day[-1] + x)
        subs = rng.choice(SUB_STRUCTS[n]) if fam == "F-sub" else ()
        links, cons, ok = [None] * n, [], True
        if fam in ("L", "D") and clex == "train":
            links[0] = "first"
        main = 0
        for k in range(1, n):
            p, c = perm[k - 1], perm[k]
            s = 1 if c > p else -1
            if fam == "F-tense":
                if k == tense_p:
                    links[k] = "had"
                    cons.append((k - 1, k, "order", -1))
                else:
                    cons.append((main, k, "order", 1))
                    main = k
                continue
            if k - 1 in subs:
                form = "subfirst" if k - 1 == 0 else "mainfirst"
                word = ("after" if s > 0 else "before") if form == "subfirst" else \
                       ("before" if s > 0 else "after")
                links[k] = ("sub", word, form)
                cons.append((k - 1, k, "order", s))
                continue
            opts = _options(linkfam, clex, p, c, day[p], day[c])
            if not opts:
                ok = False
                break
            ph = _pick(opts, rng, P_EXACT if tries < 8 else 1.0)
            links[k] = ph
            cons.append((k - 1, k) + MARKERS[ph][1:])
        if not ok:
            continue
        feasible = True
        tries += 1
        if tries > 30:
            break
        before, D = gold_order(n, cons)
        if fam == "F-chain":
            if not all(before[i][j] or before[j][i] for i in range(n) for j in range(i + 1, n)):
                continue
            if not _magnitude_needed(n, cons, before):
                continue
        plan = _qa_plan(n, before, fam, flags, rng, perm)
        if plan is None:
            continue
        assert all(_holds(cn, perm, [day[r] for r in perm]) for cn in cons)
        return {"day": day, "links": links, "cons": cons, "subs": subs,
                "before": before, "D": D, "plan": plan}, True
    return None, feasible


# ------------------------------------------------------------- rendering

class _Buf:
    def __init__(self):
        self.parts, self.n = [], 0

    def add(self, s):
        self.parts.append(s)
        self.n += len(s)
        return [self.n - len(s), self.n]

    def text(self):
        return "".join(self.parts)


def _cap(s):
    return s[0].upper() + s[1:]


def _render(fam, name, pron, evs, links, subs, dur_lex, decoy):
    """Write the story text; fill evs[k]['spans'] in place. Return (text, decoy_span)."""
    buf, n = _Buf(), len(evs)
    spans = [dict(clause=None, object=None, content=None, duration=None, cue=None) for _ in range(n)]

    def cue_text(ph):
        return ph.replace("she", pron) if ph == "once she was done" else ph

    def clause(k, cap):
        e, sp = evs[k], spans[k]
        start = buf.n
        buf.add(name if k == 0 else (_cap(pron) if cap else pron))
        buf.add(" ")
        if links[k] == "had":
            sp["cue"] = buf.add("had")
            buf.add(" ")
            verb = e["participle"]
        else:
            verb = e["verb_past"]
        v = buf.add(verb)
        buf.add(" ")
        sp["object"] = buf.add(e["object"])
        sp["content"] = [v[0], sp["object"][1]]
        buf.add(" ")
        sp["duration"] = buf.add(DUR_PHRASES[dur_lex][e["dur_cat_i"]])
        sp["clause"] = [start, buf.n]

    def lead(k):
        """Sentence-initial connective of clause k, if any; return cap flag for the clause."""
        ph = links[k]
        if isinstance(ph, str) and ph != "had":
            spans[k]["cue"] = buf.add(_cap(cue_text(ph)))
            buf.add(", ")
            return False
        return True

    decoy_span, k = None, 0
    while k < n:
        if k > 0:
            buf.add(" ")
        if k in subs:
            word, form = links[k + 1][1], links[k + 1][2]
            if form == "subfirst":
                spans[k + 1]["cue"] = buf.add(_cap(word))
                buf.add(" ")
                clause(k, False)
                buf.add(", ")
                clause(k + 1, False)
            else:
                cap = lead(k)
                clause(k, cap)
                buf.add(" ")
                spans[k + 1]["cue"] = buf.add(word)
                buf.add(" ")
                clause(k + 1, False)
            buf.add(".")
            last = k + 1
            k += 2
        else:
            clause(k, lead(k))
            buf.add(".")
            last = k
            k += 1
        if decoy is not None and decoy[0] == last:
            buf.add(" ")
            decoy_span = buf.add(decoy[1].format(P=_cap(pron), p=pron, Q=_cap(POSS[pron]), q=POSS[pron]))
    for e, sp in zip(evs, spans):
        e["spans"] = sp
    return buf.text(), decoy_span


# ------------------------------------------------------------- stories

def _family_list(n, mix, families, rng):
    fams = [f for f in FAMILIES if f in (families or FAMILIES)]
    w = [mix[f] for f in fams]
    tot = sum(w)
    exact = [n * x / tot for x in w]
    cnt = [int(x) for x in exact]
    for i in sorted(range(len(fams)), key=lambda i: cnt[i] - exact[i])[:n - sum(cnt)]:
        cnt[i] += 1
    out = [f for f, c in zip(fams, cnt) for _ in range(c)]
    rng.shuffle(out)
    return out


class _Schedule:
    """Exactly balanced flag tuples per family, shuffled in blocks."""

    def __init__(self, fam, rng):
        self.rng, self.buf = rng, []
        if fam in ("L", "D"):
            self.combos = [(a, a, q) for a in (True, False) for q in ("first", "last")]
        else:
            self.combos = [(a, m, e) for a in (True, False) for m in (True, False) for e in (True, False)]
        if fam == "D":
            self.combos = [c + (t,) for c in self.combos for t in DECOY_TYPES]

    def next(self):
        if not self.buf:
            self.buf = list(self.combos)
            self.rng.shuffle(self.buf)
        return self.buf.pop()


def _draw_perm(fam, n, flags, rng, clex):
    """Return (perm, tense_p)."""
    if fam in ("L", "D"):
        return tuple(range(n)), None
    if fam == "F-tense":
        if flags[2]:
            r, p = rng.choice([(r, p) for p in range(1, n - 1) for r in range(p)])
        else:
            r, p = rng.randrange(n - 1), n - 1
        rest = [x for x in range(n) if x != r]
        return tuple(rest[:p] + [r] + rest[p:]), p
    e, re_ = _perm_sets(fam, n, clex)
    return rng.choice(e if flags[2] else re_), None


def _story(sid, split, fam, flags, ev_ids, name, pron, durs, lexicon, rng, fixed_durs=False):
    clex, dlex = LEXICONS[lexicon]
    n = len(ev_ids)
    durs, redrawn = list(durs), 0
    perm, tense_p = _draw_perm(fam, n, flags, rng, clex)
    for attempt in range(200 if fixed_durs else 1000):
        r, feasible = _realize(fam, perm, durs, clex, flags[:3], rng, tense_p)
        if r is not None:
            break
        if fixed_durs:
            perm, tense_p = _draw_perm(fam, n, flags, rng, clex)
        elif not feasible or attempt % 10 == 9:
            # The permutation is kept, so that the displacement balance stays
            # exact. When the lexicon cannot express this chronology with these
            # durations (a long event must start its day), the durations are
            # redrawn instead.
            durs = [rng.randrange(len(DUR_CATS)) for _ in range(n)]
            redrawn += 1
    else:
        raise RuntimeError(f"no realisation for {fam} {flags} {perm}")
    evs = []
    for k, rank in enumerate(perm):
        b, past, pp, obj = EVENTS[ev_ids[rank]]
        c = durs[rank]
        evs.append({"id": ev_ids[rank], "base": b, "verb_past": past, "participle": pp,
                    "object": obj, "day": r["day"][rank], "dur_cat": DUR_CATS[c], "dur_cat_i": c,
                    "log_dur": math.log(DUR_MIN[c]), "narr_index": k, "true_rank": rank,
                    "past_perfect": r["links"][k] == "had"})
    decoy = None
    if fam == "D":
        dt = flags[3]
        decoy = (rng.randrange(n), rng.choice(DECOYS[dt]))
    story_text, decoy_span = _render(fam, name, pron, evs, r["links"], r["subs"], dlex, decoy)
    pairs, gaps, ranks = gold_lists(n, r["before"], r["D"])
    for e, rk in zip(evs, ranks):
        e["chrono_rank"] = rk

    (x, y, ans), (q, ext, eq) = r["plan"]
    qa, tail = [], ""
    ex, ey = evs[x], evs[y]
    yn_q = f"\nQuestion: Did {name} {ex['base']} {ex['object']} before {pron} {ey['verb_past']} {ey['object']}? Answer:"
    qa.append({"kind": "yesno", "prompt": story_text + yn_q, "candidates": [" Yes", " No"],
               "answer": 0 if ans else 1, "pair": [x, y], "match": x < y})
    tail += yn_q + (" Yes." if ans else " No.")
    fl_q = f"\nQuestion: What did {name} do {q}? Answer:"
    cands = [f" {name} {e['verb_past']} {e['object']}" for e in evs]
    qa.append({"kind": q, "prompt": story_text + fl_q, "candidates": cands, "answer": ext,
               "eq": eq})
    tail += fl_q + cands[ext] + "."
    if split != "train":
        dk = rng.randrange(n)
        d_q = f"\nQuestion: How long did {name} {evs[dk]['base']} {evs[dk]['object']}? Answer:"
        qa.append({"kind": "duration", "prompt": story_text + d_q, "event": dk,
                   "candidates": [" " + p for p in DUR_PHRASES[dlex]], "answer": evs[dk]["dur_cat_i"]})
    rels = [[p, c, kind, list(v) if isinstance(v, tuple) else v] for p, c, kind, v in r["cons"]]
    return {"id": sid, "text": story_text + tail if split == "train" else story_text,
            "story_text": story_text, "family": fam, "split": split, "lexicon": lexicon,
            "name": name, "pronoun": pron, "events": evs,
            "gold_pairs": [list(t) for t in pairs], "gold_gaps": [list(t) for t in gaps],
            "relations": rels, "qa": qa, "durs_redrawn": redrawn,
            "decoy": None if decoy is None else {"type": flags[3], "span": decoy_span}}


def _check_args(split, lexicon):
    if split not in SPLITS:
        raise ValueError(split)
    if lexicon not in LEXICONS:
        raise ValueError(lexicon)
    if lexicon != "train" and split != "test":
        raise ValueError("held-out lexicons are test-only")


def generate(split, n, seed, lexicon="train", families=None):
    """n stories of one split. Deterministic in (split, n, seed, lexicon, families)."""
    _check_args(split, lexicon)
    rng = random.Random(f"chrono:{split}:{seed}" + ("" if lexicon == "train" else f":{lexicon}"))
    fams = _family_list(n, TRAIN_MIX if split == "train" else EVAL_MIX, families, rng)
    sched = {f: _Schedule(f, rng) for f in FAMILIES}
    ev_pool, names = EVENT_SPLIT[split], NAME_SPLIT[split]
    out = []
    for i, fam in enumerate(fams):
        k = rng.choice((3, 4, 5)) if split == "train" else 4
        if fam in PRIMARY and not _perm_sets(fam, k, LEXICONS[lexicon][0])[0]:
            k = 4          # F-sub with 3 events cannot give an "equal" first/last answer
        ev_ids = rng.sample(ev_pool, k)
        name, pron = rng.choice(names)
        durs = [rng.randrange(len(DUR_CATS)) for _ in range(k)]
        out.append(_story(f"{split}:{seed}:{lexicon}:{i}", split, fam, sched[fam].next(),
                          ev_ids, name, pron, durs, lexicon, rng))
    return out


def matched(event_ids, seed=0, split="test", lexicon="train", name=None, durs=None):
    """Narrate one event set (given in chronological order) in all six
    families: same events, object strings, protagonist, chronology and
    durations. Latent day gaps and the narration order differ by family.
    Random durations are redrawn (for the whole group) until every family can
    narrate them; given durations that do not fit raise ValueError."""
    _check_args(split, lexicon)
    if any(e not in EVENT_SPLIT[split] for e in event_ids):
        raise ValueError("events not in split")
    rng = random.Random(f"chrono:matched:{split}:{seed}:{lexicon}:{','.join(map(str, event_ids))}")
    names = dict(NAME_SPLIT[split])
    if name is None:
        name = rng.choice(sorted(names))
    given = durs is not None
    for _ in range(50):
        d = list(durs) if given else [rng.randrange(len(DUR_CATS)) for _ in event_ids]
        try:
            out = []
            for fam in FAMILIES:
                flags = rng.choice(_Schedule(fam, rng).combos)
                s = _story(f"matched:{split}:{seed}:{lexicon}:{fam}", split, fam, flags,
                           list(event_ids), name, names[name], d, lexicon, rng, fixed_durs=True)
                s["group"] = f"{split}:{seed}:{lexicon}:{','.join(map(str, event_ids))}"
                out.append(s)
            return out
        except RuntimeError:
            if given:
                raise ValueError(f"durations {d} cannot be narrated in every family ({lexicon})")
    raise RuntimeError("no durations fit all families")


# ------------------------------------------------------------- checks

def _fail(msg):
    raise ValueError(msg)


def checker(stories):
    """Validate stories; raise ValueError on any violation. Returns a summary dict."""
    pool = {}
    yn, fl = [], []
    for s in stories:
        sid, text, st, evs, n = s["id"], s["text"], s["story_text"], s["events"], len(s["events"])
        clex, dlex = LEXICONS[s["lexicon"]]
        if not text.startswith(st):
            _fail(f"{sid}: text does not start with story_text")
        if s["family"] not in FAMILIES:
            _fail(f"{sid}: family")
        if s["name"] not in dict(NAME_SPLIT[s["split"]]):
            _fail(f"{sid}: name not in split")
        objs = []
        for k, e in enumerate(evs):
            if e["id"] not in EVENT_SPLIT[s["split"]]:
                _fail(f"{sid}: event {e['id']} not in split")
            sp = e["spans"]
            verb = e["participle"] if e["past_perfect"] else e["verb_past"]
            want = {"object": e["object"], "content": verb + " " + e["object"],
                    "duration": DUR_PHRASES[dlex][DUR_CATS.index(e["dur_cat"])]}
            for key, w in want.items():
                if text[sp[key][0]:sp[key][1]] != w:
                    _fail(f"{sid}: span {key} of event {k}")
            c = sp["clause"]
            if not (c[0] <= sp["content"][0] and sp["duration"][1] == c[1]):
                _fail(f"{sid}: clause span of event {k}")
            if e["narr_index"] != k:
                _fail(f"{sid}: narr_index")
            if set(re.findall(r"\w+", e["object"].lower())) & BANNED:
                _fail(f"{sid}: banned word in object")
            objs.append(sp["object"])
            if sp["cue"] is not None:
                key = marker_key(text[sp["cue"][0]:sp["cue"][1]])
                lex = MARKERS.get(key, ("?",))[0]
                if lex in ("train", "heldout") and lex != clex:
                    _fail(f"{sid}: cue '{key}' not in lexicon {clex}")
                if lex == "?":
                    _fail(f"{sid}: unknown cue")
        others = [e["spans"][t] for e in evs for t in ("cue", "duration") if e["spans"][t]]
        if s["decoy"]:
            others.append(s["decoy"]["span"])
        for o in objs:
            for t in others + [x for x in objs if x is not o]:
                if o[0] < t[1] and t[0] < o[1]:
                    _fail(f"{sid}: object span overlaps")
        rel = relations(s)
        before, D = gold_order(n, rel)
        pairs, gaps, ranks = gold_lists(n, before, D)
        if [list(t) for t in pairs] != s["gold_pairs"] or [list(t) for t in gaps] != s["gold_gaps"]:
            _fail(f"{sid}: gold differs from text re-derivation")
        if ranks != [e["chrono_rank"] for e in evs]:
            _fail(f"{sid}: chrono_rank")
        tr = [e["true_rank"] for e in evs]
        for i, j, sg in s["gold_pairs"]:
            if sg != _sign(tr[j] - tr[i]):
                _fail(f"{sid}: gold disagrees with latent order")
        for a, b, g in s["gold_gaps"]:
            if g != evs[b]["day"] - evs[a]["day"]:
                _fail(f"{sid}: gold gap disagrees with latent days")
        lin = s["gold_pairs"] == [[i, j, 1] for i in range(n) for j in range(i + 1, n)]
        if s["family"] in ("L", "D") and not lin:
            _fail(f"{sid}: L/D gold not linear")
        if s["family"] in PRIMARY and tr in (list(range(n)), list(range(n))[::-1]):
            _fail(f"{sid}: primary permutation is id/reverse")
        gp = {(i, j): sg for i, j, sg in s["gold_pairs"]}
        tail = ""
        for q in s["qa"]:
            if not q["prompt"].startswith(st) or not q["prompt"].endswith("Answer:"):
                _fail(f"{sid}: prompt")
            if q["kind"] == "yesno":
                x, y = q["pair"]
                sg = gp.get((min(x, y), max(x, y)))
                if sg is None:
                    _fail(f"{sid}: yes/no pair not determinable")
                yes = (sg > 0) == (x < y)
                if q["answer"] != (0 if yes else 1):
                    _fail(f"{sid}: yes/no answer")
                yn.append((s["family"], yes, q["match"]))
            elif q["kind"] in ("first", "last"):
                a = q["answer"]
                for b in range(n):
                    if b != a:
                        sg = gp.get((min(a, b), max(a, b)))
                        early = sg is not None and ((sg > 0) == (a < b))
                        late = sg is not None and ((sg > 0) == (a > b))
                        if not (early if q["kind"] == "first" else late):
                            _fail(f"{sid}: {q['kind']} answer not determinable")
                eq = a == (0 if q["kind"] == "first" else n - 1)
                if eq != q["eq"]:
                    _fail(f"{sid}: eq flag")
                fl.append((s["family"], eq))
            else:
                if q["answer"] != DUR_CATS.index(evs[q["event"]]["dur_cat"]):
                    _fail(f"{sid}: duration answer")
                continue
            tail += q["prompt"][len(st):] + q["candidates"][q["answer"]] + "."
        if s["split"] == "train" and text != st + tail:
            _fail(f"{sid}: train Q/A text")
        if s["split"] != "train" and text != st:
            _fail(f"{sid}: eval text has Q/A")
        if s["family"] in PRIMARY:
            pool.setdefault((s["split"], s["lexicon"]), []).append(kendall(s))
    summary = {"stories": len(stories)}
    for key, ks in pool.items():
        m = sum(ks) / len(ks)
        summary[f"kendall:{key[0]}:{key[1]}"] = (m, len(ks))
        if key[0] == "test" and len(ks) >= 2000 and abs(m) >= 0.02:
            _fail(f"displacement balance {key}: mean Kendall {m:.4f}")
    if len(stories) >= 2000:
        for label, vals in (("yes", [v[1] for v in yn]), ("match", [v[2] for v in yn]),
                            ("first/last eq (discordant)", [v[1] for v in fl if v[0] in DISCORDANT])):
            frac = sum(vals) / len(vals)
            summary[label] = frac
            if abs(frac - 0.5) > 0.01:
                _fail(f"Q/A balance {label}: {frac:.4f}")
    return summary


_TOK = re.compile(r"\w+|[^\w\s]")


def tokens(s):
    return _TOK.findall(s.lower())


def test_only_tokens():
    """Tokens of test-split events and names that no train-split event or name,
    and no template word, contains."""
    def vocab(split):
        v = set()
        for i in EVENT_SPLIT[split]:
            for part in EVENTS[i]:
                v.update(tokens(part))
        for nm, _ in NAME_SPLIT[split]:
            v.update(tokens(nm))
        return v
    tmpl = set()
    for ph in list(MARKERS) + [p for ps in DUR_PHRASES.values() for p in ps] + \
            [t for ts in DECOYS.values() for t in ts]:
        tmpl.update(tokens(ph))
    tmpl.update(tokens("question did before what do first last how long answer yes no she he her his"))
    return vocab("test") - vocab("train") - tmpl


def contamination_check(test_stories, train_texts, n=13):
    """Number of n-grams (n = 13) that occur in a test story, contain a
    test-only token, and also occur in a train text. Must be 0."""
    bad = test_only_tokens()
    grams = set()
    for s in test_stories:
        t = tokens(s["text"])
        for i in range(len(t) - n + 1):
            g = tuple(t[i:i + n])
            if bad.intersection(g):
                grams.add(g)
    hits = set()
    for text in train_texts:
        t = tokens(text)
        for pos, w in enumerate(t):
            if w in bad:
                for i in range(max(0, pos - n + 1), min(pos, len(t) - n) + 1):
                    g = tuple(t[i:i + n])
                    if g in grams:
                        hits.add(g)
    return len(hits)


def write_jsonl(path, stories):
    """One JSON object per line."""
    with open(path, "w", encoding="utf-8") as f:
        for s in stories:
            f.write(json.dumps(s, ensure_ascii=False, sort_keys=True) + "\n")


def digest(stories):
    """sha256 of the canonical JSON of a list of stories."""
    return hashlib.sha256(json.dumps(stories, sort_keys=True).encode()).hexdigest()
