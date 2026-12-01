# SPDX-License-Identifier: MIT
"""Synthetic word timestamps for text (prototypo.md line 22).

A rule-based reading model: each story has a narrator with its own speech
rate and pause scale; words last a time proportional to their syllables;
punctuation adds pauses; rarely, a long silence. Nothing here is measured
speech. Standard library only.

Times are in seconds. For a story of W words the generator returns
onset[w], dur[w], gap[w] with onset[w+1] = onset[w] + dur[w] + gap[w].
"""

import math
import random
import re

RATE_SYL_S = 4.5          # mean narrator rate, syllables per second (Καιρός, «Κριτική του Gemini»)
RATE_SPREAD = 0.30        # narrator rate uniform in ±30%
PAUSE_SCALE_SIGMA = 0.20  # narrator pause scale, log-normal
WORD_JITTER_SIGMA = 0.15  # per-word duration noise, log-normal
MIN_WORD_S = 0.08
FINAL_LENGTHEN = 1.30     # a word before punctuation is drawn out
PAUSE_MEDIAN_S = {1: 0.25, 2: 0.60, 3: 1.00}   # comma, sentence, paragraph
PAUSE_SIGMA = 0.30
P_LONG = {1: 0.01, 2: 0.03, 3: 0.03}           # chance of a long silence instead
LONG_RANGE_S = (1.5, 4.0)                      # log-uniform, not scaled by the narrator
TEST_PAUSE_S = 2.0                             # [παύση] in the five stories (Καιρός Ο5γ.md 321)
TEST_RATES = {"slow": RATE_SYL_S * (1 - RATE_SPREAD), "fast": RATE_SYL_S * (1 + RATE_SPREAD)}
SUB_STEP_S = 0.01         # time step between units (tokens) of one word
SUB_CAP = 7               # 7 x 10 ms < MIN_WORD_S: unit times stay inside their word
DATA_SEED = 20261201

NONE, COMMA, SENTENCE, PARAGRAPH = 0, 1, 2, 3
CLASS_NAMES = ["none", "comma", "sentence", "paragraph"]

_VOWELS = re.compile(r"[aeiouy]+")
_TRAILING = "\"')]}”’*_"


def syllables(chunk):
    """Rough English syllable count of a whitespace chunk (at least 1)."""
    w = re.sub(r"[^a-z0-9]", "", chunk.lower())
    if not w:
        return 1
    if w.isdigit():
        return len(w)
    n = len(_VOWELS.findall(w))
    if w.endswith("e") and not w.endswith("le") and n > 1 and w[-2] not in "aeiouy":
        n -= 1
    if w.endswith("ed") and len(w) > 3 and w[-3] not in "tdaeiouy" and n > 1:
        n -= 1
    return max(1, n)


def letters(chunk):
    return len(re.sub(r"[^A-Za-z]", "", chunk))


def pause_class(chunk, newline_after):
    c = chunk.rstrip(_TRAILING)
    if not c:
        return NONE
    if c[-1] in ".!?…":
        return PARAGRAPH if newline_after else SENTENCE
    if c[-1] in ",;:" or c.endswith(("-", "–", "—")):
        return COMMA
    return NONE


def word_spans(text):
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def word_features(text, spans):
    feats = []
    for i, (a, b) in enumerate(spans):
        chunk = text[a:b]
        nl = i + 1 < len(spans) and "\n" in text[b:spans[i + 1][0]]
        feats.append((syllables(chunk), letters(chunk), pause_class(chunk, nl)))
    return feats


def generate(text, seed, spans=None):
    """Timed reading of one story by a random narrator.

    Returns dict with spans, onset, dur, gap, is_long, n_syl, n_let, cls,
    rate (syllables/s) and pause_scale.
    """
    rng = random.Random(seed)
    spans = word_spans(text) if spans is None else spans
    feats = word_features(text, spans)
    rate = RATE_SYL_S * rng.uniform(1 - RATE_SPREAD, 1 + RATE_SPREAD)
    pscale = (RATE_SYL_S / rate) * math.exp(rng.gauss(0, PAUSE_SCALE_SIGMA))
    out = {k: [] for k in ("onset", "dur", "gap", "is_long", "n_syl", "n_let", "cls")}
    t = 0.0
    for n_syl, n_let, cls in feats:
        eps = rng.gauss(0, WORD_JITTER_SIGMA)
        gap, is_long = 0.0, 0
        if cls != NONE:
            if rng.random() < P_LONG[cls]:
                gap = math.exp(rng.uniform(math.log(LONG_RANGE_S[0]), math.log(LONG_RANGE_S[1])))
                is_long = 1
            else:
                gap = PAUSE_MEDIAN_S[cls] * pscale * math.exp(rng.gauss(0, PAUSE_SIGMA))
        dur = max(MIN_WORD_S, n_syl / rate * (FINAL_LENGTHEN if cls != NONE else 1.0) * math.exp(eps))
        for k, v in zip(out, (t, dur, gap, is_long, n_syl, n_let, cls)):
            out[k].append(v)
        t += dur + gap
    out.update(spans=spans, rate=rate, pause_scale=pscale)
    return out


def generate_test(words, pause_after, speed, seed):
    """The five stories: fixed narrator at `speed`, no random long silences,
    a [παύση] after word w replaces its punctuation gap by TEST_PAUSE_S."""
    text = " ".join(words)
    pos, spans = 0, []
    for w in words:
        spans.append((pos, pos + len(w)))
        pos += len(w) + 1
    rng = random.Random(seed)
    rate = TEST_RATES[speed]
    pscale = RATE_SYL_S / rate
    feats = word_features(text, spans)
    out = {k: [] for k in ("onset", "dur", "gap", "is_long", "n_syl", "n_let", "cls")}
    t = 0.0
    for i, (n_syl, n_let, cls) in enumerate(feats):
        eps = rng.gauss(0, WORD_JITTER_SIGMA)
        gap = PAUSE_MEDIAN_S[cls] * pscale * math.exp(rng.gauss(0, PAUSE_SIGMA)) if cls != NONE else 0.0
        is_long = 0
        if pause_after[i]:
            gap, is_long = TEST_PAUSE_S, 1
        dur = max(MIN_WORD_S, n_syl / rate * (FINAL_LENGTHEN if cls != NONE else 1.0) * math.exp(eps))
        for k, v in zip(out, (t, dur, gap, is_long, n_syl, n_let, cls)):
            out[k].append(v)
        t += dur + gap
    out.update(spans=spans, rate=rate, pause_scale=pscale)
    return out


def unit_owners(text, offsets, spans):
    """Unit (token) -> word: the word holding the unit's last non-space
    character; a whitespace-only unit belongs to the preceding word."""
    out, w = [], 0
    for a, b in offsets:
        s = text[a:b]
        last = a + len(s.rstrip()) - 1
        if last < a:
            out.append(w if out else 0)
            continue
        while last >= spans[w][1]:
            w += 1
        if last < spans[w][0]:
            raise ValueError(f"unit {a, b} falls between words")
        out.append(w)
    return out


def unit_times(owners, onset):
    """Time of each unit: its word's onset plus min(k, SUB_CAP) x SUB_STEP_S,
    k = index of the unit inside its word. Depends on onsets only, never on
    the word's own duration or the gap after it (no look-ahead)."""
    times, prev, k = [], -1, 0
    for o in owners:
        k = k + 1 if o == prev else 0
        prev = o
        times.append(onset[o] + min(k, SUB_CAP) * SUB_STEP_S)
    return times
