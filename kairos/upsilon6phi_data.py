# SPDX-License-Identifier: MIT
"""Υ6Φ real data: LibriSpeech phones with their real durations and silences.

Source: the Montreal Forced Aligner TextGrids of LibriSpeech (Lugosch 2019,
Zenodo 2619474, CC BY 4.0), word and phone tiers. Punctuation comes from
LibriSpeech-PC (stage4p.read_pc) and is used only for the strata of the
nulls; the model never sees it.

Units (one per phone): ARPAbet with stress (69 symbols), each in a
word-initial and a word-internal form, plus <spn> for a whole spoken-noise /
out-of-vocabulary word. V = 143 (ids below).

Corpus format (SPEC §2): CACHE/corpus/<name>/{unit,dur_ms,gap_ms,doc_off,doc_src}.npy,
real corpora also word_off, w_mark, w_utt_end, w_doc (plus doc_chap, doc_spk),
meta.json. Arm variants are gap_ms.<variant>.npy / dur_ms.<variant>.npy.
Onsets: t_0 = 0, t_i = t_{i-1} + d_{i-1} + gamma_i, within a document.

Matching: an utterance is used only if its PC text maps one to one onto the
aligned words (stage4p.display_words, as Υ4Σ); a "<unk>" word of the aligner
matches any PC token and apostrophe parts are merged (match_pc; the strict
display_words rule on the Zenodo words would drop 716 control_a utterances).
control_a is in addition restricted to the Υ4Σ set (design §4.3: "the 10,423
PC-matched utterances of Υ4Σ"): `splits` stores those ids (the stage4p.load_split
rule on the stage1b alignments) and `build` treats any other control_a
utterance as unused (match_pc alone admits 8 more: 10,431). Unused utterances
break a chapter into runs; a run is one clock (between utterances: trailing +
leading silence, flagged by w_utt_end) and is cut into documents of at most
1022 units.

Splits (design §4.3): control_a = dev+test; control_b = whole speakers of
train-other-500 (about 100 h); train = the rest of train-*, minus every
chapter whose book is in control_a or control_b and every chapter of a
control_b speaker. control_b is book-disjoint from train only (123 of its
chapters share a book with control_a; reported in splits.json; open decision).

V-womb classes: 10 per word position (CLASSES) + the 5 specials = 25; the
design's "12 x 2" counts the same list wrongly (its own list has 10 groups).

Variant RNG (spec §3.7): random.Random(f"{DATA_SEED}:{kind}6phi:{split}:{seed}"),
split = the corpus's meta["split"] (the corpus name for corpora without one).

Subcommands: splits, build, variants, calib, stats, check.
Design: docs/design/upsilon6phi-2026-12-03.md.
"""

import argparse
import datetime
import json
import math
import multiprocessing
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

import stage0
import stage1b
import stage4p
import timing

HERE = Path(__file__).resolve().parent
STAGE = "upsilon6phi"
CACHE = Path(os.environ.get("KAIROS_CACHE_UPSILON6PHI", Path.home() / ".cache" / "kairos" / "upsilon6phi"))
ZENODO = Path(os.environ.get("KAIROS_ZENODO_ALIGN", Path.home() / ".cache" / "kairos" / "stage5" / "zenodo" / "x"))
META_DIR = CACHE / "meta" / "LibriSpeech"
ZENODO_SOURCE = {"name": "LibriSpeech MFA alignments (Lugosch 2019)", "doi": "10.5281/zenodo.2619474",
                 "file": "librispeech_alignments.zip",
                 "sha256": "6ac1d003cf54dbf7968adc8f3a0ce59e0345d8458847477bb70d57f49c577b16", "license": "CC BY 4.0"}
META_SOURCE = {"name": "LibriSpeech raw metadata (CHAPTERS/BOOKS/SPEAKERS.TXT)", "url": "https://www.openslr.org/12/",
               "file": "raw-metadata.tar.gz",
               "sha256": "0515c9b9eb7b25b5f102942cef65aa8b532b47cb17edf85dd90e255cb4fbe20d", "license": "CC BY 4.0"}

# ---------------------------------------------------------------- units

VOWELS = ("AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW")
CONSONANTS = ("B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH",
              "T", "TH", "V", "W", "Y", "Z", "ZH")
PHONES = tuple(sorted([v + s for v in VOWELS for s in "012"] + list(CONSONANTS)))
PAD, BOS_SYN, BOS_REAL, EOS, SPN = range(5)
SPECIALS = ("<pad>", "<bos_syn>", "<bos_real>", "<eos>", "<spn>")
V = 5 + 2 * len(PHONES)
_PIDX = {p: k for k, p in enumerate(PHONES)}


def phone_id(p, initial):
    return 5 + 2 * _PIDX[p] + (0 if initial else 1)


def is_initial(i):
    """Works on ints and numpy arrays. <spn> is always word-initial."""
    return (i == SPN) | ((i >= 5) & ((i - 5) % 2 == 0))


def base_phone(i):
    return SPECIALS[i] if i < 5 else PHONES[(i - 5) // 2]


def unit_name(i):
    return SPECIALS[i] if i < 5 else ("^" if is_initial(i) else "") + base_phone(i)


VOCAB = tuple(unit_name(i) for i in range(V))     # the single vocabulary of Υ6Φ (spec §1)
IS_VOWEL = np.array([i >= 5 and base_phone(i)[-1].isdigit() for i in range(V)])
IS_INITIAL = np.array([bool(is_initial(i)) for i in range(V)])

# Coarse phone classes of the V-womb family (design §5): per word position, plus the specials
# (each its own class). ER vowels go with the vowels by stress.
MANNER = {**{c: "stop" for c in ("B", "D", "G", "K", "P", "T")}, **{c: "affricate" for c in ("CH", "JH")},
          **{c: "fricative" for c in ("DH", "F", "S", "SH", "TH", "V", "Z", "ZH")},
          **{c: "nasal" for c in ("M", "N", "NG")}, "L": "liquid", "R": "liquid", "W": "glide", "Y": "glide",
          "HH": "HH"}
CLASSES = ("vowel0", "vowel1", "vowel2", "stop", "fricative", "affricate", "nasal", "liquid", "glide", "HH")


def phone_class(p):
    return "vowel" + p[-1] if p[-1].isdigit() else MANNER[p]


N_CLASS = 5 + 2 * len(CLASSES)
CLASS_OF = np.array([i if i < 5 else 5 + 2 * CLASSES.index(phone_class(base_phone(i))) + (0 if is_initial(i) else 1)
                     for i in range(V)], np.int64)
CLASS_NAMES = SPECIALS + tuple(("^" if k == 0 else "") + c for c in CLASSES for k in (0, 1))

# ---------------------------------------------------------------- constants

MAX_DOC = 1022              # units per document (the model adds bos/eos: rows of 1024)
SILENCE = {"", "sil", "sp"}
UNK = "<unk>"
SPLITS = ("control_a", "control_b", "train")
CONTROL_A_SETS = stage1b.VALID_SETS
TRAIN_SETS = stage1b.TRAIN_SETS
CONTROL_B_SET = "train-other-500"
CONTROL_B_HOURS = 100.0
GRID_MS, MIN_MS = 10, 30    # MFA grid and minimum phone duration (real data)
MARKS = stage4p.MARKS
N_STRATA = 2 * len(MARKS)   # (mark after the previous word) x (utterance change)
SEEDS = (0, 1, 2)
JOINT = ("shuffled", "strat", "stratB")
KINDS = JOINT + ("gstrat", "dshuf")
PLANTED_F = 0.7             # planted fraction: about 0.0067 nat/word on train_lim40 (6 h; `stats --planted`); re-check on full train
CALIB_Q = (np.arange(1000) + 0.5) / 1000
FILES = ("unit", "dur_ms", "gap_ms", "doc_off", "doc_src", "word_off", "w_mark", "w_utt_end", "w_doc",
         "doc_chap", "doc_spk")
EXTRA_FILES = ("w_chunkfinal", "doc_story", "voice", "speed")      # synthetic corpora (upsilon6phi_tts pack)


def corpus_dir(name):
    return CACHE / "corpus" / name


def out_dir(date):
    d = HERE / "runs" / date / STAGE
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- parsing

_TIER = re.compile(r'item \[\d+\]:')
_IV = re.compile(r'xmin = ([-\d.]+)\s+xmax = ([-\d.]+)\s+text = "(.*)"')


def read_textgrid(path):
    """(words, phones, xmax): tiers as [(start_ms, end_ms, text)]."""
    txt = Path(path).read_text(encoding="utf-8")
    ms = lambda x: int(round(float(x) * 1000))
    tiers = {}
    for block in _TIER.split(txt)[1:]:
        name = re.search(r'name = "(.*)"', block).group(1)
        tiers[name] = [(ms(a), ms(b), t) for a, b, t in _IV.findall(block)]
    return tiers["words"], tiers["phones"], ms(re.search(r'xmax = ([\d.]+)', txt).group(1))


def parse_utterance(path, stats=None):
    """One TextGrid -> {"words": [[text, onset_ms, end_ms, [(unit_id, dur_ms)]]], "xmax": ms}, or None.

    A word is a word-tier interval with text; its phones are the phone
    intervals inside it, stress kept. A word with an `spn` phone is one <spn>
    unit lasting the whole word. Silence inside a word (rare) is added to
    the phone before it (to the next phone if the word starts with it), so
    the phones of a word tile the word. A word without phones or whose phones
    do not line up with it makes the utterance unusable."""
    stats = Counter() if stats is None else stats
    words, phones, xmax = read_textgrid(path)
    out, pi = [], 0
    for a, b, t in words:
        if not t:
            continue
        while pi < len(phones) and phones[pi][1] <= a:
            pi += 1
        seg = []
        while pi < len(phones) and phones[pi][0] < b:
            seg.append(phones[pi])
            pi += 1
        if not seg or seg[0][0] != a or seg[-1][1] != b:
            stats["bad_phone_tiling"] += 1
            return None
        if any(p == "spn" for _, _, p in seg):
            stats["spn_words"] += 1
            out.append([t, a, b, [(SPN, b - a)]])
            continue
        units, lead = [], 0
        for s, e, p in seg:
            if p in SILENCE:
                stats["silence_inside_word"] += 1
                if units:
                    units[-1][1] += e - s
                else:
                    lead += e - s
                continue
            if p not in _PIDX:
                stats["unknown_phone"] += 1
                return None
            units.append([phone_id(p, not units), e - s + lead])
            lead = 0
        if not units:
            stats["word_without_phones"] += 1
            return None
        out.append([t, a, b, [tuple(u) for u in units]])
    if not out:
        stats["no_words"] += 1
        return None
    return {"words": out, "xmax": xmax}


def match_pc(text, aligned, stats=None):
    """Display words of the PC text mapped onto the aligned words, as
    (display words, groups of aligned-word indices), or None. As
    stage4p.display_words, plus two aligner habits: "<unk>" matches any PC
    token, and an out-of-lexicon word with an apostrophe is aligned as its
    parts ("quilter", "s"; "d", "<unk>") that together match one PC token
    ("quilter's", "d'avrigny")."""
    toks = [n for n in (stage4p.norm(t) for t in text.split()) if n]
    groups, i = [], 0
    for t in toks:
        if i >= len(aligned):
            return None
        w, parts = aligned[i], [x for x in t.split("'") if x]
        k = len(parts)
        if (w != t and k >= 2 and i + k <= len(aligned)
                and all(x == y or x == UNK for x, y in zip(aligned[i:i + k], parts))):
            groups.append(list(range(i, i + k)))
            i += k
        elif w == t or w == UNK:
            groups.append([i])
            i += 1
        else:
            return None
    if i != len(aligned):
        return None
    disp = stage4p.display_words(text, toks)
    if disp is None:
        return None
    if stats is not None:
        stats["used_with_unk"] += UNK in aligned
        stats["merged_apostrophe"] += sum(len(g) > 1 for g in groups)
    return disp, groups


def merge_words(words, groups, stats=None):
    """Join aligned words per group: one word over the whole span; a part with
    <spn> makes the whole word one <spn> unit; a later part's first phone
    becomes word-internal; silence between parts goes to the phone before it."""
    out = []
    for g in groups:
        if len(g) == 1:
            out.append(words[g[0]])
            continue
        parts = [words[j] for j in g]
        t, a, b = "".join(p[0] for p in parts), parts[0][1], parts[-1][2]
        if any(x == SPN for p in parts for x, _ in p[3]):
            out.append([t, a, b, [(SPN, b - a)]])
            continue
        units = [list(u) for u in parts[0][3]]
        for prev, p in zip(parts, parts[1:]):
            units[-1][1] += p[1] - prev[2]
            units += [[x if k else x + 1, d] for k, (x, d) in enumerate(p[3])]
        out.append([t, a, b, [tuple(u) for u in units]])
    return out


def grid_round(x, grid=GRID_MS):
    """Nearest multiple of the grid (halves up)."""
    return grid * int(math.floor(x / grid + 0.5))


def run_words(run):
    """Utterances of one run -> words on one clock:
    [units, durs, gap_before_ms, mark_index, utt_end]. The first word has gap 0;
    the first word of a later utterance gets trailing + leading silence, rounded
    to the 10 ms grid (the utterance end, xmax, is the audio length and is off the grid)."""
    out, trail = [], None
    for u, disp in run:
        prev_end = None
        for (t, a, b, units), d in zip(u["words"], disp):
            g = (a if trail is None else grid_round(trail + a)) if prev_end is None else a - prev_end
            out.append([[x for x, _ in units], [y for _, y in units], 0 if not out else g,
                        MARKS.index(stage4p.mark_class(d)), False])
            prev_end = b
        out[-1][4] = True
        trail = u["xmax"] - prev_end
    return out


def cut_docs(words, keep=MAX_DOC):
    """stage1b.segments on units: cut when the next word would overflow, or
    at an utterance boundary once more than 80% full."""
    docs, cur, n = [], [], 0
    for i, w in enumerate(words):
        boundary = i > 0 and words[i - 1][4]
        if cur and (n + len(w[0]) > keep or (boundary and n > keep * 0.8)):
            docs.append(cur)
            cur, n = [], 0
        cur.append(w)
        n += len(w[0])
    if cur:
        docs.append(cur)
    return docs


def y4s_control_a_uids(sets=CONTROL_A_SETS):
    """The Υ4Σ control-A utterances: stage4p.load_split's rule on the stage1b (Holger) alignments,
    `uid in pc and stage4p.display_words(pc[uid], aligned) is not None`."""
    uids = []
    for name in sets:
        pc = stage4p.read_pc(name)
        for path in sorted((stage1b.ALIGN / name).glob("*/*/*.alignment.txt")):
            if path.name != f"{path.parent.parent.name}-{path.parent.name}.alignment.txt":
                continue
            for uid, items in stage1b.read_chapter(path):
                aligned = [w for w, _, _ in items if w]
                if uid in pc and stage4p.display_words(pc[uid], aligned) is not None:
                    uids.append(uid)
    return sorted(uids)


def chapter_docs(subset, spk, chap, pc, stats, allowed=None):
    """Documents of one chapter (lists of words, see run_words). allowed: if not None, the only
    utterance ids that may be used (control_a: the Υ4Σ set); any other one breaks the run."""
    runs, cur = [], []
    for path in sorted((ZENODO / subset / spk / chap).glob("*.TextGrid")):
        uid = path.stem
        if not uid.startswith(f"{spk}-{chap}-"):
            stats["misnamed_files"] += 1
            continue
        stats["utterances"] += 1
        u = parse_utterance(path, stats)
        disp = None
        if u is None:
            stats["unparsed"] += 1
        elif allowed is not None and uid not in allowed:
            stats["not_in_y4s_set"] += 1
        elif uid not in pc:
            stats["not_in_pc"] += 1
        else:
            aligned = [w[0] for w in u["words"]]
            stats["aligned_not_normal"] += sum(w != UNK and stage4p.norm(w) != w for w in aligned)
            m = match_pc(pc[uid], aligned, stats)
            if m is None:
                stats["word_mismatch"] += 1
            else:
                disp, u["words"] = m[0], merge_words(u["words"], m[1])
        if disp is None:
            if cur:
                runs.append(cur)
            cur = []
            continue
        stats["used"] += 1
        cur.append((u, disp))
    if cur:
        runs.append(cur)
    docs = []
    for run in runs:
        words = run_words(run)
        if len(words) < 2:
            stats["short_runs"] += 1
            continue
        stats["runs"] += 1
        docs += cut_docs(words)
    return docs


def pack_docs(docs):
    """Documents -> flat arrays (offsets local to this list)."""
    unit, dur, gap, dl, wl, mark, ue = [], [], [], [], [], [], []
    for doc in docs:
        n = 0
        for wi, (u, d, g, m, e) in enumerate(doc):
            unit += u
            dur += d
            gap += [0 if wi == 0 else g] + [0] * (len(u) - 1)
            wl.append(len(u))
            mark.append(m)
            ue.append(e)
            n += len(u)
        assert n <= MAX_DOC
        dl.append(n)
    return {"unit": np.array(unit, np.uint8), "dur_ms": np.minimum(dur, 65535).astype(np.uint16),
            "gap_ms": np.minimum(gap, 65535).astype(np.uint16), "doc_len": np.array(dl, np.int64),
            "doc_nw": np.array([len(d) for d in docs], np.int64), "word_len": np.array(wl, np.int64),
            "w_mark": np.array(mark, np.uint8), "w_utt_end": np.array(ue, bool)}


def _chapter_job(args):
    subset, spk, chap, pc, allowed = args
    stats = Counter()
    p = pack_docs(chapter_docs(subset, spk, chap, pc, stats, allowed))
    p["chap"], p["spk"] = int(chap), int(spk)
    return p, stats


# ---------------------------------------------------------------- metadata and splits

def read_table(name, ncols):
    rows = []
    for line in (META_DIR / name).read_text(encoding="utf-8").splitlines():
        if line.startswith(";") or not line.strip():
            continue
        rows.append([x.strip() for x in line.split("|", ncols - 1)])
    return rows


def chapter_meta():
    """chapter id -> {reader, minutes, subset, book}."""
    return {r[0]: {"reader": r[1], "minutes": float(r[2]), "subset": r[3], "book": r[5]}
            for r in read_table("CHAPTERS.TXT", 8)}


def zenodo_chapters(subsets):
    return [f"{s}/{p.parent.name}/{p.name}" for s in subsets for p in sorted((ZENODO / s).glob("*/*")) if p.is_dir()]


def make_splits(cm=None, avail=None):
    """The three splits from metadata only (deterministic)."""
    cm = cm or chapter_meta()
    avail = avail or zenodo_chapters(CONTROL_A_SETS + TRAIN_SETS)
    hrs = lambda chs: round(sum(cm[c.split("/")[2]]["minutes"] for c in chs) / 60, 2)
    spk_of = lambda c: c.split("/")[1]
    book_of = lambda c: cm[c.split("/")[2]]["book"]
    a = [c for c in avail if c.split("/")[0] in CONTROL_A_SETS]
    train_all = [c for c in avail if c.split("/")[0] in TRAIN_SETS]
    pool = [c for c in train_all if c.split("/")[0] == CONTROL_B_SET]
    spk_h = Counter()
    for c in pool:
        spk_h[spk_of(c)] += cm[c.split("/")[2]]["minutes"] / 60
    order = sorted(spk_h, key=int)
    random.Random(f"{timing.DATA_SEED}:controlbupsilon6phi").shuffle(order)
    b_spk, h = [], 0.0
    for s in order:
        if h >= CONTROL_B_HOURS:
            break
        b_spk.append(s)
        h += spk_h[s]
    b_spk = set(b_spk)
    b = [c for c in train_all if spk_of(c) in b_spk]
    a_books, b_books = {book_of(c) for c in a}, {book_of(c) for c in b}
    train, removed = [], {"speaker_in_control_b": [], "book_in_control_a": [], "book_in_control_b": []}
    for c in train_all:
        if spk_of(c) in b_spk:
            if c not in b:
                removed["speaker_in_control_b"].append(c)
        elif book_of(c) in a_books:
            removed["book_in_control_a"].append(c)
        elif book_of(c) in b_books:
            removed["book_in_control_b"].append(c)
        else:
            train.append(c)
    a_spk, t_spk = {spk_of(c) for c in a}, {spk_of(c) for c in train}
    report = {
        "rule": "control_a = dev+test; control_b = whole train-other-500 speakers in the order "
                f"random.Random('{timing.DATA_SEED}:controlbupsilon6phi').shuffle(sorted ids), added while < "
                f"{CONTROL_B_HOURS} h (CHAPTERS.TXT minutes); train = train-* minus control_b, minus chapters of a "
                "control_b speaker, minus chapters whose book is in control_a or control_b (first matching reason). "
                "control_b is book-disjoint from train only, not from control_a (book_overlap).",
        "chapters": {"control_a": len(a), "control_b": len(b), "train": len(train), "train_all": len(train_all)},
        "hours_metadata": {"control_a": hrs(a), "control_b": hrs(b), "train": hrs(train), "train_all": hrs(train_all)},
        "control_b_speakers": len(b_spk),
        "removed": {k: {"chapters": len(v), "hours": hrs(v)} for k, v in removed.items()},
        "book_overlap": {
            "train_all_chapters_sharing_book_with_control_a": sum(book_of(c) in a_books for c in train_all),
            "books_control_a": len(a_books), "books_control_b": len(b_books),
            "books_control_b_also_in_control_a": len(a_books & b_books),
            "control_b_chapters_with_book_in_control_a": sum(book_of(c) in a_books for c in b)},
        "speaker_overlap_control_a_train": len(a_spk & t_spk),
    }
    return {"control_a": a, "control_b": b, "train": train, "removed": removed, "report": report}


def load_splits():
    return json.loads((CACHE / "splits.json").read_text(encoding="utf-8"))


def cmd_splits(a):
    t0 = time.time()
    s = make_splits()
    uids = y4s_control_a_uids()
    assert len(uids) == 10_423, len(uids)
    s["control_a_uids"] = uids
    s["report"]["control_a_utterances"] = {
        "rule": "the Υ4Σ set: stage4p.load_split's rule (uid in LibriSpeech-PC and stage4p.display_words(pc, "
                "aligned) is not None) on the stage1b alignments; build uses only these control_a utterances",
        "y4s_set": len(uids),
        "reviewed_counts": {"match_pc_on_zenodo": 10_431, "strict_display_words_on_zenodo": 9_707,
                            "note": "match_pc alone admits 8 utterances outside the Υ4Σ set (none missing); "
                                    "the strict rule on the Zenodo words loses 716"}}
    s["sources"] = {"alignments": ZENODO_SOURCE, "metadata": META_SOURCE}
    s["data_seed"] = timing.DATA_SEED
    CACHE.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(s, ensure_ascii=False, indent=1)
    (CACHE / "splits.json").write_text(txt, encoding="utf-8")
    (out_dir(a.date) / "splits.json").write_text(txt, encoding="utf-8")
    print(json.dumps(s["report"], ensure_ascii=False, indent=1), f"\n{time.time() - t0:.1f} s")


# ---------------------------------------------------------------- build

def build_corpus(name, chapters, workers, split=None, allowed=None):
    """Parse chapters (list of "subset/spk/chap") into CACHE/corpus/<name>/. allowed: the only
    utterance ids that may be used (control_a: the Υ4Σ set), or None."""
    t0 = time.time()
    by_subset = {}
    for c in chapters:
        s, spk, ch = c.split("/")
        by_subset.setdefault(s, []).append((spk, ch))
    jobs = []
    for s, chs in by_subset.items():
        pc, per = stage4p.read_pc(s), {}
        for uid, txt in pc.items():
            per.setdefault(uid.rsplit("-", 1)[0], {})[uid] = txt
        al = {}
        for uid in allowed or ():
            al.setdefault(uid.rsplit("-", 1)[0], set()).add(uid)
        jobs += [(s, spk, ch, per.get(f"{spk}-{ch}", {}), None if allowed is None else al.get(f"{spk}-{ch}", set()))
                 for spk, ch in chs]
    stats, parts = Counter(), []
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for p, st in pool.imap(_chapter_job, jobs, chunksize=4):
            stats.update(st)
            if len(p["doc_len"]):
                parts.append(p)
    cat = lambda k: np.concatenate([p[k] for p in parts])
    unit, dur, gap = cat("unit"), cat("dur_ms"), cat("gap_ms")
    doc_len, doc_nw, word_len = cat("doc_len"), cat("doc_nw"), cat("word_len")
    D, W = len(doc_len), len(word_len)
    arr = {"unit": unit, "dur_ms": dur, "gap_ms": gap,
           "doc_off": np.concatenate([[0], np.cumsum(doc_len)]).astype(np.int64),
           "doc_src": np.ones(D, np.uint8),
           "word_off": np.concatenate([[0], np.cumsum(word_len)]).astype(np.int64),
           "w_mark": cat("w_mark"), "w_utt_end": cat("w_utt_end"),
           "w_doc": np.repeat(np.arange(D, dtype=np.int32), doc_nw),
           "doc_chap": np.concatenate([np.full(len(p["doc_len"]), p["chap"], np.int32) for p in parts]),
           "doc_spk": np.concatenate([np.full(len(p["doc_len"]), p["spk"], np.int32) for p in parts])}
    d = corpus_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    for k, v in arr.items():
        np.save(d / f"{k}.npy", v)
    hours = (dur.sum(dtype=np.int64) + gap.sum(dtype=np.int64)) / 3.6e6
    meta = {"name": name, "split": split, "kind": "real", "source": "LibriSpeech", "grid_ms": GRID_MS, "min_ms": MIN_MS,
            "sources": {"alignments": ZENODO_SOURCE, "punctuation": stage4p.PC_SOURCE, "metadata": META_SOURCE},
            "chapters_requested": len(chapters), "chapters_with_docs": len(parts), "subsets": sorted(by_subset),
            "utterance_rule": "match_pc (stage4p.display_words + <unk> matches any token + apostrophe parts merged)"
                              + ("; restricted to the Υ4Σ control_a set (splits.json control_a_uids, 10,423; "
                                 "match_pc alone: 10,431; strict display_words on Zenodo words: 9,707)"
                                 if allowed is not None else ""),
            "counts": {"documents": D, "words": W, "units": int(len(unit)), "hours": round(hours, 3),
                       "spn_units": int((unit == SPN).sum()),
                       "max_doc_units": int(doc_len.max()) if D else 0, **dict(stats)},
            "build": {"max_doc": MAX_DOC, "workers": workers, "wall_seconds": round(time.time() - t0, 1)},
            "vocab": {"V": V, "phones": PHONES, "specials": SPECIALS}}
    meta["sha256"] = {f"{k}.npy": stage0.sha256(d / f"{k}.npy") for k in arr}
    write_meta(name, meta)
    check_corpus(load_corpus(name))
    print(name, json.dumps(meta["counts"]), flush=True)
    return meta


def write_meta(name, meta):
    (corpus_dir(name) / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def read_meta(name):
    return json.loads((corpus_dir(name) / "meta.json").read_text(encoding="utf-8"))


def fit_dur_mu(c):
    """mu[unit id] = mean ln(dur in s), per (phone, word position). Ids unseen
    fall back to the base phone mean, then to the global mean."""
    unit = np.asarray(c["unit"]).astype(np.int64)
    ld = np.log(np.asarray(c["dur_ms"]).astype(np.float64) / 1000)
    n = np.bincount(unit, minlength=V)
    s = np.bincount(unit, ld, minlength=V)
    mu = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    glob_mu = ld.mean()
    for i in range(4, V):
        if n[i] == 0:
            j = i - 1 if (i >= 5 and not is_initial(i)) else i + 1
            mu[i] = mu[j] if i >= 5 and n[j] > 0 else glob_mu
    mu[:4] = 0.0
    return mu, n


def cmd_build(a):
    splits = load_splits()
    subsets = a.subsets or (CONTROL_A_SETS + TRAIN_SETS)
    suffix = a.suffix if a.suffix is not None else (f"_lim{a.limit_chapters}" if a.limit_chapters else "")
    for split in a.splits:
        chs = [c for c in splits[split] if c.split("/")[0] in subsets]
        if a.limit_chapters:
            chs = [c for s in subsets for c in [x for x in chs if x.split("/")[0] == s][:a.limit_chapters]]
        if not chs:
            print(f"{split}: no chapters in {subsets}")
            continue
        allowed = None
        if split == "control_a":
            if "control_a_uids" not in splits:
                raise SystemExit("splits.json has no control_a_uids (the Υ4Σ set): rerun `splits`")
            allowed = set(splits["control_a_uids"])
        build_corpus(split + suffix, chs, a.workers, split, allowed)
        if split == "train":
            c = load_corpus(split + suffix)
            mu, n = fit_dur_mu(c)
            np.save(corpus_dir(split + suffix) / "dur_mu.npy", mu)
            meta = read_meta(split + suffix)
            meta["dur_mu"] = {"rule": "mean ln(dur_s) per unit id on this corpus; unseen ids: base phone, then global",
                              "mu": [round(float(x), 6) for x in mu], "count": n.tolist(),
                              "sha256": stage0.sha256(corpus_dir(split + suffix) / "dur_mu.npy")}
            write_meta(split + suffix, meta)


# ---------------------------------------------------------------- access

def load_corpus(name, variant=None, root=None):
    """Dict of read-only memmaps (+ "meta", "name", "variant", "dir"), the one
    reader of the §2 format (data, TTS and model). With a variant, gap_ms and
    dur_ms are the variant's (a variant may hold only one of them; "real" =
    none). root: a directory holding <name>/ instead of CACHE/corpus."""
    d = Path(root) / name if root else corpus_dir(name)
    c = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in FILES + EXTRA_FILES if (d / f"{k}.npy").exists()}
    variant = None if variant in (None, "", "real") else variant
    if variant:
        found = [k for k in ("gap_ms", "dur_ms") if (d / f"{k}.{variant}.npy").exists()]
        if not found:
            raise SystemExit(f"no variant {variant} in {d}")
        for k in found:
            c[k] = np.load(d / f"{k}.{variant}.npy", mmap_mode="r")
    c["meta"] = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
    c["name"], c["variant"], c["dir"] = name, variant, d
    return c


GRID_OF_SRC = {1: (GRID_MS, MIN_MS), 0: (25, 25)}     # doc_src -> (grid ms, minimum duration ms); 0 = Kokoro frames


def check_corpus(c, variants=(), chunk=20_000_000):
    """The §2 contract, checked the same way for real and synthetic corpora (raises AssertionError):
    dtypes; 0 < document length <= MAX_DOC; unit ids in [<spn>, V); gap 0 at document starts and
    inside words, word-initial ids exactly at word starts; durations on the source grid (real 10 ms
    from 30 ms, synthetic 25 ms from 25 ms; <spn> words: grid only); positive gaps on the grid;
    words inside one document. Checks the base times and every variant in `variants`.
    Streams over document ranges of about `chunk` units with uint16/uint8 arrays, so a full
    TinyStories corpus (about 1.2e9 units) is checked in a few GB."""
    dt = {"unit": np.uint8, "dur_ms": np.uint16, "gap_ms": np.uint16, "doc_off": np.int64, "doc_src": np.uint8,
          "word_off": np.int64, "w_mark": np.uint8, "w_utt_end": np.bool_, "w_doc": np.int32}
    for k, t in dt.items():
        if k in c:
            assert c[k].dtype == t, (k, c[k].dtype, t)
    unit, off, src = c["unit"], np.asarray(c["doc_off"]), np.asarray(c["doc_src"])
    N, D = len(unit), len(off) - 1
    dl = np.diff(off)
    assert off[0] == 0 and off[-1] == N and len(src) == D and (dl > 0).all() and dl.max() <= MAX_DOC, "doc_off"
    assert set(np.unique(src).tolist()) <= {0, 1}, "doc_src"
    cvs = [c] + [load_corpus(c["name"], v, c["dir"].parent) for v in variants]
    for v, cv in zip((None,) + tuple(variants), cvs):
        assert len(cv["gap_ms"]) == N and len(cv["dur_ms"]) == N, (v, "length")
    words = "word_off" in c
    if words:
        wo, wd = c["word_off"], c["w_doc"]
        W = len(wo) - 1
        assert wo[0] == 0 and wo[-1] == N and len(wd) == W and len(c["w_mark"]) == W, "word_off / w_doc / w_mark"
    gl = {s_: (np.uint16(g), np.uint16(lo)) for s_, (g, lo) in GRID_OF_SRC.items()}
    d0 = 0
    while d0 < D:
        d1 = min(D, max(d0 + 1, int(np.searchsorted(off, off[d0] + chunk, "right")) - 1))
        a, z = int(off[d0]), int(off[d1])
        u = np.asarray(unit[a:z])
        assert u.min() >= SPN and u.max() < V, "unit ids"
        doff = off[d0:d1 + 1] - a
        first = np.zeros(z - a, bool)
        first[doff[:-1]] = True
        if words:
            w0, w1 = int(np.searchsorted(wo, a)), int(np.searchsorted(wo, z))
            wos = np.asarray(wo[w0:w1 + 1]) - a
            assert wos[0] == 0 and wos[-1] == z - a, "a document starts inside a word"
            assert (np.diff(wos) > 0).all(), "word_off"
            wstart = np.zeros(z - a, bool)
            wstart[wos[:-1]] = True
            assert wstart[first].all(), "a document starts inside a word"
            assert np.array_equal(IS_INITIAL[u], wstart), "word-initial ids != word starts"
            expect = d0 + np.searchsorted(doff, wos[:-1], "right") - 1
            assert np.array_equal(np.asarray(wd[w0:w1]), expect), "w_doc"
            assert np.asarray(c["w_mark"][w0:w1]).max(initial=0) < len(MARKS), "w_mark"
        else:
            wstart = IS_INITIAL[u]
        s_u = np.repeat(src[d0:d1], dl[d0:d1])
        grid = np.where(s_u == 1, gl[1][0], gl[0][0])
        lo = np.where(s_u == 1, gl[1][1], gl[0][1])
        ph = u != SPN
        for v, cv in zip((None,) + tuple(variants), cvs):
            gap, dur = np.asarray(cv["gap_ms"][a:z]), np.asarray(cv["dur_ms"][a:z])
            assert not gap[first].any() and not gap[~wstart].any(), (v, "gap at a document start or inside a word")
            assert not (gap % grid).any(), (v, "gap off the grid")
            assert not (dur % grid).any() and (dur[ph] >= lo[ph]).all() and dur.all(), (v, "duration grid/minimum")
        d0 = d1
    return {"units": N, "documents": D, "max_doc": int(dl.max()), "variants_checked": len(variants)}


def word_index(c):
    """Per unit: word id and first-of-word flag; per word: first/last unit,
    length; per document: word offsets."""
    wo = np.asarray(c["word_off"])
    nw = len(wo) - 1
    wlen = np.diff(wo)
    wid = np.repeat(np.arange(nw, dtype=np.int64), wlen)
    first = np.zeros(int(wo[-1]), bool)
    first[wo[:-1]] = True
    doc_woff = np.searchsorted(np.asarray(c["w_doc"]), np.arange(len(c["doc_off"])), side="left").astype(np.int64)
    return {"wid": wid, "first": first, "w_first": wo[:-1], "w_last": wo[1:] - 1, "w_len": wlen, "doc_woff": doc_woff}


def strata(c, wi=None):
    """Stratum of the boundary BEFORE each word (mark class of the previous word
    x utterance change after it; 0..15), -1 for the first word of a document."""
    wi = wi or word_index(c)
    s = np.full(len(wi["w_len"]), -1, np.int16)
    ue = np.asarray(c["w_utt_end"]).astype(np.int16) if "w_utt_end" in c else 0    # synthetic: no utterances
    prev = 2 * np.asarray(c["w_mark"]).astype(np.int16) + ue
    s[1:] = prev[:-1]
    s[wi["doc_woff"][:-1]] = -1
    return s


# ---------------------------------------------------------------- variants

def rng_string(split, kind, seed):
    return f"{timing.DATA_SEED}:{kind}6phi:{split}:{seed}"      # spec §3.7


def rng_for(split, kind, seed):
    return random.Random(rng_string(split, kind, seed))


def boundary_order(bdoc, bstrat, rng):
    """Permutation of boundaries within (document, stratum), stream consumed
    document by document, strata in order of first appearance (as Υ4Σ)."""
    order = np.arange(len(bdoc))
    cuts = np.flatnonzero(np.diff(bdoc)) + 1
    for lo, hi in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [len(bdoc)]])):
        groups = {}
        for i in range(lo, hi):
            groups.setdefault(int(bstrat[i]), []).append(i)
        for g in groups.values():
            p = g[:]
            rng.shuffle(p)
            order[g] = p
    return order


def rebuild_ms(x, grid=GRID_MS, lo=MIN_MS):
    """exp(ln seconds) -> ms on the grid, at least lo."""
    return np.clip(np.rint(np.exp(x) * 1000 / grid) * grid, lo, 65535 // grid * grid)


def boundaries(c, wi, st):
    bw = np.flatnonzero(st >= 0)                     # word w; the boundary is before it
    return bw, np.asarray(c["w_doc"])[bw], st[bw]


def joint_block(c, wi, mu, bw, order, gap, dur):
    """Move (gamma_w, resid last unit of w-1, resid first unit of w if w has >= 2 units)
    from boundary order[k] to boundary k. Returns new gap, new dur and the
    number of rebuilt durations."""
    unit = np.asarray(c["unit"])
    resid = np.log(np.asarray(dur, np.float64) / 1000) - mu[unit]
    sw = bw[order]
    g2, d2 = np.array(gap), np.array(dur)
    g2[wi["w_first"][bw]] = np.asarray(gap)[wi["w_first"][sw]]
    tl, sl = wi["w_last"][bw - 1], wi["w_last"][sw - 1]
    ok = (unit[tl] != SPN) & (unit[sl] != SPN)
    d2[tl[ok]] = rebuild_ms(mu[unit[tl[ok]]] + resid[sl[ok]])
    tf, sf = wi["w_first"][bw], wi["w_first"][sw]
    ok2 = (wi["w_len"][bw] >= 2) & (wi["w_len"][sw] >= 2)
    d2[tf[ok2]] = rebuild_ms(mu[unit[tf[ok2]]] + resid[sf[ok2]])
    return g2, d2, int(ok.sum() + ok2.sum())


def plant(c, wi, bw, bdoc, bst, gap, f, rng):
    """PC2: within (document, stratum), a random fraction f of the boundaries
    with gamma > 0 get their gamma values re-assigned so that the boundaries
    before a vowel-initial word hold the largest ones (random order within
    the vowel and the consonant group). Multisets per stratum are kept."""
    unit = np.asarray(c["unit"])
    g2 = np.array(gap)
    fu = wi["w_first"][bw]
    gb = np.asarray(gap)[fu]
    vow = IS_VOWEL[unit[fu]]
    pos = np.flatnonzero(gb > 0)
    cuts = np.flatnonzero(np.diff(bdoc[pos])) + 1
    n_sel = 0
    for lo, hi in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [len(pos)]])):
        groups = {}
        for i in pos[lo:hi]:
            groups.setdefault(int(bst[i]), []).append(i)
        for g in groups.values():
            sel = [i for i in g if rng.random() < f]
            if len(sel) < 2:
                continue
            v, k = [i for i in sel if vow[i]], [i for i in sel if not vow[i]]
            rng.shuffle(v)
            rng.shuffle(k)
            vals = sorted(gb[sel].tolist(), reverse=True)
            g2[fu[v + k]] = vals
            n_sel += len(sel)
    return g2, n_sel


def dshuffle(c, dur, rng):
    """Durations permuted within unit-id classes of each document; <spn> keeps its own."""
    unit, off = np.asarray(c["unit"]), np.asarray(c["doc_off"])
    d2 = np.array(dur)
    for di in range(len(off) - 1):
        lo, hi = int(off[di]), int(off[di + 1])
        u = unit[lo:hi]
        groups = {}
        for j, x in enumerate(u.tolist()):
            if x != SPN:
                groups.setdefault(x, []).append(lo + j)
        for g in groups.values():
            p = g[:]
            rng.shuffle(p)
            d2[g] = np.asarray(dur)[p]
    return d2


def check_variant(c, wi, st, kind, gap, dur, g2, d2, slots_only=True):
    """Invariants: per (document, stratum) the multiset of boundary gamma is
    kept (per document for "shuffled"); within-word and first-of-document gamma
    stay 0; document time changes only by duration rebuilds; durations
    outside the block slots are unchanged."""
    gap, dur = np.asarray(gap), np.asarray(dur)
    bw = np.flatnonzero(st >= 0)
    fu = wi["w_first"][bw]
    assert (g2[~np.isin(np.arange(len(g2)), fu)] == 0).all(), "gamma outside word boundaries"
    key = np.asarray(c["w_doc"])[bw].astype(np.int64) * N_STRATA + (0 if kind == "shuffled" else st[bw])
    o1 = np.lexsort((gap[fu], key))
    o2 = np.lexsort((g2[fu], key))
    assert (gap[fu][o1] == g2[fu][o2]).all(), "gamma multiset per stratum changed"
    off = np.asarray(c["doc_off"])
    tg = np.add.reduceat(gap.astype(np.int64), off[:-1]) if len(off) > 1 else 0
    tg2 = np.add.reduceat(g2.astype(np.int64), off[:-1]) if len(off) > 1 else 0
    assert np.array_equal(tg, tg2), "document silence total changed"
    if kind in JOINT and slots_only:
        slot = np.zeros(len(dur), bool)
        slot[wi["w_last"][bw - 1]] = True
        slot[wi["w_first"][bw][wi["w_len"][bw] >= 2]] = True
        assert (d2[~slot] == dur[~slot]).all(), "duration outside a block slot changed"
    if kind == "dshuf":
        unit = np.asarray(c["unit"])
        k2 = np.repeat(np.arange(len(off) - 1), np.diff(off)) * V + unit
        assert np.array_equal(np.sort(dur + k2 * 70000), np.sort(d2 + k2 * 70000)), "dshuf multiset"


def load_mu(name, mu_from=None):
    src = mu_from or train_name_for(name)
    return np.load(corpus_dir(src) / "dur_mu.npy"), src


def train_name_for(name):
    """The train corpus with the same suffix (control_a_lim3 -> train_lim3)."""
    for s in SPLITS:
        if name.startswith(s):
            return "train" + name[len(s):]
    return "train"


def make_variants(name, seeds=SEEDS, kinds=KINDS, planted_f=None, mu_from=None, write=True):
    """Arm variants of a real corpus on disk (SPEC §2, §3.7); writes them next
    to it. Returns {variant: (gap, dur, info)}."""
    c = load_corpus(name)
    mu, mu_src = load_mu(name, mu_from)
    out = variants_of(c, mu, c["meta"].get("split") or name, seeds, kinds, planted_f)
    if write:
        d = corpus_dir(name)
        meta = read_meta(name)
        meta.setdefault("variants", {})
        for v, (g2, d2, info) in out.items():
            for k, x in (("gap_ms", g2), ("dur_ms", d2)):
                np.save(d / f"{k}.{v}.npy", x)
                info[f"sha256_{k}"] = stage0.sha256(d / f"{k}.{v}.npy")
            meta["variants"][v] = {**info, "dur_mu_from": mu_src}
            print(v, json.dumps({k: x for k, x in info.items() if not k.startswith("sha")}), flush=True)
        write_meta(name, meta)
    return out


def variants_of(c, mu, name, seeds=SEEDS, kinds=KINDS, planted_f=None):
    """The variants of corpus dict c (any dict with the §2 arrays); every one
    is checked by check_variant. name (the split) enters the RNG strings."""
    wi = word_index(c)
    st = strata(c, wi)
    bw, bdoc, bst = boundaries(c, wi, st)
    gap, dur = np.asarray(c["gap_ms"]), np.asarray(c["dur_ms"])
    out = {}

    def add(v, kind, g2, d2, info):
        check_variant(c, wi, st, kind, gap, dur, g2, d2)
        assert g2.dtype == np.uint16 and d2.dtype == np.uint16
        out[v] = (g2, d2, info)

    def joint(kind, seed, g, tag):
        order = boundary_order(bdoc, np.zeros_like(bst) if kind == "shuffled" else bst, rng_for(name, kind, seed))
        g2, d2, nreb = joint_block(c, wi, mu, bw, order, g, dur)
        d2 = d2.astype(np.uint16)
        moved = int((order != np.arange(len(order))).sum())
        return g2, d2, {"kind": kind, "seed": seed, "rng": rng_string(name, kind, seed),
                        "boundaries": len(order), "moved_blocks": moved, "rebuilt_durations": nreb,
                        "changed_durations": int((d2 != dur).sum()), "base": tag}

    for seed in seeds:
        for kind in kinds:
            if kind in JOINT:
                add(f"{kind}_s{seed}", kind, *joint(kind, seed, gap, "real"))
            elif kind == "gstrat":
                rng = rng_for(name, kind, seed)
                order = boundary_order(bdoc, bst, rng)
                g2 = gap.copy()
                g2[wi["w_first"][bw]] = gap[wi["w_first"][bw[order]]]
                add(f"gstrat_s{seed}", kind, g2, dur.copy(),
                    {"kind": kind, "seed": seed, "rng": rng_string(name, kind, seed)})
            elif kind == "dshuf":
                d2 = dshuffle(c, dur, rng_for(name, kind, seed))
                add(f"dshuf_s{seed}", kind, gap.copy(), d2,
                    {"kind": kind, "seed": seed, "rng": rng_string(name, kind, seed),
                     "changed_durations": int((d2 != dur).sum())})
    if planted_f is not None:
        gp, nsel = plant(c, wi, bw, bdoc, bst, gap, planted_f, rng_for(name, "planted", 0))
        info = planted_info(c, wi, st, gap, gp)
        add("planted", "planted", gp, dur.copy(), {"kind": "planted", "f": planted_f, "selected": nsel,
                                                     "rng": rng_string(name, "planted", 0), **info})
        for seed in seeds:
            g2, d2, inf = joint("strat", seed, gp, "planted")
            add(f"planted_strat_s{seed}", "strat", g2, d2, inf)
    return out


def crossfit_info(x, y, s, fold):
    """Held-out information of y about binary x given s, in nats per item:
    mean log p(x | s, y) - log p(x | s), each fitted on the other fold
    (two folds, add-0.5 smoothing). Unlike the plug-in estimate it is not
    biased upwards by many cells."""
    tot = 0.0
    for f in (0, 1):
        tr, te = fold != f, fold == f
        def logp(key):
            k = key.astype(np.int64)
            n1 = np.bincount(k[tr], x[tr], minlength=k.max() + 1)
            n = np.bincount(k[tr], minlength=k.max() + 1)
            p1 = (n1[k[te]] + 0.5) / (n[k[te]] + 1.0)
            return np.where(x[te] == 1, np.log(p1), np.log1p(-p1))
        tot += (logp(s * 64 + y) - logp(s)).sum()
    return tot / len(x)


def gamma_bins(g, s, nbins=8):
    """0 for gamma = 0, else 1..nbins by quantile of positive gamma within its stratum."""
    out = np.zeros(len(g), np.int64)
    for sv in np.unique(s):
        m = (s == sv) & (g > 0)
        if m.sum() == 0:
            continue
        edges = np.quantile(g[m], np.linspace(0, 1, nbins + 1)[1:-1])
        out[m] = 1 + np.searchsorted(edges, g[m], side="right")
    return out


def planted_info(c, wi, st, gap, gp):
    """Empirical planted information: held-out I(next word vowel-initial; binned
    gamma | stratum) on the planted corpus minus the same on the real corpus,
    per word (all words); documents split in two folds by parity. A proxy
    for the phone nats per word a model can gain from the plant."""
    unit = np.asarray(c["unit"])
    bw = np.flatnonzero(st >= 0)
    fu = wi["w_first"][bw]
    vow = IS_VOWEL[unit[fu]].astype(np.int64)
    s = st[bw].astype(np.int64)
    fold = np.asarray(c["w_doc"])[bw] % 2
    per = len(bw) / len(wi["w_len"])
    i_real = crossfit_info(vow, gamma_bins(np.asarray(gap)[fu], s), s, fold) * per
    i_pl = crossfit_info(vow, gamma_bins(gp[fu], s), s, fold) * per
    return {"info_real_nat_per_word": round(float(i_real), 6), "info_planted_nat_per_word": round(float(i_pl), 6),
            "planted_info_nat_per_word": round(float(i_pl - i_real), 6)}


def cmd_variants(a):
    for name in a.corpora:
        f = a.planted_f if (name.startswith("train") or name.startswith("control_b")) else None
        make_variants(name, tuple(a.seeds), tuple(a.kinds), f, a.mu_from)


# ---------------------------------------------------------------- calibration stats

def calib_stats(name, variant=None):
    """P(gamma > 0) at word boundaries inside utterances, per mark class 1000
    quantiles of positive gamma, delta marginal; inter-utterance boundaries
    reported apart (their gamma is constructed)."""
    if name.startswith("control_a"):
        raise SystemExit("never fit anything on control_a")
    c = load_corpus(name, variant)
    wi = word_index(c)
    st = strata(c, wi)
    bw = np.flatnonzero(st >= 0)
    g = np.asarray(c["gap_ms"])[wi["w_first"][bw]].astype(np.float64)
    s = st[bw]
    mark, ue = s // 2, (s % 2).astype(bool)
    out = {"corpus": name, "variant": variant, "boundaries": int(len(bw)),
           "within_utterance": {"boundaries": int((~ue).sum()), "p_gap_pos": float((g[~ue] > 0).mean())},
           "utterance_change": {"boundaries": int(ue.sum()), "p_gap_pos": float((g[ue] > 0).mean()) if ue.any() else None,
                                "quantiles_ms": np.quantile(g[ue], CALIB_Q).round(2).tolist() if ue.any() else None},
           "quantile_levels": "(k + 0.5) / 1000, k = 0..999", "per_mark": {}}
    for k, m in enumerate(MARKS):
        sel = (mark == k) & ~ue
        pos = g[sel & (g > 0)]
        out["per_mark"][m] = {"boundaries": int(sel.sum()), "p_gap_pos": float((g[sel] > 0).mean()) if sel.any() else None,
                              "n_pos": int(len(pos)),
                              "quantiles_ms": np.quantile(pos, CALIB_Q).round(2).tolist() if len(pos) else None}
    unit = np.asarray(c["unit"]).astype(np.int64)
    dur = np.asarray(c["dur_ms"]).astype(np.float64)
    ph = unit != SPN
    ld = np.log(dur / 1000)
    n = np.bincount(unit[ph], minlength=V)
    out["delta"] = {"units": int(ph.sum()), "quantiles_ms": np.quantile(dur[ph], CALIB_Q).round(2).tolist(),
                    "mean_ln_s_per_unit": {unit_name(i): round(float(np.bincount(unit[ph], ld[ph], V)[i] / n[i]), 5)
                                           for i in range(5, V) if n[i]},
                    "count_per_unit": {unit_name(i): int(n[i]) for i in range(5, V) if n[i]},
                    "spn_units": int((~ph).sum())}
    return out


def cmd_calib(a):
    d = CACHE / "calib"
    d.mkdir(parents=True, exist_ok=True)
    for name in a.corpora:
        out = calib_stats(name)
        p = d / f"{name}.json"
        p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        pm = {m: (v["p_gap_pos"] and round(v["p_gap_pos"], 3), v["n_pos"]) for m, v in out["per_mark"].items()}
        print(name, "P(gap>0 | within utt)", round(out["within_utterance"]["p_gap_pos"], 4), "per mark", pm,
              "->", p, flush=True)


def cmd_stats(a):
    for name in a.corpora:
        c = load_corpus(name)
        m = c["meta"]
        wi = word_index(c)
        st = strata(c, wi)
        dl = np.diff(np.asarray(c["doc_off"]))
        print(name, json.dumps(m["counts"]))
        print("  doc units: mean %.0f, min %d, max %d; words/doc %.0f; strata used %d of %d" % (
            dl.mean(), dl.min(), dl.max(), len(wi["w_len"]) / len(dl), len(np.unique(st[st >= 0])), N_STRATA))
        print("  variants:", sorted(m.get("variants", {})))
        if a.planted:
            bw, bdoc, bst = boundaries(c, wi, st)
            gap = np.asarray(c["gap_ms"])
            for f in a.planted:
                gp, nsel = plant(c, wi, bw, bdoc, bst, gap, f, rng_for(m.get("split") or name, "planted", 0))
                print(f"  planted f={f}: selected {nsel}", planted_info(c, wi, st, gap, gp))


def cmd_check(a):
    """The §2 contract on corpora (real or synthetic), base times and all their variants."""
    for name in a.corpora:
        c = load_corpus(name, root=a.root)
        vs = sorted(c["meta"].get("variants", {})) or sorted(
            {p.name.split(".")[1] for p in c["dir"].glob("*_ms.*.npy")})
        print(name, json.dumps(check_corpus(c, vs)), flush=True)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("splits")
    s.add_argument("--date", default=datetime.date.today().isoformat())
    s.set_defaults(fn=cmd_splits)
    s = sub.add_parser("build")
    s.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    s.add_argument("--subsets", nargs="+", default=None)
    s.add_argument("--limit-chapters", type=int, default=0, help="first N chapters per subset and split (development)")
    s.add_argument("--suffix", default=None, help="corpus name suffix (default _lim{N} with --limit-chapters)")
    s.add_argument("--workers", type=int, default=32)
    s.set_defaults(fn=cmd_build)
    s = sub.add_parser("variants")
    s.add_argument("--corpora", nargs="+", default=list(SPLITS))
    s.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    s.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    s.add_argument("--planted-f", type=float, default=PLANTED_F)
    s.add_argument("--mu-from", default=None, help="corpus whose dur_mu.npy to use (default the train corpus)")
    s.set_defaults(fn=cmd_variants)
    s = sub.add_parser("calib")
    s.add_argument("--corpora", nargs="+", default=["train", "control_b"])
    s.set_defaults(fn=cmd_calib)
    s = sub.add_parser("stats")
    s.add_argument("--corpora", nargs="+", default=list(SPLITS))
    s.add_argument("--planted", nargs="*", type=float, default=[], help="estimate planted information for these f")
    s.set_defaults(fn=cmd_stats)
    s = sub.add_parser("check", help="check the §2 corpus contract (any corpus, incl. synthetic)")
    s.add_argument("--corpora", nargs="+", required=True)
    s.add_argument("--root", default=None)
    s.set_defaults(fn=cmd_check)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
