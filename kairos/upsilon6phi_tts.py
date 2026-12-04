# SPDX-License-Identifier: MIT
"""Υ6Φ synthetic timing: TinyStories as ARPAbet phones, timed by Kokoro-82M.

Only Kokoro's duration predictor runs (ALBERT + prosody predictor, CPU); no
decoder, no vocoder, no audio. Phonemes are fed directly (no misaki G2P, no
espeak). Design: docs/design/upsilon6phi-2026-12-03.md §4.2. Build spec §4.

Pipeline
  lexicon    MFA lexicon (modal realised pronunciation with stress) from the
             `train` split TextGrids; out-of-lexicon types through g2p_en once
  run        story -> words -> phones -> Kokoro tokens -> chunks of <= 510
             tokens cut at sentence ends -> per-token frames (25 ms) -> raw
             shards (phone frames, raw candidate gap frames per word)
  calibrate  threshold so P(gamma > 0 at a word boundary) equals the real
             training-pool rate (sub-threshold time dropped), then a monotone
             quantile map of positive gaps per mark class to the real pool
  pack       corpus in the §2 format (unit, dur_ms, gap_ms, doc_off, ...)
  lookahead  H(p+1 | p) - H(p+1 | p, d binned) on synthetic vs real speech
             (first --max-docs documents of each)
  durnoise   look-ahead gate fallback (prereg): a copy of a synthetic corpus
             with multiplicative log-normal noise on dur_ms (seeded, median kept,
             back on the 25 ms grid), named <corpus>_dn<100 sigma>
  pc4        PC4 gate (design §8): Kokoro on Control B text (phones from the
             real corpus), calibrated; P(gamma > 0) vs the training-pool rate
             and Spearman(TTS gap, real gap) at within-utterance boundaries
  probe      worker x thread layouts: tokens/s and memory per worker

Raw shards are resumable and checked: each holds n_in, first_idx, last_idx (the
story indices it was given); `run` redoes a shard whose stored range differs
from the one it would write (e.g. a partial last shard of an earlier, shorter
run); `calibrate` and `pack` refuse holes, short shards, or a total that differs
from the last `run --stories` (params.json). `pack` and `check` stream shard by
shard / document range, so the full TinyStories pool fits in RAM.

Gap rule. Every token between the last phone of word w-1 and the first phone
of word w (punctuation after w-1, the space, opening punctuation before w) is
candidate silence before w. At a chunk cut, the candidate silence before the
first word of the next chunk is the frames of the chunk-final punctuation
(as Kokoro predicts them at the end of the previous chunk) plus any opening
punctuation of the new chunk; these boundaries are flagged (`w_chunkfinal`).
<bos>/<eos> frames are never silence. Within words gamma = 0.

Vocabulary, TextGrid parsing, splits, calibration targets and real corpora
come from upsilon6phi_data. Raw Kokoro output: CACHE/tts/<split><tag>/shard_*.npz;
calibration: CACHE/calib/tts<tag>.json; corpora: CACHE/corpus/<name>/.
"""

import argparse
import collections
import json
import os
import random
import re
import sys
import time
import types
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("KAIROS_CACHE_UPSILON6PHI", Path.home() / ".cache" / "kairos" / "upsilon6phi"))
HF_HUB = CACHE / "hf" / "hub"
RUNS = Path(os.environ.get("KAIROS_RUNS_UPSILON6PHI", HERE / "runs"))

KOKORO = {"repo": "hexgrad/Kokoro-82M", "revision": "f3ff3571791e39611d31c381e3a41a3af07b4987",
          "config.json": "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f",
          "kokoro-v1_0.pth": "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4"}
VOICES = ("af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole", "af_nova",
          "af_river", "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
          "am_michael", "am_onyx", "am_puck", "am_santa", "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
          "bm_daniel", "bm_fable", "bm_george", "bm_lewis")   # all English voices of v1.0 (repo listing)
SPEED = (0.9, 1.1)
FRAME_MS = 25
MAX_TOKENS = 510                           # Kokoro context 512 minus <bos>, <eos>

# ---------------------------------------------------------------- vocabulary (spec §1, upsilon6phi_data)
import timing  # noqa: E402
import upsilon6phi_data as data  # noqa: E402
from upsilon6phi_data import MAX_DOC, PHONES, SPN, TRAIN_SETS, ZENODO, base_phone, is_initial, phone_id  # noqa: E402,F401

DATA_SEED = timing.DATA_SEED

_PID = set(PHONES)
assert len(PHONES) == 69 and data.V == 143

# ---------------------------------------------------------------- marks
from stage4p import MARKS, mark_class  # noqa: E402  (written mark after a word, Υ4Σ classes)

# ---------------------------------------------------------------- ARPAbet -> Kokoro (misaki US) tokens
VOWEL_TOK = {"AA": "ɑ", "AE": "æ", "AO": "ɔ", "AW": "W", "AY": "I", "EH": "ɛ", "EY": "A", "IH": "ɪ",
             "IY": "i", "OW": "O", "OY": "Y", "UH": "ʊ", "UW": "u"}   # misaki diphthongs: A I O W Y
CONS_TOK = {"B": "b", "CH": "ʧ", "D": "d", "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "ʤ", "K": "k",
            "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t",
            "TH": "θ", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ"}
STRESS_TOK = {"0": "", "1": "ˈ", "2": "ˌ"}


def to_tokens(p):
    """Kokoro token string of one ARPAbet phone. Stress mark before the vowel
    (misaki style); AH: ʌ stressed, ə unstressed; ER: ɜɹ stressed, əɹ unstressed."""
    if p in CONS_TOK:
        return CONS_TOK[p]
    b, s = p[:-1], p[-1]
    if b == "AH":
        v = "ʌ" if s != "0" else "ə"
    elif b == "ER":
        v = "ɜɹ" if s != "0" else "əɹ"
    else:
        v = VOWEL_TOK[b]
    return STRESS_TOK[s] + v


PHONE_TOK = {p: to_tokens(p) for p in PHONES}
TOK_PHONE = {t: p for p, t in PHONE_TOK.items()}
assert len(TOK_PHONE) == len(PHONES)          # the per-phone map is invertible


def punct_tokens(s):
    """Kokoro punctuation tokens for the non-word text around a word."""
    s = s.replace("...", "…").replace("--", "—").replace("–", "—")
    s = re.sub(r"(?<![A-Za-z0-9])-|-(?![A-Za-z0-9])", "—", s)
    return "".join(c for c in s if c in ',.!?;:—…"()“”')

# ---------------------------------------------------------------- lexicon source
def train_chapters(subsets=TRAIN_SETS):
    """Chapter dirs of the `train` split (upsilon6phi_data splits.json); never control A or B."""
    tr = data.load_splits()["train"]
    return [ZENODO / c for c in tr if c.split("/")[0] in subsets]


def _lex_chapter(d):
    c = collections.defaultdict(collections.Counter)
    for f in sorted(d.glob("*.TextGrid")):
        u = data.parse_utterance(f)
        for w, _, _, units in (u["words"] if u else []):
            if w != data.UNK and units[0][0] != SPN:
                c[w][" ".join(base_phone(i) for i, _ in units)] += 1
    return c

# ---------------------------------------------------------------- stories
def iter_stories(split, start=0, n=None):
    """(index, text) of TinyStories `split` in file order (stage1 conventions:
    segment 0 dropped, empty dropped, train stories also in valid dropped)."""
    import stage0
    from stories import STORIES, split_words
    valid_path = stage0.fetch(stage0.DATASET["repo"], stage0.DATASET["file"], stage0.DATASET["revision"],
                              stage0.DATASET["sha256"], "dataset")
    valid = [s.strip() for s in Path(valid_path).read_text(encoding="utf-8").split(stage0.SEPARATOR)][1:]
    valid = [s for s in valid if s]
    stop = None if n is None else start + n
    if split == "valid":
        for i, s in enumerate(valid[start:stop], start):
            yield i, s
        return
    import stage1
    path = stage0.fetch(stage0.DATASET["repo"], stage1.TRAIN_FILE["file"], stage0.DATASET["revision"],
                        stage1.TRAIN_FILE["sha256"], "dataset")
    vset = set(valid)
    bodies = [" ".join(split_words(b)[0].split()) for _, _, b in STORIES]
    i, first, rest = 0, True, ""
    with open(path, encoding="utf-8") as f:
        while True:
            block = f.read(1 << 24)
            segs = (rest + block).split(stage0.SEPARATOR)
            rest = segs.pop() if block else ""
            for s in segs:
                if first:
                    first = False
                    continue
                s = s.strip()
                if not s or s in vset:
                    continue
                if stop is not None and i >= stop:
                    return
                if i >= start:
                    flat = " ".join(s.split())
                    if any(b in flat for b in bodies):
                        raise SystemExit("a test story is in the training text")
                    yield i, s
                i += 1
            if not block:
                return


_WORD = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")


def tokenize(text):
    """Words of a story: [{core, lead, trail, mark, sent_end}] (lead/trail = raw punctuation)."""
    words, pend = [], ""
    for para in [p for p in text.split("\n") if p.strip()]:
        for chunk in para.split():
            ms = list(_WORD.finditer(chunk))
            if not ms:
                if words and not pend and words[-1]["para"] is False:
                    words[-1]["trail"] += chunk
                else:
                    pend += chunk
                continue
            for k, m in enumerate(ms):
                lead = (pend + chunk[:m.start()]) if k == 0 else ""
                end = ms[k + 1].start() if k + 1 < len(ms) else len(chunk)
                trail = chunk[m.end():end]
                if k + 1 < len(ms) and trail == "-":   # hyphenated compound: separate words, no mark
                    trail = ""
                words.append({"core": m.group(), "lead": lead, "trail": trail, "para": False})
                pend = ""
        if words:
            words[-1]["para"] = True
    if pend and words:
        words[-1]["trail"] += pend
    for k, w in enumerate(words):
        w["mark"] = mark_class(w["core"] + w["trail"])
        nxt = words[k + 1]["core"] if k + 1 < len(words) else None
        w["sent_end"] = nxt is None or w["para"] or (
            w["mark"] in ("period", "exclamation", "question") and (nxt[:1].isupper() or nxt[:1].isdigit()))
    return words


class Pronouncer:
    """word -> list of sub-words, each a list of ARPAbet phones (MFA lexicon, then g2p_en)."""

    def __init__(self, lex, g2p_cache):
        self.lex, self.cache, self.g2p, self.live = lex, g2p_cache, None, 0

    def __call__(self, core):
        w = core.lower()
        if w in self.lex:
            return [self.lex[w].split()]
        if w.strip("'") in self.lex:
            return [self.lex[w.strip("'")].split()]
        if w not in self.cache:
            self.live += 1
            self.cache[w] = g2p_words(w, self)
        return self.cache[w]


def g2p_words(w, holder):
    if holder.g2p is None:
        from g2p_en import G2p
        holder.g2p = G2p()
    out, cur = [], []
    for p in holder.g2p(w) + [" "]:
        if p in _PID:
            cur.append(p)
        elif p == " " and cur:
            out.append(cur)
            cur = []
    return out


def story_words(text, pron):
    """tokenize + pronounce; words with digits/numbers may expand into several."""
    out = []
    for w in tokenize(text):
        subs = [s for s in pron(w["core"]) if s]
        if not subs:      # unpronounceable: its punctuation moves to the neighbours
            if out:
                out[-1]["trail"] += w["lead"] + w["trail"]
                out[-1]["mark"] = mark_class("a" + out[-1]["trail"])
                out[-1]["sent_end"] |= w["sent_end"]
            continue
        for k, ph in enumerate(subs):
            last = k == len(subs) - 1
            out.append({"phones": ph, "lead": w["lead"] if k == 0 else "", "trail": w["trail"] if last else "",
                        "mark": w["mark"] if last else "none", "sent_end": w["sent_end"] and last})
    return out


def word_ntok(w, last):
    return len(punct_tokens(w["lead"])) + sum(len(PHONE_TOK[p]) for p in w["phones"]) + \
        len(punct_tokens(w["trail"])) + (0 if last else 1)

# ---------------------------------------------------------------- chunker
def chunk_cuts(words, max_tokens=MAX_TOKENS, sentence_ends=None):
    """Word ranges [(a, b)] of chunks <= max_tokens, cut only after sentence ends,
    packing whole sentences. A sentence longer than max_tokens is cut at the last
    comma that fits, else hard (word boundary). Returns (ranges, n_comma, n_hard)."""
    ends = sentence_ends if sentence_ends is not None else [k for k, w in enumerate(words) if w["sent_end"]]
    ends = sorted(set(ends) | {len(words) - 1})
    n = [word_ntok(w, False) for w in words]
    cum = np.concatenate([[0], np.cumsum(n)])

    def size(a, b):   # tokens of words a..b-1 as a chunk (no trailing space)
        return int(cum[b] - cum[a]) - 1

    out, a, nc, nh, e = [], 0, 0, 0, 0
    while a < len(words):
        best = None
        while e < len(ends) and size(a, ends[e] + 1) <= max_tokens:
            best = ends[e] + 1
            e += 1
        if best is None:                  # the next sentence alone does not fit
            fit = [b for b in range(a + 1, len(words) + 1) if size(a, b) <= max_tokens]
            if not fit:
                raise ValueError("a single word longer than the context")
            commas = [b for b in fit if MARKS.index(words[b - 1]["mark"]) in (1, 2, 3)]
            best = commas[-1] if commas else fit[-1]
            nc, nh = nc + bool(commas), nh + (not commas)
            while e < len(ends) and ends[e] < best:
                e += 1
        out.append((a, best))
        a = best
    return out, nc, nh


def chunk_tokens(words):
    """Token string of one chunk plus the owner of every token:
    ('L', k) lead punctuation of word k, ('P', k, j) phone j of word k,
    ('T', k) trailing punctuation, ('S', k) the space after word k."""
    toks, own = [], []
    for k, w in enumerate(words):
        for c in punct_tokens(w["lead"]):
            toks.append(c); own.append(("L", k))
        for j, p in enumerate(w["phones"]):
            for c in PHONE_TOK[p]:
                toks.append(c); own.append(("P", k, j))
        for c in punct_tokens(w["trail"]):
            toks.append(c); own.append(("T", k))
        if k + 1 < len(words):
            toks.append(" "); own.append(("S", k))
    return "".join(toks), own


def merge(words, own, frames):
    """Kokoro frames (incl. <bos>, <eos>) -> (phone frames per word, gap frames
    before each word of the chunk (word 0: its lead only), tail = frames of the
    chunk-final punctuation). sum(phones) + sum(gaps) + tail == sum(frames[1:-1])."""
    assert len(frames) == len(own) + 2
    ph = [[0] * len(w["phones"]) for w in words]
    gap, tail = [0] * len(words), 0
    for o, f in zip(own, frames[1:-1]):
        if o[0] == "P":
            ph[o[1]][o[2]] += f
        elif o[0] == "L":
            gap[o[1]] += f
        elif o[1] + 1 < len(words):       # trail or space of word k -> silence before k+1
            gap[o[1] + 1] += f
        else:
            tail += f
    return ph, gap, tail

# ---------------------------------------------------------------- Kokoro duration model
def import_kokoro():
    """kokoro.modules without kokoro/__init__ (which imports misaki G2P -> spacy, espeak).
    scipy is only used by the vocoder (istftnet.get_window): stubbed if absent."""
    if "kokoro.modules" in sys.modules:
        return sys.modules["kokoro.modules"]
    import importlib.util
    spec = importlib.util.find_spec("kokoro")
    if "kokoro" not in sys.modules or not hasattr(sys.modules["kokoro"], "KModel"):
        pkg = types.ModuleType("kokoro")
        pkg.__path__ = list(spec.submodule_search_locations)
        sys.modules["kokoro"] = pkg
    try:
        import scipy.signal  # noqa: F401
    except ImportError:
        sc, sg = types.ModuleType("scipy"), types.ModuleType("scipy.signal")

        def get_window(w, n, fftbins=True):
            assert w == "hann"
            k = np.arange(n)
            return 0.5 - 0.5 * np.cos(2 * np.pi * k / (n if fftbins else n - 1))
        sg.get_window, sc.signal = get_window, sg
        sys.modules.setdefault("scipy", sc)
        sys.modules.setdefault("scipy.signal", sg)
    import kokoro.modules
    from loguru import logger
    logger.disable("kokoro")
    return kokoro.modules


def hf_file(name):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(KOKORO["repo"], name, revision=KOKORO["revision"], cache_dir=HF_HUB)


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Durations:
    """Kokoro's duration path only: ALBERT, bert_encoder, prosody predictor
    (text_encoder, lstm, duration_proj). Same arithmetic as KModel.forward."""

    def __init__(self, check=True):
        import torch
        from transformers import AlbertConfig
        km = import_kokoro()
        cfg_path, w_path = hf_file("config.json"), hf_file("kokoro-v1_0.pth")
        if check:
            for p, n in ((cfg_path, "config.json"), (w_path, "kokoro-v1_0.pth")):
                assert sha256(p) == KOKORO[n], f"sha256 mismatch {n}"
        cfg = json.loads(Path(cfg_path).read_text())
        self.vocab = cfg["vocab"]
        self.bert = km.CustomAlbert(AlbertConfig(vocab_size=cfg["n_token"], **cfg["plbert"]))
        self.bert_encoder = torch.nn.Linear(self.bert.config.hidden_size, cfg["hidden_dim"])
        self.predictor = km.ProsodyPredictor(style_dim=cfg["style_dim"], d_hid=cfg["hidden_dim"],
                                             nlayers=cfg["n_layer"], max_dur=cfg["max_dur"], dropout=cfg["dropout"])
        sd = torch.load(w_path, map_location="cpu", weights_only=True, mmap=True)
        for key in ("bert", "bert_encoder", "predictor"):
            s = sd[key]
            if next(iter(s)).startswith("module."):
                s = {k[7:]: v for k, v in s.items()}
            getattr(self, key).load_state_dict(s, strict=True)
            getattr(self, key).eval()
        self.voices = {}

    def voice(self, name):
        import torch
        if name not in self.voices:
            self.voices[name] = torch.load(hf_file(f"voices/{name}.pt"), weights_only=True)
        return self.voices[name]

    def __call__(self, tokens, voice, speed):
        """Frames (25 ms) per token, <bos> and <eos> included."""
        import torch
        ids = [0] + [self.vocab[c] for c in tokens] + [0]
        assert len(ids) <= MAX_TOKENS + 2
        with torch.inference_mode():
            ref_s = self.voice(voice)[len(tokens) - 1]
            x = torch.LongTensor([ids])
            L = torch.LongTensor([len(ids)])
            mask = torch.arange(len(ids)).unsqueeze(0) + 1 > L.unsqueeze(1)
            d_en = self.bert_encoder(self.bert(x, attention_mask=(~mask).int())).transpose(-1, -2)
            s = ref_s[:, 128:]
            d = self.predictor.text_encoder(d_en, s, L, mask)
            h, _ = self.predictor.lstm(d)
            dur = torch.sigmoid(self.predictor.duration_proj(h)).sum(-1) / speed
            return torch.round(dur).clamp(min=1).long().view(-1).tolist()


def story_voice(split, idx):
    r = random.Random(f"{DATA_SEED}:voice:upsilon6phi:{split}:{idx}")
    return r.choice(VOICES), r.uniform(*SPEED)


def synth_story(model, words, voice, speed, cuts=None):
    """Run every chunk. Returns phone frames per word, raw gap frames before each
    word (story-first word 0), chunk-final flags, tokens, chunk ranges, forced cuts."""
    if cuts is None:
        cuts, nc, nh = chunk_cuts(words)
    else:
        nc = nh = 0
    ph, gap, cf, ntok, tail = [], [], [], 0, None
    for a, b in cuts:
        ws = words[a:b]
        toks, own = chunk_tokens(ws)
        fr = model(toks, voice, speed)
        ntok += len(fr)
        p, g, t = merge(ws, own, fr)
        if tail is None:
            g[0] = 0                   # story start: no silence before the first word
        else:
            g[0] += tail
        ph += p
        gap += g
        cf += [tail is not None] + [False] * (len(ws) - 1)
        tail = t
    return {"ph": ph, "gap": gap, "cf": cf, "ntok": ntok, "cuts": cuts, "comma_cuts": nc, "hard_cuts": nh}


def chunk_drift(model, words, voice, speed):
    """T10: move every chunk cut one sentence earlier, then one later (where the
    chunk still fits); mean |Δ| (ms) of phone durations and of gaps vs the base cuts."""
    base = synth_story(model, words, voice, speed)
    ends = [k for k, w in enumerate(words) if w["sent_end"]]
    rep = {"cuts": len(base["cuts"]) - 1}
    for name, step in (("earlier", -1), ("later", 1)):
        cuts, moved = [], 0
        bounds = [b for _, b in base["cuts"][:-1]]
        new = []
        for b in bounds:
            k = ends.index(b - 1) if (b - 1) in ends else None
            nb = ends[k + step] + 1 if k is not None and 0 <= k + step < len(ends) else b
            new.append(nb)
        prev = 0
        for nb in new + [len(words)]:
            cuts.append((prev, nb))
            prev = nb
        ok = all(a < b and sum(word_ntok(w, False) for w in words[a:b]) - 1 <= MAX_TOKENS for a, b in cuts)
        if not ok or len(base["cuts"]) == 1:
            rep[name] = None
            continue
        alt = synth_story(model, words, voice, speed, cuts)
        dp = np.abs(np.concatenate([np.subtract(x, y) for x, y in zip(alt["ph"], base["ph"])]))
        dg = np.abs(np.subtract(alt["gap"], base["gap"]))
        moved = sum(x != y for x, y in zip(new, bounds))
        rep[name] = {"moved": moved, "mean_abs_dphone_ms": float(dp.mean() * FRAME_MS),
                     "mean_abs_dgap_ms": float(dg.mean() * FRAME_MS)}
    return rep

# ---------------------------------------------------------------- workers
_W = {}


def _init_worker(threads):
    import torch
    torch.set_num_threads(threads)
    _W["threads"] = threads


def _mem():
    out = {}
    for f, keys in (("/proc/self/status", ("VmRSS", "VmHWM")), ("/proc/self/smaps_rollup", ("Pss",))):
        try:
            for line in open(f):
                k = line.split(":")[0]
                if k in keys:
                    out[k] = int(line.split()[1]) / 1024
        except OSError:
            pass
    return out


def process_stories(split, items):
    """items: [(idx, text)] -> raw arrays (one shard)."""
    model, pron = _W["model"], _W["pron"]
    S = {k: [] for k in ("s_idx", "s_voice", "s_speed", "s_nw", "s_ntok", "s_chunks", "s_comma", "s_hard")}
    unit, dur, wn, wgap, wmark, wcf, wsent = [], [], [], [], [], [], []
    t0 = time.time()
    for idx, text in items:
        words = story_words(text, pron)
        if not words:
            continue
        v, sp = story_voice(split, idx)
        r = synth_story(model, words, v, sp)
        for w, ph, g, cf in zip(words, r["ph"], r["gap"], r["cf"]):
            unit += [phone_id(p, j == 0) for j, p in enumerate(w["phones"])]
            dur += ph
            wn.append(len(ph)); wgap.append(g); wmark.append(MARKS.index(w["mark"]))
            wcf.append(cf); wsent.append(w["sent_end"])
        for k, x in zip(S, (idx, VOICES.index(v), sp, len(words), r["ntok"], len(r["cuts"]),
                            r["comma_cuts"], r["hard_cuts"])):
            S[k].append(x)
    dt = time.time() - t0
    out = {k: np.asarray(v) for k, v in S.items()}
    out.update(unit=np.asarray(unit, np.uint8), dur_fr=np.asarray(dur, np.uint16), w_n=np.asarray(wn, np.uint8),
               w_gap_fr=np.asarray(wgap, np.uint16), w_mark=np.asarray(wmark, np.uint8),
               w_chunkfinal=np.asarray(wcf, bool), w_sent_end=np.asarray(wsent, bool))
    return out, {"pid": os.getpid(), "seconds": dt, "tokens": int(sum(S["s_ntok"])), "g2p_live": pron.live, **_mem()}


def setup_parent(lex_path=None):
    """Load model, voices, lexicon in the parent before forking (shared copy-on-write).
    Parent torch uses 1 thread so no OpenMP pool exists at fork time."""
    import torch
    torch.set_num_threads(1)
    m = Durations()
    for v in VOICES:
        m.voice(v)
    lex, g2p = load_lexicon(lex_path)
    _W["model"], _W["pron"] = m, Pronouncer(lex, g2p)


def pool(workers, threads):
    import multiprocessing as mp
    assert workers * threads <= 64, "house rule: at most 64 threads"
    return mp.get_context("fork").Pool(workers, initializer=_init_worker, initargs=(threads,))

# ---------------------------------------------------------------- lexicon
def lexicon_path():
    return CACHE / "lexicon" / "mfa_train.json"


def load_lexicon(path=None):
    p = Path(path) if path else lexicon_path()
    if not p.exists():
        raise SystemExit(f"no lexicon at {p}; run `lexicon` first")
    lex = json.loads(p.read_text())["lex"]
    g = CACHE / "lexicon" / "g2p_en.json"
    return lex, (json.loads(g.read_text()) if g.exists() else {})


def cmd_lexicon(a):
    import multiprocessing as mp
    dirs = train_chapters(a.subsets)
    if a.limit_chapters:
        dirs = dirs[:a.limit_chapters]
    t0 = time.time()
    total = collections.defaultdict(collections.Counter)
    with mp.get_context("fork").Pool(a.workers) as p:
        for c in p.imap_unordered(_lex_chapter, dirs, chunksize=4):
            for w, cc in c.items():
                total[w].update(cc)
    lex = {w: sorted(c.items(), key=lambda x: (-x[1], x[0]))[0][0] for w, c in total.items()}
    out = lexicon_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"source": "Zenodo 2619474 MFA TextGrids (CC BY 4.0)", "subsets": a.subsets,
            "chapters": len(dirs), "split": "train (splits.json of upsilon6phi_data)",
            "limit_chapters": a.limit_chapters,
            "rule": "modal realised pronunciation with stress; ties -> lexicographic", "types": len(lex),
            "seconds": round(time.time() - t0, 1)}
    out.write_text(json.dumps({"meta": meta, "lex": lex}, ensure_ascii=False))
    # coverage on a story sample + g2p_en for the out-of-lexicon types of that sample
    g2p_file = CACHE / "lexicon" / "g2p_en.json"
    cache = json.loads(g2p_file.read_text()) if g2p_file.exists() else {}
    pron = Pronouncer(lex, cache)
    tok = typ = cov = 0
    seen, miss = set(), collections.Counter()
    for _, text in iter_stories(a.split, 0, a.stories):
        for w in tokenize(text):
            lw = w["core"].lower()
            tok += 1
            hit = lw in lex or lw.strip("'") in lex
            cov += hit
            if lw not in seen:
                seen.add(lw); typ += 1
            if not hit:
                miss[lw] += 1
                pron(w["core"])
    g2p_file.write_text(json.dumps(cache, ensure_ascii=False, sort_keys=True))
    meta.update(coverage_tokens=cov / max(tok, 1), story_sample=a.stories, sample_tokens=tok, sample_types=typ,
                oov_types=len(miss), g2p_cache=len(cache), top_oov=miss.most_common(25))
    out.write_text(json.dumps({"meta": meta, "lex": lex}, ensure_ascii=False))
    print(json.dumps(meta, ensure_ascii=False, indent=1))

# ---------------------------------------------------------------- run / probe
def raw_dir(split, tag=""):
    return CACHE / "tts" / f"{split}{tag}"


def shards(it, size):
    buf, k = [], 0
    for x in it:
        buf.append(x)
        if len(buf) == size:
            yield k, buf
            buf, k = [], k + 1
    if buf:
        yield k, buf


def shard_range(items):
    return {"n_in": len(items), "first_idx": int(items[0][0]), "last_idx": int(items[-1][0])}


def _run_shard(arg):
    split, k, items, path = arg
    out, info = process_stories(split, items)
    out.update({k_: np.asarray(v) for k_, v in shard_range(items).items()})
    tmp = path.with_name(f".{path.stem}.tmp.npz")          # never matches shard_*.npz
    np.savez(tmp, **out)
    os.replace(tmp, path)
    return k, info


def shard_done(path, items):
    """A shard is done only if it exists and holds exactly these input stories."""
    if not path.exists():
        return False
    try:
        z = np.load(path)
        return all(k in z.files and int(z[k]) == v for k, v in shard_range(items).items())
    except Exception:       # truncated / unreadable: redo
        return False


def cmd_run(a):
    d = raw_dir(a.split, a.tag)
    d.mkdir(parents=True, exist_ok=True)
    params = {"split": a.split, "shard_size": a.shard_size, "kokoro": KOKORO, "voices": VOICES, "speed": SPEED,
              "frame_ms": FRAME_MS, "max_tokens": MAX_TOKENS, "lexicon": str(lexicon_path()), "stories": a.stories}
    pf = d / "params.json"
    if pf.exists():
        old = json.loads(pf.read_text())
        if old["shard_size"] != a.shard_size:
            raise SystemExit(f"{d} was built with shard_size {old['shard_size']}")
    pf.write_text(json.dumps(params, indent=1))      # stories: the total that calibrate / pack expect
    setup_parent()
    todo = ((a.split, k, items, d / f"shard_{k:05d}.npz")
            for k, items in shards(iter_stories(a.split, 0, a.stories), a.shard_size)
            if not shard_done(d / f"shard_{k:05d}.npz", items))
    t0, ntok, n = time.time(), 0, 0
    with pool(a.workers, a.threads) as p:
        for k, info in p.imap_unordered(_run_shard, todo):
            ntok += info["tokens"]; n += 1
            print(f"shard {k} done ({n} this run), {ntok / (time.time() - t0):.0f} tokens/s", flush=True)


def _probe_task(arg):
    split, items = arg
    out, info = process_stories(split, items)
    return info


def cmd_probe(a):
    setup_parent()
    items = list(iter_stories("train", 0, a.stories))
    tasks = [("train", items[i:i + a.per_task]) for i in range(0, len(items), a.per_task)]
    res = []
    for lay in a.layouts:
        W, T = map(int, lay.split("x"))
        t0 = time.time()
        with pool(W, T) as p:
            infos = p.map(_probe_task, tasks, chunksize=1)
        dt = time.time() - t0
        tok = sum(i["tokens"] for i in infos)
        per = {}
        for i in infos:
            q = per.setdefault(i["pid"], {"VmHWM": 0, "Pss": 0, "VmRSS": 0})
            for k in q:
                q[k] = max(q[k], i.get(k, 0))
        r = {"layout": lay, "workers": W, "threads": T, "stories": len(items), "seconds": round(dt, 1),
             "tokens": tok, "tokens_per_s": round(tok / dt), "stories_per_s": round(len(items) / dt, 2),
             "tokens_per_s_per_worker": round(tok / dt / W),
             "rss_mb_max": round(max(v["VmHWM"] for v in per.values())),
             "pss_mb_mean": round(np.mean([v["Pss"] for v in per.values()])),
             "pss_mb_sum": round(sum(v["Pss"] for v in per.values())),
             "hours_250k": round(250_000 / (len(items) / dt) / 3600, 1),
             "hours_full_2_12M": round(2_120_000 / (len(items) / dt) / 3600, 1)}
        res.append(r)
        print(json.dumps(r), flush=True)
    parent = _mem()
    out = HERE / "runs" / a.date / "upsilon6phi"
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe_tts.json").write_text(json.dumps({"layouts": res, "parent_mem_mb": parent,
                                                    "tokens_per_story": tok / len(items),
                                                    "per_task": a.per_task, "cpu_count": os.cpu_count()}, indent=1))

# ---------------------------------------------------------------- calibration
def hash_u(a, b, salt):
    """Deterministic uniforms in [0, 1) from integer keys (splitmix64)."""
    x = (np.asarray(a, np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ (np.asarray(b, np.uint64) + np.uint64(salt))
    for s, m in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
        x = (x ^ (x >> np.uint64(s))) * np.uint64(m)
    x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / 2.0 ** 53


QPROB = (np.arange(1000) + 0.5) / 1000      # probabilities of the 1000 real quantiles


def fit_threshold(g, p):
    """theta, r: keep g > theta, and g == theta with probability r, so P(keep) = p."""
    g = np.asarray(g)
    for th in range(int(g.max()) + 1):
        above, at = np.mean(g > th), np.mean(g == th)
        if above <= p:
            return th, (float(np.clip((p - above) / at, 0, 1)) if at else 0.0)
    return int(g.max()), 0.0


def source_tables(g, cls, keep):
    """Per source class: sorted values and cumulative counts of kept gaps."""
    out = {}
    for c in np.unique(cls):
        v, n = np.unique(g[(cls == c) & keep], return_counts=True)
        if n.sum():
            out[int(c)] = {"v": v.tolist(), "c": np.cumsum(n).tolist()}
    return out


def apply_calib(g, src_cls, tgt_cls, story, word, cal):
    """Calibrated gap in ms (0 = no silence) for raw gaps g (frames)."""
    g = np.asarray(g, np.int32)
    u1 = hash_u(story, word, DATA_SEED + 1)
    u2 = hash_u(story, word, DATA_SEED + 2)
    keep = (g > cal["theta"]) | ((g == cal["theta"]) & (u1 < cal["tie_keep"]))
    q = np.zeros(len(g))
    for c in np.unique(src_cls):
        t = cal["src"].get(str(int(c))) or cal["src"]["all"]
        v, cc = np.asarray(t["v"]), np.concatenate([[0], t["c"]]) / t["c"][-1]
        m = src_cls == c
        lo = cc[np.searchsorted(v, g[m], "left")]
        hi = cc[np.searchsorted(v, g[m], "right")]
        q[m] = lo + u2[m] * (hi - lo)
    out = np.zeros(len(g))
    for c in np.unique(tgt_cls):
        m = tgt_cls == c
        rq = cal["real_q"].get(MARKS[int(c)]) or cal["real_q"]["all"]
        out[m] = np.interp(q[m], QPROB, rq)
    out = np.maximum(FRAME_MS, np.round(out / FRAME_MS) * FRAME_MS)
    return np.where(keep, np.minimum(out, 65535), 0).astype(np.uint16)


CHUNK_FINAL = len(MARKS)                     # source class of chunk-final boundaries


_SHARD = re.compile(r"shard_(\d{5})\.npz")


def shard_files(split, tag="", max_shards=None):
    """The raw shards in order, checked: numbers 0..K-1, consecutive input ranges, every shard but the
    last full, and (all shards) the total equal to params.json's `stories` when that was set.
    Returns (files, {"n_in", "last_idx"})."""
    d = raw_dir(split, tag)
    fs = sorted((f for f in d.glob("shard_*.npz") if _SHARD.fullmatch(f.name)), key=lambda f: f.name)
    if not fs:
        raise SystemExit(f"no raw shards in {d}")
    if [int(_SHARD.fullmatch(f.name).group(1)) for f in fs] != list(range(len(fs))):
        raise SystemExit(f"{d}: shard numbers are not 0..{len(fs) - 1} (an interrupted `run`?)")
    params = json.loads((d / "params.json").read_text())
    size, prev, n_in = params["shard_size"], -1, 0
    for k, f in enumerate(fs):
        z = np.load(f)
        if "n_in" not in z.files:
            raise SystemExit(f"{f} predates the shard ranges: rerun `run` (it redoes such shards)")
        r = {x: int(z[x]) for x in ("n_in", "first_idx", "last_idx")}
        if r["first_idx"] != prev + 1 or (k < len(fs) - 1 and r["n_in"] != size):
            raise SystemExit(f"{f}: input range {r} does not follow shard {k - 1} (last {prev}), shard size {size}")
        prev, n_in = r["last_idx"], n_in + r["n_in"]
    if max_shards is not None:
        fs = fs[:max_shards]
        n_in = sum(int(np.load(f)["n_in"]) for f in fs)
    elif params.get("stories") is not None and n_in != params["stories"]:
        raise SystemExit(f"{d}: {n_in} stories in the shards, the last run asked for {params['stories']}")
    return fs, {"n_in": n_in, "last_idx": int(np.load(fs[-1])["last_idx"])}


def load_raw(split, tag="", max_shards=None):
    """All (or the first max_shards) checked raw shards concatenated (one copy in RAM; for samples:
    `pack` streams instead)."""
    fs, info = shard_files(split, tag, max_shards)
    keys = [k for k in np.load(fs[0]).files if k not in ("n_in", "first_idx", "last_idx")]
    return {k: np.concatenate([np.load(f)[k] for f in fs]) for k in keys}, len(fs), info


def boundaries(raw):
    """Scorable word boundaries: (story-first flag, source class, target class, story, word-in-story) per word."""
    nw = raw["s_nw"].astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(nw)[:-1]])
    first = np.zeros(int(nw.sum()), bool)
    first[starts] = True
    story = np.repeat(raw["s_idx"].astype(np.int32), nw)
    wpos = (np.arange(len(first), dtype=np.int64) - np.repeat(starts, nw)).astype(np.int32)
    prev_mark = np.concatenate([[0], raw["w_mark"][:-1]]).astype(np.uint8)
    src = np.where(raw["w_chunkfinal"], np.uint8(CHUNK_FINAL), prev_mark)
    return first, src, prev_mark, story, wpos


def real_calib_target(name):
    """Training-pool target from upsilon6phi_data `calib` (CACHE/calib/<name>.json; computed
    in-process with data.calib_stats if the file is absent): P(gamma > 0) at word boundaries
    inside utterances, and 1000 quantiles of positive gamma per mark class (classes with
    < 50 positive gaps use the pooled distribution "all")."""
    if name.startswith("control_a"):
        raise SystemExit("never fit anything on control_a")
    p = CACHE / "calib" / f"{name}.json"
    j = json.loads(p.read_text()) if p.exists() else data.calib_stats(name)
    q, xs, ws = {}, [], []
    for m, v in j["per_mark"].items():
        if v["quantiles_ms"]:
            xs.append(np.asarray(v["quantiles_ms"])); ws.append(np.full(1000, v["n_pos"] / 1000))
            if v["n_pos"] >= 50:
                q[m] = v["quantiles_ms"]
    x, w = np.concatenate(xs), np.concatenate(ws)
    o = np.argsort(x, kind="stable")
    cw = (np.cumsum(w[o]) - w[o] / 2) / w.sum()
    q["all"] = np.interp(QPROB, cw, x[o]).tolist()
    return {"p_pos": float(j["within_utterance"]["p_gap_pos"]), "q_pos": q,
            "source": f"upsilon6phi_data calib of corpus {name}" + ("" if p.exists() else " (computed in-process)"),
            "n_pos_by_mark": {m: v["n_pos"] for m, v in j["per_mark"].items()}}


def cmd_calibrate(a):
    raw, nsh, _ = load_raw("train", a.tag, a.max_shards)
    first, src, _, story, wpos = boundaries(raw)
    g = raw["w_gap_fr"].astype(np.int64)[~first]
    src = src[~first]
    tgt = real_calib_target(a.real)
    th, r = fit_threshold(g, tgt["p_pos"])
    keep = (g > th) | ((g == th) & (hash_u(story[~first], wpos[~first], DATA_SEED + 1) < r))
    tabs = {str(k): v for k, v in source_tables(g, src, keep).items()}
    tabs["all"] = source_tables(g, np.zeros_like(src), keep)[0]
    small = [k for k, v in tabs.items() if k != "all" and v["c"][-1] < a.min_class]
    for k in small:
        del tabs[k]
    cal = {"theta": th, "tie_keep": r, "p_target": tgt["p_pos"], "p_achieved": float(keep.mean()),
           "src": tabs, "real_q": tgt["q_pos"], "real_source": tgt["source"],
           "real_n_pos_by_mark": tgt["n_pos_by_mark"], "shards": nsh, "max_shards": a.max_shards,
           "boundaries": int(len(g)), "pooled_small_classes": small,
           "raw_p_pos_by_class": {(MARKS + ("chunk_final",))[c]: float(np.mean(g[src == c] > 0))
                                  for c in np.unique(src)},
           "raw_frames_quantiles_by_class": {(MARKS + ("chunk_final",))[c]: np.quantile(
               g[src == c], [.1, .5, .9]).tolist() for c in np.unique(src)},
           "rule": "keep g>theta, g==theta with prob tie_keep; q uniform within ties of the source class "
                   "(chunk-final boundaries: own source class, target = mark class of the previous word); "
                   "gap = real quantile of the mark class at q, rounded to 25 ms, min 25 ms"}
    p = CACHE / "calib" / f"tts{a.tag}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cal))
    print(json.dumps({k: v for k, v in cal.items() if k not in ("src", "real_q")}, indent=1))

# ---------------------------------------------------------------- pack
def doc_cuts(w_n, sent_end, max_units=MAX_DOC):
    """Word ranges of documents <= max_units, cut after sentence ends (packing whole sentences)."""
    ends = sorted(set(np.flatnonzero(sent_end).tolist()) | {len(w_n) - 1})
    cum = np.concatenate([[0], np.cumsum(w_n)])
    out, a, e = [], 0, 0
    while a < len(w_n):
        best = None
        while e < len(ends) and cum[ends[e] + 1] - cum[a] <= max_units:
            best = ends[e] + 1
            e += 1
        if best is None:
            best = a + int(np.searchsorted(cum[a:] - cum[a], max_units, "right")) - 1
            while e < len(ends) and ends[e] < best:
                e += 1
        out.append((a, best))
        a = best
    return out


def cmd_pack(a):
    """Corpus in the §2 format, streamed shard by shard into preallocated .npy memmaps (a story never
    crosses a shard, and its first word has no boundary, so every shard is calibrated on its own)."""
    cal = json.loads((CACHE / "calib" / f"tts{a.tag}.json").read_text())
    fs, rinfo = shard_files(a.split, a.tag)
    plan, N, W, D = [], 0, 0, 0              # pass 1: document cuts and sizes
    for f in fs:
        z = np.load(f)
        nw, wn, se = z["s_nw"].astype(np.int64), z["w_n"], z["w_sent_end"]
        so = np.concatenate([[0], np.cumsum(nw)])
        cuts = np.asarray([(so[s_] + x, so[s_] + y, s_) for s_ in range(len(nw))
                           for x, y in doc_cuts(wn[so[s_]:so[s_ + 1]], se[so[s_]:so[s_ + 1]])], np.int64).reshape(-1, 3)
        nu = int(wn.sum(dtype=np.int64))
        plan.append((f, cuts, N, W, D, nu, len(wn)))
        N, W, D = N + nu, W + len(wn), D + len(cuts)
    name = a.name or f"tinystories_{a.split}"
    d = data.corpus_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    spec = {"unit": (np.uint8, N), "dur_ms": (np.uint16, N), "gap_ms": (np.uint16, N), "doc_off": (np.int64, D + 1),
            "doc_src": (np.uint8, D), "word_off": (np.int64, W + 1), "w_mark": (np.uint8, W), "w_doc": (np.int32, W),
            "w_chunkfinal": (np.bool_, W), "doc_story": (np.int64, D), "voice": (np.uint8, D), "speed": (np.float32, D)}
    arr = {k: np.lib.format.open_memmap(d / f"{k}.npy", "w+", t, (n,)) for k, (t, n) in spec.items()}
    tot = collections.Counter()
    for f, cuts, n0, w0, d0, nu, nwd in plan:                # pass 2
        raw = dict(np.load(f))
        first, src, tgt, story, wpos = boundaries(raw)
        gap_w = apply_calib(raw["w_gap_fr"], src, tgt, story, wpos, cal)
        doc_first = np.zeros(nwd, bool)
        doc_first[cuts[:, 0]] = True
        gap_w[doc_first] = 0
        w_uoff = np.concatenate([[0], np.cumsum(raw["w_n"], dtype=np.int64)])
        gu = np.zeros(nu, np.uint16)
        gu[w_uoff[:-1]] = gap_w
        dur = (raw["dur_fr"].astype(np.uint32) * FRAME_MS).clip(0, 65535).astype(np.uint16)
        nd = len(cuts)
        arr["unit"][n0:n0 + nu], arr["dur_ms"][n0:n0 + nu], arr["gap_ms"][n0:n0 + nu] = raw["unit"], dur, gu
        arr["word_off"][w0:w0 + nwd] = n0 + w_uoff[:-1]
        arr["w_mark"][w0:w0 + nwd], arr["w_chunkfinal"][w0:w0 + nwd] = raw["w_mark"], raw["w_chunkfinal"]
        arr["w_doc"][w0:w0 + nwd] = d0 + np.repeat(np.arange(nd, dtype=np.int32), cuts[:, 1] - cuts[:, 0])
        arr["doc_off"][d0:d0 + nd] = n0 + w_uoff[cuts[:, 0]]
        arr["doc_src"][d0:d0 + nd] = 0
        arr["doc_story"][d0:d0 + nd] = raw["s_idx"][cuts[:, 2]]
        arr["voice"][d0:d0 + nd], arr["speed"][d0:d0 + nd] = raw["s_voice"][cuts[:, 2]], raw["s_speed"][cuts[:, 2]]
        bnd = ~doc_first
        tot.update(stories=len(raw["s_nw"]), ms=int(dur.sum(dtype=np.int64)) + int(gu.sum(dtype=np.int64)),
                   bnd=int(bnd.sum()), bnd_pos=int((gap_w[bnd] > 0).sum()), cf=int(raw["w_chunkfinal"].sum()),
                   comma=int(raw["s_comma"].sum()), hard=int(raw["s_hard"].sum()))
    arr["word_off"][W], arr["doc_off"][D] = N, N
    for v in arr.values():
        v.flush()
    dl = np.diff(np.asarray(arr["doc_off"]))
    assert np.all(dl <= MAX_DOC) and np.all(dl > 0)
    del arr
    meta = {"name": name, "split": a.split, "source": "TinyStories (roneneldan/TinyStories rev f54c09fd…, "
            "CDLA-Sharing-1.0) timed by Kokoro-82M duration predictor", "kokoro": KOKORO,
            "voices": VOICES, "speed_range": SPEED, "frame_ms": FRAME_MS, "raw_shards": len(fs),
            "raw_input_stories": rinfo["n_in"], "raw_last_story_index": rinfo["last_idx"],
            "stories": tot["stories"], "documents": D, "units": N, "words": W, "hours": tot["ms"] / 3.6e6,
            "p_gap_pos_word_boundary": tot["bnd_pos"] / max(1, tot["bnd"]),
            "chunk_final_boundaries": tot["cf"], "forced_cuts": {"comma": tot["comma"], "hard": tot["hard"]},
            "calibration": {k: cal[k] for k in ("theta", "tie_keep", "p_target", "p_achieved", "real_source")},
            "variant_vocab": "spec §1 (143 ids)", "lexicon": json.loads(lexicon_path().read_text())["meta"],
            "built": date.today().isoformat(),
            "sha256": {f"{k}.npy": sha256(d / f"{k}.npy") for k in spec}}
    (d / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    data.check_corpus(data.load_corpus(name))      # the §2 contract (streamed by document ranges)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("sha256", "lexicon", "kokoro", "voices")}, indent=1))

# ---------------------------------------------------------------- look-ahead check
def load_corpus_arrays(name):
    return data.load_corpus(name)


_BASE = np.full(data.V, -1, np.int64)
for _i in range(5, data.V):
    _BASE[_i] = sorted({p.rstrip("012") for p in PHONES}).index(base_phone(_i).rstrip("012"))


def lookahead(c, bin_ms=10, cap=30, alpha=0.5, stress=False, max_docs=None):
    """dnext.py estimator: plug-in conditional cross-entropy of the next phone
    (stress removed unless stress=True), fit on the first half of the documents,
    scored on the second, add-alpha. Condition: current phone (+ word-initial flag)
    vs that plus d_i binned (round(d / bin_ms), capped). <spn> pairs skipped.
    max_docs: only the first max_docs documents (bounded RAM on the full pool)."""
    off = np.asarray(c["doc_off"][:None if max_docs is None else max_docs + 1]).astype(np.int64)
    n = int(off[-1])
    unit, dur, gap = (np.asarray(c[k][:n]).astype(t) for k, t in (("unit", np.int16), ("dur_ms", np.int32),
                                                                     ("gap_ms", np.int32)))
    nxt_ok = np.ones(len(unit), bool)
    nxt_ok[off[1:] - 1] = False                       # last unit of a document has no next
    i = np.flatnonzero(nxt_ok[:-1] & (unit[:-1] != SPN) & (unit[1:] != SPN))
    j = i + 1
    ph = (unit - 5) // 2 if stress else _BASE[unit]
    init_i, init_j = is_initial(unit[i]), is_initial(unit[j])
    d = np.minimum(np.round(dur[i] / bin_ms), cap).astype(np.int64)
    doc = np.searchsorted(off, i, "right") - 1
    train = doc < (len(off) - 1) // 2
    V = int(ph.max()) + 1
    res = {}
    for name, filt in (("word-internal next phone", ~init_j), ("word-initial, no gap", init_j & (gap[j] == 0))):
        hs = []
        for key in (ph[i] * 2 + init_i, (ph[i] * 2 + init_i) * (cap + 1) + d):
            K = int(key.max()) + 1
            tr, te = filt & train, filt & ~train
            cnt = np.zeros((K, V))
            np.add.at(cnt, (key[tr], ph[j][tr]), 1)
            p = (cnt[key[te], ph[j][te]] + alpha) / (cnt[key[te]].sum(1) + alpha * V)
            hs.append(float(-np.log(p).mean()))
        res[name] = {"n_test": int((filt & ~train).sum()), "H_p": hs[0], "H_pd": hs[1], "gain": hs[0] - hs[1]}
    return res


def cmd_lookahead(a):
    out = {}
    syn = load_corpus_arrays(a.synthetic)
    real, real_src = None, None
    if data.corpus_dir(a.real_corpus).exists():
        real, real_src = load_corpus_arrays(a.real_corpus), f"corpus {a.real_corpus}"
    for nm, c in (("synthetic:" + a.synthetic, syn), ("real:" + str(real_src), real)):
        if c is None:
            out[nm] = "pending (no real control corpus)"
            continue
        out[nm] = {f"bin{b}ms": lookahead(c, b, cap, max_docs=a.max_docs) for b, cap in ((10, 30), (25, 12))}
    out["max_docs"] = a.max_docs
    print(json.dumps(out, indent=1))
    d = RUNS / a.date / "upsilon6phi"
    d.mkdir(parents=True, exist_ok=True)
    (d / a.out).write_text(json.dumps(out, indent=1))

# ---------------------------------------------------------------- PC4 (design §8): TTS realism on Control B text
PC4_TRAIL = {"none": "", "comma": ",", "semicolon": ";", "dash": "—", "period": ".", "exclamation": "!",
             "question": "?", "other": '"'}        # one written mark per class, fed to Kokoro after the word
assert all(mark_class("a" + t) == m for m, t in PC4_TRAIL.items())
PC4_GATE = {"max_abs_dp": 0.04, "min_spearman": 0.4}


def pc4_words(c, k):
    """Kokoro words of real document k: phones from the corpus units (no G2P), the class's mark after the
    word (w_mark), sentence ends at . ! ? and at utterance ends; <spn> words are left out.
    Returns (words, index of the real word for each)."""
    wd, wo = np.asarray(c["w_doc"]), c["word_off"]
    w0, w1 = int(np.searchsorted(wd, k, "left")), int(np.searchsorted(wd, k, "right"))
    out, idx = [], []
    for j in range(w0, w1):
        u = np.asarray(c["unit"][wo[j]:wo[j + 1]])
        if u[0] == SPN:
            continue
        m = MARKS[int(c["w_mark"][j])]
        out.append({"phones": [base_phone(int(x)) for x in u], "lead": "", "trail": PC4_TRAIL[m], "mark": m,
                    "sent_end": m in ("period", "exclamation", "question") or bool(c["w_utt_end"][j]) or j == w1 - 1})
        idx.append(j)
    return out, idx


def _pc4_task(arg):
    k, words = arg
    v, sp = story_voice("pc4", k)
    r = synth_story(_W["model"], words, v, sp)
    return k, r["gap"], r["cf"]


def rank_avg(x):
    """Ranks 1..n, ties averaged."""
    x = np.asarray(x, np.float64)
    o = np.argsort(x, kind="stable")
    _, first, cnt = np.unique(x[o], return_index=True, return_counts=True)
    r = np.empty(len(x))
    r[o] = np.repeat(first + (cnt + 1) / 2, cnt)
    return r


def spearman(x, y):
    return float(np.corrcoef(rank_avg(x), rank_avg(y))[0, 1])


def pc4_pairs(c, docs, synth, cal):
    """Within-utterance word boundaries of the given documents (both words pronounced, neighbours in the
    real corpus): real gap (ms) and calibrated TTS gap (ms). synth: {doc: (raw gap frames, chunk-final)}."""
    wo, gap_ms, ue, wm = c["word_off"], c["gap_ms"], np.asarray(c["w_utt_end"]), np.asarray(c["w_mark"])
    real, g, srcc, tgt, story, wpos = [], [], [], [], [], []
    for k, idx in docs.items():
        graw, cf = synth[k]
        for t in range(1, len(idx)):
            j = idx[t]
            if idx[t - 1] != j - 1 or ue[j - 1]:
                continue
            real.append(int(gap_ms[wo[j]]))
            g.append(graw[t]); tgt.append(wm[j - 1]); srcc.append(CHUNK_FINAL if cf[t] else wm[j - 1])
            story.append(k); wpos.append(t)
    tts = apply_calib(np.asarray(g), np.asarray(srcc), np.asarray(tgt), np.asarray(story), np.asarray(wpos), cal)
    return np.asarray(real), tts.astype(np.int64), np.asarray(srcc) == CHUNK_FINAL


def pc4_report(real, tts, cf, cal):
    p_tts, p_real = float((tts > 0).mean()), float((real > 0).mean())
    rho = spearman(tts, real)
    dp = p_tts - cal["p_target"]
    return {"boundaries": int(len(real)), "chunk_final": int(cf.sum()), "p_gap_pos_tts": p_tts,
            "p_gap_pos_training_pool": cal["p_target"], "p_gap_pos_real_control": p_real, "d_p": dp,
            "spearman_tts_vs_real": rho, "spearman_without_chunk_final": spearman(tts[~cf], real[~cf]),
            "gate": PC4_GATE, "passes_p": abs(dp) <= PC4_GATE["max_abs_dp"],
            "passes_spearman": rho >= PC4_GATE["min_spearman"],
            "passes": abs(dp) <= PC4_GATE["max_abs_dp"] and rho >= PC4_GATE["min_spearman"]}


def cmd_pc4(a):
    cal = json.loads((CACHE / "calib" / f"tts{a.tag}.json").read_text())
    c = data.load_corpus(a.real_corpus)
    D = len(c["doc_off"]) - 1
    pick = sorted(np.random.default_rng(DATA_SEED).choice(D, min(a.docs, D), replace=False).tolist())
    words = {k: pc4_words(c, k) for k in pick}
    setup_parent()
    t0 = time.time()
    with pool(a.workers, a.threads) as p:
        synth = {k: (g, cf) for k, g, cf in p.imap_unordered(_pc4_task, [(k, words[k][0]) for k in pick])}
    real, tts, cf = pc4_pairs(c, {k: words[k][1] for k in pick}, synth, cal)
    rep = {"corpus": a.real_corpus, "documents": pick, "calibration": f"calib/tts{a.tag}.json",
           "voice_rule": "story_voice('pc4', document index)", **pc4_report(real, tts, cf, cal),
           "seconds": round(time.time() - t0, 1)}
    d = RUNS / a.date / "upsilon6phi"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"pc4{a.tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "documents"}, indent=1))

# ---------------------------------------------------------------- install check
def cmd_install_check(a):
    from importlib import metadata
    rep = {"packages": {p: metadata.version(p) for p in ("kokoro", "misaki", "loguru", "g2p-en", "torch",
                                                         "transformers")}}
    for bad in ("espeakng-loader", "phonemizer", "phonemizer-fork", "spacy"):
        try:
            metadata.version(bad)
            rep.setdefault("unwanted_installed", []).append(bad)
        except metadata.PackageNotFoundError:
            pass
    m = Durations()
    miss = sorted({c for t in PHONE_TOK.values() for c in t} - set(m.vocab))
    rep["mapping_symbols_missing_in_vocab"] = miss
    rep["voices"] = len(VOICES)
    try:
        from huggingface_hub import list_repo_files
        fs = list_repo_files(KOKORO["repo"], revision=KOKORO["revision"])
        rep["voices_match_repo"] = sorted(f[7:-3] for f in fs if f.startswith("voices/") and f[7:9] in
                                          ("af", "am", "bf", "bm")) == sorted(VOICES)
    except Exception as e:   # offline
        rep["voices_match_repo"] = f"not checked: {e!r}"
    # reference: Kokoro's own KModel.forward on the same tokens
    import torch
    from kokoro.model import KModel
    km = KModel(config=hf_file("config.json"), model=hf_file("kokoro-v1_0.pth")).eval()
    words = story_words("Once upon a time, there was a little girl named Lily. She loved to play!",
                        Pronouncer(*load_lexicon()))
    toks, own = chunk_tokens(words)
    ref = km(toks, m.voice("af_heart")[len(toks) - 1], 1.0, return_output=True).pred_dur.tolist()
    mine = m(toks, "af_heart", 1.0)
    rep["durations_equal_kmodel"] = ref == mine
    rep["tokens"] = toks
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    if miss or ref != mine:
        sys.exit(1)


# ---------------------------------------------------------------- duration noise (prereg: look-ahead gate fallback)
NOISE_SIGMAS = (0.1, 0.2, 0.3, 0.5)     # prereg: the smallest that brings R_la <= 2, else 0.5


def noise_name(name, sigma):
    return f"{name}_dn{round(sigma * 100):02d}"


def noise_rng(split, sigma):
    """Seeded like the variants (spec §3.7 string form), via numpy for 141 M draws."""
    import hashlib
    h = hashlib.sha256(f"{DATA_SEED}:durnoise6phi:{split}:{sigma:g}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def noisy_durations(d, sigma, rng, grid=25, lo=25):
    """d * exp(sigma * N(0, 1)) (median kept), rounded to the grid (halves up), at least lo,
    at most the largest grid multiple that fits uint16."""
    m = np.exp(sigma * rng.standard_normal(len(d)))
    q = grid * np.floor(np.asarray(d, np.float64) * m / grid + 0.5)
    return np.clip(q, lo, 65535 // grid * grid).astype(np.uint16)


def cmd_durnoise(a):
    import shutil
    src = data.corpus_dir(a.synthetic)
    out = data.corpus_dir(noise_name(a.synthetic, a.sigma))
    if (out / "meta.json").exists():
        print("exists", out.name)
        return
    meta = json.loads((src / "meta.json").read_text())
    assert not meta.get("variants"), "synthetic corpora have no variants"
    assert not np.load(src / "doc_src.npy").any(), "duration noise is for synthetic (source 0) corpora only"
    grid, lo = data.GRID_OF_SRC[0]
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for p in sorted(src.glob("*.npy")):
        if p.name != "dur_ms.npy":
            shutil.copyfile(p, tmp / p.name)          # copies, not hard links: nothing may share an inode
    dur = np.load(src / "dur_ms.npy", mmap_mode="r")
    rng = noise_rng(meta["split"], a.sigma)
    nd = np.lib.format.open_memmap(tmp / "dur_ms.npy", mode="w+", dtype=np.uint16, shape=dur.shape)
    changed, tot, CH = 0, 0, 1 << 24
    for s in range(0, len(dur), CH):
        d = np.asarray(dur[s:s + CH])
        q = noisy_durations(d, a.sigma, rng, grid, lo)
        nd[s:s + CH] = q
        changed += int((q != d).sum())
        tot += int(q.sum(dtype=np.int64))
    nd.flush()
    del nd
    gap = np.load(src / "gap_ms.npy", mmap_mode="r")
    meta.update(name=out.name, hours=(tot + int(gap.sum(dtype=np.int64))) / 3.6e6,
                duration_noise={"from": a.synthetic, "sigma": a.sigma, "rule": "dur * exp(sigma * N(0,1)), "
                                "rounded to the 25 ms grid (halves up), min 25 ms; gaps unchanged",
                                "rng": f"numpy default_rng(sha256('{DATA_SEED}:durnoise6phi:{meta['split']}:{a.sigma:g}')[:8])",
                                "changed_durations": changed, "units": len(dur),
                                "why": "look-ahead gate failed (prereg, runs/2026-12-03/upsilon6phi)"})
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    tmp.rename(out)
    print(out.name, json.dumps(meta["duration_noise"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["install-check", "lexicon", "probe", "run", "calibrate", "pack", "lookahead", "pc4", "durnoise"])
    p.add_argument("--split", default="train", choices=["train", "valid"])
    p.add_argument("--stories", type=int, default=None)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--shard-size", type=int, default=1000)
    p.add_argument("--tag", default="", help="suffix of the raw/calib dirs (dev runs)")
    p.add_argument("--name", default=None, help="corpus name for pack")
    p.add_argument("--subsets", nargs="+", default=list(TRAIN_SETS))
    p.add_argument("--limit-chapters", type=int, default=0)
    p.add_argument("--layouts", nargs="+", default=["16x4", "32x2", "8x8"])
    p.add_argument("--per-task", type=int, default=4)
    p.add_argument("--max-shards", type=int, default=None, help="calibrate: default 300 shards (a sample)")
    p.add_argument("--max-docs", type=int, default=100_000, help="lookahead: first N documents of each corpus")
    p.add_argument("--docs", type=int, default=200, help="pc4: documents of the real corpus (seeded sample)")
    p.add_argument("--min-class", type=int, default=200)
    p.add_argument("--real", default="train", help="real corpus whose calib statistics are the target")
    p.add_argument("--synthetic", default="tinystories_train")
    p.add_argument("--real-corpus", dest="real_corpus", default="control_b", help="lookahead, pc4")
    p.add_argument("--date", default=date.today().isoformat())
    p.add_argument("--out", default="lookahead_tts.json", help="lookahead: output file in the run dir")
    p.add_argument("--sigma", type=float, default=None, help="durnoise: one of NOISE_SIGMAS")
    a = p.parse_args()
    if a.command == "durnoise" and a.sigma not in NOISE_SIGMAS:
        p.error(f"--sigma must be one of {NOISE_SIGMAS}")
    if a.command == "lexicon" and a.stories is None:
        a.stories = 20_000
    if a.command == "probe" and a.stories is None:
        a.stories = 300
    if a.command == "calibrate" and a.max_shards is None:
        a.max_shards = 300
    {"install-check": cmd_install_check, "lexicon": cmd_lexicon, "probe": cmd_probe, "run": cmd_run,
     "calibrate": cmd_calibrate, "pack": cmd_pack, "lookahead": cmd_lookahead, "pc4": cmd_pc4, "durnoise": cmd_durnoise}[a.command](a)


if __name__ == "__main__":
    main()
