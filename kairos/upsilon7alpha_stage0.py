# SPDX-License-Identifier: MIT
"""Υ7Α (upsilon7alpha), pre-step ΣΝ1 and Stage 0: the tolerance gate on the frozen Υ6Φ models.

Spec: docs/design/upsilon7alpha-protasi-v3-2026-12-05.md, §1, §2.3, §2.4, §2.5, §2.15; ΣΝ1 = Σ1 of
section Σ of docs/Ο5δ/ΚΑΙΡΟΣ Ο5δ.md. Pre-registration: runs/2026-12-05/upsilon7alpha_stage0/prereg.md
(every interpretation of the spec made here is listed there as a deviation). No audio, no SNN.
Never evaluates on Control A or on test-clean: the only corpora read are control_b (the gate subset),
train (the tuning speakers and the duration fit; never scored by an LM) and tinystories_valid (ΣΝ1).

Stage-0 detector simulation (one pipeline for every condition and both alignments):
  truth per document (MFA, 10 ms grid): unit onsets t_i (t_0 = 0), word gaps γ_i > 0 = silences
  [t_i - γ_i, t_i), end T = t_{n-1} + d_{n-1}; all in ms.
  onset stream O = onsets of units 1..n-1: + 10 ms for stops (class shift condition), + N(0, σ),
  each deleted with p_del; Binomial(n-1, p_ins) insertions uniform on (S', T').
  silence head = the silence intervals, the speech start S' = 0 and the end T', every edge + N(0, σ),
  never deleted or inserted (empty intervals dropped, overlaps merged, clipped to [S', T']).
  reconstruction: speech time f(x) = time since S' minus the silence inside; assigned units at f(event),
  unit 0 at 0, the end at f(T'); unassigned units by linear interpolation in the unit index; running max;
  each silence becomes γ of the word-initial unit (i >= 1) whose onset is nearest to the silence's speech-time
  point; if that unit has no event its onset is anchored at the point and the interpolation redone (counts:
  silence_moved = not the first unit at or after the point, silence_anchored); durations stay in speech time;
  quantised to 10 ms, durations at least 30 ms (the share raised is recorded). reconstruct() is the binding
  δ/γ conversion of SNN events for Υ7Α (prereg §3).
  oracle alignment: every kept event knows its unit; insertions are dropped.
  blind alignment: monotone DP between the events (speech time, equal times merged) and the n units
  without identities; segment cost -log p_dur(Δ) of one log-normal (primary) or of the log-normal of
  the unit's position in its word (fallback: initial, medial, final, single), a span of a units with
  a-1 deletions split equally; penalties per deletion / insertion tuned on the tuning set (F1@20 of the
  reconstructed onsets against MFA, no LM) and frozen in blind_penalties.json before the gate.
  silence anchors (binding variant "anchored", prereg §11; primary and fallback alike): each silence of the
  silence head enters the event list as a point (its speech-time point, real time = the silence end) that must
  be matched and only to a word-initial unit i >= 1; no DP step may skip a silence point; an onset event at the
  same speech time is merged into the silence point. Variant "unanchored" (smoke only) = the DP without them.

Subcommands (run under `heavy`, never two at once):
  subset   the Control B gate subset (≈ 20 h, chapters without a Control A book, RNG gateB)
  tune     tuning speakers, log-normal fits, penalty grid (primary and fallback) -> blind_penalties.json
  gate     the 24 gate evaluations (+ the single fallback if G_blind fails) -> gate.json
  curve    30 conditions x 3 LM seeds at base 0 (descriptive) -> curve.json
  sn1      ΣΝ1: RoPE pair use on the final checkpoints (+ the parity test on the Phase-1 bases) -> sn1.json
Outputs: KAIROS_RUNS_UPSILON7ALPHA (default runs/2026-12-05/upsilon7alpha_stage0/); bulky caches:
KAIROS_CACHE_UPSILON7ALPHA (default ~/.cache/kairos/upsilon7alpha/stage0). Checkpoints:
KAIROS_CKPT_UPSILON6PHI (default ~/.cache/kairos/upsilon6phi/ckpt).
"""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

import stage_upsilon6phi as S
import upsilon6phi_data as data

HERE = Path(__file__).resolve().parent
DATE = "2026-12-05"
STAGE = "upsilon7alpha_stage0"
RNG_PREFIX = "20261205:upsilon7alpha"

GRID_MS, MIN_MS = data.GRID_MS, data.MIN_MS          # 10 ms grid, 30 ms minimum (as the V training data)
SIGMAS = (5, 10, 15, 20, 40, 80)                      # ms
PS = (10, 20, 30)                                     # p_del = p_ins, %
REALISTIC = (15, 10)                                  # σ = 15 ms, p = 10% (F1@20 ≈ 0.74)
SHIFT_MS = 10                                         # class shift: onsets of the stops (closures) + 10 ms
STOPS = np.array([i >= data.SPN + 1 and data.MANNER.get(data.base_phone(i)) == "stop" for i in range(data.V)])
BASES, SEEDS = (0, 1), (0, 1, 2)
GATE_HOURS = 20.0
SMOKE_DOCS = 300                                      # eligible Control B documents outside the gate subset (smoke)
TUNE_SPEAKERS = 10
PEN_GRID = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0)   # pen_ins + pen_del (nats); only the sum matters
F1_TOL_MS = 20.0
DP_A, DP_B, DP_W = 6, 6, 64                           # max units / events per DP step, half band width
X_MIN_MS = 5.0                                        # floor of a DP segment (equal times)
BOOT = 1000
POSITIONS = ("initial", "medial", "final", "single")
BLIND_VARIANTS = ("anchored", "unanchored")
IDENTITY_MIN = 0.5                # Στεφ 5/12/2026 06:07 (prereg §11): primary decision H7.1 ∧ H7.6 only if the anchored
                                  # blind alignment in use reaches this identity accuracy on the tuning set
BLIND_VARIANT = "anchored"        # binding (Στεφ 5/12/2026 06:02, prereg §11): silence points anchor word-initial units;
                                  # "unanchored" (the §2.6 DP as first built) is for smoke comparison only
SYN_DEV, SYN_DEV_DOCS = "tinystories_valid", 2000     # synthetic dev of ΣΝ1 (as the Υ6Φ Phase-1 validation)
N_IDX, N_TIME = S.N_IDX, len(S.TIME_PERIODS)          # 24 index pairs, 8 time pairs (pair 24 = 50 ms)
FORBIDDEN_CORPORA = ("control_a", "test")


# ---------------------------------------------------------------- paths, RNG, records

def rng_string(*parts):
    return ":".join([RNG_PREFIX, *map(str, parts)])


def rng_of(s):
    """numpy Generator from an RNG string (as upsilon6phi_tts: the first 8 bytes of its sha256)."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little"))


def out_dir():
    d = Path(os.environ.get("KAIROS_RUNS_UPSILON7ALPHA", HERE / "runs" / DATE / STAGE))
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir():
    d = Path(os.environ.get("KAIROS_CACHE_UPSILON7ALPHA", Path.home() / ".cache" / "kairos" / "upsilon7alpha" / "stage0"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def ckpt_dir():
    return Path(os.environ.get("KAIROS_CKPT_UPSILON6PHI", S.CACHE / "ckpt"))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha256_json(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def guard_corpus(name):
    if any(f in name for f in FORBIDDEN_CORPORA):
        raise SystemExit(f"refused: {name} is sealed for Υ7Α Stage 0 (Control A / test-clean)")


# ---------------------------------------------------------------- corpora

def sub_corpus(c, docs, name):
    """In-memory corpus of the given documents of c (sorted), in the §2 format of upsilon6phi_data, with the
    word arrays re-indexed (w_doc -> new document index), so that evaluate / word_tables / strata work."""
    docs = np.asarray(sorted(int(k) for k in docs), np.int64)
    off, wo, wd = np.asarray(c["doc_off"]), np.asarray(c["word_off"]), np.asarray(c["w_doc"])
    parts = {k: [] for k in ("unit", "dur_ms", "gap_ms", "w_len", "w_mark", "w_utt_end")}
    doc_len, doc_nw = [], []
    for k in docs:
        a, z = int(off[k]), int(off[k + 1])
        wa, wz = np.searchsorted(wd, k, "left"), np.searchsorted(wd, k, "right")
        assert wo[wa] == a and wo[wz] == z, ("words of document", k)
        for key in ("unit", "dur_ms", "gap_ms"):
            parts[key].append(np.asarray(c[key][a:z]))
        parts["w_len"].append(np.diff(wo[wa:wz + 1]))
        parts["w_mark"].append(np.asarray(c["w_mark"][wa:wz]))
        parts["w_utt_end"].append(np.asarray(c["w_utt_end"][wa:wz]) if "w_utt_end" in c else np.zeros(wz - wa, bool))
        doc_len.append(z - a)
        doc_nw.append(wz - wa)
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    out = {"unit": cat["unit"].astype(np.uint8), "dur_ms": cat["dur_ms"].astype(np.uint16),
           "gap_ms": cat["gap_ms"].astype(np.uint16),
           "doc_off": np.concatenate([[0], np.cumsum(doc_len)]).astype(np.int64),
           "doc_src": np.asarray(c["doc_src"])[docs].astype(np.uint8),
           "word_off": np.concatenate([[0], np.cumsum(cat["w_len"])]).astype(np.int64),
           "w_mark": cat["w_mark"].astype(np.uint8), "w_utt_end": cat["w_utt_end"].astype(bool),
           "w_doc": np.repeat(np.arange(len(docs), dtype=np.int32), doc_nw)}
    for k in ("doc_chap", "doc_spk"):
        if k in c:
            out[k] = np.asarray(c[k])[docs]
    out.update({"meta": {}, "name": name, "variant": "real", "dir": Path(str(c.get("dir", ""))), "source_docs": docs})
    return out


def with_times(c, dur_ms, gap_ms, variant):
    return {**c, "dur_ms": np.asarray(dur_ms, np.uint16), "gap_ms": np.asarray(gap_ms, np.uint16), "variant": variant}


def doc_hours(c):
    off = np.asarray(c["doc_off"])
    ms = np.add.reduceat(np.asarray(c["dur_ms"], np.int64) + np.asarray(c["gap_ms"], np.int64), off[:-1])
    return ms / 3.6e6


def control_a_books(splits, cm):
    return {cm[ch.split("/")[2]]["book"] for ch in splits["control_a"]}


def select_gate_docs(doc_chap, hours, a_books, cm, target_h=GATE_HOURS, rng_str=None):
    """Documents of Control B whose chapter's book is not a Control A book, shuffled with the RNG string
    gateB and taken in that order until the total is >= target_h; returned sorted."""
    eligible = np.array([cm[str(int(ch))]["book"] not in a_books for ch in doc_chap])
    idx = np.flatnonzero(eligible)
    order = rng_of(rng_str or rng_string("gateB")).permutation(idx)
    cum = np.cumsum(hours[order])
    n = int(np.searchsorted(cum, target_h, "left")) + 1
    return np.sort(order[:min(n, len(order))]), eligible, order[n:]


def load_gate_corpus(max_docs=0):
    """The gate subset; with max_docs (smoke only) the first max_docs smoke documents instead: eligible Control B
    documents NOT in the gate subset (the permuted order after the selection), so a smoke never sees the gate."""
    s = read_json(out_dir() / "subset.json")
    c = data.load_corpus("control_b")
    assert sha256_file(Path(c["dir"]) / "unit.npy") == s["control_b_unit_sha256"], "control_b changed"
    assert sha256_json(s["docs"]) == s["docs_sha256"]
    if max_docs:
        docs = s["smoke_docs"][:max_docs]
        assert not set(docs) & set(s["docs"])
        return sub_corpus(c, docs, f"control_b_smoke{max_docs}")
    return sub_corpus(c, s["docs"], "control_b_gate")


def cmd_subset(a):
    t0 = time.time()
    c = data.load_corpus("control_b")
    splits = json.loads((S.CACHE / "splits.json").read_text())
    cm = data.chapter_meta()
    books = control_a_books(splits, cm)
    h = doc_hours(c)
    docs, eligible, rest = select_gate_docs(np.asarray(c["doc_chap"]), h, books, cm, a.hours)
    chap_b = {str(int(x)) for x in np.asarray(c["doc_chap"])}
    rec = {"id": f"{DATE}/{STAGE}/subset", "rng": rng_string("gateB"), "target_hours": a.hours,
           "rule": "documents of control_b whose chapter's book (CHAPTERS.TXT) is not the book of any control_a "
                   "chapter (splits.json); permuted with the RNG string; taken in that order until the sum of "
                   "(durations + gaps) >= target; kept in corpus order",
           "control_b": {"documents": len(h), "hours": round(float(h.sum()), 3),
                         "chapters": len(chap_b), "chapters_with_control_a_book":
                             sum(cm[ch]["book"] in books for ch in chap_b)},
           "eligible": {"documents": int(eligible.sum()), "hours": round(float(h[eligible].sum()), 3)},
           "selected": {"documents": len(docs), "hours": round(float(h[docs].sum()), 3),
                        "units": int(sum(int(c["doc_off"][k + 1] - c["doc_off"][k]) for k in docs)),
                        "chapters": len({int(c["doc_chap"][k]) for k in docs}),
                        "speakers": len({int(c["doc_spk"][k]) for k in docs})},
           "docs": [int(k) for k in docs], "docs_sha256": sha256_json([int(k) for k in docs]),
           "smoke_docs": [int(k) for k in rest[:SMOKE_DOCS]],
           "smoke_rule": f"the next {SMOKE_DOCS} eligible documents in the permuted order (not in the gate subset); "
                         "used only by --max-docs smoke runs",
           "control_b_unit_sha256": sha256_file(Path(c["dir"]) / "unit.npy"),
           "wall_seconds": round(time.time() - t0, 1)}
    write_json(out_dir() / "subset.json", rec)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("docs", "smoke_docs")}, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- conditions

def cond_name(sigma, p):
    return f"n{sigma}_p{p}"


def conditions():
    """The 30 conditions of §2.4: (name, corruption, alignment). Corruption = (σ ms, p %, class shift ms)."""
    out = [(cond_name(s, 0), (s, 0, 0), "oracle") for s in SIGMAS]
    out += [(cond_name(0, p), (0, p, 0), "oracle") for p in PS]
    out += [(cond_name(s, p), (s, p, 0), "oracle") for s in SIGMAS for p in PS]
    out += [(f"cls{SHIFT_MS}", (0, 0, SHIFT_MS), "oracle")]
    out += [("blind:" + cond_name(0, 0), (0, 0, 0), "blind"),
            ("blind:" + cond_name(*REALISTIC), (REALISTIC[0], REALISTIC[1], 0), "blind")]
    assert len(out) == 30 and len({n for n, _, _ in out}) == 30
    return out


def corruption_key(corr):
    s, p, sh = corr
    return f"cls{sh}" if sh else cond_name(s, p)


# ---------------------------------------------------------------- detector simulation

def doc_truth(c, k):
    a, z = int(c["doc_off"][k]), int(c["doc_off"][k + 1])
    u = np.asarray(c["unit"][a:z]).astype(np.int64)
    d = np.asarray(c["dur_ms"][a:z]).astype(np.float64)
    g = np.asarray(c["gap_ms"][a:z]).astype(np.float64)
    g[0] = 0.0
    t = np.concatenate([[0.0], np.cumsum(d[:-1] + g[1:])])
    init = data.IS_INITIAL[u].copy()
    init[0] = True
    return {"unit": u, "dur": d, "gap": g, "t": t, "T": float(t[-1] + d[-1]), "initial": init}


def corrupt(tr, corr, rng):
    """One draw of the detector outputs for one document (see the module docstring). Times in ms."""
    sigma, p, shift = corr
    n = len(tr["unit"])
    nz = (lambda m: rng.normal(0.0, sigma, m)) if sigma else (lambda m: np.zeros(m))
    on = tr["t"][1:] + np.where(STOPS[tr["unit"][1:]], float(shift), 0.0) + nz(n - 1)
    keep = rng.random(n - 1) >= p / 100.0 if p else np.ones(n - 1, bool)
    start, end = nz(1)[0], tr["T"] + nz(1)[0]
    gi = np.flatnonzero(tr["gap"] > 0)
    sil_a = tr["t"][gi] - tr["gap"][gi] + nz(len(gi))
    sil_b = tr["t"][gi] + nz(len(gi))
    sil, sil_owner = clean_silences(sil_a, sil_b, start, end, owners=gi)
    n_ins = int(rng.binomial(n - 1, p / 100.0)) if p else 0
    ins = np.sort(rng.uniform(min(start, end), max(start, end), n_ins)) if n_ins else np.zeros(0)
    ev = np.concatenate([on[keep], ins])
    owner = np.concatenate([np.flatnonzero(keep) + 1, np.full(n_ins, -1)])
    o = np.argsort(ev, kind="stable")
    return {"events": ev[o], "owner": owner[o], "silences": sil, "silence_owner": sil_owner,
            "start": float(start), "end": float(max(end, start + 1.0)), "n_true": n - 1, "n_kept": int(keep.sum()),
            "n_ins": n_ins}


def clean_silences(a, b, lo, hi, owners=None):
    """Intervals clipped to [lo, hi], empty ones dropped, overlaps merged; (k, 2) sorted. With owners (the unit
    whose word gap made each interval): also the owner of each merged interval (that of the interval giving its
    end); used only by the identity diagnostic of the blind alignment."""
    a, b = np.clip(a, lo, hi), np.clip(b, lo, hi)
    m = b > a
    ow = np.full(len(a), -1) if owners is None else np.asarray(owners)
    iv = sorted(zip(a[m].tolist(), b[m].tolist(), ow[m].tolist()))
    out, own = [], []
    for x, y, w in iv:
        if out and x <= out[-1][1]:
            if y > out[-1][1]:
                out[-1][1], own[-1] = y, w
        else:
            out.append([x, y])
            own.append(w)
    r = np.array(out, np.float64).reshape(-1, 2)
    return r if owners is None else (r, np.array(own, np.int64))


def speech_time(x, sil, start):
    """f(x) = (x - start) minus the silence inside [start, x] (monotone, flat inside a silence); sil sorted,
    disjoint, inside [start, end] (clean_silences)."""
    x = np.asarray(x, np.float64)
    y = x - start
    if len(sil):
        L = sil[:, 1] - sil[:, 0]
        pref = np.concatenate([[0.0], np.cumsum(L)])
        k = np.searchsorted(sil[:, 0], x, side="right") - 1          # last silence starting at or before x
        kc = np.clip(k, 0, len(sil) - 1)
        part = np.where(k >= 0, np.clip(np.minimum(x, sil[kc, 1]) - sil[kc, 0], 0.0, L[kc]), 0.0)
        y = y - pref[np.maximum(k, 0)] - part
    return np.maximum(y, 0.0)


def real_time(tau, sil, start):
    """Inverse of speech_time for unit onsets: a silence at speech-time point p belongs to the first onset >= p,
    so an onset at tau lies after every silence with p <= tau."""
    tau = np.asarray(tau, np.float64)
    if not len(sil):
        return start + tau
    pts = speech_time(sil[:, 0], sil, start)
    pref = np.concatenate([[0.0], np.cumsum(sil[:, 1] - sil[:, 0])])
    return start + tau + pref[np.searchsorted(pts, tau, side="right")]


def oracle_assign(det, n):
    t = np.full(n, np.nan)
    m = det["owner"] >= 0
    t[det["owner"][m]] = det["events"][m]
    return t


SILENCE_RULES = ("nearest", "next", "duration")
SILENCE_RULE = "nearest"          # binding (prereg §8 A4 and «Έλεγχος πριν από το commit»); the others: smoke comparison only


def reconstruct(assigned, det, initial, rule=SILENCE_RULE):
    """Unit onsets (real ms, NaN = no event; unit 0 ignored) -> (dur_ms, gap_ms) on the 10 ms grid and counts.
    Silence -> γ (rule):
      nearest  (binding) γ of the word-initial unit i >= 1 whose onset (speech time, after interpolation) is nearest
               to the silence's speech-time point; if that unit has no event, its onset is anchored at the point
               and the interpolation redone (the silence end is that word's onset);
      next     γ of the first word-initial unit with onset >= the point (the rule of the first smoke 2);
      duration a silence whose next unit is not word-initial is added to the duration of the unit it falls in
               (the rule of smoke 1, reconstructed from its description).
    All three are the identity on clean times."""
    assert rule in SILENCE_RULES, rule
    n = len(initial)
    sil, start = det["silences"], det["start"]
    tau_end = float(speech_time(det["end"], sil, start))
    tau0 = np.full(n + 1, np.nan)
    tau0[1:n] = speech_time(assigned[1:n], sil, start) if n > 1 else []
    tau0[0], tau0[n] = 0.0, tau_end
    tau0 = np.minimum(tau0, tau_end)

    def fill(t):
        known = np.flatnonzero(np.isfinite(t))
        return np.maximum.accumulate(np.interp(np.arange(n + 1), known, t[known]))

    tau = fill(tau0)
    gap = np.zeros(n)
    extra = np.zeros(n)
    moved = dropped = anchored = 0
    if len(sil):
        pts = speech_time(sil[:, 0], sil, start)
        L = sil[:, 1] - sil[:, 0]
        first = np.searchsorted(tau[:n], pts, side="left")    # first unit with onset >= the silence point
        wi = np.flatnonzero(initial[:n])
        wi = wi[wi >= 1]                                       # word-initial units that can carry γ
        if rule == "nearest":
            anchor = tau0.copy()
            for p_, l, f in zip(pts.tolist(), L.tolist(), first.tolist()):
                if not len(wi):
                    dropped += 1                              # one-word document: no γ anywhere
                    continue
                j = int(wi[np.argmin(np.abs(tau[wi] - p_))])
                moved += int(j != f)
                gap[j] += l
                if not np.isfinite(tau0[j]) and not np.isfinite(anchor[j]):
                    anchor[j] = min(p_, tau_end)
                    anchored += 1
            if anchored:
                tau = fill(anchor)
        else:
            nxt = np.full(n + 1, n)                           # first word-initial unit >= i (n = none)
            for i in range(n - 1, 0, -1):
                nxt[i] = i if initial[i] else nxt[i + 1]
            for i, l in zip(first.tolist(), L.tolist()):
                if i <= 0:
                    dropped += 1                              # before the first unit: outside the document
                    continue
                if rule == "duration" and (i >= n or not initial[i]):
                    extra[i - 1] += l                         # inside a word (or the last one): longer phone
                    moved += 1
                    continue
                j = int(nxt[i])
                if j >= n:
                    dropped += 1                              # inside the last word: no word start after it
                    continue
                moved += int(j != i)
                gap[j] += l
    dur = np.diff(tau) + extra
    d_q = np.rint(dur / GRID_MS) * GRID_MS
    raised = int((d_q < MIN_MS).sum())
    d_q = np.clip(d_q, MIN_MS, 65530)
    g_q = np.clip(np.rint(gap / GRID_MS) * GRID_MS, 0, 65530)
    g_q[0] = 0
    return d_q, g_q, {"raised": raised, "silence_moved": moved, "silence_dropped": dropped,
                      "silence_anchored": anchored, "silences": int(len(sil)), "units": n,
                      "onsets_real": real_time(tau[:n], sil, start)}


def f1_events(pred, ref, tol=F1_TOL_MS):
    """Strict 1:1 matching within ±tol on the line (greedy two-pointer = maximum matching); (tp, n_pred, n_ref)."""
    pred, ref = np.sort(np.asarray(pred, np.float64)), np.sort(np.asarray(ref, np.float64))
    i = j = tp = 0
    while i < len(pred) and j < len(ref):
        if abs(pred[i] - ref[j]) <= tol:
            tp, i, j = tp + 1, i + 1, j + 1
        elif pred[i] < ref[j]:
            i += 1
        else:
            j += 1
    return tp, len(pred), len(ref)


def f1_of(tp, npred, nref):
    return 2.0 * tp / max(1, npred + nref)


# ---------------------------------------------------------------- duration models and the blind DP

def word_positions(unit, word_off_local=None):
    """Position of each unit in its word: 0 initial, 1 medial, 2 final, 3 single (word of one unit)."""
    init = data.IS_INITIAL[np.asarray(unit, np.int64)].copy()
    if len(init):
        init[0] = True
    nxt_init = np.concatenate([init[1:], [True]])
    pos = np.where(init & nxt_init, 3, np.where(init, 0, np.where(nxt_init, 2, 1)))
    return pos.astype(np.int64)


def fit_lognormal(c, exclude_docs=None):
    """ln(duration ms) mean / sd over the units of c (not <spn>, not in exclude_docs): one for all units
    (primary) and one per word position (fallback)."""
    off = np.asarray(c["doc_off"])
    u = np.asarray(c["unit"]).astype(np.int64)
    ld = np.log(np.asarray(c["dur_ms"]).astype(np.float64))
    pos = word_positions(u)
    m = u != data.SPN
    if exclude_docs is not None and len(exclude_docs):
        doc_of = np.repeat(np.arange(len(off) - 1), np.diff(off))
        m &= ~np.isin(doc_of, np.asarray(exclude_docs))
    r = {"all": {"mu": float(ld[m].mean()), "sigma": float(ld[m].std()), "n": int(m.sum())}}
    for k, name in enumerate(POSITIONS):
        mk = m & (pos == k)
        r[name] = {"mu": float(ld[mk].mean()), "sigma": float(ld[mk].std()), "n": int(mk.sum())}
    return r


def unit_params(unit, ln, mode):
    """Per-unit (mu, sigma) of ln(duration ms): mode primary (one log-normal) or fallback (per word position)."""
    n = len(unit)
    if mode == "primary":
        return np.full(n, ln["all"]["mu"]), np.full(n, ln["all"]["sigma"])
    pos = word_positions(unit)
    mu = np.array([ln[p]["mu"] for p in POSITIONS])[pos]
    sg = np.array([ln[p]["sigma"] for p in POSITIONS])[pos]
    return mu, sg


def blind_inputs(det, variant=BLIND_VARIANT):
    """Speech-time events for the DP: f(events), equal times merged (one representative real time each); dict with
    tau, real, tau_end, sil (bool: a silence point, variant anchored only) and own (the true unit of each event,
    -1 = insertion; a silence point owns the unit whose word gap made it), the latter for the identity diagnostic
    only: the DP never sees it. anchored: the silence points (speech-time point, real time = the silence end) join
    the events, and a silence point wins a merge with onset events at the same speech time."""
    assert variant in BLIND_VARIANTS, variant
    sil, start = det["silences"], det["start"]
    tau = speech_time(det["events"], sil, start)
    tau_end = float(speech_time(det["end"], sil, start))
    real, own, flag = det["events"], det["owner"], np.zeros(len(tau), bool)
    if variant == "anchored" and len(sil):
        tau = np.concatenate([tau, speech_time(sil[:, 0], sil, start)])
        real = np.concatenate([real, sil[:, 1]])
        own = np.concatenate([own, det.get("silence_owner", np.full(len(sil), -1))])
        flag = np.concatenate([flag, np.ones(len(sil), bool)])
    keep = (tau > 0) & (tau < tau_end)
    tau, real, own, flag = tau[keep], real[keep], own[keep], flag[keep]
    o = np.lexsort((~flag, tau))                       # by time; at equal times the silence point first
    tau, real, own, flag = tau[o], real[o], own[o], flag[o]
    if len(tau):
        u = np.concatenate([[True], np.diff(tau) > 1e-9])
        tau, real, own, flag = tau[u], real[u], own[u], flag[u]
    return {"tau": tau, "real": real, "tau_end": tau_end, "own": own, "sil": flag}


def dp_input(bi, mu, sg, initial, variant=BLIND_VARIANT):
    """The DP tuple of one document: (tau, tau_end, mu, sg) unanchored, + (silence flags, word-initial flags)."""
    if variant == "unanchored":
        return (bi["tau"], bi["tau_end"], mu, sg)
    return (bi["tau"], bi["tau_end"], mu, sg, bi["sil"], np.asarray(initial, bool))


def blind_align(docs, pen_ins, pen_del, A=DP_A, B=DP_B, W=DP_W, chunk=256, stats=None):
    """Monotone DP, batched over documents and banded around the diagonal j0(i) = round(i (m+1) / n).
    docs: list of (tau events sorted (m,), tau_end, mu (n,), sigma (n,)) [unanchored] or of the same + (silence
    flag of each event (m,), word-initial flag of each unit (n,)) [anchored, dp_input]. Node i = unit i (0..n-1),
    node n = the end; node 0 <-> event 0 (= time 0), node n <-> event m+1 (= tau_end); a step (i-a, j-b) -> (i, j)
    costs sum_{u=i-a}^{i-1} -log lognormal_u(Δ / a) + (a-1) pen_del + (b-1) pen_ins. Anchored: a step may end on a
    silence point only at a word-initial unit 1 <= i < n, and may not skip one (hard constraints, no cost).
    Returns per document the event index (into its tau events) of each unit, -1 = none (unit 0 always -1: it is
    the start anchor).
    Documents whose DP has no path in the band are re-run once with a 4x wider band and 2x larger steps
    (stats["dp_retried"] counts them); a document still without a path gets None (dp_no_path)."""
    assert A * B <= 256, "backpointer codes are uint8"
    res = [None] * len(docs)
    order = sorted(range(len(docs)), key=lambda q: len(docs[q][2]))
    for s in range(0, len(order), chunk):
        idx = order[s:s + chunk]
        out = _blind_chunk([docs[q] for q in idx], pen_ins, pen_del, A, B, W)
        for q, r in zip(idx, out):
            res[q] = r
    bad = [q for q, r in enumerate(res) if r is None]
    if stats is not None:
        stats["dp_retried"] = stats.get("dp_retried", 0) + len(bad)
    if bad and W == DP_W:
        out = blind_align([docs[q] for q in bad], pen_ins, pen_del, 2 * A, 2 * B, 4 * W, chunk)
        for q, r in zip(bad, out):
            res[q] = r
    return res


def _blind_chunk(docs, pi, pd, A, B, W):
    D = len(docs)
    K = 2 * W + 1
    n = np.array([len(x[2]) for x in docs])
    m = np.array([len(x[0]) for x in docs])
    N = int(n.max())
    M = int(m.max()) + 2
    E = np.full((D, M + 2 * B + 2 * W + 2), np.nan)     # padded: index j -> column j + PADL
    PADL = B + W + 1
    SF = np.zeros(E.shape, bool)                      # silence point at padded column
    INI = np.ones((D, N + 1), bool)                   # node i may take a silence point (word-initial, 1 <= i < n)
    for d, x in enumerate(docs):
        tau, tend = x[0], x[1]
        E[d, PADL] = 0.0
        E[d, PADL + 1:PADL + 1 + len(tau)] = tau
        E[d, PADL + 1 + len(tau)] = tend
        if len(x) > 4:
            SF[d, PADL + 1:PADL + 1 + len(tau)] = x[4]
            ini = np.zeros(N + 1, bool)
            ini[1:len(x[5])] = np.asarray(x[5], bool)[1:]
            INI[d] = ini
    anchored = bool(SF.any())
    Q = np.concatenate([np.zeros((D, 1), np.int64), np.cumsum(SF, 1)], 1)   # Q[:, c] = silence points in columns < c
    # prefix sums of the per-unit log-normal terms (ms; c0 = ln σ + ½ ln 2π + μ²/2σ², c1 = 1/2σ², c2 = μ/σ²)
    P = np.zeros((3, D, N + 1))
    for d, x in enumerate(docs):
        mu, sg = x[2], x[3]
        c0 = np.log(sg) + 0.5 * math.log(2 * math.pi) + mu ** 2 / (2 * sg ** 2)
        P[0, d, 1:len(mu) + 1] = np.cumsum(c0)
        P[1, d, 1:len(mu) + 1] = np.cumsum(1.0 / (2 * sg ** 2))
        P[2, d, 1:len(mu) + 1] = np.cumsum(mu / sg ** 2)
        P[:, d, len(mu) + 1:] = P[:, d, len(mu):len(mu) + 1]
    rows = np.arange(D)[:, None]
    kk = np.arange(K)[None, :]
    j0 = lambda i: np.rint(np.minimum(i, n) * (m + 1) / n).astype(np.int64)  # noqa: E731
    INF = np.inf
    C = {0: np.where(kk == W, 0.0, INF) * np.ones((D, 1))}
    bp = np.zeros((N + 1, D, K), np.uint8)
    final = np.full(D, INF)
    for i in range(1, N + 1):
        ji = j0(i)[:, None] + kk - W                                    # (D, K) event index
        Ej = np.take_along_axis(E, np.clip(ji + PADL, 0, E.shape[1] - 1), 1)
        valid = np.where((i < n)[:, None], (ji >= 1) & (ji <= m[:, None]), (i == n)[:, None] & (ji == (m + 1)[:, None]))
        if anchored:                                                    # a silence point only at a word-initial unit
            cj = np.clip(ji + PADL, 0, E.shape[1] - 1)
            valid &= ~np.take_along_axis(SF, cj, 1) | INI[:, i][:, None]
            Qj = np.take_along_axis(Q, cj, 1)
        best = np.full((D, K), INF)
        arg = np.zeros((D, K), np.uint8)
        for a in range(1, min(A, i) + 1):
            prev = C.get(i - a)
            if prev is None:
                continue
            r = [(P[t, :, i] - P[t, :, i - a])[:, None] for t in range(3)]
            jp0 = j0(i - a)[:, None]
            for b in range(1, B + 1):
                jp = ji - b
                kp = jp - jp0 + W
                ok = (kp >= 0) & (kp < K)
                if anchored:                                            # never skip a silence point
                    ok &= np.take_along_axis(Q, np.clip(jp + 1 + PADL, 0, E.shape[1] - 1), 1) == Qj
                pv = np.where(ok, np.take_along_axis(prev, np.clip(kp, 0, K - 1), 1), INF)
                Ejp = np.take_along_axis(E, np.clip(jp + PADL, 0, E.shape[1] - 1), 1)
                lx = np.log(np.maximum((Ej - Ejp) / a, X_MIN_MS))
                cost = pv + a * lx + r[0] + lx * lx * r[1] - lx * r[2] + (a - 1) * pd + (b - 1) * pi
                upd = cost < best
                best = np.where(upd, cost, best)
                arg = np.where(upd, np.uint8((a - 1) * B + (b - 1)), arg)
        best = np.where(valid, best, INF)
        C[i] = best
        bp[i] = arg
        C.pop(i - A - 1, None)
        done = i == n
        final[done] = best[done, W]
    out = []
    for d in range(D):
        if not np.isfinite(final[d]):
            out.append(None)
            continue
        nd = int(n[d])
        ev = np.full(nd, -1, np.int64)
        i, j = nd, int(m[d]) + 1
        while i > 0:
            k = j - int(np.rint(min(i, nd) * (m[d] + 1) / nd)) + W
            code = int(bp[i, d, k])
            a, b = code // B + 1, code % B + 1
            i, j = i - a, j - b
            if i >= 1:
                ev[i] = j - 1               # event index into tau (event 0 = the start anchor)
        assert i == 0 and j == 0, (i, j)
        out.append(ev)
    return out


# ---------------------------------------------------------------- times of a condition

def blind_assigned(bi, ev, n):
    """Real-time onsets (NaN = none) of the n units from a DP result, and the number of units 1..n-1 whose event
    is their own (identity diagnostic)."""
    t = np.full(n, np.nan)
    if ev is None:
        return t, 0
    h = ev >= 0
    t[h] = bi["real"][ev[h]]
    return t, int((bi["own"][ev[h]] == np.flatnonzero(h)).sum())


def condition_times(c, corr, align, seed_tag, pens=None, ln=None, record_f1=True, silence_rule=SILENCE_RULE,
                    blind_variant=BLIND_VARIANT):
    """Corrupted times of every document of c for one corruption draw (RNG jitter:<corruption>:<seed_tag>),
    through the oracle or a blind alignment ("blind" primary, "blind_alt" fallback; blind_variant anchored /
    unanchored). Returns dur, gap, stats."""
    rng_str = rng_string("jitter", corruption_key(corr), seed_tag)
    rng = rng_of(rng_str)
    D = len(c["doc_off"]) - 1
    dets, trs = [], []
    for k in range(D):
        tr = doc_truth(c, k)
        trs.append(tr)
        dets.append(corrupt(tr, corr, rng))
    no_path, dps, ident = 0, {}, 0
    if align == "oracle":
        assigned = [oracle_assign(det, len(tr["unit"])) for det, tr in zip(dets, trs)]
        ident = None
    else:
        mode = "primary" if align == "blind" else "fallback"
        pen = pens[mode]
        bis = [blind_inputs(det, blind_variant) for det in dets]
        dpin = [dp_input(bi, *unit_params(tr["unit"], ln, mode), tr["initial"], blind_variant) for bi, tr in zip(bis, trs)]
        evs = blind_align(dpin, pen["pen_ins"], pen["pen_del"], stats=dps)
        no_path = sum(e is None for e in evs)
        assigned = []
        for bi, ev, tr in zip(bis, evs, trs):
            t, k = blind_assigned(bi, ev, len(tr["unit"]))
            ident += k
            assigned.append(t)
    dur, gap = [], []
    st = {"raised": 0, "silence_moved": 0, "silence_dropped": 0, "silences": 0, "units": 0, "tp_events": 0,
          "n_events": 0, "n_true": 0, "tp_recon": 0, "n_recon": 0, "n_kept": 0, "n_ins": 0, "dp_no_path": no_path,
          "dp_retried": dps.get("dp_retried", 0), "assigned": 0, "silence_anchored": 0, "silence_rule": silence_rule,
          "blind_variant": None if align == "oracle" else blind_variant}
    for det, tr, t in zip(dets, trs, assigned):
        d, g, s = reconstruct(t, det, tr["initial"], silence_rule)
        dur.append(d)
        gap.append(g)
        for key in ("raised", "silence_moved", "silence_dropped", "silence_anchored", "silences", "units"):
            st[key] += s[key]
        st["n_kept"] += det["n_kept"]
        st["n_ins"] += det["n_ins"]
        st["assigned"] += int(np.isfinite(t[1:]).sum())
        if record_f1:
            tp, npd, nrf = f1_events(det["events"], tr["t"][1:])
            st["tp_events"] += tp
            st["n_events"] += npd
            st["n_true"] += nrf
            tp, npd, _ = f1_events(s["onsets_real"][1:], tr["t"][1:])
            st["tp_recon"] += tp
            st["n_recon"] += npd
    st |= {"rng": rng_str, "corruption": {"sigma_ms": corr[0], "p_percent": corr[1], "class_shift_ms": corr[2]},
           "alignment": align, "raised_fraction": st["raised"] / max(1, st["units"]),
           "identity_accuracy": None if ident is None else ident / max(1, sum(len(x["unit"]) - 1 for x in trs)),
           "identity_rule": "blind only: share of the units 1..n-1 whose assigned event is their own onset (anchored: "
                            "or the silence point of their own word gap)",
           "f1_events_at_20ms": f1_of(st["tp_events"], st["n_events"], st["n_true"]),
           "f1_reconstructed_at_20ms": f1_of(st["tp_recon"], st["n_recon"], st["n_true"]),
           "documents": D}
    return np.concatenate(dur), np.concatenate(gap), st


# ---------------------------------------------------------------- tuning

def tuning_docs(c, cm, splits, n_speakers=TUNE_SPEAKERS):
    """10 speakers of train-clean-100 in the Υ6Φ training pool (splits.json train), drawn with the RNG string
    tune-speakers from their sorted ids; returns (speakers, documents of c spoken by them)."""
    tc100 = {int(ch.split("/")[1]) for ch in splits["train"] if ch.startswith("train-clean-100/")}
    spk = sorted(tc100 & {int(x) for x in np.unique(np.asarray(c["doc_spk"]))})
    pick = sorted(rng_of(rng_string("tune-speakers")).choice(spk, n_speakers, replace=False).tolist())
    docs = np.flatnonzero(np.isin(np.asarray(c["doc_spk"]), pick))
    chaps = {str(int(x)) for x in np.asarray(c["doc_chap"])[docs]}
    assert all(cm[ch]["subset"] == "train-clean-100" for ch in chaps), "tuning chapters outside train-clean-100"
    return pick, docs


def tune_penalties(c, ln, mode, grid=PEN_GRID, corr=(REALISTIC[0], REALISTIC[1], 0), variant=BLIND_VARIANT):
    """Grid search of the penalty sum s = pen_ins + pen_del (pen_ins = pen_del = s / 2) maximising F1@20 of the
    reconstructed onsets against MFA on corrupted (realistic) onsets of the tuning documents (RNG
    jitter:<corruption>:tune). Ties: smaller s. No LM. Only the sum is identifiable: a path with k matched
    units has (n - 1 - k) deletions and (m - k) insertions, so its penalty is pen_del (n - 1) + pen_ins m
    - s k, i.e. a constant minus s k (test_penalty_sum_only)."""
    rng = rng_of(rng_string("jitter", corruption_key(corr), "tune"))
    D = len(c["doc_off"]) - 1
    trs = [doc_truth(c, k) for k in range(D)]
    dets = [corrupt(tr, corr, rng) for tr in trs]
    bis = [blind_inputs(det, variant) for det in dets]
    dpin = [dp_input(bi, *unit_params(tr["unit"], ln, mode), tr["initial"], variant) for bi, tr in zip(bis, trs)]
    table = []
    for tot in grid:
        pi = pd = tot / 2.0
        t0 = time.time()
        dps = {}
        evs = blind_align(dpin, pi, pd, stats=dps)
        tp = npd = nrf = ident = 0
        for bi, ev, tr, det in zip(bis, evs, trs, dets):
            t, k = blind_assigned(bi, ev, len(tr["unit"]))
            ident += k
            _, _, s = reconstruct(t, det, tr["initial"])
            a, b, r = f1_events(s["onsets_real"][1:], tr["t"][1:])
            tp, npd, nrf = tp + a, npd + b, nrf + r
        table.append({"pen_sum": tot, "pen_ins": pi, "pen_del": pd, "f1_at_20ms": f1_of(tp, npd, nrf),
                      "identity_accuracy": ident / max(1, nrf), "dp_no_path": sum(e is None for e in evs),
                      "dp_retried": dps.get("dp_retried", 0), "seconds": round(time.time() - t0, 2)})
    best = sorted(table, key=lambda r: (-r["f1_at_20ms"], r["pen_sum"]))[0]
    if best["pen_sum"] == max(grid):
        print(f"warning: {mode} ({variant}): best penalty sum at the edge of the grid ({best['pen_sum']})", flush=True)
    ev_f1 = [f1_events(det["events"], tr["t"][1:]) for det, tr in zip(dets, trs)]
    raw = f1_of(*map(sum, zip(*ev_f1)))
    return {"mode": mode, "blind_variant": variant, "identity_accuracy": best["identity_accuracy"],
            "pen_sum": best["pen_sum"], "pen_ins": best["pen_ins"], "pen_del": best["pen_del"],
            "f1_at_20ms": best["f1_at_20ms"], "best_at_grid_edge": best["pen_sum"] == max(grid),
            "f1_events_at_20ms_raw": raw, "grid": list(grid), "table": table,
            "rng": rng_string("jitter", corruption_key(corr), "tune")}


def cmd_tune(a):
    t0 = time.time()
    pen_path = out_dir() / "blind_penalties.json"
    if pen_path.exists() and not a.force:
        raise SystemExit(f"{pen_path} exists: the penalties are frozen (use --force only before the gate ran)")
    ev_dir = out_dir() / "evals"
    if (out_dir() / "gate.json").exists() or (ev_dir.exists() and any(ev_dir.iterdir())):
        raise SystemExit("gate.json or records in evals/ exist: the penalties cannot change after the gate started "
                         "(smoke runs: use a fresh KAIROS_RUNS_UPSILON7ALPHA)")
    c = data.load_corpus("train")
    splits = json.loads((S.CACHE / "splits.json").read_text())
    cm = data.chapter_meta()
    spk, docs = tuning_docs(c, cm, splits)
    ln = fit_lognormal(c, exclude_docs=docs)
    tc = sub_corpus(c, docs[:a.max_docs] if a.max_docs else docs, "train_tune")
    grid = tuple(float(x) for x in a.grid.split(",")) if a.grid else PEN_GRID
    variant = getattr(a, "blind_variant", BLIND_VARIANT)
    res = {m: tune_penalties(tc, ln, m, grid, variant=variant) for m in ("primary", "fallback")}
    # diagnostic only (prereg §11): the other variant on the same draw, each at its own best penalty sum
    other = [v for v in BLIND_VARIANTS if v != variant][0]
    diag = {m: tune_penalties(tc, ln, m, grid, variant=other) for m in ("primary", "fallback")}
    h = doc_hours(tc)
    rec = {"id": f"{DATE}/{STAGE}/blind_penalties", "frozen_before_gate": True,
           "max_docs": a.max_docs, "grid": list(grid),
           "full_tuning": bool(a.max_docs == 0 and grid == PEN_GRID and variant == BLIND_VARIANT),
           "silence_rule": SILENCE_RULE, "blind_variant": variant,
           "tuning_set": {"speakers": len(spk), "speakers_sha256": sha256_json(spk), "rng": rng_string("tune-speakers"),
                          "documents": int(len(h)), "hours": round(float(h.sum()), 3),
                          "docs_sha256": sha256_json([int(x) for x in (docs[:a.max_docs] if a.max_docs else docs)])},
           "lognormal": {"fit_on": "train (Υ6Φ training pool) minus the tuning documents, units except <spn>, "
                                   "ln(duration ms)", **ln},
           "criterion": "F1@20 ms of the reconstructed onsets (units 1..n-1, real time, before quantisation) against "
                        "MFA, strict 1:1; grid over pen_ins + pen_del (only the sum is identifiable), pen_ins = pen_del",
           "corruption": {"sigma_ms": REALISTIC[0], "p_percent": REALISTIC[1]},
           "dp": {"max_units_per_step": DP_A, "max_events_per_step": DP_B, "half_band": DP_W, "x_min_ms": X_MIN_MS},
           "primary": {k: v for k, v in res["primary"].items()},
           "fallback": {k: v for k, v in res["fallback"].items()},
           f"diagnostic_{other}": {m: {k: diag[m][k] for k in ("pen_sum", "f1_at_20ms", "identity_accuracy", "table")}
                                   for m in diag},
           "identity_comparison": {m: {variant: res[m]["identity_accuracy"], other: diag[m]["identity_accuracy"]}
                                   for m in res},
           "primary_decision_condition": {
               "rule": f"identity accuracy (tuning set, realistic condition, frozen penalty sum) of the anchored blind "
                       f"alignment that H7.6 uses (primary, or the fallback if only it passes the blind gate) >= "
                       f"{IDENTITY_MIN} -> the primary decision of Υ7Α stays H7.1 ∧ H7.6; otherwise H7.1 alone and "
                       "H7.6 / H7.8 exploratory (Στεφ 5/12/2026 06:07, prereg §11)",
               "threshold": IDENTITY_MIN,
               "identity_accuracy": {m: res[m]["identity_accuracy"] for m in res},
               "meets": {m: bool(res[m]["identity_accuracy"] >= IDENTITY_MIN) for m in res}},
           "wall_seconds": round(time.time() - t0, 1)}
    write_json(pen_path, rec)
    write_json(cache_dir() / "tuning_speakers.json", {"speakers": spk})      # ids stay out of git (not secret; tidy)
    print(json.dumps({m: {k: rec[m][k] for k in ("pen_ins", "pen_del", "f1_at_20ms", "f1_events_at_20ms_raw",
                                                 "identity_accuracy")} for m in ("primary", "fallback")}
                     | {"identity_comparison": rec["identity_comparison"], "wall_seconds": rec["wall_seconds"]}, indent=1))


# ---------------------------------------------------------------- LM evaluation

_SHA = {}


def ckpt_file(tag):
    return ckpt_dir() / f"{tag}.pt"


def ckpt_sha(tag):
    if tag not in _SHA:
        _SHA[tag] = sha256_file(ckpt_file(tag))
    return _SHA[tag]


def word_sums(c, res):
    """Per-document sums of the phone / δ / γ nats of the words not first in their document, and their count."""
    wo = np.asarray(c["word_off"])
    st = data.strata(c)
    wdoc = np.asarray(c["w_doc"])
    out = {}
    D = len(c["doc_off"]) - 1
    sel = st >= 0
    out["words"] = np.bincount(wdoc[sel], minlength=D).astype(np.float64)
    for k in ("phone", "delta", "gamma"):
        x = np.nan_to_num(res[k].astype(np.float64), nan=0.0)
        cs = np.concatenate([[0.0], np.cumsum(x)])
        w = cs[wo[1:]] - cs[wo[:-1]]
        out[k] = np.bincount(wdoc[sel], weights=w[sel], minlength=D)
    return out


def values_of(ws):
    n = ws["words"].sum()
    return {k: float(ws[k].sum() / n) for k in ("phone", "delta", "gamma")} | {"words": int(n)}


def run_eval(model, c, device, micro, ov=None):
    res = S.evaluate(model, c, ov or {}, device=device, micro=micro)
    return word_sums(c, res)


def load_model(tag, device):
    model, ck = S.load_ckpt(ckpt_file(tag), device)
    return model, ck


def eval_record(kind, ckpt_tag, corpus, cond, ws, extra, t0):
    return {"id": f"{DATE}/{STAGE}/{kind}_{ckpt_tag}__{corpus}__{cond}", "checkpoint": ckpt_tag,
            "checkpoint_sha256": ckpt_sha(ckpt_tag), "corpus": corpus, "condition": cond,
            "values": values_of(ws), **extra, "wall_seconds": round(time.time() - t0, 2)}


# ---------------------------------------------------------------- house rule on G, gate

def house_G(values):
    """§2.4: mean > 0, mean > 2σ, every value > 0; σ = sd (ddof = 1) of the values."""
    sd = statistics.stdev(values) if len(values) > 1 else float("nan")
    mean = statistics.fmean(values)
    return {"values": values, "mean": mean, "sigma": sd,
            "passes": bool(mean > 0 and mean > 2 * sd and all(v > 0 for v in values))}


def primary_decision(pens, blind_status):
    """Στεφ 5/12/2026 06:07 (prereg §11): the primary decision of Υ7Α, from the identity accuracy that `tune` stored
    (tuning set, never the gate subset) for the anchored alignment H7.6 uses, and the blind gate status."""
    ia = {m: pens.get(m, {}).get("identity_accuracy") for m in ("primary", "fallback")}
    use = {"pass": "primary", "pass_fallback": "fallback"}.get(blind_status)
    r = {"threshold": IDENTITY_MIN, "identity_accuracy_tuning": ia, "alignment_in_use": use,
         "blind_variant": pens.get("blind_variant", "unanchored"), "blind_status": blind_status}
    if use is None:
        r |= {"meets": None, "decision": "H7.6 / H7.8 untestable (blind gate): central question 'unanswered', "
                                         "H7.1 / H7.6 / H7.8 exploratory (§2.15 ans. 6)"}
        return r
    ok = bool(r["blind_variant"] == "anchored" and ia[use] is not None and ia[use] >= IDENTITY_MIN)
    r["meets"] = ok
    r["decision"] = ("primary decision H7.1 ∧ H7.6" if ok else
                     "primary decision H7.1 alone; H7.6 / H7.8 exploratory; MFA leakage not excluded: the claim is "
                     "'time helps given good times', not 'the model finds the times itself'")
    return r


def gate_decision(vals, pairs):
    """vals[(kind, b, s)] = phone nats per word; kinds: without, mfa, real (oracle), blind, blind_alt (optional).
    Returns the §2.4 verdicts."""
    d = lambda kind: [vals[("without", b, s)] - vals[(kind, b, s)] for b, s in pairs]  # noqa: E731
    d_mfa = d("mfa")
    dm = house_G(d_mfa)
    mfa_ok = bool(dm["mean"] >= 2 * dm["sigma"])
    G = house_G([x - 0.25 * y for x, y in zip(d("real"), d_mfa)])
    r = {"pairs": [list(p) for p in pairs], "d_MFA": dm | {"valid": mfa_ok, "rule": "fails if mean < 2σ"},
         "d_real": d("real"), "G": G}
    gate = bool(mfa_ok and G["passes"])
    r["gate_passes"] = gate
    r["on_gate_fail"] = "Υ7Α does not proceed: no download, no pretraining; written as a finding (§2.4; §2.15 ans. 6)"
    if not all(("blind", b, s) in vals for b, s in pairs):
        return r                                   # smoke comparison of the silence rules: the oracle gate only
    Gb = house_G([x - 0.25 * y for x, y in zip(d("blind"), d_mfa)])
    r |= {"d_real_blind": d("blind"), "G_blind": Gb}
    if Gb["passes"]:
        blind = "pass"
    elif all(("blind_alt", b, s) in vals for b, s in pairs):
        r["d_real_blind_alt"] = d("blind_alt")
        r["G_blind_alt"] = house_G([x - 0.25 * y for x, y in zip(r["d_real_blind_alt"], d_mfa)])
        blind = "pass_fallback" if r["G_blind_alt"]["passes"] else "untestable"
    else:
        blind = "needs_fallback"
    r["blind_status"] = blind
    r["blind_reading"] = {
        "pass": "H7.6 / H7.8 testable with the primary blind alignment",
        "pass_fallback": "H7.6 / H7.8 testable with the pre-registered fallback (per-position log-normal)",
        "untestable": "H7.6 and H7.8 declared untestable in advance; no claim about leakage; Υ7Α continues "
                      "(Στεφ, §2.15 ans. 6): central question 'unanswered', H7.1/H7.6/H7.8 exploratory",
        "needs_fallback": "run the fallback once"}[blind]
    return r


TIME_KINDS = ("real", "blind", "blind_alt")


def pens_variant(pens, variant):
    """The blind alignments use the penalties tuned for the same variant (files without the key: unanchored)."""
    got = pens.get("blind_variant", "unanchored")
    if got != variant:
        raise SystemExit(f"blind_penalties.json was tuned for the {got} blind alignment, not {variant}: re-run tune")


def check_resume(rec, rule, pen_sha, blind, variant=BLIND_VARIANT):
    """A resumed record must come from the same silence rule and (blind) the same frozen penalties and the same
    blind alignment variant."""
    t = rec.get("times", {})
    if t.get("silence_rule") != rule or (blind and (rec.get("blind_penalties_sha256") != pen_sha
                                                    or t.get("blind_variant") != variant)):
        raise SystemExit(f"stale record {rec['id']}: made with another silence rule, other penalties or another "
                         "blind alignment variant; remove it (or use a fresh output folder)")


def gate_runs(a, kinds):
    """Evaluate the gate kinds over 6 pairs; one eval record per (kind, b, s); resumes from existing records."""
    device, out = a.device, out_dir()
    c = load_gate_corpus(a.max_docs)
    rule = getattr(a, "silence_rule", SILENCE_RULE)
    variant = getattr(a, "blind_variant", BLIND_VARIANT)
    pen_path = out / "blind_penalties.json"
    pens = read_json(pen_path) if any(k.startswith("blind") for k in kinds) else None
    pen_sha = sha256_file(pen_path) if pens else None
    if pens:
        pens_variant(pens, variant)
    ln = pens["lognormal"] if pens else None
    times = {}
    vals = {}
    pairs = [(b, s) for b in a.bases for s in a.seeds]
    for kind in kinds:
        for b, s in pairs:
            fam = "without" if kind == "without" else "V"
            tag = S.p2_tag(fam, "real", b, s)
            cond = {"without": "base", "mfa": "mfa", "real": cond_name(*REALISTIC),
                    "blind": "blind:" + cond_name(*REALISTIC), "blind_alt": "blind_alt:" + cond_name(*REALISTIC)}[kind]
            rp = out / "evals" / f"gate_{tag}__{c['name']}__{cond.replace(':', '-')}.json"
            if rp.exists():
                rec = read_json(rp)
                if kind in TIME_KINDS:
                    check_resume(rec, rule, pen_sha, kind != "real", variant)
                vals[(kind, b, s)] = rec["values"]["phone"]
                continue
            t0 = time.time()
            extra = {}
            if kind in ("without", "mfa"):
                cc = c
            else:
                align = {"real": "oracle", "blind": "blind", "blind_alt": "blind_alt"}[kind]
                key = (align, s)
                if key not in times:
                    tt = time.time()
                    pp = {"primary": pens["primary"], "fallback": pens["fallback"]} if pens else None
                    dur, gap, st = condition_times(c, (REALISTIC[0], REALISTIC[1], 0), align, s, pp, ln,
                                                   silence_rule=rule, blind_variant=variant)
                    st["seconds"] = round(time.time() - tt, 1)
                    if align != "oracle":
                        st["blind_penalties_sha256"] = pen_sha
                    times[key] = (dur, gap, st)
                    vtag = "" if align == "oracle" else f"_{variant}"
                    tp_ = out / "evals" / f"times_gate_{c['name']}_{align}{vtag}_{cond_name(*REALISTIC)}_s{s}.json"
                    tp_.parent.mkdir(parents=True, exist_ok=True)
                    write_json(tp_, st)
                dur, gap, st = times[key]
                cc = with_times(c, dur, gap, cond)
                extra = {"times": {k: st[k] for k in ("rng", "raised_fraction", "f1_events_at_20ms",
                                                      "f1_reconstructed_at_20ms", "silence_moved", "silence_anchored",
                                                      "silence_dropped", "silence_rule", "identity_accuracy",
                                                      "dp_no_path", "dp_retried", "blind_variant")}}
                if align != "oracle":
                    extra["blind_penalties_sha256"] = pen_sha
                    extra["blind_variant"] = variant
            model, _ = load_model(tag, device)
            ws = run_eval(model, cc, device, a.micro)
            del model
            rec = eval_record("gate", tag, c["name"], cond, ws, extra | {"family": fam, "base": b, "seed": s,
                                                                         "kind": kind}, t0)
            rp.parent.mkdir(parents=True, exist_ok=True)
            write_json(rp, rec)
            vals[(kind, b, s)] = rec["values"]["phone"]
            print(f"{kind:10} b{b} s{s}  phone/word {rec['values']['phone']:.4f}  {rec['wall_seconds']} s", flush=True)
    return vals, pairs, c


def cmd_gate(a):
    t0 = time.time()
    out = out_dir()
    pen_path = out / "blind_penalties.json"
    if not pen_path.exists():
        raise SystemExit("blind_penalties.json missing: run `tune` first (the penalties freeze before the gate)")
    pens = read_json(pen_path)
    kinds = tuple(a.kinds.split(",")) if getattr(a, "kinds", "") else ("without", "mfa", "real", "blind")
    if not a.max_docs:
        if not pens.get("full_tuning"):
            raise SystemExit("blind_penalties.json is not from a full tune (all tuning documents, PEN_GRID)")
        if (getattr(a, "silence_rule", SILENCE_RULE) != SILENCE_RULE or kinds != ("without", "mfa", "real", "blind")
                or getattr(a, "blind_variant", BLIND_VARIANT) != BLIND_VARIANT):
            raise SystemExit("--silence-rule / --kinds / --blind-variant are for smoke runs only (--max-docs)")
    variant = getattr(a, "blind_variant", BLIND_VARIANT)
    pens_variant(pens, variant)
    vals, pairs, c = gate_runs(a, kinds)
    sanity = sanity_clean(c, pens, variant)
    r = gate_decision(vals, pairs)
    if "blind" in kinds and r["blind_status"] == "needs_fallback":
        v2, _, _ = gate_runs(a, ("blind_alt",))
        vals.update(v2)
        r = gate_decision(vals, pairs)
    r["sanity_clean"] = sanity
    if "blind_status" in r:
        r["primary_decision"] = primary_decision(pens, r["blind_status"])
    r["readable"] = sanity["oracle"]["passes"]
    r["blind_readable"] = sanity["oracle"]["passes"] and sanity["blind"]["passes"]
    r["blind_alt_readable"] = sanity["oracle"]["passes"] and sanity.get("blind_alt", {}).get("passes", False)
    if not r["readable"]:
        print("SANITY FAILED (oracle): the line does not give back the MFA times on clean input; a code bug, "
              "the gate is not read (prereg §4.2)", flush=True)
    elif "blind" in kinds and not r["blind_readable"]:
        print("SANITY FAILED (blind): the blind DP does not give back the MFA times on clean input; G_blind is not "
              "read (prereg §4.2)", flush=True)
    rec = {"id": f"{DATE}/{STAGE}/gate", "prereg_commit": a.prereg_commit, "corpus": c["name"],
           "silence_rule": getattr(a, "silence_rule", SILENCE_RULE), "kinds": list(kinds), "blind_variant": variant,
           "documents": len(c["doc_off"]) - 1, "blind_penalties_sha256": sha256_file(pen_path),
           "subset_sha256": sha256_file(out / "subset.json"), "rule": "G = d_real - 0.25 d_MFA (full V, oracle), "
           "house rule over the 6 (base, seed) pairs, σ = sd (ddof 1) of the 6 values; d_MFA < 2σ fails the gate; "
           "G_blind the same with the blind alignment; one pre-registered fallback if it fails",
           "values_phone_per_word": {f"{k}_b{b}_s{s}": v for (k, b, s), v in sorted(vals.items())},
           "decision": r, "wall_seconds": round(time.time() - t0, 1)}
    write_json(out / ("gate.json" if not a.max_docs else f"gate_max{a.max_docs}.json"), rec)
    print(json.dumps({k: r.get(k) for k in ("gate_passes", "blind_status", "readable", "blind_readable",
                                            "blind_alt_readable")} |
                     {"G_mean": r["G"]["mean"], "G_2sigma": 2 * r["G"]["sigma"], "d_MFA_mean": r["d_MFA"]["mean"]},
                     ensure_ascii=False, indent=1))


def sanity_clean(c, pens, variant=BLIND_VARIANT):
    """Sanity check (i) of §2.5, before the gate is read (CPU only, no LM): on clean MFA times (σ = 0, p = 0; no
    random draw) the oracle line and the primary blind alignment must give back the MFA durations and gaps
    exactly. Oracle fails -> a code bug, the gate is not read; blind fails -> G_blind is not read (the blind DP
    is the identity on clean times only for a penalty sum >= ≈ 8, test_gate_end_to_end_cpu). The fallback is
    checked the same way (blind_alt; it decides only whether G_blind_alt can be read, prereg §11)."""
    t0 = time.time()
    g0 = np.asarray(c["gap_ms"]).astype(np.int64).copy()
    g0[np.asarray(c["doc_off"])[:-1]] = 0
    r = {"units": int(len(g0))}
    for align in ("oracle", "blind", "blind_alt"):
        if align == "blind_alt" and "fallback" not in pens:
            continue
        dur, gap, st = condition_times(c, (0, 0, 0), align, "sanity", {m: pens[m] for m in ("primary", "fallback")
                                                                       if m in pens}, pens["lognormal"],
                                       blind_variant=variant)
        nd, ng = int((dur != np.asarray(c["dur_ms"])).sum()), int((gap != g0).sum())
        r[align] = {"durations_differ": nd, "gaps_differ": ng, "dp_no_path": st["dp_no_path"],
                    "identity_accuracy": st["identity_accuracy"], "passes": nd == 0 and ng == 0}
    r["blind_variant"] = variant
    r["seconds"] = round(time.time() - t0, 1)
    return r


# ---------------------------------------------------------------- curve (descriptive)

def half_sigma(d_mfa, noise_curve):
    """σ (ms) where d falls to ½ d_MFA, linear interpolation on (0, d_MFA), (σ_k, d_k); None if never."""
    xs = [0.0] + [float(s) for s, _ in noise_curve]
    ys = [d_mfa] + [v for _, v in noise_curve]
    target = 0.5 * d_mfa
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y0 >= target > y1:
            return x0 + (y0 - target) * (x1 - x0) / (y0 - y1)
    return None


def cmd_curve(a):
    t0 = time.time()
    out = out_dir()
    c = load_gate_corpus(a.max_docs)
    pen_path = out / "blind_penalties.json"
    pens = read_json(pen_path)
    pen_sha = sha256_file(pen_path)
    variant = getattr(a, "blind_variant", BLIND_VARIANT)
    if not a.max_docs and not pens.get("full_tuning"):
        raise SystemExit("blind_penalties.json is not from a full tune (all tuning documents, PEN_GRID)")
    if not a.max_docs and variant != BLIND_VARIANT:
        raise SystemExit("--blind-variant is for smoke runs only (--max-docs)")
    pens_variant(pens, variant)
    b = 0
    vals, stats = {}, {}
    for s in a.seeds:
        model = None
        for name, corr, align in conditions():
            if a.only and name not in a.only.split(","):
                continue
            tag = S.p2_tag("V", "real", b, s)
            rp = out / "evals" / f"curve_{tag}__{c['name']}__{name.replace(':', '-')}.json"
            if rp.exists():
                r = read_json(rp)
                check_resume(r, SILENCE_RULE, pen_sha, align == "blind", variant)
                vals[(name, s)], stats[(name, s)] = r["values"]["phone"], r["times"]
                continue
            tt = time.time()
            dur, gap, st = condition_times(c, corr, align, s, {"primary": pens["primary"], "fallback": pens["fallback"]},
                                           pens["lognormal"], blind_variant=variant)
            st["seconds"] = round(time.time() - tt, 1)
            if model is None:
                model, _ = load_model(tag, a.device)
            ws = run_eval(model, with_times(c, dur, gap, name), a.device, a.micro)
            rec = eval_record("curve", tag, c["name"], name, ws, {"base": b, "seed": s, "times": st,
                                                                  "blind_penalties_sha256": pen_sha,
                                                                  "blind_variant": variant}, tt)
            rp.parent.mkdir(parents=True, exist_ok=True)
            write_json(rp, rec)
            vals[(name, s)], stats[(name, s)] = rec["values"]["phone"], st
            print(f"curve s{s} {name:16} phone/word {rec['values']['phone']:.4f}  F1ev {st['f1_events_at_20ms']:.3f}  "
                  f"{rec['wall_seconds']} s", flush=True)
        del model
    # references: WITHOUT and V with MFA at base 0 (the gate records, else evaluated here)
    a.bases = [0]
    ref, _, _ = gate_runs(a, ("without", "mfa"))
    rows = []
    for name, corr, align in conditions():
        if not all((name, s) in vals for s in a.seeds):
            continue
        d = [ref[("without", 0, s)] - vals[(name, s)] for s in a.seeds]
        dm = [ref[("without", 0, s)] - ref[("mfa", 0, s)] for s in a.seeds]
        rows.append({"condition": name, "alignment": align, "sigma_ms": corr[0], "p_percent": corr[1],
                     "class_shift_ms": corr[2], "d": d, "d_mean": statistics.fmean(d),
                     "ratio_to_d_MFA": statistics.fmean(d) / statistics.fmean(dm),
                     "f1_events_at_20ms": statistics.fmean(stats[(name, s)]["f1_events_at_20ms"] for s in a.seeds),
                     "f1_reconstructed_at_20ms": statistics.fmean(stats[(name, s)]["f1_reconstructed_at_20ms"] for s in a.seeds),
                     "raised_fraction": statistics.fmean(stats[(name, s)]["raised_fraction"] for s in a.seeds)})
    d_mfa = statistics.fmean(ref[("without", 0, s)] - ref[("mfa", 0, s)] for s in a.seeds)
    noise = [(r["sigma_ms"], r["d_mean"]) for r in rows if r["alignment"] == "oracle" and r["p_percent"] == 0
             and r["class_shift_ms"] == 0 and r["sigma_ms"] > 0]
    shift = [r for r in rows if r["class_shift_ms"]]
    bc = [r for r in rows if r["condition"] == "blind:" + cond_name(0, 0)]
    dms = [ref[("without", 0, s)] - ref[("mfa", 0, s)] for s in a.seeds]
    sanity = None if not bc else {
        "max_abs_d_blind_clean_minus_d_MFA": max(abs(x - y) for x, y in zip(bc[0]["d"], dms)), "tolerance": 1e-4}
    if sanity:
        sanity["passes"] = sanity["max_abs_d_blind_clean_minus_d_MFA"] <= sanity["tolerance"]
    rec = {"id": f"{DATE}/{STAGE}/curve", "prereg_commit": a.prereg_commit, "base": 0, "seeds": a.seeds,
           "blind_variant": variant,
           "corpus": c["name"], "d_MFA_mean": d_mfa, "rows": rows,
           "half_sigma_ms": half_sigma(d_mfa, sorted(noise)) if len(noise) == len(SIGMAS) else None,
           "half_sigma_reading": "<= 10 ms: the gain lives in boundary placement finer than MFA guarantees "
                                 "(sign of leakage or artefact, §2.4)",
           "class_shift_cost": (shift[0]["d_mean"] - d_mfa) if shift else None,
           "sanity_blind_clean_vs_mfa": sanity,
           "wall_seconds": round(time.time() - t0, 1)}
    write_json(out / ("curve.json" if not a.max_docs else f"curve_max{a.max_docs}.json"), rec)
    print(json.dumps({k: rec[k] for k in ("d_MFA_mean", "half_sigma_ms", "class_shift_cost")}, indent=1))


# ---------------------------------------------------------------- ΣΝ1: RoPE pair use

def ablations(L):
    """name -> spec. Pairs 0..23 = index (position) pairs, 24..31 = time pairs (50 ms ... 50 s)."""
    ab = {"base": {}}
    for j in range(N_IDX + N_TIME):
        ab[f"pair{j:02d}"] = {"zero_angle": {j}}
    ab["content_k20_23"] = {"zero_content": {20, 21, 22, 23}}
    ab["shuffle_tau"] = {"shuffle_time": True}
    ab["parity50"] = {"key_angle": {N_IDX: math.pi}}             # 50 ms pair: key +π = a 25 ms relative shift
    ab["keyshift25_time"] = {"key_angle": {N_IDX + q: 2 * math.pi * 0.025 / P for q, P in enumerate(S.TIME_PERIODS)}}
    return ab


def per_layer_ablations(L):
    return {f"pair{j:02d}@L{l}": {"zero_angle": {j}, "layers": {l}} for j in range(N_IDX, N_IDX + N_TIME)
            for l in range(1, L + 1)}


class Ablator:
    """Applies one ablation to a loaded model by wrapping each block's forward (q_cs / k_cs = (cos, sin) of
    shape [B, 1, T, 32], pair j = columns j of both halves) and the model's forward (the per-batch
    permutation of the time angles, within documents). spec None = the unmodified model."""

    def __init__(self, model, seed_str):
        self.model, self.spec = model, {}
        self.gen = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(seed_str.encode()).digest()[:8], "little"))
        self.perm = None
        orig_fwd = model.forward

        def fwd(b, *args, **kw):
            self.perm = self._perm(b["seg"]) if self.spec.get("shuffle_time") else None
            return orig_fwd(b, *args, **kw)
        model.forward = fwd
        for l, blk in enumerate(model.blocks, 1):
            blk.forward = self._wrap(blk.forward, l)

    def set(self, spec, seed_str=None):
        self.spec = spec or {}
        if seed_str:
            self.gen.manual_seed(int.from_bytes(hashlib.sha256(seed_str.encode()).digest()[:8], "little"))

    def _perm(self, seg):
        B, T = seg.shape
        r = torch.rand(B, T, generator=self.gen).to(seg.device)
        key = torch.where(seg > 0, seg, seg.max() + 1).double() * 4.0 + r.double()
        return key.argsort(1)

    def _mod(self, cs, side):
        c, s = cs
        sp = self.spec
        c, s = c.clone(), s.clone()
        if self.perm is not None:
            idx = self.perm[:, None, :, None].expand(-1, c.shape[1], -1, N_TIME)
            c[..., N_IDX:] = torch.gather(c[..., N_IDX:], 2, idx)
            s[..., N_IDX:] = torch.gather(s[..., N_IDX:], 2, idx)
        for j in sp.get("zero_angle", ()):
            c[..., j], s[..., j] = 1.0, 0.0
        for j in sp.get("zero_content", ()):
            c[..., j], s[..., j] = 0.0, 0.0
        if side == "k":
            for j, dlt in sp.get("key_angle", {}).items():
                cj, sj = c[..., j].clone(), s[..., j].clone()
                c[..., j] = cj * math.cos(dlt) - sj * math.sin(dlt)
                s[..., j] = sj * math.cos(dlt) + cj * math.sin(dlt)
        return c, s

    def _wrap(self, f, l):
        def g(h, q_cs, k_cs, mask, eager=False, cu=None):
            sp = self.spec
            if sp and (sp.get("layers") is None or l in sp["layers"]):
                q_cs, k_cs = self._mod(q_cs, "q"), self._mod(k_cs, "k")
            return f(h, q_cs, k_cs, mask, eager, cu)
        return g


def sn1_checkpoints():
    """(tag, family, phase) of ΣΝ1: final (Phase-2, arm real) checkpoints of main, V, ROTONLY, akroatis
    (+ WITHOUT as the reference with pseudo-time pairs), and the Phase-1 bases for the parity test."""
    p2 = [(S.p2_tag("main", "real", 0, s), "main", 2) for s in SEEDS]
    p2 += [(S.p2_tag("V", "real", b, s), "V", 2) for b in BASES for s in SEEDS]
    p2 += [(S.p2_tag(f, "real", 0, s), f, 2) for f in ("rotonly", "akroatis") for s in SEEDS]
    p2 += [(S.p2_tag("without", "real", 0, s), "without", 2) for s in SEEDS]
    p1 = [(S.p1_tag(f, s), f, 1) for f, s in (("main", 0), ("V", 0), ("V", 1), ("rotonly", 0), ("akroatis", 0),
                                               ("without", 0), ("without", 1))]
    return p2 + p1


_BOOT_W = {}


def boot_weights(D, rng_str, n=BOOT):
    """Document resampling counts (n, D), one matrix per RNG string (shared by every Δ on that corpus)."""
    if (D, rng_str) not in _BOOT_W:
        _BOOT_W[(D, rng_str)] = rng_of(rng_str).multinomial(D, np.full(D, 1.0 / D), size=n).astype(np.float64)
    return _BOOT_W[(D, rng_str)]


def boot_delta(ws_a, ws_b, rng_str, n=BOOT, key="total"):
    """Paired bootstrap over documents of Δ = (Σ a - Σ b) / Σ words (nats per word); returns (Δ, SE)."""
    D = len(ws_a["words"])
    get = (lambda w: w["phone"] + w["delta"] + w["gamma"]) if key == "total" else (lambda w: w[key])  # noqa: E731
    diff, words = get(ws_a) - get(ws_b), ws_a["words"]
    est = float(diff.sum() / words.sum())
    W = boot_weights(D, rng_str, n)
    reps = (W @ diff) / np.maximum(W @ words, 1.0)
    return est, float(reps.std(ddof=1))


def sn1_corpora(max_docs):
    cb = load_gate_corpus(max_docs)
    sy = data.load_corpus(SYN_DEV)
    guard_corpus(SYN_DEV)
    D = len(sy["doc_off"]) - 1
    if max_docs:                                   # smoke: documents after the synthetic dev, never the dev itself
        assert D >= SYN_DEV_DOCS + max_docs, (D, max_docs)
        sy = sub_corpus(sy, range(SYN_DEV_DOCS, SYN_DEV_DOCS + max_docs), f"{SYN_DEV}_smoke{max_docs}")
    else:
        nd = min(SYN_DEV_DOCS, D)
        sy = sub_corpus(sy, range(nd), f"{SYN_DEV}_first{nd}")
    return {"control_b_gate": cb, "syn_dev": sy}


def cmd_sn1(a):
    t0 = time.time()
    out = out_dir()
    corp = sn1_corpora(a.max_docs)
    ev_dir = cache_dir() / ("sn1" if not a.max_docs else f"sn1_max{a.max_docs}")
    ev_dir.mkdir(parents=True, exist_ok=True)
    only = set(a.ckpts.split(",")) if a.ckpts else None
    for tag, fam, phase in sn1_checkpoints():
        if only and tag not in only:
            continue
        if not ckpt_file(tag).exists():
            print("missing", tag)
            continue
        model, _ = load_model(tag, a.device)
        ab = Ablator(model, rng_string("SN1-shuf", tag))
        names = ablations(model.cfg["L"])
        if a.ablations:
            names = {k: v for k, v in names.items() if k in a.ablations.split(",")}
        plans = []
        devs = ("control_b_gate", "syn_dev") if phase == 2 else ("syn_dev",)
        for dev in devs:
            plans += [(dev, n, sp) for n, sp in names.items()]
        if phase == 2 and tag.endswith("_b0_s0") and not a.ablations:
            plans += [("control_b_gate", n, sp) for n, sp in per_layer_ablations(model.cfg["L"]).items()]
        for dev, name, spec in plans:
            p = ev_dir / f"{tag}__{dev}__{name.replace('@', '_')}.npz"
            if p.exists():
                continue
            tt = time.time()
            ab.set(spec, rng_string("SN1-shuf", tag, dev))
            ws = run_eval(model, corp[dev], a.device, a.micro)
            np.savez(p, **ws, wall=time.time() - tt)
            print(f"sn1 {tag:24} {dev:15} {name:16} {values_of(ws)['phone']:.4f}  {time.time() - tt:.1f} s", flush=True)
        del model, ab
    rec = sn1_summary(ev_dir, a)
    rec["wall_seconds"] = round(time.time() - t0, 1)
    (out / ("sn1.json" if not a.max_docs else f"sn1_max{a.max_docs}.json")).write_text(
        json.dumps(rec, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(json.dumps(rec["predictions"], ensure_ascii=False, indent=1))


def sn1_summary(ev_dir, a):
    def load(tag, dev, name):
        p = ev_dir / f"{tag}__{dev}__{name.replace('@', '_')}.npz"
        if not p.exists():
            return None
        z = np.load(p)
        return {k: z[k] for k in ("words", "phone", "delta", "gamma")}
    rows = []
    fams = {}
    for tag, fam, phase in sn1_checkpoints():
        for dev in (("control_b_gate", "syn_dev") if phase == 2 else ("syn_dev",)):
            base = load(tag, dev, "base")
            if base is None:
                continue
            names = list(ablations(10)) + (list(per_layer_ablations(10)) if dev == "control_b_gate" else [])
            for name in names[1:]:
                x = load(tag, dev, name)
                if x is None:
                    continue
                r = {"checkpoint": tag, "family": fam, "phase": phase, "dev": dev, "ablation": name}
                for key in ("total", "phone", "delta", "gamma"):
                    est, se = boot_delta(x, base, rng_string("SN1-boot", dev), key=key)
                    r[key] = {"d": est, "se": se}
                rows.append(r)
                fams.setdefault((fam, phase, dev, name), []).append(r)
    agg = []
    for (fam, phase, dev, name), rs in sorted(fams.items()):
        ds = [r["total"]["d"] for r in rs]
        se = statistics.fmean(r["total"]["se"] for r in rs)
        sd = statistics.stdev(ds) if len(ds) > 1 else 0.0
        sig = max(sd, se)
        mean = statistics.fmean(ds)
        agg.append({"family": fam, "phase": phase, "dev": dev, "ablation": name, "checkpoints": len(rs),
                    "d_total_mean": mean, "sigma": sig, "d_total": ds,
                    # house rule (Ο5δ §Σ): mean > 0, mean >= 2σ and every checkpoint > 0
                    "harm_2sigma": mean > 0 and mean >= 2 * sig and all(x > 0 for x in ds),
                    "abs_lt_2sigma": abs(statistics.fmean(ds)) < 2 * sig,
                    **{f"d_{k}_mean": statistics.fmean(r[k]["d"] for r in rs) for k in ("phone", "delta", "gamma")}})
    pred = {}
    for g in agg:
        key = f"{g['family']}_p{g['phase']}_{g['dev']}"
        if g["ablation"] in ("pair30", "pair31"):        # 19 s, 50 s
            pred.setdefault("alpha_slow_pairs_small", {}).setdefault(key, {})[g["ablation"]] = {
                "d": g["d_total_mean"], "2sigma": 2 * g["sigma"], "prediction_falls": g["harm_2sigma"]}
        if g["ablation"] == "parity50" and g["phase"] == 1:
            pred.setdefault("beta_parity_learned", {})[key] = {
                "d": g["d_total_mean"], "2sigma": 2 * g["sigma"], "prediction_falls_S2_does_not_run": g["abs_lt_2sigma"]}
        if g["ablation"] == "content_k20_23":
            pred.setdefault("gamma_k20_23_expendable", {})[key] = {
                "d": g["d_total_mean"], "2sigma": 2 * g["sigma"], "prediction_falls_S3_does_not_run": g["harm_2sigma"]}
    g_of = {(g["family"], g["phase"], g["dev"], g["ablation"]): g for g in agg}
    b = g_of.get(("main", 1, "syn_dev", "parity50"))
    c = g_of.get(("main", 2, "control_b_gate", "content_k20_23"))
    al = [g_of.get(("main", 2, "control_b_gate", f"pair{j}")) for j in (30, 31)]
    pred["verdicts"] = {
        "alpha_falls": None if None in al else any(g["harm_2sigma"] for g in al),
        "alpha_rule": "the single judge of (α): main, final checkpoints, Control B gate subset; falls if removing "
                      "pair30 (19 s) or pair31 (50 s) harms by the house rule (>= 2σ); the rest is descriptive",
        "S2_runs": None if b is None else not b["abs_lt_2sigma"],
        "S2_rule": "Σ2 runs only if parity50 on the main Phase-1 base (synthetic dev) changes the nats by >= 2σ",
        "S3_runs": None if c is None else not c["harm_2sigma"],
        "S3_rule": "Σ3 runs only if removing the content of the index pairs k = 20-23 on the final main checkpoints "
                   "(Control B gate subset) does not harm by >= 2σ",
        "note": "Σ2 / Σ3 are main arms (Ο5δ §Σ); the other families are descriptive; Σ2/Σ3 also need their own "
                "pre-registration and Στεφ's go"}
    return {"id": f"{DATE}/{STAGE}/sn1", "prereg_commit": a.prereg_commit,
            "metric": "Δ nats per word (ablated - base; phone + δ + γ = total; words not first in their document), "
                      "σ = max(sd over the family's checkpoints, mean bootstrap SE over documents, 1000 x)",
            "time_periods_s": list(S.TIME_PERIODS), "pair_index": "0-23 index pairs (base 10000), 24-31 time pairs",
            "rows": rows, "families": agg, "predictions": pred,
            "note": "descriptive: no Υ7Α decision depends on ΣΝ1 (§2.4)"}


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--prereg-commit", default="")
        q.add_argument("--max-docs", type=int, default=0, help="smoke only: first N documents")
        q.add_argument("--device", default="cuda")
        q.add_argument("--micro", type=int, default=16)
    q = sub.add_parser("subset")
    q.add_argument("--hours", type=float, default=GATE_HOURS)
    q = sub.add_parser("tune")
    q.add_argument("--max-docs", type=int, default=0)
    q.add_argument("--grid", default="", help="smoke only: grid of pen_ins + pen_del (comma separated)")
    q.add_argument("--force", action="store_true")
    q.add_argument("--blind-variant", default=BLIND_VARIANT, choices=BLIND_VARIANTS, help="smoke only")
    q = sub.add_parser("gate")
    common(q)
    q.add_argument("--silence-rule", default=SILENCE_RULE, choices=SILENCE_RULES, help="smoke only")
    q.add_argument("--kinds", default="", help="smoke only: e.g. without,mfa,real (the oracle gate)")
    q.add_argument("--blind-variant", default=BLIND_VARIANT, choices=BLIND_VARIANTS, help="smoke only")
    q.add_argument("--bases", type=int, nargs="+", default=list(BASES))
    q.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    q = sub.add_parser("curve")
    common(q)
    q.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    q.add_argument("--only", default="", help="smoke only: comma-separated condition names")
    q.add_argument("--blind-variant", default=BLIND_VARIANT, choices=BLIND_VARIANTS, help="smoke only")
    q = sub.add_parser("sn1")
    common(q)
    q.add_argument("--ckpts", default="", help="smoke only: comma-separated checkpoint tags")
    q.add_argument("--ablations", default="", help="smoke only: comma-separated ablation names")
    a = p.parse_args()
    {"subset": cmd_subset, "tune": cmd_tune, "gate": cmd_gate, "curve": cmd_curve, "sn1": cmd_sn1}[a.cmd](a)


if __name__ == "__main__":
    main()
