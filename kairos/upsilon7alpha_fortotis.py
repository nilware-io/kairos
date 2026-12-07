# SPDX-License-Identifier: MIT
"""Υ7Α loader (φορτωτής): sources, clip plan, targets, augmentation, feeding cochleas Κ and Γ.

Pre-registration: kairos/runs/2026-12-05/upsilon7alpha_fortotis/prereg.md (written 19:05 EET,
before any run on data). Spec: v3 §2.6, §2.8, §2.11 and the addenda of §2.15 (Κ streamed in C++ on
the CPU, Γ streamed on the GPU, womb on Γ only, float32, 0.5 s warm-up, 4 ms grid, 84 channels).

Pieces:
- Sources (`Pigi*`): one per dataset/split. Each lists its items (durations), loads any
  [t0, t0 + dur) of an item as mono float64 at 48 kHz (zeros outside the item; polyphase with
  `upsilon7alpha_migmata.pros_48k`, band-limited at the source's own Nyquist) and gives the
  item's targets. A and B are decoded on demand from /mnt/c/kairos through the frame index
  (`upsilon7alpha_audio.Collection`); their names come from collections.json (outside git).
- `Programma`: which clip goes to (step, lane). Clips are fixed: every item is tiled in L = 4 s
  clips (tail >= L/2 kept end-aligned), each preceded by 0.5 s of warm-up (the real audio before
  it, zeros at the item start). Domain of lane l at step s = (l + s) mod 3 (supervised mix, no
  domain label at the input) or "proaskisi" (pretraining, A + B-train). Inside a domain the k-th
  draw is perm_{d,e}[k mod N_d], e = k // N_d, perm from
  rng_for("20261205:upsilon7alpha:fortotis:<d>:epoch:<e>"): per-hour weighting, each clip once
  per epoch. Pure function of (step, lane), so resuming at any step is exact (every step resets).
  The guard (`elegxos`) refuses any training source that touches a tuning or test set.
- `paragogi(apospasma)`: audio of one clip (warm-up + clip, 216 000 samples), augmented with
  `upsilon7alpha_epafxiseis` (frozen per clip, same audio for Κ and Γ), plus its grid targets.
- `ProfortosiIxou`: process pool producing clips ahead of the consumer, ordered by step.
- `FortotisGamma`: batches (B, 216 000) float32 for Γ on the GPU (`gamma_bins` resets, applies
  the womb cutoff of the consuming step if any, and drops the warm-up bins).
- `FortotisK`: the same clips through `MixaniProfortosis` (Κ in C++ threads, input gain +7.6 dB,
  no womb), warm-up bins dropped, targets attached.
Both report the GPU-wait metric (steps whose batch was not ready, after the first 5).

Privacy: clip ids are "<source>:<item position>:<start sample>"; for A/B the position is the
frame
index position, never a name; ids go only into RNG strings. Only aggregates are written.

CLI (gates of prereg §6, under `heavy`):
  python upsilon7alpha_fortotis.py pyli --arm {ixos,K,G} --programma {epivlepomeno,proaskisi}
         --workers W --steps N --period T --out FILE.json
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import functools
import json
import math
import multiprocessing as mp
import os
import re
import resource
import struct
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np                                     # noqa: E402

import upsilon7alpha_epafxiseis as E                   # noqa: E402
import upsilon7alpha_koxleias as K                     # noqa: E402
import upsilon7alpha_migmata as M                      # noqa: E402

HERE = Path(__file__).resolve().parent
HOME = Path.home()
DATA = M.DATA
CACHE_U7 = HOME / ".cache/kairos/upsilon7alpha"
LIBRI_DEV_ROOT = CACHE_U7 / "librispeech/LibriSpeech"              # dev-clean (timing proxy, Σ0 δβ)
LIBRI_TRAIN_ROOT = HOME / ".cache/kairos/datasets/librispeech/LibriSpeech"   # train-clean-100 (pool chapters only)
ALIGN_ROOT = HOME / ".cache/kairos/stage5/zenodo/x"                 # MFA TextGrids, Zenodo 2619474
OUT = HERE / "runs/2026-12-05/upsilon7alpha_fortotis"

FS = 48000
GRID_MS = 4.0
BIN = 192
L_S = 4.0
WARMUP_S = 0.5
N_CLIP = int(L_S * FS)
N_WARM = int(WARMUP_S * FS)
N_SEG = N_CLIP + N_WARM
BINS_WARM = N_WARM // BIN
BINS_CLIP = N_CLIP // BIN
KERDOS_K_DB = 7.6                    # shared Κ input gain: +7.6 dB, the shared-gain rule on the real tuning
                                     # sets (omilia/vathmonomisi.md), adopted by Στεφ 5/12/2026 ~21:55 EET.
                                     # Supersedes +8.6 dB (shd.md, 15:29; frozen until 21:55).
KERDOS_G_DB = 2.0                    # Γ input gain, dB re ParametroiGamma.gain = 1 (1 unit = 1 Pa), same
                                     # shared-gain rule on the real tuning sets (omilia/vathmonomisi.md, 20:23);
                                     # confirmed by Στεφ 5/12/2026 ~21:55 EET (not the wide-range +15.4)
B_DEFAULT = 32
MARGIN_S = 0.02                      # native-rate margin around a load (resampler edges)

OMILIA, MOUSIKI, ALLOI, PROASKISI = "omilia", "mousiki", "alloi", "proaskisi"
PEDIA = (OMILIA, MOUSIKI, ALLOI)
SEED_PLAN = "20261205:upsilon7alpha:fortotis"
SEED_IDMT = "20261205:upsilon7alpha:idmt-split"
SEED_DCASE = "20261205:upsilon7alpha:dcase-rythmisi"
SYGXONEFSI_S = 0.030                 # music (v2) and other sounds (session): onsets < 30 ms merged
ADIAFORO_S = 0.050                   # don't-care zone starts 50 ms after an event onset (v2)
SIOPI_MIN_S = 0.030                  # silence-head intervals (words tier, empty) >= 30 ms
SIL_PHONES = {"", "sil", "sp"}

FSD_LIST_SHA = {"ekpaideusi": "274fdacbd6a27707337bbb5bb81d1f6b1826910aa98ceb8de6a0a95faf20b6d5",
                "rythmisi": "1938b778d44820f9fde17c5116101e02ada62d72d3e8647ec5f3e24738b212f2"}
FSD_TEST_POOLS = ("dokimi_atheato", "dokimi_gnosto")
MAESTRO_LIST_SHA = "5f9dcd50f67a98b88c1d1f0f5b4189d0b1f30dcae3af72ecae7d90911aa0e98c"


def rng_for(s: str) -> np.random.Generator:
    return K.rng_for(s)


# ---------------------------------------------------------------- targets

@dataclass
class Stoxoi:
    """Item-level targets in seconds of the item timeline."""
    enarxeis: np.ndarray = field(default_factory=lambda: np.zeros(0))       # onset times
    adiafora: list = field(default_factory=list)                             # don't-care (a, b)
    siopi: Optional[list] = None                                             # speech: silences (a, b)
    tautotites: Optional[list] = None                                        # speech: phone per onset


def sygxonefsi(t: np.ndarray, d: float = SYGXONEFSI_S) -> np.ndarray:
    """Onsets closer than d to the last kept one are merged into it (keep the first)."""
    t = np.sort(np.asarray(t, np.float64))
    out = []
    for x in t:
        if not out or x - out[-1] >= d:
            out.append(x)
    return np.asarray(out, np.float64)


def stoxoi_plegmatos(st: Optional[Stoxoi], t0: float, n_bins: int = BINS_CLIP, grid_s: float = GRID_MS / 1000):
    """Grid targets of the clip [t0, t0 + n_bins * grid) (warm-up excluded).

    Returns dict: enarxeis_s (onsets relative to t0), plithos (onsets per bin, int16),
    metatopisi (offset of the first onset inside its bin, 0..1, NaN where none), adiafora (bool),
    siopi (bool or None), tautotites (list or None)."""
    dur = n_bins * grid_s
    out = {"plithos": np.zeros(n_bins, np.int16), "metatopisi": np.full(n_bins, np.nan, np.float32),
           "adiafora": np.zeros(n_bins, bool), "siopi": None, "tautotites": None,
           "enarxeis_s": np.zeros(0)}
    if st is None:
        return out
    t = np.asarray(st.enarxeis, np.float64) - t0
    keep = (t >= 0) & (t < dur)
    t = t[keep]
    out["enarxeis_s"] = t
    b = np.minimum((t / grid_s).astype(np.int64), n_bins - 1)
    np.add.at(out["plithos"], b, 1)
    for tb, bb in sorted(zip(t, b), reverse=True):        # first onset of each bin wins
        out["metatopisi"][bb] = tb / grid_s - bb
    centres = (np.arange(n_bins) + 0.5) * grid_s
    for a, z in st.adiafora:
        out["adiafora"] |= (centres >= a - t0) & (centres < z - t0)
    if st.siopi is not None:
        s = np.zeros(n_bins, bool)
        for a, z in st.siopi:
            s |= (centres >= a - t0) & (centres < z - t0)
        out["siopi"] = s
    if st.tautotites is not None:
        out["tautotites"] = [p for p, k in zip(st.tautotites, keep) if k]
    return out


# ---------------------------------------------------------------- parsers (no new dependency)

_TIER = re.compile(r'item \[\d+\]:')
_IV = re.compile(r'xmin = ([-\d.]+)\s+xmax = ([-\d.]+)\s+text = "(.*)"')


def read_textgrid(txt: str) -> dict:
    """Praat TextGrid (long form) -> {tier name: [(start_s, end_s, text)]}, plus 'xmax'."""
    tiers = {}
    for block in _TIER.split(txt)[1:]:
        name = re.search(r'name = "(.*)"', block).group(1)
        tiers[name] = [(float(a), float(b), t) for a, b, t in _IV.findall(block)]
    m = re.search(r'xmax = ([\d.]+)', txt)
    tiers["xmax"] = float(m.group(1)) if m else 0.0
    return tiers


def stoxoi_omilias(txt: str) -> Stoxoi:
    """Speech targets from an MFA TextGrid (prereg §5): onsets of non-silence phones (spn: one
    onset), phone identity without stress, silences = empty word intervals >= 30 ms."""
    tg = read_textgrid(txt)
    on, ids = [], []
    for a, b, p in tg.get("phones", []):
        if p.strip().lower() in SIL_PHONES:
            continue
        on.append(a)
        ids.append(re.sub(r"\d", "", p.strip().upper()) if p.strip().lower() != "spn" else "spn")
    sil = [(a, b) for a, b, w in tg.get("words", []) if not w.strip() and b - a >= SIOPI_MIN_S - 1e-9]
    return Stoxoi(np.asarray(on, np.float64), [], sil, ids)


def _vlq(d: bytes, i: int):
    v = 0
    while True:
        c = d[i]
        i += 1
        v = (v << 7) | (c & 0x7F)
        if not c & 0x80:
            return v, i


def midi_enarxeis(data: bytes) -> np.ndarray:
    """Note-on (velocity > 0) times in seconds of a Standard MIDI File (format 0/1, PPQ division),
    all tracks and channels, through the merged tempo map (default 500000 us per quarter)."""
    if data[:4] != b"MThd":
        raise ValueError("not a MIDI file")
    hl = struct.unpack(">I", data[4:8])[0]
    _fmt, ntr, div = struct.unpack(">HHH", data[8:14])
    if div & 0x8000:
        raise ValueError("SMPTE division not supported")
    i = 8 + hl
    tempos, notes = [], []
    for _ in range(ntr):
        while data[i:i + 4] != b"MTrk":            # skip alien chunks
            i += 8 + struct.unpack(">I", data[i + 4:i + 8])[0]
        n = struct.unpack(">I", data[i + 4:i + 8])[0]
        j, end, tick, status = i + 8, i + 8 + n, 0, 0
        while j < end:
            dt, j = _vlq(data, j)
            tick += dt
            c = data[j]
            if c == 0xFF:
                typ = data[j + 1]
                ln, j = _vlq(data, j + 2)
                if typ == 0x51 and ln == 3:
                    tempos.append((tick, int.from_bytes(data[j:j + 3], "big")))
                j += ln
                if typ == 0x2F:
                    break
                continue
            if c in (0xF0, 0xF7):
                ln, j = _vlq(data, j + 1)
                j += ln
                continue
            if c & 0x80:
                status, j = c, j + 1
            hi = status & 0xF0
            if hi in (0xC0, 0xD0):
                j += 1
                continue
            a, b = data[j], data[j + 1]
            j += 2
            if hi == 0x90 and b > 0:
                notes.append(tick)
        i = end
    tempos.sort()
    # piecewise-linear tick -> seconds
    seg_t, seg_s, seg_tempo = [0], [0.0], [500000]
    for tk, tp in tempos:
        if tk == seg_t[-1]:
            seg_tempo[-1] = tp
            continue
        seg_s.append(seg_s[-1] + (tk - seg_t[-1]) * seg_tempo[-1] / 1e6 / div)
        seg_t.append(tk)
        seg_tempo.append(tp)
    notes = np.sort(np.asarray(notes, np.int64))
    k = np.searchsorted(np.asarray(seg_t), notes, side="right") - 1
    st, ss, sp = np.asarray(seg_t), np.asarray(seg_s), np.asarray(seg_tempo, np.float64)
    return ss[k] + (notes - st[k]) * sp[k] / 1e6 / div


def idmt_enarxeis(xml_text: str) -> np.ndarray:
    root = ET.fromstring(xml_text)
    return np.asarray(sorted(float(e.findtext("onsetSec")) for e in root.iter("event")), np.float64)


def dcase_stoxoi(csv_text: str) -> Stoxoi:
    """DCASE 2021 task 5 annotation: rows with any POS -> onset + don't-care [onset + 50 ms, end];
    rows with UNK and no POS -> don't-care [start, end] (prereg §5)."""
    rows = list(csv.reader(csv_text.splitlines()))
    on, dc = [], []
    for r in rows[1:]:
        if len(r) < 4:
            continue
        a, b = float(r[1]), float(r[2])
        lab = [x.strip().upper() for x in r[3:]]
        if "POS" in lab:
            on.append(a)
            dc.append((a + ADIAFORO_S, b))
        elif "UNK" in lab:
            dc.append((a, b))
    return Stoxoi(sygxonefsi(on), dc)


# ---------------------------------------------------------------- sources

class Pigi:
    """A dataset split. Subclasses set onoma, pedio, rolos ('ekpaideusi', 'rythmisi', 'dokimi',
    'metrisi') and implement _diarkeies(), _native(i, a, b) -> (mono float array, sr) of native
    samples [a, b) and stoxoi(i)."""
    onoma = "pigi"
    pedio = PROASKISI
    rolos = "ekpaideusi"

    def __getstate__(self):           # lazy handles are rebuilt in each worker
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_h")}

    def diarkeies(self) -> np.ndarray:
        if getattr(self, "_hdur", None) is None:
            self._hdur = np.asarray(self._diarkeies(), np.float64)
        return self._hdur

    def native_sr(self, i: int) -> int:
        raise NotImplementedError

    def n_native(self, i: int) -> int:
        raise NotImplementedError

    def fortosi(self, i: int, s0: int, n: int) -> np.ndarray:
        """48 kHz samples [s0, s0 + n) of item i (s0 may be < 0; zeros outside the item)."""
        import math as _m
        sr = self.native_sr(i)
        out = np.zeros(n, np.float64)
        if sr == FS:
            a, b = max(0, s0), min(self.n_native(i), s0 + n)
            if b > a:
                out[a - s0:b - s0] = self._native(i, a, b)
            return out
        g = _m.gcd(int(sr), FS)
        q = int(sr) // g                                  # native step whose 48 kHz position is integer
        up = FS // g
        marg = int(MARGIN_S * sr)
        a = max(0, (((s0 * sr) // FS - marg) // q) * q)
        b = min(self.n_native(i), -(-((s0 + n) * sr) // FS) + marg)
        if b <= a:
            return out
        y = M.pros_48k(self._native(i, a, b), sr)
        off = a // q * up                                 # 48 kHz index of native sample a
        lo, hi = max(s0, off), min(s0 + n, off + len(y))
        if hi > lo:
            out[lo - s0:hi - s0] = y[lo - off:hi - off]
        # zero what lies beyond the item end at 48 kHz (resampler tail)
        end48 = int(self.n_native(i) * FS // sr)
        if s0 + n > end48:
            out[max(0, end48 - s0):] = 0.0
        return out

    def stoxoi(self, i: int) -> Optional[Stoxoi]:
        return None

    def elegxos(self) -> dict:
        return {}


class PigiLibri(Pigi):
    """LibriSpeech utterances with MFA TextGrids. `kefalaia`: 'subset/spk/chap' strings."""
    pedio = OMILIA

    def __init__(self, onoma, kefalaia, audio_root, align_root, rolos="ekpaideusi", exclude_speakers=(),
                 only_speakers=None, apagoreumena=()):
        self.onoma, self.rolos = onoma, rolos
        self.apagoreumenoi = set(int(x) for x in exclude_speakers)   # speakers that must not appear
        self.audio_root, self.align_root = Path(audio_root), Path(align_root)
        self.items = []
        for ch in sorted(kefalaia):
            sub, spk, chap = ch.split("/")
            if int(spk) in set(exclude_speakers) or (only_speakers is not None and int(spk) not in set(only_speakers)):
                continue
            for tg in sorted((self.align_root / sub / spk / chap).glob("*.TextGrid")):
                fl = self.audio_root / sub / spk / chap / (tg.stem + ".flac")
                if fl.exists():
                    self.items.append((ch, str(tg), str(fl)))
        self.kefalaia = sorted({c for c, _, _ in self.items})
        self.apagoreumena = set(apagoreumena)

    def _info(self, i):
        import soundfile as sf
        c = getattr(self, "_hinfo", None)
        if c is None:
            c = self._hinfo = {}
        if i not in c:
            inf = sf.info(self.items[i][2])
            c[i] = (inf.samplerate, inf.frames)
        return c[i]

    def _diarkeies(self):
        return [self._info(i)[1] / self._info(i)[0] for i in range(len(self.items))]

    def native_sr(self, i):
        return self._info(i)[0]

    def n_native(self, i):
        return self._info(i)[1]

    def _native(self, i, a, b):
        import soundfile as sf
        x, _ = sf.read(self.items[i][2], start=a, stop=b, dtype="float64", always_2d=True)
        return x.mean(1)

    def stoxoi(self, i):
        return stoxoi_omilias(Path(self.items[i][1]).read_text(encoding="utf-8"))

    def elegxos(self):
        bad = [c for c in self.kefalaia if c in self.apagoreumena]
        bad_spk = [c for c in self.kefalaia if int(c.split("/")[1]) in self.apagoreumenoi]
        return {"kefalaia": len(self.kefalaia), "items": len(self.items), "forbidden_hits": len(bad) + len(bad_spk)}


class PigiWav(Pigi):
    """WAV/FLAC files (any rate, any channels). items: list of (path, stoxoi_fn or None)."""

    def __init__(self, onoma, pedio, items, rolos="ekpaideusi", elegxos_info=None):
        self.onoma, self.pedio, self.rolos = onoma, pedio, rolos
        self.items = list(items)
        self.elegxos_info = dict(elegxos_info or {})

    def elegxos(self):
        return dict(self.elegxos_info)

    def _info(self, i):
        import soundfile as sf
        c = getattr(self, "_hinfo", None)
        if c is None:
            c = self._hinfo = {}
        if i not in c:
            inf = sf.info(self.items[i][0])
            c[i] = (inf.samplerate, inf.frames)
        return c[i]

    def _diarkeies(self):
        return [self._info(i)[1] / self._info(i)[0] for i in range(len(self.items))]

    def native_sr(self, i):
        return self._info(i)[0]

    def n_native(self, i):
        return self._info(i)[1]

    def _native(self, i, a, b):
        import soundfile as sf
        x, _ = sf.read(self.items[i][0], start=a, stop=b, dtype="float64", always_2d=True)
        return x.mean(1)

    def stoxoi(self, i):
        f = self.items[i][1]
        return None if f is None else f()


def _maestro_st(midi_path):
    return Stoxoi(sygxonefsi(midi_enarxeis(Path(midi_path).read_bytes())))


def _idmt_st(xml_path):
    return Stoxoi(sygxonefsi(idmt_enarxeis(Path(xml_path).read_text(encoding="utf-8"))))


def _dcase_st(csv_path):
    return dcase_stoxoi(Path(csv_path).read_text(encoding="utf-8"))


def pigi_maestro(split="train", root=None, ypo=None):
    root = Path(root or DATA / "maestro")
    ypo_p = Path(ypo or CACHE_U7 / "migmata/maestro_ypo.json")
    sel = json.loads(ypo_p.read_text())
    rows = {r["audio_filename"]: r for r in csv.DictReader(open(root / "maestro-v3.0.0.csv"))}
    items = [(str(root / "maestro-v3.0.0" / a), functools.partial(_maestro_st, str(root / "maestro-v3.0.0" / rows[a]["midi_filename"])))
             for a in sel[split]]
    others = {a for s, v in sel.items() if s != split for a in v}
    info = {"files": len(items), "list_sha256_ok": M.sha256_file(ypo_p) == MAESTRO_LIST_SHA,
            "forbidden_hits": len(set(sel[split]) & others)}
    return PigiWav(f"maestro_{split}", MOUSIKI, items,
                   rolos={"train": "ekpaideusi", "validation": "rythmisi"}.get(split, "dokimi"), elegxos_info=info)


def idmt_split(loops: list, seed: str = SEED_IDMT) -> dict:
    """prereg §1: loops sorted, permuted, 70 / 15 / 15 (round), the rest to the test."""
    loops = sorted(loops)
    perm = [loops[k] for k in rng_for(seed).permutation(len(loops))]
    n_tr, n_tu = round(0.70 * len(loops)), round(0.15 * len(loops))
    return {"ekpaideusi": sorted(perm[:n_tr]), "rythmisi": sorted(perm[n_tr:n_tr + n_tu]),
            "dokimi": sorted(perm[n_tr + n_tu:])}


def pigi_idmt(rolos="ekpaideusi", root=None):
    root = Path(root or DATA / "idmt_smt_drums_v2")
    loops = sorted(p.name.split("#")[0] for p in (root / "annotation_xml").glob("*#MIX.xml"))
    sp = idmt_split(loops)
    items = [(str(root / "audio" / f"{lp}#MIX.wav"), functools.partial(_idmt_st, str(root / "annotation_xml" / f"{lp}#MIX.xml")))
             for lp in sp[rolos]]
    others = {lp for r, v in sp.items() if r != rolos for lp in v}
    info = {"loops": len(sp[rolos]), "forbidden_hits": len(set(sp[rolos]) & others),
            "split_sizes": {k: len(v) for k, v in sp.items()}}
    return PigiWav(f"idmt_{rolos}", MOUSIKI, items, rolos=rolos, elegxos_info=info)


def dcase_split(files: list, seed: str = SEED_DCASE) -> dict:
    files = sorted(files)
    perm = [files[k] for k in rng_for(seed).permutation(len(files))]
    n_tu = max(1, round(0.1 * len(files)))
    return {"rythmisi": sorted(perm[:n_tu]), "ekpaideusi": sorted(perm[n_tu:])}


def pigi_dcase(rolos="ekpaideusi", root=None):
    root = Path(root or DATA / "dcase_bioacoustic/Development_Set")
    tr = root / "Training_Set"
    files = [p.relative_to(tr).as_posix() for p in tr.glob("*/*.wav")]
    sp = dcase_split(files)
    items = [(str(tr / f), functools.partial(_dcase_st, str(tr / f[:-4]) + ".csv")) for f in sp[rolos]]
    other = sp["rythmisi" if rolos == "ekpaideusi" else "ekpaideusi"]
    info = {"files": len(sp[rolos]), "split_sizes": {k: len(v) for k, v in sp.items()},
            "forbidden_hits": len(set(sp[rolos]) & set(other)) + sum("Validation_Set" in x[0] for x in items)}
    return PigiWav(f"dcase_{rolos}", ALLOI, items, rolos=rolos, elegxos_info=info)


class PigiScaper(Pigi):
    """FSD50K Scaper mixes of a pool (prereg_epsilon §4, amendment A2), rendered in memory."""
    pedio = ALLOI

    def __init__(self, pool="ekpaideusi", n_mix=None, cache=None):
        self.pool = pool
        self.onoma = f"fsd50k_{pool}"
        self.rolos = "dokimi" if pool in FSD_TEST_POOLS else pool
        self.cache = Path(cache or M.CACHE)
        self.n_mix = M.MIGMATA[pool] if n_mix is None else n_mix

    def _clips(self):
        if getattr(self, "_hclips", None) is None:
            self._hclips = json.loads((self.cache / f"dexameni_{self.pool}.json").read_text())
        return self._hclips

    def _spec(self, i):
        return M.prodiagrafi_migmatos(self.pool, i, self._clips())

    def _diarkeies(self):
        return [M.DIARKEIA] * self.n_mix

    def native_sr(self, i):
        return M.SR

    def n_native(self, i):
        return int(M.DIARKEIA * M.SR)

    def _native(self, i, a, b):
        c = getattr(self, "_hlast", None)
        if c is None or c[0] != i:
            y, _ = M.apodosi(self._spec(i), self.cache / "fg")
            c = self._hlast = (i, y)
        return c[1][a:b]

    def stoxoi(self, i):
        ev = self._spec(i)["events"]
        return Stoxoi(sygxonefsi([e["onset"] for e in ev]),
                      [(e["onset"] + ADIAFORO_S, e["onset"] + e["duration"]) for e in ev])

    def elegxos(self):
        mine = {c["id"] for c in self._clips()}
        hits = 0
        for t in FSD_TEST_POOLS + (("rythmisi",) if self.pool == "ekpaideusi" else ()):
            f = self.cache / f"dexameni_{t}.json"
            if f.exists():
                hits += len(mine & {c["id"] for c in json.loads(f.read_text())})
        sha = M.sha256_file(self.cache / f"dexameni_{self.pool}.json")
        return {"clips": len(mine), "forbidden_hits": hits, "list_sha256_ok": sha == FSD_LIST_SHA.get(self.pool, sha)}


class PigiSyllogi(Pigi):
    """Private collection A or B, decoded on demand (frame index). B: frozen hold-out excluded."""
    pedio = PROASKISI

    def __init__(self, label, index_dir=None, coll_map=None, exclude_holdout=True):
        import upsilon7alpha_audio as AU
        import upsilon7alpha_dedomena as D
        self.label, self.onoma = label, f"syllogi_{label}"
        self.index_dir = Path(index_dir or AU.INDEX_DIR)
        self.name = D.coll(label, coll_map, self.index_dir)
        doc = json.loads((self.index_dir / f"{self.name}.json").read_text())
        hold = set()
        if label == "B" and exclude_holdout:
            hold = D.load_holdout_B(index_dir=self.index_dir, coll_map=coll_map)
        self.n_holdout = len(hold)
        self.idx = [i for i in range(len(doc["files"])) if i not in hold]
        self._hfiles = [doc["files"][i] for i in self.idx]
        self.files_meta = [(f["sr"], f["n_samples"], f["channels"]) for f in self._hfiles]
        self.hold = hold

    def _coll(self):
        if getattr(self, "_hcoll", None) is None:
            import upsilon7alpha_audio as AU
            self._hcoll = AU.Collection(self.name, out=self.index_dir, check=False)
        return self._hcoll

    def _diarkeies(self):
        return [n / sr for sr, n, _ in self.files_meta]

    def native_sr(self, i):
        return self.files_meta[i][0]

    def n_native(self, i):
        return self.files_meta[i][1]

    def _native(self, i, a, b):
        return self._coll().segment(self.idx[i], a, b - a).mean(1, dtype=np.float64)

    def elegxos(self):
        return {"files": len(self.idx), "holdout_excluded": self.n_holdout,
                "forbidden_hits": len(set(self.idx) & self.hold)}


class PigiSynthetiki(Pigi):
    """Synthetic source for tests: items of given durations and native rate; clicks at known onsets."""

    def __init__(self, onoma, pedio, diarkeies, sr=FS, rolos="ekpaideusi", onset_every=0.25):
        self.onoma, self.pedio, self.rolos, self.sr = onoma, pedio, rolos, int(sr)
        self.d = list(diarkeies)
        self.onset_every = onset_every

    def _diarkeies(self):
        return [int(d * self.sr) / self.sr for d in self.d]

    def native_sr(self, i):
        return self.sr

    def n_native(self, i):
        return int(self.d[i] * self.sr)

    def _native(self, i, a, b):
        n = np.arange(a, b)
        rng = np.random.default_rng(1000 + i)
        base = 0.01 * np.sin(2 * np.pi * (220 + 20 * i) * n / self.sr)
        x = base + 0.0 * rng.standard_normal(len(n))
        per = int(self.onset_every * self.sr)
        x[(n % per) < 32] += 0.5
        return x

    def stoxoi(self, i):
        t = np.arange(0, self.d[i], self.onset_every)
        st = Stoxoi(t, [(a + ADIAFORO_S, a + 0.1) for a in t] if self.pedio == ALLOI else [])
        if self.pedio == OMILIA:
            st.siopi, st.tautotites = [(0.0, 0.05)], ["AH"] * len(t)
        return st


# ---------------------------------------------------------------- plan

@dataclass(frozen=True)
class Apospasma:
    pedio: str
    pigi: int            # source index inside its domain
    stoixeio: int        # item index inside the source
    s0: int              # clip start, 48 kHz samples in the item timeline (warm-up starts N_WARM earlier)
    clip_id: str
    step: int = -1
    lane: int = -1


def plakostrosi(dur_s: float, L: float = L_S) -> list:
    """Clip starts (s) of an item of `dur_s` seconds (prereg §2)."""
    if dur_s < L / 2:
        return []
    if dur_s < L:
        return [0.0]
    n = int(dur_s // L)
    starts = [k * L for k in range(n)]
    if dur_s - n * L >= L / 2:
        starts.append(dur_s - L)
    return starts


class Programma:
    """Clip plan. piges: {domain: [Pigi, ...]}; mode 'epivlepomeno' (domains of PEDIA, (l+s) mod 3)
    or 'proaskisi' (one domain). Training plans run the sealed-set guard."""

    def __init__(self, piges: dict, B: int = B_DEFAULT, mode: str = "epivlepomeno", ekpaideusi: bool = True,
                 pedia: Optional[tuple] = None):
        """pedia: a subset of PEDIA for a supervised plan without some domains (the transfer arm, v3
        §2.7: no speech); lanes cycle over the domains given, (l + s) mod len(pedia)."""
        self.piges, self.B, self.mode = piges, B, mode
        if pedia is not None and (mode != "epivlepomeno" or not set(pedia) <= set(PEDIA) or not pedia):
            raise ValueError(f"pedia {pedia} only for a supervised plan, a non-empty subset of {PEDIA}")
        self.pedia = tuple(d for d in PEDIA if d in pedia) if pedia is not None else (
            PEDIA if mode == "epivlepomeno" else (PROASKISI,))
        if set(piges) != set(self.pedia):
            raise ValueError(f"domains {sorted(piges)} != {sorted(self.pedia)}")
        self.elegxoi = {}
        if ekpaideusi:
            for d, lst in piges.items():
                for p in lst:
                    if p.rolos != "ekpaideusi":
                        raise RuntimeError(f"source {p.onoma} has role {p.rolos}: not allowed in a training plan")
                    if p.pedio != d:
                        raise RuntimeError(f"source {p.onoma} of domain {p.pedio} placed in {d}")
                    r = p.elegxos()
                    self.elegxoi[p.onoma] = r
                    if r.get("forbidden_hits", 0) or r.get("list_sha256_ok") is False:
                        raise RuntimeError(f"sealed-set guard failed for {p.onoma}: {r}")
        self.clips = {}
        for d in self.pedia:
            rows = []
            for j, p in enumerate(piges[d]):
                for i, dur in enumerate(p.diarkeies()):
                    for t in plakostrosi(float(dur)):
                        rows.append((j, i, int(round(t * FS))))
            self.clips[d] = np.asarray(rows, np.int64).reshape(-1, 3)
            if not len(rows):
                raise ValueError(f"domain {d}: no clips")
        self._perm = {}
        self._lock = threading.Lock()

    def hours(self) -> dict:
        return {d: round(len(c) * L_S / 3600, 3) for d, c in self.clips.items()}

    def pedio_of(self, step: int, lane: int) -> str:
        return self.pedia[(lane + step) % len(self.pedia)]

    def k_of(self, step: int, lane: int) -> int:
        """Index of this draw among all draws of its domain (steps 0..step-1, then lanes < lane)."""
        n = len(self.pedia)
        d = (lane + step) % n
        cnt = lambda s: sum(1 for l in range(self.B) if (l + s) % n == d)
        base = (step // n) * self.B if n > 1 else step * self.B
        if n > 1:
            base += sum(cnt(s) for s in range(step - step % n, step))
        rank = sum(1 for l in range(lane) if (l + step) % n == d)
        return base + rank

    def _perm_of(self, d: str, e: int) -> np.ndarray:
        with self._lock:
            key = (d, e)
            if key not in self._perm:
                if len(self._perm) > 8:
                    self._perm.clear()
                self._perm[key] = rng_for(f"{SEED_PLAN}:{d}:epoch:{e}").permutation(len(self.clips[d]))
            return self._perm[key]

    def apospasma(self, step: int, lane: int) -> Apospasma:
        d = self.pedio_of(step, lane)
        k = self.k_of(step, lane)
        N = len(self.clips[d])
        j, i, s0 = self.clips[d][int(self._perm_of(d, k // N)[k % N])]
        cid = f"{self.piges[d][j].onoma}:{int(i)}:{int(s0)}"
        return Apospasma(d, int(j), int(i), int(s0), cid, step, lane)


# ---------------------------------------------------------------- production of one clip

def paragogi(piges: dict, a: Apospasma, with_targets: bool = True) -> dict:
    """Audio (warm-up + clip, float32, N_SEG) augmented, and grid targets of clip `a`."""
    t = time.perf_counter
    t0 = t()
    p = piges[a.pedio][a.pigi]
    x = p.fortosi(a.stoixeio, a.s0 - N_WARM, N_SEG)
    t1 = t()
    y, e = E.epafxisi_apospasmatos(x, a.clip_id, a.pedio)
    t2 = t()
    st = stoxoi_plegmatos(p.stoxoi(a.stoixeio), a.s0 / FS) if with_targets else None
    t3 = t()
    return {"audio": y, "stoxoi": st, "epafxisi": e.gia_json(), "pedio": a.pedio, "step": a.step,
            "lane": a.lane, "times": {"fortosi": t1 - t0, "epafxisi": t2 - t1, "stoxoi": t3 - t2},
            "pid": os.getpid(), "rss_gb": _peak_rss_gb()}


def _peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9


_PIGES = None


def _init_worker(piges):
    global _PIGES
    _PIGES = piges


def _job(a: Apospasma):
    return paragogi(_PIGES, a)


class ProfortosiIxou:
    """Process pool producing clips of steps [low, low + ahead_steps) ahead of the consumer.

    take(step, lane) blocks until that clip is ready (thread-safe; Κ producer threads call it);
    get_step(step) returns all lanes of a step (Γ consumer). A step leaves the window once all
    its lanes have been taken."""

    def __init__(self, programma: Programma, workers: int, ahead_steps: int = 8, start_step: int = 0,
                 n_steps: Optional[int] = None, inline: bool = False):
        self.pr, self.ahead = programma, max(1, ahead_steps)
        self.low = start_step
        self.end = None if n_steps is None else start_step + n_steps
        self.inline = inline
        if inline:
            self.ex = None
        else:
            ctx = mp.get_context("forkserver")
            self.ex = cf.ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker,
                                             initargs=(programma.piges,))
        self.futs: dict = {}
        self.taken: dict = {}
        self.lock = threading.Lock()
        self.worker_rss: dict = {}
        self.times: dict = {}
        with self.lock:
            self._refill()

    def _submit(self, a):
        if self.inline:
            f = cf.Future()
            f.set_result(paragogi(self.pr.piges, a))
            return f
        return self.ex.submit(_job, a)

    def _refill(self):
        for s in range(self.low, self.low + self.ahead):
            if self.end is not None and s >= self.end:
                break
            if s not in self.futs:
                self.futs[s] = [self._submit(self.pr.apospasma(s, l)) for l in range(self.pr.B)]

    def ready(self, step: int) -> bool:
        with self.lock:
            fs = self.futs.get(step)
            return fs is not None and all(f.done() for f in fs)

    def _record(self, r):
        self.worker_rss[r["pid"]] = max(self.worker_rss.get(r["pid"], 0.0), r["rss_gb"])
        dt = self.times.setdefault(r["pedio"], {"n": 0, "fortosi": 0.0, "epafxisi": 0.0, "stoxoi": 0.0})
        dt["n"] += 1
        for k, v in r["times"].items():
            dt[k] += v

    def take(self, step: int, lane: int) -> dict:
        with self.lock:
            if self.end is not None and step >= self.end:
                raise StopIteration
            if step not in self.futs:
                if step < self.low:
                    raise RuntimeError(f"step {step} already consumed")
                for s in range(self.low, step + 1):
                    if s not in self.futs:
                        self.futs[s] = [self._submit(self.pr.apospasma(s, l)) for l in range(self.pr.B)]
            f = self.futs[step][lane]
        r = f.result()
        with self.lock:
            self._record(r)
            tk = self.taken.setdefault(step, set())
            tk.add(lane)
            while self.low in self.taken and len(self.taken[self.low]) == self.pr.B:
                del self.taken[self.low]
                self.futs.pop(self.low, None)
                self.low += 1
            self._refill()
        return r

    def get_step(self, step: int) -> list:
        return [self.take(step, l) for l in range(self.pr.B)]

    def close(self):
        if self.ex is not None:
            for fs in self.futs.values():
                for f in fs:
                    f.cancel()
            self.ex.shutdown(wait=True, cancel_futures=True)
            self.ex = None

    def peak_rss_gb(self) -> dict:
        return {"workers": len(self.worker_rss), "sum_workers": sum(self.worker_rss.values()),
                "max_worker": max(self.worker_rss.values(), default=0.0)}


@dataclass
class Paketo:
    step: int
    audio: np.ndarray            # (B, N_SEG) float32, warm-up first
    stoxoi: list                 # per lane: grid targets (clip part only)
    pedia: list                  # per lane: domain (loss masks only; never an input)
    epafxiseis: list


class _Metro:
    """GPU-wait metric shared by both arms (as MixaniProfortosis.stats)."""

    def __init__(self, warmup_gets=5):
        self.warmup_gets = warmup_gets
        self.n_get = self.n_empty = self.n_get_steady = self.n_empty_steady = 0
        self.wait_seconds = 0.0

    def add(self, empty: bool, wait: float):
        self.wait_seconds += wait
        self.n_empty += empty
        if self.n_get >= self.warmup_gets:
            self.n_get_steady += 1
            self.n_empty_steady += empty
        self.n_get += 1

    def stats(self) -> dict:
        return {"n_get": self.n_get, "n_empty": self.n_empty, "n_get_steady": self.n_get_steady,
                "n_empty_steady": self.n_empty_steady,
                "empty_fraction_steady": self.n_empty_steady / max(1, self.n_get_steady),
                "wait_seconds": self.wait_seconds}


class FortotisGamma:
    """Batches for cochlea Γ (GPU): get() -> Paketo of the next step, in order."""

    def __init__(self, programma: Programma, workers: int = 16, ahead_steps: int = 12, start_step: int = 0,
                 n_steps: Optional[int] = None, inline: bool = False, warmup_gets: int = 5):
        self.ix = ProfortosiIxou(programma, workers, ahead_steps, start_step, n_steps, inline)
        self.next = start_step
        self.metro = _Metro(warmup_gets)

    def get(self) -> Paketo:
        t0 = time.perf_counter()
        empty = not self.ix.ready(self.next)
        rs = self.ix.get_step(self.next)
        self.metro.add(empty, time.perf_counter() - t0)
        self.next += 1
        return Paketo(rs[0]["step"], np.stack([r["audio"] for r in rs]), [r["stoxoi"] for r in rs],
                      [r["pedio"] for r in rs], [r["epafxisi"] for r in rs])

    def stats(self) -> dict:
        return {**self.metro.stats(), **self.ix.peak_rss_gb()}

    def close(self):
        self.ix.close()


def parametroi_gamma(gain_db: float = KERDOS_G_DB, **kw):
    """ParametroiGamma with the calibrated input gain (the gain multiplies the clip at -26 dBFS RMS)."""
    import upsilon7alpha_koxleias_gamma as G
    return G.ParametroiGamma(gain=10 ** (gain_db / 20), **kw)


def gamma_bins(kg, paketo: Paketo, schedule: Optional[K.ProgrammaMitras] = None):
    """Γ bins of a batch: reset, womb cutoff of the consuming step (if any), process, drop warm-up.
    kg: KoxleiasGamma(n_streams=B, block dividing N_SEG, mitra=schedule is not None,
    params=parametroi_gamma())."""
    import torch
    if N_SEG % kg.block:
        raise ValueError(f"block {kg.block} does not divide {N_SEG}")
    kg.reset()
    if schedule is not None:
        kg.set_lowpass(schedule.cutoff(paketo.step))
    x = torch.from_numpy(paketo.audio).to(kg.device, kg.dtype)
    b = kg.process(x)
    return b[:, BINS_WARM:]


class _PigiK:
    """MixaniProfortosis source: clip audio (with the Κ input gain) from the shared prefetcher."""

    def __init__(self, ix: ProfortosiIxou, gain_db: float):
        self.ix, self.g = ix, np.float32(10 ** (gain_db / 20))
        self.meta: dict = {}
        self.lock = threading.Lock()

    def __call__(self, lane, step):
        try:
            r = self.ix.take(step, lane)
        except StopIteration:
            return None
        with self.lock:
            self.meta[(step, lane)] = (r["stoxoi"], r["pedio"], r["epafxisi"])
        return r["audio"] * self.g, True

    def pop(self, step, B):
        with self.lock:
            return [self.meta.pop((step, l)) for l in range(B)]

    def close(self):
        pass


class FortotisK:
    """Cochlea Κ (C++ threads, MixaniProfortosis) on the same clips; get() -> (bins (B, 1000, 84, 3)
    float32 without warm-up, Paketo without audio)."""

    def __init__(self, programma: Programma, workers: int = 16, k_threads: int = 32, ahead_steps_audio: int = 8,
                 start_step: int = 0, n_steps: Optional[int] = None, gain_db: float = KERDOS_K_DB,
                 inline: bool = False, ahead_seconds: float = 10.0):
        self.ix = ProfortosiIxou(programma, workers, ahead_steps_audio, start_step, n_steps, inline)
        self.src = _PigiK(self.ix, gain_db)
        self.B = programma.B
        self.eng = K.MixaniProfortosis(self.src, programma.B, start_step=start_step, n_steps=n_steps,
                                       workers=k_threads, ahead_seconds=ahead_seconds)

    def get(self):
        d = self.eng.get()
        meta = self.src.pop(d.step, self.B)
        bins = np.stack(d.bins)[:, BINS_WARM:]
        return bins, Paketo(d.step, None, [m[0] for m in meta], [m[1] for m in meta], [m[2] for m in meta])

    def stats(self) -> dict:
        return {**self.eng.stats(), **self.ix.peak_rss_gb()}

    def close(self):
        self.eng.close()
        self.ix.close()


# ---------------------------------------------------------------- real sources (gates, Stage 1)

def tuning_speakers() -> list:
    return json.loads((CACHE_U7 / "stage0/tuning_speakers.json").read_text())["speakers"]


def pigi_libri(rolos: str = "ekpaideusi", sp: Optional[dict] = None, audio_root=None, align_root=None,
               tune: Optional[list] = None) -> "PigiLibri":
    """train-clean-100 chapters of the Υ6Φ training pool (prereg §1): 'ekpaideusi' = all but the 10
    tuning speakers, 'rythmisi' = only the 10 tuning speakers. Control A/B chapters are forbidden."""
    sp = sp if sp is not None else json.loads((HOME / ".cache/kairos/upsilon6phi/splits.json").read_text())
    tune = tuning_speakers() if tune is None else tune
    chaps = [c for c in sp["train"] if c.startswith("train-clean-100/")]
    kw = {"exclude_speakers": tune} if rolos == "ekpaideusi" else {"only_speakers": tune}
    if rolos not in ("ekpaideusi", "rythmisi"):
        raise ValueError(rolos)
    return PigiLibri(f"libri_{rolos}", chaps, audio_root or LIBRI_TRAIN_ROOT, align_root or ALIGN_ROOT, rolos=rolos,
                     apagoreumena=set(sp["control_a"]) | set(sp["control_b"]), **kw)


def piges_pragmatikes(mode: str, speech: str = "train", B_only_train=True) -> dict:
    """Sources of the training plans (prereg §1). speech='train' uses the train-clean-100 pool chapters
    (local since 5/12 19:40, omilia/lipsi.md); speech='devclean-timing' uses LibriSpeech dev-clean as a timing proxy for the gates only
    (prereg §6): its role is 'metrisi' and the guard is bypassed for it explicitly."""
    if mode == "proaskisi":
        return {PROASKISI: [PigiSyllogi("A"), PigiSyllogi("B")]}
    sp = json.loads((HOME / ".cache/kairos/upsilon6phi/splits.json").read_text())
    if speech == "train":
        omilia = pigi_libri("ekpaideusi", sp)
        if not omilia.items:
            raise RuntimeError("train-clean-100 audio not found locally (prereg §8): download needed")
    elif speech == "devclean-timing":
        chaps = [c for c in sp["control_a"] if c.startswith("dev-clean/")]
        omilia = PigiLibri("libri_devclean_timing", chaps, LIBRI_DEV_ROOT, ALIGN_ROOT, rolos="ekpaideusi")
        omilia.rolos = "metrisi"
    else:
        raise ValueError(speech)
    return {OMILIA: [omilia], MOUSIKI: [pigi_maestro("train"), pigi_idmt("ekpaideusi")],
            ALLOI: [PigiScaper("ekpaideusi"), pigi_dcase("ekpaideusi")]}


def programma_pylis(mode: str, B: int, speech: str = "train") -> Programma:
    """Plan of the gates. speech='train' (train-clean-100, local since 5/12 ≈ 20:00): full training
    plan with the guard on every source. speech='devclean-timing' (the 19:05 runs): guard on
    everything except the dev-clean timing proxy (prereg §6), then the plan without guard."""
    piges = piges_pragmatikes(mode, speech=speech)
    if mode == "proaskisi":
        return Programma(piges, B, "proaskisi")
    if speech == "train":
        return Programma(piges, B, "epivlepomeno")
    om = piges[OMILIA][0]
    om.rolos = "ekpaideusi"
    rest = {d: (v if d != OMILIA else []) for d, v in piges.items()}
    for d, lst in rest.items():
        for p in lst:
            r = p.elegxos()
            if r.get("forbidden_hits", 0) or r.get("list_sha256_ok") is False:
                raise RuntimeError(f"sealed-set guard failed for {p.onoma}: {r}")
    pr = Programma(piges, B, "epivlepomeno", ekpaideusi=False)
    pr.elegxoi = {p.onoma: p.elegxos() for lst in rest.values() for p in lst}
    om.rolos = "metrisi"
    return pr


# ---------------------------------------------------------------- train-clean-100 checks (omilia/lipsi.md)

HOLGER_ROOT = HOME / ".cache/kairos/librispeech-alignments/holger/LibriSpeech"


def holger_words(path: Path) -> dict:
    """CorentinJ/Holger word alignments: {utt: [(word, end_s)]} (empty word = silence)."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        m = re.match(r'(\S+)\s+"(.*)"\s+"(.*)"\s*$', line)
        if m is None:
            continue
        utt, w, t = m.groups()
        out[utt] = list(zip(w.split(","), (float(x) for x in t.split(","))))
    return out


def elegxos_stoixiseon(pigi: "PigiLibri", holger_root: Optional[Path] = None) -> dict:
    """Aggregates only: audio items vs MFA TextGrids (coverage, |xmax - audio duration|) and the
    word end times of the MFA TextGrids vs the CorentinJ/Holger alignments (utterances whose
    non-empty word sequences are identical)."""
    import soundfile as sf
    holger_root = Path(holger_root or HOLGER_ROOT)
    n_flac = n_tg = 0
    for ch in pigi.kefalaia:
        sub, spk, chap = ch.split("/")
        n_flac += len(list((pigi.audio_root / sub / spk / chap).glob("*.flac")))
        n_tg += len(list((pigi.align_root / sub / spk / chap).glob("*.TextGrid")))
    dx, dw, same, diff, no_h = [], [], 0, 0, 0
    hcache = {}
    for ch, tgp, fl in pigi.items:
        tg = read_textgrid(Path(tgp).read_text(encoding="utf-8"))
        inf = sf.info(fl)
        dx.append(abs(tg["xmax"] - inf.frames / inf.samplerate))
        if ch not in hcache:
            sub, spk, chap = ch.split("/")
            hp = holger_root / sub / spk / chap / f"{spk}-{chap}.alignment.txt"
            hcache = {ch: holger_words(hp) if hp.exists() else {}}
        h = hcache[ch].get(Path(fl).stem)
        if h is None:
            no_h += 1
            continue
        mw = [(w.strip().upper(), b) for a, b, w in tg.get("words", []) if w.strip()]
        hw = [(w.upper(), t) for w, t in h if w]
        if [w for w, _ in mw] != [w for w, _ in hw]:
            diff += 1
            continue
        same += 1
        dw.extend(abs(a[1] - b[1]) for a, b in zip(mw, hw))
    dx, dw = np.asarray(dx), np.asarray(dw)
    q = lambda v, p: float(np.quantile(v, p)) if len(v) else None
    return {"chapters": len(pigi.kefalaia), "flac": n_flac, "textgrid": n_tg, "items_with_both": len(pigi.items),
            "flac_without_textgrid": n_flac - len(pigi.items), "hours": float(pigi.diarkeies().sum() / 3600),
            "xmax_minus_duration_abs_s": {"median": q(dx, 0.5), "p99": q(dx, 0.99), "max": q(dx, 1.0)},
            "holger": {"utts_same_words": same, "utts_different_words": diff, "utts_missing": no_h,
                       "word_end_abs_diff_s": {"n": int(len(dw)), "median": q(dw, 0.5), "p90": q(dw, 0.9),
                                               "p99": q(dw, 0.99), "share_le_10ms": float(np.mean(dw <= 0.010)) if len(dw) else None}}}


def cmd_stoixiseis(a):
    res = {r: elegxos_stoixiseon(pigi_libri(r)) for r in ("ekpaideusi", "rythmisi")}
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- gates (prereg §6)

def cmd_pyli(a):
    import logging
    logging.basicConfig(level=logging.WARNING)
    t_start = time.time()
    pr = programma_pylis(a.programma, a.B, a.omilia)
    rec = {"arm": a.arm, "programma": a.programma, "omilia": a.omilia, "B": a.B, "workers": a.workers, "steps": a.steps,
           "period_s": a.period, "warmup_gets": 5, "L_s": L_S, "warmup_s": WARMUP_S,
           "hours_in_plan": pr.hours(), "guard": pr.elegxoi, "plan_seconds": time.time() - t_start}
    total = a.steps + 5
    k_threads = a.k_threads
    if a.arm == "K":
        f = FortotisK(pr, a.workers, k_threads, n_steps=total)
    else:
        f = FortotisGamma(pr, a.workers, a.ahead, n_steps=total)
    kg = None
    gtimes = []
    if a.arm == "G":
        import torch
        import upsilon7alpha_koxleias_gamma as G
        kg = G.KoxleiasGamma(n_streams=a.B, block=a.block, device="cuda", params=parametroi_gamma())
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    t_steady = None
    try:
        for s in range(total):
            if s == 5:
                t_steady = time.perf_counter()
            tc = time.perf_counter()
            if a.arm == "K":
                bins, pk = f.get()
                assert bins.shape == (a.B, BINS_CLIP, 84, 3)
            else:
                pk = f.get()
                tc = time.perf_counter()
                if kg is not None:
                    import torch
                    tg = time.perf_counter()
                    b = gamma_bins(kg, pk)
                    torch.cuda.synchronize()
                    gtimes.append(time.perf_counter() - tg)
                    assert b.shape == (a.B, BINS_CLIP, 84, 3)
            spent = time.perf_counter() - tc
            if a.period > 0 and spent < a.period:
                time.sleep(a.period - spent)
        t1 = time.perf_counter()
        st = f.stats()
    finally:
        f.close()
    steady = t1 - t_steady
    rec["stats"] = st
    rec["wall_s_steady"] = steady
    rec["clip_audio_x_realtime_steady"] = a.steps * a.B * L_S / steady
    rec["cochlea_audio_x_realtime_steady"] = a.steps * a.B * (L_S + WARMUP_S) / steady
    rec["pass_empty_1pct"] = st["n_empty_steady"] <= 0.01 * st["n_get_steady"]
    rec["main_peak_rss_gb"] = _peak_rss_gb()
    rec["total_peak_rss_gb"] = rec["main_peak_rss_gb"] + st["sum_workers"]
    rec["per_domain_s_per_clip"] = {d: {k: v / max(1, t["n"]) for k, v in t.items() if k != "n"} | {"n": t["n"]}
                                    for d, t in f.ix.times.items()}
    if gtimes:
        import torch
        g = np.asarray(gtimes[5:])
        rec["gamma_s_per_step_median"] = float(np.median(g))
        rec["gamma_s_per_step_p99"] = float(np.quantile(g, 0.99))
        rec["gamma_x_realtime_cochlea_audio"] = float(a.B * (L_S + WARMUP_S) / np.median(g))
        rec["gamma_share_of_period"] = float(np.median(g) / a.period) if a.period > 0 else None
        rec["gamma_gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=float))
    print(json.dumps({k: v for k, v in rec.items() if k not in ("guard",)}, indent=1, ensure_ascii=False,
                     default=float))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("pyli")
    g.add_argument("--arm", choices=("ixos", "K", "G"), required=True)
    g.add_argument("--programma", choices=("epivlepomeno", "proaskisi"), required=True)
    g.add_argument("--workers", type=int, default=16)
    g.add_argument("--k-threads", type=int, default=32)
    g.add_argument("--B", type=int, default=B_DEFAULT)
    g.add_argument("--steps", type=int, default=200)
    g.add_argument("--period", type=float, default=128 / 150)
    g.add_argument("--ahead", type=int, default=12)
    g.add_argument("--block", type=int, default=2400)
    g.add_argument("--omilia", choices=("train", "devclean-timing"), default="train",
                   help="speech source of the supervised plan (devclean-timing = the 19:05 timing proxy)")
    g.add_argument("--out", required=True)
    st = sub.add_parser("stoixiseis", help="train-clean-100 audio vs MFA TextGrids vs Holger alignments")
    st.add_argument("--out", required=True)
    a = p.parse_args(argv)
    {"pyli": cmd_pyli, "stoixiseis": cmd_stoixiseis}[a.cmd](a)


if __name__ == "__main__":
    main()
