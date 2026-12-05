# SPDX-License-Identifier: MIT
"""Υ7Α Stage 0 (ε): the Scaper generator for the "other sounds" domain, plus the dataset chores
of the same step (extraction, MAESTRO subset, native sample-rate table (λ)).

Pre-registration: kairos/runs/2026-12-05/upsilon7alpha_lipseis/prereg_epsilon.md (written 17:11
EET, before any of this ran on data). Spec: v2 proposal §Δεδομένα and §(ε); v3 §2.4 (ε), (λ).

Pieces (all deterministic from string seeds, numpy default_rng from the first 8 sha256 bytes):

- `perikopi`: trim of the initial silence (v2): first 1 ms step k whose 5 ms RMS window [k, k+5) ms
  exceeds (max 10 ms RMS of the clip - 30 dB). The clip enters the mix from there, so the placement
  time is the onset.
- Ontology / labels: AudioSet ontology, de-smeared labels, exclusion of Human voice and Music.
- `atheata_seira` + `atheata_epilogi`: unseen-category draw for H7.4 (sibling groups under the depth-2
  nodes, one group per category (deviation A1), Animal also not a candidate, groups taken in a seeded
  order while < 1/4 of candidates).
- `prodiagrafi_migmatos`: the parameters of mix k of a pool (events, times, levels, clips, brown
  noise for sealed tests); no audio.
- `apodosi`: renders a spec with Scaper (in memory, 44.1 kHz mono). Scaper's sox step is replaced by an
  identity transformer that refuses any real conversion (no SoX on this machine; FSD50K is 44.1 kHz
  mono, no pitch/time stretch is used), see `_TautotikosMetasximatistis`.
- `SplitZip`: reader for Info-ZIP split archives (FSD50K .z01.. + .zip) without unzip/7z.
- `epilogi_maestro`: the ≈ 17 h MAESTRO subset rule.

Downloads live in ~/.cache/kairos/datasets/<name>/ (outside git); no audio and no per-clip lists go
into the repo, only aggregates and hashes.

CLI: python upsilon7alpha_migmata.py {exagogi,maestro,rythmoi,perikopes,fsd50k,perikopi50,bench} ...
"""

import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("KAIROS_DATASETS", Path.home() / ".cache/kairos/datasets"))
CACHE = Path.home() / ".cache/kairos/upsilon7alpha/migmata"
OUT = HERE / "runs/2026-12-05/upsilon7alpha_lipseis"

SR = 44100
DIARKEIA = 10.0
REF_DB = -20.0
SNR_EVROS = (-6.0, 6.0)
XRONOS_EVROS = (0.1, 9.5)
N_GEGONOTA = (1, 6)
KATOFLI_DB = 30.0
PARATHYRO_MS = 5
ANAFORA_MS = 10
MIGMATA = {"ekpaideusi": 14400, "rythmisi": 720, "dokimi_atheato": 1080, "dokimi_gnosto": 720}
DOKIMES = ("dokimi_atheato", "dokimi_gnosto")
SEED_ATHEATA = "20261205:upsilon7alpha:fsd50k-atheata"
SEED_MIGMA = "20261205:upsilon7alpha:scaper"
SEED_PERIKOPI50 = "20261205:upsilon7alpha:perikopi-50"
SEED_MAESTRO = "20261205:upsilon7alpha:maestro"
MAESTRO_STOXOI_H = {"train": 10.0, "validation": 2.0, "test": 5.0}

HUMAN_VOICE = "/m/09l8g"
MUSIC = "/m/04rlf"
ANIMAL = "/m/0jbk"
EKTOS = (HUMAN_VOICE, MUSIC)


def rng_of(s):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little"))


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- trim rule (v2)

def rms_parathyra(x, sr, win_ms, hop_ms=1):
    """RMS of windows [k*hop, k*hop + win) ms for k = 0..; x mono float. Returns array per k."""
    x = np.asarray(x, dtype=np.float64)
    win = int(round(sr * win_ms / 1000))
    if len(x) < win:
        return np.sqrt(np.array([np.mean(x * x)])) if len(x) else np.zeros(0)
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    starts = np.round(np.arange(0, len(x) - win + 1e-9, sr * hop_ms / 1000)).astype(np.int64)
    starts = starts[starts + win <= len(x)]
    return np.sqrt(np.maximum(c[starts + win] - c[starts], 0.0) / win)


def perikopi(x, sr, katofli_db=KATOFLI_DB):
    """Trim point (samples) of the initial silence, or None for a silent clip. Prereg §4."""
    r5 = rms_parathyra(x, sr, PARATHYRO_MS)
    r10 = rms_parathyra(x, sr, ANAFORA_MS)
    ref = r10.max() if len(r10) else 0.0
    if len(r5) == 0 or ref <= 0:
        return None
    thr = ref * 10 ** (-katofli_db / 20)
    k = int(np.argmax(r5 > thr)) if np.any(r5 > thr) else None
    if k is None:
        return None
    return int(round(k * sr / 1000))


# ---------------------------------------------------------------- ontology and labels

class Ontologia:
    def __init__(self, nodes):
        """nodes: list of AudioSet ontology dicts (id, name, child_ids)."""
        self.name = {n["id"]: n["name"] for n in nodes}
        self.parents = collections.defaultdict(set)
        for n in nodes:
            for c in n.get("child_ids", []):
                self.parents[c].add(n["id"])
        self.roots = {m for m in self.name if not self.parents[m]}
        self._anc = {}

    @classmethod
    def from_file(cls, p):
        return cls(json.loads(Path(p).read_text()))

    def ancestors(self, m):
        """All proper ancestors of m (every path)."""
        if m not in self._anc:
            out = set()
            for p in self.parents[m]:
                out |= {p} | self.ancestors(p)
            self._anc[m] = out
        return self._anc[m]

    def under(self, m, branch):
        return m == branch or branch in self.ancestors(m)

    def depth2(self, m):
        """Depth-2 nodes (children of a root) at or above m; empty for roots."""
        if m in self.roots:
            return set()
        if self.parents[m] & self.roots:
            return {m}
        return {a for a in self.ancestors(m) if self.parents[a] & self.roots}


def desmear(mids, ont):
    """Labels that are not an ancestor of another label of the same clip."""
    s = set(mids)
    anc = set()
    for m in s:
        anc |= ont.ancestors(m)
    return sorted(s - anc)


def ektos_klado(mids, ont, branches=EKTOS):
    return any(ont.under(m, b) for m in mids for b in branches)


def adeia_ok(url):
    """CC0 or CC BY (not BY-NC, not Sampling+). Prereg §1."""
    u = url.lower()
    return "publicdomain/zero" in u or ("/licenses/by/" in u)


# ---------------------------------------------------------------- unseen categories (H7.4)

def atheata_seira(vocab_mids, ont, seed=SEED_ATHEATA):
    """Candidate groups in the seeded order. Returns (groups, n_candidates); each group is the sorted
    list of its candidate categories. Prereg §2 with deviation A1 (17:19): no union of groups; a
    category belongs to the group of its smallest-mid depth-2 ancestor."""
    cand = [m for m in vocab_mids if m not in ont.roots
            and not ektos_klado([m], ont, EKTOS + (ANIMAL,))]
    groups = collections.defaultdict(list)
    for m in cand:
        groups[min(ont.depth2(m))].append(m)
    glist = sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])
    order = rng_of(seed).permutation(len(glist))
    return [glist[i] for i in order], len(cand)


def atheata_epilogi(seira, n_cand, extra=0):
    """Groups taken while the unseen count < n_cand/4; `extra` more groups for the sufficiency rule."""
    out, n = [], 0
    i = 0
    while i < len(seira) and n < n_cand / 4:
        out += seira[i]
        n += len(seira[i])
        i += 1
    for g in seira[i:i + extra]:
        out += g
    return sorted(out), i + min(extra, len(seira) - i)


def dexamenes(clips, atheata, ont):
    """clips: dicts with id, set ('dev'/'eval'), split ('train'/'val'/None), mids, license.
    Returns {pool: [clip ids]} per prereg §3 (licence and voice/music filters included)."""
    ath = set(atheata)
    out = {k: [] for k in MIGMATA}
    for c in clips:
        if not adeia_ok(c["license"]) or ektos_klado(c["mids"], ont):
            continue
        any_unseen = bool(ath & set(c["mids"]))
        if c["set"] == "dev":
            if not any_unseen:
                out["ekpaideusi" if c["split"] == "train" else "rythmisi"].append(c["id"])
        else:
            ds = desmear(c["mids"], ont)
            if ds and all(m in ath for m in ds):
                out["dokimi_atheato"].append(c["id"])
            elif not any_unseen:
                out["dokimi_gnosto"].append(c["id"])
    return {k: sorted(v) for k, v in out.items()}


# ---------------------------------------------------------------- mix specification

def plithos_gegonoton(pool, k):
    return int(rng_of(f"{SEED_MIGMA}:{pool}:{k}").integers(N_GEGONOTA[0], N_GEGONOTA[1] + 1))


def synolo_gegonoton(pool, n_mix):
    return sum(plithos_gegonoton(pool, k) for k in range(n_mix))


def prodiagrafi_migmatos(pool, k, clips, seira_kyklou=None, offset=0):
    """Spec of mix k of `pool`. clips: list of dicts (id, n, trim) with n = samples at SR.
    For sealed tests pass `seira_kyklou` (permutation of clip indices) and `offset` = events before
    mix k; clips are then taken cyclically. Prereg §4."""
    rng = rng_of(f"{SEED_MIGMA}:{pool}:{k}")
    n = int(rng.integers(N_GEGONOTA[0], N_GEGONOTA[1] + 1))
    t = rng.uniform(*XRONOS_EVROS, size=n)
    snr = rng.uniform(*SNR_EVROS, size=n)
    thor_on = bool(rng.random() < 0.5)
    thor_snr = float(rng.uniform(0.0, 20.0))
    thor_seed = int(rng.integers(0, 2**31 - 1))
    if seira_kyklou is None:
        idx = rng.integers(0, len(clips), size=n)
    else:
        idx = [seira_kyklou[(offset + j) % len(seira_kyklou)] for j in range(n)]
    ev = []
    for j in range(n):
        c = clips[int(idx[j])]
        start = round(float(t[j]) * SR) / SR
        dur_samples = min(c["n"] - c["trim"] - 1, int(math.floor((DIARKEIA - start) * SR)) - 1)
        ev.append({"clip": c["id"], "source_time": c["trim"] / SR, "onset": start,
                   "duration": dur_samples / SR, "snr": float(snr[j])})
    ev.sort(key=lambda e: e["onset"])
    spec = {"pool": pool, "k": k, "events": ev}
    if pool in DOKIMES:
        spec["thoryvos"] = {"on": thor_on, "snr_db": thor_snr, "seed": thor_seed}
    return spec


def prodiagrafes_dokimis(pool, clips, n_mix=None):
    n_mix = MIGMATA[pool] if n_mix is None else n_mix
    seira = [int(i) for i in rng_of(f"{SEED_MIGMA}:{pool}:seira").permutation(len(clips))]
    out, off = [], 0
    for k in range(n_mix):
        s = prodiagrafi_migmatos(pool, k, clips, seira, off)
        off += len(s["events"])
        out.append(s)
    return out


def epanalipseis(specs):
    return collections.Counter(e["clip"] for s in specs for e in s["events"])


# ---------------------------------------------------------------- rendering with Scaper

class _TautotikosMetasximatistis:
    """Stand-in for sox.Transformer inside Scaper: identity, and it refuses any real conversion,
    pitch shift, time stretch or reverb (none is used by this generator)."""

    def convert(self, samplerate=None, n_channels=None, bitdepth=None):
        self.sr, self.ch = samplerate, n_channels

    def set_output_format(self, rate=None, channels=None, **_):
        pass

    def build_array(self, input_array=None, sample_rate_in=None, **_):
        if sample_rate_in != self.sr or input_array.shape[1] != self.ch:
            raise ValueError(f"conversion needed ({sample_rate_in} Hz, {input_array.shape[1]} ch); "
                             "the identity stand-in refuses it")
        return input_array

    def pitch(self, *a, **k):
        raise ValueError("pitch shift is not part of the generator")

    tempo = reverb = pitch


def _scaper():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import scaper
        import scaper.core
    scaper.core.sox = type("soxstub", (), {"Transformer": _TautotikosMetasximatistis})
    # Scaper 1.6.5 still uses np.Inf (removed in NumPy 2.0, same value as np.inf); the only
    # NumPy-2 incompatibility found in scaper/jams/pyloudnorm (grep, 5/12/2026).
    if "Inf" not in np.__dict__:
        np.Inf = np.inf
    return scaper


ETIKETA = "gegonos"


def dentro_pigon(paths, root):
    """Scaper wants fg_path/<label>/<file>; one label folder of symlinks, outside git."""
    d = Path(root) / ETIKETA
    d.mkdir(parents=True, exist_ok=True)
    (Path(root) / "_bg").mkdir(exist_ok=True)
    for cid, p in paths.items():
        link = d / f"{cid}.wav"
        if not link.is_symlink():
            link.symlink_to(Path(p).resolve())
    return Path(root)


def apodosi(spec, fg_root):
    """Render one spec in memory. Returns (audio float64 [n], events). events: dicts with onset,
    offset, clip (offset = end of the placed part)."""
    import warnings
    sc_mod = _scaper()
    sc = sc_mod.Scaper(DIARKEIA, str(fg_root), str(Path(fg_root) / "_bg"))
    sc.sr, sc.n_channels, sc.ref_db = SR, 1, REF_DB
    sc.fade_in_len, sc.fade_out_len = 0.0, 0.01
    for e in spec["events"]:
        sc.add_event(label=("const", ETIKETA),
                     source_file=("const", str(Path(fg_root) / ETIKETA / f"{e['clip']}.wav")),
                     source_time=("const", e["source_time"]), event_time=("const", e["onset"]),
                     event_duration=("const", e["duration"]), snr=("const", e["snr"]),
                     pitch_shift=None, time_stretch=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        audio, jam, ann, _ = sc.generate(fix_clipping=True, disable_instantiation_warnings=False)
    obs = [o for o in jam.annotations.search(namespace="scaper")[0].data if o.value["role"] == "foreground"]
    ev = []
    for e, o in zip(spec["events"], sorted(obs, key=lambda o: o.time)):
        if abs(o.time - e["onset"]) > 1e-9 or abs(o.value["source_time"] - e["source_time"]) > 1e-9:
            raise RuntimeError(f"Scaper moved an event: {o.time} vs {e['onset']}")
        ev.append({"onset": e["onset"], "offset": e["onset"] + e["duration"], "clip": e["clip"]})
    return audio[:, 0], ev


def kafe_thoryvos(n, seed):
    """Brown noise (integrated white noise, DC removed), unit RMS."""
    w = np.random.default_rng(seed).standard_normal(n)
    b = np.cumsum(w)
    b -= np.linspace(b[0], b[-1], n)
    return b / (np.sqrt(np.mean(b * b)) + 1e-12)


def me_thoryvo(x, th):
    if not th or not th["on"]:
        return x
    rms = np.sqrt(np.mean(x * x))
    return x + kafe_thoryvos(len(x), th["seed"]) * rms * 10 ** (-th["snr_db"] / 20)


# ---------------------------------------------------------------- split zip (FSD50K) without unzip

class _Synenosi(io.RawIOBase):
    """Read-only, seekable concatenation of files."""

    def __init__(self, paths):
        self.paths = [Path(p) for p in paths]
        self.sizes = [p.stat().st_size for p in self.paths]
        self.cum = np.concatenate([[0], np.cumsum(self.sizes)]).astype(np.int64).tolist()
        self.pos = 0
        self.fh = [open(p, "rb") for p in self.paths]

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.cum[-1] + off)
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        if self.pos >= self.cum[-1]:
            return 0
        i = max(j for j in range(len(self.paths)) if self.cum[j] <= self.pos)
        f = self.fh[i]
        f.seek(self.pos - self.cum[i])
        n = f.readinto(memoryview(b)[: min(len(b), self.cum[i + 1] - self.pos)])
        self.pos += n
        return n

    def close(self):
        for f in self.fh:
            f.close()
        super().close()


class SplitZip:
    """Info-ZIP split archive (.z01 .. .zNN + .zip, or a single .zip). Offsets in the central
    directory are relative to the disk they start on; this reader adds the disk start. Supports
    stored and deflated members, zip64; checks CRC32 while extracting."""

    def __init__(self, parts):
        self.f = _Synenosi(parts)
        self.cum = self.f.cum
        self.entries = self._central()

    def _read(self, off, n):
        self.f.seek(off)
        b = bytearray(n)
        m = 0
        while m < n:
            k = self.f.readinto(memoryview(b)[m:])
            if not k:
                break
            m += k
        return bytes(b[:m])

    def _central(self):
        last0 = self.cum[-2]
        size_last = self.cum[-1] - last0
        tail = self._read(max(last0, self.cum[-1] - 70000), min(size_last, 70000))
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise ValueError("no end of central directory")
        eocd_abs = self.cum[-1] - len(tail) + i
        (_, _, disk_cd, _, n_tot, cd_size, cd_off, _) = struct.unpack("<4sHHHHIIH", tail[i:i + 22])
        if tail[i - 20:i - 16] == b"PK\x06\x07":
            _, d64, rel64, _ = struct.unpack("<4sIQI", tail[i - 20:i])
            rec = self._read(self.cum[d64] + rel64, 56)
            (_, _, _, _, _, disk_cd, _, n_tot, cd_size, cd_off) = struct.unpack("<4sQHHIIQQQQ", rec)
        cd = self._read(self.cum[disk_cd] + cd_off, cd_size)
        ents, p = [], 0
        for _ in range(n_tot):
            (sig, _, _, flag, meth, _, _, crc, csz, usz, nl, xl, cl, disk, _, _, hoff) = \
                struct.unpack("<4sHHHHHHIIIHHHHHII", cd[p:p + 46])
            if sig != b"PK\x01\x02":
                raise ValueError("bad central directory entry")
            name = cd[p + 46:p + 46 + nl].decode("utf-8" if flag & 0x800 else "cp437")
            extra = cd[p + 46 + nl:p + 46 + nl + xl]
            q = 0
            while q + 4 <= len(extra):
                hid, hl = struct.unpack("<HH", extra[q:q + 4])
                if hid == 1:
                    vals, r = extra[q + 4:q + 4 + hl], 0
                    if usz == 0xFFFFFFFF:
                        usz = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                    if csz == 0xFFFFFFFF:
                        csz = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                    if hoff == 0xFFFFFFFF:
                        hoff = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                    if disk == 0xFFFF:
                        disk = struct.unpack("<I", vals[r:r + 4])[0]; r += 4
                q += 4 + hl
            ents.append({"name": name, "method": meth, "crc": crc, "csize": csz, "size": usz,
                         "offset": self.cum[disk] + hoff})
            p += 46 + nl + xl + cl
        return ents

    def stream(self, e, chunk=1 << 20):
        """Yield the decompressed bytes of entry e, checking the CRC at the end."""
        h = self._read(e["offset"], 30)
        if h[:4] != b"PK\x03\x04":
            raise ValueError(f"bad local header for {e['name']}")
        nl, xl = struct.unpack("<HH", h[26:30])
        pos = e["offset"] + 30 + nl + xl
        left = e["csize"]
        d = zlib.decompressobj(-15) if e["method"] == 8 else None
        if e["method"] not in (0, 8):
            raise ValueError(f"unsupported method {e['method']}")
        crc = 0
        while left > 0:
            b = self._read(pos, min(chunk, left))
            pos += len(b)
            left -= len(b)
            out = d.decompress(b) if d else b
            crc = zlib.crc32(out, crc)
            yield out
        if d:
            out = d.flush()
            crc = zlib.crc32(out, crc)
            yield out
        if crc != e["crc"]:
            raise ValueError(f"CRC mismatch in {e['name']}")

    def extract(self, e, dest_root):
        name = e["name"]
        if name.startswith("/") or ".." in Path(name).parts:
            raise ValueError(f"unsafe member name {name}")
        out = Path(dest_root) / name
        if name.endswith("/"):
            out.mkdir(parents=True, exist_ok=True)
            return None
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part")
        with open(tmp, "wb") as f:
            for b in self.stream(e):
                f.write(b)
        tmp.rename(out)
        return out


def ekskagogi(parts, dest, select=None):
    """Extract all (or the selected names of) a possibly split zip; skips files already there with
    the right size. Returns (n_extracted, n_skipped)."""
    z = SplitZip(parts)
    nx = ns = 0
    for e in z.entries:
        if select is not None and e["name"] not in select:
            continue
        p = Path(dest) / e["name"]
        if not e["name"].endswith("/") and p.exists() and p.stat().st_size == e["size"]:
            ns += 1
            continue
        z.extract(e, dest)
        nx += 1
    z.f.close()
    return nx, ns


# ---------------------------------------------------------------- MAESTRO subset (prereg §6)

def epilogi_maestro(rows, stoxoi=MAESTRO_STOXOI_H, seed=SEED_MAESTRO):
    out = {}
    for split, h in stoxoi.items():
        r = sorted((x for x in rows if x["split"] == split), key=lambda x: x["audio_filename"])
        order = rng_of(f"{seed}:{split}").permutation(len(r))
        sel, tot = [], 0.0
        for i in order:
            if tot >= h * 3600:
                break
            sel.append(r[i])
            tot += float(r[i]["duration"])
        out[split] = sel
    return out


# ---------------------------------------------------------------- native rates (λ)

def wav_header(b):
    """(sr, channels, bits, data_bytes or None) from the first bytes of a RIFF/WAVE file."""
    if b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise ValueError("not RIFF/WAVE")
    p, fmt, data = 12, None, None
    while p + 8 <= len(b):
        cid, sz = b[p:p + 4], struct.unpack("<I", b[p + 4:p + 8])[0]
        if cid == b"fmt ":
            _, ch, sr, _, _, bits = struct.unpack("<HHIIHH", b[p + 8:p + 24])
            fmt = (sr, ch, bits)
        elif cid == b"data":
            data = sz
            break
        p += 8 + sz + (sz & 1)
    if fmt is None:
        raise ValueError("no fmt chunk")
    return fmt + (data,)


def pinakas_rythmon(files):
    """files: list of (source, sr, channels, seconds). Aggregate rows per (source, sr, channels)."""
    agg = collections.defaultdict(lambda: [0, 0.0])
    tot = collections.defaultdict(float)
    for src, sr, ch, sec in files:
        agg[(src, sr, ch)][0] += 1
        agg[(src, sr, ch)][1] += sec / 3600
        tot[src] += sec / 3600
    return [{"source": s, "sr": sr, "channels": ch, "files": n, "hours": round(h, 3),
             "share_hours": round(h / tot[s], 4) if tot[s] else 0.0,
             "below_44k1": sr < 44100, "above_48k": sr > 48000}
            for (s, sr, ch), (n, h) in sorted(agg.items())]


def skanarisma_wav(root, source):
    import soundfile as sf
    out = []
    for p in sorted(Path(root).rglob("*.wav")):
        i = sf.info(str(p))
        out.append((source, i.samplerate, i.channels, i.frames / i.samplerate))
    return out


def skanarisma_zip_wav(zpath, source, prefix_filter=None):
    """Header-only scan of WAV members of a (single) zip; decompresses only the first 64 KiB."""
    z = SplitZip([zpath])
    out = []
    for e in z.entries:
        if not e["name"].lower().endswith(".wav"):
            continue
        g = z.stream(e, chunk=1 << 16)
        head = b""
        try:
            while len(head) < 4096:
                head += next(g)
        except StopIteration:
            pass
        g.close()
        sr, ch, bits, data = wav_header(head)
        nbytes = data if data and data != 0xFFFFFFFF else e["size"] - 44
        out.append((source, sr, ch, nbytes / (sr * ch * bits / 8)))
    z.f.close()
    return out


# ---------------------------------------------------------------- FSD50K catalogue

def fsd50k_katalogos(root=DATA / "fsd50k"):
    """Clip dicts from the FSD50K ground truth and clip info (licences)."""
    gt = root / "FSD50K.ground_truth"
    vocab = {r[1]: r[2] for r in csv.reader(open(gt / "vocabulary.csv"))}
    md = root / "FSD50K.metadata"
    info = {"dev": json.loads((md / "dev_clips_info_FSD50K.json").read_text()),
            "eval": json.loads((md / "eval_clips_info_FSD50K.json").read_text())}
    clips = []
    for s in ("dev", "eval"):
        for r in csv.DictReader(open(gt / f"{s}.csv")):
            cid = r["fname"]
            clips.append({"id": f"{s}_{cid}", "fname": cid, "set": s, "split": r.get("split"),
                          "mids": r["mids"].split(","), "license": info[s][cid]["license"],
                          "path": str(root / f"FSD50K.{s}_audio" / f"{cid}.wav")})
    return clips, vocab


def _perikopi_job(path):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    i = sf.info(path)
    return path, sr, i.channels, len(x), perikopi(x.mean(axis=1), sr)


def perikopes(paths, workers):
    from multiprocessing import Pool
    res = {}
    with Pool(workers) as p:
        for path, sr, ch, n, trim in p.imap_unordered(_perikopi_job, paths, chunksize=32):
            res[path] = {"sr": sr, "channels": ch, "n": n, "trim": trim}
    return res


def enimerosi_perikopon(paths, workers):
    """Incremental trim cache (outside git): computes only the clips on disk and not cached yet."""
    CACHE.mkdir(parents=True, exist_ok=True)
    tp = CACHE / "perikopes_fsd50k.json"
    trims = json.loads(tp.read_text()) if tp.exists() else {}
    todo = [p for p in paths if p not in trims and Path(p).exists()]
    if todo:
        t0 = time.time()
        trims.update(perikopes(todo, workers))
        tmp = tp.with_suffix(".part")
        tmp.write_text(json.dumps(trims))
        tmp.rename(tp)
        print(f"trims: +{len(todo)} clips ({len(trims)} cached), {time.time() - t0:.0f} s", flush=True)
    return trims


def cmd_perikopes(a):
    ont = Ontologia.from_file(DATA / "audioset_ontology/ontology.json")
    clips, _ = fsd50k_katalogos()
    keep = [c["path"] for c in clips if adeia_ok(c["license"]) and not ektos_klado(c["mids"], ont)]
    enimerosi_perikopon(keep, a.workers)


def cmd_fsd50k(a):
    ont = Ontologia.from_file(DATA / "audioset_ontology/ontology.json")
    clips, vocab = fsd50k_katalogos()
    vocab_mids = sorted(vocab.values())
    name = {v: k for k, v in vocab.items()}
    seira, n_cand = atheata_seira(vocab_mids, ont)
    # trims for every clip that can enter any pool (licence and voice/music filters)
    keep = [c for c in clips if adeia_ok(c["license"]) and not ektos_klado(c["mids"], ont)]
    trims = enimerosi_perikopon([c["path"] for c in keep], a.workers)
    missing = [c["path"] for c in keep if c["path"] not in trims]
    if missing:
        raise SystemExit(f"{len(missing)} clips not on disk yet (first: {missing[0]})")
    byid = {}
    for c in keep:
        t = trims[c["path"]]
        if t["trim"] is not None and t["n"] - t["trim"] > 2:
            byid[c["id"]] = dict(c, n=t["n"], trim=t["trim"], sr=t["sr"], channels=t["channels"])
    extra = 0
    while True:
        ath, ngroups = atheata_epilogi(seira, n_cand, extra)
        pools = dexamenes([c for c in clips if c["id"] in byid], ath, ont)
        sigma = synolo_gegonoton("dokimi_atheato", MIGMATA["dokimi_atheato"])
        need = math.ceil(sigma / 3)
        if len(pools["dokimi_atheato"]) >= need or ngroups >= len(seira):
            break
        extra += 1
    rec = {"n_vocab": len(vocab_mids), "n_candidates": n_cand, "n_groups": len(seira),
           "groups_taken": ngroups, "extra_groups_for_sufficiency": extra,
           "unseen": [{"mid": m, "name": name.get(m, ont.name.get(m))} for m in ath],
           "n_unseen": len(ath), "fraction_unseen": round(len(ath) / n_cand, 4),
           "group_order": [[name.get(m, m) for m in g] for g in seira],
           "sufficiency": {"events_unseen_test": sigma, "clips_needed": need,
                           "clips_available": len(pools["dokimi_atheato"])},
           "licences_kept": collections.Counter(
               "CC0" if "zero" in c["license"] else "CC BY" for c in clips
               if adeia_ok(c["license"])),
           "clips_total": len(clips), "clips_after_licence_and_voice_music": len(keep),
           "silent_or_too_short": len(keep) - len(byid)}
    stats = {}
    specs_out = {}
    for p, ids in pools.items():
        cl = [byid[i] for i in ids]
        tr = np.array([c["trim"] / SR * 1000 for c in cl]) if cl else np.zeros(1)
        stats[p] = {"clips": len(cl), "hours_source": round(sum((c["n"] - c["trim"]) for c in cl) / SR / 3600, 3),
                    "trim_ms_p50": float(np.percentile(tr, 50)), "trim_ms_p90": float(np.percentile(tr, 90)),
                    "trim_zero_share": round(float(np.mean(tr == 0)), 4),
                    "sr": sorted(collections.Counter(c["sr"] for c in cl).items()),
                    "channels": sorted(collections.Counter(c["channels"] for c in cl).items()),
                    "mixes": MIGMATA[p]}
        lst = [{"id": c["id"], "n": c["n"], "trim": c["trim"]} for c in cl]
        (CACHE / f"dexameni_{p}.json").write_text(json.dumps(lst))
        if p in DOKIMES:
            specs = prodiagrafes_dokimis(p, lst)
            rep = epanalipseis(specs)
            stats[p]["events"] = sum(len(s["events"]) for s in specs)
            stats[p]["max_reuse"] = max(rep.values())
            stats[p]["clips_used"] = len(rep)
            stats[p]["noise_on_share"] = round(np.mean([s["thoryvos"]["on"] for s in specs]), 4)
            sp = CACHE / f"prodiagrafes_{p}.json"
            sp.write_text(json.dumps(specs))
            specs_out[p] = {"file": str(sp).replace(str(Path.home()), "~"), "sha256": sha256_file(sp)}
        stats[p]["list_sha256"] = sha256_file(CACHE / f"dexameni_{p}.json")
    rec["pools"] = stats
    rec["sealed_specs"] = specs_out
    links = {c["id"]: c["path"] for c in byid.values()}
    dentro_pigon(links, CACHE / "fg")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fsd50k_dexamenes.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k not in ("group_order", "unseen")},
                     ensure_ascii=False, indent=1, default=str))


def png_grafi(path, img):
    """Minimal RGB PNG writer (no plotting dependency). img: uint8 [h, w, 3]."""
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def pinakas_perikopis(x, sr, trim, w=400, h=120, prin_ms=300, meta_ms=700):
    """One panel: 5 ms RMS envelope in dB (blue, 1 px per 2.5 ms) from trim - prin_ms to trim + meta_ms,
    threshold (green), trim (red), 10 dB grid (light grey). Range: max 10 ms RMS + 3 dB down to -60 dB."""
    img = np.full((h, w, 3), 255, np.uint8)
    r5 = rms_parathyra(x, sr, PARATHYRO_MS)
    top = 20 * np.log10(rms_parathyra(x, sr, ANAFORA_MS).max()) + 3
    bot = top - 63

    def row(db):
        return int(np.clip(round((top - db) / (top - bot) * (h - 1)), 0, h - 1))
    for g in range(0, 61, 10):
        img[row(top - 3 - g), :, :] = 225
    tms = trim / sr * 1000
    ms = tms - prin_ms + np.arange(w) * (prin_ms + meta_ms) / w
    prev = None
    for col, m in enumerate(ms):
        k = int(m)
        if 0 <= k < len(r5):
            r = row(20 * np.log10(r5[k] + 1e-12))
            lo, hi = (r, r) if prev is None else (min(r, prev), max(r, prev))
            img[lo:hi + 1, col] = (30, 80, 200)
            prev = r
    img[row(top - 3 - KATOFLI_DB), :, :] = (0, 160, 0)
    img[:, int(round(prin_ms / (prin_ms + meta_ms) * w)), :] = (220, 0, 0)
    return img


def cmd_perikopi50(a):
    import soundfile as sf
    lst = json.loads((CACHE / "dexameni_ekpaideusi.json").read_text())
    idx = rng_of(SEED_PERIKOPI50).choice(len(lst), size=50, replace=False)
    d = CACHE / "perikopi50"
    d.mkdir(parents=True, exist_ok=True)
    panels, rows = [], []
    for i in idx:
        c = lst[int(i)]
        x, sr = sf.read(str(CACHE / "fg" / ETIKETA / f"{c['id']}.wav"), dtype="float64", always_2d=True)
        p = pinakas_perikopis(x.mean(axis=1), sr, c["trim"])
        p[:, -2:, :] = 0
        p[-2:, :, :] = 0
        panels.append(p)
        rows.append({"panel": len(rows), "i": int(i), "trim_ms": c["trim"] / sr * 1000})
    grid = np.concatenate([np.concatenate(panels[r * 5:(r + 1) * 5], axis=1) for r in range(10)], axis=0)
    png_grafi(d / "perikopi50.png", grid)
    (d / "perikopi50.json").write_text(json.dumps(rows))
    print(d / "perikopi50.png")


def cmd_bench(a):
    """Generation time per mix (descriptive) for the training pool; one process."""
    import resource
    lst = json.loads((CACHE / "dexameni_ekpaideusi.json").read_text())
    ts, nev = [], 0
    for k in range(a.n):
        s = prodiagrafi_migmatos("ekpaideusi", k, lst)
        t0 = time.perf_counter()
        y, ev = apodosi(s, CACHE / "fg")
        ts.append(time.perf_counter() - t0)
        nev += len(ev)
        assert len(y) == int(DIARKEIA * SR) and np.all(np.isfinite(y))
    rec = {"mixes": a.n, "events": nev, "s_per_mix_median": float(np.median(ts)),
           "s_per_mix_mean": float(np.mean(ts)), "rtf_per_core": float(np.mean(ts) / DIARKEIA),
           "maxrss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
    (OUT / "scaper_bench.json").write_text(json.dumps(rec, indent=1))
    print(rec)


def cmd_exagogi(a):
    parts = [Path(p) for p in a.parts]
    t0 = time.time()
    nx, ns = ekskagogi(parts, a.dest)
    print(f"{a.dest}: extracted {nx}, skipped {ns}, {time.time() - t0:.0f} s")


def cmd_maestro(a):
    root = DATA / "maestro"
    rows = list(csv.DictReader(open(root / "maestro-v3.0.0.csv")))
    sel = epilogi_maestro(rows)
    names = set()
    for r in sum(sel.values(), []):
        names |= {f"maestro-v3.0.0/{r['audio_filename']}", f"maestro-v3.0.0/{r['midi_filename']}"}
    lst = {s: [r["audio_filename"] for r in v] for s, v in sel.items()}
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "maestro_ypo.json").write_text(json.dumps(lst, indent=1))
    agg = {s: {"pieces": len(v), "hours": round(sum(float(r["duration"]) for r in v) / 3600, 3)}
           for s, v in sel.items()}
    agg["list_sha256"] = sha256_file(CACHE / "maestro_ypo.json")
    if a.extract:
        nx, ns = ekskagogi([root / "maestro-v3.0.0.zip"], root, select=names)
        agg["extracted"], agg["skipped"] = nx, ns
    (OUT / "maestro_ypo.json").write_text(json.dumps(agg, indent=1))
    print(agg)


def cmd_rythmoi(a):
    files = []
    files += skanarisma_wav(DATA / "idmt_smt_drums_v2", "IDMT-SMT-Drums V2")
    files += skanarisma_wav(DATA / "dcase_bioacoustic/Development_Set/Training_Set",
                            "DCASE 2021 bioacoustic (εκπαίδευση)")
    files += skanarisma_wav(DATA / "dcase_bioacoustic/Development_Set/Validation_Set",
                            "DCASE 2021 bioacoustic (επικύρωση)")
    files += skanarisma_wav(DATA / "guitarset", "GuitarSet (mono-mic)")
    if (DATA / "maestro/maestro-v3.0.0.zip").exists() and a.maestro:
        files += skanarisma_zip_wav(DATA / "maestro/maestro-v3.0.0.zip", "MAESTRO v3.0.0 (όλο)")
    if a.fsd50k:
        trims = json.loads((CACHE / "perikopes_fsd50k.json").read_text())
        files += [("FSD50K (CC0/CC BY, χωρίς φωνή/μουσική)", t["sr"], t["channels"], t["n"] / t["sr"])
                  for t in trims.values()]
    rows = pinakas_rythmon(files)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rythmoi.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    for r in rows:
        print(r)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("exagogi")
    p.add_argument("dest")
    p.add_argument("parts", nargs="+")
    p = sub.add_parser("maestro")
    p.add_argument("--extract", action="store_true")
    p = sub.add_parser("rythmoi")
    p.add_argument("--maestro", action="store_true")
    p.add_argument("--fsd50k", action="store_true")
    p = sub.add_parser("fsd50k")
    p.add_argument("--workers", type=int, default=8)
    sub.add_parser("perikopi50")
    p = sub.add_parser("perikopes")
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("bench")
    p.add_argument("--n", type=int, default=50)
    a = ap.parse_args(argv)
    {"exagogi": cmd_exagogi, "maestro": cmd_maestro, "rythmoi": cmd_rythmoi, "fsd50k": cmd_fsd50k,
     "perikopi50": cmd_perikopi50, "bench": cmd_bench, "perikopes": cmd_perikopes}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
