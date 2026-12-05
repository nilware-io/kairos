# SPDX-License-Identifier: MIT
"""Υ7Α data, Stage 0 after the gate (CPU): sample-rate table and the held-out split of B.

Items of the v3 proposal §2.4 (docs/design/upsilon7alpha-protasi-v3-2026-12-05.md):

- (λ) `rythmoi`: original sample rate per source, aggregate only (files and hours
  per rate, channels, MPEG version); rates < 44.1 kHz are flagged. With
  `--fasma N` it also measures, descriptively, the effective bandwidth of every
  file from N random decoded segments (the frequency above which less than
  1e-6 of the segment energy lies: an MP3 encoder lowpass shows up here).
  Audio is decoded on demand and never written to disk; nothing per file is
  written to the repo.
- (ζ) `diaxorismos`: the held-out part of B, per track, stratified by album
  (Στεφ 5/12/2026 04:27, answer 5 of §2.15). Order of events: the rule below,
  including the repeated-title exclusion (a session proposal), was written
  before the first draw. The first draw used a numpy permutation; it was
  replaced by the hash ranking below after its aggregate numbers (hours) had
  been seen, for library stability, not for its outcome. No model has seen B.
  All four variants (hash/permutation x with/without the title rule) are
  recorded as aggregates. FROZEN (Στεφ 5/12/2026 15:12): the FIRST draw,
  method "permutation" with the repeated-title rule (25 tracks, 1.802 h,
  holdout_sha256 FROZEN_HOLDOUT_SHA256), because the hash method was adopted
  after the first draw's aggregates had been seen; keeping the first draw
  avoids choosing the outcome. `diaxorismos` draws with FROZEN_METHOD and
  refuses to write anything whose hash is not FROZEN_HOLDOUT_SHA256 (a numpy
  whose Generator stream changed would be caught here: the stored list stays
  authoritative); `load_holdout_B()` refuses any other list. Rule:
    * album = (TPE2 or TPE1, TALB) from the ID3 tags of the 4/12 manifest;
    * an album with n >= 5 tracks gives k = max(1, floor(n/10 + 1/2)) tracks to
      the held-out set; smaller albums stay whole in pretraining;
    * session proposal (§ note): a track whose normalised title (TIT2) occurs
      more than once in B is not eligible for the held-out set, so the same
      song (another take, a compilation) cannot sit on both sides; k is still
      computed from the full album size and capped by the eligible count;
    * frozen draw ("permutation"): one numpy Generator from the RNG string
      SEED = `20261205:upsilon7alpha:B-holdout-track` (first 8 bytes of its
      sha256); albums in the order of sha256(album key), tracks inside an album
      in file-sha256 order, each album with k > 0 takes
      rng.permutation(n_eligible)[:k]. Independent of paths and index order,
      but not of the numpy version (NEP 19), hence the hash check above;
    * the replaced variant ("hash", recorded only): inside each album the
      eligible tracks ranked by sha256(SEED + ":" + file sha256), first k.
  Freeze (§2.8): `diaxorismos` refuses to replace a stored list, or the repo
  aggregate, whose `holdout_sha256` differs from the new draw unless `--force`
  is given; `load_holdout_B()` recomputes the hash of the stored list and
  checks it against the stored value and against the repo aggregate.
  The list (index positions, file sha256, paths) is written outside git, to
  ~/.cache/kairos/upsilon7alpha/; the repo gets only aggregate counts and the
  sha256 of the sorted held-out file hashes (`holdout_sha256`).

Run:
  python upsilon7alpha_dedomena.py rythmoi [--fasma 3] [--workers 32]
  python upsilon7alpha_dedomena.py diaxorismos [--force]
  python upsilon7alpha_dedomena.py diarroi [--workers 32]

- `diarroi` (leakage): searches every A file and every other B file, at all lags, for 20 s
  band-flux queries of each held-out B track, each at 4 sub-hop phases; aggregate scores only.

The directory names of A and B are read from ~/.cache/kairos/upsilon7alpha/collections.json
(outside git); the code knows only the labels A and B.
"""

import argparse
import collections
import hashlib
import json
import os
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import upsilon7alpha_audio as A

HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache/kairos/upsilon7alpha"
MANIFEST = CACHE / "manifest_own_2026-12-04.json"
SPLIT_FILE = CACHE / "B_holdout_track.json"
OUT = HERE / "runs/2026-12-05/upsilon7alpha_stadio0_cpu/dedomena"
# The directory names of the two family archives are private: they live only in a mapping file
# outside git, {"A": <index name>, "B": <index name>} (the stems of the frame-index JSON files).
COLL_MAP = CACHE / "collections.json"
SEED_B = "20261205:upsilon7alpha:B-holdout-track"
# Frozen B hold-out (Στεφ 5/12/2026 15:12): the first draw, permutation with the title rule.
FROZEN_METHOD = "permutation"
FROZEN_HOLDOUT_SHA256 = "b8462b168d3cab57f78710a9c0f507e2efe5d0d88937ca32f1cfe506f8c8ecd0"
MIN_ALBUM, FRAC = 5, 0.10
MIN_DECADE_ALBUMS = 3
FASMA_SEG_S = 4.0            # seconds per bandwidth segment
FASMA_NFFT = 4096
FASMA_REL = 1e-6             # energy fraction left above the effective bandwidth
LOW_RATE = 44100


def coll(label, mapping=None, index_dir=None):
    """Index name of source `label` ("A" or "B") from the private mapping file (outside git)."""
    mp = Path(mapping or COLL_MAP)
    if not mp.exists():
        raise RuntimeError(f"missing {mp}: write {{\"A\": ..., \"B\": ...}} with the frame-index stems")
    name = json.loads(mp.read_text())[label]
    idx = Path(index_dir or A.INDEX_DIR)
    if not (idx / f"{name}.json").exists():
        raise RuntimeError(f"source {label}: mapped index not found in {idx}")
    return name


def label_of(name):
    """Greek source label (Α/Β) of an index name."""
    return {coll("A"): "Α", coll("B"): "Β"}[name]


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def rng_of(s):
    """numpy Generator from an RNG string (first 8 bytes of its sha256, as upsilon7alpha_stage0.rng_of).
    Used only to reproduce the first (permutation) draw for comparison."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little"))


def hash_int(s, n):
    """Integer in [0, n) from the sha256 of s (stable across library versions)."""
    return int(sha(s), 16) % n


# ---------------------------------------------------------------- (λ) sample rates

def rate_table(docs):
    """docs: {label: index JSON}. Aggregate rows per (source, sr, channels, MPEG version)."""
    rows = []
    for label, d in docs.items():
        agg = collections.defaultdict(lambda: [0, 0.0])
        for f in d["files"]:
            a = agg[(f["sr"], f["channels"], f["version"])]
            a[0] += 1
            a[1] += f["seconds"] / 3600
        tot = sum(v[1] for v in agg.values())
        for (sr, ch, ver), (n, h) in sorted(agg.items()):
            rows.append({"source": label, "sr": sr, "channels": ch,
                         "mpeg": {3: "MPEG-1", 2: "MPEG-2", 0: "MPEG-2.5"}[ver] + " Layer III",
                         "files": n, "hours": round(h, 3), "share_hours": round(h / tot, 4),
                         "below_44k1": sr < LOW_RATE, "above_48k": sr > 48000})
    return rows


def effective_bandwidth(x, sr, nfft=FASMA_NFFT, rel=FASMA_REL):
    """Mean Hann power spectrum of mono x; returns (f_eff Hz, total energy). f_eff: lowest bin edge
    above which less than `rel` of the energy lies. None when x is silent."""
    if len(x) < nfft:
        return None, 0.0
    hop = nfft // 2
    w = np.hanning(nfft).astype(np.float64)
    nfr = 1 + (len(x) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(nfr)[:, None]
    p = (np.abs(np.fft.rfft(x[idx].astype(np.float64) * w, axis=1)) ** 2).mean(0)
    tot = float(p.sum())
    if tot <= 0:
        return None, 0.0
    above = np.cumsum(p[::-1])[::-1] / tot      # energy share at and above bin j
    j = int(np.argmax(above < rel)) if (above < rel).any() else len(p)
    return j * sr / nfft, tot


def _fasma_job(args):
    cn, i, nseg = args
    c = _coll_cached(cn)
    f = c.files[i]
    L = int(FASMA_SEG_S * f["sr"])
    if f["n_samples"] <= L:
        return cn, i, f["sr"], None, 0
    key = f"20261205:upsilon7alpha:fasma:{f['sha256']}"
    best, err = [], 0
    for a in sorted(hash_int(f"{key}:{s}", f["n_samples"] - L) for s in range(nseg)):
        try:
            x = c.segment(i, a, L)
        except RuntimeError:          # decoder returned fewer frames than indexed: segment skipped, counted
            err += 1
            continue
        fe, e = effective_bandwidth(x.mean(1), f["sr"])
        if fe is not None:
            best.append(fe)
    return cn, i, f["sr"], (max(best) if best else None), err


_fasma_job.cache = {}


def fasma(colls, nseg, workers):
    """Per file: the maximum over nseg segments of the effective bandwidth. Aggregates only."""
    jobs = [(c, i, nseg) for c in colls for i in range(len(json.loads((A.INDEX_DIR / f"{c}.json").read_text())["files"]))]
    res = collections.defaultdict(list)
    none, errs = collections.Counter(), collections.Counter()
    with ProcessPoolExecutor(workers) as ex:
        for cn, i, sr, fe, err in ex.map(_fasma_job, jobs, chunksize=4):
            errs[(cn, sr, "segments")] += err
            errs[(cn, sr, "files")] += err > 0
            if fe is None:
                none[(cn, sr)] += 1
            else:
                res[(cn, sr)].append(fe)
    out = []
    for (cn, sr), v in sorted(res.items(), key=lambda kv: (label_of(kv[0][0]), kv[0][1])):
        v = np.asarray(v)
        out.append({"source": label_of(cn), "sr": sr, "files": int(len(v)), "silent_or_short": none[(cn, sr)],
                    "decode_error_segments": errs[(cn, sr, "segments")],
                    "files_with_decode_error": errs[(cn, sr, "files")],
                    "f_eff_hz": {q: round(float(np.percentile(v, p))) for q, p in
                                 (("p05", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95))},
                    "f_eff_min_hz": round(float(v.min())), "f_eff_max_hz": round(float(v.max())),
                    "share_below_16k": round(float((v < 16000).mean()), 4),
                    "share_below_19k": round(float((v < 19000).mean()), 4)})
    return out


# ---------------------------------------------------------------- (ζ) held-out B

def norm_title(s):
    s = unicodedata.normalize("NFD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " ".join(s.casefold().split())


def k_holdout(n, min_album=MIN_ALBUM, frac=FRAC):
    return 0 if n < min_album else max(1, int(n * frac + 0.5))


def split_tracks(tracks, seed=SEED_B, exclude_repeated_titles=True, method=FROZEN_METHOD):
    """tracks: list of dicts with keys i, sha256, album (tuple of str), title, seconds, year.
    Returns (sorted list of held-out i, per-album stats). Deterministic in contents, not in order.
    method "permutation" (the first draw; FROZEN by Στεφ 15:12, default): one numpy
    Generator rng_of(seed), albums in key-hash order, tracks in file-sha256 order, each album with
    k > 0 takes rng.permutation(n_eligible)[:k].
    method "hash" (the replaced second draw, recorded only): first k eligible tracks ranked by
    sha256(seed:file sha256)."""
    rep = collections.Counter(norm_title(t["title"]) for t in tracks)
    albums = collections.defaultdict(list)
    for t in tracks:
        albums[t["album"]].append(t)
    hold, stats = [], []
    rng = rng_of(seed) if method == "permutation" else None
    for key in sorted(albums, key=lambda k: sha("\x00".join(k))):
        if method == "hash":
            ts = sorted(albums[key], key=lambda t: sha(f"{seed}:{t['sha256']}"))
        elif method == "permutation":
            ts = sorted(albums[key], key=lambda t: t["sha256"])
        else:
            raise ValueError(method)
        elig = [t for t in ts if not (exclude_repeated_titles and rep[norm_title(t["title"])] > 1)]
        k = min(k_holdout(len(ts)), len(elig))
        if method == "hash":
            picked = elig[:k]
        else:
            picked = [elig[j] for j in rng.permutation(len(elig))[:k]] if k > 0 else []
        hold += [t["i"] for t in picked]
        years = {t["year"] for t in ts if t["year"] is not None}
        stats.append({"n": len(ts), "eligible": len(elig), "k": k, "k_rule": k_holdout(len(ts)),
                      "hours": sum(t["seconds"] for t in ts) / 3600,
                      "hold_hours": sum(t["seconds"] for t in picked) / 3600,
                      "year": min(years) if years else None})
    return sorted(hold), stats


def decade_bins(years, min_albums=MIN_DECADE_ALBUMS):
    """Merge adjacent decades (oldest first) until each bin has >= min_albums albums; a short
    last bin is merged into the previous one. Returns [(first_decade, last_decade, n_albums)]."""
    cnt = collections.Counter(y // 10 * 10 for y in years if y is not None)
    bins, cur = [], None
    for dec in sorted(cnt):
        cur = [dec, dec, cnt[dec]] if cur is None else [cur[0], dec, cur[2] + cnt[dec]]
        if cur[2] >= min_albums:
            bins.append(tuple(cur))
            cur = None
    if cur is not None:
        if bins:
            a, _, n = bins.pop()
            bins.append((a, cur[1], n + cur[2]))
        else:
            bins.append(tuple(cur))
    return bins


def year_of(s):
    s = (s or "").strip()
    return int(s[:4]) if len(s) >= 4 and s[:4].isdigit() else None


def b_tracks(index_dir=A.INDEX_DIR, manifest=MANIFEST, coll_map=None):
    """B tracks from the frame index (positions i, sha256, seconds) and the 4/12 manifest (tags);
    the two are matched by path and must agree on sha256."""
    doc = json.loads((Path(index_dir) / f"{coll('B', coll_map, index_dir)}.json").read_text())
    man = {(m["collection"], m["file"]): m for m in json.loads(Path(manifest).read_text())}
    out = []
    for i, f in enumerate(doc["files"]):
        m = man.get(tuple(f["path"].split("/", 1)))
        if m is None:                                  # no path in the message: it may reach a log
            raise RuntimeError(f"index position {i} missing from the manifest")
        if m["sha256"] != f["sha256"]:
            raise RuntimeError(f"index/manifest sha256 mismatch at position {i}")
        tg = m["tags"]
        out.append({"i": i, "sha256": f["sha256"], "path": f["path"], "seconds": f["seconds"],
                    "album": ((tg.get("TPE2") or tg.get("TPE1") or "").strip(), (tg.get("TALB") or "").strip()),
                    "title": tg.get("TIT2") or "", "year": year_of(tg.get("TDRC"))})
    return out


def hash_of_list(shas):
    return sha("\n".join(sorted(shas)))


def holdout_sha256(tracks, hold):
    by = {t["i"]: t["sha256"] for t in tracks}
    return hash_of_list(by[i] for i in hold)


def load_holdout_B(index_dir=A.INDEX_DIR, split_file=SPLIT_FILE, aggregate=OUT / "diaxorismos_B.json", coll_map=None,
                   expect_sha256=FROZEN_HOLDOUT_SHA256):
    """Set of B index positions in the held-out set. Checks that the stored list hashes to its stored
    holdout_sha256, that this is the frozen draw (`expect_sha256`; None only in tests on synthetic
    data), that it equals the repo aggregate (if `aggregate` is given), and that every stored file
    sha256 still sits at its index position."""
    sp = json.loads(Path(split_file).read_text())
    got = hash_of_list(t["sha256"] for t in sp["holdout"])
    if got != sp["holdout_sha256"]:
        raise RuntimeError("held-out list does not match its own holdout_sha256")
    if expect_sha256 is not None and got != expect_sha256:
        raise RuntimeError("held-out list is not the frozen draw (FROZEN_HOLDOUT_SHA256)")
    if aggregate is not None and json.loads(Path(aggregate).read_text())["holdout_sha256"] != got:
        raise RuntimeError("held-out list differs from the frozen repo aggregate (diaxorismos_B.json)")
    doc = json.loads((Path(index_dir) / f"{coll('B', coll_map, index_dir)}.json").read_text())
    for t in sp["holdout"]:
        if t["i"] >= len(doc["files"]) or doc["files"][t["i"]]["sha256"] != t["sha256"]:
            raise RuntimeError("B index changed since the split was drawn: re-check before use")
    return {t["i"] for t in sp["holdout"]}


def _check_frozen(path, hsha, force):
    """Refuse to replace a stored split (list or aggregate) with a different draw unless forced."""
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text()).get("holdout_sha256")
        if old != hsha and not force:
            raise SystemExit(f"{path.name}: stored holdout_sha256 {str(old)[:12]}… differs from the new draw "
                             f"{hsha[:12]}…; the split is frozen (§2.8). Use --force only by decision.")


def _variant(tracks, hold, ref, rep):
    by_i = {t["i"]: t for t in tracks}
    tot_h = sum(t["seconds"] for t in tracks) / 3600
    h = sum(by_i[i]["seconds"] for i in hold) / 3600
    return {"holdout_sha256": holdout_sha256(tracks, hold), "holdout_tracks": len(hold),
            "holdout_hours": round(h, 3), "holdout_share_hours": round(h / tot_h, 4),
            "common_with_main": len(set(ref) & set(hold)),
            "repeated_title_tracks_drawn": sum(1 for i in hold if rep[norm_title(by_i[i]["title"])] > 1)}


def diaxorismos(out=OUT, split_file=SPLIT_FILE, force=False, index_dir=A.INDEX_DIR, manifest=MANIFEST, coll_map=None,
                expect_sha256=FROZEN_HOLDOUT_SHA256):
    tracks = b_tracks(index_dir, manifest, coll_map)
    hold, stats = split_tracks(tracks, method=FROZEN_METHOD)
    hs = set(hold)
    hsha = holdout_sha256(tracks, hold)
    if expect_sha256 is not None and hsha != expect_sha256:
        raise SystemExit(f"draw {hsha[:12]}… is not the frozen hold-out {expect_sha256[:12]}… "
                         f"(numpy {np.__version__}); keep the stored list, do not redraw")
    _check_frozen(split_file, hsha, force)
    _check_frozen(out / "diaxorismos_B.json", hsha, force)
    variants = {f"{m}_{'with' if r else 'without'}_title_rule": split_tracks(tracks, exclude_repeated_titles=r, method=m)[0]
                for m in ("hash", "permutation") for r in (True, False)}
    rep = collections.Counter(norm_title(t["title"]) for t in tracks)
    by_i = {t["i"]: t for t in tracks}
    priv = {"seed": SEED_B, "rule": "per track, stratified by album; see upsilon7alpha_dedomena.py",
            "method": FROZEN_METHOD, "exclude_repeated_titles": True, "frozen": "Στεφ 5/12/2026 15:12",
            "holdout_sha256": hsha,
            "holdout": [{"i": i, "sha256": by_i[i]["sha256"], "path": by_i[i]["path"]} for i in hold]}
    Path(split_file).write_text(json.dumps(priv, ensure_ascii=False, indent=1))
    # decade bins over albums that contribute to the held-out set
    hold_alb = [s for s in stats if s["k"] > 0]
    bins = decade_bins([s["year"] for s in hold_alb])
    dec_rows = []
    for a, b, n in bins:
        ss = [s for s in hold_alb if s["year"] is not None and a <= s["year"] // 10 * 10 <= b]
        dec_rows.append({"decades": f"{a}s–{b}s" if a != b else f"{a}s", "albums": n,
                         "hold_tracks": sum(s["k"] for s in ss), "hold_hours": round(sum(s["hold_hours"] for s in ss), 3)})
    tot_h = sum(t["seconds"] for t in tracks) / 3600
    hold_h = sum(by_i[i]["seconds"] for i in hold) / 3600
    agg = {
        "seed": SEED_B, "rule": {"min_album_tracks": MIN_ALBUM, "k": "max(1, floor(n/10 + 1/2))",
                                 "exclude_repeated_titles": True, "album_key": "(TPE2 or TPE1, TALB)",
                                 "method": FROZEN_METHOD,
                                 "draw": "one numpy Generator from sha256(seed)[:8]; albums in sha256(album key) "
                                         "order, tracks in file-sha256 order; per album rng.permutation(n_eligible)[:k]"},
        "frozen": {"by": "Στεφ", "when": "2026-12-05 15:12",
                   "variant": "permutation_with_title_rule (the first draw)",
                   "why": "the hash method was adopted after the first draw's aggregates had been seen; the first "
                          "draw is kept to avoid choosing the outcome",
                   "numpy": np.__version__},
        "holdout_sha256": hsha, "holdout_sha256_of": "sha256 of the newline-joined sorted file sha256 of held-out tracks",
        "tracks": len(tracks), "hours": round(tot_h, 3),
        "albums": len(stats), "albums_ge5": sum(s["n"] >= MIN_ALBUM for s in stats),
        "tracks_in_small_albums": sum(s["n"] for s in stats if s["n"] < MIN_ALBUM),
        "repeated_title_tracks": sum(1 for t in tracks if rep[norm_title(t["title"])] > 1),
        "repeated_titles": sum(1 for v in rep.values() if v > 1),
        "albums_where_cap_bound": sum(s["k"] < s["k_rule"] for s in stats),
        "holdout_tracks": len(hold), "holdout_hours": round(hold_h, 3),
        "holdout_share_tracks": round(len(hold) / len(tracks), 4), "holdout_share_hours": round(hold_h / tot_h, 4),
        "pretrain_tracks": len(tracks) - len(hold), "pretrain_hours": round(tot_h - hold_h, 3),
        "k_per_album_hist": dict(sorted(collections.Counter(s["k"] for s in stats).items())),
        "albums_without_year": sum(s["year"] is None for s in stats),
        "decade_bins_holdout": dec_rows,
        "variants_for_decision": {
            "note": "main = permutation_with_title_rule (the first draw, FROZEN by Στεφ 5/12 15:12); "
                    "hash = the second draw, adopted after the first draw's aggregates were seen, not used",
            **{name: _variant(tracks, h, hold, rep) for name, h in variants.items()}},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "diaxorismos_B.json").write_text(json.dumps(agg, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in agg.items() if k not in ("rule",)}, ensure_ascii=False, indent=1))
    assert hs == load_holdout_B(index_dir, split_file, out / "diaxorismos_B.json", coll_map, expect_sha256)
    return agg


# ---------------------------------------------------------------- leakage of held-out B by content

DIA_HOP_S, DIA_WIN_S = 0.02, 0.05          # band-flux frames: 20 ms hop, 50 ms Hann window
DIA_EDGES = np.geomspace(100, 8000, 41)    # 40 log bands, below every encoder lowpass
DIA_Q_S = 20.0                             # query length (s)
DIA_CHUNK_FR = 6000                        # frames per decoded chunk (120 s)


def band_flux(x, sr):
    """x: mono float. Frame-to-frame difference of log band energies, shape (frames-1, 40)."""
    hop, n = int(round(DIA_HOP_S * sr)), int(round(DIA_WIN_S * sr))
    nf = 1 + (len(x) - n) // hop
    if nf < 2:
        return np.zeros((0, len(DIA_EDGES) - 1))
    idx = np.arange(n)[None] + hop * np.arange(nf)[:, None]
    S = np.abs(np.fft.rfft(x[idx].astype(np.float64) * np.hanning(n), axis=1)) ** 2
    fr = np.fft.rfftfreq(n, 1 / sr)
    band = np.searchsorted(DIA_EDGES, fr, side="right") - 1
    W = (band[:, None] == np.arange(len(DIA_EDGES) - 1)[None]).astype(np.float64)   # bins -> bands
    return np.diff(np.log(S @ W + 1e-9), axis=0)


def _log_bands_file(c, i):
    """Log band energies of a whole file, decoded in chunks with exact frame alignment."""
    f = c.files[i]
    sr = f["sr"]
    hop, n = int(round(DIA_HOP_S * sr)), int(round(DIA_WIN_S * sr))
    nf_tot = 1 + (f["n_samples"] - n) // hop
    parts, err = [], 0
    for k0 in range(0, nf_tot, DIA_CHUNK_FR):
        k1 = min(nf_tot, k0 + DIA_CHUNK_FR + 1)       # +1 frame so the diff spans chunk borders
        try:
            x = c.segment(i, k0 * hop, (k1 - k0 - 1) * hop + n).mean(1)
            F = band_flux(x, sr)                      # (k1-k0-1, 40)
        except RuntimeError:                          # undecodable chunk: zeros (score 0), counted
            F, err = np.zeros((k1 - k0 - 1, len(DIA_EDGES) - 1)), err + 1
        parts.append(F)
    return (np.concatenate(parts) if parts else np.zeros((0, len(DIA_EDGES) - 1))), err


def ncc_max(T, Q, FT=None, nfft=None, cache=None):
    """Max over all lags of the normalised cross-correlation of query Q (m, b) inside T (L, b);
    each window of T is centred per band like Q. Returns -1 when T is shorter than Q.
    FT, nfft: optional precomputed rfft(T, nfft, axis=0), nfft >= L + m.
    cache: optional dict reused across queries on the same T (window statistics per m)."""
    m, L = len(Q), len(T)
    if L < m or m == 0:
        return -1.0
    Q = Q - Q.mean(0)
    nq = np.linalg.norm(Q)
    if not nq > 0:                                           # silent query: no information
        return -1.0
    if FT is None:
        nfft = 1 << int(np.ceil(np.log2(L + m)))
        FT = np.fft.rfft(T, nfft, axis=0)
    num = np.fft.irfft((FT * np.conj(np.fft.rfft(Q, nfft, axis=0))).sum(1), nfft)[:L - m + 1]
    cache = {} if cache is None else cache
    if m not in cache:
        if "cs" not in cache:
            cache["cs"] = np.vstack([np.zeros((1, T.shape[1])), np.cumsum(T, 0)])
            cache["cs2"] = np.concatenate([[0.0], np.cumsum((T ** 2).sum(1))])
        cs, cs2 = cache["cs"], cache["cs2"]
        s1 = cs[m:] - cs[:-m]                                # (L-m+1, b) window sums
        var = (cs2[m:] - cs2[:-m]) - (s1 ** 2).sum(1) / m
        ok = var > 1e-9 * m * T.shape[1]                     # (near) silent windows score 0
        cache[m] = (np.sqrt(np.where(ok, var, 1.0)), ok)
    sd, ok = cache[m]
    if not ok.any():
        return 0.0
    return float((num[ok] / (nq * sd[ok])).max())


DIA_PHASES = 4                             # sub-hop phases per query: 0, 5, 10, 15 ms


def _dia_queries(c, i):
    """Queries of one held-out track: [start][phase] band-flux arrays. Each start is snapped to the
    file's own 20 ms frame grid (phase 0 = exactly the target grid of the same file); the other
    phases shift by hop/4, so a copy at any grid offset is matched within 2.5 ms."""
    f = c.files[i]
    sr, secs = f["sr"], f["seconds"]
    hop, n = int(round(DIA_HOP_S * sr)), int(round(DIA_WIN_S * sr))
    starts = [secs / 3, 2 * secs / 3] if secs >= 3 * DIA_Q_S else [max(0.0, secs / 2 - DIA_Q_S / 2)]
    out = []
    for t0 in starts:
        t0 = min(t0, max(0.0, secs - DIA_Q_S - 0.1))
        nq = int(round(min(DIA_Q_S, secs - t0 - 0.05) * sr))
        a0 = int(t0 * sr) // hop * hop
        ph = []
        for p in range(DIA_PHASES):
            a = a0 + p * hop // DIA_PHASES
            nn = min(nq, f["n_samples"] - a)
            ph.append(band_flux(c.segment(i, a, nn).mean(1), sr) if nn > n else np.zeros((0, len(DIA_EDGES) - 1)))
        out.append(ph)
    return out


def _coll_cached(name):
    c = _fasma_job.cache.get(name)
    if c is None:
        c = _fasma_job.cache[name] = A.Collection(name, check=False)
    return c


DIA_BLOCK = 1 << 12                        # overlap-save FFT length (frames); query spectra ~1.3 MB each


def prep_queries(queries, nfft=DIA_BLOCK):
    """Precompute, per query: length m, norm of the centred query and conj(rfft(centred, nfft)).
    queries: nested lists [track][start][phase] of (m, b) arrays; same nesting is returned."""
    def one(q):
        m = len(q)
        if m == 0 or m > nfft // 2:
            return None
        qc = q - q.mean(0)
        nq = np.linalg.norm(qc)
        return (m, nq, np.conj(np.fft.rfft(qc, nfft, axis=0))) if nq > 0 else None
    return [[[one(q) for q in st] for st in qs] for qs in queries]


def ncc_blocks(T, prepped, nfft=DIA_BLOCK):
    """Same score as ncc_max (floored at 0) for every prepared query, by overlap-save over blocks of T.
    prepped: flat list of prep_queries entries (None = silent/invalid query, score -1)."""
    L, b = T.shape
    valid = [p for p in prepped if p is not None]
    best = [-1.0 if p is None or L < p[0] else 0.0 for p in prepped]
    if not valid or L < min(p[0] for p in valid):
        return best
    mmax = max(p[0] for p in valid)
    step = nfft - mmax + 1                                   # lags per block valid for every query
    cs = np.vstack([np.zeros((1, b)), np.cumsum(T, 0)])
    cs2 = np.concatenate([[0.0], np.cumsum((T ** 2).sum(1))])
    stats = {}
    for m in {p[0] for p in valid if p[0] <= L}:
        s1 = cs[m:] - cs[:-m]
        var = (cs2[m:] - cs2[:-m]) - (s1 ** 2).sum(1) / m
        ok = var > 1e-9 * m * b
        stats[m] = (np.where(ok, np.sqrt(np.where(ok, var, 1.0)), np.inf))   # inf: silent window -> 0
    for s0 in range(0, L, step):
        blk = T[s0:s0 + nfft]
        FT = np.fft.rfft(blk, nfft, axis=0)
        for k, p in enumerate(prepped):
            if p is None or p[0] > L:
                continue
            m, nq, FQ = p
            n_lag = min(step, L - m + 1 - s0)
            if n_lag <= 0:
                continue
            num = np.fft.irfft((FT * FQ).sum(1), nfft)[:n_lag]
            v = float((num / (nq * stats[m][s0:s0 + n_lag])).max())
            if v > best[k]:
                best[k] = v
    return best


def _dia_init(prepped):
    _dia_init.prepped = prepped


def _dia_job(args):
    """Scores of one target file against all held-out tracks: [track][start] max over phases.
    The prepared queries come from the pool initializer (not pickled per job)."""
    label, name, i = args
    pq = _dia_init.prepped
    T, err = _log_bands_file(_coll_cached(name), i)
    flat = [p for qs in pq for st in qs for p in st]
    sc = iter(ncc_blocks(T, flat))
    return label, i, [[max(next(sc) for _ in st) for st in qs] for qs in pq], err


DIA_CTRL_PAD_S = 20.0                      # positive control: excerpt = query +- 20 s, not the whole track


def _dia_resampled_self(args):
    """Positive control: an excerpt around each query of the held-out track, resampled to 48 kHz
    (linear) at -6 dB, searched at all lags with the track's own queries (max over phases)."""
    name, i, qs = args
    c = _coll_cached(name)
    f = c.files[i]
    sr, secs = f["sr"], f["seconds"]
    starts = [secs / 3, 2 * secs / 3] if secs >= 3 * DIA_Q_S else [max(0.0, secs / 2 - DIA_Q_S / 2)]
    out = []
    for t0, st in zip(starts, qs):
        t0 = min(t0, max(0.0, secs - DIA_Q_S - 0.1))
        a = max(0, int((t0 - DIA_CTRL_PAD_S) * sr))
        b = min(f["n_samples"], int((t0 + DIA_Q_S + DIA_CTRL_PAD_S) * sr))
        try:
            x = c.segment(i, a, b - a).mean(1).astype(np.float64)
        except RuntimeError:
            continue
        # resample on an arbitrary 48 kHz grid (starting 7 us after the excerpt) so the phase is not aligned
        t = 7e-6 + np.arange(int((len(x) - 1) * 48000 / sr)) / 48000
        y = 0.5 * np.interp(t, np.arange(len(x)) / sr, x)
        T = band_flux(y, 48000)
        out.append(max(ncc_max(T, q) for q in st))
    return out


def diarroi(workers, out=OUT):
    """Content check: does any held-out B track also occur in A or in the B pretraining part?
    Each held-out track gives 1-2 queries of 20 s at 4 sub-hop phases; every A file and every other
    B file is searched at all lags. Aggregates only."""
    import time
    t0 = time.time()
    hold = sorted(load_holdout_B())
    na, nb = coll("A"), coll("B")
    cb = A.Collection(nb, check=False)
    queries = [_dia_queries(cb, i) for i in hold]
    nA = len(json.loads((A.INDEX_DIR / f"{na}.json").read_text())["files"])
    jobs = [("A", na, j) for j in range(nA)] + [("B", nb, j) for j in range(len(cb.files))]
    best = {"A": np.full((len(hold), nA), -1.0), "B_pretrain": np.full((len(hold), len(cb.files)), -1.0)}
    self_score, other_holdout = [], []
    dec_err = collections.Counter()
    pos = {i: r for r, i in enumerate(hold)}
    with ProcessPoolExecutor(workers, initializer=_dia_init, initargs=(prep_queries(queries),)) as ex:
        for label, j, sc, err in ex.map(_dia_job, jobs, chunksize=2):
            dec_err[label] += err
            for r, v in enumerate(sc):
                m = max(v)
                if label == "A":
                    best["A"][r, j] = m
                elif j in pos and pos[j] == r:
                    self_score += [u for u in v if u > -1]
                elif j in pos:
                    other_holdout.append(m)
                else:
                    best["B_pretrain"][r, j] = m
        resamp = list(ex.map(_dia_resampled_self, [(nb, i, q) for i, q in zip(hold, queries)]))
    hs = set(hold)
    ctrl = [u for v in resamp for u in v if u > -1]
    res = {"setup": {"queries_per_track": "2 x 20 s at 1/3 and 2/3 (1 if shorter than 60 s), start snapped to "
                                          "the file's 20 ms grid",
                     "phases": f"{DIA_PHASES} sub-hop phases per query (0, 5, 10, 15 ms), max taken",
                     "feature": "frame difference of log energy in 40 log bands 100-8000 Hz, 20 ms hop, 50 ms Hann",
                     "score": "max over all lags of the normalised cross-correlation (window centred per band)",
                     "per_pair": "max over the queries and phases of the track",
                     "resampled_control": "excerpt query +- 20 s, linear resampling to 48 kHz on an unaligned "
                                          "grid, -6 dB",
                     "workers": workers, "wall_s": None},
           "holdout_tracks": len(hold), "queries": sum(len(q) for q in queries),
           "silent_queries": sum(not np.linalg.norm(st[0] - st[0].mean(0)) > 0 for qs in queries for st in qs),
           "positive_control_self_min": round(min(self_score), 4),
           "positive_control_resampled_48k_minus6dB_min": round(min(ctrl, default=float("nan")), 4),
           "positive_control_resampled_48k_minus6dB_p50": round(float(np.median(ctrl)) if ctrl else float("nan"), 4),
           "positive_control_resampled_queries": len(ctrl),
           "null_other_holdout_B_max": round(max(other_holdout, default=float("nan")), 4),
           "undecodable_120s_chunks": dict(dec_err)}
    for name, M in best.items():
        cols = [j for j in range(M.shape[1]) if not (name == "B_pretrain" and j in hs)]
        M = M[:, cols]
        per_track = M.max(1)
        res[name] = {"targets": len(cols), "pairs": int(M.size),
                     "pair_score_p50": round(float(np.median(M)), 4), "pair_score_p99_9": round(float(np.percentile(M, 99.9)), 4),
                     "per_track_max": sorted(round(float(v), 3) for v in per_track),
                     **{f"tracks_with_match_ge_{t}": int((per_track >= t).sum()) for t in (0.3, 0.5, 0.7, 0.9)}}
    null_max = max(res["A"]["per_track_max"][-1], res["B_pretrain"]["per_track_max"][-1])
    res["margin_resampled_control_min_minus_null_max"] = round(res["positive_control_resampled_48k_minus6dB_min"] - null_max, 4)
    res["setup"]["wall_s"] = round(time.time() - t0, 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "diarroi.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def rythmoi(nseg, workers, out=OUT):
    docs = {lb: json.loads((A.INDEX_DIR / f"{coll(k)}.json").read_text()) for k, lb in (("A", "Α"), ("B", "Β"))}
    rows = rate_table(docs)
    res = {"rates": rows, "other_sources_present": [],
           "planned_sources_nominal": [
               # nominal rates from v3 §2.6, not measured: the audio is not on disk yet
               {"source": "LibriSpeech", "sr": 16000, "measured": False, "below_44k1": True,
                "note": "speech from 16 kHz; flagged: the countermeasure lowpass applies with its own limits"},
               {"source": "DCASE bioacoustic", "sr": "mixed", "measured": False, "below_44k1": "possibly",
                "note": "mixed rates, possibly < 44.1 kHz (unconfirmed in v3)"},
               {"source": "GuitarSet, FSD50K, IDMT", "sr": 44100, "measured": False, "below_44k1": False},
               {"source": "MAESTRO", "sr": "44100 or 48000", "measured": False, "below_44k1": False}],
           "complete": False}
    if nseg:
        import time
        t0 = time.time()
        res["fasma"] = fasma([coll("A"), coll("B")], nseg, workers)
        res["fasma_setup"] = {"segments_per_file": nseg, "segment_s": FASMA_SEG_S, "nfft": FASMA_NFFT,
                              "rel_energy": FASMA_REL, "mono": "mean of channels",
                              "per_file": "max over segments", "wall_s": round(time.time() - t0, 1),
                              "offsets": "sha256('20261205:upsilon7alpha:fasma:<file sha256>:<s>') mod (n_samples - L)"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "rythmoi.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["rythmoi", "diaxorismos", "diarroi"])
    p.add_argument("--fasma", type=int, default=0, help="segments per file for the bandwidth measurement (0 = off)")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--force", action="store_true", help="replace a stored split with a different draw")
    a = p.parse_args(argv)
    if a.cmd == "rythmoi":
        rythmoi(a.fasma, a.workers)
    elif a.cmd == "diarroi":
        diarroi(a.workers)
    else:
        diaxorismos(force=a.force)


if __name__ == "__main__":
    sys.exit(main())
