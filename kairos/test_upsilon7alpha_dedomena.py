# SPDX-License-Identifier: MIT
"""CPU tests of upsilon7alpha_dedomena.py on synthetic data only (no archive audio, no tags).
Run: python test_upsilon7alpha_dedomena.py  (or pytest)."""

import hashlib
import json
import random
import tempfile
from pathlib import Path

import numpy as np

import upsilon7alpha_dedomena as D


def fake_tracks(sizes, seed=0, repeat=()):
    """Albums of the given sizes; `repeat` = list of (album, track) pairs that share one title."""
    r = random.Random(seed)
    out, i = [], 0
    for a, n in enumerate(sizes):
        for t in range(n):
            title = "shared" if (a, t) in repeat else f"t{a}_{t}"
            out.append({"i": i, "sha256": hashlib.sha256(f"{a}:{t}".encode()).hexdigest(),
                        "album": (f"artist{a % 2}", f"album{a}"), "title": title,
                        "seconds": r.uniform(120, 300), "year": 1980 + 3 * a})
            i += 1
    return out


def test_k_rule():
    assert [D.k_holdout(n) for n in (1, 4, 5, 9, 14, 15, 24, 25, 42)] == [0, 0, 1, 1, 1, 2, 2, 3, 4]


def test_stratified_and_deterministic():
    tr = fake_tracks([1, 2, 5, 8, 12, 15, 20, 42])
    hold, stats = D.split_tracks(tr, exclude_repeated_titles=False)
    alb = {t["i"]: t["album"] for t in tr}
    per = {}
    for i in hold:
        per[alb[i]] = per.get(alb[i], 0) + 1
    want = {("artist%d" % (a % 2), "album%d" % a): D.k_holdout(n) for a, n in enumerate([1, 2, 5, 8, 12, 15, 20, 42])}
    assert per == {k: v for k, v in want.items() if v}, per
    assert len(hold) == sum(want.values()) == 1 + 1 + 1 + 2 + 2 + 4
    # same result when the input order and the index positions are shuffled (content, not order)
    tr2 = [dict(t) for t in tr]
    random.Random(1).shuffle(tr2)
    perm = list(range(len(tr2)))
    random.Random(2).shuffle(perm)
    for t, j in zip(tr2, perm):
        t["i"] = j
    hold2, _ = D.split_tracks(tr2, exclude_repeated_titles=False)
    s1 = sorted({t["i"]: t["sha256"] for t in tr}[i] for i in hold)
    s2 = sorted({t["i"]: t["sha256"] for t in tr2}[i] for i in hold2)
    assert s1 == s2
    # another seed gives another split
    hold3, _ = D.split_tracks(tr, seed="other", exclude_repeated_titles=False)
    assert hold3 != hold


def test_repeated_titles_never_held_out():
    rep = [(3, t) for t in range(8)] + [(4, 0)]        # album 3: all 8 tracks share a title; album 4 one more
    tr = fake_tracks([1, 2, 5, 8, 12, 15], repeat=rep)
    hold, stats = D.split_tracks(tr)
    by = {t["i"]: t for t in tr}
    assert all(by[i]["title"] != "shared" for i in hold)
    st = {s["n"]: s for s in stats}
    assert st[8]["eligible"] == 0 and st[8]["k"] == 0 and st[8]["k_rule"] == 1   # capped by eligibility
    assert st[12]["eligible"] == 11 and st[12]["k"] == 1


def test_draw_is_hash_ranking():
    # the replaced "hash" variant: first k eligible by sha256(seed:file sha), no RNG library
    tr = fake_tracks([5, 12, 15])
    hold, _ = D.split_tracks(tr, exclude_repeated_titles=False, method="hash")
    want = []
    for a, n in enumerate([5, 12, 15]):
        ts = [t for t in tr if t["album"][1] == f"album{a}"]
        ts.sort(key=lambda t: hashlib.sha256(f"{D.SEED_B}:{t['sha256']}".encode()).hexdigest())
        want += [t["i"] for t in ts[:D.k_holdout(n)]]
    assert hold == sorted(want)


FAKE_B = "fake-source-b"


def _fake_world(tmp, tr):
    """Temporary B frame index, manifest and private A/B mapping for the synthetic tracks."""
    idx = tmp / "index"
    idx.mkdir()
    (idx / f"{FAKE_B}.json").write_text(json.dumps({"files": [
        {"path": f"{FAKE_B}/f{t['i']}.mp3", "sha256": t["sha256"], "seconds": t["seconds"]} for t in tr]}))
    man = tmp / "manifest.json"
    man.write_text(json.dumps([{"collection": FAKE_B, "file": f"f{t['i']}.mp3", "sha256": t["sha256"],
                                "tags": {"TPE1": t["album"][0], "TALB": t["album"][1], "TIT2": t["title"],
                                         "TDRC": str(t["year"])}} for t in tr]))
    cm = tmp / "collections.json"
    cm.write_text(json.dumps({"A": "fake-source-a", "B": FAKE_B}))
    return idx, man, cm


def test_freeze_and_load_checks():
    tr = fake_tracks([3, 5, 8, 12, 15, 20], repeat=[(4, 0), (5, 0)])
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        idx, man, cm = _fake_world(tmp, tr)
        out, sp = tmp / "out", tmp / "split.json"
        agg = D.diaxorismos(out=out, split_file=sp, index_dir=idx, manifest=man, coll_map=cm, expect_sha256=None)
        hold = D.load_holdout_B(idx, sp, out / "diaxorismos_B.json", cm, None)
        assert len(hold) == agg["holdout_tracks"] == 1 + 1 + 1 + 2 + 2
        var = agg["variants_for_decision"]
        assert var["permutation_with_title_rule"]["holdout_sha256"] == agg["holdout_sha256"]
        assert var["permutation_with_title_rule"]["common_with_main"] == len(hold)
        assert agg["rule"]["method"] == D.FROZEN_METHOD == "permutation"
        # the frozen constant: a list or a draw with any other hash is refused
        _raises(lambda: D.load_holdout_B(idx, sp, out / "diaxorismos_B.json", cm, "0" * 64), "not the frozen draw")
        try:
            D.diaxorismos(out=out, split_file=sp, index_dir=idx, manifest=man, coll_map=cm, expect_sha256="0" * 64)
            raise AssertionError("draw with another hash accepted")
        except SystemExit as e:
            assert "frozen" in str(e)
        assert all(var[k]["holdout_tracks"] == len(hold) for k in var if k != "note")
        assert var["hash_with_title_rule"]["repeated_title_tracks_drawn"] == 0
        assert var["permutation_with_title_rule"]["repeated_title_tracks_drawn"] == 0
        D.diaxorismos(out=out, split_file=sp, index_dir=idx, manifest=man, coll_map=cm, expect_sha256=None)     # same draw: allowed
        # a different draw (changed tags) is refused unless forced
        tr2 = [dict(t, album=("x", "one")) for t in tr]
        (tmp / "w2").mkdir()
        _, man2, _ = _fake_world(tmp / "w2", tr2)
        try:
            D.diaxorismos(out=out, split_file=sp, index_dir=idx, manifest=man2, coll_map=cm, expect_sha256=None)
            raise AssertionError("frozen split was replaced")
        except SystemExit:
            pass
        assert D.load_holdout_B(idx, sp, out / "diaxorismos_B.json", cm, None) == hold
        # list edited by hand: its own hash fails
        j = json.loads(sp.read_text())
        j["holdout"] = j["holdout"][1:]
        sp.write_text(json.dumps(j))
        _raises(lambda: D.load_holdout_B(idx, sp, out / "diaxorismos_B.json", cm, None), "own holdout_sha256")
        # list consistent with itself but not with the repo aggregate
        j["holdout_sha256"] = D.hash_of_list(t["sha256"] for t in j["holdout"])
        sp.write_text(json.dumps(j))
        _raises(lambda: D.load_holdout_B(idx, sp, out / "diaxorismos_B.json", cm, None), "frozen repo aggregate")
        # index changed: a held-out file no longer at its position
        D.diaxorismos(out=out, split_file=sp, index_dir=idx, manifest=man, force=True, coll_map=cm, expect_sha256=None)
        doc = json.loads((idx / f"{FAKE_B}.json").read_text())
        i0 = min(hold)
        doc["files"][i0]["sha256"] = "0" * 64
        (idx / f"{FAKE_B}.json").write_text(json.dumps(doc))
        _raises(lambda: D.load_holdout_B(idx, sp, out / "diaxorismos_B.json", cm, None), "B index changed")
        # and b_tracks refuses an index that disagrees with the manifest
        _raises(lambda: D.b_tracks(idx, man, cm), "sha256 mismatch")
        # an index file missing from the manifest: RuntimeError naming only the position, not the path
        doc["files"][i0]["path"] = f"{FAKE_B}/secret-name.mp3"
        (idx / f"{FAKE_B}.json").write_text(json.dumps(doc))
        try:
            D.b_tracks(idx, man, cm)
            raise AssertionError("no error")
        except RuntimeError as e:
            assert "missing from the manifest" in str(e) and "secret" not in str(e), e
        # the A/B mapping: missing file or unknown index name is refused
        _raises(lambda: D.coll("B", tmp / "nope.json", idx), "missing")
        _raises(lambda: D.coll("A", cm, idx), "not found")


def _raises(f, text):
    try:
        f()
    except RuntimeError as e:
        assert text in str(e), e
        return
    raise AssertionError(f"no RuntimeError ({text})")


class _FakeColl:
    def __init__(self, x, sr):
        self.x, self.files = x, [{"sr": sr, "n_samples": len(x), "seconds": len(x) / sr}]

    def segment(self, i, start, n):
        assert 0 <= start and start + n <= len(self.x)
        return self.x[start:start + n, None].astype(np.float32)


def test_leakage_features():
    rng = np.random.default_rng(3)
    sr = 44100
    # a "recording": noise with a random amplitude envelope (onsets), 70 s
    env = np.repeat(rng.uniform(0.05, 1, 700), sr // 10)
    x = rng.standard_normal(len(env)) * env
    # chunked whole-file features equal one-shot features
    old = D.DIA_CHUNK_FR
    D.DIA_CHUNK_FR = 500
    try:
        Fc, err = D._log_bands_file(_FakeColl(x, sr), 0)
        assert err == 0
    finally:
        D.DIA_CHUNK_FR = old
    F1 = D.band_flux(x.astype(np.float32), sr)
    assert Fc.shape == F1.shape and np.allclose(Fc, F1), (Fc.shape, F1.shape)
    # query from 30 s on; same recording resampled to 48 kHz at -6 dB scores high, other noise low
    q = D.band_flux(x[30 * sr:50 * sr], sr)
    t = np.arange(int(len(x) * 48000 / sr)) / 48000
    y = 0.5 * np.interp(t, np.arange(len(x)) / sr, x)
    assert D.ncc_max(D.band_flux(y, 48000), q) > 0.8
    env2 = np.repeat(rng.uniform(0.05, 1, 700), sr // 10)
    z = rng.standard_normal(len(env2)) * env2
    assert D.ncc_max(D.band_flux(z, sr), q) < 0.3
    assert D.ncc_max(q[:10], q) == -1.0


def test_permutation_variant_reproduces_first_draw():
    # the first draw: one Generator rng_of(seed), albums in key-hash order, tracks in sha order, permutation[:k]
    tr = fake_tracks([5, 12, 15, 25])
    hold, _ = D.split_tracks(tr, exclude_repeated_titles=False, method="permutation")
    rng = D.rng_of(D.SEED_B)
    albums = {}
    for t in tr:
        albums.setdefault(t["album"], []).append(t)
    want = []
    for key in sorted(albums, key=lambda k: D.sha("\x00".join(k))):
        ts = sorted(albums[key], key=lambda t: t["sha256"])
        k = D.k_holdout(len(ts))
        want += [ts[j]["i"] for j in rng.permutation(len(ts))[:k]]
    assert hold == sorted(want)


def test_query_phases_any_grid_offset():
    # a copy of the recording at any sub-hop offset scores > 0.9 with 4 phases (single phase: ~0.47 at 10 ms)
    rng = np.random.default_rng(5)
    sr = 44100
    env = np.repeat(rng.uniform(0.05, 1, 400), sr // 10)
    x = rng.standard_normal(len(env)) * env
    hop = int(round(D.DIA_HOP_S * sr))
    a0 = 10 * sr // hop * hop
    qs = [D.band_flux(x[a0 + p * hop // D.DIA_PHASES:a0 + p * hop // D.DIA_PHASES + 20 * sr], sr)
          for p in range(D.DIA_PHASES)]
    T = D.band_flux(x, sr)
    assert abs(D.ncc_max(T, qs[0]) - 1) < 1e-6                     # phase 0 lies on the target grid
    for off in (0, 110, 220, 441, 660, 881):                        # target shifted by 0-20 ms
        Tt = D.band_flux(x[off:], sr)
        cache = {}
        assert max(D.ncc_max(Tt, q, cache=cache) for q in qs) > 0.9, off


def test_ncc_blocks_equals_ncc_max():
    rng = np.random.default_rng(7)
    T = rng.standard_normal((5000, 40))
    T[1200:1700] = 0.0                                              # a silent stretch
    qs = [T[300:600] + 0.1 * rng.standard_normal((300, 40)), T[4200:4900], rng.standard_normal((100, 40)),
          np.zeros((50, 40)), T[:10]]
    want = [D.ncc_max(T, q) for q in qs]
    got = D.ncc_blocks(T, D.prep_queries([[qs]], nfft=2048)[0][0], nfft=2048)
    assert np.allclose(got, want, atol=1e-9), (got, want)
    short = D.ncc_blocks(T[:80], D.prep_queries([[qs[:3]]], nfft=2048)[0][0], nfft=2048)
    assert short[0] == short[1] == -1.0


def test_title_normalisation():
    assert D.norm_title("  Καλημέρα ") == D.norm_title("ΚΑΛΗΜΕΡΑ") == D.norm_title("καλημερα")


def test_decade_bins():
    assert D.decade_bins([1981, 1985, 1990, 1999, 2001, 2005, 2010, 2020, 2021, 2022, 2023]) == \
        [(1980, 1990, 4), (2000, 2010, 3), (2020, 2020, 4)]
    assert D.decade_bins([1981, 1995, 2003, 2004, 2005, 2021]) == [(1980, 2020, 6)]       # short tail merged back
    assert D.decade_bins([2001, 2002]) == [(2000, 2000, 2)]                          # too few: one bin


def test_effective_bandwidth():
    sr, n = 44100, 44100 * 4
    rng = np.random.default_rng(0)
    for fc in (11025, 16000, 19500):
        X = np.fft.rfft(rng.standard_normal(n))
        X[np.fft.rfftfreq(n, 1 / sr) > fc] = 0
        x = np.fft.irfft(X, n)
        fe, _ = D.effective_bandwidth(x, sr)
        assert abs(fe - fc) < 150, (fc, fe)
    fe, _ = D.effective_bandwidth(rng.standard_normal(n), sr)
    assert fe > 21800, fe                                     # full band
    assert D.effective_bandwidth(np.zeros(n), sr)[0] is None


def test_rate_table():
    docs = {"X": {"files": [{"sr": 44100, "channels": 2, "version": 3, "seconds": 3600},
                            {"sr": 22050, "channels": 1, "version": 2, "seconds": 1800},
                            {"sr": 44100, "channels": 2, "version": 3, "seconds": 1800}]}}
    rows = D.rate_table(docs)
    assert [(r["sr"], r["files"], r["hours"], r["below_44k1"]) for r in rows] == [(22050, 1, 0.5, True), (44100, 2, 1.5, False)]
    assert abs(sum(r["share_hours"] for r in rows) - 1) < 1e-9


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(name, "ok")
