# SPDX-License-Identifier: MIT
"""CPU tests of upsilon7alpha_migmata.py on synthetic data only (no dataset audio).
Run: python test_upsilon7alpha_migmata.py  (or pytest)."""

import io
import struct
import tempfile
import zipfile
from pathlib import Path

import numpy as np

import upsilon7alpha_migmata as M

SR = M.SR


def tone(n, f=440.0, a=0.5):
    return a * np.sin(2 * np.pi * f * np.arange(n) / SR)


def test_perikopi_silence_then_tone():
    x = np.concatenate([np.zeros(int(0.2 * SR)), tone(SR)])
    t = M.perikopi(x, SR)
    # first 5 ms window above (max - 30 dB) starts at most 5 ms before the tone, never after it
    assert int(0.195 * SR) - 1 <= t <= int(0.2 * SR), t


def test_perikopi_abrupt_start_is_zero():
    assert M.perikopi(tone(SR), SR) == 0


def test_perikopi_noise_floor_below_threshold():
    rng = np.random.default_rng(0)
    floor = 10 ** (-40 / 20) * 0.5 / np.sqrt(2)
    x = np.concatenate([rng.standard_normal(int(0.3 * SR)) * floor, tone(SR)])
    t = M.perikopi(x, SR)
    assert int(0.295 * SR) - 1 <= t <= int(0.3 * SR), t
    # a floor only 20 dB down is above the -30 dB threshold: trim stays 0
    x2 = np.concatenate([rng.standard_normal(int(0.3 * SR)) * floor * 10, tone(SR)])
    assert M.perikopi(x2, SR) == 0


def test_perikopi_silent_clip():
    assert M.perikopi(np.zeros(SR), SR) is None


ONT = [
    {"id": "R1", "name": "Sounds of things", "child_ids": ["V", "T"]},
    {"id": "R2", "name": "Natural sounds", "child_ids": ["W"]},
    {"id": "R3", "name": "Human sounds", "child_ids": [M.HUMAN_VOICE, "H"]},
    {"id": M.ANIMAL, "name": "Animal", "child_ids": ["dog"]},
    {"id": M.MUSIC, "name": "Music", "child_ids": ["guitar"]},
    {"id": "V", "name": "Vehicle", "child_ids": ["car", "bus"]},
    {"id": "T", "name": "Tools", "child_ids": ["saw", "car"]},  # car has two parents: group of min mid "T"
    {"id": "W", "name": "Water", "child_ids": ["rain", "stream"]},
    {"id": M.HUMAN_VOICE, "name": "Human voice", "child_ids": ["speech"]},
    {"id": "H", "name": "Hands", "child_ids": ["clap"]},
    {"id": "car", "name": "Car"}, {"id": "bus", "name": "Bus"}, {"id": "saw", "name": "Saw"},
    {"id": "rain", "name": "Rain"}, {"id": "stream", "name": "Stream"}, {"id": "speech", "name": "Speech"},
    {"id": "clap", "name": "Clap"}, {"id": "dog", "name": "Dog"}, {"id": "guitar", "name": "Guitar"},
]


def test_ontology_and_desmear():
    o = M.Ontologia(ONT)
    assert o.ancestors("car") == {"V", "T", "R1"}
    assert o.depth2("car") == {"V", "T"} and o.depth2("V") == {"V"} and o.depth2("R1") == set()
    assert M.desmear(["rain", "W", "R2", "clap"], o) == ["clap", "rain"]
    assert M.ektos_klado(["speech", "R3"], o) and M.ektos_klado(["guitar"], o)
    assert not M.ektos_klado(["clap", "H"], o)


def test_adeia():
    assert M.adeia_ok("http://creativecommons.org/publicdomain/zero/1.0/")
    assert M.adeia_ok("http://creativecommons.org/licenses/by/3.0/")
    assert not M.adeia_ok("http://creativecommons.org/licenses/by-nc/3.0/")
    assert not M.adeia_ok("http://creativecommons.org/licenses/sampling+/1.0/")


def test_atheata_groups_and_quarter_rule():
    o = M.Ontologia(ONT)
    vocab = [n["id"] for n in ONT]
    seira, n_cand = M.atheata_seira(vocab, o, seed="test")
    flat = sorted(m for g in seira for m in g)
    # no roots, nothing under Animal, Music or Human voice
    assert flat == sorted(["V", "T", "car", "bus", "saw", "W", "rain", "stream", "H", "clap"])
    assert n_cand == 10
    groups = sorted(map(tuple, seira))
    # no union (deviation A1): car (parents V and T) goes to the group of the smallest mid, "T"
    assert groups == [("H", "clap"), ("T", "car", "saw"), ("V", "bus"), ("W", "rain", "stream")]
    for seed in ["test", "a", "b", "c", "d"]:
        seira, n_cand = M.atheata_seira(vocab, o, seed=seed)
        want, i = [], 0
        while len(want) < n_cand / 4:  # groups taken while the count is below 1/4
            want += seira[i]
            i += 1
        ath, ng = M.atheata_epilogi(seira, n_cand)
        assert ath == sorted(want) and ng == i
        ath2, ng2 = M.atheata_epilogi(seira, n_cand, extra=1)
        assert ath2 == sorted(want + seira[i]) and ng2 == i + 1
    seira, n_cand = M.atheata_seira(vocab, o, seed="test")
    assert M.atheata_seira(vocab, o, seed="test") == (seira, n_cand)  # deterministic


def test_dexamenes():
    o = M.Ontologia(ONT)
    by = "http://creativecommons.org/licenses/by/3.0/"
    nc = "http://creativecommons.org/licenses/by-nc/3.0/"
    clips = [
        {"id": "a", "set": "dev", "split": "train", "mids": ["car", "V", "T", "R1"], "license": by},
        {"id": "b", "set": "dev", "split": "train", "mids": ["rain", "W", "R2"], "license": by},
        {"id": "c", "set": "dev", "split": "val", "mids": ["clap", "H", "R3"], "license": by},
        {"id": "d", "set": "dev", "split": "train", "mids": ["clap", "speech"], "license": by},
        {"id": "e", "set": "dev", "split": "train", "mids": ["car"], "license": nc},
        {"id": "f", "set": "eval", "split": None, "mids": ["rain", "W", "R2"], "license": by},
        {"id": "g", "set": "eval", "split": None, "mids": ["rain", "car", "W", "V", "T", "R1", "R2"], "license": by},
        {"id": "h", "set": "eval", "split": None, "mids": ["car", "V", "T", "R1"], "license": by},
    ]
    p = M.dexamenes(clips, ["W", "rain", "stream"], o)
    assert p == {"ekpaideusi": ["a"], "rythmisi": ["c"], "dokimi_atheato": ["f"], "dokimi_gnosto": ["h"]}


def fake_clips(n=40, seed=0):
    r = np.random.default_rng(seed)
    return [{"id": f"c{i}", "n": int(r.integers(int(0.3 * SR), 20 * SR)), "trim": int(r.integers(0, 2000))}
            for i in range(n)]


def test_prodiagrafi_bounds_and_determinism():
    cl = fake_clips()
    for k in range(200):
        s = M.prodiagrafi_migmatos("ekpaideusi", k, cl)
        assert s == M.prodiagrafi_migmatos("ekpaideusi", k, cl)
        assert 1 <= len(s["events"]) <= 6 and "thoryvos" not in s
        byid = {c["id"]: c for c in cl}
        for e in s["events"]:
            c = byid[e["clip"]]
            assert 0.1 - 1e-6 <= e["onset"] <= 9.5 + 1e-6
            assert e["onset"] + e["duration"] < M.DIARKEIA
            assert e["source_time"] * SR + e["duration"] * SR < c["n"]
            assert e["duration"] > 0
    assert M.plithos_gegonoton("ekpaideusi", 3) == len(M.prodiagrafi_migmatos("ekpaideusi", 3, cl)["events"])


def test_dokimi_cycle_reuse():
    cl = fake_clips(50)
    specs = M.prodiagrafes_dokimis("dokimi_atheato", cl, n_mix=100)
    tot = sum(len(s["events"]) for s in specs)
    assert tot == M.synolo_gegonoton("dokimi_atheato", 100)
    rep = M.epanalipseis(specs)
    assert max(rep.values()) - min(rep.values()) <= 1 and max(rep.values()) == -(-tot // 50)
    assert all("thoryvos" in s for s in specs)
    share = np.mean([s["thoryvos"]["on"] for s in specs])
    assert 0.3 < share < 0.7


def test_atheato_a4_max_reuse_3():
    """A4: N = largest with ceil(events/clips) <= 3; the spec is the first N mixes of the full one and
    no clip is used more than 3 times. Checked at a small pool and at the real pool size (875)."""
    p = "dokimi_atheato"
    for nc in (40, 875):
        n, sigma = M.n_migmaton_a4(p, nc)
        assert 0 < n < M.MIGMATA[p]
        assert sigma == M.synolo_gegonoton(p, n) and sigma <= 3 * nc
        assert sigma + M.plithos_gegonoton(p, n) > 3 * nc          # one more mix would break it
        cl = fake_clips(nc)
        specs = M.prodiagrafes_dokimis(p, cl, n)
        assert specs == M.prodiagrafes_dokimis(p, cl, min(n + 20, M.MIGMATA[p]))[:n]
        rep = M.epanalipseis(specs)
        assert max(rep.values()) <= M.EPANALIPSI_MAX == 3
        assert max(rep.values()) == -(-sigma // nc)
    assert M.n_migmaton_a4(p, 10**6) == (M.MIGMATA[p], M.synolo_gegonoton(p, M.MIGMATA[p]))


def write_wav(p, x):
    import soundfile as sf
    sf.write(str(p), x, SR, subtype="FLOAT")


def test_apodosi_onsets_exact():
    """Render with Scaper on synthetic clips: each event's energy starts at its onset sample."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        clips, paths = [], {}
        for i, (sil, f) in enumerate([(0.05, 300.0), (0.0, 1000.0), (0.2, 2500.0)]):
            x = np.concatenate([np.zeros(int(sil * SR)), tone(int(1.5 * SR), f)])
            p = d / f"src{i}.wav"
            write_wav(p, x)
            clips.append({"id": f"s{i}", "n": len(x), "trim": M.perikopi(x, SR)})
            paths[f"s{i}"] = p
        root = M.dentro_pigon(paths, d / "fg")
        spec = {"pool": "t", "k": 0, "events": []}
        for j, (c, t) in enumerate(zip(clips, [0.5, 3.25, 7.0])):
            spec["events"].append({"clip": c["id"], "source_time": c["trim"] / SR, "onset": t,
                                   "duration": (c["n"] - c["trim"] - 1) / SR, "snr": 0.0})
        y, ev = M.apodosi(spec, root)
        assert len(y) == int(10 * SR)
        assert [round(e["onset"], 6) for e in ev] == [0.5, 3.25, 7.0]
        for e, c in zip(ev, clips):
            i0 = int(round(e["onset"] * SR))
            silent_before = np.max(np.abs(y[i0 - 200:i0 - 1])) if e["onset"] > 0.5 else np.max(np.abs(y[:i0 - 1]))
            assert silent_before < 1e-9, silent_before
            # the trimmed clip may start up to 5 ms before the tone (window start), never later
            nz = i0 - 1 + int(np.argmax(np.abs(y[i0 - 1:]) > 1e-6))
            assert 0 <= nz - i0 + 1 <= int(0.005 * SR) + 2, (nz, i0)


def test_tautotikos_refuses_conversion():
    t = M._TautotikosMetasximatistis()
    t.convert(samplerate=SR, n_channels=1)
    x = np.zeros((10, 1))
    assert t.build_array(input_array=x, sample_rate_in=SR) is x
    for bad in [dict(input_array=x, sample_rate_in=48000), dict(input_array=np.zeros((10, 2)), sample_rate_in=SR)]:
        try:
            t.build_array(**bad)
        except ValueError:
            continue
        raise AssertionError("conversion accepted")


def test_kafe_thoryvos():
    b = M.kafe_thoryvos(SR, 1)
    assert abs(np.sqrt(np.mean(b * b)) - 1) < 1e-9
    x = tone(SR)
    y = M.me_thoryvo(x, {"on": True, "snr_db": 10.0, "seed": 1})
    snr = 20 * np.log10(np.sqrt(np.mean(x * x)) / np.sqrt(np.mean((y - x) ** 2)))
    assert abs(snr - 10) < 1e-6
    assert M.me_thoryvo(x, {"on": False, "snr_db": 10.0, "seed": 1}) is x


def test_splitzip_single_and_zip64():
    """The reader agrees with zipfile on a normal archive (stored + deflated, forced zip64)."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        zp = d / "a.zip"
        data = {"x/a.bin": np.random.default_rng(0).bytes(300000), "x/b.txt": b"hello" * 1000, "c": b""}
        with zipfile.ZipFile(zp, "w") as z:
            for i, (k, v) in enumerate(data.items()):
                z.writestr(zipfile.ZipInfo(k), v, compress_type=zipfile.ZIP_DEFLATED if i % 2 == 0 else zipfile.ZIP_STORED)
        with zipfile.ZipFile(d / "b.zip", "w", allowZip64=True) as z:
            with z.open("big.bin", "w", force_zip64=True) as f:
                f.write(data["x/a.bin"])
        for path, want in [(zp, data), (d / "b.zip", {"big.bin": data["x/a.bin"]})]:
            n, s = M.ekskagogi([path], d / ("out_" + path.stem))
            assert n == len(want) and s == 0
            for k, v in want.items():
                assert (d / ("out_" + path.stem) / k).read_bytes() == v
            assert M.ekskagogi([path], d / ("out_" + path.stem)) == (0, len(want))


def test_splitzip_two_parts():
    """Hand-made 2-disk split archive (offsets relative to their disk, disk number in the CD)."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        a, b = b"A" * 1000, np.random.default_rng(1).bytes(5000)
        def local(name, payload):
            import zlib
            crc = zlib.crc32(payload)
            h = struct.pack("<4sHHHHHIIIHH", b"PK\x03\x04", 20, 0, 0, 0, 0, crc, len(payload), len(payload), len(name), 0)
            return h + name + payload, crc
        la, ca = local(b"a.bin", a)
        lb, cb = local(b"b.bin", b)
        disk0 = b"PK\x07\x08" + la  # split signature, then member a at offset 4 of disk 0
        def cent(name, crc, n, disk, off):
            return struct.pack("<4sHHHHHHIIIHHHHHII", b"PK\x01\x02", 20, 20, 0, 0, 0, 0, crc, n, n, len(name), 0, 0, disk, 0, 0, off) + name
        cd = cent(b"a.bin", ca, len(a), 0, 4) + cent(b"b.bin", cb, len(b), 1, 0)
        disk1 = lb + cd
        eocd = struct.pack("<4sHHHHIIH", b"PK\x05\x06", 1, 1, 2, 2, len(cd), len(lb), 0)
        (d / "x.z01").write_bytes(disk0)
        (d / "x.zip").write_bytes(disk1 + eocd)
        z = M.SplitZip([d / "x.z01", d / "x.zip"])
        got = {e["name"]: b"".join(z.stream(e)) for e in z.entries}
        assert got == {"a.bin": a, "b.bin": b}


def test_epilogi_maestro():
    rows = [{"split": s, "audio_filename": f"{s}{i}.wav", "duration": str(600.0)}
            for s, n in [("train", 100), ("validation", 30), ("test", 50)] for i in range(n)]
    sel = M.epilogi_maestro(rows)
    for s, h in M.MAESTRO_STOXOI_H.items():
        tot = sum(float(r["duration"]) for r in sel[s]) / 3600
        assert h <= tot < h + 600 / 3600 + 1e-9 and all(r["split"] == s for r in sel[s])
    assert sel == M.epilogi_maestro(list(reversed(rows)))  # order-independent


def test_wav_header_and_rate_table():
    buf = io.BytesIO()
    import soundfile as sf
    sf.write(buf, np.zeros((22050, 2)), 22050, subtype="PCM_16", format="WAV")
    sr, ch, bits, data = M.wav_header(buf.getvalue()[:4096])
    assert (sr, ch, bits, data) == (22050, 2, 16, 22050 * 4)
    rows = M.pinakas_rythmon([("X", 44100, 1, 3600), ("X", 8000, 1, 1800), ("Y", 48000, 2, 60)])
    assert [(r["source"], r["sr"], r["below_44k1"], r["share_hours"]) for r in rows] == \
        [("X", 8000, True, 0.3333), ("X", 44100, False, 0.6667), ("Y", 48000, False, 1.0)]


def test_png_and_panel():
    with tempfile.TemporaryDirectory() as d:
        x = np.concatenate([np.zeros(int(0.2 * SR)), tone(SR)])
        img = M.pinakas_perikopis(x, SR, M.perikopi(x, SR))
        assert img.shape == (120, 400, 3) and (img[:, 120] == (220, 0, 0)).all()
        p = Path(d) / "a.png"
        M.png_grafi(p, img)
        b = p.read_bytes()
        assert b[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", b[16:24]) == (400, 120)


def test_perikopi_a2_clean_onset_kept():
    x = np.concatenate([np.zeros(int(0.2 * SR)), tone(SR)])
    t, info = M.perikopi_a2(x, SR)
    assert t == M.perikopi(x, SR) and info["apofasi"] == "v1" and info["anodos_ms"] <= 5
    t0, info0 = M.perikopi_a2(tone(SR), SR)
    assert t0 == 0 and info0["apofasi"] == "v1" and info0["k_ms"] == 0
    assert M.perikopi_a2(np.zeros(SR), SR) == (None, {"trim_v1": None, "k_ms": None, "anodos_ms": None,
                                                      "apofasi": "siopi"})


def test_perikopi_a2_start_inside_sound():
    # continuous sound 35 dB below the peak from the clip start (below the -30 dB threshold but above
    # threshold - 10 dB), then a louder part: the v1 rule trims to the louder part, A2 (1) gives 0
    rng = np.random.default_rng(1)
    quiet = tone(int(0.4 * SR), f=300.0, a=0.5 * 10 ** (-35 / 20))
    x = np.concatenate([quiet, tone(SR)])
    x = x + 1e-6 * rng.standard_normal(len(x))
    t, info = M.perikopi_a2(x, SR)
    assert info["trim_v1"] > int(0.39 * SR) and t == 0 and info["apofasi"] == "arxi_mesa"
    # a quiet part 45 dB down (threshold - 15 dB) after 100 ms of silence: not "inside sound"; the
    # rise from threshold - 20 dB starts at the silence -> 400 ms -> dropped (weak sound before the line)
    quiet2 = tone(int(0.4 * SR), f=300.0, a=0.5 * 10 ** (-45 / 20))
    x2 = np.concatenate([np.zeros(int(0.1 * SR)), quiet2, tone(SR)])
    t2, info2 = M.perikopi_a2(x2, SR)
    assert t2 is None and info2["apofasi"] == "ektos" and 395 <= info2["anodos_ms"] <= 405
    # 55 dB down (below threshold - 20 dB): the rise is the sharp step of the loud part -> kept
    quiet3 = tone(int(0.4 * SR), f=300.0, a=0.5 * 10 ** (-55 / 20))
    x3 = np.concatenate([np.zeros(int(0.1 * SR)), quiet3, tone(SR)])
    t3, info3 = M.perikopi_a2(x3, SR)
    assert info3["apofasi"] == "v1" and t3 == info3["trim_v1"] > int(0.49 * SR)


def test_perikopi_a2_slow_rise_dropped():
    # linear-in-dB fade-in from -80 dB to 0 dB over 400 ms after 100 ms of silence: the rise from
    # threshold - 20 dB to the threshold (-50 -> -30 dB re peak) takes 100 ms > 20 ms -> dropped
    n_f = int(0.4 * SR)
    env = 10 ** (np.linspace(-80, 0, n_f) / 20)
    x = np.concatenate([np.zeros(int(0.1 * SR)), tone(n_f) * env, tone(SR)])
    t, info = M.perikopi_a2(x, SR)
    assert t is None and info["apofasi"] == "ektos" and 90 <= info["anodos_ms"] <= 110
    assert info["trim_v1"] is not None
    # the same over 20 ms (-80 -> 0 dB): the -50 -> -30 dB part takes 5 ms -> kept
    n_f = int(0.02 * SR)
    env = 10 ** (np.linspace(-80, 0, n_f) / 20)
    x = np.concatenate([np.zeros(int(0.1 * SR)), tone(n_f) * env, tone(SR)])
    t, info = M.perikopi_a2(x, SR)
    assert info["apofasi"] == "v1" and t == info["trim_v1"] and info["anodos_ms"] <= M.ANODOS_MAX_MS


def test_perikopi_a2_rise_from_clip_start():
    # no window at or below threshold - 20 dB before k, not all above threshold - 10 dB: the rise is
    # counted from the clip start (k ms)
    a = 0.5
    seg = [tone(int(0.05 * SR), a=a * 10 ** (-45 / 20)), tone(int(0.05 * SR), a=a * 10 ** (-35 / 20)), tone(SR)]
    t, info = M.perikopi_a2(np.concatenate(seg), SR)
    assert info["anodos_ms"] == info["k_ms"] and info["k_ms"] > M.ANODOS_MAX_MS and t is None


def test_epilogi_perikopi50_a2():
    lst = [{"id": f"dev_{i:04d}", "n": 1, "trim": 0} for i in range(300)]
    first = [f"dev_{i:04d}" for i in range(0, 300, 6)]
    a = M.epilogi_perikopi50_a2(lst[::-1], first)
    b = M.epilogi_perikopi50_a2(lst, first)
    assert a == b and len({c["id"] for c in a}) == 50 and not ({c["id"] for c in a} & set(first))


def _isxys_pano(y, f_hi, fs=48000):
    Y = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    f = np.fft.rfftfreq(len(y), 1 / fs)
    return 10 * np.log10(Y[f > f_hi].sum() / Y.sum())


def test_pros_48k_band_limited_at_own_nyquist():
    """DCASE rates (6, 8, 22.05, 24 kHz) and 44.1 kHz: white noise at the source rate leaves nothing
    above the source Nyquist at 48 kHz (no images), length is n*48k/sr, and a tone at 0.9 Nyquist
    passes with unit gain."""
    rng = np.random.default_rng(0)
    for sr in (6000, 8000, 22050, 24000, 44100):
        n = sr * 2
        y = M.pros_48k(rng.standard_normal(n), sr)
        assert len(y) == n * 48000 // sr
        assert _isxys_pano(y, sr / 2) < -75, sr
        f0 = 0.9 * sr / 2
        yt = M.pros_48k(np.sin(2 * np.pi * f0 * np.arange(n) / sr), sr)
        mid = yt[len(yt) // 4: 3 * len(yt) // 4]
        assert abs(np.sqrt(2) * mid.std() - 1) < 1e-3, sr
        assert M.zoni_orio(sr) == sr / 2
    x = rng.standard_normal(4800)
    assert np.array_equal(M.pros_48k(x, 48000), x) and M.zoni_orio(96000) == 24000


def test_fortosi_48k_wav_6k_stereo():
    import soundfile as sf
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.wav"
        rng = np.random.default_rng(2)
        sf.write(p, 0.1 * rng.standard_normal((6000, 2)), 6000, subtype="PCM_16")
        y, info = M.fortosi_48k(p)
        assert info == {"sr": 6000, "channels": 2, "zoni_hz": 3000.0} and len(y) == 48000
        assert _isxys_pano(y, 3000) < -75


def test_rate_table_handling():
    rows = M.pinakas_rythmon([("D", 6000, 1, 10), ("D", 24000, 1, 10), ("F", 44100, 1, 10),
                              ("M", 48000, 2, 10)])
    h = {r["sr"]: (r["zoni_hz"], r["xeirismos"]) for r in rows}
    assert h[6000][0] == 3000 and h[6000][1].startswith("kept, upsampled") and "3000 Hz" in h[6000][1]
    assert h[24000][0] == 12000 and h[44100][1].startswith("upsampled") and h[48000] == (24000, "48 kHz as is")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(name, "ok")
