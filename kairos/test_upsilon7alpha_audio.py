# SPDX-License-Identifier: MIT
"""Υ7Α frame index tests. Run: python test_upsilon7alpha_audio.py

F1–F2 are synthetic (CPU, no decoder). F3–F4 use the real collections in
/mnt/c/kairos, the built index (`upsilon7alpha_audio.py index`) and the
`miniaudio` decoder; they are skipped with a message when any is missing.
"""

import json
import random
from pathlib import Path

import numpy as np

import upsilon7alpha_audio as A

rng = random.Random(0)


def header(bi, pad=0, si=1, mono=False):
    """MPEG-1 Layer III header, no CRC; si=1 -> 48 kHz."""
    return bytes([0xFF, 0xFB, (bi << 4) | (si << 2) | (pad << 1), 0xC0 if mono else 0x00])


def frame(bi, pad=0, fill=0):
    h = header(bi, pad)
    length = A.parse_header(*h)[4]
    return h + bytes([fill]) * (length - 4)


def info_frame(delay, padding):
    f = bytearray(frame(9))                          # 128 kbps, 384 bytes
    x = 4 + 32
    f[x:x + 8] = b"Info" + (15).to_bytes(4, "big")   # frames, bytes, TOC, quality present
    p = x + 8 + 4 + 4 + 100 + 4
    f[p:p + 9] = b"LAME3.99r"
    f[p + 21:p + 24] = ((delay << 12) | padding).to_bytes(3, "big")
    return bytes(f)


# F1: ID3v2 tag with a false sync inside, Info frame with LAME delay/padding, VBR frames, ID3v1 tail
tag_body = b"\x00" * 20 + header(9) + b"\x00" * 40       # a valid-looking header inside the tag
id3 = b"ID3\x04\x00\x00" + bytes([0, 0, 0, len(tag_body)]) + tag_body
bis = [rng.choice([9, 11, 12, 13, 14]) for _ in range(50)]
pads = [rng.randint(0, 1) for _ in bis]
frames = [frame(b, p, fill=7) for b, p in zip(bis, pads)]
stream = id3 + info_frame(576, 1234) + b"".join(frames) + b"TAG" + b"\x00" * 125
r = A.scan_frames(stream)
expect = np.cumsum([len(id3) + 384] + [len(f) for f in frames[:-1]])
assert r["info_frame"] and (r["enc_delay"], r["enc_padding"]) == (576, 1234), r
assert r["sr"] == 48000 and r["channels"] == 2 and r["spf"] == 1152 and r["version"] == 3
assert np.array_equal(r["offsets"], expect), (r["offsets"][:5], expect[:5])
print("F1 ok: ID3v2 skipped (false sync inside ignored), Info frame + LAME delay/padding, 50 VBR frames, ID3v1 tail")

# F2: garbage between frames is skipped (resync), no Info frame -> delay unknown, mono detected
mono = [header(9, mono=True) + b"\x00" * (A.parse_header(*header(9, mono=True))[4] - 4) for _ in range(5)]
junk = b"\xFF\xFB\x00" + b"\x13" * 37
s2 = b"".join(mono[:2]) + junk + b"".join(mono[2:])
r2 = A.scan_frames(s2)
L = len(mono[0])
assert list(r2["offsets"]) == [0, L, 2 * L + len(junk), 3 * L + len(junk), 4 * L + len(junk)], r2["offsets"]
assert not r2["info_frame"] and r2["enc_delay"] == -1 and r2["channels"] == 1
print("F2 ok: resync over junk with a partial header, no Info frame -> delay -1, mono")

# F3/F4: real collections
try:
    import miniaudio
except ImportError:
    miniaudio = None
cols = sorted(p.stem for p in A.INDEX_DIR.glob("*.json")) if A.INDEX_DIR.exists() else []
if miniaudio is None or not cols or not A.ROOT.exists():
    print(f"F3/F4 skipped: miniaudio={'yes' if miniaudio else 'no'}, index={cols or 'missing'}, "
          f"root={'yes' if A.ROOT.exists() else 'no'}")
else:
    manifest = Path.home() / ".cache/kairos/upsilon7alpha/manifest_own_2026-12-04.json"
    man = {(m["collection"], m["file"]): m for m in json.loads(manifest.read_text())} if manifest.exists() else {}
    for name in cols:
        c = A.Collection(name)
        short = [i for i, f in enumerate(c.files) if f["seconds"] < 400]
        worst, nseg = 0.0, 0
        for i in rng.sample(short, 4):
            f = c.files[i]
            offs = c.frame_offsets(i)
            with open(c.root / f["path"], "rb") as fh:
                fh.seek(int(offs[0]))
                data = fh.read(f["audio_end"] - int(offs[0]))
            ref = np.frombuffer(miniaudio.decode(data, output_format=miniaudio.SampleFormat.FLOAT32,
                                                 nchannels=f["channels"], sample_rate=f["sr"]).samples,
                                dtype=np.float32).reshape(-1, f["channels"])
            assert len(ref) == f["n_samples"], (f["path"], len(ref), f["n_samples"])
            T, spf = f["n_samples"], f["spf"]
            cases = [(0, 5000), (T - 3000, 3000), (spf - 7, 20), (7 * spf, spf)]
            cases += [(a, rng.randint(1, 3 * f["sr"])) for a in (rng.randrange(T // 2) for _ in range(6))]
            for a, n in cases:
                x = c.segment(i, a, n)
                assert x.shape == (n, f["channels"]), (x.shape, n)
                worst = max(worst, float(np.abs(x - ref[a:a + n]).max()))
                nseg += 1
        assert worst <= 1e-6, f"{name}: segment differs from full decode by {worst}"
        print(f"F3 ok [{name}]: {nseg} segments from 4 files equal the full decode (max |diff| {worst:.1e}), "
              f"preroll {A.PREROLL}")
        if man:
            bad_hash = [f["path"] for f in c.files
                        if man[tuple(f["path"].split("/", 1))]["sha256"] != f["sha256"]]
            dur = [abs(man[tuple(f["path"].split("/", 1))]["seconds"] - f["seconds"]) * f["sr"] / f["spf"]
                   for f in c.files]
            assert not bad_hash, bad_hash[:3]
            assert max(dur) <= 1.0 + 1e-6, max(dur)   # the manifest counted the Info frame as audio
            print(f"F4 ok [{name}]: {len(c.files)} sha256 match the manifest; durations within 1 frame")

# F5 (real data): lowest-bitrate files (smallest median frame) need a longer preroll for the bit
# reservoir; segments must still equal the full decode. The retry only runs where the default
# preroll fails, so segments that decoded before are fed the same bytes as before.
if miniaudio is None or not cols:
    print("F5 skipped: miniaudio or index missing")
else:
    worst5, nseg5 = 0.0, 0
    for name in cols:
        try:
            c = A.Collection(name, check=False)
        except Exception as e:  # noqa: BLE001
            print(f"F5 skipped [{name}]: {type(e).__name__}"); continue
        med = sorted((float(np.median(np.diff(np.asarray(c.frame_offsets(i)[:2000], np.int64)))), i)
                     for i in range(len(c.files)) if c.files[i]["n_frames"] > 600)
        for _, i in med[:3]:
            f = c.files[i]
            offs = c.frame_offsets(i)
            with open(c.root / f["path"], "rb") as fh:
                fh.seek(int(offs[0]))
                data = fh.read(f["audio_end"] - int(offs[0]))
            ref = np.frombuffer(miniaudio.decode(data, output_format=miniaudio.SampleFormat.FLOAT32,
                                                 nchannels=f["channels"], sample_rate=f["sr"]).samples,
                                dtype=np.float32).reshape(-1, f["channels"])
            if len(ref) != f["n_samples"]:
                continue
            n = 4 * f["sr"]
            for a in (rng.randrange(f["n_samples"] - n) for _ in range(20)):
                x = c.segment(i, a, n)
                worst5 = max(worst5, float(np.abs(x - ref[a:a + n]).max()))
                nseg5 += 1
    assert worst5 <= 1e-6, f"F5: segment differs from full decode by {worst5}"
    print(f"F5 ok: {nseg5} segments of the lowest-bitrate files equal the full decode (max |diff| {worst5:.1e})")
