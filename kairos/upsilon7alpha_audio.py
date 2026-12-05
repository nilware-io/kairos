# SPDX-License-Identifier: MIT
"""Υ7Α audio: MPEG frame index and on-demand segment decoding.

Στεφ's decision (4/12/2026): the Υ7Α audio is never copied or expanded on
disk; MP3s are read and decoded on demand from /mnt/c/kairos. The files of
collection A are VBR without a Xing/LAME header, so decoders cannot seek in
them; this module builds a byte-offset index of every MPEG audio frame once,
and decodes any time range by feeding the decoder only the frames it needs.

Timeline convention (per file): sample n of the "decoder timeline" is sample n
of what the decoder emits when fed the audio frames from the first one (the
Xing/Info frame, if any, is excluded and not decoded). Frame k covers samples
[k*spf, (k+1)*spf). No gapless trimming is applied; where a LAME tag exists its
encoder delay/padding are recorded (`enc_delay`, `enc_padding`), else -1.

Seeking: Layer III frames borrow up to 511 bytes from earlier frames (bit
reservoir) and the synthesis needs the previous granule, so decoding starts
PREROLL frames early. Frames whose reservoir data is missing produce no output
in minimp3/dr_mp3, so the decoded block is aligned from its end, which is exact.
Measured 4/12/2026: segments equal the full-file decode bit for bit (test F3);
random 10 s segments decode at ≈ 390× real time on one core.

Index layout (directory, outside git): <name>.json (per-file metadata) and
<name>.offsets.npy (uint32 frame offsets, all files concatenated; `start` in
the JSON gives each file's slice). Built without a decoder (numpy only);
decoding needs `miniaudio` (MIT, bundles dr_libs), imported lazily.

Run:
  python upsilon7alpha_audio.py index  [--root /mnt/c/kairos] [--out DIR] [--workers 6]
  python upsilon7alpha_audio.py info   [--out DIR]
"""

import argparse
import hashlib
import json
import mmap
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/c/kairos")
INDEX_DIR = Path.home() / ".cache/kairos/upsilon7alpha/frame_index"
PREROLL = 8          # frames decoded early; 3 already gave bit-exact output on both collections (4/12)
FORMAT_VERSION = 1

# MPEG audio Layer III tables. version code: 3 = MPEG-1, 2 = MPEG-2, 0 = MPEG-2.5
BITRATE = {3: (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
           2: (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)}
BITRATE[0] = BITRATE[2]
SAMPLE_RATE = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}


def parse_header(b0, b1, b2, b3):
    """Return (version, sr, channels, spf, frame_len) for a Layer III header, else None."""
    if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
        return None
    ver, layer = (b1 >> 3) & 3, (b1 >> 1) & 3
    bi, si, pad = b2 >> 4, (b2 >> 2) & 3, (b2 >> 1) & 1
    if ver == 1 or layer != 1 or bi in (0, 15) or si == 3:
        return None
    sr = SAMPLE_RATE[ver][si]
    br = BITRATE[ver][bi] * 1000
    if ver == 3:
        spf, length = 1152, 144 * br // sr + pad
    else:
        spf, length = 576, 72 * br // sr + pad
    return ver, sr, (1 if (b3 >> 6) == 3 else 2), spf, length


def id3v2_size(d):
    if len(d) >= 10 and d[:3] == b"ID3":
        size = (d[6] & 127) << 21 | (d[7] & 127) << 14 | (d[8] & 127) << 7 | (d[9] & 127)
        return 10 + size + (10 if d[5] & 0x10 else 0)   # footer flag
    return 0


def xing_info(d, off, hdr):
    """If the frame at `off` is a Xing/Info frame, return (enc_delay, enc_padding) (-1 if no LAME tag)."""
    ver, _, ch, _, length = hdr
    side = (32 if ch == 2 else 17) if ver == 3 else (17 if ch == 2 else 9)
    crc = 0 if d[off + 1] & 1 else 2
    x = off + 4 + crc + side
    if d[x:x + 4] not in (b"Xing", b"Info"):
        return None
    flags = int.from_bytes(d[x + 4:x + 8], "big")
    p = x + 8 + 4 * bool(flags & 1) + 4 * bool(flags & 2) + 100 * bool(flags & 4) + 4 * bool(flags & 8)
    if p + 24 <= off + length and d[p:p + 4] == b"LAME":
        v = int.from_bytes(d[p + 21:p + 24], "big")
        return v >> 12, v & 0xFFF
    return -1, -1


def scan_frames(d):
    """Scan an MP3 byte buffer. Returns dict with uint32 `offsets` of audio frames and stream info.

    A frame is accepted when its header is valid, has the stream's version /
    sample rate / channels, and either starts exactly where the previous accepted
    frame ended, or (when (re)synchronising) is followed at the predicted position
    by another such header, the end of the data or a trailing tag; this rejects
    false syncs in tags and junk.
    """
    n = len(d)
    i = id3v2_size(d)
    offs, info, ref, expected = [], None, None, -1
    enc = (-1, -1)
    trail = (b"TAG", b"APETAGEX", b"LYRICS200", b"LYRICSBEGIN")

    def consistent(h, j):
        if j == n or any(d[j:j + len(t)] == t for t in trail):
            return True
        if j + 4 > n:
            return False
        h2 = parse_header(d[j], d[j + 1], d[j + 2], d[j + 3])
        return h2 is not None and h2[:4] == h[:4]

    while i + 4 <= n:
        h = parse_header(d[i], d[i + 1], d[i + 2], d[i + 3])
        locked = bool(offs) and i == expected       # right where the previous frame ended
        if h is None or (ref is not None and h[:4] != ref[:4]) or i + h[4] > n or not (locked or consistent(h, i + h[4])):
            if any(d[i:i + len(t)] == t for t in trail) and offs:
                break
            i += 1
            continue
        if ref is None:
            ref = h
            xi = xing_info(d, i, h)
            if xi is not None:
                info, enc = i, xi
                i += h[4]
                continue
        offs.append(i)
        i += h[4]
        expected = i
    if ref is None:
        raise ValueError("no MPEG Layer III frames found")
    return {"offsets": np.asarray(offs, dtype=np.uint32), "version": ref[0], "sr": ref[1],
            "channels": ref[2], "spf": ref[3], "info_frame": info is not None,
            "enc_delay": enc[0], "enc_padding": enc[1]}


def index_file(path):
    """Scan one file (memory-mapped) and hash it. Returns (meta, offsets)."""
    st = os.stat(path)
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as d:
        r = scan_frames(d)
        h = hashlib.sha256()
        for k in range(0, len(d), 1 << 24):
            h.update(d[k:k + (1 << 24)])
        last = int(r["offsets"][-1])
        hl = parse_header(d[last], d[last + 1], d[last + 2], d[last + 3])
        end = min(len(d), last + hl[4])
    offs = r.pop("offsets")
    r.update(bytes=st.st_size, mtime_ns=st.st_mtime_ns, sha256=h.hexdigest(), n_frames=len(offs),
             n_samples=len(offs) * r["spf"], seconds=len(offs) * r["spf"] / r["sr"], audio_end=end)
    return r, offs


def _job(args):
    root, rel = args
    meta, offs = index_file(root / rel)
    return rel, meta, offs


def build_index(root=ROOT, out=INDEX_DIR, workers=6):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for coll in sorted(p.name for p in root.iterdir() if p.is_dir()):
        rels = sorted(str(p.relative_to(root)) for p in (root / coll).rglob("*")
                      if p.is_file() and p.suffix.lower() == ".mp3")
        files, chunks, start = [], [], 0
        with ProcessPoolExecutor(workers) as ex:
            for rel, meta, offs in ex.map(_job, [(root, r) for r in rels], chunksize=2):
                meta.update(path=rel, start=start)
                files.append(meta)
                chunks.append(offs)
                start += len(offs)
        offsets = np.concatenate(chunks) if chunks else np.zeros(0, np.uint32)
        np.save(out / f"{coll}.offsets.npy", offsets)
        doc = {"format": FORMAT_VERSION, "root": str(root), "collection": coll, "preroll": PREROLL,
               "n_files": len(files), "n_frames": int(len(offsets)),
               "hours": sum(f["seconds"] for f in files) / 3600, "files": files}
        (out / f"{coll}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=0))
        print(f"{coll}: {len(files)} files, {len(offsets)} frames, {doc['hours']:.2f} h, "
              f"info frames {sum(f['info_frame'] for f in files)}, "
              f"sample rates {sorted({f['sr'] for f in files})}")


class Collection:
    """A loaded index for one collection. `segment(i, start, n)` decodes samples [start, start+n)."""

    def __init__(self, name, out=INDEX_DIR, check=True):
        out = Path(out)
        self.doc = json.loads((out / f"{name}.json").read_text())
        self.root = Path(self.doc["root"])
        self.files = self.doc["files"]
        self.offsets = np.load(out / f"{name}.offsets.npy", mmap_mode="r")
        if check:
            bad = [f["path"] for f in self.files if self._stale(f)]
            if bad:
                raise RuntimeError(f"{len(bad)} files changed since indexing, e.g. {bad[0]}: rebuild the index")

    def _stale(self, f):
        try:
            st = os.stat(self.root / f["path"])
        except FileNotFoundError:
            return True
        return st.st_size != f["bytes"] or st.st_mtime_ns != f["mtime_ns"]

    def frame_offsets(self, i):
        f = self.files[i]
        return self.offsets[f["start"]:f["start"] + f["n_frames"]]

    def segment(self, i, start, n, preroll=PREROLL):
        """Decode samples [start, start+n) of file i on its native rate. Returns float32 (n, channels)."""
        import miniaudio  # lazy: index building does not need a decoder
        f = self.files[i]
        spf, total = f["spf"], f["n_samples"]
        if start < 0 or n < 0 or start + n > total:
            raise ValueError(f"range [{start}, {start + n}) outside [0, {total})")
        if n == 0:
            return np.zeros((0, f["channels"]), np.float32)
        offs = self.frame_offsets(i)
        k0, k1 = start // spf, -(-(start + n) // spf)
        b1 = int(offs[k1]) if k1 < len(offs) else f["audio_end"]
        want = (k1 - k0) * spf
        # Low-bitrate files: the bit reservoir can reach back further than `preroll` frames, and
        # the decoder then drops more leading frames than we fed it. Retry with a longer preroll
        # ONLY on failure, so every segment that decoded before decodes bit-identically now.
        for pr_ in (preroll, 4 * preroll, 16 * preroll):
            b0 = int(offs[max(0, k0 - pr_)])
            with open(self.root / f["path"], "rb") as fh:
                fh.seek(b0)
                data = fh.read(b1 - b0)
            dec = miniaudio.decode(data, output_format=miniaudio.SampleFormat.FLOAT32,
                                   nchannels=f["channels"], sample_rate=f["sr"])
            x = np.frombuffer(dec.samples, dtype=np.float32).reshape(-1, f["channels"])
            if len(x) >= want or k0 - pr_ <= 0:
                break
        if len(x) < want:
            raise RuntimeError(f"decoder returned {len(x)} samples for {k1 - k0} frames (+{pr_} preroll)")
        x = x[len(x) - want:]                    # end-aligned: frames k0..k1-1
        a = start - k0 * spf
        return np.ascontiguousarray(x[a:a + n])

    def seconds(self, i, t0, dur):
        """Decode [t0, t0+dur) seconds of file i (native rate)."""
        sr = self.files[i]["sr"]
        a = int(round(t0 * sr))
        return self.segment(i, a, int(round(dur * sr)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["index", "info"])
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--out", default=str(INDEX_DIR))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(argv)
    if a.cmd == "index":
        build_index(a.root, a.out, a.workers)
    else:
        for js in sorted(Path(a.out).glob("*.json")):
            d = json.loads(js.read_text())
            print(js.stem, d["n_files"], "files", d["n_frames"], "frames", round(d["hours"], 2), "h")


if __name__ == "__main__":
    sys.exit(main())
