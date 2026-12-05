# SPDX-License-Identifier: MIT
"""Υ7Α: storage of the cochlea-Γ bins (αποθήκη του Γ) for the phases without womb.

Why: the Γ storage rule of v3 §2.11 triggered at the speed gate (Γ = 60% of the SNN-Γ step,
rule 30%; stadio1.md §5). Στεφ (5/12/2026 ~21:45 EET): C: may be used as long as >= 20 GB stay
free. Gains decided 5/12 ~21:55 (Γ +2.0 dB). Pre-registration: prereg.md of Stage 1, amendment
Δ7 (written before any measurement).

What is stored. Without womb, the Γ bins of a clip are a pure function of the clip: the loader's
augmentation is frozen per clip id (`upsilon7alpha_epafxiseis`), Γ is reset for every batch and
its lanes are independent streams. So one copy per clip of the plan is enough; the store is
indexed by (domain, clip row of `Programma.clips[domain]`), and the reader reaches it from
(step, lane) through the very plan the trainer uses (`Programma.pedio_of / k_of / _perm_of`): a
pure function of (step, lane), so resuming at any step stays exact. One epoch of the plan is
written, whatever the number of steps (pretraining 124.1 h of clips ~ 56 GB).

Format, per domain, in ROOT/<domain>-<plan hash 16>-g<gain>dB/:
- shard_<k>.npy: float16 (n, 1000, 84, 3), expected spikes per 4 ms bin, rows
  [k * shard_clips, ...) of the domain's clip table, warm-up bins dropped (as `gamma_bins`);
- manifest.json: format, domain, plan hash (clip table, source names, seeds and tiling constants),
  gain (dB), the full ParametroiGamma, Γ block and graph flag, writer batch, sha256 and byte size
  of every shard, code hashes (informational), complete flag and stop reason.

Tolerance (prereg Δ7). The reader returns float32(float16(b_w)), where b_w is the writer's
float32 Γ output. All bin values lie in [1, 400] spikes (spontaneous floor 250 x 1 sp/s x 4 ms,
saturation 500 x 200 sp/s x 4 ms), the fp16 normal range, so round-to-nearest gives
|fp16(b) - b| <= 2^-11 |b|. b_w and the streaming value b_s may differ in float32 round-off
because the writer batches other clips together (different cuFFT/einsum batches); that part is
bounded by 1e-5 relative. TOL_REL = 2^-11 + 1e-5 ~ 5.0e-4, per element, relative to b_s; tested.

Safety:
- the writer refuses to run unless the gain is passed explicitly and equals both the decided
  value in `kerdi_apofasismena.json` (null = undecided) and `upsilon7alpha_fortotis.KERDOS_G_DB`
  (the gain the streaming Γ uses), so no bins with an undecided or different gain exist;
- disk: the Linux disk is a vhdx on C:, so every byte written may grow C:. Before writing, the
  whole remaining size must fit with C: (/mnt/c) and the target filesystem staying >= 25 GB free
  (Στεφ's 20 GB floor + 5 GB margin); before every step of writing, the rest of the current shard
  must fit. Otherwise the writer stops cleanly: the partial shard is deleted, the manifest says
  complete = false with the reason, and a later call resumes at the first missing shard;
- shards are written to .tmp, fsync'ed, then renamed; the manifest is replaced atomically.

Privacy: only bins (aggregate spike expectations) in ~/.cache, outside git; no names, no audio.

CLI (under `heavy`; write needs the go from Στεφ / the coordinator):
  python upsilon7alpha_gamma_apothiki.py grafi --phase proaskisi --gain-db 2.0
  python upsilon7alpha_gamma_apothiki.py elegxos --phase proaskisi            (sha256 of every shard)
  python upsilon7alpha_gamma_apothiki.py megethos                             (size estimate only)
  python upsilon7alpha_gamma_apothiki.py metrisi --scratch DIR --out F.json   (synthetic, <= 50 MB)
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import io
import json
import math
import os
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

import upsilon7alpha_fortotis as F

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / ".cache/kairos/upsilon7alpha/gamma_bins"
CONFIG = HERE / "runs/2026-12-05/upsilon7alpha_stadio1/kerdi_apofasismena.json"
C_DRIVE = "/mnt/c"
FLOOR_C_GB = 20.0                    # Στεφ, 5/12/2026 ~21:45 EET
MIN_FREE_GB = 25.0                   # floor + 5 GB margin (also for the target filesystem)
FORMAT = 1
SHARD_CLIPS = 1024                   # ~516 MB per shard; a multiple of the batch
N_CH, N_CLS = 84, 3
CLIP_SHAPE = (F.BINS_CLIP, N_CH, N_CLS)
CLIP_BYTES = int(np.prod(CLIP_SHAPE)) * 2
TOL_REL = 2.0 ** -11 + 1e-5
GB = 1e9


class ArnisiEggrafis(RuntimeError):
    """The writer refuses (gain not decided / not matching, disk, inconsistent store)."""


# ---------------------------------------------------------------- identity of a store

def plan_hash(pr: F.Programma, d: str) -> str:
    """Hash of everything that fixes the clips of domain d (not of B: the store is per clip)."""
    h = hashlib.sha256()
    meta = {"format": FORMAT, "seed_plan": F.SEED_PLAN, "domain": d, "FS": F.FS, "BIN": F.BIN,
            "L_S": F.L_S, "N_WARM": F.N_WARM, "BINS_CLIP": F.BINS_CLIP,
            "sources": [p.onoma for p in pr.piges[d]]}
    h.update(json.dumps(meta, sort_keys=True).encode())
    h.update(np.ascontiguousarray(pr.clips[d], np.int64).tobytes())
    return h.hexdigest()


def gamma_params(gain_db: float) -> dict:
    p = dataclasses.asdict(F.parametroi_gamma(gain_db))
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}


def katalogos(root: Path, pr: F.Programma, d: str, gain_db: float) -> Path:
    return Path(root) / f"{d}-{plan_hash(pr, d)[:16]}-g{gain_db:+.2f}dB"


def _file_sha(p: Path) -> str:
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return "missing"


def code_hashes() -> dict:
    return {n: _file_sha(HERE / n) for n in ("upsilon7alpha_koxleias_gamma.py", "upsilon7alpha_epafxiseis.py",
                                            "upsilon7alpha_migmata.py", "upsilon7alpha_fortotis.py")}


def kerdos_apofasismeno(gain_db: Optional[float], config: Path = CONFIG) -> float:
    """The gain the writer may use: passed explicitly, decided in `config`, equal to the streaming gain."""
    if gain_db is None:
        raise ArnisiEggrafis("the Γ gain must be passed explicitly (--gain-db)")
    dec = json.loads(Path(config).read_text()).get("G", {}).get("kerdos_db")
    if dec is None:
        raise ArnisiEggrafis(f"Γ gain undecided in {config}: nothing is written")
    if abs(float(gain_db) - float(dec)) > 1e-9:
        raise ArnisiEggrafis(f"gain {gain_db} dB != decided {dec} dB ({config})")
    if abs(F.KERDOS_G_DB - float(dec)) > 1e-9:
        raise ArnisiEggrafis(f"decided gain {dec} dB != streaming gain KERDOS_G_DB = {F.KERDOS_G_DB} dB")
    return float(dec)


# ---------------------------------------------------------------- disk guard

class FylakasDiskou:
    """Free space on C: (the vhdx host) and on the target filesystem must stay >= min_free_gb.
    free_fn(path) -> free bytes (injectable for tests)."""

    def __init__(self, target: Path, paths: tuple = (C_DRIVE,), min_free_gb: float = MIN_FREE_GB,
                 free_fn: Optional[Callable[[str], int]] = None):
        if min_free_gb < FLOOR_C_GB:
            raise ArnisiEggrafis(f"min free {min_free_gb} GB below Στεφ's floor of {FLOOR_C_GB} GB")
        self.min_free = min_free_gb * GB
        self.free_fn = free_fn or (lambda p: shutil.disk_usage(p).free)
        if free_fn is None:
            for p in paths:
                if not os.path.ismount(p):
                    raise ArnisiEggrafis(f"{p} is not mounted: cannot check the space of C:")
        t = Path(target)
        while not t.exists():
            t = t.parent
        self.paths = tuple(paths) + (str(t),)

    def free(self) -> dict:
        return {p: int(self.free_fn(p)) for p in self.paths}

    def fits(self, need_bytes: int) -> tuple:
        fr = self.free()
        return all(v - need_bytes >= self.min_free for v in fr.values()), fr


# ---------------------------------------------------------------- writer

class _SeiraGrafis:
    """Writing plan for ProfortosiIxou: step t, lane l -> clip row t * B + l of domain d, in table
    order (rows past the end repeat the last row and are discarded). Same clip ids as Programma."""

    def __init__(self, pr: F.Programma, d: str, B: int):
        self.pr, self.d, self.B, self.piges = pr, d, B, pr.piges
        self.N = len(pr.clips[d])

    def apospasma(self, step: int, lane: int) -> F.Apospasma:
        r = min(step * self.B + lane, self.N - 1)
        j, i, s0 = self.pr.clips[self.d][r]
        cid = f"{self.piges[self.d][j].onoma}:{int(i)}:{int(s0)}"
        return F.Apospasma(self.d, int(j), int(i), int(s0), cid, step, lane)


def _npy_header(n: int) -> bytes:
    b = io.BytesIO()
    np.lib.format.write_array_header_1_0(b, {"descr": np.lib.format.dtype_to_descr(np.dtype("<f2")),
                                             "fortran_order": False, "shape": (n,) + CLIP_SHAPE})
    return b.getvalue()


def _write_json_atomic(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w") as fh:
        fh.write(json.dumps(obj, indent=1, ensure_ascii=False))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


def _shard_rows(N: int, sc: int) -> list:
    return [(a, min(N, a + sc)) for a in range(0, N, sc)]


def grafi(pr: F.Programma, gain_db: Optional[float], *, root: Path = ROOT, config: Path = CONFIG,
          device="cuda", B: int = 32, block: int = 2400, graph: bool = True, workers: int = 16,
          shard_clips: int = SHARD_CLIPS, fylakas: Optional[FylakasDiskou] = None, inline: bool = False,
          domains: Optional[list] = None, max_shards: Optional[int] = None, log=print) -> dict:
    """Write (or resume) the Γ store of plan `pr` (no womb). Returns a status per domain."""
    import upsilon7alpha_koxleias_gamma as G
    gain = kerdos_apofasismeno(gain_db, config)
    if shard_clips % B:
        raise ValueError("shard_clips must be a multiple of B")
    root = Path(root)
    fyl = fylakas or FylakasDiskou(root)
    device = torch.device(device)
    out = {}
    kg = None
    for d in (domains or list(pr.pedia)):
        N = len(pr.clips[d])
        dirp = katalogos(root, pr, d, gain)
        dirp.mkdir(parents=True, exist_ok=True)
        mf = dirp / "manifest.json"
        ph = plan_hash(pr, d)
        man = {"format": FORMAT, "domain": d, "plan_hash": ph, "n_clips": N, "hours": N * F.L_S / 3600,
               "clip_shape": list(CLIP_SHAPE), "dtype": "float16", "shard_clips": shard_clips,
               "gain_db": gain, "gamma_params": gamma_params(gain), "block": block, "graph": bool(graph),
               "B_write": B, "womb": None, "tolerance_rel": TOL_REL, "code_sha256": code_hashes(),
               "torch": torch.__version__, "numpy": np.__version__, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "shards": {}, "complete": False, "stop_reason": None}
        if mf.exists():
            old = json.loads(mf.read_text())
            for k in ("format", "plan_hash", "n_clips", "shard_clips", "gain_db", "gamma_params", "block", "graph"):
                if old.get(k) != man[k]:
                    raise ArnisiEggrafis(f"{dirp}: existing store has another {k}; delete it or use another root")
            man["shards"], man["created"] = old["shards"], old["created"]
        for t in dirp.glob("*.tmp"):
            t.unlink()
        rows = _shard_rows(N, shard_clips)
        todo = []
        for k, (a, b) in enumerate(rows):
            e = man["shards"].get(f"{k:05d}")
            f = dirp / f"shard_{k:05d}.npy"
            if e and f.exists() and f.stat().st_size == e["bytes"]:
                continue
            man["shards"].pop(f"{k:05d}", None)
            todo.append(k)
        if max_shards is not None:
            todo = todo[:max_shards]
        need = sum((rows[k][1] - rows[k][0]) * CLIP_BYTES + 128 for k in todo)
        ok, fr = fyl.fits(need)
        man["free_bytes_at_start"] = fr
        if not ok:
            man["stop_reason"] = f"not started: {need / GB:.1f} GB would leave < {fyl.min_free / GB:.0f} GB free ({fr})"
            _write_json_atomic(mf, man)
            out[d] = {"complete": False, "stop_reason": man["stop_reason"], "dir": str(dirp)}
            log(json.dumps(out[d], ensure_ascii=False))
            continue
        if todo and kg is None:
            kg = G.KoxleiasGamma(n_streams=B, block=block, device=device, mitra=False,
                                 graph=graph and device.type == "cuda", params=F.parametroi_gamma(gain))
        seira = _SeiraGrafis(pr, d, B)
        stopped = None
        t0 = time.perf_counter()
        # contiguous runs of missing shards share one loader
        runs, cur = [], []
        for k in todo:
            if cur and k != cur[-1] + 1:
                runs.append(cur)
                cur = []
            cur.append(k)
        if cur:
            runs.append(cur)
        for run in runs:
            if stopped:
                break
            s_first = rows[run[0]][0] // B
            s_last = -(-rows[run[-1]][1] // B)
            fg = F.FortotisGamma(seira, workers, 12, s_first, s_last - s_first, inline=inline)
            try:
                for k in run:
                    a, b = rows[k]
                    n = b - a
                    f = dirp / f"shard_{k:05d}.npy"
                    tmp = f.with_suffix(".npy.tmp")
                    hdr = _npy_header(n)
                    hs = hashlib.sha256(hdr)
                    with open(tmp, "wb") as fh:
                        fh.write(hdr)
                        r = 0
                        while r < n:
                            ok, fr = fyl.fits((n - r) * CLIP_BYTES)
                            if not ok:
                                stopped = f"stopped in shard {k} at row {r}: free {fr} would go below " \
                                          f"{fyl.min_free / GB:.0f} GB"
                                break
                            pk = fg.get()
                            if pk.step * B != a + r:
                                raise RuntimeError(f"writer out of order: step {pk.step}, row {a + r}")
                            bins = F.gamma_bins(kg, pk, None)
                            h = bins.to(torch.float16).cpu().numpy()
                            cnt = min(B, n - r)
                            buf = np.ascontiguousarray(h[:cnt]).tobytes()
                            fh.write(buf)
                            hs.update(buf)
                            r += cnt
                        fh.flush()
                        os.fsync(fh.fileno())
                    if stopped:
                        tmp.unlink()
                        break
                    os.replace(tmp, f)
                    man["shards"][f"{k:05d}"] = {"file": f.name, "rows": [a, b], "bytes": f.stat().st_size,
                                                 "sha256": hs.hexdigest()}
                    _write_json_atomic(mf, man)
                    log(f"{d}: shard {k + 1}/{len(rows)} ({b}/{N} clips, {time.perf_counter() - t0:.0f} s)")
            finally:
                fg.close()
        man["complete"] = len(man["shards"]) == len(rows)
        man["stop_reason"] = stopped
        man["free_bytes_at_end"] = fyl.free()
        man["write_s_this_call"] = time.perf_counter() - t0
        _write_json_atomic(mf, man)
        out[d] = {"complete": man["complete"], "stop_reason": stopped, "dir": str(dirp),
                  "shards": len(man["shards"]), "of": len(rows),
                  "bytes": sum(e["bytes"] for e in man["shards"].values())}
        log(json.dumps(out[d], ensure_ascii=False))
        if stopped:
            break
    return out


# ---------------------------------------------------------------- reader

def _open_store(pr: F.Programma, d: str, root: Path, gain_db: float, verify: bool) -> tuple:
    dirp = katalogos(root, pr, d, gain_db)
    mf = dirp / "manifest.json"
    if not mf.exists():
        raise ArnisiEggrafis(f"no Γ store for domain {d} at {dirp}")
    man = json.loads(mf.read_text())
    want = {"format": FORMAT, "plan_hash": plan_hash(pr, d), "n_clips": len(pr.clips[d]), "dtype": "float16",
            "clip_shape": list(CLIP_SHAPE), "gamma_params": gamma_params(gain_db)}
    for k, v in want.items():
        if man.get(k) != v:
            raise ArnisiEggrafis(f"{dirp}: {k} differs from the run ({man.get(k)} != {v})")
    if abs(man["gain_db"] - gain_db) > 1e-9:
        raise ArnisiEggrafis(f"{dirp}: gain {man['gain_db']} dB != run gain {gain_db} dB")
    if not man.get("complete"):
        raise ArnisiEggrafis(f"{dirp}: store incomplete ({man.get('stop_reason')})")
    starts, fds, offs = [], [], []
    for k, (a, b) in enumerate(_shard_rows(man["n_clips"], man["shard_clips"])):
        e = man["shards"][f"{k:05d}"]
        p = dirp / e["file"]
        if p.stat().st_size != e["bytes"]:
            raise ArnisiEggrafis(f"{p}: size {p.stat().st_size} != manifest {e['bytes']}")
        if verify and _file_sha(p) != e["sha256"]:
            raise ArnisiEggrafis(f"{p}: sha256 differs from the manifest")
        with open(p, "rb") as fh:
            np.lib.format.read_magic(fh)
            shape, _, dt = np.lib.format.read_array_header_1_0(fh)
            off = fh.tell()
        if tuple(shape) != (b - a,) + CLIP_SHAPE or dt != np.dtype("<f2"):
            raise ArnisiEggrafis(f"{p}: header {shape} {dt}")
        starts.append(a)
        fds.append(os.open(p, os.O_RDONLY))
        offs.append(off)
    return man, np.asarray(starts), fds, offs


class AnagnostisGamma:
    """Stored Γ bins in place of the streaming Γ: get() -> (bins float32 (B, 1000, 84, 3) on device,
    Paketo(step, audio=None, stoxoi, pedia, epafxiseis=None)), in step order from start_step, like
    `Roi.get`. A background thread reads `ahead` steps in advance into pinned buffers (pread, no
    page-cache copies through numpy). Targets (supervised plans) are recomputed from the sources'
    annotations exactly as the loader does (`stoxoi_plegmatos`), no audio decoded.
    drop_cache=True evicts what was read from the page cache (measurements of cold reads only)."""

    def __init__(self, pr: F.Programma, device, *, root: Path = ROOT, gain_db: float = F.KERDOS_G_DB,
                 start_step: int = 0, n_steps: Optional[int] = None, ahead: int = 4,
                 with_targets: Optional[bool] = None, verify: bool = False, drop_cache: bool = False,
                 warmup_gets: int = 5):
        self.pr, self.device, self.B = pr, torch.device(device), pr.B
        self.st = {d: _open_store(pr, d, Path(root), gain_db, verify) for d in pr.pedia}
        self.with_targets = (pr.mode == "epivlepomeno") if with_targets is None else with_targets
        self.next, self.end = start_step, (None if n_steps is None else start_step + n_steps)
        self.drop_cache = drop_cache
        self.pin = self.device.type == "cuda"
        self.q: queue.Queue = queue.Queue(maxsize=max(1, ahead))
        self._stop = threading.Event()
        self._st_cache: collections.OrderedDict = collections.OrderedDict()
        self.read_s, self.metro = [], F._Metro(warmup_gets)
        self.bytes_read = 0
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def clip_of(self, step: int, lane: int) -> tuple:
        """(domain, clip row) of (step, lane): the trainer's plan, a pure function."""
        pr = self.pr
        d = pr.pedio_of(step, lane)
        k = pr.k_of(step, lane)
        N = len(pr.clips[d])
        return d, int(pr._perm_of(d, k // N)[k % N])

    def _stoxoi(self, d: str, row: int):
        j, i, s0 = (int(v) for v in self.pr.clips[d][row])
        key = (d, j, i)
        c = self._st_cache
        if key in c:
            c.move_to_end(key)
            st = c[key]
        else:
            st = self.pr.piges[d][j].stoxoi(i)
            c[key] = st
            if len(c) > 4096:
                c.popitem(last=False)
        return F.stoxoi_plegmatos(st, s0 / F.FS)

    def _read_step(self, s: int):
        t0 = time.perf_counter()
        buf = torch.empty((self.B,) + CLIP_SHAPE, dtype=torch.float16, pin_memory=self.pin)
        mv = memoryview(buf.numpy()).cast("B")
        sts, ped = [], []
        for l in range(self.B):
            d, row = self.clip_of(s, l)
            _, starts, fds, offs = self.st[d]
            k = int(np.searchsorted(starts, row, side="right") - 1)
            pos = offs[k] + (row - int(starts[k])) * CLIP_BYTES
            dst = mv[l * CLIP_BYTES:(l + 1) * CLIP_BYTES]
            got = os.preadv(fds[k], [dst], pos)
            if got != CLIP_BYTES:
                raise IOError(f"short read {got} at shard {k}, row {row}")
            if self.drop_cache:
                os.posix_fadvise(fds[k], pos, CLIP_BYTES, os.POSIX_FADV_DONTNEED)
            ped.append(d)
            sts.append(self._stoxoi(d, row) if self.with_targets else None)
        self.read_s.append(time.perf_counter() - t0)
        self.bytes_read += self.B * CLIP_BYTES
        return s, buf, sts, ped

    def _put(self, item) -> None:
        while not self._stop.is_set():
            try:
                self.q.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _run(self):
        s = self.next
        try:
            while not self._stop.is_set() and (self.end is None or s < self.end):
                self._put(self._read_step(s))
                s += 1
            self._put(StopIteration())
        except BaseException as e:                       # noqa: BLE001 (re-raised in get)
            self._put(e)

    def get(self):
        t0 = time.perf_counter()
        empty = self.q.empty()
        item = self.q.get()
        self.metro.add(empty, time.perf_counter() - t0)
        if isinstance(item, BaseException):
            self.q.put(item)
            raise item
        s, buf, sts, ped = item
        if s != self.next:
            raise RuntimeError(f"reader out of order: {s} != {self.next}")
        self.next += 1
        lam = buf.to(self.device, non_blocking=self.pin).float()
        return lam, F.Paketo(s, None, sts, ped, None)

    def stats(self) -> dict:
        r = np.asarray(self.read_s) if self.read_s else np.zeros(1)
        return {**self.metro.stats(), "read_s_median": float(np.median(r)), "read_s_p99": float(np.quantile(r, 0.99)),
                "read_MBps_median": self.B * CLIP_BYTES / 1e6 / max(1e-9, float(np.median(r))),
                "bytes_read": self.bytes_read, "sum_workers": 0.0}

    def close(self):
        self._stop.set()
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        self._th.join(timeout=10)
        for _, _, fds, _ in self.st.values():
            for fd in fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.st = {}


def elegxos(pr: F.Programma, root: Path = ROOT, gain_db: float = F.KERDOS_G_DB) -> dict:
    """Full check of a store: manifest against the plan and the gain, sha256 of every shard."""
    out = {}
    for d in pr.pedia:
        man, _, fds, _ = _open_store(pr, d, root, gain_db, verify=True)
        for fd in fds:
            os.close(fd)
        out[d] = {"ok": True, "shards": len(man["shards"]), "bytes": sum(e["bytes"] for e in man["shards"].values()),
                  "code_sha256_now_equal": man["code_sha256"] == code_hashes()}
    return out


# ---------------------------------------------------------------- sizes

def megethos_bytes(n_clips: int, shard_clips: int = SHARD_CLIPS) -> int:
    n_sh = -(-n_clips // shard_clips)
    return n_clips * CLIP_BYTES + n_sh * (128 + 4096)        # header + filesystem slack per shard, + manifest


# ---------------------------------------------------------------- trainer segments

def tmimata(start: int, n: int, womb_W: int, stored: bool) -> list:
    """Loader-step segments of one phase [start, n): ('roi', a, b) streams Γ (womb steps, or no
    store), ('apothiki', a, b) reads the store. Womb steps are the first womb_W steps of the phase."""
    if not stored:
        return [("roi", start, n)] if start < n else []
    out = []
    w = min(max(womb_W, 0), n)
    if start < w:
        out.append(("roi", start, w))
    if max(start, w) < n:
        out.append(("apothiki", max(start, w), n))
    return out


# ---------------------------------------------------------------- measurement (synthetic, <= 50 MB)

def cmd_metrisi(a) -> dict:
    """Read throughput and SNN-Γ step time with the reader in place of Γ, on a synthetic store of
    <= 50 MB in a scratch dir (deleted afterwards). Steps cycle over the few stored clips; reads are
    cold (page cache dropped per clip) unless --warm-cache."""
    import upsilon7alpha_stadio1 as S1
    dev = torch.device(a.device)
    scratch = Path(a.scratch)
    rec = {"B": a.B, "steps": a.steps, "warm": a.warm, "drop_cache": not a.warm_cache,
           "clip_bytes": CLIP_BYTES, "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    def store(mode):
        if mode == "proaskisi":
            piges = {F.PROASKISI: [F.PigiSynthetiki("synth_pre", F.PROASKISI, [48.0] * 8)]}      # 96 clips
        else:
            piges = {F.OMILIA: [F.PigiSynthetiki("synth_om", F.OMILIA, [48.0] * 3, sr=16000)],
                     F.MOUSIKI: [F.PigiSynthetiki("synth_mo", F.MOUSIKI, [48.0] * 3, sr=44100)],
                     F.ALLOI: [F.PigiSynthetiki("synth_al", F.ALLOI, [48.0] * 2, sr=44100)]}     # 36+36+24
        pr = F.Programma(piges, a.B, mode)
        n = sum(len(c) for c in pr.clips.values())
        if n * CLIP_BYTES > 50e6:
            raise SystemExit("synthetic store over 50 MB")
        root = scratch / f"gamma_bins_{mode}"
        t0 = time.perf_counter()
        st = grafi(pr, F.KERDOS_G_DB, root=root, device=dev, B=a.B, workers=4, shard_clips=a.B,
                   fylakas=FylakasDiskou(root))
        return pr, root, {"clips": n, "bytes": n * CLIP_BYTES, "write_s": time.perf_counter() - t0, "status": st}

    for mode, phase in (("proaskisi", S1.PRE), ("epivlepomeno", S1.SUP)):
        pr, root, info = store(mode)
        try:
            # 1) read throughput alone
            rd = AnagnostisGamma(pr, dev, root=root, n_steps=a.steps, drop_cache=not a.warm_cache)
            t0 = time.perf_counter()
            for _ in range(a.steps):
                lam, pk = rd.get()
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            wall = time.perf_counter() - t0
            info["read_only"] = {**rd.stats(), "wall_s_per_step": wall / a.steps,
                                 "MBps_wall": a.B * CLIP_BYTES * a.steps / wall / 1e6}
            rd.close()
            # 2) SNN step with the reader (pipeline as cmd_pyli: wall of steps warm..warm+steps)
            total = a.warm + a.steps
            model = S1.Montelo("snn", 0).to(dev)
            tr = S1.Ekpaideftis(model, phase, total_steps=max(total, a.budget_steps), device=dev)
            rd = AnagnostisGamma(pr, dev, root=root, n_steps=total, drop_cache=not a.warm_cache)
            times, losses = [], []
            t_st = None
            for s in range(total):
                if s == a.warm:
                    S1._sync(dev)
                    t_st = time.perf_counter()
                t1 = time.perf_counter()
                lam, pk = rd.get()
                o = tr.step(lam, s, pk.stoxoi, pk.pedia)
                losses.append(float(o["loss"]))
                times.append(time.perf_counter() - t1)
            S1._sync(dev)
            steady = time.perf_counter() - t_st
            tt = np.asarray(times[a.warm:])
            info["snn_step"] = {"phase": phase, "t_step_mean_s": steady / a.steps, "t_step_median_s": float(np.median(tt)),
                                "t_step_p99_s": float(np.quantile(tt, 0.99)), "reader": rd.stats(),
                                "loss_first": losses[0], "loss_last": losses[-1],
                                "all_finite": bool(all(math.isfinite(v) for v in losses))}
            if dev.type == "cuda":
                info["snn_step"]["gpu_peak_gb"] = torch.cuda.max_memory_allocated(dev) / 1e9
            rd.close()
            del tr, model
        finally:
            shutil.rmtree(root, ignore_errors=True)
            info["deleted"] = not root.exists()
        rec[mode] = info
    rec["main_peak_rss_gb"] = F._peak_rss_gb()
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    txt = json.dumps(rec, indent=1, ensure_ascii=False, default=float).replace(str(Path.home()), "~")
    Path(a.out).write_text(txt)
    print(txt)
    return rec


def cmd_megethos(a) -> dict:
    """Size of the stores of the real plans (clip tables only: durations, no audio decoded)."""
    rec = {"clip_bytes": CLIP_BYTES}
    for mode in ("proaskisi", "epivlepomeno"):
        pr = F.Programma(F.piges_pragmatikes(mode, speech="train"), a.B, mode)
        n = {d: len(c) for d, c in pr.clips.items()}
        rec[mode] = {"clips": n, "hours": pr.hours(), "bytes": {d: megethos_bytes(v) for d, v in n.items()},
                     "GB": sum(megethos_bytes(v) for v in n.values()) / GB}
    rec["total_GB"] = rec["proaskisi"]["GB"] + rec["epivlepomeno"]["GB"]
    rec["free_GB_now"] = {p: shutil.disk_usage(p).free / GB for p in (C_DRIVE, str(Path.home()))}
    rec["free_C_after_GB"] = rec["free_GB_now"][C_DRIVE] - rec["total_GB"]
    txt = json.dumps(rec, indent=1, ensure_ascii=False).replace(str(Path.home()), "~")
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)
    return rec


def _plan(phase: str, B: int, omilia: str = "train") -> F.Programma:
    import upsilon7alpha_stadio1 as S1
    return F.Programma(S1.piges_stadio1(phase, omilia), B, "proaskisi" if phase == S1.PRE else "epivlepomeno")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grafi")
    g.add_argument("--phase", choices=("proaskisi", "epivlepomeno"), required=True)
    g.add_argument("--gain-db", type=float, required=True, help="must equal the decided Γ gain (config)")
    g.add_argument("--root", default=str(ROOT))
    g.add_argument("--B", type=int, default=32)
    g.add_argument("--block", type=int, default=2400)
    g.add_argument("--no-graph", action="store_true")
    g.add_argument("--workers", type=int, default=16)
    g.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
    g.add_argument("--max-shards", type=int, default=None)
    g.add_argument("--device", default="cuda")
    e = sub.add_parser("elegxos")
    e.add_argument("--phase", choices=("proaskisi", "epivlepomeno"), required=True)
    e.add_argument("--root", default=str(ROOT))
    e.add_argument("--B", type=int, default=32)
    m = sub.add_parser("megethos")
    m.add_argument("--B", type=int, default=32)
    m.add_argument("--out", default=None)
    t = sub.add_parser("metrisi")
    t.add_argument("--scratch", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--B", type=int, default=32)
    t.add_argument("--steps", type=int, default=200)
    t.add_argument("--warm", type=int, default=5)
    t.add_argument("--budget-steps", type=int, default=25000)
    t.add_argument("--warm-cache", action="store_true")
    t.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    if a.cmd == "grafi":
        kerdos_apofasismeno(a.gain_db)                       # refuse before building the plan
        root = Path(a.root)
        pr = _plan(a.phase, a.B)
        st = grafi(pr, a.gain_db, root=root, device=a.device, B=a.B, block=a.block, graph=not a.no_graph,
                   workers=a.workers, fylakas=FylakasDiskou(root, min_free_gb=a.min_free_gb),
                   max_shards=a.max_shards)
        print(json.dumps(st, indent=1, ensure_ascii=False))
    elif a.cmd == "elegxos":
        print(json.dumps(elegxos(_plan(a.phase, a.B), Path(a.root)), indent=1, ensure_ascii=False))
    elif a.cmd == "megethos":
        cmd_megethos(a)
    else:
        cmd_metrisi(a)


if __name__ == "__main__":
    main()
