# SPDX-License-Identifier: MIT
"""Tests of the Γ-bin store (prereg Δ7), synthetic sources only. Run: python test_upsilon7alpha_gamma_apothiki.py

A1 the writer refuses: gain not passed, undecided (null) in the config, different from the config,
   config different from the streaming gain; accepts the decided gain; the repo config is decided;
A2 disk guard: refuses to start if the whole store would leave < 25 GB; stops cleanly in the middle
   (no partial shard, manifest complete = false), resumes to the same bytes as an uninterrupted
   write; refuses a floor below Στεφ's 20 GB;
A3 reader == streaming Γ within TOL_REL (pretraining plan, several steps, writer batch != reader batch),
   and report how many elements equal fp16(stream) exactly; shard sha256 match;
A4 supervised plan (3 domains): reader bins within TOL_REL, targets and domains identical to the
   loader's Paketo; reader started at step k == continuing reader;
A5 reader refuses: other gain, other plan, incomplete store, corrupted shard (verify);
A6 trainer: exact resume with the reader (k steps + checkpoint + new reader at k == n steps, CPU);
   segments of a phase with and without womb.
"""

import copy
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

import upsilon7alpha_fortotis as F
import upsilon7alpha_gamma_apothiki as GA
import upsilon7alpha_stadio1 as S1

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BIG = 10 ** 15                                     # "plenty of free space" for the fake guard


def _cfg(tmp: Path, g):
    p = tmp / "kerdi.json"
    p.write_text(json.dumps({"G": {"kerdos_db": g}, "K": {"kerdos_db": 7.6}}))
    return p


def _guard(root, free=lambda p: BIG):
    return GA.FylakasDiskou(root, paths=("/fake_c",), free_fn=free)


def _plan_pre(B=3):
    return F.Programma({F.PROASKISI: [F.PigiSynthetiki("A", F.PROASKISI, [10.0, 13.0]),
                                      F.PigiSynthetiki("B", F.PROASKISI, [8.0], sr=44100)]}, B=B, mode="proaskisi")


def _plan_sup(B=3):
    return F.Programma({F.OMILIA: [F.PigiSynthetiki("s_om", F.OMILIA, [5.0, 9.3], sr=16000)],
                        F.MOUSIKI: [F.PigiSynthetiki("s_mo", F.MOUSIKI, [12.0], sr=44100)],
                        F.ALLOI: [F.PigiSynthetiki("s_al", F.ALLOI, [10.0, 10.0], sr=44100)]}, B=B)


def _write(pr, root, cfg, B=3, shard=6, **kw):
    return GA.grafi(pr, F.KERDOS_G_DB, root=root, config=cfg, device=DEV, B=B, shard_clips=shard,
                    inline=True, fylakas=kw.pop("fylakas", None) or _guard(root), log=lambda *a: None, **kw)


def _stream(pr, n_steps):
    roi = S1.Roi(pr, "G", DEV, n_steps=n_steps, inline=True, gamma_graph=True)
    out = []
    try:
        for _ in range(n_steps):
            lam, pk = roi.get()
            out.append((lam.clone(), pk))
    finally:
        roi.close()
    return out


def _rel(a, b):
    return float(((a.float() - b.float()).abs() / b.float().abs()).max())


def test_a1_gain_refusal():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        g = F.KERDOS_G_DB
        for gain, cfgv in ((None, g), (g, None), (g + 1.0, g), (g + 13.4, g + 13.4)):
            try:
                GA.kerdos_apofasismeno(gain, _cfg(t, cfgv))
                raise AssertionError(("accepted", gain, cfgv))
            except GA.ArnisiEggrafis:
                pass
        assert GA.kerdos_apofasismeno(g, _cfg(t, g)) == g
        # the writer itself refuses before touching the disk
        root = t / "store"
        try:
            GA.grafi(_plan_pre(), g, root=root, config=_cfg(t, None), device=DEV, fylakas=_guard(t))
            raise AssertionError("writer accepted an undecided gain")
        except GA.ArnisiEggrafis:
            pass
        assert not root.exists()
    cfg = json.loads(GA.CONFIG.read_text())
    assert cfg["G"]["kerdos_db"] == 2.0 == F.KERDOS_G_DB and cfg["K"]["kerdos_db"] == 7.6 == F.KERDOS_K_DB
    print("A1 ok")


def test_a2_disk_guard():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        cfg = _cfg(t, F.KERDOS_G_DB)
        pr = _plan_pre()
        N = len(pr.clips[F.PROASKISI])
        floor = GA.MIN_FREE_GB * GA.GB
        # (1) not started: total would cross the floor
        root = t / "s1"
        st = _write(pr, root, cfg, fylakas=_guard(root, lambda p: floor + 2 * GA.CLIP_BYTES))
        d = st[F.PROASKISI]
        assert not d["complete"] and d["stop_reason"].startswith("not started") and not list(Path(d["dir"]).glob("*.npy"))
        # (2) stops in the middle: free space shrinks as bytes are written
        root = t / "s2"
        written = {"n": 0}
        start_free = floor + N * GA.CLIP_BYTES + 10 ** 6

        def free(p):
            tot = sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) if root.exists() else 0
            written["n"] += 1
            # after the first check another process eats space: only ~1 shard (6 of 8 clips) fits
            return start_free if written["n"] <= 2 else floor + int(6.5 * GA.CLIP_BYTES) - tot
        st = _write(pr, root, cfg, fylakas=_guard(root, free))
        d = st[F.PROASKISI]
        man = json.loads((Path(d["dir"]) / "manifest.json").read_text())
        assert not d["complete"] and d["stop_reason"].startswith("stopped in shard") and not man["complete"]
        assert not list(Path(d["dir"]).glob("*.tmp"))
        assert len(man["shards"]) >= 1 and len(man["shards"]) == len(list(Path(d["dir"]).glob("*.npy")))
        try:
            GA.AnagnostisGamma(pr, DEV, root=root)
            raise AssertionError("reader accepted an incomplete store")
        except GA.ArnisiEggrafis:
            pass
        # (3) resume with space -> same bytes as an uninterrupted write
        st = _write(pr, root, cfg)
        assert st[F.PROASKISI]["complete"]
        root3 = t / "s3"
        _write(pr, root3, cfg)
        m2 = json.loads((Path(st[F.PROASKISI]["dir"]) / "manifest.json").read_text())
        m3 = json.loads((GA.katalogos(root3, pr, F.PROASKISI, F.KERDOS_G_DB) / "manifest.json").read_text())
        assert {k: v["sha256"] for k, v in m2["shards"].items()} == {k: v["sha256"] for k, v in m3["shards"].items()}
        try:
            GA.FylakasDiskou(t, paths=("/fake_c",), min_free_gb=19.0, free_fn=lambda p: BIG)
            raise AssertionError("floor below 20 GB accepted")
        except GA.ArnisiEggrafis:
            pass
    print("A2 ok")


def test_a3_reader_equals_stream():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        cfg = _cfg(t, F.KERDOS_G_DB)
        pr = _plan_pre(B=3)
        st = _write(pr, t / "st", cfg, B=4, shard=8)           # writer batch 4 != reader batch 3
        assert st[F.PROASKISI]["complete"]
        assert GA.elegxos(pr, t / "st")[F.PROASKISI]["ok"]
        n = 5                                                    # 15 draws over 11 clips: crosses an epoch
        ref = _stream(pr, n)
        rd = GA.AnagnostisGamma(pr, DEV, root=t / "st", n_steps=n)
        worst, exact, tot = 0.0, 0, 0
        try:
            for s in range(n):
                lam, pk = rd.get()
                r, pr_ = ref[s]
                assert pk.step == s == pr_.step and lam.dtype == torch.float32 and lam.shape == r.shape
                worst = max(worst, _rel(lam, r))
                exact += int((lam == r.half().float()).sum())
                tot += lam.numel()
            try:
                rd.get()
                raise AssertionError("reader did not stop")
            except StopIteration:
                pass
        finally:
            rd.close()
        assert worst <= GA.TOL_REL, worst
        lo = float(min(x[0].min() for x in ref))
        hi = float(max(x[0].max() for x in ref))
        assert 0.99 <= lo and hi <= 401, (lo, hi)                # inside the fp16 normal range, as claimed
        print(f"A3 ok (max rel {worst:.2e} <= {GA.TOL_REL:.2e}; exactly fp16(stream): {exact / tot:.6f}; "
              f"range [{lo:.2f}, {hi:.1f}])")


def test_a4_supervised_targets_and_restart():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        cfg = _cfg(t, F.KERDOS_G_DB)
        pr = _plan_sup(B=3)
        st = _write(pr, t / "st", cfg)
        assert all(v["complete"] for v in st.values()) and len(st) == 3
        n = 4
        ref = _stream(pr, n)
        rd = GA.AnagnostisGamma(pr, DEV, root=t / "st", n_steps=n)
        got = []
        try:
            for s in range(n):
                got.append(rd.get())
        finally:
            rd.close()
        for (lam, pk), (r, rp) in zip(got, ref):
            assert _rel(lam, r) <= GA.TOL_REL
            assert pk.pedia == rp.pedia
            for a, b in zip(pk.stoxoi, rp.stoxoi):
                assert a.keys() == b.keys()
                for k in a:
                    if isinstance(a[k], np.ndarray):
                        assert np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f"), k
                    else:
                        assert a[k] == b[k], k
        rd = GA.AnagnostisGamma(pr, DEV, root=t / "st", start_step=2, n_steps=2)
        try:
            for s in (2, 3):
                lam, pk = rd.get()
                assert pk.step == s and torch.equal(lam, got[s][0])
        finally:
            rd.close()
    print("A4 ok")


def test_a5_reader_refuses():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        cfg = _cfg(t, F.KERDOS_G_DB)
        pr = _plan_pre()
        _write(pr, t / "st", cfg)
        for bad in (lambda: GA.AnagnostisGamma(pr, DEV, root=t / "st", gain_db=F.KERDOS_G_DB + 13.4),
                    lambda: GA.AnagnostisGamma(_plan_sup(), DEV, root=t / "st"),
                    lambda: GA.AnagnostisGamma(F.Programma({F.PROASKISI: [F.PigiSynthetiki("A", F.PROASKISI, [10.0, 14.0])]},
                                                           B=3, mode="proaskisi"), DEV, root=t / "st")):
            try:
                bad().close()
                raise AssertionError("reader accepted a foreign store")
            except GA.ArnisiEggrafis:
                pass
        d = GA.katalogos(t / "st", pr, F.PROASKISI, F.KERDOS_G_DB)
        f = sorted(d.glob("shard_*.npy"))[0]
        b = bytearray(f.read_bytes())
        b[-1] ^= 0x01
        f.write_bytes(bytes(b))
        GA.AnagnostisGamma(pr, DEV, root=t / "st").close()       # size unchanged: opens without verify
        try:
            GA.AnagnostisGamma(pr, DEV, root=t / "st", verify=True)
            raise AssertionError("corruption not detected")
        except GA.ArnisiEggrafis:
            pass
    print("A5 ok")


def test_a6_trainer_resume_and_segments():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        cfg = _cfg(t, F.KERDOS_G_DB)
        pr = _plan_pre(B=2)
        _write(pr, t / "st", cfg, B=2, shard=4)

        def run(a, b, sd=None):
            torch.manual_seed(7)
            m = S1.Montelo("snn", 1, widths=(16, 16))
            tr = S1.Ekpaideftis(m, S1.PRE, 6, "cpu", graph=False)
            if sd is not None:
                tr.load_state_dict(sd)
            rd = GA.AnagnostisGamma(pr, "cpu", root=t / "st", start_step=a, n_steps=b - a)
            ls = []
            try:
                for s in range(a, b):
                    lam, pk = rd.get()
                    ls.append(float(tr.step(lam[:, :60], s)["loss"]))
            finally:
                rd.close()
            return tr, ls
        full, lf = run(0, 6)
        first, l1 = run(0, 3)
        second, l2 = run(3, 6, copy.deepcopy(first.state_dict()))
        assert l1 + l2 == lf and all(math.isfinite(v) for v in lf)
        sa, sb = full.m.state_dict(), second.m.state_dict()
        assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert GA.tmimata(0, 10, 0, True) == [("apothiki", 0, 10)]
    assert GA.tmimata(0, 10, 4, True) == [("roi", 0, 4), ("apothiki", 4, 10)]
    assert GA.tmimata(6, 10, 4, True) == [("apothiki", 6, 10)]
    assert GA.tmimata(2, 10, 4, True) == [("roi", 2, 4), ("apothiki", 4, 10)]
    assert GA.tmimata(3, 10, 4, False) == [("roi", 3, 10)] and GA.tmimata(10, 10, 4, True) == []
    print("A6 ok")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
