# SPDX-License-Identifier: MIT
"""Tests of upsilon7alpha_fortotis.py on synthetic data only (no dataset or archive audio).
Run: python test_upsilon7alpha_fortotis.py  (or pytest). Κ tests build the C++ cochlea; the Γ test
runs on the GPU if one is present, else on the CPU."""

import struct
import tempfile
from pathlib import Path

import numpy as np

import upsilon7alpha_fortotis as F
import upsilon7alpha_koxleias as K
import upsilon7alpha_migmata as M

FS = F.FS


def synth_piges(sr_music=44100):
    return {F.OMILIA: [F.PigiSynthetiki("s_om", F.OMILIA, [5.0, 9.3, 3.0], sr=16000)],
            F.MOUSIKI: [F.PigiSynthetiki("s_mo", F.MOUSIKI, [12.0, 2.5], sr=sr_music),
                        F.PigiSynthetiki("s_mo2", F.MOUSIKI, [6.0], sr=FS)],
            F.ALLOI: [F.PigiSynthetiki("s_al", F.ALLOI, [10.0, 10.0], sr=44100)]}


# ---------------------------------------------------------------- clips and plan

def test_plakostrosi():
    assert F.plakostrosi(1.9) == []
    assert F.plakostrosi(2.0) == [0.0]
    assert F.plakostrosi(3.9) == [0.0]
    assert F.plakostrosi(8.0) == [0.0, 4.0]
    assert F.plakostrosi(9.9) == [0.0, 4.0]
    assert F.plakostrosi(10.0) == [0.0, 4.0, 6.0]


def test_programma_balance_draw_index_and_epochs():
    pr = F.Programma(synth_piges(), B=8)
    seen = {d: [] for d in F.PEDIA}
    for s in range(12):
        per = {d: 0 for d in F.PEDIA}
        for l in range(8):
            d = pr.pedio_of(s, l)
            per[d] += 1
            seen[d].append(pr.k_of(s, l))
        assert max(per.values()) - min(per.values()) <= 1
        if s % 3 == 2:
            assert all(len(v) == (s + 1) // 3 * 8 for v in seen.values())
    for d, ks in seen.items():                        # draws of a domain are 0, 1, 2, ... in order
        assert sorted(ks) == list(range(len(ks)))
    # each clip once per epoch
    d = F.ALLOI
    N = len(pr.clips[d])
    ids = [pr.apospasma(s, l).clip_id for s in range(40) for l in range(8) if pr.pedio_of(s, l) == d]
    assert len(set(ids[:N])) == N and set(ids[:N]) == set(ids[N:2 * N])
    # pure function of (step, lane): order of calls and a new instance do not matter
    pr2 = F.Programma(synth_piges(), B=8)
    assert [pr2.apospasma(s, l) for s in (7, 3, 0) for l in (5, 0)] == [pr.apospasma(s, l) for s in (7, 3, 0) for l in (5, 0)]


def test_proaskisi_plan_per_hour():
    p = {F.PROASKISI: [F.PigiSynthetiki("A", F.PROASKISI, [40.0, 4.0]), F.PigiSynthetiki("B", F.PROASKISI, [8.0])]}
    pr = F.Programma(p, B=4, mode="proaskisi")
    assert len(pr.clips[F.PROASKISI]) == 10 + 1 + 2
    assert {pr.pedio_of(s, l) for s in range(3) for l in range(4)} == {F.PROASKISI}


def test_guard_refuses_tuning_test_and_forbidden():
    p = synth_piges()
    p[F.MOUSIKI][0].rolos = "rythmisi"
    try:
        F.Programma(p, B=3)
        raise AssertionError("tuning source accepted")
    except RuntimeError as e:
        assert "not allowed" in str(e)
    p = synth_piges()
    p[F.ALLOI].append(F.PigiWav("x", F.ALLOI, [], elegxos_info={"forbidden_hits": 1}))
    try:
        F.Programma(p, B=3)
        raise AssertionError("forbidden hit accepted")
    except RuntimeError as e:
        assert "guard" in str(e)
    p = synth_piges()
    p[F.MOUSIKI].append(F.PigiWav("y", F.MOUSIKI, [], elegxos_info={"list_sha256_ok": False}))
    try:
        F.Programma(p, B=3)
        raise AssertionError("bad list hash accepted")
    except RuntimeError:
        pass


def test_guard_libri_forbidden_chapters():
    with tempfile.TemporaryDirectory() as d:
        import soundfile as sf
        root = Path(d)
        for ch in ("train-clean-100/1/2", "train-clean-100/3/4"):
            (root / "a" / ch).mkdir(parents=True)
            (root / "t" / ch).mkdir(parents=True)
            stem = ch.split("/")[1] + "-" + ch.split("/")[2] + "-0000"
            sf.write(root / "a" / ch / f"{stem}.flac", np.zeros(32000), 16000)
            (root / "t" / ch / f"{stem}.TextGrid").write_text(TEXTGRID)
        p = F.PigiLibri("l", ["train-clean-100/1/2", "train-clean-100/3/4"], root / "a", root / "t",
                        exclude_speakers=[3], apagoreumena={"train-clean-100/1/2"})
        assert p.kefalaia == ["train-clean-100/1/2"] and p.elegxos()["forbidden_hits"] == 1
        p2 = F.PigiLibri("l", ["train-clean-100/1/2", "train-clean-100/3/4"], root / "a", root / "t",
                         exclude_speakers=[1])
        assert p2.elegxos()["forbidden_hits"] == 0 and abs(p2.diarkeies()[0] - 2.0) < 1e-9
        x = p2.fortosi(0, -100, 96100)
        assert len(x) == 96100 and np.all(x == 0)
        st = F.stoxoi_plegmatos(p2.stoxoi(0), 0.0)
        assert st["plithos"].sum() == 4


def test_pigi_libri_roles_tuning_vs_training():
    """train-clean-100 pool: training excludes the tuning speakers, tuning has only them; Control A/B
    chapters are flagged by the guard; a training plan refuses the tuning source."""
    with tempfile.TemporaryDirectory() as d:
        import soundfile as sf
        root = Path(d)
        chs = ("train-clean-100/1/2", "train-clean-100/3/4", "train-clean-100/5/6")
        for ch in chs:
            (root / "a" / ch).mkdir(parents=True)
            (root / "t" / ch).mkdir(parents=True)
            stem = ch.split("/")[1] + "-" + ch.split("/")[2] + "-0000"
            sf.write(root / "a" / ch / f"{stem}.flac", np.zeros(32000), 16000)
            (root / "t" / ch / f"{stem}.TextGrid").write_text(TEXTGRID)
        sp = {"train": list(chs) + ["train-clean-360/9/9"], "control_a": ["dev-clean/7/8"],
              "control_b": ["train-clean-100/5/6"]}
        tr = F.pigi_libri("ekpaideusi", sp, root / "a", root / "t", tune=[3])
        tu = F.pigi_libri("rythmisi", sp, root / "a", root / "t", tune=[3])
        assert tr.kefalaia == ["train-clean-100/1/2", "train-clean-100/5/6"] and tr.rolos == "ekpaideusi"
        assert tu.kefalaia == ["train-clean-100/3/4"] and tu.rolos == "rythmisi"
        assert tr.elegxos()["forbidden_hits"] == 1                  # the Control B chapter
        assert tu.elegxos()["forbidden_hits"] == 0
        tr.items = [it for it in tr.items if it[0] != "train-clean-100/5/6"]
        tr.kefalaia = ["train-clean-100/1/2"]
        assert tr.elegxos()["forbidden_hits"] == 0
        tr.kefalaia.append("train-clean-100/3/4")                    # a tuning speaker slipped in
        assert tr.elegxos()["forbidden_hits"] == 1
        piges = synth_piges()
        piges[F.OMILIA] = [tu]
        try:
            F.Programma(piges, B=3)
            raise AssertionError("training plan accepted the tuning speakers")
        except RuntimeError:
            pass
        try:
            F.pigi_libri("dokimi", sp, root / "a", root / "t", tune=[3])
            raise AssertionError("unknown role accepted")
        except ValueError:
            pass


def test_elegxos_stoixiseon_counts_and_holger_agreement():
    with tempfile.TemporaryDirectory() as d:
        import soundfile as sf
        root = Path(d)
        ch = "train-clean-100/1/2"
        for sub in ("a", "t", "h"):
            (root / sub / ch).mkdir(parents=True)
        sf.write(root / "a" / ch / "1-2-0000.flac", np.zeros(32000), 16000)       # 2.0 s, = xmax
        sf.write(root / "a" / ch / "1-2-0001.flac", np.zeros(16000), 16000)       # no TextGrid
        (root / "t" / ch / "1-2-0000.TextGrid").write_text(TEXTGRID)
        (root / "h" / ch / "1-2.alignment.txt").write_text('1-2-0000 ",CAT,,UH," "0.5,1.004,1.02,2.03,2.1"\n')
        p = F.PigiLibri("l", [ch], root / "a", root / "t")
        r = F.elegxos_stoixiseon(p, root / "h")
        assert r["flac"] == 2 and r["textgrid"] == 1 and r["flac_without_textgrid"] == 1
        assert r["xmax_minus_duration_abs_s"]["max"] < 1e-9
        h = r["holger"]
        assert h["utts_same_words"] == 1 and h["word_end_abs_diff_s"]["n"] == 2
        assert abs(h["word_end_abs_diff_s"]["median"] - 0.017) < 1e-9 and h["word_end_abs_diff_s"]["share_le_10ms"] == 0.5


# ---------------------------------------------------------------- loading

def test_fortosi_piecewise_equals_whole():
    for sr in (44100, 16000, 22050, 6000, FS):
        p = F.PigiSynthetiki("w", F.MOUSIKI, [3.0], sr=sr)
        n48 = int(p.n_native(0) * FS // sr)
        whole = M.pros_48k(p._native(0, 0, p.n_native(0)), sr)[:n48]
        for s0, n in ((0, 9600), (12345, 48000), (-24000, 72000), (n48 - 5000, 20000)):
            got = p.fortosi(0, s0, n)
            ref = np.zeros(n)
            lo, hi = max(0, s0), min(n48, s0 + n)
            ref[lo - s0:hi - s0] = whole[lo:hi]
            inner = slice(max(0, -s0) + 0, n - max(0, s0 + n - n48))
            err = np.max(np.abs(got[inner] - ref[inner]))
            assert err < 1e-6 * max(1.0, np.max(np.abs(ref))), (sr, s0, n, err)
            assert np.all(got[:max(0, -s0)] == 0) and np.all(got[n - max(0, s0 + n - n48):] == 0)


def test_paragogi_shapes_and_warmup():
    pr = F.Programma(synth_piges(), B=6)
    a = pr.apospasma(2, 4)
    r = F.paragogi(pr.piges, a)
    assert r["audio"].shape == (F.N_SEG,) and r["audio"].dtype == np.float32
    st = r["stoxoi"]
    assert st["plithos"].shape == (F.BINS_CLIP,)
    p = pr.piges[a.pedio][a.pigi]
    t_item = p.stoxoi(a.stoixeio).enarxeis
    expect = np.sum((t_item >= a.s0 / FS) & (t_item < a.s0 / FS + F.L_S))
    assert st["plithos"].sum() == expect                         # the warm-up has no targets
    r2 = F.paragogi(pr.piges, a)
    assert np.array_equal(r["audio"], r2["audio"]) and r["epafxisi"] == r2["epafxisi"]


# ---------------------------------------------------------------- targets and parsers

def test_stoxoi_plegmatos():
    st = F.Stoxoi(np.array([0.9, 1.0012, 1.003, 1.5, 5.0]), [(1.05, 1.2)], [(1.4, 1.41)], ["A", "B", "C", "D", "E"])
    g = F.stoxoi_plegmatos(st, 1.0)
    assert g["plithos"][0] == 2 and g["plithos"].sum() == 3      # 0.9 before the clip, 5.0 after
    assert abs(g["metatopisi"][0] - 0.3) < 1e-6                   # first onset of the bin: 1.2 ms / 4 ms
    assert np.isnan(g["metatopisi"][1])
    assert g["adiafora"][13] and g["adiafora"][49] and g["adiafora"].sum() in (37, 38) and not g["adiafora"][50] and not g["adiafora"][11]
    assert g["siopi"][100] and g["siopi"][101] and not g["siopi"][103]
    assert g["tautotites"] == ["B", "C", "D"]


def test_sygxonefsi():
    np.testing.assert_allclose(F.sygxonefsi([0.0, 0.01, 0.029, 0.031, 0.05, 0.07]), [0.0, 0.031, 0.07])


TEXTGRID = '''File type = "ooTextFile"
Object class = "TextGrid"
xmin = 0
xmax = 2.0
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 2.0
        intervals: size = 4
        intervals [1]:
            xmin = 0
            xmax = 0.5
            text = ""
        intervals [2]:
            xmin = 0.5
            xmax = 1.0
            text = "cat"
        intervals [3]:
            xmin = 1.0
            xmax = 1.02
            text = ""
        intervals [4]:
            xmin = 1.02
            xmax = 2.0
            text = "uh"
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 2.0
        intervals: size = 6
        intervals [1]:
            xmin = 0
            xmax = 0.5
            text = "sil"
        intervals [2]:
            xmin = 0.5
            xmax = 0.6
            text = "K"
        intervals [3]:
            xmin = 0.6
            xmax = 0.8
            text = "AE1"
        intervals [4]:
            xmin = 0.8
            xmax = 1.0
            text = "T"
        intervals [5]:
            xmin = 1.0
            xmax = 1.02
            text = "sp"
        intervals [6]:
            xmin = 1.02
            xmax = 2.0
            text = "spn"
'''


def test_textgrid_speech_targets():
    st = F.stoxoi_omilias(TEXTGRID)
    np.testing.assert_allclose(st.enarxeis, [0.5, 0.6, 0.8, 1.02])
    assert st.tautotites == ["K", "AE", "T", "spn"]
    assert st.siopi == [(0.0, 0.5)]                               # the 20 ms gap is below 30 ms


def _vlq(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def _track(events):
    body = b"".join(_vlq(dt) + ev for dt, ev in events)
    return b"MTrk" + struct.pack(">I", len(body)) + body


def test_midi_parser_tempo_map_running_status():
    div = 480
    t0 = _track([(0, b"\xff\x51\x03" + (500000).to_bytes(3, "big")),          # 120 bpm
                 (960, b"\xff\x51\x03" + (1000000).to_bytes(3, "big")),       # at 1.0 s: 60 bpm
                 (0, b"\xff\x2f\x00")])
    t1 = _track([(0, b"\xb0\x40\x7f"),                                         # pedal (control change)
                 (480, b"\x90\x3c\x40"),                                       # 0.5 s
                 (0, b"\x3e\x40"),                                             # running status, 0.5 s
                 (240, b"\x3c\x00"),                                           # velocity 0 = note off
                 (720, b"\x90\x40\x50"),                                       # tick 1440 -> 1.0 + 480 ticks at 60 bpm = 2.0 s
                 (0, b"\xf0\x02\x01\xf7"),                                     # sysex
                 (480, b"\x80\x40\x00"),
                 (0, b"\x99\x24\x7f"),                                         # drums ch 10, tick 1920 -> 3.0 s
                 (0, b"\xff\x2f\x00")])
    data = b"MThd" + struct.pack(">IHHH", 6, 1, 2, div) + t0 + t1
    np.testing.assert_allclose(F.midi_enarxeis(data), [0.5, 0.5, 2.0, 3.0])
    assert len(F.sygxonefsi(F.midi_enarxeis(data))) == 3


def test_idmt_and_dcase_parsers():
    xml = ("<?xml version='1.0'?><instrumentRecording><transcription>"
           "<event><onsetSec>0.5</onsetSec><instrument>HH</instrument></event>"
           "<event><onsetSec>0.1</onsetSec><instrument>KD</instrument></event>"
           "</transcription></instrumentRecording>")
    np.testing.assert_allclose(F.idmt_enarxeis(xml), [0.1, 0.5])
    csv_text = ("Audiofilename,Starttime,Endtime,A,B\n"
                "f.wav,1.0,1.5,NEG,POS\nf.wav,1.01,1.2,POS,NEG\nf.wav,3.0,3.4,UNK,NEG\nf.wav,4.0,4.2,NEG,NEG\n")
    st = F.dcase_stoxoi(csv_text)
    np.testing.assert_allclose(st.enarxeis, [1.0])                 # 1.01 merged (< 30 ms)
    assert (3.0, 3.4) in st.adiafora and (1.05, 1.5) in st.adiafora and len(st.adiafora) == 3


def test_idmt_dcase_splits_frozen_rule():
    loops = [f"L{i:02d}" for i in range(95)]
    sp = F.idmt_split(loops)
    assert [len(sp[k]) for k in ("ekpaideusi", "rythmisi", "dokimi")] == [66, 14, 15]
    assert set(sp["ekpaideusi"]) | set(sp["rythmisi"]) | set(sp["dokimi"]) == set(loops)
    assert F.idmt_split(list(reversed(loops))) == sp
    ds = F.dcase_split([f"d/{i}.wav" for i in range(11)])
    assert len(ds["rythmisi"]) == 1 and len(ds["ekpaideusi"]) == 10


# ---------------------------------------------------------------- loaders (Γ batches, Κ engine)

def test_fortotis_gamma_inline_and_processes_agree():
    pr = F.Programma(synth_piges(), B=4)
    fi = F.FortotisGamma(pr, inline=True, n_steps=3, ahead_steps=2)
    a = [fi.get() for _ in range(3)]
    fi.close()
    fp = F.FortotisGamma(pr, workers=2, n_steps=3, ahead_steps=2)
    b = [fp.get() for _ in range(3)]
    st = fp.stats()
    fp.close()
    for x, y in zip(a, b):
        assert x.step == y.step and np.array_equal(x.audio, y.audio) and x.pedia == y.pedia
        assert x.audio.shape == (4, F.N_SEG)
    assert [p.step for p in b] == [0, 1, 2] and st["n_get"] == 3 and st["workers"] >= 1
    for l in range(4):
        r = F.paragogi(pr.piges, pr.apospasma(1, l))
        assert np.array_equal(r["audio"], b[1].audio[l])


def test_fortotis_k_same_audio_as_gamma():
    pr = F.Programma(synth_piges(), B=3)
    fk = F.FortotisK(pr, workers=2, k_threads=3, n_steps=2)
    out = [fk.get() for _ in range(2)]
    st = fk.stats()
    fk.close()
    g = 10 ** (F.KERDOS_K_DB / 20)
    for bins, pk in out:
        assert bins.shape == (3, F.BINS_CLIP, 84, 3)
        for l in range(3):
            r = F.paragogi(pr.piges, pr.apospasma(pk.step, l))
            c = K.Koxleias()
            ref = c.process(r["audio"] * np.float32(g))[F.BINS_WARM:]
            c.close()
            assert np.array_equal(bins[l], ref)                     # Κ gets the very clip Γ gets
            assert pk.pedia[l] == r["pedio"] and np.array_equal(pk.stoxoi[l]["plithos"], r["stoxoi"]["plithos"])
    assert st["n_get"] == 2


def test_gamma_bins_drop_warmup():
    import torch
    import upsilon7alpha_koxleias_gamma as G
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pr = F.Programma(synth_piges(), B=2)
    f = F.FortotisGamma(pr, inline=True, n_steps=1)
    pk = f.get()
    f.close()
    kg = G.KoxleiasGamma(n_streams=2, block=2400, device=dev)
    b = F.gamma_bins(kg, pk)
    assert tuple(b.shape) == (2, F.BINS_CLIP, 84, 3)
    kg2 = G.KoxleiasGamma(n_streams=2, block=2400, device=dev)
    full = kg2.process(torch.from_numpy(pk.audio))
    assert torch.equal(full[:, F.BINS_WARM:], b)
    # with the womb schedule (Γ only): cutoff of the consuming step
    sch = K.ProgrammaMitras(W=4)
    kgm = G.KoxleiasGamma(n_streams=2, block=2400, device=dev, mitra=True)
    bm = F.gamma_bins(kgm, pk, sch)
    assert kgm.cutoff_hz == sch.cutoff(pk.step) and not torch.equal(bm, b)


def test_parametroi_gamma_gain():
    import upsilon7alpha_koxleias_gamma as G
    p = F.parametroi_gamma()
    assert abs(20 * np.log10(p.gain) - F.KERDOS_G_DB) < 1e-12
    assert p.threshold_db == G.ParametroiGamma().threshold_db           # only the gain differs
    assert F.parametroi_gamma(0.0) == G.ParametroiGamma()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(name, "ok")
