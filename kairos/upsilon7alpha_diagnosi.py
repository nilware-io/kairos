# SPDX-License-Identifier: MIT
"""Υ7Α Stage 1: descriptive diagnosis of the 'other sounds' domain
(runs/2026-12-06/upsilon7alpha_diagnosi_alloi/prereg.md). Aggregates only.

Per reference onset: local contrast C (dB, augmented audio), hit at the domain's main tolerance,
Scaper SNR (FSD50K), augmentation 8 kHz-chain flag. Plus: FSD50K re-run band-limited to 4 kHz
before augmentation (Δ3), DCASE recall at ±50/100/200 ms (Δ4), DCASE recall vs θ."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import upsilon7alpha_stadio1 as S1

C_EDGES = (-np.inf, 3.0, 6.0, 10.0, 20.0, np.inf)
C_LABELS = ("<3", "3-6", "6-10", "10-20", ">=20")
SNR_EDGES = (-6.0, -3.0, 0.0, 3.0, 6.0001)
PRE_S, GAP_PRE_S, POST_S = 0.200, 0.010, 0.050
MIN_BIN = 30


def antithesi(audio: np.ndarray, t_clip: np.ndarray, fs: int, n_warm: int) -> np.ndarray:
    """C (dB) of onsets at clip times t_clip; audio = warm-up + clip."""
    x2 = np.asarray(audio, np.float64) ** 2
    cs = np.concatenate([[0.0], np.cumsum(x2)])
    def mean(a, b):
        a = np.clip(a, 0, len(x2)); b = np.clip(b, 0, len(x2))
        return (cs[b] - cs[a]) / np.maximum(b - a, 1)
    s = n_warm + np.round(t_clip * fs).astype(np.int64)
    post = mean(s, s + int(POST_S * fs))
    pre = mean(s - int(PRE_S * fs), s - int(GAP_PRE_S * fs))
    eps = 1e-12
    return 10 * np.log10(post + eps) - 10 * np.log10(pre + eps)


def _job_4k(a):
    """Like fortotis._job, but the mix is band-limited to 4 kHz (48k -> 8k -> 48k) before augmentation."""
    import upsilon7alpha_fortotis as F
    import upsilon7alpha_epafxiseis as E
    from scipy.signal import resample_poly
    p = F._PIGES[a.pedio][a.pigi]
    x = p.fortosi(a.stoixeio, a.s0 - F.N_WARM, F.N_SEG)
    x = resample_poly(resample_poly(x, 1, 6), 6, 1)[:F.N_SEG]
    y, e = E.epafxisi_apospasmatos(x, a.clip_id, a.pedio)
    return {"audio": y, "stoxoi": F.stoxoi_plegmatos(p.stoxoi(a.stoixeio), a.s0 / F.FS), "epafxisi": e.gia_json()}


MAX_CLIPS = None                               # smoke test only


def paketa(p, pedio, B, workers, job):
    import concurrent.futures as cf
    import multiprocessing as mp
    import upsilon7alpha_fortotis as F
    clips = S1._clips_of(p, pedio)[:MAX_CLIPS]
    ex = cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver"), initializer=F._init_worker,
                                initargs=({pedio: [p]},))
    try:
        futs = [ex.submit(job, c) for c in clips]
        for k in range(0, len(clips), B):
            yield clips[k:k + B], [futs[i].result() for i in range(k, min(k + B, len(clips)))]
            for i in range(k, min(k + B, len(clips))):
                futs[i] = None
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


def treximo(m, onoma, pedio, p, device, kg, B, workers, job):
    """Model over one set. Returns (SynoloAxio, per-ref attribute dict aligned with S.ref)."""
    import upsilon7alpha_fortotis as F
    col = S1.SyllektisSynolou(onoma, "_")          # "_": no speech-head bookkeeping; set back below
    lo, hi = S1.EDGE_START_BINS * S1.DT_MS / 1000, S1.CLIP_S - S1.EDGE_END_S
    attr = {"C": [], "snr": [], "a8k": []}
    for bi, (clips, rs) in enumerate(paketa(p, pedio, B, workers, job)):
        n = len(rs)
        audio = np.zeros((B, F.N_SEG), np.float32)
        audio[:n] = np.stack([r["audio"] for r in rs])
        kg.reset()
        lam = kg.process(torch.from_numpy(audio).to(device, kg.dtype))[:, F.BINS_WARM:].float()
        gen = torch.Generator(device=device)
        gen.manual_seed(S1.seed_int(f"{S1.SEED_AXIO}:{m.kind}:{m.seed}:{onoma}:{bi}"))
        o = S1.exodoi_axiologisis(m, lam, gen)
        col.add(m, o, [r["stoxoi"] for r in rs], n)
        for c, r in zip(clips, rs):
            t = np.asarray(r["stoxoi"]["enarxeis_s"], np.float64)
            t = t[(t >= lo) & (t < hi)]
            attr["C"].append(antithesi(r["audio"], t, F.FS, F.N_WARM))
            attr["a8k"].append(np.full(len(t), bool(r["epafxisi"]["alysida_8k"])))
            if hasattr(p, "_spec"):
                ev = p._spec(c.stoixeio)["events"]
                on = np.array([e["onset"] for e in ev]) - c.s0 / F.FS
                sn = np.array([e["snr"] for e in ev])
                j = np.abs(on[None, :] - t[:, None]).argmin(1) if len(t) else np.zeros(0, int)
                attr["snr"].append(sn[j] if len(t) else np.zeros(0))
            else:
                attr["snr"].append(np.full(len(t), np.nan))
    col.pedio = pedio
    Sx = col.synolo()
    a = {k: np.concatenate(v) if v else np.zeros(0) for k, v in attr.items()}
    assert len(a["C"]) == len(Sx.ref), (len(a["C"]), len(Sx.ref))
    return Sx, a


def hits(Sx, theta, d, w):
    import upsilon7alpha_metrikes as MT
    est = S1.kratoumena(Sx.chronoi(theta, d), Sx, w)
    ri, _ = MT.antistoixisi(Sx.ref, est, w)
    h = np.zeros(len(Sx.ref), bool)
    h[ri] = True
    return h, len(est)


def ana_kado(h, x, edges, labels):
    out = {}
    for lab, a, b in zip(labels, edges[:-1], edges[1:]):
        k = (x >= a) & (x < b)
        out[lab] = {"n": int(k.sum()), "R": float(h[k].mean()) if k.any() else None}
    return out


def f1(h, n_est):
    tp, nr = int(h.sum()), len(h)
    return 0.0 if nr == 0 or n_est == 0 else 2 * tp / (nr + n_est)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rythmisi", required=True, help="tuning JSON of the same run (θ, δ)")
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-clips", type=int, default=None, help="smoke test: first N clips per set")
    a = ap.parse_args(argv)
    global MAX_CLIPS
    MAX_CLIPS = a.max_clips
    import upsilon7alpha_fortotis as F
    import upsilon7alpha_koxleias_gamma as G
    device = torch.device(a.device)
    sd = torch.load(Path(a.ckpt).expanduser(), map_location=device, weights_only=False)
    assert sd["phase"] == S1.SUP and sd["n_done"] == sd["total"]
    m = S1.Montelo(sd["kind"], sd["seed"]).to(device)
    m.load_state_dict(sd["model"])
    tu = json.loads(Path(a.rythmisi).read_text())["tuning"]
    theta, d = tu["theta"], tu["d"]
    kg = G.KoxleiasGamma(n_streams=a.B, block=2400, device=device, params=F.parametroi_gamma(),
                         graph=device.type == "cuda")
    t0 = time.time()
    rep = {"seed": sd["seed"], "kind": sd["kind"], "theta": theta, "delta_ms": tu["delta_ms"], "sets": {}}
    R = {}
    for onoma, pedio, p in S1.piges_rythmisis():
        Sx, at = treximo(m, onoma, pedio, p, device, kg, a.B, a.workers, F._job)
        w = S1.TOL_TUNE_S[pedio]
        h, ne = hits(Sx, theta, d, w)
        r = {"pedio": pedio, "n_ref": int(len(h)), "R": float(h.mean()), "F": f1(h, ne),
             "C_median_db": float(np.median(at["C"])) if len(h) else None,
             "R_by_C": ana_kado(h, at["C"], C_EDGES, C_LABELS),
             "share_by_C": {k: v["n"] / max(1, len(h)) for k, v in ana_kado(h, at["C"], C_EDGES, C_LABELS).items()},
             "R_by_a8k": {str(b): (float(h[at["a8k"] == b].mean()) if (at["a8k"] == b).any() else None)
                          for b in (False, True)}}
        if pedio == "alloi" and onoma.startswith("fsd50k"):
            r["R_by_scaper_snr"] = ana_kado(h, at["snr"], SNR_EDGES, ("-6..-3", "-3..0", "0..3", "3..6"))
        if onoma.startswith("dcase"):
            r["R_by_window_ms"] = {str(int(ww * 1000)): float(hits(Sx, theta, d, ww)[0].mean())
                                   for ww in (0.05, 0.1, 0.2)}
            r["by_theta"] = {}
            for th in S1.THETA_SNN if m.kind == "snn" else S1.THETA_TWIN:
                hh, nn = hits(Sx, th, d, w)
                r["by_theta"][f"{th:g}"] = {"R": float(hh.mean()), "events_per_onset": nn / max(1, len(hh)),
                                           "F": f1(hh, nn)}
        rep["sets"][onoma] = r
        R[onoma] = (h, at)
        print(onoma, f"R={r['R']:.3f} F={r['F']:.3f}", flush=True)
    # Δ3: FSD50K band-limited to 4 kHz before augmentation
    p = F.PigiScaper("rythmisi")
    Sx, at = treximo(m, "fsd50k_rythmisi", "alloi", p, device, kg, a.B, a.workers, _job_4k)
    h4, ne4 = hits(Sx, theta, d, S1.TOL_TUNE_S["alloi"])
    full = rep["sets"]["fsd50k_rythmisi"]
    rep["D3_fsd50k_4k"] = {"R": float(h4.mean()), "F": f1(h4, ne4), "F_full": full["F"], "D3": full["F"] - f1(h4, ne4),
                           "R_by_C": ana_kado(h4, at["C"], C_EDGES, C_LABELS)}
    # Δ1, Δ2
    rc = full["R_by_C"]
    rep["D1"] = (rc["10-20"]["R"] - rc["<3"]["R"]) if rc["10-20"]["R"] is not None and rc["<3"]["R"] is not None else None
    dc = rep["sets"]["dcase_rythmisi"]
    ok = [k for k in C_LABELS if rc[k]["n"] >= MIN_BIN]
    sh = np.array([dc["share_by_C"][k] for k in ok])
    pred = float((sh / sh.sum() * np.array([rc[k]["R"] for k in ok])).sum()) if sh.sum() > 0 else None
    rep["D2"] = {"R_dcase": dc["R"], "R_pred_from_fsd50k": pred, "rho": dc["R"] / pred if pred else None,
                 "bins_used": ok}
    rep["wall_s"] = time.time() - t0
    rep["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=float).replace(str(Path.home()), "~"))
    print(json.dumps({"D1": rep["D1"], "D2": rep["D2"], "D3": rep["D3_fsd50k_4k"]["D3"],
                      "D4": dc["R_by_window_ms"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
