# SPDX-License-Identifier: MIT
"""Υ7Α onset metrics (Stage 0 (β)): strict 1:1 matching, F/P/R, R-value, timing error.

Matching (`antistoixisi`): a reference r and an estimate e may pair iff
    e - w <= r <= e + w          (float64, exactly the predicate of
                                  mir_eval.util._fast_hit_windows)
Each event is used at most once. Among all matchings of maximum cardinality
(the count mir_eval's Hopcroft-Karp returns), the one with the smallest total
|r - e| is chosen, so the timing statistics use the closest consistent pairs.
On a line a crossing pair can always be uncrossed without losing a hit or
increasing the total error, so a monotone dynamic programme is exact; it runs
per connected component of the hit graph.

Metrics per file (`metra`): for each window w in WINDOWS_MS: TP, FP, FN, P, R,
F, R-value (Räsänen et al. 2009; same formula as vqwordseg get_rvalue: OS =
N_est/N_ref - 1); and from the pairs matched at TIMING_WINDOW_MS: signed error
(e - r) median, mean, std (ddof 1), robust std (1.4826 x MAD; the plain std
is inflated by chance pairs, e.g. an insertion near a deleted onset), median
|error|, and the share of |error| <= 5 ms. F1@5 and F1@20 are the F at w = 5 and 20 ms (Στεφ 10:29: 5 ms target).
Empty conventions follow mir_eval: if either list is empty, P = R = F = 0.

`synolo` pools files: TP/FP/FN summed (micro F) and the mean of per-file F
(macro, the MIREX convention), plus pooled timing errors.

The 5 ms target (Στεφ 10:29; reading decided 5/12/2026 15:12), `stoxos_5ms`:
  * a constant detection latency L is estimated (`ektimisi_kathysterisis`) on a
    DIFFERENT set of files (tuning) from the one judged: median signed error
    of the pairs matched within +-LATENCY_WINDOW_MS, iterated (shift, re-match)
    until it settles; the function refuses the same set, or overlapping ids;
  * on the judged set every estimate is shifted by -L, matched again at
    TIMING_WINDOW_MS, and the target is median |error| <= 5 ms AND robust
    sigma (1.4826 x MAD) <= 5 ms;
  * L itself is reported separately and checked against the 24 ms detection
    latency limit (it counts against that limit, not against the 5 ms);
  * F1@5 is reported alongside (after the shift, and raw), with F1@20.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

import numpy as np

WINDOWS_MS = (5.0, 20.0, 25.0, 50.0)
TIMING_WINDOW_MS = 50.0
STOXOS_MS = 5.0                  # timing target (median |error| and robust sigma)
LATENCY_LIMIT_MS = 24.0          # detection latency limit (separate from the 5 ms target)
LATENCY_WINDOW_MS = 50.0         # matching window for the latency estimate


def _hit_ranges(ref: np.ndarray, est: np.ndarray, w: float):
    """For sorted ref/est: per estimate j, refs [lo_j, hi_j) with est_j - w <= ref <= est_j + w."""
    lo = np.searchsorted(ref, est - w, side="left")
    hi = np.searchsorted(ref, est + w, side="right")
    return lo, hi


def antistoixisi(ref, est, window_s: float):
    """Strict 1:1 matching. Returns (ref_idx, est_idx) arrays into the inputs."""
    ref = np.asarray(ref, np.float64).reshape(-1)
    est = np.asarray(est, np.float64).reshape(-1)
    if len(ref) == 0 or len(est) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    ro, eo = np.argsort(ref, kind="stable"), np.argsort(est, kind="stable")
    r, e = ref[ro], est[eo]
    lo, hi = _hit_ranges(r, e, window_s)
    # components: consecutive estimates whose ref ranges overlap (ranges are monotone)
    out_r, out_e = [], []
    j = 0
    m = len(e)
    while j < m:
        if lo[j] >= hi[j]:
            j += 1
            continue
        j0, rmax = j, hi[j]
        j += 1
        while j < m and lo[j] < rmax:
            if hi[j] > lo[j]:
                rmax = max(rmax, hi[j])
            j += 1
        r0 = int(lo[j0])
        pr, pe = _dp(r[r0:rmax], e[j0:j], lo[j0:j] - r0, hi[j0:j] - r0)
        out_r.extend((pr + r0).tolist())
        out_e.extend((pe + j0).tolist())
    out_r, out_e = np.array(out_r, np.int64), np.array(out_e, np.int64)
    return ro[out_r], eo[out_e]


def _dp(r: np.ndarray, e: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """Monotone DP: maximise #pairs, then minimise sum |r - e|. Rows = estimates."""
    n, m = len(r), len(e)
    big = 1.0 + float(np.abs(r[:, None] - e[None, :]).max(initial=0.0)) * (min(n, m) + 1) if n * m < 4_000_000 else None
    if big is None:  # bound without the full outer product
        big = 1.0 + (max(r.max(), e.max()) - min(r.min(), e.min())) * (min(n, m) + 1)
    f = np.zeros(n + 1)               # f[i] = best score using refs[:i] and estimates so far
    take = np.zeros((m, n + 1), bool)  # estimate j paired with ref i-1 at state i
    keep = np.zeros((m, n + 1), np.int32)  # argmax index after cummax
    for j in range(m):
        g = f.copy()
        a, b = int(lo[j]), int(hi[j])
        if b > a:
            cand = f[a:b] + big - np.abs(r[a:b] - e[j])
            better = cand > g[a + 1:b + 1]
            g[a + 1:b + 1] = np.where(better, cand, g[a + 1:b + 1])
            take[j, a + 1:b + 1] = better
        # cummax over i (refs may be skipped), remembering where the max came from
        idx = np.arange(n + 1)
        best_idx = np.maximum.accumulate(np.where(np.r_[True, g[1:] > np.maximum.accumulate(g)[:-1]], idx, 0))
        keep[j] = best_idx
        f = g[best_idx]
    # traceback
    pr, pe = [], []
    i = n
    for j in range(m - 1, -1, -1):
        i = int(keep[j, i])
        if take[j, i]:
            pr.append(i - 1)
            pe.append(j)
            i -= 1
    return np.array(pr[::-1], np.int64), np.array(pe[::-1], np.int64)


def rvalue(recall: float, n_ref: int, n_est: int) -> float:
    if n_ref == 0 or n_est == 0:
        return float("nan")
    os_ = n_est / n_ref - 1.0
    r1 = math.sqrt((1 - recall) ** 2 + os_ ** 2)
    r2 = (-os_ + recall - 1) / math.sqrt(2)
    return 1 - (abs(r1) + abs(r2)) / 2


def _prf(tp: int, n_ref: int, n_est: int):
    if n_ref == 0 or n_est == 0:
        return 0.0, 0.0, 0.0
    p, r = tp / n_est, tp / n_ref
    f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return p, r, f


def timing_stats(err_s: np.ndarray) -> dict:
    e = np.asarray(err_s, np.float64) * 1000.0
    if len(e) == 0:
        return {"n": 0, "median_ms": None, "mean_ms": None, "std_ms": None, "robust_std_ms": None,
                "median_abs_ms": None, "within5_frac": None}
    return {"n": int(len(e)), "median_ms": float(np.median(e)), "mean_ms": float(e.mean()),
            "std_ms": float(e.std(ddof=1)) if len(e) > 1 else None,
            "robust_std_ms": float(1.4826 * np.median(np.abs(e - np.median(e)))),
            "median_abs_ms": float(np.median(np.abs(e))), "within5_frac": float(np.mean(np.abs(e) <= 5.0))}


def metra(ref, est, windows_ms: Iterable[float] = WINDOWS_MS, timing_window_ms: float = TIMING_WINDOW_MS) -> dict:
    ref = np.asarray(ref, np.float64).reshape(-1)
    est = np.asarray(est, np.float64).reshape(-1)
    out = {"n_ref": int(len(ref)), "n_est": int(len(est)), "windows": {}}
    for w in windows_ms:
        ri, ei = antistoixisi(ref, est, w / 1000.0)
        tp = len(ri)
        p, r, f = _prf(tp, len(ref), len(est))
        out["windows"][f"{w:g}"] = {"tp": tp, "fp": len(est) - tp, "fn": len(ref) - tp, "p": p, "r": r, "f": f,
                                    "rvalue": rvalue(r, len(ref), len(est))}
    ri, ei = antistoixisi(ref, est, timing_window_ms / 1000.0)
    err = est[ei] - ref[ri]
    out["timing"] = timing_stats(err)
    out["timing"]["window_ms"] = timing_window_ms
    out["_err_s"] = err
    return out


def synolo(per_file: list) -> dict:
    """Pool per-file `metra` results (micro and macro F, pooled timing)."""
    out = {"n_files": len(per_file), "windows": {}}
    for w in per_file[0]["windows"]:
        tp = sum(d["windows"][w]["tp"] for d in per_file)
        nr = sum(d["n_ref"] for d in per_file)
        ne = sum(d["n_est"] for d in per_file)
        p, r, f = _prf(tp, nr, ne)
        out["windows"][w] = {"tp": tp, "fp": ne - tp, "fn": nr - tp, "p_micro": p, "r_micro": r, "f_micro": f,
                             "f_macro": float(np.mean([d["windows"][w]["f"] for d in per_file])),
                             "rvalue_micro": rvalue(r, nr, ne)}
    out["timing"] = timing_stats(np.concatenate([d["_err_s"] for d in per_file]) if per_file else np.zeros(0))
    return out


def _pairs_err(files, shift_s: float, window_ms: float) -> np.ndarray:
    errs = []
    for ref, est in files:
        ref = np.asarray(ref, np.float64).reshape(-1)
        est = np.asarray(est, np.float64).reshape(-1) - shift_s
        ri, ei = antistoixisi(ref, est, window_ms / 1000.0)
        errs.append(est[ei] - ref[ri])
    return np.concatenate(errs) if errs else np.zeros(0)


def ektimisi_kathysterisis(files, window_ms: float = LATENCY_WINDOW_MS, max_iter: int = 20) -> dict:
    """Constant detection latency (ms) from a tuning set: files = [(ref, est), ...] in seconds.
    Median signed error (est - ref) of matched pairs; iterated with the estimates shifted by the
    current value and re-matched, so a latency near the window edge is centred."""
    L, it = 0.0, 0
    for it in range(1, max_iter + 1):
        e = _pairs_err(files, L, window_ms)
        if len(e) == 0:
            return {"latency_ms": None, "n_pairs": 0, "n_files": len(files), "iterations": it, "window_ms": window_ms}
        new = L + float(np.median(e))
        done = abs(new - L) < 1e-7
        L = new
        if done:
            break
    return {"latency_ms": L * 1000.0, "n_pairs": int(len(e)), "n_files": len(files), "iterations": it,
            "window_ms": window_ms}


def stoxos_5ms(tune, judged, tune_ids=None, judged_ids=None, target_ms: float = STOXOS_MS,
               latency_limit_ms: float = LATENCY_LIMIT_MS) -> dict:
    """The 5 ms target. tune, judged: lists of (ref, est) in seconds, different file sets.
    Latency from `tune`; judged metrics after subtracting it; latency reported separately."""
    if tune is judged:
        raise ValueError("the latency must be estimated on a different set from the one judged")
    if tune_ids is not None and judged_ids is not None and set(tune_ids) & set(judged_ids):
        raise ValueError("tuning and judged sets share files")
    lat = ektimisi_kathysterisis(tune)
    if lat["latency_ms"] is None:
        raise ValueError("no matched pairs in the tuning set")
    L = lat["latency_ms"] / 1000.0
    shifted = [(r, np.asarray(e, np.float64) - L) for r, e in judged]
    corr = synolo([metra(r, e) for r, e in shifted]) if judged else None
    raw = synolo([metra(r, e) for r, e in judged]) if judged else None
    t = corr["timing"] if corr else timing_stats(np.zeros(0))
    meets = (t["n"] > 0 and t["median_abs_ms"] <= target_ms and t["robust_std_ms"] <= target_ms)
    return {"latency": {**lat, "estimated_on": "tuning set (not the judged set)",
                        "limit_ms": latency_limit_ms,
                        "within_limit": bool(lat["latency_ms"] <= latency_limit_ms)},
            "judged": {"n_files": len(judged), "timing_after_latency": t,
                       "residual_median_ms": t["median_ms"],
                       "F1@5_after_latency": corr["windows"]["5"]["f_micro"] if corr else None,
                       "F1@20_after_latency": corr["windows"]["20"]["f_micro"] if corr else None,
                       "F1@5_raw": raw["windows"]["5"]["f_micro"] if raw else None,
                       "F1@20_raw": raw["windows"]["20"]["f_micro"] if raw else None},
            "target_ms": target_ms,
            "meets_target": bool(meets),
            "rule": "median |error| <= target and robust sigma <= target, after subtracting the latency "
                    "estimated on the tuning set; latency counts against the 24 ms limit, not here"}


def gia_json(d: dict) -> dict:
    """Drop private arrays for JSON output."""
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ------------------------------------------------------------------ check run

def elegxos(n_files: int = 200, seed: str = "20261205:upsilon7alpha:metrikes-elegxos") -> dict:
    """Synthetic battery (no audio): music-like onset lists (Poisson, 2-20 per s,
    30 s, merged below 30 ms as in the v2 targets), corrupted like a detector
    (jitter sigma, 10% deletions, 10% insertions, constant bias), scored by our
    matcher and by mir_eval at +-50 ms. Returns per-condition pooled metrics and
    the count of files where TP differs from mir_eval (must be 0)."""
    import mir_eval
    from upsilon7alpha_koxleias import rng_for
    rows = []
    disagree = 0
    for sigma_ms in (2.0, 5.0, 10.0, 15.0):
        for bias_ms in (0.0, 3.0):
            rng = rng_for(f"{seed}:{sigma_ms}:{bias_ms}")
            per = []
            for _ in range(n_files):
                rate = rng.uniform(2, 20)
                ref = np.sort(rng.uniform(0, 30, rng.poisson(rate * 30)))
                if len(ref) > 1:  # merge onsets closer than 30 ms
                    ref = ref[np.r_[True, np.diff(ref) >= 0.030]]
                keep = rng.random(len(ref)) >= 0.10
                est = ref[keep] + rng.normal(bias_ms / 1000, sigma_ms / 1000, keep.sum())
                est = np.sort(np.concatenate([est, rng.uniform(0, 30, int(round(0.10 * len(ref))))]))
                d = metra(ref, est)
                me = len(mir_eval.util.match_events(ref, est, 0.05)) if len(ref) and len(est) else 0
                disagree += int(me != d["windows"]["50"]["tp"])
                per.append(d)
            s = synolo(per)
            rows.append({"sigma_ms": sigma_ms, "bias_ms": bias_ms, "n_files": n_files,
                         "n_ref": int(sum(d["n_ref"] for d in per)),
                         **{f"F@{w}": s["windows"][w]["f_micro"] for w in s["windows"]},
                         **{f"Fmacro@{w}": s["windows"][w]["f_macro"] for w in s["windows"]},
                         "R@20": s["windows"]["20"]["rvalue_micro"], **{f"t_{k}": v for k, v in s["timing"].items()}})
    return {"rows": rows, "files_tp_differs_from_mir_eval_at_50ms": disagree,
            "mir_eval_version": mir_eval.__version__}


if __name__ == "__main__":
    import argparse
    import json
    import time
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["elegxos"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    t0 = time.time()
    res = elegxos(a.n)
    res["wall_s"] = time.time() - t0
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "metrikes_elegxos.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
