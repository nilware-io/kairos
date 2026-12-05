# SPDX-License-Identifier: MIT
"""Υ7Α Stage 0 (β) metric tests. Run: python test_upsilon7alpha_metrikes.py [--quick]

M1 TP/P/R/F equal mir_eval.onset.f_measure (and match_events) at 5/20/25/50 ms on
   random sets, half of them on a 1 ms grid (ties exactly at the window edge);
M2 the matching has maximum cardinality and minimum total |error| (brute force,
   scipy linear_sum_assignment); M3 artificially corrupted onsets (jitter,
   deletions, insertions) give the expected F and timing statistics;
M4 R-value equals the vqwordseg formula; M5 empty-list conventions;
M6 pooling (micro/macro);
M7 the 5 ms target (`stoxos_5ms`): latency estimated on a different set and
   recovered (12 ms, and 30 ms beyond the 24 ms limit), judged median |error|
   and robust sigma after the shift, F1@5 after vs raw; the same set or
   overlapping ids are refused; a latency that differs between the sets shows
   up as residual error (it is not re-estimated on the judged set).
"""

import math
import sys

import numpy as np

import upsilon7alpha_metrikes as M

QUICK = "--quick" in sys.argv


def _cases(n_cases, seed):
    rng = np.random.default_rng(seed)
    for k in range(n_cases):
        n, m = int(rng.integers(0, 40)), int(rng.integers(0, 40))
        if k % 2:
            ref = np.sort(rng.integers(0, 600, n) * 0.001)
            est = np.sort(rng.integers(0, 600, m) * 0.001)
        else:
            ref = np.sort(rng.random(n) * 0.6)
            est = rng.random(m) * 0.6        # unsorted on purpose
        yield ref, est


def test_m1_mir_eval():
    import mir_eval
    n = 0
    for ref, est in _cases(600 if QUICK else 4000, 1):
        for w in M.WINDOWS_MS:
            d = M.metra(ref, est, windows_ms=(w,))["windows"][f"{w:g}"]
            if len(ref) and len(est):
                me_tp = len(mir_eval.util.match_events(ref, np.sort(est), w / 1000))
                f, p, r = mir_eval.onset.f_measure(ref, np.sort(est), window=w / 1000)
            else:
                me_tp, f, p, r = 0, 0.0, 0.0, 0.0
            assert d["tp"] == me_tp, (d["tp"], me_tp)
            assert (d["f"], d["p"], d["r"]) == (f, p, r) or np.allclose((d["f"], d["p"], d["r"]), (f, p, r), atol=1e-15)
            n += 1
    print(f"M1 ok: {n} comparisons, TP identical to mir_eval")


def test_m2_optimal():
    from scipy.optimize import linear_sum_assignment
    n = 0
    for ref, est in _cases(300 if QUICK else 1500, 2):
        for w in (0.005, 0.02, 0.05):
            ri, ei = M.antistoixisi(ref, est, w)
            if len(ref) == 0 or len(est) == 0:
                assert len(ri) == 0
                continue
            assert len(set(ri.tolist())) == len(ri) and len(set(ei.tolist())) == len(ei)
            assert np.all((ref[ri] >= est[ei] - w) & (ref[ri] <= est[ei] + w))
            hit = (ref[:, None] >= est[None, :] - w) & (ref[:, None] <= est[None, :] + w)
            C = np.where(hit, -1e3 + np.abs(ref[:, None] - est[None, :]), 0.0)
            a, b = linear_sum_assignment(C)
            sel = hit[a, b]
            assert sel.sum() == len(ri)
            assert abs(np.abs(ref[a[sel]] - est[b[sel]]).sum() - np.abs(ref[ri] - est[ei]).sum()) < 1e-9
            n += 1
    print(f"M2 ok: {n} cases, maximum cardinality and minimum total error")


def test_m3_corrupted():
    rng = np.random.default_rng(3)
    ref = np.cumsum(rng.uniform(0.2, 0.4, 5000))           # well separated onsets
    for sigma_ms in (2.0, 5.0, 10.0):
        keep = rng.random(len(ref)) >= 0.10                 # 10% deletions
        est = ref[keep] + rng.normal(0, sigma_ms / 1000, keep.sum())
        ins = rng.uniform(0, ref[-1], int(0.10 * len(ref)))  # 10% insertions
        est = np.concatenate([est, ins])
        d = M.metra(ref, est)
        tm = d["timing"]
        # deletions/insertions known; an insertion lands within +-50 ms of a free ref rarely
        r50 = d["windows"]["50"]["r"]
        assert abs(r50 - 0.9) < 0.02, r50
        # timing from matched pairs: dominated by the jittered true pairs
        assert abs(tm["robust_std_ms"] - sigma_ms) / sigma_ms < 0.1, tm
        assert abs(tm["median_abs_ms"] - 0.6745 * sigma_ms) / sigma_ms < 0.1, tm
        # F1@5 for Gaussian jitter: recall about 0.9 * P(|N| <= 5 ms)
        exp_r5 = 0.9 * math.erf(5 / sigma_ms / math.sqrt(2))
        assert abs(d["windows"]["5"]["r"] - exp_r5) < 0.03, (d["windows"]["5"]["r"], exp_r5)
        print(f"M3 sigma {sigma_ms} ms: F@5 {d['windows']['5']['f']:.3f} F@20 {d['windows']['20']['f']:.3f} "
              f"F@50 {d['windows']['50']['f']:.3f}; median|e| {tm['median_abs_ms']:.2f} ms, std {tm['std_ms']:.2f} ms, "
              f"robust std {tm['robust_std_ms']:.2f} ms")
    print("M3 ok")


def _vqwordseg_rvalue(precision, recall):
    # Formula as in kamperh/vqwordseg eval_segmentation.py get_os/get_rvalue
    # (commit e58bd0f, MIT), restated for the comparison.
    os_ = -np.inf if precision == 0 else recall / precision - 1
    r1 = np.sqrt((1 - recall) ** 2 + os_ ** 2)
    r2 = (-os_ + recall - 1) / np.sqrt(2)
    return 1 - (np.abs(r1) + np.abs(r2)) / 2


def test_m4_rvalue():
    n = 0
    for ref, est in _cases(500, 4):
        if len(ref) == 0 or len(est) == 0:
            continue
        d = M.metra(ref, est, windows_ms=(20.0,))["windows"]["20"]
        if d["tp"] == 0:
            continue
        assert abs(d["rvalue"] - _vqwordseg_rvalue(d["p"], d["r"])) < 1e-12
        n += 1
    assert M.rvalue(1.0, 10, 10) == 1.0
    print(f"M4 ok: {n} cases")


def test_m5_empty():
    d = M.metra([], [0.1])
    assert d["windows"]["50"]["f"] == 0 and d["windows"]["50"]["fp"] == 1
    d = M.metra([0.1], [])
    assert d["windows"]["50"]["fn"] == 1 and d["timing"]["n"] == 0
    d = M.metra([0.1, 0.2], [0.1499999, 0.25])
    assert d["windows"]["50"]["tp"] == 2
    print("M5 ok")


def test_m6_pool():
    a = M.metra([0.1, 0.5], [0.1, 0.9])
    b = M.metra([0.1], [0.1])
    s = M.synolo([a, b])
    w = s["windows"]["50"]
    assert (w["tp"], w["fp"], w["fn"]) == (2, 1, 1)
    assert abs(w["f_micro"] - 2 / 3) < 1e-12 and abs(w["f_macro"] - 0.75) < 1e-12
    print("M6 ok")


def _detector(seed, n_files, latency_ms, jitter_ms, dele=0.1, ins=0.1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_files):
        ref = np.sort(rng.uniform(0, 30, rng.poisson(8 * 30)))
        ref = ref[np.r_[True, np.diff(ref) >= 0.030]]
        keep = rng.random(len(ref)) >= dele
        est = ref[keep] + latency_ms / 1000 + rng.normal(0, jitter_ms / 1000, keep.sum())
        est = np.sort(np.concatenate([est, rng.uniform(0, 30, int(round(ins * len(ref))))]))
        out.append((ref, est))
    return out


def test_m7_stoxos_5ms():
    tune, judged = _detector(1, 40, 12.0, 2.0), _detector(2, 40, 12.0, 2.0)
    r = M.stoxos_5ms(tune, judged)
    assert abs(r["latency"]["latency_ms"] - 12.0) < 0.2 and r["latency"]["within_limit"], r["latency"]
    t = r["judged"]["timing_after_latency"]
    assert abs(t["median_ms"]) < 0.2 and 1.1 < t["median_abs_ms"] < 1.6 and 1.7 < t["robust_std_ms"] < 2.3, t
    assert r["meets_target"]
    assert r["judged"]["F1@5_after_latency"] > 0.85 and r["judged"]["F1@5_raw"] < 0.1, r["judged"]
    # latency beyond the 24 ms limit: reported against the limit, the 5 ms reading is unaffected
    r = M.stoxos_5ms(_detector(3, 40, 30.0, 2.0), _detector(4, 40, 30.0, 2.0))
    assert abs(r["latency"]["latency_ms"] - 30.0) < 0.2 and not r["latency"]["within_limit"] and r["meets_target"]
    # jitter 6 ms fails the target
    r = M.stoxos_5ms(_detector(5, 40, 12.0, 6.0), _detector(6, 40, 12.0, 6.0))
    assert not r["meets_target"] and r["judged"]["timing_after_latency"]["robust_std_ms"] > 5
    # judged set with another latency: residual stays visible (no re-estimation on the judged set)
    r = M.stoxos_5ms(_detector(7, 40, 12.0, 1.0), _detector(8, 40, 18.0, 1.0))
    assert abs(r["judged"]["residual_median_ms"] - 6.0) < 0.3 and not r["meets_target"]
    # the same set, or overlapping ids, is refused
    for f in (lambda: M.stoxos_5ms(tune, tune), lambda: M.stoxos_5ms(tune, judged, ["a", "b"], ["b", "c"])):
        try:
            f()
            raise AssertionError("accepted")
        except ValueError:
            pass
    print("M7 ok")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all metric tests passed")
