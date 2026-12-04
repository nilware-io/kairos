# SPDX-License-Identifier: MIT
"""Υ6Φ driver: every pre-registered run in order (runs/2026-12-03/upsilon6phi/prereg.md).

Run the whole thing under `heavy` (one job; it never calls `heavy` itself):
  heavy .venv/bin/python run_upsilon6phi.py STEP --prereg-commit <hash>
STEP = synth (calibrate, pack, check, look-ahead, PC4), phase1 (8 bases + PC1 evals + PC1 gate),
phase2 (all arms), eval (all evals), compare (decision.json + PC3), extra (seeds 3-4 if PC3 failed),
or all. Finished checkpoints and evals are skipped, so a step can be restarted after a crash.
Add-on (approved 4/12 07:14), never part of `all`: akroatis (Phase 1 base 0, Phase 2 real + gstrat,
listen / subset / hazard evals, then compare_akroatis -> decision_akroatis.json) and compare_akroatis.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import stage_upsilon6phi as S

HERE = Path(__file__).resolve().parent
PY = sys.executable
DATE = "2026-12-03"
OUT = S.out_dir(DATE)            # honours KAIROS_RUNS_UPSILON6PHI, like the stage script
LA_MAX_RATIO = 2.0               # look-ahead gate (prereg)
LA_MIN_REAL_GAIN = 0.01          # below this the real gain is not measurable: gate void, recorded

PHASE1_EPOCHS = 4
PHASE1_BASES = [("main", 0), ("V", 0), ("V", 1), ("without", 0), ("without", 1), ("rotonly", 0),
                ("vcurr", 0), ("vwomb", 0)]
SEEDS = [0, 1, 2]
EXTRA_SEEDS = [3, 4]              # only if PC3 fails (design §8)


def phase2_runs(seeds):
    """(family, arm, base, seed) of every Phase-2 run."""
    r = []
    for s in seeds:
        for arm in ("real", "strat", "shuffled", "gstrat", "dshuf", "planted", "planted_strat", "stratB"):
            r.append(("main", arm, 0, s))
        for b in (0, 1):
            r.append(("V", "real", b, s))
            r.append(("without", "real", b, s))
        for arm in ("strat", "shuffled"):
            r.append(("V", arm, 0, s))
        for fam in ("rotonly", "vcurr", "vwomb"):
            r.append((fam, "real", 0, s))
    return r


def evals(seeds):
    """(ckpt tag, corpus, variant or None, override, reveal) of every eval."""
    e = []
    for fam, arm, b, s in phase2_runs(seeds):
        t = S.p2_tag(fam, arm, b, s)
        if arm in ("planted", "planted_strat"):
            e.append((t, "control_b", "planted", "", "none"))           # PC2
            continue
        if arm == "stratB":
            e.append((t, "control_b", None, "", "none"))                 # PC2′
            continue
        e.append((t, "control_a", None, "", "none"))                     # every test
        if arm in ("strat", "shuffled", "gstrat", "dshuf"):
            e.append((t, "control_a", S.arm_variant(arm, s), "", "none"))  # P*_total (own times)
        if fam == "main" and arm == "strat":
            e.append((t, "control_b", None, "", "none"))                 # PC2′
        if fam == "main" and arm == "real":
            e.append((t, "control_b", None, "", "none"))                 # PC3
        if fam == "V" and arm == "real":
            e.append((t, "control_a", None, "lastdur", "none"))          # H1_beyond_lastdur
            e.append((t, "control_a", None, "rot_off", "none"))          # H3_rotation_off_full
        if fam == "vcurr":
            for rv in ("gamma", "gamma_delta"):                          # descriptive
                e.append((t, "control_a", None, "", rv))
        if fam == "main" and arm == "real" and b == 0:                   # descriptive pathway ablations
            for ov in ("head_pathway", "inject_mean", "inject_off,resid_off", "rot_off", "rot_off@6+7",
                       "pseudo_time", "query_e"):
                e.append((t, "control_a", None, ov, "none"))
    return e


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=HERE, check=True)


def stage(*args):
    run([PY, "stage_upsilon6phi.py", *args])


def tts(*args):
    run([PY, "upsilon6phi_tts.py", *args])


def ev(tag, corpus, var, ov, reveal, pc):
    name = S.eval_tag(tag, corpus, var, ov) + ("" if reveal == "none" else f"__reveal_{reveal}")
    if (OUT / f"eval_{name}.json").exists() and (S.CACHE / "eval" / f"{name}.pt").exists():
        return
    cmd = ["eval", "--ckpt", str(S.ckpt_path(tag)), "--corpus", corpus, "--date", DATE, "--prereg-commit", pc]
    if var:
        cmd += ["--variant", var]
    if ov:
        cmd += ["--override", ov]
    if reveal != "none":
        cmd += ["--reveal", reveal]
    stage(*cmd)


NOISE_SIGMAS = (0.1, 0.2, 0.3, 0.5)  # prereg fallback (= upsilon6phi_tts.NOISE_SIGMAS, checked in the tests)


def noise_name(name, sigma):
    return f"{name}_dn{round(sigma * 100):02d}"


def la_gains(fname, synthetic):
    """(synthetic gain, real gain) of `fname`; it must hold exactly this synthetic corpus and the real
    training pool (the 3/12 dev file held tinystories_train_dev and control_b_lim4 and passed a substring test)."""
    r = json.loads((OUT / fname).read_text())
    cell = lambda k: r[k]["bin25ms"]["word-internal next phone"]["gain"]
    return cell("synthetic:" + synthetic), cell("real:corpus train")


def la_has(fname, synthetic):
    f = OUT / fname
    return f.exists() and {"synthetic:" + synthetic, "real:corpus train"} <= set(json.loads(f.read_text()))


def synthetic(split):
    """Synthetic corpus name for Phase 1 / replay: with duration noise if the look-ahead gate chose it."""
    g = json.loads((OUT / "gate_lookahead.json").read_text())
    s = g.get("noise_sigma")
    return noise_name(f"tinystories_{split}", s) if s else f"tinystories_{split}"


def lookahead_gate():
    """R_la = synthetic / real gain (word-internal next phone, 25 ms bins). Real corpus: the training pool
    (26k documents), so both estimates use large samples. On failure the pre-registered fallback runs here:
    the smallest sigma in NOISE_SIGMAS with R_la <= 2 (else 0.5), on tinystories_train and _valid."""
    gs, gr = la_gains("lookahead_tts.json", "tinystories_train")
    g = {"synthetic_gain": gs, "real_gain": gr, "max_ratio": LA_MAX_RATIO, "min_real_gain": LA_MIN_REAL_GAIN,
         "noise_sigma": None}
    if gr < LA_MIN_REAL_GAIN:
        g.update(ratio=None, passes=None, note="real gain not measurable: void, recorded; no noise added")
    else:
        g.update(ratio=gs / gr, passes=gs / gr <= LA_MAX_RATIO)
    if g["passes"] is False:
        cands, chosen = [], None
        for s in NOISE_SIGMAS:
            nm = noise_name("tinystories_train", s)
            tts("durnoise", "--synthetic", "tinystories_train", "--sigma", str(s))
            f = f"lookahead_tts_dn{round(s * 100):02d}.json"
            if not la_has(f, nm):
                tts("lookahead", "--synthetic", nm, "--real-corpus", "train", "--date", DATE, "--out", f)
            gs2, gr2 = la_gains(f, nm)
            cands.append({"sigma": s, "synthetic_gain": gs2, "real_gain": gr2, "ratio": gs2 / gr2})
            if gs2 / gr2 <= LA_MAX_RATIO:
                chosen = s
                break
        g.update(noise_candidates=cands, noise_sigma=chosen or NOISE_SIGMAS[-1],
                 passes_after_noise=chosen is not None,
                 note="failed: pre-registered duration noise" + ("" if chosen else "; no sigma reached 2: 0.5, recorded"))
        tts("durnoise", "--synthetic", "tinystories_valid", "--sigma", str(g["noise_sigma"]))
        run([PY, "upsilon6phi_data.py", "check", "--corpora",
             *(noise_name(f"tinystories_{x}", g["noise_sigma"]) for x in ("train", "valid"))])
    (OUT / "gate_lookahead.json").write_text(json.dumps(g, indent=1))
    print("look-ahead", json.dumps(g))


def step_synth(a):
    corp = S.CACHE / "corpus"
    if not (S.CACHE / "calib" / "tts.json").exists():
        tts("calibrate", "--real", "train")
    for split in ("train", "valid"):
        if not (corp / f"tinystories_{split}" / "meta.json").exists():
            tts("pack", "--split", split, "--name", f"tinystories_{split}")
    run([PY, "upsilon6phi_data.py", "check", "--corpora", "tinystories_train", "tinystories_valid"])
    if not la_has("lookahead_tts.json", "tinystories_train"):
        tts("lookahead", "--synthetic", "tinystories_train", "--real-corpus", "train", "--date", DATE)
    if not (OUT / "pc4.json").exists():
        tts("pc4", "--real-corpus", "control_b", "--docs", "200", "--workers", "36", "--threads", "1", "--date", DATE)
    lookahead_gate()


def step_phase1(a):
    for fam, s in PHASE1_BASES:
        if not done(S.p1_tag(fam, s)):
            stage("phase1", "--family", fam, "--seed", str(s), "--corpus", synthetic("train"),
                  "--epochs", str(PHASE1_EPOCHS), "--valid", synthetic("valid"), "--valid-docs", "2000",
                  "--date", DATE, "--prereg-commit", a.prereg_commit)
    for fam in S.GATE_TESTS["PC1_liveness"]["families"]:
        for s in (0, 1):
            if (fam, s) in PHASE1_BASES:
                ev(S.p1_tag(fam, s), "control_b", None, "", "none", a.prereg_commit)
                ev(S.p1_tag(fam, s), "control_b", f"gstrat_s{s}", "", "none", a.prereg_commit)
    g = S.gate_pc1("", [0, 1])
    (OUT / "gate_pc1.json").write_text(json.dumps(g, indent=1))
    print("PC1", json.dumps(g))
    if not g["passes"]:
        raise SystemExit("PC1 failed: stop (pre-registered)")


def done(tag):
    return S.ckpt_path(tag).exists() and (OUT / f"record_{tag}.json").exists()


def pc1_allows(a, what):
    """True if PC1 passed. If it failed and --exploratory-pc1 was given (Στεφ, 4/12 16:01, deviations.md §2), the
    run goes on and EXPLORATORY_PC1 is written next to the records; every result after it is exploratory only."""
    g = OUT / "gate_pc1.json"
    if g.exists() and json.loads(g.read_text())["passes"] is True:
        return True
    if getattr(a, "exploratory_pc1", False) and g.exists():
        (OUT / "EXPLORATORY_PC1.json").write_text(json.dumps(EXPLORATORY_PC1, ensure_ascii=False, indent=1))
        print(f"PC1 failed: {what} runs as EXPLORATORY (deviations.md §2)", flush=True)
        return False
    raise SystemExit(f"PC1 has not passed: no {what} (prereg; --exploratory-pc1 to run it as exploratory)")


EXPLORATORY_PC1 = {"exploratory": True, "reason": "PC1_liveness failed (V bases 0, 1: d < 0.02 nat/word)",
                   "decision": "Στεφ, 2026-12-04 16:01 EET: «ας κάνουμε τη φάση 2 διερευνητικά»",
                   "consequence": "no hypothesis is decided by decision.json / decision_akroatis.json; descriptive only",
                   "see": "runs/2026-12-03/upsilon6phi/deviations.md §2"}


def mark_exploratory(name):
    """Stamp a decision file written after a failed PC1 as exploratory (no-op if PC1 passed)."""
    f = OUT / name
    if (OUT / "EXPLORATORY_PC1.json").exists() and f.exists():
        d = json.loads(f.read_text(encoding="utf-8"))
        d["EXPLORATORY_PC1"] = EXPLORATORY_PC1
        f.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def step_phase2(a, seeds=SEEDS):
    pc1_allows(a, "Phase 2")
    for fam, arm, b, s in phase2_runs(seeds):
        if not done(S.p2_tag(fam, arm, b, s)):
            stage("phase2", "--family", fam, "--arm", arm, "--seed", str(s), "--base-seed", str(b),
                  "--corpus", "train", "--replay-corpus", synthetic("train"), "--passes", "3",
                  "--date", DATE, "--prereg-commit", a.prereg_commit)


def step_eval(a, seeds=SEEDS):
    for e in evals(seeds):
        ev(*e, a.prereg_commit)


def step_compare(a, seeds=SEEDS):
    stage("compare", "--date", DATE, "--bases", "0", "1", "--seeds", *map(str, seeds),
          "--prereg-commit", a.prereg_commit)
    mark_exploratory("decision.json")


def pc3_failed():
    d = json.loads((OUT / "decision.json").read_text())
    p = d["results"]["PC3_seed_noise"]["passes"]
    if p is None:
        raise SystemExit("PC3 could not be computed (missing evals)")
    return p is False


def step_extra(a):
    if not pc3_failed():
        print("PC3 passed: no extra seeds")
        return
    seeds = SEEDS + EXTRA_SEEDS
    run([PY, "upsilon6phi_data.py", "variants", "--corpora", "train", "control_b", "control_a",
         "--seeds", *map(str, EXTRA_SEEDS)])
    run([PY, "upsilon6phi_data.py", "check", "--corpora", "train", "control_b", "control_a"])
    (OUT / "decision_3seeds.json").write_text((OUT / "decision.json").read_text())   # kept; the 5-seed file decides
    step_phase2(a, seeds)
    step_eval(a, seeds)
    step_compare(a, seeds)


# ---------------------------------------------------------------- akroatis add-on (separate steps)

AKRO_ARMS = S.AKRO_ARMS          # ("real", "gstrat"), base seed 0, seeds SEEDS


def akroatis_evals(seeds):
    """(ckpt tag, listen ms or None, subset ms or None, hazard) on control_a: akroatis at t = T on S_T and at
    t = 0 on S_T, plus (25, 200) for HA1; main and V real (base 0) on every S_T; hazard of V and akroatis real."""
    e = []
    for s in seeds:
        for arm in AKRO_ARMS:
            t = S.p2_tag("akroatis", arm, 0, s)
            for T in S.LISTEN_TS:
                e.append((t, T, None, False))
                if T > 0:
                    e.append((t, 0, T, False))
            e.append((t, S.AKRO_HA1["listen_a"], S.AKRO_HA1["subset"], False))
        for fam in ("main", "V"):
            for T in S.LISTEN_TS:
                e.append((S.p2_tag(fam, "real", 0, s), None, T, False))
        for fam in ("V", "akroatis"):
            e.append((S.p2_tag(fam, "real", 0, s), None, None, True))
    return e


def ev_akro(tag, listen, subset, hazard, pc, corpus="control_a"):
    name = S.eval_tag(tag, corpus, None, "", listen, subset) + ("__hazard" if hazard else "")
    if (OUT / f"eval_{name}.json").exists() and (S.CACHE / "eval" / f"{name}.pt").exists():
        return
    if not S.ckpt_path(tag).exists():
        if not tag.startswith("p2_akroatis_"):      # main / V come from the pre-registered pipeline
            print(f"akroatis: no checkpoint {tag}: eval {name} skipped (compare marks it missing)", flush=True)
            return
        raise SystemExit(f"missing checkpoint {tag}")
    cmd = ["eval", "--ckpt", str(S.ckpt_path(tag)), "--corpus", corpus, "--date", DATE, "--prereg-commit", pc]
    if listen is not None:
        cmd += ["--listen-t", str(listen)]
    if subset is not None:
        cmd += ["--subset-t", str(subset)]
    if hazard:
        cmd += ["--hazard"]
    stage(*cmd)


def step_akroatis(a, seeds=SEEDS):
    pc1_allows(a, "akroatis add-on")
    if not done(S.p1_tag("akroatis", 0)):
        stage("phase1", "--family", "akroatis", "--seed", "0", "--corpus", synthetic("train"),
              "--epochs", str(PHASE1_EPOCHS), "--valid", synthetic("valid"), "--valid-docs", "2000",
              "--date", DATE, "--prereg-commit", a.prereg_commit)
    for s in seeds:
        for arm in AKRO_ARMS:
            if not done(S.p2_tag("akroatis", arm, 0, s)):
                stage("phase2", "--family", "akroatis", "--arm", arm, "--seed", str(s), "--base-seed", "0",
                      "--corpus", "train", "--replay-corpus", synthetic("train"), "--passes", "3",
                      "--date", DATE, "--prereg-commit", a.prereg_commit)
    for e in akroatis_evals(seeds):
        ev_akro(*e, a.prereg_commit)
    step_compare_akroatis(a, seeds)


def step_compare_akroatis(a, seeds=SEEDS):
    stage("compare-akroatis", "--date", DATE, "--seeds", *map(str, seeds), "--prereg-commit", a.prereg_commit)
    mark_exploratory("decision_akroatis.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["synth", "phase1", "phase2", "eval", "compare", "extra", "all",
                                    "akroatis", "compare_akroatis"])
    p.add_argument("--prereg-commit", required=True)
    p.add_argument("--exploratory-pc1", action="store_true",
                   help="go on after a failed PC1; everything after it is exploratory (deviations.md §2)")
    a = p.parse_args()
    steps = {"synth": step_synth, "phase1": step_phase1, "phase2": step_phase2, "eval": step_eval,
             "compare": step_compare, "extra": step_extra}
    addon = {"akroatis": step_akroatis, "compare_akroatis": step_compare_akroatis}     # never in `all`
    if a.step in addon:
        addon[a.step](a)
        return
    for k in (list(steps) if a.step == "all" else [a.step]):
        steps[k](a)


if __name__ == "__main__":
    main()
