# SPDX-License-Identifier: MIT
"""Υ7Α Σ0 (ι): period check of the Nyquist design rule (v3 §2.3).

Reads every time-encoding period defined so far (the `PERIODOI` table below,
or a JSON file with the same fields), discretises each value on the grid it
lives on, and checks rules (α), (β), (γ) of §2.3 against every grid of a
scenario. Exits with status 1 if any non-exempt entry violates a rule.

Rules (v3 §2.3, "near" quantified as ±20% / ±2%):
  (α) period within ±20% of 2 x a grid step: [6.4, 9.6], [16, 24], [40, 60] ms
      for the grids 4/10/25 ms; [1.6, 2.4] ms for the 1 ms grid.
  (β) integer multiple of a grid step g, within ±2% of ONE step: |P - k g| <=
      0.02 g (Στεφ 5/12/2026 15:12; the literal "±2% of k g" forbade every
      period >= 25 steps and is reported only as a variant). For quantities defined in steps
      of the nerve grid (kind "steps") it cannot apply against the nerve
      grid itself and is checked only against the other grids (§2.3).
  (γ) period <= 2 x the step of a grid on which it is sampled.
Kinds: "period" = a periodic encoding (all rules); "steps" = a quantity in
nerve-grid steps that is not a period (refractory, horizons: (β) only, as
§2.3 says for the horizons; the refractory is also checked against (α)
because a refractory locks event trains at that period under constant drive).

Scenarios: "now" = nerve 4 ms, LM 10 ms, Υ6Φ synthetic 25 ms (the grids §2.3
names); "1ms" = the final target nerve grid of 1 ms (Στεφ, 10:33) with the
same LM/synthetic grids. (β) is checked against the 1 ms grid too (Στεφ 15:12);
there it forbids every period within ±0.02 ms of a whole ms. Both scenarios
decide the exit status.
Values in ms after discretisation on the grid they live on.

Sources: the Υ6Φ time-RoPE periods are read from `stage_upsilon6phi.TIME_PERIODS`.
The SNN quantities (refractory, horizons) are literals of v3 §2.3/§2.6 until
the Υ7Α SNN configuration exists; then they must be read from it.

Run: python upsilon7alpha_periodoi.py [--json periods.json] [--out result.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass

from stage_upsilon6phi import TIME_PERIODS

SCENARIA = {
    "now": {"nerve": 4.0, "lm": 10.0, "synthetic": 25.0},
    "1ms": {"nerve": 1.0, "lm": 10.0, "synthetic": 25.0},
}
TOL_ALPHA = 0.20
TOL_BETA = 0.02


@dataclass
class Periodos:
    name: str
    value_ms: float
    kind: str                  # "period" | "steps"
    grids: tuple               # grids (keys of a scenario) on which the quantity is sampled
    source: str
    exempt: str = ""           # reason, if the rule does not apply (reported, not failed)
    status: str = "decided"    # decided | proposal


# Every time period / step quantity of Υ7Α and its neighbours defined so far (5/12/2026).
PERIODOI = [
    # Υ6Φ time-RoPE (frozen models; exempt by §2.3)
    *[Periodos(f"y6phi_time_rope_{p:g}s", p * 1000.0, "period", ("lm", "synthetic"),
               "stage_upsilon6phi.TIME_PERIODS", exempt="frozen Υ6Φ models (§2.3 exception)")
      for p in TIME_PERIODS],
    # Σ2 / Σ3 proposals (section Σ of Ο5δ; each needs its own prereg)
    Periodos("sigma2_fastest_time_period", 67.0, "period", ("lm", "synthetic"), "Ο5δ §Σ2", status="proposal"),
    Periodos("sigma3_slow_time_period", 134_000.0, "period", ("lm", "synthetic"), "Ο5δ §Σ3", status="proposal"),
    # Σ4 / Π7 RNS modulus example (801 ticks of 16 kHz)
    Periodos("sigma4_rns_modulus_801_ticks", 801 / 16.0, "period", ("lm", "synthetic"), "Ο5δ §Σ4 (example)",
             status="proposal"),
    # Υ7Α SNN quantities in ms, discretised on the nerve grid (literals until the SNN config exists)
    Periodos("refractory", 28.0, "steps", ("nerve",), "v3 §2.3, §2.6"),
    Periodos("horizon_1", 4.0, "steps", ("nerve",), "v3 §2.6"),
    Periodos("horizon_2", 12.0, "steps", ("nerve",), "v3 §2.6"),
    Periodos("horizon_3", 28.0, "steps", ("nerve",), "v3 §2.6"),
]


def discretise(value_ms: float, grid_ms: float) -> float:
    """Value after discretisation on a grid (nearest whole number of steps, at least one)."""
    return max(1, round(value_ms / grid_ms)) * grid_ms


def check(p: Periodos, scenario: dict, beta_mode: str = "step", beta_kmax: int | None = None) -> dict:
    """Rules of §2.3 for one entry in one scenario.

    beta_mode "step" (decided, Στεφ 15:12): ±2% of one step g. "literal": ±2%
    of the multiple k*g (the text of §2.3 as first written; for k >= 25 every
    value is within 2% of some multiple). beta_kmax: (β) only for multiples
    k <= beta_kmax; None = all k. "literal" and "kmax10" are reported only."""
    nerve = scenario["nerve"]
    v = discretise(p.value_ms, nerve) if p.kind == "steps" else p.value_ms
    viol = []
    for gname, g in scenario.items():
        lo, hi = 2 * g * (1 - TOL_ALPHA), 2 * g * (1 + TOL_ALPHA)
        if (p.kind == "period" or p.name == "refractory") and lo <= v <= hi:
            viol.append(f"α: {v:g} ms in [{lo:g}, {hi:g}] (2 x {g:g} ms)")
        skip_beta = p.kind == "steps" and gname == "nerve"
        k = round(v / g)
        tol = TOL_BETA * (k * g if beta_mode == "literal" else g)
        if (not skip_beta and k >= 1 and abs(v - k * g) <= tol + 1e-9
                and (beta_kmax is None or k <= beta_kmax)):
            viol.append(f"β: {v:g} ms ≈ {k} x {g:g} ms")
        if p.kind == "period" and gname in p.grids and v <= 2 * g:
            viol.append(f"γ: {v:g} ms <= 2 x {g:g} ms")
    return {"name": p.name, "value_ms": p.value_ms, "discretised_ms": v, "kind": p.kind, "status": p.status,
            "exempt": p.exempt, "violations": viol, "ok": not viol}


def allowed_resonance_periods_ms(lo_ms: float, hi_ms: float, scenario: dict, beta_mode: str = "step",
                                 beta_kmax: int | None = None, step_ms: float = 0.5) -> list:
    """Periods on a `step_ms` raster in [lo, hi] that pass (α), (β), (γ) in the
    scenario, for the adLIF resonance initialisation (v3 §2.6): a continuous
    parameter sampled on the nerve grid only."""
    out = []
    v = math.ceil(lo_ms / step_ms) * step_ms
    while v <= hi_ms + 1e-9:
        r = check(Periodos("x", v, "period", ("nerve",), ""), scenario, beta_mode, beta_kmax)
        if r["ok"]:
            out.append(v)
        v += step_ms
    return out


BETA_VARIANTS = {"step": ("step", None), "literal": ("literal", None), "kmax10": ("literal", 10)}
DECIDED = "step"


def run(periods: list) -> dict:
    """The decided rule ("step") decides the exit status; the other variants are reported."""
    res = {"rules": {"alpha_tol": TOL_ALPHA, "beta_tol": TOL_BETA, "beta_of": "one grid step (Στεφ 5/12 15:12)",
                     "decided_variant": DECIDED}, "variants": {}}
    for vname, (mode, kmax) in BETA_VARIANTS.items():
        out = {}
        for sname, sc in SCENARIA.items():
            out[sname] = {"grids_ms": sc, "rows": [check(p, sc, mode, kmax) for p in periods]}
        res["variants"][vname] = out
    lit = res["variants"][DECIDED]
    res["failed"] = [f"{s}:{r['name']}" for s, d in lit.items() for r in d["rows"]
                     if not r["ok"] and not r["exempt"] and r["status"] == "decided"]
    res["proposal_violations"] = [f"{s}:{r['name']}" for s, d in lit.items() for r in d["rows"]
                                  if not r["ok"] and not r["exempt"] and r["status"] == "proposal"]
    res["adlif_allowed_10_100ms"] = {f"{v}:{s}": allowed_resonance_periods_ms(10, 100, sc, *BETA_VARIANTS[v])
                                     for v in BETA_VARIANTS for s, sc in SCENARIA.items()}
    # share of the continuum [10, 100] ms that passes (0.005 ms raster): the 0.5 ms raster above
    # lands on whole ms half of the time, which the 1 ms grid forbids under (β)
    res["adlif_allowed_share_10_100ms_fine"] = {
        f"{v}:{s}": round(len(allowed_resonance_periods_ms(10, 100, sc, *BETA_VARIANTS[v], step_ms=0.005)) / 18001, 4)
        for v in BETA_VARIANTS for s, sc in SCENARIA.items()}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", help="periods file (list of Periodos fields); default: the built-in table")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    periods = PERIODOI
    if a.json:
        periods = [Periodos(**{**d, "grids": tuple(d["grids"])}) for d in json.load(open(a.json))]
    res = run(periods)
    for vname, var in res["variants"].items():
        print(f"######## (β) variant: {vname}{' (decided rule)' if vname == DECIDED else ' (reported only)'}")
        for sname, sc in var.items():
            print(f"== scenario {sname}: grids {sc['grids_ms']}")
            for r in sc["rows"]:
                tag = "ok" if r["ok"] else ("EXEMPT" if r["exempt"] else ("PROP" if r["status"] == "proposal" else "FAIL"))
                print(f"  {tag:6s} {r['name']:32s} {r['discretised_ms']:>10g} ms  {'; '.join(r['violations'])}")
    for k, v in res["adlif_allowed_10_100ms"].items():
        print(f"adLIF periods allowed in [10, 100] ms (0.5 ms raster), {k}: {len(v)} values" + (f", first {v[:10]}" if v else ""))
    for k, v in res["adlif_allowed_share_10_100ms_fine"].items():
        print(f"adLIF share of [10, 100] ms allowed (0.005 ms raster), {k}: {v:.1%}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    if res["proposal_violations"]:
        print("proposals that violate the decided rule:", ", ".join(res["proposal_violations"]))
    if res["failed"]:
        print("FAILED:", ", ".join(res["failed"]))
        return 1
    print("all decided, non-exempt quantities pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
