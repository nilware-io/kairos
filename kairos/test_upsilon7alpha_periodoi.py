# SPDX-License-Identifier: MIT
"""Tests of the Σ0 (ι) period check. Run: python test_upsilon7alpha_periodoi.py (CPU, ~6 s, mostly the torch import of stage_upsilon6phi)."""

import json
import os
import tempfile

import upsilon7alpha_periodoi as P

NOW, ONE = P.SCENARIA["now"], P.SCENARIA["1ms"]


def per(name, v, kind="period", grids=("nerve",), status="decided"):
    return P.Periodos(name, v, kind, grids, "test", status=status)


def test_rules():
    # (α) bands of §2.3
    for v in (6.4, 8.0, 9.6, 16.0, 24.0, 40.0, 60.0):
        assert any(s.startswith("α") for s in P.check(per("a", v, grids=()), NOW)["violations"]), v
    assert any(s.startswith("α") for s in P.check(per("a", 2.0, grids=()), ONE)["violations"])
    # (β) decided: ±2% of ONE step. 30 ms = 3 x 10 ms; 67 ms passes on the 4 ms grid (|67 - 68| = 1 > 0.08)
    assert P.check(per("b", 30.0, grids=()), NOW)["violations"]
    assert P.check(per("b", 67.0, grids=()), NOW)["ok"]
    assert not P.check(per("b", 68.07, grids=()), NOW)["ok"] and P.check(per("b", 68.1, grids=()), NOW)["ok"]
    # the literal reading (±2% of k*g) is only a reported variant: there 67 ≈ 17 x 4
    assert any("17 x 4" in s for s in P.check(per("b", 67.0, grids=()), NOW, "literal")["violations"])
    # (β) on the 1 ms grid: a whole number of ms (±0.02 ms) is a multiple, a half ms is not
    assert any("67 x 1" in s for s in P.check(per("b", 67.0, grids=()), ONE)["violations"])
    assert P.check(per("b", 67.5, grids=()), ONE)["ok"] and not P.check(per("b", 67.015, grids=()), ONE)["ok"]
    # (γ) only on grids where the period is sampled
    assert any(s.startswith("γ") for s in P.check(per("g", 7.5, grids=("nerve",)), NOW)["violations"])
    # quantities in steps: discretised on the nerve grid; (β) not against the nerve grid
    r = P.check(per("refractory", 29.0, kind="steps"), NOW)
    assert r["discretised_ms"] == 28.0 and r["ok"]
    assert P.check(per("refractory", 28.0, kind="steps"), ONE)["ok"]
    assert not P.check(per("refractory", 20.0, kind="steps"), NOW)["ok"]       # 2 x 10 ms (§2.3)


def test_table_and_exit():
    res = P.run(P.PERIODOI)
    assert res["failed"] == []
    assert res["rules"]["decided_variant"] == "step"
    lit = {r["name"]: r for r in res["variants"]["step"]["now"]["rows"]}
    assert not lit["y6phi_time_rope_0.05s"]["ok"] and lit["y6phi_time_rope_0.05s"]["exempt"]
    assert not lit["sigma4_rns_modulus_801_ticks"]["ok"]
    bad = [{"name": "bad", "value_ms": 50.0, "kind": "period", "grids": ["lm"], "source": "t"}]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(bad, fh)
    try:
        assert P.main(["--json", fh.name]) == 1
    finally:
        os.unlink(fh.name)
    assert P.main([]) == 0


if __name__ == "__main__":
    test_rules()
    test_table_and_exit()
    print("periodoi tests ok")
