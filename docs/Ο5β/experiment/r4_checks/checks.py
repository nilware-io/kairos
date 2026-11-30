"""Recalculate the r4 design examples with Python's standard library."""
import argparse
import cmath
import json
import math
from pathlib import Path
from statistics import NormalDist


ROOT = Path(__file__).resolve().parent
NORMAL = NormalDist()
TIME = 2.0
ESCAPE_RADIUS = 1e12


def derivative(z, omega):
    return (1 + omega * 1j - abs(z) ** 2) * z


def step(z, dt, omega, method):
    if method == "Euler":
        return z + dt * derivative(z, omega)
    if method == "RK4":
        a = derivative(z, omega)
        b = derivative(z + dt * a / 2, omega)
        c = derivative(z + dt * b / 2, omega)
        d = derivative(z + dt * c, omega)
        return z + dt * (a + 2 * b + 2 * c + d) / 6
    # mu=1. The exact scalar flow for s=|z|² is logistic.
    decay = math.exp(-2 * dt)
    scale = 1 / math.sqrt(decay + abs(z) ** 2 * (1 - decay))
    return z * scale * cmath.exp(omega * dt * 1j)


def simulate(frequency, step_ms, method, z0=1+0j):
    omega = math.tau * frequency
    dt = step_ms / 1000
    z = z0
    nsteps = math.ceil(TIME / dt - 1e-12)
    for i in range(nsteps):
        h = min(dt, TIME - i * dt)
        z = step(z, h, omega, method)
        if abs(z) > ESCAPE_RADIUS:
            return {"stopped_at_s": i * dt+h, "reason": "exceeded_radius"}
    amplitude = abs(z) ** 2
    phase_error = cmath.phase(z * cmath.exp(-1j * omega * TIME) / z0)
    return {"final_norm_squared": amplitude,
            "phase_error_wrapped_rad": phase_error if amplitude > 1e-12 else None}


def oscillators():
    inputs = [(6, 1), (6, 10), (40, 1), (40, 4), (40, 10)]
    source = [
        {"Euler": "malformed row; 1.71 appears in split Markdown cells"},
        {"Euler": 8.38, "Euler_phase_rad": 1.49, "RK4": 1.00, "split": 1.00},
        {"Euler": 33.1, "Euler_phase_rad": -1.28, "RK4": 1.00, "split": 1.00},
        {"Euler_escape_s": 0.16, "RK4": 0.04, "split": 1.00},
        {"Euler_escape_s": 0.05, "RK4": 0.00, "split": 1.00},
    ]
    rows = []
    for (hz, dt), old in zip(inputs, source):
        calculated = {name: simulate(hz, dt, name) for name in ("Euler", "RK4", "split")}
        assert abs(calculated["split"]["final_norm_squared"] - 1) < 1e-10
        rows.append({"frequency_hz": hz, "step_ms": dt, "source": old, "calculated": calculated})
    # Include an off-cycle check so the split method is tested beyond |z|=1.
    r0 = 0.7
    exact_sq = 1 / (1 + (1/r0**2 - 1) * math.exp(-2*TIME))
    off_cycle = []
    for dt in (4.2, 2.1, 1.05):
        state = simulate(40, dt, "split", z0=r0)
        assert abs(state["final_norm_squared"] - exact_sq) < 1e-10
        assert abs(state["phase_error_wrapped_rad"]) < 1e-10
        off_cycle.append({"step_ms": dt, **state})
    detuning = math.tau * 4.5 * 0.30
    coupling = 8.5
    return {"source_lines": [385, 400], "initial_amplitude_assumed": 1,
            "mu": 1, "duration_s": TIME, "divergence_radius": ESCAPE_RADIUS,
            "comparisons": rows, "off_cycle_initial_amplitude": r0,
            "off_cycle_norm_squared_exact": exact_sq, "off_cycle_step_refinement": off_cycle,
            "linear_coupling_euler_upper_step_ms": 1000*2/(10*64),
            "frequency_offset_rad_s": detuning, "coupling_per_s": coupling,
            "local_lock_time_s_at_zero_offset": 1/coupling,
            "local_lock_time_s_at_extreme_offset": 1/math.sqrt(coupling**2-detuning**2)}


def risk_thresholds():
    median = 22
    quantiles = {0.95: 33, 0.99: 39}
    sigma_estimates = {str(p): math.log(v/median)/NORMAL.inv_cdf(p) for p,v in quantiles.items()}
    sigma = 0.25
    risk = 0.01
    quoted = [[0.011, 0.015], [0.027, 0.094], [0.23, 1], [0.62, 1], [1, 1]]
    rows = []
    for t, old in zip((0, 10, 20, 25, 28), quoted):
        remaining = 50 - t
        p_late = 0.5 * math.erfc(math.log(remaining/median)/(sigma*math.sqrt(2)))
        rows.append({"elapsed_ms": t, "probability_late": p_late,
                     "threshold_cost_ratios": [2, 10], "source_thresholds": old,
                     "calculated_thresholds": [min(1, risk+ratio*p_late) for ratio in (2,10)]})
    return {"source_lines": [439, 453], "median_ms": median, "assumed_sigma": sigma,
            "sigma_estimates_from_each_rounded_quantile": sigma_estimates,
            "assumed_deep_error_probability": risk,
            "quantiles_under_assumed_sigma_ms": {str(p): median*math.exp(sigma*NORMAL.inv_cdf(p)) for p in quantiles},
            "rows": rows}


def queue_costs():
    arrivals = 200
    service = 120
    budget = service * 5_000_000
    batch_cost = 50
    samples = [(100, 0.9, 0.03), (1000, 11, 0.03), (1755, 20, 0.03), (5000, 62, 0.04)]
    rows = []
    first_over = None
    for tick in range(1, samples[-1][0]+1):
        size = tick * (arrivals-service)
        one_heap_op_pct = batch_cost*math.log2(size)/budget*100
        sort_pct = one_heap_op_pct * size
        if sort_pct > 20 and first_over is None:
            first_over = tick
        for target, sort_old, heap_old in samples:
            if target == tick:
                rows.append({"tick": tick, "queue": size,
                             "source_sort_pct": sort_old, "calculated_sort_pct": sort_pct,
                             "source_heap_pct": heap_old,
                             "heap_pct_two_updates_per_served_event": 2*service*one_heap_op_pct,
                             "heap_pct_arrivals_plus_service_updates": (arrivals+service)*one_heap_op_pct})
    assert first_over == 1755
    return {"source_lines": [458,470], "rows": rows, "operations_per_tick": budget,
            "arrivals_per_tick": arrivals, "services_per_throttled_tick": service,
            "operations_per_comparison": batch_cost,
            "first_tick_sort_pct_strictly_above_20": first_over}


def scheduling():
    rows = []
    for size, mflop, source_small, source_large in (
        (2.5,7.3,[1.4,1.5],[0.1,0.15]), (10,25,[4.8,5.0],[0.5,0.5]),
        (30,67,[10.7,13.4],[1.1,1.3])):
        devices = []
        for rate, (util, deep) in zip((5,50), (source_small,source_large)):
            devices.append({"assumed_rate_gflop_s": rate, "source_utilization_pct": util,
                            "source_deep_ms": deep, "calculated_deep_ms": mflop/rate})
        rows.append({"million_parameters": size, "source_deep_mflop": mflop, "devices": devices})
    return {"source_lines": [511,528], "source_rates_hz": [40,4.5,2.5], "rows": rows,
            "RM_three_periodic_tasks_sufficient_bound": 3 * math.expm1(math.log(2)/3),
            "EDF_implicit_deadlines_bound": 1.0,
            "tier_WCET_available": False, "end_to_end_device_time_measured": False,
            "frame_ms": {"PCM_proposed": 10, "Opus_example": 20, "Mimi_at_12_5_Hz": 1000/12.5},
            "example_deadline_ms": 50}


def decision_examples():
    # Illustrate units and boundaries only; no model, corpus or measured errors.
    mae = [{"baseline_ms": value, "allowed_max_ms": min(100,0.8*value)} for value in (75,125,180)]
    spectra = [[1,0,0,0],[1,1,0,0],[1,1,1,1]]
    ranks = []
    for eigenvalues in spectra:
        ratio = sum(eigenvalues)**2 / sum(x*x for x in eigenvalues)
        ranks.append({"covariance_eigenvalues": eigenvalues, "participation_ratio": ratio,
                      "ratio_over_layer_width": ratio/len(eigenvalues)})
    return {"classification": "constructed arithmetic examples only", "source_lines": [477,484,544,566],
            "dual_MAE_gate": mae, "effective_dimension_examples": ranks,
            "prototype_stages_executed": False}


def numerical_agreement(actual, expected):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and actual.keys()==expected.keys()
                and all(numerical_agreement(actual[k], v) for k,v in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual,list) and len(actual)==len(expected)
                and all(numerical_agreement(a,b) for a,b in zip(actual,expected)))
    if isinstance(expected,float):
        return isinstance(actual,(int,float)) and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12)
    return actual == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write fresh JSON to this file.")
    parser.add_argument("--verify", action="store_true", help="Compare with the packaged numerical results.")
    args = parser.parse_args()
    result = {"edition": "r4", "source": "Καιρός r4.md, 30/11/2026",
              "classification": "synthetic numerical checks and input estimates",
              "N09": oscillators(), "N10": risk_thresholds(), "N11": queue_costs(),
              "N12_N13": scheduling(), "N14_N15": decision_examples()}
    encoded=json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    if args.verify:
        expected = json.loads((ROOT/"results.json").read_text(encoding="utf-8"))
        if not numerical_agreement(result,expected):
            raise SystemExit("Numerical comparison failed.")
        print("Numerical comparison passed for N09–N15.")
    elif not args.output:
        print(encoded,end="")


if __name__ == "__main__":
    main()
