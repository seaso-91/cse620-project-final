"""
Experiment sweep for the Experimental Analysis section of the report.

Uses the capacity-aware MCLPProblem (optimizer.py) on top of state.State.
IMPORTANT: State must be built with a coarsened `resolution` (default 10,
~1km cells). At native 100m resolution a single state has >1M demand
points, and each capacity-aware fitness evaluation is a linear program over
the full demand set -- several seconds each. At resolution=10 the same
evaluation is ~20-30ms. This is why the GA took ~4 hours on an early run:
it re-evaluates its whole population every generation, and was run without
a resolution argument (native 100m).

Two regimes are run here:

1. MAIN SWEEP (realistic clinic parameters): varies k and R at the
   capacity/radius values actually under discussion for the report
   (clinic_capacity=15000). At k<=20 essentially every candidate state
   saturates at the capacity ceiling (k * clinic_capacity) -- capacity,
   not geography, is the binding constraint at this scale. That's itself
   a reportable finding, not a bug; see run_main_sweep's k grid, which
   now extends to k=100 specifically to surface states that break from
   the ceiling (Kebbi, Bauchi, Gombe, Jigawa, Bayelsa) vs. states that
   stay saturated even at k=100 (Delta, Borno, FCT, Rivers -- Kano too).
   -> results_main_sweep.csv (greedy, full candidate set)
   -> results_main_exact_vs_greedy.csv (small-subset gap check)
   -> results_main_ga.csv (one reference point, all 4 GA methods)

2. STRESS REGIME (small radius, k close to candidate-pool size): forces
   real competition between candidate sites, so greedy/GA solutions
   actually differ. Demonstrates the methods' comparative behavior for
   the "Optimization Methods" / "Experimental Analysis" sections.
   -> results_stress_greedy_vs_ga.csv

Rows are written incrementally (append + flush + fsync after each row),
not collected into memory and written once at the end -- a long run
killed partway by a shell timeout still keeps every row computed so far.
Re-running a stage appends; delete the CSV first for a clean rerun.

Usage: python3 experiment_sweep.py <stage> [state1 state2 ...]
  stage in {all, main, exact, ga, stress}. With no states listed, runs
  the full STATES list below.
"""
from __future__ import annotations
import csv
import os
import time
import numpy as np
from state import State
from optimizer import candidate_points, MCLPProblem, greedy_max_coverage, exact_mclp
from ga_clinic import run_clinic_ga

STATES = ["Kano", "Kebbi", "Bauchi", "Gombe", "Jigawa", "Bayelsa"]  # confirmed with Jack: Kano + 5 states that break from the capacity ceiling by k=100 (r=2km, cap=15000)
RESOLUTION = 10               # ~1km cells -- keeps capacity-aware LP evals fast
CLINIC_CAPACITY = 15000

MAIN_K_VALUES = [5, 10, 20, 30, 50, 100]
MAIN_R_VALUES = [1.5, 2.0, 3.0]
EXACT_SUBSET_SIZE = 60
EXACT_TIME_LIMIT_S = 60
GA_METHODS = ["sga", "sharing", "crowding", "clearing"]
GA_N, GA_G = 40, 60           # keeps each run to ~20-50s at 100 candidates

STRESS_R = 0.5
STRESS_MAX_CANDIDATES = 120
STRESS_K = 100
STRESS_N, STRESS_G = 30, 40


def append_rows(path, rows):
    """Append rows to a CSV, writing the header only if the file is new.
    Flushes and fsyncs after every row so a killed process loses nothing."""
    if not rows:
        return
    file_exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not file_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())


def run_main_sweep(states=None):
    for state_name in (states or STATES):
        for r in MAIN_R_VALUES:
            state = State(state_name, clinic_radius=r, resolution=RESOLUTION,
                          clinic_capacity=CLINIC_CAPACITY)
            cand_lon, cand_lat = candidate_points(state)
            problem = MCLPProblem(state, cand_lon, cand_lat, clinic_capacity=CLINIC_CAPACITY)

            for k in MAIN_K_VALUES:
                if k >= problem.n_candidates:
                    continue
                t0 = time.time()
                chosen_idx, _ = greedy_max_coverage(problem, k)
                greedy_time = time.time() - t0
                served = problem.population_covered(list(chosen_idx))
                ceiling = k * CLINIC_CAPACITY

                row = {
                    "state": state_name, "radius_km": r, "k": k,
                    "n_candidates": problem.n_candidates, "n_demand": problem.n_demand,
                    "total_uncovered_population": problem.total_population,
                    "population_served": served,
                    "capacity_ceiling": ceiling,
                    "saturated": served >= ceiling - 1e-6,
                    "coverage_fraction_of_uncovered": problem.coverage_fraction(list(chosen_idx)),
                    "runtime_s": greedy_time,
                }
                append_rows("results_main_sweep.csv", [row])
                print(f"[main] {state_name} R={r} k={k:>3}  served={served:,.0f}  "
                      f"ceiling={ceiling:,}  saturated={row['saturated']}  time={greedy_time:.2f}s",
                      flush=True)


def run_main_exact_vs_greedy(states=None):
    for state_name in (states or STATES):
        for r in MAIN_R_VALUES:
            state = State(state_name, clinic_radius=r, resolution=RESOLUTION,
                          clinic_capacity=CLINIC_CAPACITY)
            cand_lon, cand_lat = candidate_points(state, max_candidates=EXACT_SUBSET_SIZE)
            problem = MCLPProblem(state, cand_lon, cand_lat, clinic_capacity=CLINIC_CAPACITY)

            for k in MAIN_K_VALUES:
                if k >= problem.n_candidates:
                    continue
                greedy_idx, _ = greedy_max_coverage(problem, k)
                greedy_served = problem.population_covered(list(greedy_idx))

                exact_idx, exact_obj, status = exact_mclp(problem, k, time_limit_s=EXACT_TIME_LIMIT_S)
                gap_pct = 100.0 * (exact_obj - greedy_served) / exact_obj if exact_obj else 0.0

                row = {
                    "state": state_name, "radius_km": r, "k": k,
                    "n_candidates": problem.n_candidates,
                    "greedy_served": greedy_served, "exact_served": exact_obj,
                    "exact_status": status, "gap_pct": gap_pct,
                }
                append_rows("results_main_exact_vs_greedy.csv", [row])
                print(f"[exact] {state_name} R={r} k={k:>3}  greedy={greedy_served:,.0f}  "
                      f"exact={exact_obj:,.0f}  gap={gap_pct:.2f}%", flush=True)


def run_main_ga_reference(r=2.0, k=10, states=None):
    """One reference (R, k) point, all 4 GA methods, vs greedy/exact on the
    same subset. Full grid is too slow (~20-50s per GA run)."""
    for state_name in (states or STATES):
        state = State(state_name, clinic_radius=r, resolution=RESOLUTION,
                      clinic_capacity=CLINIC_CAPACITY)
        cand_lon, cand_lat = candidate_points(state, max_candidates=100)
        problem = MCLPProblem(state, cand_lon, cand_lat, clinic_capacity=CLINIC_CAPACITY)

        greedy_idx, _ = greedy_max_coverage(problem, k)
        greedy_served = problem.population_covered(list(greedy_idx))
        append_rows("results_main_ga.csv", [{"state": state_name, "radius_km": r, "k": k,
                     "method": "greedy", "served": greedy_served, "runtime_s": 0.0,
                     "fitness_evals": None}])

        exact_idx, exact_obj, status = exact_mclp(problem, k, time_limit_s=EXACT_TIME_LIMIT_S)
        append_rows("results_main_ga.csv", [{"state": state_name, "radius_km": r, "k": k,
                     "method": f"exact({status})", "served": exact_obj, "runtime_s": 0.0,
                     "fitness_evals": None}])

        for method in GA_METHODS:
            t0 = time.time()
            result = run_clinic_ga(problem, k=k, method=method, N=GA_N, G=GA_G, seed=42)
            dt = time.time() - t0
            append_rows("results_main_ga.csv", [{"state": state_name, "radius_km": r, "k": k,
                         "method": method, "served": result["best_fitness"], "runtime_s": dt,
                         "fitness_evals": result["fitness_evaluations"]}])
            print(f"[ga-ref] {state_name} R={r} k={k} {method:10s}  "
                  f"served={result['best_fitness']:,.0f}  time={dt:.1f}s", flush=True)


def run_stress_regime(states=None):
    """Small radius + k close to the candidate-pool size: forces real
    competition between sites so greedy and GA solutions actually differ."""
    for state_name in (states or STATES):
        state = State(state_name, clinic_radius=STRESS_R, resolution=RESOLUTION,
                      clinic_capacity=CLINIC_CAPACITY)
        cand_lon, cand_lat = candidate_points(state, max_candidates=STRESS_MAX_CANDIDATES)
        problem = MCLPProblem(state, cand_lon, cand_lat, clinic_capacity=CLINIC_CAPACITY)
        ceiling = STRESS_K * CLINIC_CAPACITY

        t0 = time.time()
        greedy_idx, _ = greedy_max_coverage(problem, STRESS_K)
        greedy_served = problem.population_covered(list(greedy_idx))
        dt = time.time() - t0
        append_rows("results_stress_greedy_vs_ga.csv", [{"state": state_name, "radius_km": STRESS_R,
                     "k": STRESS_K, "method": "greedy", "served": greedy_served, "ceiling": ceiling,
                     "runtime_s": dt, "fitness_evals": None}])
        print(f"[stress] {state_name} greedy k={STRESS_K}  served={greedy_served:,.0f}  "
              f"ceiling={ceiling:,}  time={dt:.1f}s", flush=True)

        for method in GA_METHODS:
            t0 = time.time()
            result = run_clinic_ga(problem, k=STRESS_K, method=method, N=STRESS_N, G=STRESS_G, seed=42)
            dt = time.time() - t0
            append_rows("results_stress_greedy_vs_ga.csv", [{"state": state_name, "radius_km": STRESS_R,
                         "k": STRESS_K, "method": method, "served": result["best_fitness"],
                         "ceiling": ceiling, "runtime_s": dt,
                         "fitness_evals": result["fitness_evaluations"]}])
            print(f"[stress] {state_name} {method:10s} k={STRESS_K}  "
                  f"served={result['best_fitness']:,.0f}  time={dt:.1f}s", flush=True)


if __name__ == "__main__":
    import sys
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    states_arg = sys.argv[2:] if len(sys.argv) > 2 else None
    if stage in ("all", "main"):
        run_main_sweep(states_arg)
    if stage in ("all", "exact"):
        run_main_exact_vs_greedy(states_arg)
    if stage in ("all", "ga"):
        run_main_ga_reference(states=states_arg)
    if stage in ("all", "stress"):
        run_stress_regime(states_arg)
