"""Quick capacity-saturation check across candidate states: for each, build
the capacity-aware MCLPProblem at realistic settings (radius=2km,
capacity=15000) and run greedy for a few k values, to see which states are
capacity-bound (saturate at k*capacity, like Kano) vs geography-bound
(served well under the ceiling -- meaning site choice actually matters)."""
import sys, time, os, csv
from state import State
from optimizer import candidate_points, MCLPProblem, greedy_max_coverage

RADIUS = 2.0
CAPACITY = 15000
K_VALUES = [5, 10, 20]

names = sys.argv[1:]
csv_path = "state_sweep_check.csv"
file_exists = os.path.exists(csv_path)
fieldnames = ['state', 'k', 'served', 'ceiling', 'pct_of_ceiling', 'saturated', 'n_candidates', 'runtime_s']

with open(csv_path, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    if not file_exists:
        w.writeheader()
    for name in names:
        try:
            state = State(name, clinic_radius=RADIUS, clinic_capacity=CAPACITY, resolution=10)
            cand_lon, cand_lat = candidate_points(state)
            problem = MCLPProblem(state, cand_lon, cand_lat, clinic_capacity=CAPACITY)
            for k in K_VALUES:
                t0 = time.time()
                chosen, _ = greedy_max_coverage(problem, k)
                served = problem.population_covered(list(chosen))
                dt = time.time() - t0
                ceiling = k * CAPACITY
                pct = 100.0 * served / ceiling if ceiling else 0.0
                row = {'state': name, 'k': k, 'served': round(served), 'ceiling': ceiling,
                       'pct_of_ceiling': round(pct, 1), 'saturated': served >= ceiling - 1e-6,
                       'n_candidates': problem.n_candidates, 'runtime_s': round(dt, 2)}
                w.writerow(row); f.flush(); os.fsync(f.fileno())
                print(f"{name:28s} k={k:3d}  served={served:>10,.0f}  ceiling={ceiling:>8,d}  "
                      f"{pct:5.1f}% of ceiling  sat={row['saturated']}  ({dt:.2f}s)", flush=True)
        except Exception as e:
            print(f"{name:28s} ERROR: {e}", flush=True)
