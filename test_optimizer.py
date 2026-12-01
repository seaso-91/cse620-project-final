import time
from state import State
from optimizer import demand_points, candidate_points, MCLPProblem, greedy_max_coverage, exact_mclp

print("Loading Kano at ~1km resolution (factor=10)...")
state = State("Kano", clinic_radius=2.0, resolution=10)

lon, lat, weight = demand_points(state)
print(f"Demand points: {len(lon)}  total population: {weight.sum():,.0f}")

cand_lon, cand_lat = candidate_points(state)
print(f"Candidate sites: {len(cand_lon)}")

K = 5
problem_full = MCLPProblem(state, cand_lon, cand_lat)

t0 = time.time()
greedy_idx, greedy_hist = greedy_max_coverage(problem_full, K)
t_greedy = time.time() - t0
greedy_cov = problem_full.population_covered(greedy_idx)
print(f"\n[Greedy] k={K} covered={greedy_cov:,.0f} ({problem_full.coverage_fraction(greedy_idx)*100:.2f}%) time={t_greedy:.2f}s")
for h in greedy_hist:
    print(f"  step {h['step']}: +{h['marginal_gain']:,.0f} at {h['site_lonlat']}")

# Exact on a small subset (exact only scales to small candidate sets)
cand_lon_small, cand_lat_small = candidate_points(state, max_candidates=60)
problem_small = MCLPProblem(state, cand_lon_small, cand_lat_small)
greedy_idx_small, _ = greedy_max_coverage(problem_small, K)
exact_idx, exact_obj, status = exact_mclp(problem_small, K, time_limit_s=60)
print(f"\n[Small instance, {problem_small.n_candidates} candidates]")
print(f"  Greedy covered={problem_small.population_covered(greedy_idx_small):,.0f}")
print(f"  Exact  covered={exact_obj:,.0f} status={status}")