"""
Candidate-site generation and coverage solvers for the Maximal Covering
Location Problem (MCLP), built on top of state.State.

Coverage here is plain binary radius coverage: a demand cell is "covered" if
it is within `state.clinic_radius` of ANY open clinic (existing + newly
chosen). This matches the core MCLP formulation in the project proposal.
State's capacity-based coverage is a separate extension layered on top of
State itself for sensitivity analysis -- these solvers don't use it, by
design, so the core greedy/exact comparison stays on the simpler,
reproducible uncapacitated model.

Coverage is computed with KD-tree radius queries (via State.project), not a
dense pairwise distance matrix -- a dense matrix is O(n_demand * n_sites)
memory, which blows up past a few thousand points on either axis.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from state import State, POPULATION_NODATA


def demand_points(state: State, min_population: float = 1.0):
    """Valid, populated grid cells as (lon, lat, weight) arrays, using
    state.population + state.cell_centers -- the exact grid State already
    uses internally (whatever `resolution` it was built with).
    """
    lon, lat = state.cell_centers
    pop = state.population
    valid = (pop != POPULATION_NODATA) & (pop >= min_population)
    return lon[valid], lat[valid], pop[valid]


def candidate_points(state: State, min_population: float = 1.0, max_candidates: int | None = None):
    """Candidate new-clinic locations: populated grid cells, optionally
    thinned to the `max_candidates` most populous (for tractability -- e.g.
    the exact solver needs a much smaller candidate set than greedy does).
    """
    lon, lat, pop = demand_points(state, min_population=min_population)
    if max_candidates is not None and len(lon) > max_candidates:
        order = np.argsort(-pop)[:max_candidates]
        lon, lat = lon[order], lat[order]
    return lon, lat


class MCLPProblem:
    """Plain (uncapacitated) MCLP instance built from a State.

    Coverage is stored as `candidate_covers`: a list, one entry per candidate
    site, of the demand-point indices within radius of that site (found via
    a KD-tree, same technique State itself uses). This scales to tens of
    thousands of candidates/demand points, unlike a dense coverage matrix.
    """

    def __init__(self, state: State, candidate_lon, candidate_lat, min_population: float = 1.0):
        self.state = state
        self.radius_km = state.clinic_radius
        self.radius_m = self.radius_km * 1000

        self.demand_lon, self.demand_lat, self.demand_weight = demand_points(
            state, min_population=min_population
        )
        self.candidate_lon = np.asarray(candidate_lon, dtype=float)
        self.candidate_lat = np.asarray(candidate_lat, dtype=float)
        self.n_demand = len(self.demand_lon)
        self.n_candidates = len(self.candidate_lon)
        self.total_population = float(self.demand_weight.sum())

        demand_x, demand_y = state.project(self.demand_lon, self.demand_lat)
        demand_xy = np.column_stack((demand_x, demand_y))
        self._demand_tree = cKDTree(demand_xy)

        cand_x, cand_y = state.project(self.candidate_lon, self.candidate_lat)
        cand_xy = np.column_stack((cand_x, cand_y))
        # For each candidate, which demand indices are within radius.
        matches = self._demand_tree.query_ball_point(cand_xy, self.radius_m)
        self.candidate_covers = [np.asarray(m, dtype=np.intp) for m in matches]

        existing = np.asarray(state.clinics, dtype=float)
        self.already_covered = np.zeros(self.n_demand, dtype=bool)
        if len(existing):
            ex_x, ex_y = state.project(existing[:, 0], existing[:, 1])
            ex_matches = self._demand_tree.query_ball_point(
                np.column_stack((ex_x, ex_y)), self.radius_m
            )
            for m in ex_matches:
                self.already_covered[m] = True

    def population_covered(self, chosen_idx):
        covered = self.already_covered.copy()
        for j in chosen_idx:
            covered[self.candidate_covers[j]] = True
        return float(self.demand_weight[covered].sum())

    def coverage_fraction(self, chosen_idx):
        return self.population_covered(chosen_idx) / self.total_population

    def dense_coverage_submatrix(self, candidate_indices):
        """Dense (n_demand, len(candidate_indices)) boolean matrix for a
        SMALL subset of candidates -- only safe to call for exact_mclp with
        a small candidate_points(..., max_candidates=...) subset.
        """
        mat = np.zeros((self.n_demand, len(candidate_indices)), dtype=bool)
        for col, j in enumerate(candidate_indices):
            mat[self.candidate_covers[j], col] = True
        return mat


def greedy_max_coverage(problem: MCLPProblem, k: int):
    """Classical baseline: repeatedly add the candidate covering the most
    currently-uncovered population. Has a (1 - 1/e) worst-case approximation
    guarantee relative to the true optimum (submodular maximization).
    """
    covered = problem.already_covered.copy()
    chosen = []
    history = []
    remaining = set(range(problem.n_candidates))

    for step in range(k):
        if not remaining:
            break
        best_j, best_gain = None, -1.0
        for j in remaining:
            idx = problem.candidate_covers[j]
            if len(idx) == 0:
                gain = 0.0
            else:
                uncovered_here = ~covered[idx]
                gain = float(problem.demand_weight[idx][uncovered_here].sum())
            if gain > best_gain:
                best_j, best_gain = j, gain

        chosen.append(best_j)
        remaining.discard(best_j)
        covered[problem.candidate_covers[best_j]] = True
        history.append({
            "step": step + 1,
            "site_idx": best_j,
            "site_lonlat": (float(problem.candidate_lon[best_j]), float(problem.candidate_lat[best_j])),
            "marginal_gain": best_gain,
            "cumulative_population": float(problem.demand_weight[covered].sum()),
        })

    return chosen, history


def exact_mclp(problem: MCLPProblem, k: int, candidate_subset=None, time_limit_s: int = 120):
    """Exact ILP solved with PuLP/CBC. Only use on small candidate sets (a
    few hundred) -- runtime grows fast otherwise. `candidate_subset` (a list
    of indices into problem.candidate_lon/lat) lets you restrict to a small
    slice of a larger problem; defaults to all candidates in `problem`.
    """
    import pulp

    subset = list(range(problem.n_candidates)) if candidate_subset is None else list(candidate_subset)
    n = len(subset)
    cov = problem.dense_coverage_submatrix(subset)  # (n_demand, n)

    prob = pulp.LpProblem("MCLP", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x_{j}", cat="Binary") for j in range(n)]
    y = [pulp.LpVariable(f"y_{i}", cat="Binary") for i in range(problem.n_demand)]

    prob += pulp.lpSum(problem.demand_weight[i] * y[i] for i in range(problem.n_demand))
    prob += pulp.lpSum(x) == min(k, n)

    for i in range(problem.n_demand):
        if problem.already_covered[i]:
            prob += y[i] <= 1
            continue
        covering_js = np.nonzero(cov[i, :])[0]
        if len(covering_js) == 0:
            prob += y[i] <= 0
        else:
            prob += y[i] <= pulp.lpSum(x[j] for j in covering_js)

    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit_s)
    prob.solve(solver)

    chosen_local = [j for j in range(n) if x[j].value() and x[j].value() > 0.5]
    chosen = [subset[j] for j in chosen_local]
    status = pulp.LpStatus[prob.status]
    return chosen, pulp.value(prob.objective), status
