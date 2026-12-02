"""Candidate-site generation and capacity-aware coverage solvers for MCLP.

Demand is the population remaining after existing clinics' capacity
allocation. Each selected new clinic can serve up to the fixed capacity
configured on its MCLPProblem, within the clinic radius.

Coverage is stored as candidate-to-demand index lists from KD-tree radius
queries, avoiding a dense demand-by-site matrix for the greedy solver.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from state import State, POPULATION_NODATA, DEFAULT_CLINIC_CAPACITY


def demand_points(state: State, min_population: float = 0.0):
    """Uncovered grid cells as (lon, lat, remaining-population) arrays.

    Requires State.uncovered_population_grid, which should have the same
    shape and cell alignment as State.population.
    """
    lon, lat = state.cell_centers
    pop = state.uncovered_population_grid
    valid = (
        (pop != POPULATION_NODATA)
        & (pop > 0)
        & (pop >= min_population)
    )
    return lon[valid], lat[valid], pop[valid]


def candidate_points(state: State, min_population: float = 1.0, max_candidates: int | None = None):
    """Candidate clinic locations from populated cells of the total grid.

    Optionally keep only the most populous cells for tractability. Candidate
    sites are based on total population, even if a cell currently has no
    uncovered population.
    """
    lon, lat = state.cell_centers
    pop = state.population
    valid = (pop != POPULATION_NODATA) & (pop >= min_population)
    lon, lat, pop = lon[valid], lat[valid], pop[valid]
    if max_candidates is not None and len(lon) > max_candidates:
        order = np.argsort(-pop)[:max_candidates]
        lon, lat = lon[order], lat[order]
    return lon, lat


class MCLPProblem:
    """Capacity-aware MCLP instance built from a State.

    Coverage is stored as `candidate_covers`: a list, one entry per candidate
    site, of the uncovered demand-point indices within radius of that site.
    All newly selected clinics use the same ``clinic_capacity``.
    """

    def __init__(
        self,
        state: State,
        candidate_lon,
        candidate_lat,
        min_population: float = 0.0,
        clinic_capacity: int = DEFAULT_CLINIC_CAPACITY,
    ):
        if (
            isinstance(clinic_capacity, bool)
            or not isinstance(clinic_capacity, (int, np.integer))
            or clinic_capacity < 1
        ):
            raise ValueError("clinic_capacity must be a positive integer.")

        self.state = state
        self.radius_km = state.clinic_radius
        self.radius_m = self.radius_km * 1000
        self.clinic_capacity = int(clinic_capacity)

        self.demand_lon, self.demand_lat, self.demand_weight = demand_points(
            state, min_population=min_population
        )
        self.candidate_lon = np.asarray(candidate_lon, dtype=float)
        self.candidate_lat = np.asarray(candidate_lat, dtype=float)
        self.n_demand = len(self.demand_lon)
        self.n_candidates = len(self.candidate_lon)
        self.total_population = float(self.demand_weight.sum())

        if self.n_demand:
            demand_x, demand_y = state.project(self.demand_lon, self.demand_lat)
            demand_xy = np.column_stack((demand_x, demand_y))
            self._demand_tree = cKDTree(demand_xy)
        else:
            self._demand_tree = None

        if self.n_candidates and self._demand_tree is not None:
            cand_x, cand_y = state.project(self.candidate_lon, self.candidate_lat)
            cand_xy = np.column_stack((cand_x, cand_y))
            matches = self._demand_tree.query_ball_point(cand_xy, self.radius_m)
            self.candidate_covers = [
                np.asarray(m, dtype=np.intp) for m in matches
            ]
        else:
            self.candidate_covers = [
                np.empty(0, dtype=np.intp) for _ in range(self.n_candidates)
            ]

    def population_covered(self, chosen_idx):
        """Maximum uncovered population serviceable by the selected clinics."""
        chosen_idx = list(chosen_idx)
        if not chosen_idx:
            return 0.0

        edge_counts = [len(self.candidate_covers[j]) for j in chosen_idx]
        n_edges = sum(edge_counts)
        if n_edges == 0:
            return 0.0

        edge_sites = np.repeat(np.arange(len(chosen_idx)), edge_counts)
        edge_demand = np.concatenate(
            [self.candidate_covers[j] for j in chosen_idx]
        )
        edge_columns = np.arange(n_edges)
        row_indices = np.concatenate((
            edge_demand,
            self.n_demand + edge_sites,
        ))
        column_indices = np.concatenate((edge_columns, edge_columns))
        constraints = coo_matrix(
            (np.ones(2 * n_edges), (row_indices, column_indices)),
            shape=(self.n_demand + len(chosen_idx), n_edges),
        ).tocsr()
        limits = np.concatenate((
            self.demand_weight,
            np.full(len(chosen_idx), self.clinic_capacity, dtype=float),
        ))
        result = linprog(
            -np.ones(n_edges),
            A_ub=constraints,
            b_ub=limits,
            bounds=(0, None),
            method="highs",
        )
        if not result.success:
            raise RuntimeError(f"Could not calculate clinic service: {result.message}")
        return float(-result.fun)

    def coverage_fraction(self, chosen_idx):
        if self.total_population == 0:
            return 0.0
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
    """Repeatedly add the site with the most currently available nearby people.

    Candidate scoring accounts for clinic capacity. Population served by a
    selected site is provisionally spread proportionally across its reachable
    demand cells; reported coverage is the maximum serviceable population for
    the selected set.
    """
    remaining_population = problem.demand_weight.copy()
    chosen = []
    history = []
    remaining_candidates = set(range(problem.n_candidates))

    for step in range(k):
        if not remaining_candidates:
            break
        best_j, best_gain = None, -1.0
        for j in remaining_candidates:
            idx = problem.candidate_covers[j]
            gain = min(
                problem.clinic_capacity,
                float(remaining_population[idx].sum()),
            ) if len(idx) else 0.0
            if gain > best_gain:
                best_j, best_gain = j, gain

        chosen.append(best_j)
        remaining_candidates.discard(best_j)
        idx = problem.candidate_covers[best_j]
        available = float(remaining_population[idx].sum())
        if available > 0:
            remaining_population[idx] *= max(0.0, 1.0 - best_gain / available)
        cumulative = problem.population_covered(chosen)
        previous = history[-1]["cumulative_population"] if history else 0.0
        history.append({
            "step": step + 1,
            "site_idx": best_j,
            "site_lonlat": (float(problem.candidate_lon[best_j]), float(problem.candidate_lat[best_j])),
            "marginal_gain": cumulative - previous,
            "cumulative_population": cumulative,
        })

    return chosen, history


def exact_mclp(problem: MCLPProblem, k: int, candidate_subset=None, time_limit_s: int = 120):
    """Exact capacity-aware MILP solved with PuLP/CBC.

    Only use on small candidate sets; runtime grows quickly. ``candidate_subset``
    restricts the sites considered to indices into the problem's candidates.
    """
    import pulp

    subset = list(range(problem.n_candidates)) if candidate_subset is None else list(candidate_subset)
    n = len(subset)

    prob = pulp.LpProblem("MCLP", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x_{j}", cat="Binary") for j in range(n)]
    allocations = {}
    allocations_by_demand = [[] for _ in range(problem.n_demand)]
    allocations_by_site = [[] for _ in range(n)]
    for local_j, candidate_j in enumerate(subset):
        for demand_i in problem.candidate_covers[candidate_j]:
            limit = min(
                float(problem.demand_weight[demand_i]),
                float(problem.clinic_capacity),
            )
            allocations[local_j, int(demand_i)] = pulp.LpVariable(
                f"served_{local_j}_{demand_i}",
                lowBound=0,
                upBound=limit,
                cat="Continuous",
            )
            allocations_by_demand[int(demand_i)].append(
                allocations[local_j, int(demand_i)]
            )
            allocations_by_site[local_j].append(
                allocations[local_j, int(demand_i)]
            )

    prob += pulp.lpSum(allocations.values())
    prob += pulp.lpSum(x) == min(k, n)

    for i, demand_allocations in enumerate(allocations_by_demand):
        if demand_allocations:
            prob += pulp.lpSum(demand_allocations) <= float(problem.demand_weight[i])

    for local_j, site_allocations in enumerate(allocations_by_site):
        prob += (
            pulp.lpSum(site_allocations)
            <= problem.clinic_capacity * x[local_j]
        )

    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit_s)
    prob.solve(solver)

    chosen_local = [j for j in range(n) if x[j].value() and x[j].value() > 0.5]
    chosen = [subset[j] for j in chosen_local]
    status = pulp.LpStatus[prob.status]
    return chosen, pulp.value(prob.objective), status
