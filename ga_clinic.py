"""Genetic algorithms for selecting capacity-constrained clinic locations.

The four methods mirror ga_niching.py: a standard GA, fitness sharing,
deterministic crowding, and clearing. A chromosome is a sorted set of
candidate-site indices of length ``k``. Fitness is the population serviceable
by those sites according to optimizer.MCLPProblem.population_covered().
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from optimizer import MCLPProblem


_METHODS = {"sga", "sharing", "crowding", "clearing"}


def _sus(fitness, n, rng):
    """Stochastic universal sampling of parent indices."""
    fitness = np.clip(np.asarray(fitness, dtype=float), 0.0, None)
    total = fitness.sum()
    if total <= 0:
        return rng.integers(0, len(fitness), n)

    step = total / n
    pointers = rng.uniform(0.0, step) + step * np.arange(n)
    indices = np.searchsorted(np.cumsum(fitness), pointers, side="right")
    indices = np.minimum(indices, len(fitness) - 1)
    rng.shuffle(indices)
    return indices


def _make_child(first, second, n_from_first, k, rng):
    first_order = rng.permutation(first)
    second_order = rng.permutation(second)
    selected = [int(site) for site in first_order[:n_from_first]]
    selected_set = set()
    selected_set.update(selected)

    for site in second_order:
        if len(selected) == k:
            break
        site = int(site)
        if site not in selected_set:
            selected.append(site)
            selected_set.add(site)

    # Fill any slots left by sites shared by both parents.
    if len(selected) < k:
        for site in first_order:
            if len(selected) == k:
                break
            site = int(site)
            if site not in selected_set:
                selected.append(site)
                selected_set.add(site)

    return np.sort(np.asarray(selected, dtype=np.intp))


def _crossover(first, second, k, probability, rng):
    if k == 0 or rng.random() >= probability:
        return first.copy(), second.copy()

    n_from_first = int(rng.integers(0, k + 1))
    child1 = _make_child(first, second, n_from_first, k, rng)
    child2 = _make_child(second, first, k - n_from_first, k, rng)
    return child1, child2


def _mutate(chromosome, n_candidates, probability, rng):
    if not len(chromosome) or n_candidates == len(chromosome):
        return chromosome.copy()

    mutated = chromosome.copy()
    occupied = set(int(site) for site in mutated)
    for position in range(len(mutated)):
        if rng.random() >= probability:
            continue

        old_site = int(mutated[position])
        occupied.remove(old_site)
        new_site = int(rng.integers(0, n_candidates))
        while new_site in occupied:
            new_site = int(rng.integers(0, n_candidates))
        mutated[position] = new_site
        occupied.add(new_site)

    return np.sort(mutated)


def _sharing_fitness(fitness, distances, sigma_km, alpha):
    sharing = np.zeros_like(distances)
    within_niche = distances < sigma_km
    sharing[within_niche] = (
        1.0 - (distances[within_niche] / sigma_km) ** alpha
    )
    niche_counts = sharing.sum(axis=1)
    return np.divide(
        fitness,
        niche_counts,
        out=np.zeros_like(fitness),
        where=niche_counts > 0,
    )


def _cleared_fitness(fitness, distances, sigma_km, kappa):
    order = np.argsort(-fitness)
    adjusted = fitness.copy()
    cleared = np.zeros(len(fitness), dtype=bool)

    for winner in order:
        if cleared[winner] or adjusted[winner] <= 0:
            continue

        members = [
            member
            for member in order
            if member != winner
            and not cleared[member]
            and distances[winner, member] < sigma_km
        ]
        winners = 1
        for member in members:
            if winners < kappa:
                winners += 1
            else:
                adjusted[member] = 0.0
            cleared[member] = True
        cleared[winner] = True

    return adjusted


def run_clinic_ga(
    problem: MCLPProblem,
    k: int,
    method: str = "sga",
    N: int = 100,
    G: int = 200,
    pc: float = 0.9,
    pm: float = 0.01,
    sigma_km: float | None = None,
    alpha: float = 1.0,
    kappa: int = 1,
    seed: int | None = None,
):
    """Run a genetic search for ``k`` new clinic sites.

    Args:
        problem: Capacity-aware clinic-location problem from ``optimizer``.
        k: Number of distinct new clinics in each chromosome.
        method: One of ``"sga"``, ``"sharing"``, ``"crowding"``, or
            ``"clearing"``.
        N: Population size.
        G: Number of generations.
        pc: Crossover probability per parent pair.
        pm: Mutation probability per clinic gene.
        sigma_km: Niche radius measured as mean paired clinic distance in km.
            Defaults to twice the clinic radius, with a 1 km minimum.
        alpha: Fitness-sharing kernel exponent.
        kappa: Number of clearing winners retained per niche.
        seed: Optional random seed.

    Returns:
        A dictionary containing the best site indices and fitness, the final
        population and fitness values, and per-generation fitness history.
    """
    if method not in _METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {sorted(_METHODS)}")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be a non-negative integer.")
    if k < 0 or k > problem.n_candidates:
        raise ValueError("k must be between zero and the number of candidates.")
    if isinstance(N, bool) or not isinstance(N, (int, np.integer)) or N < 2:
        raise ValueError("N must be an integer of at least 2.")
    if isinstance(G, bool) or not isinstance(G, (int, np.integer)) or G < 0:
        raise ValueError("G must be a non-negative integer.")
    if not np.isfinite(pc) or not 0 <= pc <= 1:
        raise ValueError("pc must be between 0 and 1.")
    if not np.isfinite(pm) or not 0 <= pm <= 1:
        raise ValueError("pm must be between 0 and 1.")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive.")
    if isinstance(kappa, bool) or not isinstance(kappa, (int, np.integer)) or kappa < 1:
        raise ValueError("kappa must be a positive integer.")

    if sigma_km is None:
        sigma_km = max(2.0 * problem.radius_km, 1.0)
    if not np.isfinite(sigma_km) or sigma_km <= 0:
        raise ValueError("sigma_km must be positive.")

    rng = np.random.default_rng(seed)
    n_candidates = problem.n_candidates
    population = [
        np.sort(rng.choice(n_candidates, size=k, replace=False).astype(np.intp))
        for _ in range(N)
    ]

    # Cache repeated chromosomes; fitness evaluation solves a capacity-
    # constrained allocation problem.
    fitness_cache = {}

    def fitness_of(chromosome):
        key = tuple(int(site) for site in chromosome)
        if key not in fitness_cache:
            value = float(problem.population_covered(key))
            if not np.isfinite(value):
                raise RuntimeError("Clinic coverage fitness must be finite.")
            fitness_cache[key] = value
        return fitness_cache[key]

    candidate_x, candidate_y = problem.state.project(
        problem.candidate_lon, problem.candidate_lat
    )
    candidate_xy = np.column_stack((candidate_x, candidate_y))
    distance_cache = {}

    def plan_distance(first, second):
        first_key = tuple(int(site) for site in first)
        second_key = tuple(int(site) for site in second)
        key = tuple(sorted((first_key, second_key)))
        if key in distance_cache:
            return distance_cache[key]
        if k == 0:
            distance = 0.0
        else:
            first_xy = candidate_xy[np.asarray(first, dtype=np.intp)]
            second_xy = candidate_xy[np.asarray(second, dtype=np.intp)]
            pairwise = np.linalg.norm(
                first_xy[:, None, :] - second_xy[None, :, :], axis=2
            )
            rows, columns = linear_sum_assignment(pairwise)
            distance = float(pairwise[rows, columns].mean())
        distance_cache[key] = distance
        return distance

    def distance_matrix(current):
        distances = np.zeros((len(current), len(current)), dtype=float)
        for i in range(len(current)):
            for j in range(i + 1, len(current)):
                distances[i, j] = distances[j, i] = plan_distance(
                    current[i], current[j]
                )
        return distances

    def evaluate(current):
        return np.fromiter(
            (fitness_of(chromosome) for chromosome in current),
            dtype=float,
            count=len(current),
        )

    history = {"fmax": [], "favg": [], "fmin": []}
    best_sites = population[0].copy()
    best_fitness = -np.inf

    def record(current, fitness):
        nonlocal best_sites, best_fitness
        best_index = int(np.argmax(fitness))
        history["fmax"].append(float(fitness[best_index]))
        history["favg"].append(float(fitness.mean()))
        history["fmin"].append(float(fitness.min()))
        if fitness[best_index] > best_fitness:
            best_fitness = float(fitness[best_index])
            best_sites = current[best_index].copy()

    fitness = evaluate(population)
    record(population, fitness)

    for _ in range(G):
        if method == "crowding":
            permutation = rng.permutation(N)
            parents = [population[index] for index in permutation]
            parent_fitness = fitness[permutation]
            next_population = [parent.copy() for parent in parents]
            next_fitness = parent_fitness.copy()

            for i in range(0, N - 1, 2):
                parent1, parent2 = parents[i], parents[i + 1]
                child1, child2 = _crossover(parent1, parent2, k, pc, rng)
                child1 = _mutate(child1, n_candidates, pm, rng)
                child2 = _mutate(child2, n_candidates, pm, rng)

                direct_distance = (
                    plan_distance(parent1, child1)
                    + plan_distance(parent2, child2)
                )
                crossed_distance = (
                    plan_distance(parent1, child2)
                    + plan_distance(parent2, child1)
                )
                if crossed_distance < direct_distance:
                    child1, child2 = child2, child1

                for parent_index, child in (
                    (i, child1),
                    (i + 1, child2),
                ):
                    child_fitness = fitness_of(child)
                    if child_fitness > next_fitness[parent_index]:
                        next_population[parent_index] = child
                        next_fitness[parent_index] = child_fitness

            population, fitness = next_population, next_fitness
        else:
            if method == "sga":
                selection_fitness = fitness
            else:
                distances = distance_matrix(population)
                if method == "sharing":
                    selection_fitness = _sharing_fitness(
                        fitness, distances, sigma_km * 1000.0, alpha
                    )
                else:
                    selection_fitness = _cleared_fitness(
                        fitness, distances, sigma_km * 1000.0, int(kappa)
                    )

            parent_indices = _sus(selection_fitness, N, rng)
            parents = [population[index] for index in parent_indices]
            next_population = []
            for i in range(0, N, 2):
                if i + 1 < N:
                    child1, child2 = _crossover(
                        parents[i], parents[i + 1], k, pc, rng
                    )
                    next_population.append(
                        _mutate(child1, n_candidates, pm, rng)
                    )
                    next_population.append(
                        _mutate(child2, n_candidates, pm, rng)
                    )
                else:
                    next_population.append(
                        _mutate(parents[i], n_candidates, pm, rng)
                    )

            population = next_population
            fitness = evaluate(population)

        record(population, fitness)

    return {
        "method": method,
        "best_sites": best_sites,
        "best_fitness": best_fitness,
        "population": np.asarray(population, dtype=np.intp),
        "fitness": fitness.copy(),
        "history": {key: np.asarray(values) for key, values in history.items()},
        "fitness_evaluations": len(fitness_cache),
    }
