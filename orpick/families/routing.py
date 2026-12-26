"""Routing families: TSP, CVRP, VRPTW.

Canonical solution spaces (what every formulation must emit, checked by `evaluate`):
  TSP   : {"tour":   [0, i, j, ...]}            permutation of all nodes, implicit return to 0
  CVRP  : {"routes": [[0, c, ..., 0], ...]}     each route starts/ends at depot 0
  VRPTW : {"routes": [[0, c, ..., 0], ...]}     + arrival-time feasibility against windows

Distances are integer (rounded Euclidean) and stored as a full matrix in `data["dist"]`
so formulations and the evaluator share identical coefficients (no drift).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from ..core.types import Instance, Sense
from .base import EvalResult, ProblemFamily


def _euclid_matrix(coords: np.ndarray) -> List[List[int]]:
    n = len(coords)
    d = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                d[i][j] = int(round(math.hypot(coords[i][0] - coords[j][0],
                                               coords[i][1] - coords[j][1])))
    return d


class TSPFamily(ProblemFamily):
    name = "tsp"
    domain = "routing"
    default_sense = Sense.MIN

    def generate(self, size: int, seed: int, grid: int = 100, **params: Any) -> Instance:
        rng = np.random.RandomState(seed)
        n = size
        coords = rng.randint(0, grid + 1, size=(n, 2))
        dist = _euclid_matrix(coords)
        gold = {
            "constraints": [
                "each node is entered exactly once",
                "each node is left exactly once",
                "the selected arcs form a single Hamiltonian tour (no subtours)",
            ],
            "objective": "minimize total tour length",
            "sense": "min",
        }
        return Instance(
            family=self.name, template="tsp", size=n, seed=seed, sense=Sense.MIN,
            data={"n": n, "coords": coords.tolist(), "dist": dist, "depot": 0},
            gold=gold, meta={"domain": self.domain, "grid": grid},
        )

    def canonical_keys(self) -> List[str]:
        return ["tour"]

    def evaluate(self, inst: Instance, assignment: Dict[str, Any]) -> EvalResult:
        n = inst.data["n"]
        dist = inst.data["dist"]
        tour = list(assignment.get("tour", []))
        viol: List[str] = []
        if sorted(tour) != list(range(n)):
            viol.append("tour is not a permutation of all nodes")
            return EvalResult(False, None, viol)
        if tour[0] != inst.data["depot"]:
            viol.append("tour does not start at depot")
        obj = 0
        for k in range(n):
            i, j = tour[k], tour[(k + 1) % n]
            obj += dist[i][j]
        return EvalResult(len(viol) == 0, float(obj), viol)


class CVRPFamily(ProblemFamily):
    name = "cvrp"
    domain = "routing"
    default_sense = Sense.MIN

    def generate(self, size: int, seed: int, grid: int = 100, capacity: int = 0,
                 n_vehicles: int = 0, **params: Any) -> Instance:
        rng = np.random.RandomState(seed)
        n = size                      # number of customers (nodes 1..n), depot = 0
        coords = rng.randint(0, grid + 1, size=(n + 1, 2))
        dist = _euclid_matrix(coords)
        demand = rng.randint(1, 10, size=n + 1).tolist()
        demand[0] = 0
        cap = capacity if capacity > 0 else int(max(demand) * 3 + sum(demand) // max(1, n // 3))
        total = sum(demand)
        min_vehicles = int(math.ceil(total / cap))
        k = n_vehicles if n_vehicles > 0 else max(min_vehicles, 2)
        gold = {
            "constraints": [
                "each customer is visited exactly once",
                "each route starts and ends at the depot",
                "the total demand on each route does not exceed vehicle capacity",
                f"at most {k} vehicles (routes) are used",
            ],
            "objective": "minimize total routing distance",
            "sense": "min",
        }
        return Instance(
            family=self.name, template="cvrp", size=n, seed=seed, sense=Sense.MIN,
            data={"n": n, "coords": coords.tolist(), "dist": dist, "demand": demand,
                  "capacity": cap, "n_vehicles": k, "depot": 0},
            gold=gold, meta={"domain": self.domain, "grid": grid},
        )

    def canonical_keys(self) -> List[str]:
        return ["routes"]

    def evaluate(self, inst: Instance, assignment: Dict[str, Any]) -> EvalResult:
        n = inst.data["n"]
        dist = inst.data["dist"]
        demand = inst.data["demand"]
        cap = inst.data["capacity"]
        kmax = inst.data["n_vehicles"]
        routes = assignment.get("routes", [])
        viol: List[str] = []
        visited: List[int] = []
        obj = 0
        used = 0
        for r in routes:
            if not r:
                continue
            if r[0] != 0 or r[-1] != 0:
                viol.append("route does not start/end at depot")
            inner = [c for c in r if c != 0]
            if inner:
                used += 1
            visited.extend(inner)
            load = sum(demand[c] for c in inner)
            if load > cap:
                viol.append(f"route load {load} exceeds capacity {cap}")
            for a, b in zip(r, r[1:]):
                obj += dist[a][b]
        if sorted(visited) != list(range(1, n + 1)):
            viol.append("customers not visited exactly once")
        if used > kmax:
            viol.append(f"uses {used} vehicles > {kmax}")
        return EvalResult(len(viol) == 0, float(obj), viol)


class VRPTWFamily(ProblemFamily):
    name = "vrptw"
    domain = "routing"
    default_sense = Sense.MIN

    def generate(self, size: int, seed: int, grid: int = 100, **params: Any) -> Instance:
        rng = np.random.RandomState(seed)
        n = size
        coords = rng.randint(0, grid + 1, size=(n + 1, 2))
        dist = _euclid_matrix(coords)
        demand = rng.randint(1, 10, size=n + 1).tolist()
        demand[0] = 0
        cap = int(max(demand) * 3 + sum(demand) // max(1, n // 3))
        service = rng.randint(1, 5, size=n + 1).tolist()
        service[0] = 0
        # --- construct a known-feasible plan so the instance is always feasible ---
        customers = list(range(1, n + 1))
        rng.shuffle(customers)
        routes: List[List[int]] = []
        cur: List[int] = []
        load = 0
        for c in customers:
            if load + demand[c] > cap and cur:
                routes.append(cur)
                cur, load = [], 0
            cur.append(c)
            load += demand[c]
        if cur:
            routes.append(cur)
        k = len(routes)
        # arrival times along each constructed route (depart depot at 0)
        arrival = {}
        route_end = []
        for r in routes:
            t = 0.0
            prev = 0
            for c in r:
                t += dist[prev][c]
                arrival[c] = t
                t += service[c]
                prev = c
            route_end.append(t + dist[prev][0])
        horizon = int(max(route_end) + rng.randint(5, 25))
        # time window of each customer contains its constructed arrival time
        tw = [(0, horizon)]
        for c in range(1, n + 1):
            a = arrival[c]
            lo = max(0, int(a - rng.randint(0, 15)))
            hi = min(horizon, int(a + rng.randint(5, 25)))
            tw.append((lo, hi))
        feasible_routes = [[0] + r + [0] for r in routes]
        gold = {
            "constraints": [
                "each customer is visited exactly once",
                "each route starts and ends at the depot",
                "route demand does not exceed vehicle capacity",
                "service at a customer begins within its time window (waiting allowed)",
                "each route returns to the depot within the planning horizon",
            ],
            "objective": "minimize total travel distance",
            "sense": "min",
            "feasible_reference": feasible_routes,     # a known-feasible warm plan
        }
        return Instance(
            family=self.name, template="vrptw", size=n, seed=seed, sense=Sense.MIN,
            data={"n": n, "coords": coords.tolist(), "dist": dist, "demand": demand,
                  "capacity": cap, "service": service, "tw": tw, "horizon": horizon,
                  "n_vehicles": k, "depot": 0},
            gold=gold, meta={"domain": self.domain, "grid": grid},
        )

    def canonical_keys(self) -> List[str]:
        return ["routes"]

    def evaluate(self, inst: Instance, assignment: Dict[str, Any]) -> EvalResult:
        n = inst.data["n"]
        dist = inst.data["dist"]
        demand = inst.data["demand"]
        cap = inst.data["capacity"]
        service = inst.data["service"]
        tw = inst.data["tw"]
        routes = assignment.get("routes", [])
        viol: List[str] = []
        visited: List[int] = []
        obj = 0
        for r in routes:
            if not r:
                continue
            if r[0] != 0 or r[-1] != 0:
                viol.append("route does not start/end at depot")
            inner = [c for c in r if c != 0]
            visited.extend(inner)
            if sum(demand[c] for c in inner) > cap:
                viol.append("capacity exceeded")
            t = 0.0  # depot departure time
            for a, b in zip(r, r[1:]):
                obj += dist[a][b]
                arrive = t + dist[a][b]
                start = max(arrive, tw[b][0])        # wait allowed
                if start > tw[b][1] + 1e-9:
                    viol.append(f"time window violated at node {b}: start {start} > {tw[b][1]}")
                t = start + service[b]
        if sorted(visited) != list(range(1, n + 1)):
            viol.append("customers not visited exactly once")
        return EvalResult(len(viol) == 0, float(obj), viol)


def register_all() -> None:
    TSPFamily().register()
    CVRPFamily().register()
    VRPTWFamily().register()
