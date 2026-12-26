"""Routing MIP formulations (built on pywraplp -> SCIP/CBC/HiGHS).

Equivalent formulations for the same semantics (ORPick §6.2 multi-formulation axis):
  TSP  : MTZ (compact, weak LP relaxation)  vs  single-commodity flow (tighter bound)
  CVRP : two-index + commodity-flow capacity/subtour elimination
  VRPTW: CVRP flow + big-M time-window constraints (logical big-M axis, ScoFlow §4.4a pair 3)

Extraction returns canonical solutions (tour / routes) that `evaluate` re-checks.
"""
from __future__ import annotations

from typing import Any, Dict, List

from ..core.types import Instance, Sense
from .base import BuiltMIP, Formulation, new_mip_solver


def _succ_tour(arcs: Dict[int, int], n: int, depot: int) -> List[int]:
    """Follow successor arcs from depot to build a single tour (TSP)."""
    tour = [depot]
    cur = depot
    for _ in range(n - 1):
        nxt = arcs.get(cur)
        if nxt is None or nxt in tour:
            break
        tour.append(nxt)
        cur = nxt
    return tour


def _decompose_routes(arc_set: List[tuple], depot: int) -> List[List[int]]:
    """Flow-decompose a set of used arcs into depot-rooted routes (CVRP/VRPTW)."""
    out: Dict[int, List[int]] = {}
    for a, b in arc_set:
        out.setdefault(a, []).append(b)
    routes = []
    starts = list(out.get(depot, []))
    used_pairs = set()
    for first in starts:
        if (depot, first) in used_pairs:
            continue
        route = [depot, first]
        used_pairs.add((depot, first))
        cur = first
        while cur != depot:
            nxts = out.get(cur, [])
            nxt = None
            for cand in nxts:
                if (cur, cand) not in used_pairs:
                    nxt = cand
                    break
            if nxt is None:
                break
            used_pairs.add((cur, nxt))
            route.append(nxt)
            cur = nxt
        routes.append(route)
    return routes


class TSPMtz(Formulation):
    name = "tsp_mtz"
    template = "tsp"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n = inst.data["n"]
        dist = inst.data["dist"]
        depot = inst.data["depot"]
        x = {(i, j): s.BoolVar(f"x_{i}_{j}") for i in range(n) for j in range(n) if i != j}
        u = {i: s.NumVar(0, n - 1, f"u_{i}") for i in range(1, n)}
        for i in range(n):
            s.Add(sum(x[i, j] for j in range(n) if j != i) == 1)
            s.Add(sum(x[j, i] for j in range(n) if j != i) == 1)
        for i in range(1, n):
            for j in range(1, n):
                if i != j:
                    s.Add(u[i] - u[j] + (n - 1) * x[i, j] <= n - 2)
        s.Minimize(sum(dist[i][j] * x[i, j] for (i, j) in x))

        def extract() -> Dict[str, Any]:
            arcs = {i: j for (i, j) in x if x[i, j].solution_value() > 0.5}
            return {"tour": _succ_tour(arcs, n, depot)}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=len(x) + len(u),
                        n_int=len(x), n_constraints=2 * n + (n - 1) * (n - 2))


class TSPFlow(Formulation):
    name = "tsp_flow"
    template = "tsp"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n = inst.data["n"]
        dist = inst.data["dist"]
        depot = inst.data["depot"]
        x = {(i, j): s.BoolVar(f"x_{i}_{j}") for i in range(n) for j in range(n) if i != j}
        f = {(i, j): s.NumVar(0, n - 1, f"f_{i}_{j}") for i in range(n) for j in range(n) if i != j}
        for i in range(n):
            s.Add(sum(x[i, j] for j in range(n) if j != i) == 1)
            s.Add(sum(x[j, i] for j in range(n) if j != i) == 1)
        # single-commodity flow: depot ships n-1 units, each other node absorbs 1
        for (i, j) in f:
            s.Add(f[i, j] <= (n - 1) * x[i, j])
        for i in range(1, n):
            s.Add(sum(f[j, i] for j in range(n) if j != i)
                  - sum(f[i, j] for j in range(n) if j != i) == 1)
        s.Add(sum(f[depot, j] for j in range(n) if j != depot) == n - 1)
        s.Minimize(sum(dist[i][j] * x[i, j] for (i, j) in x))

        def extract() -> Dict[str, Any]:
            arcs = {i: j for (i, j) in x if x[i, j].solution_value() > 0.5}
            return {"tour": _succ_tour(arcs, n, depot)}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=len(x) + len(f),
                        n_int=len(x), n_constraints=2 * n + len(f) + (n - 1))


class CVRPFlow(Formulation):
    name = "cvrp_flow"
    template = "cvrp"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n = inst.data["n"]            # customers 1..n, depot 0
        N = n + 1
        dist = inst.data["dist"]
        demand = inst.data["demand"]
        cap = inst.data["capacity"]
        k = inst.data["n_vehicles"]
        depot = 0
        nodes = list(range(N))
        x = {(i, j): s.BoolVar(f"x_{i}_{j}") for i in nodes for j in nodes if i != j}
        fvar = {(i, j): s.NumVar(0, cap, f"f_{i}_{j}") for i in nodes for j in nodes if i != j}
        for i in range(1, N):
            s.Add(sum(x[i, j] for j in nodes if j != i) == 1)
            s.Add(sum(x[j, i] for j in nodes if j != i) == 1)
        s.Add(sum(x[depot, j] for j in range(1, N)) <= k)
        s.Add(sum(x[depot, j] for j in range(1, N)) == sum(x[i, depot] for i in range(1, N)))
        for (i, j) in fvar:
            s.Add(fvar[i, j] <= cap * x[i, j])
        # commodity: load delivered to each customer
        for i in range(1, N):
            s.Add(sum(fvar[j, i] for j in nodes if j != i)
                  - sum(fvar[i, j] for j in nodes if j != i) == demand[i])
        s.Minimize(sum(dist[i][j] * x[i, j] for (i, j) in x))

        def extract() -> Dict[str, Any]:
            arc_set = [(i, j) for (i, j) in x if x[i, j].solution_value() > 0.5]
            return {"routes": _decompose_routes(arc_set, depot)}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=len(x) + len(fvar),
                        n_int=len(x), n_constraints=2 * n + 2 + len(fvar) + n)


class VRPTWFlow(Formulation):
    name = "vrptw_flow"
    template = "vrptw"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n = inst.data["n"]
        N = n + 1
        dist = inst.data["dist"]
        demand = inst.data["demand"]
        cap = inst.data["capacity"]
        service = inst.data["service"]
        tw = inst.data["tw"]
        horizon = inst.data["horizon"]
        k = inst.data["n_vehicles"]
        depot = 0
        nodes = list(range(N))
        x = {(i, j): s.BoolVar(f"x_{i}_{j}") for i in nodes for j in nodes if i != j}
        fvar = {(i, j): s.NumVar(0, cap, f"f_{i}_{j}") for i in nodes for j in nodes if i != j}
        t = {i: s.NumVar(tw[i][0], tw[i][1], f"t_{i}") for i in nodes}
        for i in range(1, N):
            s.Add(sum(x[i, j] for j in nodes if j != i) == 1)
            s.Add(sum(x[j, i] for j in nodes if j != i) == 1)
        s.Add(sum(x[depot, j] for j in range(1, N)) <= k)
        s.Add(sum(x[depot, j] for j in range(1, N)) == sum(x[i, depot] for i in range(1, N)))
        for (i, j) in fvar:
            s.Add(fvar[i, j] <= cap * x[i, j])
        for i in range(1, N):
            s.Add(sum(fvar[j, i] for j in nodes if j != i)
                  - sum(fvar[i, j] for j in nodes if j != i) == demand[i])
        # big-M time windows (logical big-M formulation)
        M = horizon + max(max(r) for r in dist) + max(service)
        for (i, j) in x:
            if j == depot:
                # enforce return-to-depot within the depot window (route must finish by horizon)
                if i != depot:
                    s.Add(t[i] + service[i] + dist[i][depot]
                          <= tw[depot][1] + M * (1 - x[i, j]))
                continue
            s.Add(t[j] >= t[i] + service[i] + dist[i][j] - M * (1 - x[i, j]))
        s.Minimize(sum(dist[i][j] * x[i, j] for (i, j) in x))

        def extract() -> Dict[str, Any]:
            arc_set = [(i, j) for (i, j) in x if x[i, j].solution_value() > 0.5]
            return {"routes": _decompose_routes(arc_set, depot)}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=len(x) + len(fvar) + N,
                        n_int=len(x), n_constraints=2 * n + 2 + 2 * len(fvar))


def register_all() -> None:
    TSPMtz().register()
    TSPFlow().register()
    CVRPFlow().register()
    VRPTWFlow().register()
