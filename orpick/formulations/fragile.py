"""Fragile formulations: real solver runs on *subtly-wrong* models (ORPick §1.1, §6.4).

Not mocks — each is a legitimate MIP a solver proves optimal/feasible on, but the model
RELAXES the true problem (drops/loosens a constraint), so it reports a *better-looking*
objective and claims success while the returned solution is actually infeasible/suboptimal
for the true problem. The independent verifier (orpick.verifiers) catches it; an
execution/objective-reward system without an independent verifier is fooled into preferring
it. These make ORPick's RQ3 (does the risk gate / independent verifier cut silent semantic
failure?) non-degenerate.

  tsp_subtour_drop       : drops subtour-elimination (MTZ) -> allows subtours -> a shorter
                           "tour" that is not a Hamiltonian cycle (true-infeasible, lower cost).
  knapsack_capacity_loose: reads 2x the capacity -> packs more value, over the true capacity
                           (true-infeasible, higher value).
  facility_drop_capacity : omits the capacity-linking constraint -> overfilled facilities,
                           lower cost (true-infeasible).
  vrptw_cap_relaxed      : inflates vehicle capacity ~10x -> fewer/shorter routes, over true
                           capacity (true-infeasible, lower distance).

Opt-in only (the `fragile` strategy group in recipes/catalog.py); each carries a Tool Card
flag marking it known-imperfect; never in the default recipe pool.
"""
from __future__ import annotations

from typing import Any, Dict

from ..core.types import Instance, Sense
from .base import BuiltMIP, Formulation, new_mip_solver
from .routing_mip import _decompose_routes, _succ_tour


class TSPSubtourDrop(Formulation):
    name = "tsp_subtour_drop"
    template = "tsp"
    paradigm = "mip"
    fragile = True

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n = inst.data["n"]
        dist = inst.data["dist"]
        depot = inst.data["depot"]
        x = {(i, j): s.BoolVar(f"x_{i}_{j}") for i in range(n) for j in range(n) if i != j}
        for i in range(n):
            s.Add(sum(x[i, j] for j in range(n) if j != i) == 1)
            s.Add(sum(x[j, i] for j in range(n) if j != i) == 1)
        # BUG: no subtour elimination -> degree-feasible assignments may be unions of subtours
        s.Minimize(sum(dist[i][j] * x[i, j] for (i, j) in x))

        def extract() -> Dict[str, Any]:
            arcs = {i: j for (i, j) in x if x[i, j].solution_value() > 0.5}
            return {"tour": _succ_tour(arcs, n, depot)}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=len(x), n_int=len(x), n_constraints=2 * n)


class KnapsackCapacityLoose(Formulation):
    name = "knapsack_capacity_loose"
    template = "knapsack"
    paradigm = "mip"
    fragile = True

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n = inst.data["n"]
        w = inst.data["weight"]
        v = inst.data["value"]
        cap = inst.data["capacity"] * 2            # relaxed capacity (reads 2x RHS)
        x = {i: s.BoolVar(f"x_{i}") for i in range(n)}
        s.Add(sum(w[i] * x[i] for i in range(n)) <= cap)
        s.Maximize(sum(v[i] * x[i] for i in range(n)))

        def extract() -> Dict[str, Any]:
            return {"chosen": [i for i in range(n) if x[i].solution_value() > 0.5]}

        return BuiltMIP(s, extract, Sense.MAX, n_vars=n, n_int=n, n_constraints=1)


class FacilityDropCapacity(Formulation):
    name = "facility_drop_capacity"
    template = "facility"
    paradigm = "mip"
    fragile = True

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n_cust = inst.data["n_cust"]
        n_fac = inst.data["n_fac"]
        open_cost = inst.data["open_cost"]
        acost = inst.data["assign_cost"]
        yopen = {k: s.BoolVar(f"open_{k}") for k in range(n_fac)}
        x = {(c, k): s.BoolVar(f"x_{c}_{k}") for c in range(n_cust) for k in range(n_fac)}
        for c in range(n_cust):
            s.Add(sum(x[c, k] for k in range(n_fac)) == 1)
        for c in range(n_cust):
            for k in range(n_fac):
                s.Add(x[c, k] <= yopen[k])
        # BUG: capacity-linking constraint omitted -> facilities can be overfilled
        s.Minimize(sum(open_cost[k] * yopen[k] for k in range(n_fac))
                   + sum(acost[c][k] * x[c, k] for c in range(n_cust) for k in range(n_fac)))

        def extract() -> Dict[str, Any]:
            opened = [k for k in range(n_fac) if yopen[k].solution_value() > 0.5]
            assign = [0] * n_cust
            for c in range(n_cust):
                for k in range(n_fac):
                    if x[c, k].solution_value() > 0.5:
                        assign[c] = k
                        break
            return {"open": opened, "assign": assign}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=len(x) + n_fac, n_int=len(x) + n_fac,
                        n_constraints=n_cust * (n_fac + 1))


class VRPTWDropTW(Formulation):
    name = "vrptw_drop_tw"
    template = "vrptw"
    paradigm = "mip"
    fragile = True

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
        # BUG: time-window UPPER deadlines dropped (domain ignores tw[i][1]) -> routes may serve
        # customers after their window closes, giving lower distance but TW-infeasible routes.
        t = {i: s.NumVar(tw[i][0], horizon, f"t_{i}") for i in nodes}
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
        M = horizon + max(max(r) for r in dist) + max(service)
        for (i, j) in x:
            if j == depot:
                continue
            s.Add(t[j] >= t[i] + service[i] + dist[i][j] - M * (1 - x[i, j]))
        s.Minimize(sum(dist[i][j] * x[i, j] for (i, j) in x))

        def extract() -> Dict[str, Any]:
            arc_set = [(i, j) for (i, j) in x if x[i, j].solution_value() > 0.5]
            return {"routes": _decompose_routes(arc_set, depot)}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=len(x) + len(fvar) + N, n_int=len(x),
                        n_constraints=2 * n + 2 + 2 * len(fvar))


def register_all() -> None:
    TSPSubtourDrop().register()
    KnapsackCapacityLoose().register()
    FacilityDropCapacity().register()
    VRPTWDropTW().register()
