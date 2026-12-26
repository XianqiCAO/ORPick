"""Network/planning MIP + LP formulations: assignment, min-cost flow, facility location.

assignment_lp exploits total unimodularity (continuous [0,1] vars give integral optima on
LP backends GLOP/HiGHS); assignment also has a graph-algorithm recipe (Hungarian) and a CP
recipe elsewhere, demonstrating the LP<->network-flow axis (ORPick §6.2).
"""
from __future__ import annotations

from typing import Any, Dict

from ..core.types import Instance, Sense
from .base import BuiltMIP, Formulation, new_mip_solver


class AssignmentLP(Formulation):
    name = "assignment_lp"
    template = "assignment"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n = inst.data["n"]
        cost = inst.data["cost"]
        # continuous [0,1]: TU => integral optimum on LP backends; still valid on MIP backends
        x = {(i, j): s.NumVar(0, 1, f"x_{i}_{j}") for i in range(n) for j in range(n)}
        for i in range(n):
            s.Add(sum(x[i, j] for j in range(n)) == 1)
        for j in range(n):
            s.Add(sum(x[i, j] for i in range(n)) == 1)
        s.Minimize(sum(cost[i][j] * x[i, j] for i in range(n) for j in range(n)))

        def extract() -> Dict[str, Any]:
            assign = [0] * n
            for i in range(n):
                best, bestv = 0, -1.0
                for j in range(n):
                    val = x[i, j].solution_value()
                    if val > bestv:
                        best, bestv = j, val
                assign[i] = best
            return {"assign": assign}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=n * n, n_int=0, n_constraints=2 * n)


class AssignmentBinary(Formulation):
    name = "assignment_mip"
    template = "assignment"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n = inst.data["n"]
        cost = inst.data["cost"]
        x = {(i, j): s.BoolVar(f"x_{i}_{j}") for i in range(n) for j in range(n)}
        for i in range(n):
            s.Add(sum(x[i, j] for j in range(n)) == 1)
        for j in range(n):
            s.Add(sum(x[i, j] for i in range(n)) == 1)
        s.Minimize(sum(cost[i][j] * x[i, j] for i in range(n) for j in range(n)))

        def extract() -> Dict[str, Any]:
            assign = [0] * n
            for i in range(n):
                for j in range(n):
                    if x[i, j].solution_value() > 0.5:
                        assign[i] = j
                        break
            return {"assign": assign}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=n * n, n_int=n * n, n_constraints=2 * n)


class MinCostFlowLP(Formulation):
    name = "mincostflow_lp"
    template = "mincostflow"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        cost = {tuple(map(int, k.split(","))): v for k, v in inst.data["cost"].items()}
        cap = {tuple(map(int, k.split(","))): v for k, v in inst.data["cap"].items()}
        b = {int(k): v for k, v in inst.data["b"].items()}
        nodes = inst.data["nodes"]
        f = {a: s.NumVar(0, cap[a], f"f_{a[0]}_{a[1]}") for a in cost}
        for u in nodes:
            out_arcs = [a for a in cost if a[0] == u]
            in_arcs = [a for a in cost if a[1] == u]
            s.Add(sum(f[a] for a in out_arcs) - sum(f[a] for a in in_arcs) == b.get(u, 0))
        s.Minimize(sum(cost[a] * f[a] for a in cost))

        def extract() -> Dict[str, Any]:
            flow = {}
            for a in cost:
                val = f[a].solution_value()
                if val > 1e-9:
                    flow[f"{a[0]},{a[1]}"] = val
            return {"flow": flow}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=len(f), n_int=0, n_constraints=len(nodes))


class FacilityMIP(Formulation):
    name = "facility_mip"
    template = "facility"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n_cust = inst.data["n_cust"]
        n_fac = inst.data["n_fac"]
        open_cost = inst.data["open_cost"]
        demand = inst.data["demand"]
        capacity = inst.data["capacity"]
        acost = inst.data["assign_cost"]
        yopen = {k: s.BoolVar(f"open_{k}") for k in range(n_fac)}
        x = {(c, k): s.BoolVar(f"x_{c}_{k}") for c in range(n_cust) for k in range(n_fac)}
        for c in range(n_cust):
            s.Add(sum(x[c, k] for k in range(n_fac)) == 1)
        for c in range(n_cust):
            for k in range(n_fac):
                s.Add(x[c, k] <= yopen[k])
        for k in range(n_fac):
            s.Add(sum(demand[c] * x[c, k] for c in range(n_cust)) <= capacity[k] * yopen[k])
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

        return BuiltMIP(s, extract, Sense.MIN, n_vars=len(x) + n_fac,
                        n_int=len(x) + n_fac, n_constraints=n_cust * (n_fac + 1) + n_fac)


def register_all() -> None:
    AssignmentLP().register()
    AssignmentBinary().register()
    MinCostFlowLP().register()
    FacilityMIP().register()
