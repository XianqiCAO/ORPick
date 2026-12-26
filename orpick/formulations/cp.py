"""CP-SAT formulations (OR-Tools CP-SAT) — the CP paradigm of the recipe space.

Covers routing (TSP circuit), scheduling (job-shop interval + no-overlap, the 3rd job-shop
formulation after time-indexed and disjunctive), and selection/network (knapsack, bin
packing, assignment). CP-SAT objectives are integer; all family data are integer.
"""
from __future__ import annotations

from typing import Any, Dict

from ..core.types import Instance, Sense
from .base import BuiltCP, Formulation


class TSPCp(Formulation):
    name = "tsp_cp"
    template = "tsp"
    paradigm = "cp"

    def build_cp(self, inst: Instance) -> BuiltCP:
        from ortools.sat.python import cp_model
        model = cp_model.CpModel()
        n = inst.data["n"]
        dist = inst.data["dist"]
        depot = inst.data["depot"]
        lit = {}
        arcs = []
        for i in range(n):
            for j in range(n):
                if i != j:
                    lit[i, j] = model.NewBoolVar(f"arc_{i}_{j}")
                    arcs.append((i, j, lit[i, j]))
        model.AddCircuit(arcs)
        model.Minimize(sum(dist[i][j] * lit[i, j] for (i, j) in lit))

        def extract(solver) -> Dict[str, Any]:
            succ = {i: j for (i, j) in lit if solver.Value(lit[i, j]) == 1}
            tour = [depot]
            cur = depot
            for _ in range(n - 1):
                nxt = succ.get(cur)
                if nxt is None or nxt in tour:
                    break
                tour.append(nxt)
                cur = nxt
            return {"tour": tour}

        return BuiltCP(model, extract, Sense.MIN, n_vars=len(lit), n_constraints=1)


class JobShopCpInterval(Formulation):
    name = "jobshop_cpinterval"
    template = "jobshop"
    paradigm = "cp"

    def build_cp(self, inst: Instance) -> BuiltCP:
        from ortools.sat.python import cp_model
        model = cp_model.CpModel()
        n = inst.data["n_jobs"]
        m = inst.data["n_machines"]
        machine = inst.data["machine"]
        proc = inst.data["proc"]
        H = sum(sum(row) for row in proc)
        starts = {}
        ends = {}
        intervals_by_machine: Dict[int, list] = {k: [] for k in range(m)}
        for j in range(n):
            for o in range(m):
                p = proc[j][o]
                st = model.NewIntVar(0, H, f"s_{j}_{o}")
                en = model.NewIntVar(0, H, f"e_{j}_{o}")
                iv = model.NewIntervalVar(st, p, en, f"iv_{j}_{o}")
                starts[j, o] = st
                ends[j, o] = en
                intervals_by_machine[machine[j][o]].append(iv)
            for o in range(1, m):
                model.Add(starts[j, o] >= ends[j, o - 1])
        for mc in range(m):
            model.AddNoOverlap(intervals_by_machine[mc])
        makespan = model.NewIntVar(0, H, "makespan")
        model.AddMaxEquality(makespan, [ends[j, m - 1] for j in range(n)])
        model.Minimize(makespan)

        def extract(solver) -> Dict[str, Any]:
            st = [[int(solver.Value(starts[j, o])) for o in range(m)] for j in range(n)]
            return {"start": st}

        return BuiltCP(model, extract, Sense.MIN, n_vars=2 * n * m, n_constraints=n * m + m)


class KnapsackCp(Formulation):
    name = "knapsack_cp"
    template = "knapsack"
    paradigm = "cp"

    def build_cp(self, inst: Instance) -> BuiltCP:
        from ortools.sat.python import cp_model
        model = cp_model.CpModel()
        n = inst.data["n"]
        w = inst.data["weight"]
        v = inst.data["value"]
        cap = inst.data["capacity"]
        x = [model.NewBoolVar(f"x_{i}") for i in range(n)]
        model.Add(sum(w[i] * x[i] for i in range(n)) <= cap)
        model.Maximize(sum(v[i] * x[i] for i in range(n)))

        def extract(solver) -> Dict[str, Any]:
            return {"chosen": [i for i in range(n) if solver.Value(x[i]) == 1]}

        return BuiltCP(model, extract, Sense.MAX, n_vars=n, n_constraints=1)


class BinPackingCp(Formulation):
    name = "binpacking_cp"
    template = "binpacking"
    paradigm = "cp"

    def build_cp(self, inst: Instance) -> BuiltCP:
        from ortools.sat.python import cp_model
        model = cp_model.CpModel()
        n = inst.data["n"]
        size = inst.data["size"]
        cap = inst.data["capacity"]
        B = n
        z = {(i, b): model.NewBoolVar(f"z_{i}_{b}") for i in range(n) for b in range(B)}
        used = [model.NewBoolVar(f"u_{b}") for b in range(B)]
        for i in range(n):
            model.Add(sum(z[i, b] for b in range(B)) == 1)
        for b in range(B):
            model.Add(sum(size[i] * z[i, b] for i in range(n)) <= cap * used[b])
        for b in range(1, B):
            model.Add(used[b] <= used[b - 1])
        model.Minimize(sum(used))

        def extract(solver) -> Dict[str, Any]:
            binof = [0] * n
            for i in range(n):
                for b in range(B):
                    if solver.Value(z[i, b]) == 1:
                        binof[i] = b
                        break
            return {"bin": binof}

        return BuiltCP(model, extract, Sense.MIN, n_vars=len(z) + B, n_constraints=n + B)


class AssignmentCp(Formulation):
    name = "assignment_cp"
    template = "assignment"
    paradigm = "cp"

    def build_cp(self, inst: Instance) -> BuiltCP:
        from ortools.sat.python import cp_model
        model = cp_model.CpModel()
        n = inst.data["n"]
        cost = inst.data["cost"]
        x = [model.NewIntVar(0, n - 1, f"x_{i}") for i in range(n)]
        model.AddAllDifferent(x)
        cost_terms = []
        for i in range(n):
            ci = model.NewIntVar(min(cost[i]), max(cost[i]), f"c_{i}")
            model.AddElement(x[i], cost[i], ci)
            cost_terms.append(ci)
        model.Minimize(sum(cost_terms))

        def extract(solver) -> Dict[str, Any]:
            return {"assign": [int(solver.Value(x[i])) for i in range(n)]}

        return BuiltCP(model, extract, Sense.MIN, n_vars=2 * n, n_constraints=1)


def register_all() -> None:
    TSPCp().register()
    JobShopCpInterval().register()
    KnapsackCp().register()
    BinPackingCp().register()
    AssignmentCp().register()
