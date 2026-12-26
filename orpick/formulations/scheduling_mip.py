"""Scheduling MIP formulations.

Job-shop, two equivalent formulations (ORPick §6.2 scheduling multi-formulation):
  * time-indexed : binary start-at-time x[j,o,t]  (many vars, big on large horizons)
  * disjunctive  : continuous starts + big-M ordering z[i,j] (compact, weaker LP bound)
Flow-shop (permutation): position-assignment MIP.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from ..core.types import Instance, Sense
from .base import BuiltMIP, Formulation, new_mip_solver
from .jobshop_bounds import prepare_timeindexed


class JobShopTimeIndexed(Formulation):
    name = "jobshop_timeindexed"
    template = "jobshop"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        preprocessing_start = time.perf_counter()
        plan = prepare_timeindexed(inst.data)
        preprocessing_s = time.perf_counter() - preprocessing_start
        s = new_mip_solver(backend)
        n = inst.data["n_jobs"]
        m = inst.data["n_machines"]
        machine = inst.data["machine"]
        proc = inst.data["proc"]
        H = plan.horizon
        x = {}
        start = {}
        for j in range(n):
            for o in range(m):
                p = proc[j][o]
                first, last = plan.windows[j][o]
                for t in range(first, last + 1):
                    x[j, o, t] = s.BoolVar(f"x_{j}_{o}_{t}")
                s.Add(s.Sum(x[j, o, t] for t in range(first, last + 1)) == 1)
                start[j, o] = s.Sum(t * x[j, o, t] for t in range(first, last + 1))
        for j in range(n):
            for o in range(1, m):
                s.Add(start[j, o] >= start[j, o - 1] + proc[j][o - 1])
        # machine no-overlap by time slice
        for mc in range(m):
            ops = [(j, o) for j in range(n) for o in range(m) if machine[j][o] == mc]
            for tau in range(H):
                terms = []
                for (j, o) in ops:
                    p = proc[j][o]
                    first, last = plan.windows[j][o]
                    lo = max(first, tau - p + 1)
                    hi = min(tau, last)
                    for t in range(lo, hi + 1):
                        terms.append(x[j, o, t])
                if terms:
                    s.Add(s.Sum(terms) <= 1)
        C = s.NumVar(0, H, "C")
        for j in range(n):
            s.Add(C >= start[j, m - 1] + proc[j][m - 1])
        s.Minimize(C)

        def extract() -> Dict[str, Any]:
            st = [[0] * m for _ in range(n)]
            for j in range(n):
                for o in range(m):
                    first, last = plan.windows[j][o]
                    for t in range(first, last + 1):
                        if x[j, o, t].solution_value() > 0.5:
                            st[j][o] = t
                            break
            return {"start": st}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=len(x) + 1,
                        n_int=len(x), n_constraints=s.NumConstraints(),
                        meta={"timeindexed_preprocessing": {
                            **plan.counts(), "witness_policy": plan.witness_policy,
                            "witness_verified": plan.witness_verified,
                            "preprocessing_s": preprocessing_s,
                            "cost_scope": "inside build_mip and Observation.t",
                            "bound_source": "constructed_schedule_from_instance_data"}})


class JobShopDisjunctive(Formulation):
    name = "jobshop_disjunctive"
    template = "jobshop"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n = inst.data["n_jobs"]
        m = inst.data["n_machines"]
        machine = inst.data["machine"]
        proc = inst.data["proc"]
        H = sum(sum(row) for row in proc)
        start = {(j, o): s.NumVar(0, H, f"s_{j}_{o}") for j in range(n) for o in range(m)}
        for j in range(n):
            for o in range(1, m):
                s.Add(start[j, o] >= start[j, o - 1] + proc[j][o - 1])
        # disjunctive big-M on each machine
        for mc in range(m):
            ops = [(j, o) for j in range(n) for o in range(m) if machine[j][o] == mc]
            for a in range(len(ops)):
                for b in range(a + 1, len(ops)):
                    (ja, oa), (jb, ob) = ops[a], ops[b]
                    z = s.BoolVar(f"z_{ja}_{oa}_{jb}_{ob}")
                    s.Add(start[ja, oa] + proc[ja][oa] <= start[jb, ob] + H * (1 - z))
                    s.Add(start[jb, ob] + proc[jb][ob] <= start[ja, oa] + H * z)
        C = s.NumVar(0, H, "C")
        for j in range(n):
            s.Add(C >= start[j, m - 1] + proc[j][m - 1])
        s.Minimize(C)

        def extract() -> Dict[str, Any]:
            st = [[int(round(start[j, o].solution_value())) for o in range(m)]
                  for j in range(n)]
            return {"start": st}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=n * m + 1,
                        n_int=n * m, n_constraints=n * m)


class FlowShopPosition(Formulation):
    name = "flowshop_position"
    template = "flowshop"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n = inst.data["n_jobs"]
        m = inst.data["n_machines"]
        proc = inst.data["proc"]
        H = sum(sum(row) for row in proc)
        y = {(j, p): s.BoolVar(f"y_{j}_{p}") for j in range(n) for p in range(n)}
        for j in range(n):
            s.Add(sum(y[j, p] for p in range(n)) == 1)
        for p in range(n):
            s.Add(sum(y[j, p] for j in range(n)) == 1)
        C = {(p, k): s.NumVar(0, H, f"C_{p}_{k}") for p in range(n) for k in range(m)}
        proc_at = {(p, k): sum(proc[j][k] * y[j, p] for j in range(n))
                   for p in range(n) for k in range(m)}
        for p in range(n):
            for k in range(m):
                if p == 0 and k == 0:
                    s.Add(C[p, k] >= proc_at[p, k])
                elif p == 0:
                    s.Add(C[p, k] >= C[p, k - 1] + proc_at[p, k])
                elif k == 0:
                    s.Add(C[p, k] >= C[p - 1, k] + proc_at[p, k])
                else:
                    s.Add(C[p, k] >= C[p - 1, k] + proc_at[p, k])
                    s.Add(C[p, k] >= C[p, k - 1] + proc_at[p, k])
        s.Minimize(C[n - 1, m - 1])

        def extract() -> Dict[str, Any]:
            order = [0] * n
            for p in range(n):
                for j in range(n):
                    if y[j, p].solution_value() > 0.5:
                        order[p] = j
                        break
            return {"order": order}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=len(y) + len(C),
                        n_int=len(y), n_constraints=2 * n + len(C))


def register_all() -> None:
    JobShopTimeIndexed().register()
    JobShopDisjunctive().register()
    FlowShopPosition().register()
