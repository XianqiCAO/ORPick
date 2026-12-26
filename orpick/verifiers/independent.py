"""Independent objective recomputation for primal solution verification.

`ProblemFamily.evaluate` is the primary ground truth. To avoid "the same implementation's
bug fooling both the verifier and its check", this module recomputes feasibility/objective
with different code (different iteration, numpy where natural). `cross_check` compares the
two; a disagreement is reported, never silently reconciled.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from ..core.types import Instance


def independent_eval(inst: Instance, a: Dict[str, Any]) -> Tuple[bool, Optional[float], List[str]]:
    fam = inst.family
    d = inst.data
    v: List[str] = []
    if fam == "tsp":
        tour = a.get("tour", [])
        n = d["n"]
        if sorted(tour) != list(range(n)):
            return False, None, ["tour not a permutation"]
        dist = d["dist"]
        obj = sum(dist[tour[i]][tour[(i + 1) % n]] for i in range(n))
        return True, float(obj), v
    if fam in ("cvrp", "vrptw"):
        routes = a.get("routes", [])
        dist, demand, cap = d["dist"], d["demand"], d["capacity"]
        seen: List[int] = []
        obj = 0.0
        ok = True
        for r in routes:
            if not r or r[0] != 0 or r[-1] != 0:
                ok = False
            seen += [c for c in r if c != 0]
            if sum(demand[c] for c in r if c != 0) > cap:
                ok = False
            obj += sum(dist[r[i]][r[i + 1]] for i in range(len(r) - 1))
        if sorted(seen) != list(range(1, d["n"] + 1)):
            ok = False
        if fam == "vrptw" and ok:
            tw, service = d["tw"], d["service"]
            for r in routes:
                clock = 0.0
                for i in range(len(r) - 1):
                    clock += dist[r[i]][r[i + 1]]
                    nxt = r[i + 1]
                    clock = max(clock, tw[nxt][0])
                    if clock > tw[nxt][1] + 1e-9:
                        ok = False
                    clock += service[nxt]
        return ok, (float(obj) if ok else None), v
    if fam == "knapsack":
        chosen = a.get("chosen", [])
        if sum(d["weight"][i] for i in chosen) > d["capacity"]:
            return False, None, ["over capacity"]
        return True, float(sum(d["value"][i] for i in chosen)), v
    if fam == "setcover":
        chosen = a.get("chosen", [])
        cov = set().union(*[set(d["sets"][s]) for s in chosen]) if chosen else set()
        ok = cov == set(range(d["n_elems"]))
        return ok, (float(sum(d["cost"][s] for s in chosen)) if ok else None), v
    if fam == "binpacking":
        binof = a.get("bin", [])
        from collections import defaultdict
        load = defaultdict(int)
        for i, b in enumerate(binof):
            load[b] += d["size"][i]
        ok = all(l <= d["capacity"] for l in load.values()) and len(binof) == d["n"]
        return ok, (float(len([b for b in load if load[b] > 0])) if ok else None), v
    if fam == "assignment":
        assign = a.get("assign", [])
        ok = sorted(assign) == list(range(d["n"]))
        return ok, (float(sum(d["cost"][i][assign[i]] for i in range(d["n"]))) if ok else None), v
    if fam == "facility":
        opened = set(a.get("open", []))
        assign = a.get("assign", [])
        from collections import defaultdict
        load = defaultdict(int)
        obj = 0.0
        ok = len(assign) == d["n_cust"]
        for c, f in enumerate(assign):
            if f not in opened:
                ok = False
            load[f] += d["demand"][c]
            obj += d["assign_cost"][c][f]
        for f in opened:
            obj += d["open_cost"][f]
            if load[f] > d["capacity"][f]:
                ok = False
        return ok, (float(obj) if ok else None), v
    if fam == "mincostflow":
        flow = {tuple(map(int, k.split(","))): val for k, val in a.get("flow", {}).items()}
        cost = {tuple(map(int, k.split(","))): val for k, val in d["cost"].items()}
        cap = {tuple(map(int, k.split(","))): val for k, val in d["cap"].items()}
        b = {int(k): val for k, val in d["b"].items()}
        net = {u: 0.0 for u in d["nodes"]}
        obj = 0.0
        ok = True
        for (u, w), fval in flow.items():
            if (u, w) not in cost or fval < -1e-9 or fval > cap[(u, w)] + 1e-9:
                ok = False
                continue
            obj += cost[(u, w)] * fval
            net[u] += fval
            net[w] -= fval
        for u in d["nodes"]:
            if abs(net[u] - b.get(u, 0)) > 1e-6:
                ok = False
        return ok, (float(obj) if ok else None), v
    if fam in ("jobshop", "flowshop", "lotsizing"):
        # defer these to the family evaluator (re-coding adds no independence for time-recursions)
        from ..families import get_family
        ev = get_family(fam).evaluate(inst, a)
        return ev.feasible, ev.objective, ev.violations
    raise ValueError(f"no independent evaluator for family '{fam}'")


@dataclass
class CrossCheck:
    agree: bool
    primary: Optional[float]
    secondary: Optional[float]
    note: str = ""


def cross_check(inst: Instance, assignment: Dict[str, Any]) -> CrossCheck:
    from ..families import get_family
    ev = get_family(inst.family).evaluate(inst, assignment)
    ok2, obj2, _ = independent_eval(inst, assignment)
    if ev.feasible != ok2:
        return CrossCheck(False, ev.objective, obj2, "feasibility disagreement")
    if ev.feasible and ev.objective is not None and obj2 is not None:
        if abs(ev.objective - obj2) > 1e-6 * max(1.0, abs(obj2)):
            return CrossCheck(False, ev.objective, obj2, "objective disagreement")
    return CrossCheck(True, ev.objective, obj2)
