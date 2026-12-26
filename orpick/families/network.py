"""Network / planning families: assignment, min-cost flow, capacitated facility location.

Canonical solution spaces:
  assignment   : {"assign": [task_of_agent]}           bijection agents<->tasks
  mincostflow  : {"flow": {"u,v": amount}}              arc flows
  facility     : {"open": [facility ids], "assign": [facility_of_customer]}
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from ..core.types import Instance, Sense
from .base import EvalResult, ProblemFamily


class AssignmentFamily(ProblemFamily):
    name = "assignment"
    domain = "network"
    default_sense = Sense.MIN

    def generate(self, size: int, seed: int, **params: Any) -> Instance:
        rng = np.random.RandomState(seed)
        n = size
        cost = rng.randint(1, 50, size=(n, n)).tolist()
        gold = {
            "constraints": [
                "each agent is assigned to exactly one task",
                "each task is assigned to exactly one agent",
            ],
            "objective": "minimize total assignment cost",
            "sense": "min",
        }
        return Instance(
            family=self.name, template="assignment", size=n, seed=seed, sense=Sense.MIN,
            data={"n": n, "cost": cost}, gold=gold, meta={"domain": self.domain},
        )

    def canonical_keys(self) -> List[str]:
        return ["assign"]

    def evaluate(self, inst: Instance, assignment: Dict[str, Any]) -> EvalResult:
        n = inst.data["n"]
        cost = inst.data["cost"]
        assign = assignment.get("assign")
        if assign is None or len(assign) != n:
            return EvalResult(False, None, ["missing assignment"])
        viol: List[str] = []
        if sorted(assign) != list(range(n)):
            viol.append("assignment is not a bijection agents<->tasks")
            return EvalResult(False, None, viol)
        obj = sum(cost[a][assign[a]] for a in range(n))
        return EvalResult(True, float(obj), viol)


class MinCostFlowFamily(ProblemFamily):
    name = "mincostflow"
    domain = "network"
    default_sense = Sense.MIN

    def generate(self, size: int, seed: int, **params: Any) -> Instance:
        """Transportation-style bipartite min-cost flow (guaranteed feasible)."""
        rng = np.random.RandomState(seed)
        n_src = max(2, size // 2)
        n_snk = max(2, size - n_src)
        supply = [int(x) for x in rng.randint(5, 20, size=n_src)]
        total = sum(supply)
        # demands sum to total supply
        raw = rng.randint(1, 10, size=n_snk).astype(float)
        raw = raw / raw.sum() * total
        demand = [int(x) for x in np.floor(raw)]
        demand[0] += total - sum(demand)      # fix rounding so sum(demand)==total
        nodes = list(range(n_src + n_snk))     # 0..n_src-1 sources, rest sinks
        arcs = {}
        cap = {}
        cost = {}
        for i in range(n_src):
            for j in range(n_snk):
                u, v = i, n_src + j
                c = int(rng.randint(1, 20))
                cost[(u, v)] = c
                cap[(u, v)] = total          # uncapacitated-ish (feasible)
                arcs[(u, v)] = True
        b = {i: supply[i] for i in range(n_src)}
        for j in range(n_snk):
            b[n_src + j] = -demand[j]
        gold = {
            "constraints": [
                "flow conservation: net outflow at each node equals its supply (b)",
                "arc flows are non-negative and within arc capacity",
            ],
            "objective": "minimize total flow cost",
            "sense": "min",
        }
        return Instance(
            family=self.name, template="mincostflow", size=size, seed=seed, sense=Sense.MIN,
            data={"n_src": n_src, "n_snk": n_snk, "nodes": nodes,
                  "arcs": [list(a) for a in arcs],
                  "cost": {f"{u},{v}": cost[(u, v)] for (u, v) in cost},
                  "cap": {f"{u},{v}": cap[(u, v)] for (u, v) in cap},
                  "b": {str(k): v for k, v in b.items()}},
            gold=gold, meta={"domain": self.domain},
        )

    def canonical_keys(self) -> List[str]:
        return ["flow"]

    def evaluate(self, inst: Instance, assignment: Dict[str, Any]) -> EvalResult:
        cost = {tuple(map(int, k.split(","))): v for k, v in inst.data["cost"].items()}
        cap = {tuple(map(int, k.split(","))): v for k, v in inst.data["cap"].items()}
        b = {int(k): v for k, v in inst.data["b"].items()}
        flow = {tuple(map(int, k.split(","))): v for k, v in assignment.get("flow", {}).items()}
        viol: List[str] = []
        obj = 0.0
        for a, f in flow.items():
            if a not in cost:
                viol.append(f"flow on non-existent arc {a}")
                continue
            if f < -1e-9:
                viol.append(f"negative flow on {a}")
            if f > cap[a] + 1e-9:
                viol.append(f"flow {f} exceeds capacity on {a}")
            obj += cost[a] * f
        # conservation
        net: Dict[int, float] = {u: 0.0 for u in inst.data["nodes"]}
        for (u, v), f in flow.items():
            net[u] = net.get(u, 0.0) + f
            net[v] = net.get(v, 0.0) - f
        for u in inst.data["nodes"]:
            if abs(net.get(u, 0.0) - b.get(u, 0)) > 1e-6:
                viol.append(f"conservation violated at node {u}: {net.get(u,0.0)} != {b.get(u,0)}")
        return EvalResult(len(viol) == 0, float(obj), viol)


class FacilityLocationFamily(ProblemFamily):
    name = "facility"
    domain = "network"
    default_sense = Sense.MIN

    def generate(self, size: int, seed: int, n_facilities: int = 0, **params: Any) -> Instance:
        rng = np.random.RandomState(seed)
        n_cust = size
        n_fac = n_facilities if n_facilities > 0 else max(3, size // 2)
        open_cost = [int(x) for x in rng.randint(20, 60, size=n_fac)]
        demand = [int(x) for x in rng.randint(1, 10, size=n_cust)]
        capacity = [int(x) for x in rng.randint(sum(demand) // n_fac + 5,
                                                 sum(demand) // n_fac + 20, size=n_fac)]
        assign_cost = rng.randint(1, 30, size=(n_cust, n_fac)).tolist()
        gold = {
            "constraints": [
                "each customer is assigned to exactly one open facility",
                "the demand assigned to a facility does not exceed its capacity",
                "a customer can only be assigned to an opened facility",
            ],
            "objective": "minimize total opening cost plus assignment cost",
            "sense": "min",
        }
        return Instance(
            family=self.name, template="facility", size=n_cust, seed=seed, sense=Sense.MIN,
            data={"n_cust": n_cust, "n_fac": n_fac, "open_cost": open_cost,
                  "demand": demand, "capacity": capacity, "assign_cost": assign_cost},
            gold=gold, meta={"domain": self.domain},
        )

    def canonical_keys(self) -> List[str]:
        return ["open", "assign"]

    def evaluate(self, inst: Instance, assignment: Dict[str, Any]) -> EvalResult:
        n_cust = inst.data["n_cust"]
        n_fac = inst.data["n_fac"]
        open_cost = inst.data["open_cost"]
        demand = inst.data["demand"]
        capacity = inst.data["capacity"]
        acost = inst.data["assign_cost"]
        opened = set(assignment.get("open", []))
        assign = assignment.get("assign")
        viol: List[str] = []
        if assign is None or len(assign) != n_cust:
            return EvalResult(False, None, ["missing customer assignment"])
        load = {f: 0 for f in range(n_fac)}
        obj = 0.0
        for c in range(n_cust):
            f = assign[c]
            if f < 0 or f >= n_fac:
                return EvalResult(False, None, ["facility index out of range"])
            if f not in opened:
                viol.append(f"customer {c} assigned to closed facility {f}")
            load[f] += demand[c]
            obj += acost[c][f]
        for f in opened:
            obj += open_cost[f]
            if load[f] > capacity[f]:
                viol.append(f"facility {f} load {load[f]} > capacity {capacity[f]}")
        return EvalResult(len(viol) == 0, float(obj), viol)


def register_all() -> None:
    AssignmentFamily().register()
    MinCostFlowFamily().register()
    FacilityLocationFamily().register()
