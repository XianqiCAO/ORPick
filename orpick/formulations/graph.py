"""Graph / exact combinatorial algorithms — the "graph algorithm" paradigm (ORPick §6.2).

These are specialized, exact, polynomial-time algorithms (not MIP/CP search):
  * assignment  -> Hungarian algorithm (scipy linear_sum_assignment)
  * mincostflow -> networkx min_cost_flow

Being exact, the runner reports OPTIMAL with bound == objective.
"""
from __future__ import annotations

from typing import Any, Dict

from ..core.types import Instance
from .base import Formulation


class AssignmentHungarian(Formulation):
    name = "assignment_hungarian"
    template = "assignment"
    paradigm = "graph"
    exact = True

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0) -> Dict[str, Any]:
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        cost = np.array(inst.data["cost"])
        rows, cols = linear_sum_assignment(cost)
        assign = [0] * inst.data["n"]
        for r, c in zip(rows, cols):
            assign[int(r)] = int(c)
        return {"assign": assign}


class MinCostFlowGraph(Formulation):
    name = "mincostflow_graph"
    template = "mincostflow"
    paradigm = "graph"
    exact = True

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0) -> Dict[str, Any]:
        import networkx as nx
        cost = {tuple(map(int, k.split(","))): v for k, v in inst.data["cost"].items()}
        cap = {tuple(map(int, k.split(","))): v for k, v in inst.data["cap"].items()}
        b = {int(k): v for k, v in inst.data["b"].items()}
        g = nx.DiGraph()
        for u in inst.data["nodes"]:
            g.add_node(u, demand=-int(b.get(u, 0)))      # networkx: demand = -supply
        for (u, v), c in cost.items():
            g.add_edge(u, v, weight=int(c), capacity=int(cap[(u, v)]))
        flow_dict = nx.min_cost_flow(g)
        flow = {}
        for u in flow_dict:
            for v, amt in flow_dict[u].items():
                if amt > 0:
                    flow[f"{u},{v}"] = float(amt)
        return {"flow": flow}


def register_all() -> None:
    AssignmentHungarian().register()
    MinCostFlowGraph().register()
