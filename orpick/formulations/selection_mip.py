"""Selection MIP formulations: knapsack, set cover, bin packing."""
from __future__ import annotations

from typing import Any, Dict

from ..core.types import Instance, Sense
from .base import BuiltMIP, Formulation, new_mip_solver


class KnapsackMIP(Formulation):
    name = "knapsack_mip"
    template = "knapsack"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n = inst.data["n"]
        w = inst.data["weight"]
        v = inst.data["value"]
        cap = inst.data["capacity"]
        x = {i: s.BoolVar(f"x_{i}") for i in range(n)}
        s.Add(sum(w[i] * x[i] for i in range(n)) <= cap)
        s.Maximize(sum(v[i] * x[i] for i in range(n)))

        def extract() -> Dict[str, Any]:
            return {"chosen": [i for i in range(n) if x[i].solution_value() > 0.5]}

        return BuiltMIP(s, extract, Sense.MAX, n_vars=n, n_int=n, n_constraints=1)


class SetCoverMIP(Formulation):
    name = "setcover_mip"
    template = "setcover"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n_sets = inst.data["n_sets"]
        n_elems = inst.data["n_elems"]
        sets = inst.data["sets"]
        cost = inst.data["cost"]
        y = {j: s.BoolVar(f"y_{j}") for j in range(n_sets)}
        covers = {e: [j for j in range(n_sets) if e in sets[j]] for e in range(n_elems)}
        for e in range(n_elems):
            s.Add(sum(y[j] for j in covers[e]) >= 1)
        s.Minimize(sum(cost[j] * y[j] for j in range(n_sets)))

        def extract() -> Dict[str, Any]:
            return {"chosen": [j for j in range(n_sets) if y[j].solution_value() > 0.5]}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=n_sets, n_int=n_sets,
                        n_constraints=n_elems)


class BinPackingMIP(Formulation):
    name = "binpacking_mip"
    template = "binpacking"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        n = inst.data["n"]
        size = inst.data["size"]
        cap = inst.data["capacity"]
        B = n                                   # at most n bins
        y = {b: s.BoolVar(f"y_{b}") for b in range(B)}
        x = {(i, b): s.BoolVar(f"x_{i}_{b}") for i in range(n) for b in range(B)}
        for i in range(n):
            s.Add(sum(x[i, b] for b in range(B)) == 1)
        for b in range(B):
            s.Add(sum(size[i] * x[i, b] for i in range(n)) <= cap * y[b])
        # symmetry breaking: bin b used only if bin b-1 used
        for b in range(1, B):
            s.Add(y[b] <= y[b - 1])
        s.Minimize(sum(y[b] for b in range(B)))

        def extract() -> Dict[str, Any]:
            binof = [0] * n
            for i in range(n):
                for b in range(B):
                    if x[i, b].solution_value() > 0.5:
                        binof[i] = b
                        break
            return {"bin": binof}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=len(x) + B,
                        n_int=len(x) + B, n_constraints=n + B)


def register_all() -> None:
    KnapsackMIP().register()
    SetCoverMIP().register()
    BinPackingMIP().register()
