"""Selection families: 0/1 knapsack, set cover, bin packing.

Canonical solution spaces:
  knapsack   : {"chosen": [item indices]}          maximize value s.t. weight <= capacity
  setcover   : {"chosen": [set indices]}           minimize cost s.t. universe covered
  binpacking : {"bin": bin_of_item[i]}             minimize #bins s.t. each bin <= capacity
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from ..core.types import Instance, Sense
from .base import EvalResult, ProblemFamily


class KnapsackFamily(ProblemFamily):
    name = "knapsack"
    domain = "selection"
    default_sense = Sense.MAX

    def generate(self, size: int, seed: int, **params: Any) -> Instance:
        rng = np.random.RandomState(seed)
        n = size
        weight = [int(x) for x in rng.randint(1, 20, size=n)]
        value = [int(x) for x in rng.randint(1, 20, size=n)]
        capacity = int(0.5 * sum(weight))
        gold = {
            "constraints": ["total weight of chosen items does not exceed the capacity"],
            "objective": "maximize total value of chosen items",
            "sense": "max",
        }
        return Instance(
            family=self.name, template="knapsack", size=n, seed=seed, sense=Sense.MAX,
            data={"n": n, "weight": weight, "value": value, "capacity": capacity},
            gold=gold, meta={"domain": self.domain},
        )

    def canonical_keys(self) -> List[str]:
        return ["chosen"]

    def evaluate(self, inst: Instance, assignment: Dict[str, Any]) -> EvalResult:
        weight = inst.data["weight"]
        value = inst.data["value"]
        cap = inst.data["capacity"]
        chosen = list(assignment.get("chosen", []))
        viol: List[str] = []
        if len(set(chosen)) != len(chosen):
            viol.append("duplicate items chosen")
        if any(i < 0 or i >= inst.data["n"] for i in chosen):
            return EvalResult(False, None, ["item index out of range"])
        w = sum(weight[i] for i in chosen)
        if w > cap:
            viol.append(f"weight {w} exceeds capacity {cap}")
        obj = sum(value[i] for i in chosen)
        return EvalResult(len(viol) == 0, float(obj), viol)


class SetCoverFamily(ProblemFamily):
    name = "setcover"
    domain = "selection"
    default_sense = Sense.MIN

    def generate(self, size: int, seed: int, n_sets: int = 0, **params: Any) -> Instance:
        rng = np.random.RandomState(seed)
        n_elems = size
        n_sets = n_sets if n_sets > 0 else max(n_elems, int(1.5 * n_elems))
        sets: List[List[int]] = []
        # ensure universe is coverable: assign each element to >=1 set
        covered_by: Dict[int, List[int]] = {e: [] for e in range(n_elems)}
        for s in range(n_sets):
            k = rng.randint(2, max(3, n_elems // 2 + 1))
            members = sorted(set(int(x) for x in rng.choice(n_elems, size=min(k, n_elems),
                                                            replace=False)))
            sets.append(members)
            for e in members:
                covered_by[e].append(s)
        # patch any uncovered element into a random set
        for e in range(n_elems):
            if not covered_by[e]:
                s = int(rng.randint(0, n_sets))
                sets[s].append(e)
                covered_by[e].append(s)
        cost = [int(x) for x in rng.randint(1, 10, size=n_sets)]
        gold = {
            "constraints": ["every element of the universe is covered by at least one chosen set"],
            "objective": "minimize total cost of chosen sets",
            "sense": "min",
        }
        return Instance(
            family=self.name, template="setcover", size=n_elems, seed=seed, sense=Sense.MIN,
            data={"n_elems": n_elems, "n_sets": n_sets, "sets": [sorted(s) for s in sets],
                  "cost": cost},
            gold=gold, meta={"domain": self.domain},
        )

    def canonical_keys(self) -> List[str]:
        return ["chosen"]

    def evaluate(self, inst: Instance, assignment: Dict[str, Any]) -> EvalResult:
        sets = inst.data["sets"]
        cost = inst.data["cost"]
        n_elems = inst.data["n_elems"]
        chosen = list(assignment.get("chosen", []))
        viol: List[str] = []
        covered = set()
        for s in chosen:
            if s < 0 or s >= inst.data["n_sets"]:
                return EvalResult(False, None, ["set index out of range"])
            covered.update(sets[s])
        if covered != set(range(n_elems)):
            missing = set(range(n_elems)) - covered
            viol.append(f"universe not covered; missing {sorted(missing)[:5]}")
        obj = sum(cost[s] for s in chosen)
        return EvalResult(len(viol) == 0, float(obj), viol)


class BinPackingFamily(ProblemFamily):
    name = "binpacking"
    domain = "selection"
    default_sense = Sense.MIN

    def generate(self, size: int, seed: int, bin_capacity: int = 0, **params: Any) -> Instance:
        rng = np.random.RandomState(seed)
        n = size
        cap = bin_capacity if bin_capacity > 0 else 20
        item = [int(x) for x in rng.randint(1, cap + 1, size=n)]
        gold = {
            "constraints": [
                "each item is placed in exactly one bin",
                "the total size of items in any used bin does not exceed the bin capacity",
            ],
            "objective": "minimize the number of bins used",
            "sense": "min",
        }
        return Instance(
            family=self.name, template="binpacking", size=n, seed=seed, sense=Sense.MIN,
            data={"n": n, "size": item, "capacity": cap, "n_bins": n},
            gold=gold, meta={"domain": self.domain},
        )

    def canonical_keys(self) -> List[str]:
        return ["bin"]

    def evaluate(self, inst: Instance, assignment: Dict[str, Any]) -> EvalResult:
        sizes = inst.data["size"]
        cap = inst.data["capacity"]
        n = inst.data["n"]
        binof = assignment.get("bin")
        viol: List[str] = []
        if binof is None or len(binof) != n:
            return EvalResult(False, None, ["missing bin assignment"])
        load: Dict[int, int] = {}
        for i in range(n):
            b = binof[i]
            load[b] = load.get(b, 0) + sizes[i]
        for b, l in load.items():
            if l > cap:
                viol.append(f"bin {b} load {l} > capacity {cap}")
        obj = len([b for b, l in load.items() if l > 0])
        return EvalResult(len(viol) == 0, float(obj), viol)


def register_all() -> None:
    KnapsackFamily().register()
    SetCoverFamily().register()
    BinPackingFamily().register()
