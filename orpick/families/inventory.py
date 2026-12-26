"""Inventory family: single-item capacitated lot-sizing with setup costs.

Canonical solution space:
  {"produce": [x_t], "inventory": [I_t]}   production and end-of-period inventory, t=0..T-1

Model: I_t = I_{t-1} + x_t - d_t,  I_{-1} = 0,  I_t >= 0 (no backlog),
       x_t <= capacity,  setup cost incurred when x_t > 0.
Objective: sum_t (unit_cost*x_t + hold_cost*I_t + setup_cost*[x_t>0]).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from ..core.types import Instance, Sense
from .base import EvalResult, ProblemFamily


class LotSizingFamily(ProblemFamily):
    name = "lotsizing"
    domain = "inventory"
    default_sense = Sense.MIN

    def generate(self, size: int, seed: int, **params: Any) -> Instance:
        rng = np.random.RandomState(seed)
        T = size
        demand = [int(x) for x in rng.randint(1, 15, size=T)]
        capacity = int(max(demand) + rng.randint(5, 15))  # per-period production cap
        unit_cost = int(rng.randint(1, 5))
        hold_cost = int(rng.randint(1, 4))
        setup_cost = int(rng.randint(10, 40))
        gold = {
            "constraints": [
                "inventory balance each period: I_t = I_{t-1} + x_t - d_t",
                "no backlog: inventory is non-negative every period",
                "production in a period does not exceed capacity",
                "a setup cost is paid in every period with positive production",
            ],
            "objective": "minimize total production + holding + setup cost",
            "sense": "min",
        }
        return Instance(
            family=self.name, template="lotsizing", size=T, seed=seed, sense=Sense.MIN,
            data={"T": T, "demand": demand, "capacity": capacity,
                  "unit_cost": unit_cost, "hold_cost": hold_cost, "setup_cost": setup_cost},
            gold=gold, meta={"domain": self.domain},
        )

    def canonical_keys(self) -> List[str]:
        return ["produce", "inventory"]

    def evaluate(self, inst: Instance, assignment: Dict[str, Any]) -> EvalResult:
        T = inst.data["T"]
        d = inst.data["demand"]
        cap = inst.data["capacity"]
        uc, hc, sc = inst.data["unit_cost"], inst.data["hold_cost"], inst.data["setup_cost"]
        x = assignment.get("produce")
        inv = assignment.get("inventory")
        viol: List[str] = []
        if x is None or len(x) != T:
            return EvalResult(False, None, ["missing production plan"])
        if inv is None or len(inv) != T:
            # reconstruct inventory from production if not provided
            inv = []
            prev = 0
            for t in range(T):
                prev = prev + x[t] - d[t]
                inv.append(prev)
        obj = 0.0
        prev = 0
        for t in range(T):
            if x[t] < -1e-9:
                viol.append(f"negative production at {t}")
            if x[t] > cap + 1e-9:
                viol.append(f"production {x[t]} exceeds capacity {cap} at {t}")
            bal = prev + x[t] - d[t]
            if abs(bal - inv[t]) > 1e-6:
                viol.append(f"inventory balance mismatch at {t}")
            if inv[t] < -1e-9:
                viol.append(f"backlog (negative inventory) at {t}")
            obj += uc * x[t] + hc * max(0.0, inv[t]) + (sc if x[t] > 1e-9 else 0)
            prev = inv[t]
        return EvalResult(len(viol) == 0, float(obj), viol)


def register_all() -> None:
    LotSizingFamily().register()
