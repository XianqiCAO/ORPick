"""Inventory MIP: single-item capacitated lot-sizing with setup (big-M setup linking)."""
from __future__ import annotations

from typing import Any, Dict

from ..core.types import Instance, Sense
from .base import BuiltMIP, Formulation, new_mip_solver


class LotSizingMIP(Formulation):
    name = "lotsizing_mip"
    template = "lotsizing"
    paradigm = "mip"

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        s = new_mip_solver(backend)
        T = inst.data["T"]
        d = inst.data["demand"]
        cap = inst.data["capacity"]
        uc, hc, sc = inst.data["unit_cost"], inst.data["hold_cost"], inst.data["setup_cost"]
        total_future = [sum(d[t:]) for t in range(T)]
        x = {t: s.NumVar(0, cap, f"x_{t}") for t in range(T)}
        inv = {t: s.NumVar(0, sum(d), f"I_{t}") for t in range(T)}
        y = {t: s.BoolVar(f"y_{t}") for t in range(T)}
        for t in range(T):
            prev = inv[t - 1] if t > 0 else 0
            s.Add(inv[t] == prev + x[t] - d[t])
            s.Add(x[t] <= min(cap, total_future[t]) * y[t])     # big-M setup linking
        s.Minimize(sum(uc * x[t] + hc * inv[t] + sc * y[t] for t in range(T)))

        def extract() -> Dict[str, Any]:
            produce = [round(x[t].solution_value(), 6) for t in range(T)]
            inventory = [round(inv[t].solution_value(), 6) for t in range(T)]
            return {"produce": produce, "inventory": inventory}

        return BuiltMIP(s, extract, Sense.MIN, n_vars=3 * T, n_int=T, n_constraints=2 * T)


def register_all() -> None:
    LotSizingMIP().register()
