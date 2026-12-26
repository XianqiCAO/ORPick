"""Audited recipe catalog: 12 toolchain strategies spanning the ORPick §6.2 axes.

A *strategy* is a cross-family toolchain (solver + config + formulation-choice rule). It
resolves to a concrete `Recipe` for each problem family it applies to. The 12 strategies
span:
  * solve-paradigm axis : MIP (SCIP/CBC/HiGHS/GLOP) <-> CP (CP-SAT) <-> graph <-> heuristic
  * formulation axis    : compact "arc" MIP <-> tighter alternative formulation
                          (tsp mtz<->flow, jobshop disjunctive<->time-indexed, assign mip<->lp)
  * config axis         : presolve on/off, single/multi-thread, LP vs MIP backend

`strategy_hit_matrix()` shows each family has >= 4 feasible recipes, so "escalation" can
cross paradigms/formulations, not merely swap solvers (ORPick §6.2 rebuttal).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .recipe import RECIPES, Recipe

# formulation-choice maps per strategy ---------------------------------------------------
_ARC = {  # compact / default MIP formulation per family
    "tsp": "tsp_mtz", "cvrp": "cvrp_flow", "vrptw": "vrptw_flow",
    "jobshop": "jobshop_disjunctive", "flowshop": "flowshop_position",
    "knapsack": "knapsack_mip", "setcover": "setcover_mip", "binpacking": "binpacking_mip",
    "assignment": "assignment_mip", "mincostflow": "mincostflow_lp",
    "facility": "facility_mip", "lotsizing": "lotsizing_mip",
}
_TIGHT = {  # alternative (often tighter) formulation; only where a 2nd formulation exists
    "tsp": "tsp_flow", "jobshop": "jobshop_timeindexed", "assignment": "assignment_lp",
}
_LP = {"assignment": "assignment_lp", "mincostflow": "mincostflow_lp"}
_CP = {"tsp": "tsp_cp", "jobshop": "jobshop_cpinterval", "knapsack": "knapsack_cp",
       "binpacking": "binpacking_cp", "assignment": "assignment_cp"}
_GRAPH = {"assignment": "assignment_hungarian", "mincostflow": "mincostflow_graph"}
_HEUR = {"tsp": "tsp_nn2opt", "cvrp": "cvrp_savings", "flowshop": "flowshop_neh",
         "knapsack": "knapsack_greedy", "setcover": "setcover_greedy",
         "binpacking": "binpacking_ffd", "facility": "facility_greedy",
         "lotsizing": "lotsizing_lfl"}


@dataclass(frozen=True)
class Strategy:
    name: str
    solver: str
    paradigm: str
    fmap: Dict[str, str]                      # template -> formulation name
    config: Dict[str, object] = field(default_factory=dict)
    version: str = "1.0.0"

    def resolve(self, template: str) -> Optional[str]:
        return self.fmap.get(template)


STRATEGIES: List[Strategy] = [
    Strategy("arcmip_scip", "SCIP", "mip", _ARC),
    Strategy("arcmip_cbc", "CBC", "mip", _ARC),
    Strategy("arcmip_highs", "HIGHS", "mip", _ARC),
    Strategy("tightmip_scip", "SCIP", "mip", _TIGHT),
    Strategy("tightmip_cbc", "CBC", "mip", _TIGHT),
    Strategy("tightmip_highs", "HIGHS", "mip", _TIGHT),
    Strategy("lp_glop", "GLOP", "mip", _LP),
    Strategy("mip_scip_nopresolve", "SCIP", "mip", _ARC, {"presolve": False}),
    Strategy("cp_default", "CPSAT", "cp", _CP),
    Strategy("cp_multithread", "CPSAT", "cp", _CP, {"threads": 4}),
    Strategy("graph_exact", "NONE", "graph", _GRAPH),
    Strategy("heuristic", "NONE", "heuristic", _HEUR),
]

# known-imperfect ("fragile") recipes — opt-in only (ORPick §1.1 / RQ3). Not in the
# default pool; enabled per-run via set_fragile_enabled(True).
_FRAGILE = {"tsp": "tsp_subtour_drop", "vrptw": "vrptw_drop_tw",
            "knapsack": "knapsack_capacity_loose", "facility": "facility_drop_capacity"}
FRAGILE_STRATEGIES: List[Strategy] = [
    Strategy("fragile_scip", "SCIP", "mip", _FRAGILE),
]

ALL_TEMPLATES = sorted(set(_ARC) | set(_CP) | set(_GRAPH) | set(_HEUR))

_FRAGILE_ENABLED = False


def set_fragile_enabled(flag: bool) -> None:
    """Enable/disable the fragile recipe group in `recipes_for` (ORPick RQ3 runs set True)."""
    global _FRAGILE_ENABLED
    _FRAGILE_ENABLED = bool(flag)


def fragile_enabled() -> bool:
    return _FRAGILE_ENABLED


def _build_catalog() -> None:
    for strat in STRATEGIES + FRAGILE_STRATEGIES:
        for template, formulation in strat.fmap.items():
            name = f"{strat.name}@{template}"
            if name in RECIPES:
                continue
            Recipe(name=name, formulation=formulation, solver=strat.solver,
                   version=strat.version, config=dict(strat.config)).register()


_build_catalog()


def recipes_for(template: str) -> List[Recipe]:
    """All catalog recipes applicable to a problem family (incl. fragile iff enabled)."""
    strats = STRATEGIES + (FRAGILE_STRATEGIES if _FRAGILE_ENABLED else [])
    out = []
    for strat in strats:
        f = strat.resolve(template)
        if f is not None:
            out.append(RECIPES.get(f"{strat.name}@{template}"))
    return out


def all_recipes() -> List[Recipe]:
    return [RECIPES.get(n) for n in RECIPES.names()]


def strategy_hit_matrix() -> Dict[str, List[str]]:
    """template -> list of strategy names that resolve for it (each should have >=4)."""
    return {t: [s.name for s in STRATEGIES if s.resolve(t) is not None]
            for t in ALL_TEMPLATES}
