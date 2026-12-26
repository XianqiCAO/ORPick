"""Formulation layer: multiple equivalent models per family, built for real solvers.

A `Formulation` turns an `Instance` into a solver model and knows how to extract a
*canonical* solution (the format `ProblemFamily.evaluate` understands). Three paradigms:

  * "mip"       : built on an ortools `pywraplp.Solver` for a chosen backend
                  (SCIP / CBC / HIGHS / GLOP). One formulation -> many solvers.
  * "cp"        : built on an ortools CP-SAT `cp_model.CpModel`.
  * "heuristic" : a Python construction/local-search procedure with a time budget.

The runner (orpick.runners) dispatches on `paradigm`. Having several formulations for
the same family (e.g. routing MTZ vs single-commodity flow; scheduling time-indexed vs
disjunctive big-M vs CP-interval) is what makes the "many formulations" axis of the
recipe space real (ORPick §6.2, ScoFlow §4.4a).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from ..core.registry import Registry
from ..core.types import Instance, Sense

FORMULATIONS: "Registry[Formulation]" = Registry("formulation")


@dataclass
class BuiltMIP:
    """A built MIP on a pywraplp solver, plus a canonical-solution extractor."""

    solver: Any                                 # pywraplp.Solver
    extract: Callable[[], Dict[str, Any]]       # reads var.solution_value() -> canonical
    sense: Sense
    n_vars: int = 0
    n_int: int = 0
    n_constraints: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BuiltCP:
    """A built CP-SAT model plus an extractor that reads a solved cp_model.CpSolver."""

    model: Any                                  # cp_model.CpModel
    extract: Callable[[Any], Dict[str, Any]]    # (solver) -> canonical
    sense: Sense
    objective_scale: float = 1.0                # CP-SAT uses integer objectives
    n_vars: int = 0
    n_constraints: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)


class Formulation(ABC):
    name: str
    template: str
    paradigm: str                               # "mip" | "cp" | "heuristic" | "graph"
    exact: bool = False                         # True for exact combinatorial algorithms (graph)
    fragile: bool = False                       # True for known-imperfect models (ORPick §1.1)

    def build_mip(self, inst: Instance, backend: str) -> BuiltMIP:
        raise NotImplementedError(f"{self.name} is not a MIP formulation")

    def build_cp(self, inst: Instance) -> BuiltCP:
        raise NotImplementedError(f"{self.name} is not a CP formulation")

    def run_procedure(self, inst: Instance, time_limit: float,
                      seed: int = 0) -> Dict[str, Any]:
        """Run a heuristic ("heuristic") or exact combinatorial ("graph") procedure.

        Returns a canonical assignment. For `exact` formulations the result is provably
        optimal, so the runner may report ExitStatus.OPTIMAL with bound == objective.
        """
        raise NotImplementedError(f"{self.name} has no procedural implementation")

    def register(self) -> "Formulation":
        FORMULATIONS.add(self.name, self)
        return self


def get_formulation(name: str) -> Formulation:
    return FORMULATIONS.get(name)


# ---- pywraplp helpers -----------------------------------------------------------------
def new_mip_solver(backend: str):
    """Create a fresh pywraplp solver for the given backend name (SCIP/CBC/HIGHS/GLOP)."""
    from ortools.linear_solver import pywraplp
    solver = pywraplp.Solver.CreateSolver(backend)
    if solver is None:
        raise RuntimeError(f"pywraplp backend '{backend}' unavailable")
    return solver
