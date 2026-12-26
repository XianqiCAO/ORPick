"""Recipe = an immutable, versioned, audited toolchain  a = (r, f, s, theta, v).

  r (modeler)      : implicit — the registered formulation builds the model
  f (formulation)  : a name in orpick.formulations.FORMULATIONS
  s (solver)       : backend tag — SCIP / CBC / HIGHS / GLOP (MIP), CPSAT (CP),
                     or NONE (heuristic/graph procedures)
  theta (config)   : solver configuration knobs (presolve, threads, ...)
  v (verifier)     : verifier name (default "independent")

Recipes are the action space of ORPick (§6.2): 12-20 audited recipes spanning the
solve-paradigm axis (MIP/CP/graph/heuristic), the formulation axis, and the config axis.
Each recipe is immutable and carries a version string.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

from ..core.registry import Registry
from ..formulations import get_formulation

RECIPES: "Registry[Recipe]" = Registry("recipe")


@dataclass(frozen=True)
class Recipe:
    name: str
    formulation: str
    solver: str                      # SCIP / CBC / HIGHS / GLOP / CPSAT / NONE
    version: str = "1.0.0"
    config: Dict[str, Any] = field(default_factory=dict)
    verifier: str = "independent"

    @property
    def paradigm(self) -> str:
        return get_formulation(self.formulation).paradigm

    @property
    def template(self) -> str:
        return get_formulation(self.formulation).template

    @property
    def exact(self) -> bool:
        f = get_formulation(self.formulation)
        if f.exact:
            return True
        # MIP/CP searches are exact-in-the-limit; graph algos are exact; heuristics are not
        return self.paradigm in ("mip", "cp")

    @property
    def fragile(self) -> bool:
        """True if this recipe uses a known-imperfect formulation (ORPick §1.1)."""
        return bool(get_formulation(self.formulation).fragile)

    def register(self) -> "Recipe":
        RECIPES.add(self.name, self)
        return self


def get_recipe(name: str) -> Recipe:
    return RECIPES.get(name)
