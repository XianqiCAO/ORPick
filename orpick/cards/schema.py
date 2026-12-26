"""OR Tool Card schema: a machine-readable capability contract per recipe (ORPick §4.1).

Two segments:
  * static capability  -> used for the Stage-A hard mask (what a recipe CAN do)
  * empirical performance -> used for Stage-B soft routing (how it HAS performed),
                             a distribution per family/size, versioned, drift-checked

The static segment lets the router not merely "imagine" a tool's abilities from its name:
a recipe is hard-excluded if it cannot handle the instance's problem class, cannot provide
a required certificate, or exceeds a declared scale limit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from ..core.evaluation import finite_number, resolve_task_contract
from ..core.types import Context, Instance
from ..recipes.recipe import Recipe


@dataclass
class StaticCapability:
    supported_template: str
    paradigm: str
    solver: str
    provides_incumbent: bool
    provides_bound: bool
    provides_certificate: bool          # capable of proving optimality
    var_types: str                      # "integer" / "mixed" / "continuous"
    license: str = "open-source"
    max_size: Optional[int] = None       # declared scale ceiling (None = unbounded)
    provides_independent_proof: bool = False  # explicit proof-object verification capability


@dataclass
class ToolCard:
    recipe_name: str
    version: str
    static: StaticCapability
    empirical: Dict[str, Any] = field(default_factory=dict)   # template -> perf summary


def derive_static(recipe: Recipe) -> StaticCapability:
    from ..formulations import get_formulation
    f = get_formulation(recipe.formulation)
    paradigm = f.paradigm
    exact = recipe.exact
    # heuristics give an incumbent but no valid bound/certificate
    provides_bound = paradigm in ("mip", "cp") or f.exact
    provides_cert = paradigm in ("mip", "cp") or f.exact
    provides_incumbent = True
    var_types = "continuous" if recipe.solver == "GLOP" else "mixed"
    return StaticCapability(
        supported_template=f.template, paradigm=paradigm, solver=recipe.solver,
        provides_incumbent=provides_incumbent, provides_bound=provides_bound,
        provides_certificate=provides_cert, var_types=var_types,
    )


def applicable(card: ToolCard, inst: Instance, ctx: Optional[Context] = None) -> bool:
    """Stage-A hard filter: can this recipe legally be applied to this instance?"""
    if card.static.supported_template != inst.template:
        return False
    if ctx is not None and resolve_task_contract(ctx) == "certification":
        if ctx.proof_standard == "independently_verified":
            # Existing exact solvers report optimality; their incumbent checker does not
            # independently check a proof object. Unknown capability is not proof support.
            if not card.static.provides_independent_proof:
                return False
        else:
            target = finite_number(ctx.target_gap)
            can_meet_proof = (card.static.provides_certificate
                             or (target is not None and target >= 0
                                 and card.static.provides_bound))
            if not can_meet_proof:
                return False
    if card.static.max_size is not None and inst.size > card.static.max_size:
        return False
    return True
