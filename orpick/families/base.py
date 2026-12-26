"""Problem-family abstraction and the canonical-space evaluator.

A `ProblemFamily` generates real `Instance`s and defines `evaluate`, an *independent*
re-check of a candidate solution in the **original problem space** (not in any particular
formulation's variable space). This evaluator is the ground truth used by:

  * orpick.verifiers         (independent feasibility/objective recompute)
  * orpick.benchmark.matrix  (scoring runs, VBS/SBS, best-known)
  * orpick.prm               (silent-error labeling, counterexample validity)

Each formulation (orpick.formulations) must extract a *canonical* solution in the format
documented per family, so that one evaluator checks every formulation's output. This is the
mechanism that makes "same semantics, many formulations" verifiable (ORPick §1.1, §4.1b).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..core.registry import Registry
from ..core.types import Instance, Sense

FAMILIES: "Registry[ProblemFamily]" = Registry("family")


@dataclass
class EvalResult:
    """Result of re-checking a candidate solution in canonical problem space."""

    feasible: bool
    objective: Optional[float]
    violations: List[str] = field(default_factory=list)

    @property
    def n_violations(self) -> int:
        return len(self.violations)


class ProblemFamily(ABC):
    """Abstract OR problem family with constructive gold semantics."""

    name: str
    domain: str          # routing / scheduling / selection / network / inventory
    default_sense: Sense

    @abstractmethod
    def generate(self, size: int, seed: int, **params: Any) -> Instance:
        """Produce a real, well-posed instance of the given size and seed."""

    @abstractmethod
    def evaluate(self, inst: Instance, assignment: Dict[str, Any]) -> EvalResult:
        """Independently re-check `assignment` against `inst` in the original problem space.

        Returns feasibility (all hard constraints satisfied), the recomputed objective,
        and a list of human-readable violation descriptions.
        """

    def canonical_keys(self) -> List[str]:
        """Keys the canonical `assignment` dict is expected to contain (for documentation)."""
        return []

    def register(self) -> "ProblemFamily":
        FAMILIES.add(self.name, self)
        return self


def get_family(name: str) -> ProblemFamily:
    return FAMILIES.get(name)


def all_families() -> List[str]:
    return FAMILIES.names()
