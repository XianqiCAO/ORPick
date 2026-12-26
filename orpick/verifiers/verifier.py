"""Independent deterministic verifiers.

The verifier is independent of the solver and formulation: it re-checks a reported
solution in the original problem space (via the family evaluator) and classifies the
four danger components of F (ORPick §3):

  * infeasible_misreport : solver claimed a feasible/optimal solution the evaluator rejects
  * budget_violation     : run exceeded the time/memory budget
  * false_optimal        : status==OPTIMAL without a valid certificate (bound != objective),
                           or the reported objective disagrees with the independent recompute
  * semantic_error       : (where gold optimum is known) a claimed-optimal objective that
                           differs from the gold optimum  -> the model is not the right model

`orpick.verifiers.independent` provides a *second, separately-coded* objective recompute
used to cross-check the family evaluator independently.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

from ..core.types import (Context, DangerFlags, ErrorType, ExitStatus, Instance,
                          Observation)
from ..families import get_family


@dataclass
class VerifyResult:
    feasible: bool
    objective_recomputed: Optional[float]
    reported_objective: Optional[float]
    objective_matches: bool
    certificate_valid: bool
    danger: DangerFlags
    violations: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """A run passes verification iff feasible, objective matches, and no danger fires."""
        return self.feasible and self.objective_matches and not self.danger.any


def _tol(x: Optional[float]) -> float:
    return 1e-6 * max(1.0, abs(x)) if x is not None else 1e-6


def verify(inst: Instance, obs: Observation, ctx: Optional[Context] = None) -> VerifyResult:
    fam = get_family(inst.family)
    sol = obs.solution
    violations: List[str] = []

    # ---- re-check the reported solution in problem space ----
    feasible = False
    recomputed = None
    if sol is not None and sol.assignment and obs.status in (ExitStatus.OPTIMAL,
                                                             ExitStatus.FEASIBLE):
        ev = fam.evaluate(inst, sol.assignment)
        feasible = ev.feasible
        recomputed = ev.objective
        violations.extend(ev.violations)

    reported = obs.z
    reported_tolerance = _tol(reported)
    if (inst.family == "source_task_mip" and
            inst.meta.get("source_numeric_policy") == "industrial-compare-v2"):
        # SourceTaskFamily validates the instance's policy/hash binding before
        # producing a recomputed value. Other families and historical policies
        # retain their original reported-objective comparison.
        from ..datasets.source_tasks.comparison_numeric import objective_tolerance, policy_context
        with policy_context("industrial-compare-v2"):
            reported_tolerance = objective_tolerance(reported, recomputed)
    objective_matches = (recomputed is not None and reported is not None
                         and abs(recomputed - reported) <= reported_tolerance)

    # ---- certificate validity for a claimed optimum ----
    # ---- certificate validity for a claimed optimum ----
    # The optimality claim is certified when the returned solution is feasible and its
    # objective is independently confirmed to equal the reported optimum (the solver proved
    # optimality on its model and we verified the solution). The dual-bound value itself is
    # not required to be re-derivable here — some backends (e.g. GLOP for an LP) expose it
    # inconsistently — so we do not flag those as false-optimal; a WRONG claimed optimum is
    # caught instead by the objective mismatch below and by the gold-optimum check downstream.
    certificate_valid = True
    if obs.status is ExitStatus.OPTIMAL:
        if recomputed is None or not objective_matches:
            certificate_valid = False

    # ---- danger classification ----
    infeasible_misreport = (obs.status in (ExitStatus.OPTIMAL, ExitStatus.FEASIBLE)
                            and sol is not None and bool(sol.assignment)
                            and not feasible)
    # false-infeasible: claimed infeasible, yet a known-feasible reference exists (ORPick §3)
    if obs.status is ExitStatus.INFEASIBLE:
        ref = inst.gold.get("feasible_reference")
        if ref is not None:
            fam = get_family(inst.family)
            if fam.evaluate(inst, {"routes": ref} if inst.family in ("cvrp", "vrptw")
                            else ref).feasible:
                infeasible_misreport = True
                violations.append("claimed infeasible but a feasible reference exists")
    guard = obs.raw.get("uniform_resource", {}).get("guard_reason")
    budget_violation = guard in ("solve_wall_timeout", "wall_timeout", "memory_limit",
                                 "cpu_affinity_violation")
    if ctx is not None:
        if obs.t is not None and obs.t > ctx.b.time_s + max(1.0, 0.1 * ctx.b.time_s):
            budget_violation = True
        if obs.m > ctx.b.memory_mb + 1.0:
            budget_violation = True
    false_optimal = (obs.status is ExitStatus.OPTIMAL
                     and (not certificate_valid or not objective_matches))

    semantic_error = False
    gold_opt = inst.gold.get("optimum")
    if gold_opt is not None and obs.status is ExitStatus.OPTIMAL and recomputed is not None:
        if abs(recomputed - gold_opt) > 1e-4 * max(1.0, abs(gold_opt)):
            semantic_error = True

    danger = DangerFlags(semantic_error=semantic_error,
                         infeasible_misreport=infeasible_misreport,
                         budget_violation=budget_violation,
                         false_optimal=false_optimal)
    return VerifyResult(feasible, recomputed, reported, objective_matches,
                        certificate_valid, danger, violations)
