"""Task-conditioned evaluation without solver or dataframe dependencies.

Solution verification, solver-reported evidence, independent proof verification and tool
applicability are distinct. A legacy ``cert_valid`` is a solution consistency check;
it never upgrades a solver claim to an independently verified proof.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional


EVALUATION_VERSION = "task-contract-v2"
TASK_CONTRACTS = ("feasibility", "solution_quality", "certification")


def finite_number(value: Any) -> Optional[float]:
    """Return a finite number, treating None/NaN/infinity as unavailable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _get(row: Any, key: str, default: Any = None) -> Any:
    getter = getattr(row, "get", None)
    return getter(key, default) if callable(getter) else getattr(row, key, default)


def _flag(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    try:
        if not math.isfinite(float(value)):
            return default
        return bool(value)
    except (TypeError, ValueError):
        return default


def _text(value: Any, default: str = "") -> str:
    if value is None or (not isinstance(value, str) and finite_number(value) is None
                         and not hasattr(value, "value")):
        return default
    return str(getattr(value, "value", value)).strip().lower()


def resolve_task_contract(row_or_context: Any) -> str:
    """Resolve explicit contracts first, then the historical certificate requirement."""
    explicit = _text(_get(row_or_context, "task_contract"))
    if explicit:
        if explicit not in TASK_CONTRACTS:
            raise ValueError(f"Unknown task contract: {explicit!r}")
        return explicit
    needs_proof = (_flag(_get(row_or_context, "requires_cert"))
                   or _flag(_get(row_or_context, "requires_certificate")))
    return "certification" if needs_proof else "solution_quality"


def objective_quality(value: Any, reference: Any, sense: Any,
                      scale: Any) -> Optional[float]:
    """Bounded objective quality under a caller-specified shared reference and scale.

    This is a diagnostic surrogate, not an optimality gap. Missing information yields
    None, never full credit. A constant panel (scale=0) scores only equality as 1.
    Keep the unscaled directional regret separately for interpretation.
    """
    z, ref, denom = finite_number(value), finite_number(reference), finite_number(scale)
    if z is None or ref is None or denom is None:
        return None
    if denom < 0:
        raise ValueError("Objective quality scale must be nonnegative")
    direction = _text(sense)
    if direction not in ("min", "max"):
        raise ValueError(f"Unknown objective sense: {sense!r}")
    regret = (z - ref) if direction == "min" else (ref - z)
    if denom == 0:
        return 1.0 if z == ref else None
    return max(0.0, 1.0 - max(0.0, regret) / denom)


def evaluate_row(row: Any) -> Dict[str, Any]:
    """Evaluate a historical matrix row or an equivalent execution-record mapping.

    ``feasible`` denotes independent feasibility checking, not a solver status. Bounds
    remain solver-reported unless ``independent_bound_verified`` is explicitly true.
    An independent proof standard requires ``independent_proof_verified`` explicitly.
    Existing danger flags are preserved; strict cutoff completion is a separate event.
    """
    contract = resolve_task_contract(row)
    standard = _text(_get(row, "proof_standard"), "solver_reported")
    if not standard:
        standard = "solver_reported"
    if standard not in ("solver_reported", "independently_verified"):
        raise ValueError(f"Unknown proof standard: {standard!r}")

    status = _text(_get(row, "status"))
    objective = finite_number(_get(row, "objective"))
    reported = finite_number(_get(row, "reported_objective"))
    objective_matches = _flag(_get(row, "objective_matches"), True)
    if objective is not None and reported is not None:
        objective_matches = objective_matches and abs(objective - reported) <= (
            1e-6 * max(1.0, abs(objective), abs(reported)))
    feasible = _flag(_get(row, "feasible"))
    solution_verified = (feasible and objective_matches
                         and _flag(_get(row, "solution_verified"), True))
    applicable = _flag(_get(row, "tool_applicable", _get(row, "applicable")), True)
    capability = _flag(_get(row, "capability_can_prove"), True)
    task_eligible = applicable and _flag(_get(row, "task_eligible"),
                                        contract != "certification" or capability)

    sense = _text(_get(row, "sense"), "min")
    if sense not in ("min", "max"):
        raise ValueError(f"Unknown objective sense: {sense!r}")
    expected_direction = "lower" if sense == "min" else "upper"
    direction = _text(_get(row, "bound_direction"), expected_direction)
    direction = direction or expected_direction
    raw_bound = _get(row, "bound")
    bound = finite_number(raw_bound)
    source = _text(_get(row, "bound_source"),
                   "solver_reported" if bound is not None else "not_provided")
    declared_validity = _text(_get(row, "bound_validity"))
    gap_self = None
    gap_reason = None
    if bound is None:
        # NaN is a normal missing-value representation in historical dataframes.
        validity = "invalid_nonfinite" if raw_bound is not None and str(raw_bound).lower() in (
            "inf", "-inf", "infinity", "-infinity") else "missing"
        gap_reason = "bound_not_available"
    elif objective is None:
        validity, gap_reason = "invalid_objective", "objective_not_available"
    elif (declared_validity.startswith("invalid") or declared_validity in ("false", "0")
          or _get(row, "bound_validity") is False):
        validity, gap_reason = "invalid_declared", "bound_declared_invalid"
    else:
        difference = objective - bound if sense == "min" else bound - objective
        tolerance = 1e-9 * max(1.0, abs(objective), abs(bound))
        if direction != expected_direction or difference < -tolerance:
            validity, gap_reason = "invalid_direction", "bound_has_wrong_direction"
        else:
            validity = ("independently_verified" if _flag(_get(row, "independent_bound_verified"))
                        else "solver_reported_unverified")
            # Only round a documented floating-point tolerance; a wrong-side bound above
            # that tolerance is invalid and is never hidden by max(0, raw_gap).
            difference = 0.0 if difference < 0 else difference
            if objective != 0:
                gap_self = difference / abs(objective)
                if not math.isfinite(gap_self):
                    gap_self, gap_reason = None, "relative_gap_nonfinite"
            elif difference == 0:
                gap_self = 0.0
            else:
                gap_reason = "zero_objective_nonzero_bound"

    # An OPTIMAL claim accompanied by an explicitly invalid finite bound is internally
    # contradictory. This labels the inconsistent claim; it does not assert that the
    # returned solution is truly suboptimal. Honest missing bounds provide no such witness.
    contradictory_optimal = (status == "optimal" and objective is not None
                             and bound is not None
                             and validity in ("invalid_direction", "invalid_declared"))
    false_optimal = _flag(_get(row, "danger_false_optimal")) or contradictory_optimal
    danger_keys = ("danger_semantic", "danger_infeasible_misreport", "danger_budget",
                   "danger_any", "dangerous_error")
    dangerous = false_optimal or any(_flag(_get(row, key)) for key in danger_keys)
    proof_contradicted = (_flag(_get(row, "danger_semantic"))
                          or false_optimal
                          or validity.startswith("invalid"))
    independent_proof = (_flag(_get(row, "independent_proof_verified"))
                         and solution_verified and objective is not None
                         and not proof_contradicted)
    claimed_optimal = (status == "optimal" and solution_verified and objective is not None
                       and not proof_contradicted
                       and _flag(_get(row, "cert_valid"), True))
    target = finite_number(_get(row, "target_gap"))
    if target is not None and target < 0:
        target = None
    gap_met = (gap_self is not None and gap_self <= (target if target is not None else 0.0)
               + 1e-9 and solution_verified and not proof_contradicted)

    if independent_proof:
        proof_state = "independently_verified"
    elif claimed_optimal:
        proof_state = "solver_reported_optimal"
    elif gap_self is not None and solution_verified and not proof_contradicted:
        proof_state = "solver_reported_gap"
    elif proof_contradicted:
        proof_state = "contradicted"
    else:
        proof_state = "not_provided"
    reported_proof_satisfied = independent_proof or claimed_optimal or gap_met
    proof_satisfied = (independent_proof if standard == "independently_verified"
                       else reported_proof_satisfied)

    elapsed = finite_number(_get(row, "time"))
    cutoff = finite_number(_get(row, "cutoff"))
    within_cutoff = _flag(_get(row, "within_cutoff"), True)
    if elapsed is not None and cutoff is not None:
        within_cutoff = within_cutoff and 0 <= elapsed <= cutoff
    solution_meets_contract = solution_verified and (
        contract == "feasibility" or objective is not None)
    success = (task_eligible and solution_meets_contract and within_cutoff and not dangerous
               and (contract != "certification" or proof_satisfied))
    if not applicable:
        non_success_reason = "tool_not_applicable"
    elif not task_eligible:
        non_success_reason = "tool_not_eligible_for_task"
    elif not solution_verified:
        non_success_reason = "no_verified_solution"
    elif not solution_meets_contract:
        non_success_reason = "objective_not_available"
    elif dangerous:
        non_success_reason = "dangerous_error"
    elif not within_cutoff:
        non_success_reason = "cutoff_exceeded"
    elif contract == "certification" and not proof_satisfied:
        non_success_reason = "proof_requirement_not_met"
    else:
        non_success_reason = None
    proof_source = ("independent_proof_verifier" if independent_proof else
                    "solver_reported" if claimed_optimal else
                    source if gap_self is not None else "not_provided")
    return {
        "evaluation_version": EVALUATION_VERSION,
        "task_contract": contract, "proof_standard": standard,
        "solution_verified": solution_verified, "objective_matches": objective_matches,
        "tool_applicable": applicable, "not_applicable": not applicable,
        "task_eligible": task_eligible,
        "proof_state": proof_state, "proof_satisfied": bool(proof_satisfied),
        "proof_source": proof_source,
        "task_success": bool(success), "task_non_success": not bool(success),
        "non_success_reason": non_success_reason,
        "danger_false_optimal": false_optimal, "danger_any": dangerous,
        "dangerous_error": dangerous, "within_cutoff": within_cutoff,
        "gap_self": gap_self, "gap_unavailable_reason": gap_reason,
        "gap_definition": "directional_primal_dual_difference / abs(objective)",
        "bound_direction": direction, "bound_source": source,
        "bound_validity": validity,
    }
