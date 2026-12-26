"""Exact, explicit max equalities for released FrontierOR model construction.

This module only validates records and constructs native SCIP rows. It never
optimizes or executes source Python. For r = max(a_i), the native formulation
uses r >= a_i, one-hot binary selectors, and y_i = 1 => r <= a_i. Thus equality
holds for every feasible candidate, independently of the objective. No guessed
big-M or finite variable bounds are needed. An optional constant is another a_i.
"""
from __future__ import annotations

import math


VERSION = "frontier-exact-general-max-v1"
MAX_CAPABILITY = "general_max"


class GeneralConstraintError(ValueError):
    pass


def _name(value, label):
    if not isinstance(value, str) or not value or "\x00" in value:
        raise GeneralConstraintError(f"{label} must be a nonempty string without NUL")
    return value


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GeneralConstraintError("max constant must be a finite real number")
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise GeneralConstraintError("max constant must be finite") from None
    if not math.isfinite(result):
        raise GeneralConstraintError("max constant must be finite")
    if isinstance(value, int) and int(result) != value:
        raise GeneralConstraintError("max constant integer is not exactly representable")
    return result


def validate_max_constraint(record, variables):
    """Normalize a max IR record using canonical variable identities only.

    ``variables`` is a name-keyed mapping or set of canonical names. Duplicate
    operands and an operand equal to the result are mathematically valid and
    are retained. Source labels are metadata and may collide.
    """
    if not isinstance(record, dict) or record.get("kind") != "max":
        raise GeneralConstraintError("an explicit max general constraint is required")
    unknown = set(record) - {"kind", "name", "source_name", "result", "operands", "constant"}
    if unknown:
        raise GeneralConstraintError(f"unsupported max fields {sorted(unknown)}")
    name = _name(record.get("name"), "max name")
    source_name = record.get("source_name", "")
    if not isinstance(source_name, str) or "\x00" in source_name:
        raise GeneralConstraintError("max source_name must be a string without NUL")
    result = _name(record.get("result"), "max result")
    if result not in variables:
        raise GeneralConstraintError("max result must be a known canonical variable")
    operands = record.get("operands")
    if not isinstance(operands, list):
        raise GeneralConstraintError("max operands must be an explicit list of canonical variables")
    for operand in operands:
        _name(operand, "max operand")
        if operand not in variables:
            raise GeneralConstraintError("max operand must be a known canonical variable")
    constant = record.get("constant")
    if constant is not None:
        constant = _number(constant)
    if not operands and constant is None:
        raise GeneralConstraintError("max requires an operand or a constant")
    return {"kind": "max", "name": name, "source_name": source_name,
            "result": result, "operands": list(operands), "constant": constant}


def _reserve(base, used):
    name = base
    while name in used:
        name += "_"
    used.add(name)
    return name


def _reserve_indicator(base, used_variables, used_constraints):
    # SCIP also creates a slack variable and a linear row for every indicator.
    name = base
    while (name in used_constraints or "indlin_" + name in used_constraints
           or "indslack_" + name in used_variables):
        name += "_"
    used_constraints.update((name, "indlin_" + name))
    used_variables.add("indslack_" + name)
    return name


def build_max_constraint(model, record, native_variables, *, quicksum_fn,
                         used_variable_names, used_constraint_names):
    """Construct an exact extended formulation without modifying original vars.

    The two name sets are shared mutable registries for the entire native build.
    Auxiliary selectors are deliberately excluded from ``native_variables`` so
    result extraction continues to request exactly the original model vector.
    The return value is a JSON-compatible formulation receipt, not a solve result.
    """
    record = validate_max_constraint(record, native_variables)
    if not isinstance(used_variable_names, set) or not isinstance(used_constraint_names, set):
        raise GeneralConstraintError("max construction needs shared native name registries")
    if not set(native_variables) <= used_variable_names:
        raise GeneralConstraintError("native variable registry must include all original variables")
    constant = record["constant"]
    if constant is not None:
        infinity = model.infinity()
        if not isinstance(infinity, (int, float)) or not math.isfinite(infinity) or infinity <= 0:
            raise GeneralConstraintError("native infinity sentinel must be finite and positive")
        if abs(constant) >= infinity:
            raise GeneralConstraintError("max constant reaches the native infinity sentinel")
    terms = [native_variables[name] for name in record["operands"]]
    if constant is not None:
        terms.append(constant)
    if len(terms) > 1 and not callable(getattr(model, "addConsIndicator", None)):
        raise GeneralConstraintError("exact max requires the native linear indicator API")
    result = native_variables[record["result"]]
    prefix = f"__frontier_{record['name']}_max"
    receipt = {"kind": "max", "version": VERSION, "result": record["result"],
               "operands": record["operands"], "constant": constant,
               "formulation": "one_hot_native_indicators", "selector_variables": [],
               "lower_bound_constraints": [], "choice_constraint": None,
               "upper_bound_indicators": [], "equality_constraint": None,
               "original_variable_projection": "exact", "depends_on_objective": False}
    if len(terms) == 1:
        name = _reserve(prefix + "_eq", used_constraint_names)
        model.addCons(result == terms[0], name=name)
        receipt.update(formulation="single_term_equality", equality_constraint=name)
        return receipt
    selectors = []
    for index, term in enumerate(terms):
        lower_name = _reserve(f"{prefix}_lb_{index}", used_constraint_names)
        model.addCons(result >= term, name=lower_name)
        receipt["lower_bound_constraints"].append(lower_name)
        selector_name = _reserve(f"{prefix}_select_{index}", used_variable_names)
        selector = model.addVar(name=selector_name, vtype="B", lb=0.0, ub=1.0)
        selectors.append(selector)
        receipt["selector_variables"].append(selector_name)
        upper_name = _reserve_indicator(f"{prefix}_ub_{index}", used_variable_names, used_constraint_names)
        model.addConsIndicator(result <= term, binvar=selector, activeone=True, name=upper_name)
        receipt["upper_bound_indicators"].append(upper_name)
    name = _reserve(prefix + "_choice", used_constraint_names)
    model.addCons(quicksum_fn(selectors) == 1, name=name)
    receipt["choice_constraint"] = name
    return receipt
