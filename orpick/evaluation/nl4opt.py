"""Independently evaluate a candidate against original NL4Opt LP declarations.

This deliberately supports only ``linear`` and ``xy`` gold constraints, enough
for the preselected first test problem. Other declarations return ``unknown``.
The reference uses an explicit nonnegative continuous LP adapter assumption and
the operator labels, not an independently validated interpretation of the prose.
No candidate compiler, generated code, or model API is imported here.
"""
import math

import numpy as np
from scipy.optimize import linprog


TOLERANCE = 1e-7


class Unsupported(ValueError):
    """A shape or interpretation that this evaluation cannot safely resolve."""


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise Unsupported(f"Not a numeric scalar: {value!r}")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise Unsupported(f"Unsupported numeric expression: {value!r}") from exc
    if not math.isfinite(number):
        raise Unsupported("Nonfinite coefficients and bounds are unsupported")
    return number


def _keys(value, required, optional=()):
    if not isinstance(value, dict):
        raise Unsupported("Expected an object")
    missing, extra = set(required) - value.keys(), value.keys() - set(required) - set(optional)
    if missing or extra:
        raise Unsupported(f"Unsupported fields; missing={sorted(missing)}, extra={sorted(extra)}")


def _row(coefficients, variables, aliases):
    if not isinstance(coefficients, dict):
        raise Unsupported("Coefficients must be an object")
    row = np.zeros(len(variables))
    seen = set()
    for name, coefficient in coefficients.items():
        if name not in aliases:
            raise Unsupported(f"Unknown variable alias: {name!r}")
        canonical = aliases[name]
        if canonical in seen:
            raise Unsupported(f"Duplicate aliases in one expression: {canonical!r}")
        seen.add(canonical)
        row[variables.index(canonical)] = _number(coefficient)
    return row


def _append(rows, vector, sense, rhs, name):
    if sense not in ("<=", ">=", "=="):
        raise Unsupported(f"Unsupported relation: {sense!r}")
    # Positive row scaling must not turn a meaningful constraint into numerical
    # noise. Normalize before both HiGHS and residual/implication checks.
    scale = float(np.max(np.abs(vector)))
    if scale == 0:
        scale = abs(rhs)
    if scale:
        vector, rhs = vector / scale, rhs / scale
    if not np.all(np.isfinite(vector)) or not math.isfinite(rhs):
        raise Unsupported("Constraint scaling exceeds supported numeric range")
    if sense in ("<=", "=="):
        rows.append((vector, rhs, name))
    if sense in (">=", "=="):
        rows.append((-vector, -rhs, name))


def _reference(record):
    variables = record["vars"]
    if (not isinstance(variables, list) or not variables or
            any(not isinstance(v, str) or not v for v in variables) or
            len(set(variables)) != len(variables)):
        raise Unsupported("Gold vars must be distinct nonempty names")
    aliases = {v: v for v in variables}
    mentions = record.get("var_mention_to_first_var", {})
    if not isinstance(mentions, dict):
        raise Unsupported("Gold alias mapping must be an object")
    for alias, canonical in mentions.items():
        if canonical not in variables or (alias in aliases and aliases[alias] != canonical):
            raise Unsupported(f"Inconsistent gold alias: {alias!r}")
        aliases[alias] = canonical
    objective = record["obj_declaration"]
    _keys(objective, ("type", "direction", "name", "terms"))
    if objective["type"] != "objective" or objective["direction"] not in ("maximize", "minimize"):
        raise Unsupported("Unsupported gold objective")
    coefficients = _row(objective["terms"], variables, aliases)
    sense = "max" if objective["direction"] == "maximize" else "min"
    rows, warnings = [], []
    declarations = record["const_declarations"]
    if not isinstance(declarations, list):
        raise Unsupported("Gold constraints must be a list")
    operators = {"LESS_OR_EQUAL": "<=", "GREATER_OR_EQUAL": ">="}
    for index, declaration in enumerate(declarations):
        if not isinstance(declaration, dict):
            raise Unsupported("Each gold constraint must be an object")
        kind = declaration.get("type")
        if kind == "linear":
            _keys(declaration, ("type", "direction", "limit", "terms", "operator"))
            vector = _row(declaration["terms"], variables, aliases)
            rhs = _number(declaration["limit"])
        elif kind == "xy":
            _keys(declaration, ("type", "x_var", "direction", "y_var", "operator"))
            if declaration["x_var"] not in aliases or declaration["y_var"] not in aliases:
                raise Unsupported("Unknown alias in xy declaration")
            vector = np.zeros(len(variables))
            vector[variables.index(aliases[declaration["x_var"]])] += 1
            vector[variables.index(aliases[declaration["y_var"]])] -= 1
            rhs = 0.0
        else:
            raise Unsupported(f"Unsupported gold constraint type: {kind!r}")
        if declaration["operator"] not in operators:
            raise Unsupported(f"Unsupported gold operator: {declaration['operator']!r}")
        _append(rows, vector, operators[declaration["operator"]], rhs, f"gold_{index}")
        if not isinstance(declaration["direction"], str):
            raise Unsupported("Gold direction must be text")
        if declaration["direction"].strip().lower() in ("less than", "more than", "greater than"):
            warnings.append(f"gold_{index}: prose direction is '{declaration['direction']}' but "
                            f"the official operator is {declaration['operator']}; evaluating the label")
    for index, name in enumerate(variables):
        vector = np.zeros(len(variables))
        vector[index] = -1
        rows.append((vector, 0.0, f"nonnegative:{name}"))
    return variables, aliases, coefficients, sense, rows, warnings


def _candidate(model, variables, aliases, document):
    _keys(model, ("variables", "objective", "constraints"))
    if not isinstance(model["variables"], list) or not isinstance(model["constraints"], list):
        raise Unsupported("Candidate variables and constraints must be lists")
    mapping, rows, types = {}, [], {}
    for variable in model["variables"]:
        _keys(variable, ("name", "meaning", "source_name", "lb", "ub", "type"))
        name, source = variable["name"], variable["source_name"]
        if not isinstance(name, str) or not name or name in mapping:
            raise Unsupported("Candidate variable names must be distinct nonempty strings")
        if not isinstance(source, str) or source not in aliases or source not in document:
            raise Unsupported(f"Unknown source_name {source!r}; no fuzzy/positional mapping is allowed")
        canonical = aliases[source]
        if canonical in mapping.values():
            raise Unsupported(f"Multiple candidate variables map to {canonical!r}")
        if variable["type"] not in ("continuous", "integer", "binary"):
            raise Unsupported("Unsupported candidate variable type")
        if not isinstance(variable["meaning"], str):
            raise Unsupported("Variable meaning must be text")
        mapping[name], types[name] = canonical, variable["type"]
        vector = np.zeros(len(variables))
        vector[variables.index(canonical)] = 1
        lo = None if variable["lb"] is None else _number(variable["lb"])
        hi = None if variable["ub"] is None else _number(variable["ub"])
        if variable["type"] == "binary":
            lo, hi = max(0.0, lo) if lo is not None else 0.0, min(1.0, hi) if hi is not None else 1.0
        if lo is not None:
            rows.append((-vector, -lo, f"lower_bound:{name}"))
        if hi is not None:
            rows.append((vector, hi, f"upper_bound:{name}"))
    if set(mapping.values()) != set(variables):
        raise Unsupported("Candidate variables do not bijectively cover the gold variables")
    objective = model["objective"]
    _keys(objective, ("sense", "coefficients", "constant"))
    if objective["sense"] not in ("min", "max"):
        raise Unsupported("Unsupported candidate objective sense")
    coefficients = _row(objective["coefficients"], variables, mapping)
    constant = _number(objective["constant"])
    names = set()
    for constraint in model["constraints"]:
        _keys(constraint, ("name", "coefficients", "sense", "rhs", "source_text"))
        name = constraint["name"]
        if not isinstance(name, str) or not name or name in names:
            raise Unsupported("Constraint names must be distinct nonempty strings")
        if not isinstance(constraint["source_text"], str):
            raise Unsupported("Constraint source_text must be text")
        names.add(name)
        _append(rows, _row(constraint["coefficients"], variables, mapping),
                constraint["sense"], _number(constraint["rhs"]), name)
    return mapping, types, coefficients, objective["sense"], constant, rows


def _solve(coefficients, rows):
    return linprog(coefficients,
                   A_ub=np.array([r[0] for r in rows]) if rows else None,
                   b_ub=np.array([r[1] for r in rows]) if rows else None,
                   bounds=[(None, None)] * len(coefficients), method="highs",
                   options={"time_limit": 5.0})


def _violations(point, rows):
    return [{"constraint": name, "residual": float(np.dot(vector, point) - rhs)}
            for vector, rhs, name in rows
            if np.dot(vector, point) - rhs > TOLERANCE * (1 + abs(rhs))]


def _equivalence(reference_rows, candidate_rows, variables):
    """Check both inclusions by maximizing every target row over the source LP."""
    result = {"status": "equivalent", "method": "bidirectional LP row implication (numerical)",
              "tolerance": TOLERANCE, "counterexample": None}
    for label, source, target in (("candidate_not_reference", candidate_rows, reference_rows),
                                  ("reference_not_candidate", reference_rows, candidate_rows)):
        feasible = _solve(np.zeros(len(variables)), source)
        if feasible.status == 2:  # An empty source set implies every target constraint.
            continue
        if not feasible.success:
            return dict(result, status="unknown", reason=f"Source LP returned status {feasible.status}")
        for vector, rhs, name in target:
            optimum = _solve(-vector, source)
            if optimum.status == 3:
                # Produce a finite feasible witness, rather than inventing an unbounded ray.
                margin = max(1e-4, 10 * TOLERANCE * (1 + abs(rhs)))
                witness = _solve(np.zeros(len(variables)), source + [(-vector, -rhs-margin, "witness")])
                if not witness.success:
                    return dict(result, status="unknown", reason="Unbounded implication LP had no finite witness")
                point = witness.x
            elif optimum.success:
                point = optimum.x
                if np.dot(vector, point) - rhs <= TOLERANCE * (1 + abs(rhs)):
                    continue
            else:
                return dict(result, status="unknown", reason=f"Implication LP returned status {optimum.status}")
            if _violations(point, source) or not _violations(point, [(vector, rhs, name)]):
                return dict(result, status="unknown", reason="Numerical witness validation failed")
            return dict(result, status="different", counterexample={
                "direction": label, "solution": dict(zip(variables, map(float, point))),
                "violated_constraint": name, "residual": float(np.dot(vector, point) - rhs)})
    return result


def _observation(observation):
    """Accept the repository Observation serializer and the small flat test form."""
    if not isinstance(observation, dict):
        raise Unsupported("Observation must be an object")
    solution = observation.get("solution")
    if isinstance(solution, dict) and "assignment" in solution:
        solution = solution["assignment"]
    objective = observation.get("z", observation.get("objective"))
    return objective, solution


def evaluate_candidate(record, candidate_model, observation_dict):
    """Return independent checks; ``None``/``unknown`` never means verified.

    ``observation_dict`` normally comes from ``observation_to_dict`` (``z`` and
    ``solution.assignment``); ``objective`` plus a flat ``solution`` also works.
    Variable mapping uses only exact declared aliases quoted in the document.
    """
    result = {"evaluation_status": "unknown", "reference": None, "variable_mapping": None,
              "objective_match": None, "objective_expression_match": None,
              "returned_solution_feasible": None, "returned_solution_optimal": None,
              "reported_objective_consistent": None,
              "feasible_region_equivalence": {"status": "unknown"},
              "scope": "Official NL4Opt LP annotation agreement; not business-requirement validation",
              "limitations": ["Gold variables are interpreted as nonnegative continuous LP variables.",
                              "Numerical HiGHS checks use tolerance 1e-7, not an exact symbolic proof."]}
    try:
        variables, aliases, gold_c, gold_sense, gold_rows, warnings = _reference(record)
        solved = _solve(-gold_c if gold_sense == "max" else gold_c, gold_rows)
        result["reference"] = {"status": "optimal" if solved.success else "unknown",
                               "solver_status": int(solved.status), "warnings": warnings}
        if not solved.success:
            raise Unsupported(f"Reference LP is not optimal: {solved.message}")
        reference_objective = float(np.dot(gold_c, solved.x))
        result["reference"].update(objective=reference_objective,
                                   solution=dict(zip(variables, map(float, solved.x))))
        reported, solution = _observation(observation_dict)
        if reported is not None:
            reported = _number(reported)
            result["objective_match"] = bool(np.isclose(reported, reference_objective,
                                                        rtol=TOLERANCE, atol=TOLERANCE))
        mapping, types, candidate_c, sense, constant, candidate_rows = _candidate(
            candidate_model, variables, aliases, record["document"])
        result["variable_mapping"] = mapping
        result["objective_expression_match"] = bool(sense == gold_sense and
            abs(constant) <= TOLERANCE and np.allclose(candidate_c, gold_c, rtol=TOLERANCE, atol=TOLERANCE))
        if all(kind == "continuous" for kind in types.values()):
            result["feasible_region_equivalence"] = _equivalence(gold_rows, candidate_rows, variables)
        else:
            result["feasible_region_equivalence"] = {
                "status": "unknown", "reason": "Integer/binary candidate domain; LP relaxation is not an equivalence proof"}
        if solution is not None:
            if not isinstance(solution, dict) or set(solution) != set(mapping):
                raise Unsupported("Returned solution must use exactly the candidate variable names")
            point = np.zeros(len(variables))
            for name, canonical in mapping.items():
                point[variables.index(canonical)] = _number(solution[name])
            violations = _violations(point, gold_rows)
            actual = float(np.dot(gold_c, point))
            result.update(returned_solution_feasible=not violations,
                          returned_solution_reference_objective=actual,
                          returned_solution_violations=violations,
                          returned_solution_optimal=not violations and bool(np.isclose(
                              actual, reference_objective, rtol=TOLERANCE, atol=TOLERANCE)))
            candidate_violations = _violations(point, candidate_rows)
            integral = all(kind == "continuous" or abs(_number(solution[name]) - round(_number(solution[name]))) <= TOLERANCE
                           for name, kind in types.items())
            result["returned_solution_candidate_feasible"] = not candidate_violations and integral
            if reported is not None:
                result["reported_objective_consistent"] = bool(np.isclose(
                    reported, np.dot(candidate_c, point) + constant, rtol=TOLERANCE, atol=TOLERANCE))
        result["evaluation_status"] = "ok"
    except (Unsupported, KeyError, TypeError, ValueError) as exc:
        result["reason"] = str(exc)
    return result
