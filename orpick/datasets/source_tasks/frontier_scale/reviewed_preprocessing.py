"""Narrow, pinned permissions and pure mathematical preprocessing checks.

This module does not seed an RNG, read reference solutions, construct a model,
or call a solver. A seed permission is not a mathematical validation result.
The Bettinelli check proves equality of the *binary* feasible set and objective;
its clique relaxation is allowed to be stronger than the edge relaxation.
"""
from __future__ import annotations

import math
import re


BETTINELLI_SOURCE_SHA256 = "05a89332450ee779a1946648f9c55924fd5c288bfb514c3a2d498f0ae283dc6b"
LAI_SOURCE_SHA256 = "745b732eebde0c70f2fa77fa8e670f85443022483f29231089adeb0a09dfb627"
DEFAULT_REVIEW_LIMITS = {
    "max_variables": 200_000,
    "max_rows": 500_000,
    "max_input_edges": 1_000_000,
    "max_linear_terms": 10_000_000,
    "max_clique_pair_checks": 5_000_000,
}


class ReviewedPreprocessingError(ValueError):
    """The supplied representation fails the reviewed equivalence contract."""


class ReviewedPreprocessingPending(ReviewedPreprocessingError):
    """An explicit review resource/numeric boundary needs separate handling."""


def reviewed_seed0_permission(task_id, source_sha256, *, seed=0):
    """Return only the scope authorized for the exact pinned source program."""
    pins = {"bettinelli2017": BETTINELLI_SOURCE_SHA256, "lai2021": LAI_SOURCE_SHA256}
    if task_id not in pins or source_sha256 != pins[task_id] or type(seed) is not int or seed != 0:
        raise ReviewedPreprocessingError("no reviewed seed permission for this task/source/seed")
    return {
        "task_id": task_id,
        "source_sha256": source_sha256,
        "seed": 0,
        "seed_scope": "isolated source-AST preprocessing RNG only",
        "may_change_native_instance_data": False,
        "may_seed_global_rng": False,
        "scope": "clique_cover_requires_post_capture_equivalence_check" if task_id == "bettinelli2017" else "warm_start_values_only",
        "post_capture_validator": "validate_bettinelli_clique_ir" if task_id == "bettinelli2017" else None,
        "equivalence_validated": False,
        "solver_called": False,
        "ready_for_comparison": False,
    }


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReviewedPreprocessingError("finite numeric coefficient required")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ReviewedPreprocessingPending("coefficient exceeds finite binary64 review domain") from error
    if not math.isfinite(result):
        raise ReviewedPreprocessingError("non-finite coefficient")
    if isinstance(value, int) and int(result) != value:
        raise ReviewedPreprocessingPending("integer coefficient is not exactly representable as binary64")
    return result


def _index(value, n):
    if type(value) is not int or not 0 <= value < n:
        raise ReviewedPreprocessingError("conflict endpoint outside the declared item domain")
    return value


def _linear(expression, canonical, remaining_terms):
    if not isinstance(expression, dict) or set(expression) != {"constant", "linear", "quadratic"}:
        raise ReviewedPreprocessingError("closed polynomial expression required")
    if expression["quadratic"] != [] or not isinstance(expression["linear"], dict):
        raise ReviewedPreprocessingError("Bettinelli permits only linear expressions")
    if len(expression["linear"]) > remaining_terms:
        raise ReviewedPreprocessingPending("Bettinelli review limit exceeded: max_linear_terms")
    coefficients = {}
    for name, value in expression["linear"].items():
        if name not in canonical:
            raise ReviewedPreprocessingError("unknown canonical variable in expression")
        value = _number(value)
        if value != 0:
            coefficients[name] = value
    return _number(expression["constant"]), coefficients, len(expression["linear"])


def validate_bettinelli_clique_ir(instance, ir, *, limits=None):
    """Prove exact binary feasible-set and objective equality with edge KPCG.

    A complete source capture and pinned source/seed binding are caller gates.
    On success return a canonical item bijection and a proof receipt. No source
    name is used as an overwrite-prone dictionary key. Invalid structure raises
    ``ReviewedPreprocessingError``; resource/numeric limits raise its typed
    ``ReviewedPreprocessingPending`` subclass. No gold or solution is required.
    """
    try:
        return _validate_bettinelli(instance, ir, limits)
    except ReviewedPreprocessingError:
        raise
    except (KeyError, TypeError, IndexError, AttributeError, ValueError, OverflowError) as error:
        raise ReviewedPreprocessingError(f"malformed Bettinelli review input: {error}") from error


def _validate_bettinelli(instance, ir, limits):
    budgets = dict(DEFAULT_REVIEW_LIMITS)
    if limits is not None:
        if not isinstance(limits, dict) or set(limits) - set(budgets):
            raise ReviewedPreprocessingError("unknown review limit")
        budgets.update(limits)
    if any(type(value) is not int or value < 0 for value in budgets.values()):
        raise ReviewedPreprocessingError("review limits must be nonnegative integers")

    n = instance["num_items"]
    if type(n) is not int or n < 0 or instance["conflict_graph"]["num_vertices"] != n:
        raise ReviewedPreprocessingError("item and conflict-graph vertex domains differ")
    variables, rows, edges = ir["variables"], ir["constraints"], instance["conflict_graph"]["edges"]
    if not all(isinstance(value, list) for value in (variables, rows, edges)):
        raise ReviewedPreprocessingError("explicit variable, row and edge lists required")
    for count, limit in ((n, "max_variables"), (len(variables), "max_variables"), (len(rows), "max_rows"), (len(edges), "max_input_edges")):
        if count > budgets[limit]:
            raise ReviewedPreprocessingPending(f"Bettinelli review limit exceeded: {limit}")
    if len(variables) != n:
        raise ReviewedPreprocessingError("exactly one original binary variable per item required")
    profits, weights = instance["items"]["profits"], instance["items"]["weights"]
    if not isinstance(profits, list) or not isinstance(weights, list) or len(profits) != n or len(weights) != n:
        raise ReviewedPreprocessingError("complete original profit/weight arrays required")
    capacity = _number(instance["capacity"])
    profits, weights = list(map(_number, profits)), list(map(_number, weights))

    allowed = {"schema", "name", "variables", "objective", "constraints", "general_constraints", "parameters", "required_capabilities", "construction_complete", "construction_limits", "runtime_result_bound"}
    if set(ir) - allowed or ir.get("schema") != "frontier-symbolic-model-v1" or ir.get("construction_complete") is not True:
        raise ReviewedPreprocessingError("complete closed canonical model schema required")
    if ir.get("general_constraints", []) != []:
        raise ReviewedPreprocessingError("unreviewed general constraints")
    item_to_canonical = [None] * n
    canonical = set()
    for variable in variables:
        if not isinstance(variable, dict) or set(variable) != {"name", "source_name", "type", "lb", "ub"}:
            raise ReviewedPreprocessingError("closed original binary variable declaration required")
        name = variable["name"]
        if not isinstance(name, str) or not name or name in canonical:
            raise ReviewedPreprocessingError("duplicate/invalid canonical variable identity")
        match = re.fullmatch(r"x\[(\d+)\]", variable["source_name"])
        if match is None:
            raise ReviewedPreprocessingError("unreviewed source variable family")
        item = int(match.group(1))
        if not 0 <= item < n or variable["source_name"] != f"x[{item}]" or item_to_canonical[item] is not None:
            raise ReviewedPreprocessingError("duplicate/invalid original item variable identity")
        if variable["type"] != "binary" or _number(variable["lb"]) != 0 or _number(variable["ub"]) != 1:
            raise ReviewedPreprocessingError("original binary domain changed")
        item_to_canonical[item] = name
        canonical.add(name)
    if any(name is None for name in item_to_canonical):
        raise ReviewedPreprocessingError("incomplete original item variable bijection")
    canonical_to_item = {name: item for item, name in enumerate(item_to_canonical)}

    graph = set()
    for edge in edges:
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            raise ReviewedPreprocessingError("original simple conflict edges required")
        left, right = _index(edge[0], n), _index(edge[1], n)
        if left == right:
            raise ReviewedPreprocessingError("self conflict outside reviewed simple-graph domain")
        graph.add((min(left, right), max(left, right)))

    objective = ir["objective"]
    if not isinstance(objective, dict) or set(objective) != {"sense", "expression"} or objective["sense"] != "max":
        raise ReviewedPreprocessingError("original maximization objective required")
    constant, coefficients, objective_terms = _linear(objective["expression"], canonical, budgets["max_linear_terms"])
    expected = {name: profits[item] for item, name in enumerate(item_to_canonical) if profits[item] != 0}
    if constant != 0 or coefficients != expected:
        raise ReviewedPreprocessingError("original profit objective changed")

    capacity_seen, row_names, clique_indices, covered = False, set(), set(), set()
    clique_pair_checks, linear_terms = 0, objective_terms
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"name", "source_name", "sense", "expression", "rhs"}:
            raise ReviewedPreprocessingError("closed original row declaration required")
        if not isinstance(row["name"], str) or not row["name"] or row["name"] in row_names:
            raise ReviewedPreprocessingError("duplicate/invalid canonical row identity")
        row_names.add(row["name"])
        if row["sense"] != "<=" or _number(row["rhs"]) != 0:
            raise ReviewedPreprocessingError("source row normalization/sense changed")
        constant, coefficients, row_terms = _linear(row["expression"], canonical, budgets["max_linear_terms"] - linear_terms)
        linear_terms += row_terms
        if row["source_name"] == "capacity":
            expected = {name: weights[item] for item, name in enumerate(item_to_canonical) if weights[item] != 0}
            if capacity_seen or constant != -capacity or coefficients != expected:
                raise ReviewedPreprocessingError("original unique capacity row changed")
            capacity_seen = True
            continue
        match = re.fullmatch(r"clique_(\d+)", row["source_name"])
        if match is None or int(match.group(1)) in clique_indices or row["source_name"] != f"clique_{int(match.group(1))}":
            raise ReviewedPreprocessingError("additional or ambiguous unreviewed row")
        clique_indices.add(int(match.group(1)))
        if constant != -1 or len(coefficients) < 2 or any(value != 1 for value in coefficients.values()):
            raise ReviewedPreprocessingError("original unit clique inequality required")
        members = list(coefficients)
        clique_pair_checks += len(members) * (len(members) - 1) // 2
        if clique_pair_checks > budgets["max_clique_pair_checks"]:
            raise ReviewedPreprocessingPending("Bettinelli review limit exceeded: max_clique_pair_checks")
        # Canonical identities are resolved only through the verified bijection.
        for index, left_name in enumerate(members):
            left = canonical_to_item[left_name]
            for right_name in members[index + 1:]:
                right = canonical_to_item[right_name]
                pair = (min(left, right), max(left, right))
                if pair not in graph:
                    raise ReviewedPreprocessingError("clique row contains a non-conflict pair")
                covered.add(pair)
    if not capacity_seen or clique_indices != set(range(len(clique_indices))):
        raise ReviewedPreprocessingError("missing original capacity row or ambiguous clique enumeration")
    if covered != graph:
        raise ReviewedPreprocessingError("original conflict edge missing from clique cover")
    return {
        "validated": True,
        "task_id": "bettinelli2017",
        "reviewed_source_sha256": BETTINELLI_SOURCE_SHA256,
        "exact_binary_feasible_set": True,
        "objective_identical": True,
        "lp_relaxation_equality_claimed": False,
        "item_to_canonical": item_to_canonical,
        "num_original_items": n,
        "num_original_edges": len(graph),
        "num_cliques": len(clique_indices),
        "clique_pair_checks": clique_pair_checks,
        "proof": "True-clique inequalities follow from pairwise binary conflicts; covering every original edge gives the reverse implication. The bijective binary domains, capacity and profit objective are unchanged.",
        "solver_called": False,
        "reference_solution_read": False,
        "ready_for_comparison": False,
    }
