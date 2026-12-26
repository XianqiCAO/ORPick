"""Strict linear/quadratic Frontier IR import through PySCIPOpt.

This module does not execute source programs or read reference solutions.  A
native incumbent is returned in the complete original variable space; source
decoding and independent business verification remain separate requirements.
The SCIP memory setting supplements, and never replaces, the worker guard.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import time
from typing import Any


BACKEND_VERSION = "frontier-pyscipopt-v1"
IR_SCHEMA = "frontier-symbolic-model-v1"
SUPPORTED_CAPABILITIES = frozenset(("linear", "quadratic", "nonlinear", "indicator", "general_max"))


class SCIPImportError(ValueError):
    """Invalid mathematical input; no model has been silently repaired."""
    __frontier_fatal__ = True


class SCIPNotApplicable(SCIPImportError):
    def __init__(self, reason_code: str, message: str):
        self.reason_code = reason_code
        super().__init__(message)


def _number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SCIPImportError(f"{where} must be a finite real number")
    original = value
    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise SCIPImportError(f"{where} must be finite") from None
    if not math.isfinite(value):
        raise SCIPImportError(f"{where} must be finite")
    if isinstance(original, int) and int(value) != original:
        raise SCIPNotApplicable("inexact_integer", f"{where} is not exactly representable in the native floating interface")
    return value


def _name(value, where):
    if not isinstance(value, str) or not value or "\x00" in value:
        raise SCIPImportError(f"{where} must be a nonempty string without NUL")
    return value


def _expression(value, variables, where):
    if not isinstance(value, dict):
        raise SCIPImportError(f"{where} must use the sparse polynomial expression schema")
    if "nonlinear" in value:
        if set(value) != {"nonlinear"}:
            raise SCIPNotApplicable("mixed_expression_schema", f"{where}: nonlinear tree must be an explicit standalone expression")
        try:
            from .nonlinear import validate_nonlinear
            validate_nonlinear(value["nonlinear"], variables)
        except ImportError as exc:
            raise SCIPNotApplicable("nonlinear_adapter_unavailable", "nonlinear compiler is unavailable") from exc
        except ValueError as exc:
            raise SCIPNotApplicable("nonlinear_validation", f"{where}: {exc}") from exc
        return {"nonlinear": value["nonlinear"]}
    unknown = set(value) - {"constant", "linear", "quadratic"}
    if unknown:
        raise SCIPNotApplicable("unsupported_expression", f"{where}: unsupported expression fields {sorted(unknown)}")
    linear, quadratic = value.get("linear", {}), value.get("quadratic", [])
    if not isinstance(linear, dict) or not isinstance(quadratic, list):
        raise SCIPImportError(f"{where}: linear must be a mapping and quadratic a list")
    clean_linear, quadratic_groups = {}, {}
    for name, coefficient in linear.items():
        if name not in variables:
            raise SCIPImportError(f"{where}: unknown variable {name!r}")
        coefficient = _number(coefficient, f"{where} coefficient")
        if coefficient:
            clean_linear[name] = coefficient
    for term in quadratic:
        if not isinstance(term, dict) or set(term) != {"variables", "coefficient"}:
            raise SCIPImportError(f"{where}: malformed quadratic term")
        names = term["variables"]
        if not isinstance(names, list) or len(names) != 2 or any(name not in variables for name in names):
            raise SCIPImportError(f"{where}: quadratic term requires two known variable names")
        coefficient = _number(term["coefficient"], f"{where} quadratic coefficient")
        if coefficient:
            quadratic_groups.setdefault(tuple(sorted(names)), []).append(coefficient)
    clean_quadratic = []
    for names, coefficients in quadratic_groups.items():
        try:
            coefficient = _number(math.fsum(coefficients), f"{where} aggregate quadratic coefficient")
        except OverflowError as exc:
            raise SCIPNotApplicable("coefficient_overflow", f"{where}: quadratic coefficient aggregation overflow") from exc
        if coefficient:
            clean_quadratic.append({"variables": list(names), "coefficient": coefficient})
    return {"constant": _number(value.get("constant", 0), f"{where} constant"),
            "linear": clean_linear, "quadratic": clean_quadratic}


def validate_ir(ir, *, _owned_callback_validated=False):
    """Validate every mathematical component before importing a native model."""
    if not isinstance(ir, dict) or ir.get("schema") != IR_SCHEMA:
        raise SCIPImportError(f"expected {IR_SCHEMA}")
    allowed = {"schema", "name", "variables", "objective", "constraints", "general_constraints", "parameters",
               "required_capabilities", "construction_complete", "construction_limits", "runtime_result_bound",
               "nonlinear_constraints", "sos_constraints", "callbacks", "lazy_constraints", "multiple_models",
               "iterative_workflow", "bilevel"}
    if set(ir) - allowed:
        raise SCIPNotApplicable("unknown_model_field", f"unsupported model fields {sorted(set(ir) - allowed)}")
    if "construction_complete" in ir and type(ir["construction_complete"]) is not bool:
        raise SCIPImportError("construction_complete must be an explicit boolean")
    if ir.get("construction_complete") is False and not _owned_callback_validated:
        raise SCIPNotApplicable("incomplete_construction", "model construction requires a complete owned workflow")
    capabilities = ir.get("required_capabilities", [])
    if not isinstance(capabilities, list) or any(not isinstance(c, str) for c in capabilities):
        raise SCIPImportError("required_capabilities must be a list of strings")
    unknown = set(capabilities) - SUPPORTED_CAPABILITIES - ({"callback"} if _owned_callback_validated else set())
    if unknown:
        raise SCIPNotApplicable("unsupported_capability", f"unsupported required capabilities: {sorted(unknown)}")
    # Special constraints and dynamic workflows cannot disappear during import.
    for key in ("nonlinear_constraints", "sos_constraints", "callbacks",
                "lazy_constraints", "multiple_models", "iterative_workflow", "bilevel"):
        if ir.get(key):
            raise SCIPNotApplicable("unsupported_workflow", f"{key} requires a dedicated faithful importer")
    records = ir.get("variables")
    if not isinstance(records, list):
        raise SCIPImportError("variables must be a list")
    variables = {}
    for record in records:
        if not isinstance(record, dict):
            raise SCIPImportError("variable must be a mapping")
        unknown = set(record) - {"name", "source_name", "type", "lb", "ub"}
        if unknown:
            raise SCIPNotApplicable("unknown_variable_field", f"unsupported variable fields {sorted(unknown)}")
        name = _name(record.get("name"), "variable name")
        if name in variables:
            raise SCIPImportError(f"duplicate canonical variable name {name!r}")
        kind = record.get("type")
        if kind not in ("continuous", "integer", "binary"):
            raise SCIPNotApplicable("unsupported_domain", f"unsupported variable domain {kind!r}")
        if "lb" not in record or "ub" not in record:
            raise SCIPImportError(f"explicit lb/ub (including null for infinity) required: {name}")
        lb = None if record["lb"] is None else _number(record["lb"], f"{name} lower bound")
        ub = None if record["ub"] is None else _number(record["ub"], f"{name} upper bound")
        if lb is not None and ub is not None and lb > ub:
            raise SCIPImportError(f"inconsistent variable bounds: {name}")
        # addVar(B) otherwise silently clamps bounds outside [0,1].
        if kind == "binary" and (lb is None or ub is None or lb < 0 or ub > 1):
            raise SCIPImportError(f"binary bounds must explicitly lie in [0,1]: {name}")
        source_name = record.get("source_name", name)
        if not isinstance(source_name, str):
            raise SCIPImportError("source variable label must be a string")
        variables[name] = {"name": name, "source_name": source_name, "type": kind, "lb": lb, "ub": ub}
    objective = ir.get("objective")
    if not isinstance(objective, dict) or objective.get("sense") not in ("min", "max"):
        raise SCIPImportError("objective must declare sense min/max")
    if set(objective) - {"sense", "expression"}:
        raise SCIPNotApplicable("unknown_objective_field", "objective contains unsupported fields")
    clean_objective = {"sense": objective["sense"],
                       "expression": _expression(objective.get("expression"), variables, "objective")}
    constraints, names = [], set()
    if not isinstance(ir.get("constraints"), list):
        raise SCIPImportError("constraints must be a list")
    for record in ir["constraints"]:
        if not isinstance(record, dict):
            raise SCIPImportError("constraint must be a mapping")
        unknown = set(record) - {"name", "source_name", "sense", "expression", "rhs", "lazy"}
        if unknown:
            raise SCIPNotApplicable("unknown_constraint_field", f"unsupported constraint fields {sorted(unknown)}")
        name = _name(record.get("name"), "constraint name")
        if name in names:
            raise SCIPImportError(f"duplicate canonical constraint name {name!r}")
        names.add(name)
        if record.get("sense") not in ("<=", ">=", "=="):
            raise SCIPImportError(f"constraint {name}: unsupported comparison sense")
        lazy = record.get("lazy", 0)
        if type(lazy) is not int or lazy not in (0, 1, 2, 3):
            raise SCIPNotApplicable("unsupported_lazy_row", "only explicit mandatory lazy rows 0/1/2/3 can be enforced statically")
        constraints.append({"name": name, "sense": record["sense"],
                            "expression": _expression(record.get("expression"), variables, name),
                            "rhs": _number(record.get("rhs"), f"{name} RHS"), "lazy": lazy})
    general = ir.get("general_constraints", [])
    if not isinstance(general, list):
        raise SCIPImportError("general_constraints must be a list")
    general_constraints = []
    for record in general:
        if isinstance(record, dict) and record.get("kind") == "max":
            from .general_constraints import GeneralConstraintError, validate_max_constraint
            try:
                normalized_max = validate_max_constraint(record, variables)
            except GeneralConstraintError as exc:
                raise SCIPNotApplicable("general_max_validation", str(exc)) from exc
            name = normalized_max["name"]
            if name in names: raise SCIPImportError(f"duplicate canonical constraint name {name!r}")
            names.add(name)
            general_constraints.append(normalized_max)
            continue
        if not isinstance(record, dict) or record.get("kind") != "indicator":
            raise SCIPNotApplicable("unsupported_general_constraint", "only explicit linear binary indicators and exact max equalities are supported")
        unknown = set(record) - {"kind", "name", "source_name", "binvar", "active", "expression", "sense", "rhs"}
        if unknown:
            raise SCIPNotApplicable("unknown_general_constraint_field", f"unsupported indicator fields {sorted(unknown)}")
        name = _name(record.get("name"), "indicator name")
        if name in names: raise SCIPImportError(f"duplicate canonical constraint name {name!r}")
        names.add(name)
        binary = record.get("binvar")
        if binary not in variables or variables[binary]["type"] != "binary":
            raise SCIPImportError("indicator trigger must be a known binary variable")
        if type(record.get("active")) is not bool or record.get("sense") not in ("<=", ">=", "=="):
            raise SCIPImportError("indicator requires boolean active and explicit sense")
        expression = _expression(record.get("expression"), variables, name)
        if _requires_lift(expression):
            raise SCIPNotApplicable("nonlinear_indicator", "native indicator requires a linear expression")
        general_constraints.append({"kind": "indicator", "name": name, "binvar": binary, "active": record["active"],
                                    "sense": record["sense"], "expression": expression,
                                    "rhs": _number(record.get("rhs"), f"{name} RHS")})
    expressions = [clean_objective["expression"]] + [row["expression"] for row in constraints]
    observed = {"linear"}
    if any("nonlinear" in expr for expr in expressions): observed.add("nonlinear")
    if any(expr.get("quadratic") for expr in expressions): observed.add("quadratic")
    if any(row["kind"] == "indicator" for row in general_constraints): observed.add("indicator")
    if any(row["kind"] == "max" for row in general_constraints): observed.add("general_max")
    return {"name": _name(ir.get("name", "frontier"), "model name"), "variables": variables,
            "constraints": constraints, "objective": clean_objective,
            "general_constraints": general_constraints,
            "source_parameters": ir.get("parameters", {}),
            "required_capabilities": sorted(set(capabilities) | observed)}


def _requires_lift(expression):
    return "nonlinear" in expression or bool(expression.get("quadratic"))


def evaluate_expression(expression, assignments):
    """Evaluate the original polynomial, including its constant, independently."""
    if "sparse_model" in expression:
        sparse = expression["sparse_model"]
        arrays = sparse.arrays
        values = [_number(assignments[str(name)], "sparse assignment") for name in arrays["var_names"]]
        terms = [float(arrays["objective_constant"].item())]
        terms.extend(float(coefficient) * value for coefficient, value in zip(arrays["linear_objective"], values))
        terms.extend(float(coefficient) * values[int(row)] * values[int(column)]
                     for row, column, coefficient in zip(arrays["quadratic_rows"], arrays["quadratic_columns"],
                                                         arrays["quadratic_coefficients"]))
        return _number(math.fsum(terms), "original sparse objective")
    if "nonlinear" in expression:
        from .nonlinear import evaluate_nonlinear
        return _number(evaluate_nonlinear(expression["nonlinear"], assignments), "original nonlinear objective")
    terms = [expression["constant"]]
    terms.extend(coefficient * assignments[name] for name, coefficient in expression["linear"].items())
    terms.extend(term["coefficient"] * assignments[term["variables"][0]] * assignments[term["variables"][1]]
                 for term in expression["quadratic"])
    result = math.fsum(terms)
    if not math.isfinite(result):
        raise SCIPImportError("original objective evaluated to a non-finite number")
    return result


def _check_native_range(normalized, infinity):
    """A finite Python 1e20 must not silently become SCIP's infinity."""
    def check(value, where):
        if value is not None and abs(value) >= infinity:
            raise SCIPNotApplicable("native_number_range", f"{where} reaches SCIP's infinity sentinel")
    for name, variable in normalized["variables"].items():
        check(variable["lb"], f"{name} lower bound")
        check(variable["ub"], f"{name} upper bound")
    def tree(value, label):
        if isinstance(value, bool): raise SCIPImportError(f"{label}: boolean mathematical literal")
        if isinstance(value, (int, float)): check(_number(value, label), label)
        elif isinstance(value, dict):
            for child in value.values(): tree(child, label)
        elif isinstance(value, list):
            for child in value: tree(child, label)
    algebraic_rows = normalized["constraints"] + [
        row for row in normalized["general_constraints"] if row["kind"] == "indicator"]
    for label, expression in [("objective", normalized["objective"]["expression"])] + [
            (row["name"], row["expression"]) for row in algebraic_rows]:
        tree(expression, label)
    for row in algebraic_rows:
        check(row["rhs"], f"{row['name']} RHS")
        if "nonlinear" not in row["expression"]:
            check(row["rhs"] - row["expression"]["constant"], f"{row['name']} normalized RHS")
    for row in normalized["general_constraints"]:
        if row["kind"] == "max": check(row["constant"], f"{row['name']} max constant")


def expression_to_scip(expression, variables, *, quicksum_fn=None, scip_api=None, native_infinity=1e20):
    """Compile a validated sparse polynomial; useful for owned lazy handlers."""
    clean = _expression(expression, variables, "expression")
    for number in ([clean["constant"]] + list(clean["linear"].values()) +
                   [term["coefficient"] for term in clean["quadratic"]]) if "nonlinear" not in clean else []:
        if abs(number) >= native_infinity:
            raise SCIPNotApplicable("native_number_range", "expression reaches SCIP's infinity sentinel")
    if "nonlinear" in clean:
        if scip_api is None:
            import pyscipopt as scip_api
        from .nonlinear import compile_nonlinear
        try:
            return compile_nonlinear(clean["nonlinear"], variables, scip_api)
        except ValueError as exc:
            raise SCIPNotApplicable("nonlinear_compilation", str(exc)) from exc
    if quicksum_fn is None:
        from pyscipopt import quicksum as quicksum_fn
    terms = [clean["constant"]]
    terms.extend(coefficient * variables[name] for name, coefficient in clean["linear"].items())
    terms.extend(term["coefficient"] * variables[term["variables"][0]] * variables[term["variables"][1]]
                 for term in clean["quadratic"])
    return quicksum_fn(terms)


def _checked_native_constraint(constraint, infinity):
    """Check native symbolic normalization before SCIP can clip finite values.

    PySCIPOpt ExprCons exposes its pre-import bounds.  Polynomial constants may
    already have moved into those bounds, even when the IR used a nonlinear
    wrapper.  These checks do not depend on a solver run.
    """
    for attribute in ("_lhs", "_rhs"):
        value = getattr(constraint, attribute, None)
        if value is not None and abs(_number(value, "compiled constraint bound")) >= infinity:
            raise SCIPNotApplicable("native_number_range", "compiled constraint bound reaches SCIP's infinity sentinel")
    expression = getattr(constraint, "expr", None)
    terms = getattr(expression, "terms", None)
    if isinstance(terms, dict):
        for value in terms.values():
            if abs(_number(value, "compiled coefficient")) >= infinity:
                raise SCIPNotApplicable("native_number_range", "compiled coefficient reaches SCIP's infinity sentinel")
    return constraint


def constraint_to_scip(row, variables, *, quicksum_fn=None, native_infinity=1e20):
    if not isinstance(row, dict) or row.get("sense") not in ("<=", ">=", "=="):
        raise SCIPImportError("constraint requires an explicit comparison sense")
    unknown = set(row) - {"name", "source_name", "sense", "expression", "rhs", "lazy"}
    if unknown:
        raise SCIPNotApplicable("unknown_constraint_field", f"unsupported constraint fields {sorted(unknown)}")
    lazy = row.get("lazy", 0)
    if type(lazy) is not int or lazy not in (0, 1, 2, 3):
        raise SCIPNotApplicable("unsupported_lazy_row", "constraint has an unreviewed lazy/user-cut mode")
    rhs = _number(row.get("rhs"), "constraint RHS")
    clean = _expression(row.get("expression"), variables, "constraint")
    if abs(rhs) >= native_infinity or ("nonlinear" not in clean and abs(rhs - clean["constant"]) >= native_infinity):
        raise SCIPNotApplicable("native_number_range", "constraint normalized RHS reaches SCIP's infinity sentinel")
    value = expression_to_scip(clean, variables, quicksum_fn=quicksum_fn, native_infinity=native_infinity)
    constraint = value <= rhs if row["sense"] == "<=" else value >= rhs if row["sense"] == ">=" else value == rhs
    return _checked_native_constraint(constraint, native_infinity)


@dataclass
class BuiltSCIP:
    model: Any
    variables: dict
    original_objective: dict
    reformulation: dict
    metadata: dict


def build_sparse_model(sparse, *, model_factory=None, quicksum_fn=None):
    """Import a source-bound sparse model row by row, without a giant dict IR.

    Sparse loading/augmentation and source semantics are checked elsewhere.
    This importer does not certify that a base NPZ includes missing lazy rows
    or lower-level optimality conditions.
    """
    from .sparse import SparseModel, SparseModelError, validate_structure
    if not isinstance(sparse, SparseModel):
        raise SCIPImportError("expected a validated source-bound SparseModel")
    try:
        structure_check = validate_structure(sparse)
    except SparseModelError as exc:
        raise SCIPImportError(f"invalid sparse structure: {exc}") from exc
    if model_factory is None or quicksum_fn is None:
        from pyscipopt import Model, quicksum
        model_factory = model_factory or Model
        quicksum_fn = quicksum_fn or quicksum
    model = model_factory("frontier_sparse")
    infinity, arrays = model.infinity(), sparse.arrays
    # Validate vector ranges without converting the entire sparse model to
    # nested Python objects; integer arrays cannot be silently rounded either.
    import numpy as np
    for key in ("lower_bounds", "upper_bounds", "coefficients", "rhs", "linear_objective",
                "objective_constant", "quadratic_coefficients"):
        array = arrays[key]
        if array.dtype.kind in "iu" and (bool(np.any(array > 2**53 - 1)) or
                                         array.dtype.kind == "i" and bool(np.any(array < -(2**53 - 1)))):
            raise SCIPNotApplicable("inexact_integer", f"{key} exceeds the conservative exact native integer range")
        finite = np.isfinite(array)
        if key not in ("lower_bounds", "upper_bounds") and not bool(np.all(finite)):
            raise SCIPImportError(f"{key} contains non-finite coefficients")
        if bool(np.any(np.where(finite, np.abs(array), 0) >= infinity)):
            raise SCIPNotApplicable("native_number_range", f"{key} reaches SCIP's infinity sentinel")
    names = [str(name) for name in arrays["var_names"]]
    if len(set(names)) != len(names) or any(not name for name in names):
        raise SCIPImportError("sparse original variable names must be nonempty and unique")
    if (bool(np.any(np.isnan(arrays["lower_bounds"]))) or bool(np.any(np.isnan(arrays["upper_bounds"])))
            or bool(np.any(np.isposinf(arrays["lower_bounds"]))) or bool(np.any(np.isneginf(arrays["upper_bounds"])))
            or bool(np.any(arrays["lower_bounds"] > arrays["upper_bounds"]))):
        raise SCIPImportError("sparse variable bounds contain an invalid or empty domain")
    variables, ordered = {}, []
    for index, name in enumerate(names):
        lower, upper = float(arrays["lower_bounds"][index]), float(arrays["upper_bounds"][index])
        variable = model.addVar(name=name, vtype="I" if int(arrays["integer_mask"][index]) else "C",
                                lb=None if math.isinf(lower) else lower, ub=None if math.isinf(upper) else upper)
        variables[name] = variable; ordered.append(variable)
    for index, columns, coefficients, sense, rhs in sparse.iter_linear_rows():
        # An NPZ may contain duplicate COO entries. Combine them before native
        # import so cancellation/overflow is explicit rather than native clipping.
        grouped = {}
        for column, coefficient in zip(columns, coefficients):
            grouped.setdefault(int(column), []).append(float(coefficient))
        terms = []
        for column, coefficients in grouped.items():
            coefficient = _number(math.fsum(coefficients), "sparse row aggregate coefficient")
            if abs(coefficient) >= infinity:
                raise SCIPNotApplicable("native_number_range", "sparse row aggregate reaches native infinity")
            if coefficient: terms.append(coefficient * ordered[column])
        value = quicksum_fn(terms)
        relation = value <= rhs if sense == -1 else value >= rhs if sense == 1 else value == rhs
        model.addCons(_checked_native_constraint(relation, infinity), name=f"r{index}")
    quadratic = {}
    for row, column, coefficient in zip(arrays["quadratic_rows"], arrays["quadratic_columns"], arrays["quadratic_coefficients"]):
        key = tuple(sorted((int(row), int(column))))
        quadratic.setdefault(key, []).append(float(coefficient))
    terms = [float(arrays["objective_constant"].item())]
    terms.extend(float(coefficient) * variable for coefficient, variable in zip(arrays["linear_objective"], ordered) if coefficient)
    has_quadratic = False
    for (row, column), coefficients in quadratic.items():
        coefficient = _number(math.fsum(coefficients), "sparse quadratic aggregate coefficient")
        if abs(coefficient) >= infinity:
            raise SCIPNotApplicable("native_number_range", "sparse objective aggregate reaches native infinity")
        if coefficient:
            terms.append(coefficient * ordered[row] * ordered[column]); has_quadratic = True
    expression = quicksum_fn(terms)
    reformulation = {"kind": "none", "auxiliary_name": None, "source_objective_recomputed_from_original_variables": True}
    if has_quadratic:
        name = "__frontier_objective_aux"
        while name in variables: name += "_"
        auxiliary = model.addVar(name=name, vtype="C", lb=None, ub=None)
        relation = auxiliary >= expression if sparse.sense == "min" else auxiliary <= expression
        model.addCons(_checked_native_constraint(relation, infinity), name="__frontier_objective_link")
        model.setObjective(auxiliary, sense="minimize" if sparse.sense == "min" else "maximize")
        reformulation.update(kind="epigraph" if sparse.sense == "min" else "hypograph", auxiliary_name=name,
                             relation="aux >= original_objective" if sparse.sense == "min" else "aux <= original_objective",
                             finite_incumbent_auxiliary_may_be_slack=True)
    else:
        model.setObjective(expression, sense="minimize" if sparse.sense == "min" else "maximize")
    descriptor = sparse.descriptor()
    encoded = json.dumps(descriptor, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    metadata = {"backend_version": BACKEND_VERSION, "ir_schema": descriptor["format"],
                "ir_sha256": hashlib.sha256(encoded).hexdigest(), "sparse_source_binding": descriptor,
                "sparse_structure_check": structure_check,
                "original_variable_count": len(variables), "original_constraint_count": sparse.n_constraints,
                "source_variable_count": sparse.source_variable_count,
                "assignment_key_space": "exact bound sparse var_names, including declared formulation auxiliaries",
                "source_variable_names": "retained in bound sparse arrays; no duplicated large name mapping",
                "source_solver_parameters": {}, "source_solver_parameters_applied": False,
                "required_capabilities": ["linear", "quadratic"] if has_quadratic else ["linear"],
                "source_verification_required": True}
    return BuiltSCIP(model, variables, {"sense": sparse.sense, "expression": {"sparse_model": sparse}}, reformulation, metadata)


def build_model(ir, *, model_factory=None, quicksum_fn=None, callback_session=None):
    """Construct only: this function never calls optimize()."""
    if callback_session is not None:
        from .callback import ASTLazySession
        if not isinstance(callback_session, ASTLazySession):
            raise SCIPNotApplicable("unowned_callback", "callback must be an owned, source-bound ASTLazySession")
        callback_session.validate_for_ir(ir)
    normalized = validate_ir(ir, _owned_callback_validated=callback_session is not None)
    if model_factory is None or quicksum_fn is None:
        from pyscipopt import Model, quicksum
        model_factory = model_factory or Model
        quicksum_fn = quicksum_fn or quicksum
    model = model_factory(normalized["name"])
    _check_native_range(normalized, model.infinity())
    variables = {name: model.addVar(name=name, vtype={"continuous": "C", "integer": "I", "binary": "B"}[record["type"]],
                                    lb=record["lb"], ub=record["ub"])
                 for name, record in normalized["variables"].items()}

    native_constraint_names = {row["name"] for row in normalized["constraints"]}
    native_variable_names = set(variables)
    for row in normalized["constraints"]:
        model.addCons(constraint_to_scip(row, variables, quicksum_fn=quicksum_fn), name=row["name"])
    indicator_names, max_constraints = {}, {}
    for row in normalized["general_constraints"]:
        if row["kind"] == "max":
            from .general_constraints import GeneralConstraintError, build_max_constraint
            try:
                max_constraints[row["name"]] = build_max_constraint(
                    model, row, variables, quicksum_fn=quicksum_fn,
                    used_variable_names=native_variable_names, used_constraint_names=native_constraint_names)
            except GeneralConstraintError as exc:
                raise SCIPNotApplicable("general_max_construction", str(exc)) from exc
            continue
        value = expression_to_scip(row["expression"], variables, quicksum_fn=quicksum_fn)
        indicator_names[row["name"]] = []
        for suffix, direction in (("", row["sense"]),) if row["sense"] != "==" else (("_le", "<="), ("_ge", ">=")):
            relation = value <= row["rhs"] if direction == "<=" else -value <= -row["rhs"]
            name = row["name"] + suffix
            # SCIP's indicator constructor also creates these named objects.
            while (name in native_constraint_names or "indlin_" + name in native_constraint_names
                   or "indslack_" + name in native_variable_names):
                name += "_"
            native_constraint_names.update((name, "indlin_" + name))
            native_variable_names.add("indslack_" + name)
            indicator_names[row["name"]].append(name)
            model.addConsIndicator(_checked_native_constraint(relation, model.infinity()),
                                   binvar=variables[row["binvar"]], activeone=row["active"], name=name)
    objective = normalized["objective"]
    value = expression_to_scip(objective["expression"], variables, quicksum_fn=quicksum_fn)
    reformulation = {"kind": "none", "auxiliary_name": None, "source_objective_recomputed_from_original_variables": True}
    if _requires_lift(objective["expression"]):
        auxiliary_name = "__frontier_objective_aux"
        while auxiliary_name in native_variable_names:
            auxiliary_name += "_"
        native_variable_names.add(auxiliary_name)
        auxiliary = model.addVar(name=auxiliary_name, vtype="C", lb=None, ub=None)
        # The auxiliary is free: nonnegative default bounds would change f<0.
        sense = ">=" if objective["sense"] == "min" else "<="
        constraint_name = "__frontier_objective_link"
        while constraint_name in native_constraint_names:
            constraint_name += "_"
        model.addCons(_checked_native_constraint(auxiliary >= value if sense == ">=" else auxiliary <= value, model.infinity()),
                      name=constraint_name)
        model.setObjective(auxiliary, sense="minimize" if objective["sense"] == "min" else "maximize")
        reformulation.update(kind="epigraph" if sense == ">=" else "hypograph", auxiliary_name=auxiliary_name,
                             constraint_name=constraint_name, relation=f"aux {sense} original_objective",
                             finite_incumbent_auxiliary_may_be_slack=True)
    else:
        model.setObjective(value, sense="minimize" if objective["sense"] == "min" else "maximize")
    canonical = json.dumps(ir, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    metadata = {"backend_version": BACKEND_VERSION, "ir_schema": IR_SCHEMA,
                "ir_sha256": hashlib.sha256(canonical).hexdigest(),
                "original_variable_count": len(variables), "original_constraint_count": len(normalized["constraints"]),
                "general_constraint_count": len(normalized["general_constraints"]),
                "native_indicator_constraints": indicator_names,
                "native_max_constraints": max_constraints,
                "source_variable_names": {name: record["source_name"] for name, record in normalized["variables"].items()},
                "source_solver_parameters": normalized["source_parameters"],
                "source_solver_parameters_applied": False, "required_capabilities": normalized["required_capabilities"],
                "mandatory_lazy_rows_enforced_statically": sum(row["lazy"] > 0 for row in normalized["constraints"]),
                "source_verification_required": True}
    built = BuiltSCIP(model, variables, objective, reformulation, metadata)
    if callback_session is not None:
        metadata["callback_installation"] = callback_session.install_on(built)
    return built


def _native_scalar(model, method, *args):
    """Keep SCIP's finite-valued infinity sentinel out of usable bounds/gaps."""
    try:
        raw = getattr(model, method)(*args)
        value = _number(raw, method)
        infinite = bool(model.isInfinity(abs(value)))
        return {"value": None if infinite else value, "raw": value, "native_infinity": infinite, "error": None}
    except (ValueError, TypeError, OverflowError) as exc:
        try:
            raw_value = str(raw)
        except UnboundLocalError:
            raw_value = None
        return {"value": None, "raw": raw_value, "native_infinity": None, "error": str(exc)}
    except Exception as exc:
        return {"value": None, "raw": None, "native_infinity": None, "error": f"{type(exc).__name__}: {exc}"}


def _native_node_count(model):
    """Read SCIP's integer counter without float rounding or a zero fallback."""
    try:
        raw = model.getNNodes()
    except Exception as exc:
        return {"value": None, "raw": None, "error": f"{type(exc).__name__}: {exc}"}
    if type(raw) is not int or raw < 0:
        return {"value": None, "raw": repr(raw),
                "error": f"getNNodes must return a nonnegative integer; received {type(raw).__name__}"}
    return {"value": raw, "raw": raw, "error": None}


def _progress_channel():
    """The optional session channel never changes a legacy solve's queries."""
    try:
        from ....toolchains import telemetry
        return telemetry if telemetry.enabled() else None
    except ImportError:
        return None


def _update_progress(channel, **fields):
    if channel is not None:
        try:
            channel.update(**fields)
        except Exception:
            pass


def _publish_progress(built, channel, *, phase="searching", force=False):
    """Report scalar native state only; this is not an accepted original witness."""
    if channel is None:
        return
    model = built.model
    fields = {
        "model_scope": "native_model",
        "native_model_sha256": built.metadata.get("ir_sha256"),
        "reported_objective": _native_scalar(model, "getPrimalbound")["value"],
        "reported_bound": _native_scalar(model, "getDualbound")["value"],
        "reported_gap": _native_scalar(model, "getGap")["value"],
        "solver_time_s": _native_scalar(model, "getSolvingTime")["value"],
        "nodes": _native_node_count(model)["value"],
    }
    # Monitoring must not throw through a native callback or reject a solve.
    _update_progress(channel, phase=phase, force=force, source="SCIP native progress", **fields)


def _deliver_native_bound(built, callback, state):
    """Expose only an improving finite native bound, with scope owned by caller."""
    if callback is None:
        return
    value = _native_scalar(built.model, "getDualbound")["value"]
    if value is None:
        return
    old = state.get("value")
    sense = built.original_objective["sense"]
    if old is not None and not (value > old if sense == "min" else value < old):
        return
    state["value"] = value
    try:
        callback(value)
    except Exception as exc:
        # Task satisfaction requests a safe stop; no Python exception may
        # escape through SCIP's event ABI.  Other observer failures do not
        # invalidate the native solver's own result.
        try:
            from ....toolchains.tasks import TaskSatisfied
            if isinstance(exc, TaskSatisfied):
                built.model.interruptSolve()
                return
        except Exception:
            pass
        try:
            from ....core.diagnostics import emit
            emit("native_bound_observer_error", error_type=type(exc).__name__,
                 message=str(exc)[:200])
        except Exception:
            pass


def _install_progress_observer(built, channel, native_bound_observer=None, *, bound_state=None):
    """Observe no-solution and bound/search progress as well as incumbents."""
    if channel is None and native_bound_observer is None:
        return None
    bound_state = {} if bound_state is None else bound_state
    try:
        from pyscipopt import Eventhdlr, SCIP_EVENTTYPE
        mask = 0
        for name in ("BESTSOLFOUND", "NODEFOCUSED", "LPSOLVED", "PRESOLVEROUND"):
            mask |= getattr(SCIP_EVENTTYPE, name, 0)
        if not mask:
            raise AttributeError("SCIP progress event types unavailable")

        class ProgressObserver(Eventhdlr):
            def __init__(self):
                self.last_sample = -math.inf

            def eventinit(self):
                self.model.catchEvent(mask, self)

            def eventexit(self):
                try:
                    self.model.dropEvent(mask, self)
                except Exception:
                    pass

            def sample(self, *, force=False):
                try:
                    interval = getattr(channel, "sampling_interval_s", lambda: 1.0)()
                    now = time.monotonic()
                    if not force and now - self.last_sample < max(0.01, float(interval)):
                        return
                    self.last_sample = now
                    _publish_progress(built, channel)
                    _deliver_native_bound(built, native_bound_observer, bound_state)
                except Exception:
                    pass

            def eventexec(self, event):
                self.sample()

        observer = ProgressObserver()
        built.model.includeEventhdlr(observer, "session_progress_observer",
                                   "Scalar progress for an asynchronous review session")
        return observer
    except Exception as exc:
        try:
            channel.update(source="SCIP progress adapter", progress_available=False,
                           progress_unavailable_reason=type(exc).__name__ + ": " + str(exc))
        except Exception:
            pass
        return None


def _reject_callback_candidate(result, exc, phase):
    """Keep raw query evidence while withdrawing every usable solve field."""
    result["termination"] = "callback_error"
    result["errors"].append({"phase": phase, "type": type(exc).__name__, "message": str(exc)})
    for field in ("assignments", "partial_assignments", "original_objective", "reported_objective",
                  "reported_bound", "reported_gap", "node_count"):
        result[field] = None
    result["solver_reported_optimal"] = False
    result["solver_solution_present"] = False
    result["candidate_available"] = False


def solve(ir, *, time_limit_s, memory_limit_mb, threads=1, seed=0, relative_gap=1e-4,
          model_factory=None, quicksum_fn=None, callback_session=None, clock=time.perf_counter,
          incumbent_observer=None, native_bound_observer=None):
    """Solve a fresh model; wall time includes validation, build and extraction.

    A surrounding resource-guard process is still required.  This standalone
    interface does not certify source feasibility or global optimality.
    An optional bound observer receives improving native-objective bounds;
    its caller remains responsible for admissible scope and unit conversion.
    """
    from ....core.diagnostics import emit
    started = clock()
    emit('scip_build_start')
    progress = _progress_channel()
    _update_progress(progress, phase="building", source="SCIP adapter", model_scope="native_model",
                     reported_objective=None, reported_bound=None, reported_gap=None,
                     nodes=None, solver_time_s=None)
    budget = _number(time_limit_s, "time limit")
    memory = _number(memory_limit_mb, "memory limit")
    gap = _number(relative_gap, "relative gap")
    if budget <= 0 or memory <= 0 or not 0 <= gap < 1:
        raise SCIPImportError("time/memory must be positive and gap must lie in [0,1)")
    if type(threads) is not int or threads < 1 or type(seed) is not int or not 0 <= seed <= 2**31 - 1:
        raise SCIPImportError("threads must be a positive integer and seed a nonnegative signed-int32")
    if native_bound_observer is not None and not callable(native_bound_observer):
        raise SCIPImportError("native_bound_observer must be callable")
    from .sparse import SparseModel
    if isinstance(ir, SparseModel):
        if callback_session is not None:
            raise SCIPNotApplicable("sparse_callback", "sparse dynamic semantics need a dedicated complete owned formulation")
        built = build_sparse_model(ir, model_factory=model_factory, quicksum_fn=quicksum_fn)
    else:
        built = build_model(ir, model_factory=model_factory, quicksum_fn=quicksum_fn, callback_session=callback_session)
    model = built.model
    if incumbent_observer is not None:
        if callback_session is not None:
            raise SCIPNotApplicable('compound_callback', 'live delivery is not enabled for opaque source callbacks')
        incumbent_observer(built)
    bound_state = {}
    _progress_observer = _install_progress_observer(
        built, progress, native_bound_observer, bound_state=bound_state)
    built_at = clock()
    emit('scip_build_end',elapsed_s=built_at-started)
    model.hideOutput(True)
    requests = {"timing/clocktype": 2, "parallel/maxnthreads": threads,
                "parallel/minnthreads": 1, "lp/threads": 1,
                "limits/memory": memory, "limits/gap": gap,
                "randomization/randomseedshift": seed, "randomization/permutationseed": seed,
                "randomization/lpseed": seed}
    for key, value in requests.items():
        model.setParam(key, value)
    effective = {key: model.getParam(key) for key in requests}
    if effective != requests:
        raise SCIPImportError("native SCIP parameter readback differs from requested values")
    version = {"pyscipopt": None, "scip": None}
    try:
        import pyscipopt
        version["pyscipopt"] = pyscipopt.__version__
        version["scip"] = ".".join(str(getattr(model, method)()) for method in
                                    ("getMajorVersion", "getMinorVersion", "getTechVersion"))
    except (ImportError, AttributeError):
        pass
    result = {**built.metadata, "versions": version, "sense": built.original_objective["sense"],
              "reformulation": built.reformulation, "raw_status": None,
              "solver_reported_optimal": False, "independent_optimality_verified": False,
              "solver_solution_present": False, "candidate_available": False,
              "assignments": None, "partial_assignments": None, "original_objective": None,
              "reported_objective": None, "reported_bound": None, "reported_gap": None,
              "node_count": None,
              "node_count_scope": "SCIP processed nodes in current run, including the focus node",
              "reported_gap_scope": "native lifted formulation; not a recomputed source gap",
              "native_queries": {}, "errors": [],
              "budget": {"nominal_time_s": budget, "solver_time_remaining_s": None,
                         "memory_mb": memory, "requested_threads": threads, "requested_seed": seed,
                         "requested_relative_gap": gap, "parameter_requests": requests,
                         "effective_parameters": effective, "external_process_tree_guard_required": True,
                         "scip_memory_limit_is_not_an_external_memory_measurement": True},
              "timing": {"build_s": built_at - started}}
    # Deduct configuration/version/receipt preparation too, rather than giving
    # the backend a full budget again after an expensive model build.
    remaining = max(0.0, budget - (clock() - started))
    requests["limits/time"] = remaining
    model.setParam("limits/time", remaining)
    effective["limits/time"] = model.getParam("limits/time")
    if effective["limits/time"] != remaining:
        raise SCIPImportError("native SCIP time limit readback differs")
    before_solve = clock()
    result["timing"]["configure_s"] = before_solve - built_at
    result["budget"]["solver_time_remaining_s"] = remaining
    if remaining == 0 or before_solve - started >= budget:
        result["raw_status"] = "build_time_limit"
        result["termination"] = "budget_exhausted_before_optimize"
    else:
        try:
            emit('scip_solve_start',time_limit_s=remaining)
            _update_progress(progress, phase="searching", force=True, source="SCIP adapter",
                             native_model_sha256=built.metadata.get("ir_sha256"))
            if threads > 1:
                model.solveConcurrent()
            else:
                model.optimize()
            result["raw_status"] = str(model.getStatus())
            emit('scip_solve_end',status=result['raw_status'])
            result["solver_reported_optimal"] = result["raw_status"] == "optimal"
            result["termination"] = "native_return"
        except Exception as exc:
            result["termination"] = "backend_error"
            result["errors"].append({"phase": "optimize", "type": type(exc).__name__, "message": str(exc)})
    after_solve = clock()
    if result["termination"] == "native_return":
        _publish_progress(built, progress, phase="native_return", force=True)
        _deliver_native_bound(built, native_bound_observer, bound_state)
    else:
        _update_progress(progress, phase="native_return", force=True, source="SCIP adapter",
                         native_status=result["raw_status"],
                         progress_unavailable_reason=result["termination"])
    if callback_session is not None:
        try:
            callback_session.raise_if_failed()
        except Exception as exc:
            _reject_callback_candidate(result, exc, "callback")
        result["callback_result"] = callback_session.receipt()
    if result["termination"] == "native_return":
        record = _native_node_count(model)
        result["native_queries"]["node_count"] = record
        result["node_count"] = record["value"]
        for label, method in (("reported_bound", "getDualbound"), ("reported_gap", "getGap"),
                              ("scip_solve_clock_s", "getSolvingTime")):
            record = _native_scalar(model, method)
            result["native_queries"][label] = record
            if label != "scip_solve_clock_s":
                result[label] = record["value"]
        try:
            solution = model.getBestSol()
            result["solver_solution_present"] = solution is not None
            if solution is not None:
                record = _native_scalar(model, "getSolObjVal", solution)
                result["native_queries"]["reported_objective"] = record
                result["reported_objective"] = record["value"]
                assignments = {}
                try:
                    for name, variable in built.variables.items():
                        assignments[name] = _number(model.getSolVal(solution, variable), f"assignment {name}")
                    original_objective = evaluate_expression(built.original_objective["expression"], assignments)
                except Exception as exc:
                    result["partial_assignments"] = assignments
                    result["errors"].append({"phase": "extract_assignments", "type": type(exc).__name__, "message": str(exc)})
                else:
                    if callback_session is not None:
                        try:
                            callback_session.consume_native_candidate(
                                built, solution, assignments, raw_status=result["raw_status"],
                                snapshot_metadata={
                                    "reported_objective": result["reported_objective"],
                                    "reported_bound": result["reported_bound"],
                                    "reported_gap": result["reported_gap"],
                                    "scip_solve_clock_s": result["native_queries"]["scip_solve_clock_s"]["value"],
                                    "node_count": result["node_count"]})
                        except Exception as exc:
                            _reject_callback_candidate(result, exc, "callback_consume")
                    if result["termination"] == "native_return":
                        result["assignments"] = assignments
                        result["original_objective"] = original_objective
                        result["candidate_available"] = True
        except Exception as exc:
            result["errors"].append({"phase": "best_solution", "type": type(exc).__name__, "message": str(exc)})
    if callback_session is not None:
        result["callback_result"] = callback_session.receipt()
    finished = clock()
    result["timing"].update(solve_s=after_solve - before_solve, extract_s=finished - after_solve)
    result["observation_t_s"] = finished - started
    result["timing_scope"] = "fresh IR validation + model build + configure + optimize + full original-variable extraction; source verification separate"
    result["nominal_overrun_s"] = max(0.0, result["observation_t_s"] - budget)
    return result
