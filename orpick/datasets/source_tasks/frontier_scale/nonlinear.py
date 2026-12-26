"""Explicit nonlinear expressions and two faithful released Frontier models.

No source program is imported or executed.  Handwritten builders retain the
released reference's mathematical model; source-space checks independently
recompute its public output contract.  They do not certify global optimality.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
import copy
import hashlib
import math
from pathlib import Path
from typing import Mapping


VERSION = "frontier-explicit-nonlinear-v3"
SOURCE_REVISION = "609a71b64f33942ba2392a4835f05d56503961c2"
IR_SCHEMA = "frontier-symbolic-model-v1"
SUPPORTED_MANUAL_TASKS = ("amaldi2013", "xu2024")
_UNARY = {"neg", "exp", "log", "sqrt", "abs"}
_BINARY = {"add", "mul", "div", "pow"}


class NonlinearError(ValueError):
    pass


class NonlinearNotApplicable(NonlinearError):
    pass


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise NonlinearError("finite real number required")
    result = float(value)
    if not math.isfinite(result):
        raise NonlinearError("non-finite number")
    if isinstance(value, int) and int(result) != value:
        raise NonlinearError("integer is not exactly representable as binary64")
    return result


def _poly(value, known_variables):
    if not isinstance(value, dict) or set(value) - {"constant", "linear", "quadratic"}:
        raise NonlinearError("malformed polynomial leaf")
    _finite(value.get("constant", 0))
    if not isinstance(value.get("linear", {}), dict) or not isinstance(value.get("quadratic", []), list):
        raise NonlinearError("malformed polynomial terms")
    for name, coefficient in value.get("linear", {}).items():
        if name not in known_variables:
            raise NonlinearError("unknown polynomial variable")
        _finite(coefficient)
    for term in value.get("quadratic", []):
        if not isinstance(term, dict) or set(term) != {"variables", "coefficient"}:
            raise NonlinearError("malformed quadratic leaf term")
        names = term["variables"]
        if not isinstance(names, list) or len(names) != 2 or any(v not in known_variables for v in names):
            raise NonlinearError("unknown quadratic leaf variable")
        _finite(term["coefficient"])


def validate_nonlinear(node, known_variables):
    """Validate closed, explicit nodes and expose all implicit domains."""
    count, operations, domains = 0, set(), []

    def visit(item, depth):
        nonlocal count
        count += 1
        if count > 100_000 or depth > 128:
            raise NonlinearError("nonlinear expression exceeds explicit structural limit")
        if not isinstance(item, dict) or not isinstance(item.get("op"), str):
            raise NonlinearError("malformed nonlinear node")
        op = item["op"]
        operations.add(op)
        if op == "poly":
            if set(item) != {"op", "value"}:
                raise NonlinearError("malformed polynomial node")
            _poly(item["value"], known_variables)
            return
        if set(item) != {"op", "args"} or not isinstance(item["args"], list):
            raise NonlinearError("malformed nonlinear arguments")
        arity = len(item["args"])
        if op in _UNARY and arity != 1 or op in _BINARY and arity != 2:
            raise NonlinearError("nonlinear operation has wrong arity")
        if op in ("min", "max") and arity < 1:
            raise NonlinearError("min/max requires arguments")
        if op not in _UNARY | _BINARY | {"min", "max"}:
            raise NonlinearNotApplicable(f"unsupported nonlinear operation {op!r}")
        for child in item["args"]:
            visit(child, depth + 1)
        if op == "log":
            domains.append({"argument": item["args"][0], "relation": ">", "rhs": 0.0})
        elif op == "sqrt":
            domains.append({"argument": item["args"][0], "relation": ">=", "rhs": 0.0})
        elif op == "div":
            domains.append({"argument": item["args"][1], "relation": "!=", "rhs": 0.0})
        elif op == "pow":
            exponent = item["args"][1]
            if exponent.get("op") != "poly" or exponent["value"].get("linear") or exponent["value"].get("quadratic"):
                raise NonlinearNotApplicable("variable exponents require a dedicated domain proof")
            power = _finite(exponent["value"].get("constant", 0))
            if not power.is_integer():
                domains.append({"argument": item["args"][0], "relation": ">=" if power > 0 else ">", "rhs": 0.0})
            elif power < 0:
                domains.append({"argument": item["args"][0], "relation": "!=", "rhs": 0.0})
    visit(node, 0)
    return {"capabilities": ["nonlinear"], "operations": sorted(operations), "domain_requirements": domains,
            "nodes": count, "requires_model_auxiliary": bool(operations & {"abs", "min", "max"})}


def _poly_eval(expression, assignments):
    terms = [expression.get("constant", 0)]
    terms += [c * _finite(assignments[n]) for n, c in expression.get("linear", {}).items()]
    terms += [t["coefficient"] * _finite(assignments[t["variables"][0]]) *
              _finite(assignments[t["variables"][1]]) for t in expression.get("quadratic", [])]
    return _finite(math.fsum(terms))


def evaluate_nonlinear(node, assignments):
    validate_nonlinear(node, set(assignments))

    def evaluate(item):
        op = item["op"]
        if op == "poly":
            return _poly_eval(item["value"], assignments)
        args = [evaluate(x) for x in item["args"]]
        try:
            if op == "add": result = args[0] + args[1]
            elif op == "mul": result = args[0] * args[1]
            elif op == "div": result = args[0] / args[1]
            elif op == "neg": result = -args[0]
            elif op == "pow":
                if not args[1].is_integer() and args[0] < 0:
                    raise NonlinearError("fractional power requires nonnegative base")
                result = args[0] ** args[1]
            elif op == "exp": result = math.exp(args[0])
            elif op == "log": result = math.log(args[0])
            elif op == "sqrt": result = math.sqrt(args[0])
            elif op == "abs": result = abs(args[0])
            elif op == "min": result = min(args)
            elif op == "max": result = max(args)
            else: raise NonlinearNotApplicable(op)
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            raise NonlinearError(f"nonlinear domain or range error: {op}") from exc
        return _finite(result)
    return evaluate(node)


def compile_nonlinear(node, variables, scip_api):
    """Build native expressions only. abs/min/max need an exact model context."""
    info = validate_nonlinear(node, set(variables))
    if info["requires_model_auxiliary"]:
        raise NonlinearNotApplicable("abs/min/max equality requires a dedicated exact auxiliary formulation")

    def function(name):
        value = scip_api[name] if isinstance(scip_api, Mapping) else getattr(scip_api, name)
        if not callable(value):
            raise NonlinearNotApplicable(f"native API {name} unavailable")
        return value

    def build(item):
        op = item["op"]
        if op == "poly":
            p = item["value"]
            terms = [p.get("constant", 0)]
            terms += [c * variables[n] for n, c in p.get("linear", {}).items()]
            terms += [t["coefficient"] * variables[t["variables"][0]] * variables[t["variables"][1]]
                      for t in p.get("quadratic", [])]
            return function("quicksum")(terms)
        args = [build(x) for x in item["args"]]
        if op == "add": return args[0] + args[1]
        if op == "mul": return args[0] * args[1]
        if op == "neg": return -args[0]
        if op == "div": return args[0] / args[1]
        if op == "pow": return args[0] ** item["args"][1]["value"].get("constant", 0)
        return function(op)(args[0])
    return build(node)


def _leaf(value):
    if isinstance(value, NExpr):
        return value.node, value.owner
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {"op": "poly", "value": {"constant": _finite(value), "linear": {}, "quadratic": []}}, None
    if getattr(type(value), "__frontier_symbolic__", False) and hasattr(value, "as_expr"):
        value = value.as_expr()
    if hasattr(value, "to_ir") and hasattr(value, "owner"):
        ir = value.to_ir()
        return ({"op": "poly", "value": ir}, value.owner)
    raise NonlinearNotApplicable("value is not an explicit mathematical expression")


@dataclass(frozen=True, eq=False)
class NExpr:
    node: dict
    owner: object = None
    __frontier_nonlinear__ = True

    def __frontier_expression_ir__(self): return {"nonlinear": copy.deepcopy(self.node)}
    def __frontier_capabilities__(self): return {"nonlinear"}
    def to_ir(self): return self.__frontier_expression_ir__()
    def evaluate(self, assignments): return evaluate_nonlinear(self.node, assignments)
    def __frontier_rebind_owner__(self, owner): return NExpr(copy.deepcopy(self.node), owner)
    def __bool__(self): raise NonlinearError("symbolic expressions cannot be used as Python truth values")

    def _binary(self, other, op, reverse=False):
        node, owner = _leaf(other)
        if self.owner is not None and owner is not None and self.owner is not owner:
            raise NonlinearError("expressions belong to different models")
        args = [node, self.node] if reverse else [self.node, node]
        return NExpr({"op": op, "args": args}, self.owner if self.owner is not None else owner)
    def __add__(self, other): return self._binary(other, "add")
    def __radd__(self, other): return self._binary(other, "add", True)
    def __sub__(self, other): return self + -as_nonlinear(other)
    def __rsub__(self, other): return as_nonlinear(other) + -self
    def __mul__(self, other): return self._binary(other, "mul")
    def __rmul__(self, other): return self._binary(other, "mul", True)
    def __truediv__(self, other): return self._binary(other, "div")
    def __rtruediv__(self, other): return self._binary(other, "div", True)
    def __pow__(self, other): return self._binary(other, "pow")
    def __neg__(self): return NExpr({"op": "neg", "args": [self.node]}, self.owner)
    def __le__(self, other): return NConstraint(self - other, "<=")
    def __ge__(self, other): return NConstraint(self - other, ">=")
    def __eq__(self, other): return NConstraint(self - other, "==")


@dataclass(frozen=True)
class NConstraint:
    expression: NExpr
    sense: str
    @property
    def owner(self): return self.expression.owner
    def __bool__(self): raise NonlinearError("symbolic constraints cannot be used as Python truth values")
    def __frontier_constraint_ir__(self):
        return {"expression": self.expression.to_ir(), "sense": self.sense, "rhs": 0.0}


def as_nonlinear(value):
    node, owner = _leaf(value)
    return NExpr(node, owner)


def nonlinear_function(op, *args):
    if op not in {"exp", "log", "sqrt", "abs", "min", "max"}:
        raise NonlinearNotApplicable(op)
    leaves = [_leaf(x) for x in args]
    owners = [owner for _, owner in leaves if owner is not None]
    if owners and any(owner is not owners[0] for owner in owners):
        raise NonlinearError("expressions belong to different models")
    node = {"op": op, "args": [leaf for leaf, _ in leaves]}
    return NExpr(node, owners[0] if owners else None)


class _Builder:
    def __init__(self, name, max_variables=1_000_000, max_constraints=2_000_000):
        self.name, self.variables, self.constraints = name, [], []
        self.max_variables, self.max_constraints = max_variables, max_constraints
    def var(self, source_name, kind="continuous", lb=None, ub=None):
        if len(self.variables) >= self.max_variables:
            raise NonlinearError("explicit preparation variable limit exceeded; input not truncated")
        name = f"v{len(self.variables)}"
        self.variables.append({"name": name, "source_name": source_name, "type": kind, "lb": lb, "ub": ub})
        return name
    def row(self, source_name, linear=None, quadratic=None, sense="<=", rhs=0):
        if len(self.constraints) >= self.max_constraints:
            raise NonlinearError("explicit preparation row limit exceeded; input not truncated")
        self.constraints.append({"name": f"c{len(self.constraints)}", "source_name": source_name,
            "sense": sense, "rhs": _finite(rhs), "expression": polynomial(linear, quadratic)})
    def finish(self, objective, mapping, source_data, scope):
        ir = {"schema": IR_SCHEMA, "name": self.name, "variables": self.variables, "constraints": self.constraints,
              "objective": {"sense": "min", "expression": objective}, "required_capabilities": ["linear", "quadratic"],
              "parameters": {"Threads": 1}, "general_constraints": []}
        return {"adapter_id": f"{VERSION}:{self.name}", "ir": ir, "mapping": mapping,
                "source_data": source_data, "source_semantic_scope": scope}


def polynomial(linear=None, quadratic=None, constant=0):
    return {"constant": _finite(constant), "linear": {n: _finite(c) for n, c in (linear or {}).items() if c != 0},
            "quadratic": [{"variables": [a, b], "coefficient": _finite(c)} for a, b, c in (quadratic or []) if c != 0]}


def _integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise NonlinearError(f"invalid integer {label}")
    return value


def build_released_task(task_id, data, **limits):
    """Handwritten mathematical builders for complete released source models."""
    if not isinstance(data, dict): raise NonlinearError("instance must be a JSON object")
    if task_id == "xu2024":
        n = _integer(data.get("n"), "n"); k = _integer(data.get("k"), "k", 0)
        if k > n or len(data.get("r", [])) != n or len(data.get("Q", [])) != n:
            raise NonlinearError("invalid portfolio dimensions/cardinality")
        if any(not isinstance(row, list) or len(row) != n for row in data["Q"]):
            raise NonlinearError("Q must be n by n")
        clean = {"n": n, "k": k, "b": _finite(data["b"]),
                 "r": [_finite(v) for v in data["r"]], "Q": [[_finite(v) for v in row] for row in data["Q"]]}
        b = _Builder(task_id, **limits)
        x = [b.var(f"x[{i}]") for i in range(n)]
        z = [b.var(f"z[{i}]", "binary", 0.0, 1.0) for i in range(n)]
        b.row("return", dict(zip(x, clean["r"])), sense=">=", rhs=clean["b"])
        b.row("budget", {v: 1 for v in x}, sense="==", rhs=1)
        for i in range(n):
            # Binary z makes (1-z)*x=0 exactly equivalent to z=0 => x=0,
            # without an arbitrary finite big-M for otherwise free x.
            b.row(f"indicator_{i}", {x[i]: 1}, [(z[i], x[i], -1)], "==", 0)
        b.row("cardinality", {v: 1 for v in z}, rhs=k)
        obj = polynomial(quadratic=[(x[i], x[j], 0.5 * clean["Q"][i][j]) for i in range(n) for j in range(n)])
        return b.finish(obj, {"x": x, "z": z, "indicator_equivalence": "binary z: x-z*x=0 iff z=0 implies x=0"}, clean,
                        "Released cardinality-constrained portfolio; free long/short positions retained")
    if task_id == "amaldi2013":
        n, d = _integer(data.get("n"), "n"), _integer(data.get("d"), "d")
        if len(data.get("points", [])) != n or any(len(p) != d for p in data["points"]):
            raise NonlinearError("point matrix dimensions disagree with n/d")
        points = [[_finite(v) for v in row] for row in data["points"]]
        epsilon = _finite(data["epsilon"])
        if epsilon < 0: raise NonlinearError("epsilon must be nonnegative")
        M = _finite(data["big_M"]) if "big_M" in data else max(
            (math.dist(points[i], points[j]) for i in range(n) for j in range(i)), default=0.0)
        if M < 0: raise NonlinearError("big_M must be nonnegative")
        K = math.ceil(n / d)
        b = _Builder(task_id, **limits)
        w = [[b.var(f"w_{j}_{l}") for l in range(d)] for j in range(K)]
        w0 = [b.var(f"w0_{j}") for j in range(K)]
        D = [[b.var(f"D_{i}_{j}", "binary", 0.0, 1.0) for j in range(K)] for i in range(n)]
        y = [b.var(f"y_{j}", "binary", 0.0, 1.0) for j in range(K)]
        for i in range(n):
            for j in range(K):
                neg = {w0[j]: 1, D[i][j]: M, **{w[j][l]: -points[i][l] for l in range(d)}}
                pos = {w0[j]: -1, D[i][j]: M, **{w[j][l]: points[i][l] for l in range(d)}}
                b.row(f"dist_neg_{i}_{j}", neg, rhs=epsilon + M)
                b.row(f"dist_pos_{i}_{j}", pos, rhs=epsilon + M)
        for i in range(n): b.row(f"cover_{i}", {v: 1 for v in D[i]}, sense=">=", rhs=1)
        for i in range(n):
            for j in range(K): b.row(f"link_{i}_{j}", {D[i][j]: 1, y[j]: -1}, rhs=0)
        for j in range(K): b.row(f"norm_{j}", quadratic=[(v, v, 1) for v in w[j]], sense="==", rhs=1)
        for j in range(K - 1): b.row(f"symbreak_{j}", {y[j]: 1, y[j + 1]: -1}, sense=">=", rhs=0)
        clean = {"n": n, "d": d, "points": points, "epsilon": epsilon, "big_M": M}
        return b.finish(polynomial({v: 1 for v in y}), {"w": w, "w0": w0, "D": D, "y": y, "K": K}, clean,
                        "Released Min-HCP with all K unit normals, two-sided distance big-M and symmetry rows")
    raise NonlinearNotApplicable(f"no handwritten released task {task_id!r}")


def source_solution(task, values):
    """Decode original variables. Candidate values never come from a gold file."""
    m, data = task["mapping"], task["source_data"]
    if task["ir"]["name"] == "xu2024":
        x = [_finite(values[v]) for v in m["x"]]
        z = _finite(0.5 * math.fsum(data["Q"][i][j] * x[i] * x[j] for i in range(data["n"]) for j in range(data["n"])))
        return {"x": x, "objective_value": z}
    planes, assignments = [], [[] for _ in range(data["n"])]
    for j, y in enumerate(m["y"]):
        if _finite(values[y]) > 0.5:
            indices = [i for i in range(data["n"]) if _finite(values[m["D"][i][j]]) > 0.5]
            planes.append({"w": [_finite(values[v]) for v in m["w"][j]], "w0": _finite(values[m["w0"][j]]),
                           "assigned_points": indices})
            for i in indices: assignments[i].append(len(planes) - 1)
    return {"objective_value": len(planes), "num_hyperplanes": len(planes), "hyperplanes": planes,
            "point_assignments": assignments}


def reference_values(task, witness):
    """Private, offline witness conversion; never used to generate a solver answer."""
    m, data = task["mapping"], task["source_data"]
    out = {v["name"]: 0.0 for v in task["ir"]["variables"]}
    if task["ir"]["name"] == "xu2024":
        if len(witness.get("x", [])) != data["n"]: raise NonlinearError("reference x dimensions")
        for i, name in enumerate(m["x"]):
            out[name] = _finite(witness["x"][i])
            out[m["z"][i]] = 1.0 if abs(out[name]) > 0 else 0.0
        return out
    planes = witness.get("hyperplanes")
    if not isinstance(planes, list) or len(planes) > m["K"]: raise NonlinearError("reference hyperplane count")
    midpoint = (min(p[0] for p in data["points"]) + max(p[0] for p in data["points"])) / 2
    for j in range(m["K"]):
        out[m["w"][j][0]] = 1.0
        out[m["w0"][j]] = midpoint
    for j, plane in enumerate(planes):
        if len(plane["w"]) != data["d"]: raise NonlinearError("reference normal dimensions")
        out[m["y"][j]] = 1.0
        normal = [_finite(x) for x in plane["w"]]
        with localcontext() as ctx:
            ctx.prec = 1600
            decimals = [Decimal(str(v)) for v in normal]
            norm = sum((v * v for v in decimals), Decimal(0)).sqrt()
            if not norm: raise NonlinearError("zero reference hyperplane normal")
            for l, name in enumerate(m["w"][j]): out[name] = _finite(float(decimals[l] / norm))
            out[m["w0"][j]] = _finite(float(Decimal(str(_finite(plane["w0"]))) / norm))
        for i in plane["assigned_points"]:
            if type(i) is not int or not 0 <= i < data["n"]: raise NonlinearError("reference point ID")
            out[m["D"][i][j]] = 1.0
    return out


def check_source_solution(task, solution, tolerance=1e-5):
    """Independent source-space mathematical checks, not a model-row replay."""
    errors, data = [], task["source_data"]
    try:
        if task["ir"]["name"] == "xu2024":
            x = solution["x"]
            if not isinstance(x, list) or len(x) != data["n"]: raise NonlinearError("candidate x dimensions")
            x = [_finite(v) for v in x]
            if abs(_finite(math.fsum(x)) - 1) > tolerance: errors.append("weights do not sum to one")
            if _finite(math.fsum(a * b for a, b in zip(data["r"], x))) < data["b"] - tolerance: errors.append("minimum return violated")
            if sum(abs(v) > tolerance for v in x) > data["k"]: errors.append("cardinality violated")
            objective = _finite(0.5 * math.fsum(data["Q"][i][j] * x[i] * x[j] for i in range(data["n"]) for j in range(data["n"])))
        else:
            planes, assignments = solution["hyperplanes"], solution["point_assignments"]
            if not isinstance(planes, list) or not isinstance(assignments, list) or len(assignments) != data["n"]:
                raise NonlinearError("hyperplane/assignment dimensions")
            if solution.get("num_hyperplanes", len(planes)) != len(planes) or len(planes) > task["mapping"]["K"]:
                errors.append("hyperplane count disagrees")
            for j, plane in enumerate(planes):
                w = [_finite(v) for v in plane["w"]]; w0 = _finite(plane["w0"])
                if len(w) != data["d"]: raise NonlinearError("normal dimensions")
                ids = plane["assigned_points"]
                if not isinstance(ids, list): raise NonlinearError("assigned point list required")
                # Decimal preserves finite-binary64 exponent span and dot-product
                # cancellation. A float norm may overflow to inf and turn a
                # nonzero geometric distance into an erroneous zero.
                with localcontext() as ctx:
                    ctx.prec = 1600
                    normal = [Decimal(str(v)) for v in w]
                    norm = sum((v * v for v in normal), Decimal(0)).sqrt()
                    if norm == 0: raise NonlinearError("hyperplane normal must be nonzero")
                    offset = Decimal(str(w0))
                    threshold = Decimal(str(data["epsilon"])) + Decimal(str(tolerance))
                    for i in ids:
                        if type(i) is not int or not 0 <= i < data["n"]: raise NonlinearError("invalid assigned point")
                        residual = sum((Decimal(str(a)) * b for a, b in zip(data["points"][i], normal)), Decimal(0)) - offset
                        if abs(residual) / norm > threshold:
                            errors.append("point outside assigned hyperplane band")
                        if j not in assignments[i]: errors.append("inconsistent point assignment")
            for i, ids in enumerate(assignments):
                if not isinstance(ids, list) or not ids: errors.append("point is uncovered"); continue
                for j in ids:
                    if type(j) is not int or not 0 <= j < len(planes) or i not in planes[j]["assigned_points"]:
                        errors.append("inconsistent hyperplane assignment")
            objective = float(len(planes))
        reported = _finite(solution["objective_value"])
        # Keep the released source objective gate as an additional boundary.
        # In particular small portfolio variance must not gain the much larger
        # fixed 1e-4 allowance used by the common industrial comparison policy.
        source_objective_tol = max(1e-6, 1e-3 * abs(objective)) if task["ir"]["name"] == "xu2024" else 0.5
        objective_tol = min(source_objective_tol, 1e-4 + 1e-6 * max(abs(reported), abs(objective)))
        if abs(reported - objective) > objective_tol:
            errors.append("objective disagrees with source recomputation")
    except (NonlinearError, KeyError, TypeError, ValueError, OverflowError, IndexError) as exc:
        return {"feasible": False, "objective": None, "violations": [str(exc)]}
    return {"feasible": not errors, "objective": objective, "violations": errors}


def check_ir_assignment(ir, values, tolerance=1e-5):
    """Independent polynomial/domain witness check for the two manual models."""
    errors = []
    try:
        if set(values) != {v["name"] for v in ir["variables"]}: raise NonlinearError("complete original variables required")
        for variable in ir["variables"]:
            x = _finite(values[variable["name"]])
            if variable["lb"] is not None and x < variable["lb"] - tolerance: errors.append("lower bound")
            if variable["ub"] is not None and x > variable["ub"] + tolerance: errors.append("upper bound")
            if variable["type"] != "continuous" and abs(x - round(x)) > tolerance: errors.append("integer domain")
        for row in ir["constraints"]:
            lhs = _poly_eval(row["expression"], values); rhs = row["rhs"]
            if row["sense"] == "==" and abs(lhs - rhs) > tolerance or row["sense"] == "<=" and lhs > rhs + tolerance or row["sense"] == ">=" and lhs < rhs - tolerance:
                errors.append(row["source_name"])
        objective = _poly_eval(ir["objective"]["expression"], values)
    except (NonlinearError, KeyError, ValueError, OverflowError) as exc:
        return {"feasible": False, "objective": None, "violations": [str(exc)]}
    return {"feasible": not errors, "objective": objective, "violations": errors}
