"""Own mathematical objects for restricted FrontierOR model construction.

This module has no solver or file interface.  It is deliberately a subset of
the *mathematical construction* API, not a replacement gurobipy module. Unknown
operations fail with a capability name; they never disappear from a model.
Canonical variable/row names are stable, while source labels stay as metadata.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import itertools
import math
import numbers
from collections.abc import Mapping


SCHEMA = "frontier-symbolic-model-v1"


class SymbolicError(ValueError):
    # The restricted interpreter must not let source try/except/finally hide a
    # rejected mathematical operation and then export an incomplete model.
    __frontier_fatal__ = True


class UnsupportedSymbolicCapability(SymbolicError):
    def __init__(self, capability, message=None):
        self.capability = capability
        super().__init__(message or f"unsupported mathematical capability: {capability}")


class SymbolicResourceError(SymbolicError):
    pass


class CaptureComplete(BaseException):
    """A construction boundary, not a successful optimization result."""
    def __init__(self, model):
        self.model = model
        super().__init__("numerical solve boundary reached")


class CaptureNeedsCapability(CaptureComplete):
    def __init__(self, model, capability, *, callback=None):
        self.capability, self.callback = capability, callback
        super().__init__(model)


@dataclass(frozen=True)
class SymbolicLimits:
    # Construction guards only. They do not define an experimental budget.
    max_variables: int = 100_000
    max_constraints: int = 250_000
    max_terms: int = 2_000_000
    max_addvars_entries: int = 100_000
    max_source_name_bytes: int = 4096

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in vars(self).values()):
            raise SymbolicError("construction limits must be positive integers")


def _number(value, label="coefficient"):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise SymbolicError(f"{label} must be a finite real number")
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise SymbolicError(f"{label} must be finite") from None
    if not math.isfinite(result):
        raise SymbolicError(f"{label} must be finite")
    if isinstance(value, numbers.Integral) and int(result) != int(value):
        raise SymbolicError(f"{label} integer is not exactly representable")
    return result


def _bound(value, *, lower):
    if value is None:
        return None
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        inspected = float(value)
        if inspected == (-math.inf if lower else math.inf):
            return None
    return _number(value, "variable bound")


def _node_count(value):
    # Counts are metadata, not floating-point coefficients: retain native ints.
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise SymbolicError("node count must be a nonnegative integer")
    if isinstance(value, numbers.Integral):
        result = int(value)
    else:
        finite = _number(value, "node count")
        if not finite.is_integer():
            raise SymbolicError("node count must be a nonnegative integer")
        result = int(finite)
    if result < 0:
        raise SymbolicError("node count must be a nonnegative integer")
    return result


def _sense(value):
    if isinstance(value, bool):
        raise SymbolicError("objective sense cannot be boolean")
    if value in (1, "min", "minimize"):
        return "min"
    if value in (-1, "max", "maximize"):
        return "max"
    raise SymbolicError("objective sense must be min/max or GRB.MINIMIZE/MAXIMIZE")


def _row_sense(value):
    if value in ("<", "<="):
        return "<="
    if value in (">", ">="):
        return ">="
    if value in ("=", "=="):
        return "=="
    raise SymbolicError("constraint sense must be <=, >= or ==")


def _kind(value):
    kinds = {"C": "continuous", "I": "integer", "B": "binary",
             "continuous": "continuous", "integer": "integer", "binary": "binary"}
    if value not in kinds:
        raise UnsupportedSymbolicCapability("variable_domain", f"unsupported variable domain {value!r}")
    return kinds[value]


def _join_owner(left, right):
    if left is not None and right is not None and left is not right:
        raise SymbolicError("one expression cannot mix variables from different models")
    return left if left is not None else right


def _foreign_expression(value):
    return getattr(type(value), "__frontier_nonlinear__", False)


def _expression(value):
    if isinstance(value, Expr):
        return value
    if isinstance(value, Var):
        return value.as_expr()
    return Expr(constant=_number(value))


class Expr:
    """Sparse polynomial of degree at most two, with explicit ownership."""
    __frontier_symbolic__ = True
    __frontier_math_capability__ = True
    __array_priority__ = 10000

    def __init__(self, constant=0, *, linear=None, quadratic=None, owner=None):
        self.constant = _number(constant, "expression constant")
        self.linear = {}
        for key, value in (linear or {}).items():
            value = _number(value)
            if value: self.linear[key] = value
        self.quadratic = {}
        for key, value in (quadratic or {}).items():
            if len(key) != 2: raise SymbolicError("a quadratic monomial needs exactly two variable identities")
            key = tuple(sorted(key)); value = _number(self.quadratic.get(key, 0) + _number(value))
            if value: self.quadratic[key] = value
            else: self.quadratic.pop(key, None)
        self.owner = owner

    def copy(self):
        return Expr(self.constant, linear=self.linear, quadratic=self.quadratic, owner=self.owner)

    def __bool__(self):
        raise SymbolicError("a symbolic expression cannot be a Python condition")

    @property
    def degree(self):
        return 2 if self.quadratic else (1 if self.linear else 0)

    def _guard(self):
        if self.owner is not None and len(self.linear) + len(self.quadratic) > self.owner.limits.max_terms:
            raise SymbolicResourceError("expression exceeds construction term limit")

    def _accumulate(self, other, sign=1):
        other = _expression(other)
        self.owner = _join_owner(self.owner, other.owner)
        self.constant = _number(self.constant + sign * other.constant, "expression constant")
        for destination, source in ((self.linear, other.linear), (self.quadratic, other.quadratic)):
            # list also protects intentional e += e / e -= e aliases.
            for key, value in list(source.items()):
                new = _number(destination.get(key, 0) + sign * value)
                if new:
                    destination[key] = new
                else:
                    destination.pop(key, None)
        self._guard()
        return self

    def __add__(self, other):
        if _foreign_expression(other):
            return NotImplemented
        return self.copy()._accumulate(other)

    __radd__ = __add__

    def __iadd__(self, other):
        if _foreign_expression(other):
            return NotImplemented
        return self._accumulate(other)

    def __sub__(self, other):
        if _foreign_expression(other):
            return NotImplemented
        return self.copy()._accumulate(other, -1)

    def __rsub__(self, other):
        if _foreign_expression(other):
            return NotImplemented
        return _expression(other).__sub__(self)

    def __isub__(self, other):
        if _foreign_expression(other):
            return NotImplemented
        return self._accumulate(other, -1)

    def __neg__(self):
        return self * -1

    def __mul__(self, other):
        if _foreign_expression(other):
            return NotImplemented
        other = _expression(other)
        owner = _join_owner(self.owner, other.owner)
        if self.degree + other.degree > 2:
            raise UnsupportedSymbolicCapability("polynomial_degree_above_two")
        if owner is not None and len(self.linear) * len(other.linear) > owner.limits.max_terms:
            raise SymbolicResourceError("polynomial product exceeds construction term limit")
        result = Expr(_number(self.constant * other.constant), owner=owner)
        for source, scalar in ((self, other.constant), (other, self.constant)):
            for key, value in source.linear.items():
                result.linear[key] = _number(result.linear.get(key, 0) + scalar * value)
            for key, value in source.quadratic.items():
                result.quadratic[key] = _number(result.quadratic.get(key, 0) + scalar * value)
        for left, lvalue in self.linear.items():
            for right, rvalue in other.linear.items():
                key = tuple(sorted((left, right)))
                result.quadratic[key] = _number(result.quadratic.get(key, 0) + lvalue * rvalue)
        result.linear = {k: v for k, v in result.linear.items() if v}
        result.quadratic = {k: v for k, v in result.quadratic.items() if v}
        result._guard()
        return result

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = _expression(other)
        if other.degree:
            raise UnsupportedSymbolicCapability("division_by_symbolic_expression")
        if other.constant == 0:
            raise SymbolicError("division by zero")
        return self * (1 / other.constant)

    def __pow__(self, exponent):
        if isinstance(exponent, bool) or exponent not in (0, 1, 2):
            raise UnsupportedSymbolicCapability("non_quadratic_power")
        return Expr(1, owner=self.owner) if exponent == 0 else (self.copy() if exponent == 1 else self * self)

    def _compare(self, other, sense):
        if _foreign_expression(other):
            return NotImplemented
        return TempConstr(self - other, sense)

    def __le__(self, other): return self._compare(other, "<=")
    def __ge__(self, other): return self._compare(other, ">=")
    def __eq__(self, other): return self._compare(other, "==")
    def __lt__(self, other): raise UnsupportedSymbolicCapability("strict_symbolic_inequality")
    def __gt__(self, other): raise UnsupportedSymbolicCapability("strict_symbolic_inequality")
    def __ne__(self, other): raise UnsupportedSymbolicCapability("symbolic_not_equal")

    def add(self, other, mult=1):
        self += _expression(other) * _number(mult)

    def addTerms(self, coefficients, variables):
        if isinstance(variables, Var):
            self += _number(coefficients) * variables
            return
        coefficients, variables = list(coefficients), list(variables)
        if len(coefficients) != len(variables):
            raise SymbolicError("coefficient/variable vector lengths differ")
        for coefficient, variable in zip(coefficients, variables):
            if not isinstance(variable, Var):
                raise SymbolicError("addTerms requires variables")
            self += _number(coefficient) * variable

    def addConstant(self, value):
        self.constant = _number(self.constant + _number(value))

    def clear(self):
        self.constant, self.linear, self.quadratic = 0.0, {}, {}

    def size(self): return len(self.linear) + len(self.quadratic)
    def getConstant(self): return self.constant
    def __frontier_capabilities__(self): return {"quadratic"} if self.quadratic else {"linear"}

    def to_ir(self):
        return {"constant": self.constant, "linear": dict(self.linear),
                "quadratic": [{"variables": list(key), "coefficient": value}
                              for key, value in sorted(self.quadratic.items())]}

    __frontier_expression_ir__ = to_ir

    def evaluate(self, values):
        return math.fsum([self.constant] + [value * _number(values[key], "candidate") for key, value in self.linear.items()]
                         + [value * _number(values[left], "candidate") * _number(values[right], "candidate")
                            for (left, right), value in self.quadratic.items()])

    def __safe_getattr__(self, name):
        if name in {"add", "addTerms", "addConstant", "clear", "copy", "size", "getConstant"}:
            return getattr(self, name)
        raise UnsupportedSymbolicCapability("expression_attribute", f"unsupported expression attribute {name!r}")

    __frontier_safe_getattr__ = __safe_getattr__


@dataclass(eq=False)
class TempConstr:
    expression: object
    sense: str
    __frontier_symbolic__ = True

    def __post_init__(self):
        self.sense = _row_sense(self.sense)

    def __bool__(self):
        raise SymbolicError("a symbolic comparison cannot be a Python condition or chained comparison")

    def __rshift__(self, other):
        raise UnsupportedSymbolicCapability("indicator_implication_operator", "use explicit indicator constraint support")


class Var:
    __frontier_symbolic__ = True
    __frontier_math_capability__ = True
    __array_priority__ = 10000
    __hash__ = object.__hash__

    def __init__(self, model, index, source_name, kind, lb, ub):
        self.owner, self.index = model, index
        self.canonical_name = self.name = f"v{index}"
        self.source_name, self.kind = source_name, kind
        self._lb, self._ub = lb, ub
        self._start = None
        self.branch_priority = 0

    def as_expr(self): return Expr(linear={self.name: 1}, owner=self.owner)
    def __bool__(self): raise SymbolicError("a symbolic variable cannot be a Python condition")
    def __add__(self, other): return self.as_expr().__add__(other)
    def __radd__(self, other): return self.as_expr().__radd__(other)
    def __sub__(self, other): return self.as_expr().__sub__(other)
    def __rsub__(self, other): return self.as_expr().__rsub__(other)
    def __mul__(self, other): return self.as_expr().__mul__(other)
    def __rmul__(self, other): return self.as_expr().__rmul__(other)
    def __truediv__(self, other): return self.as_expr().__truediv__(other)
    def __pow__(self, power): return self.as_expr().__pow__(power)
    def __neg__(self): return -self.as_expr()
    def __le__(self, other): return self.as_expr().__le__(other)
    def __ge__(self, other): return self.as_expr().__ge__(other)
    def __eq__(self, other): return self.as_expr().__eq__(other)
    def __lt__(self, other): return self.as_expr().__lt__(other)
    def __gt__(self, other): return self.as_expr().__gt__(other)
    def __ne__(self, other): return self.as_expr().__ne__(other)

    @property
    def lb(self): return -math.inf if self._lb is None else self._lb
    @lb.setter
    def lb(self, value):
        self.owner._check_active()
        lower = _bound(value, lower=True)
        self.owner._validate_bounds(self.kind, lower, self._ub)
        self._lb = lower
        self.owner._invalidate_snapshot()
    LB = lb

    @property
    def ub(self): return math.inf if self._ub is None else self._ub
    @ub.setter
    def ub(self, value):
        self.owner._check_active()
        upper = _bound(value, lower=False)
        self.owner._validate_bounds(self.kind, self._lb, upper)
        self._ub = upper
        self.owner._invalidate_snapshot()
    UB = ub

    @property
    def VType(self): return {"continuous": "C", "integer": "I", "binary": "B"}[self.kind]
    @VType.setter
    def VType(self, value):
        self.owner._check_active()
        kind = _kind(value)
        self.owner._validate_bounds(kind, self._lb, self._ub)
        self.kind = kind
        self.owner._invalidate_snapshot()
    vtype = VType

    @property
    def VarName(self): return self.source_name
    @VarName.setter
    def VarName(self, value): self.source_name = self.owner._source_name(value)
    varName = VarName

    @property
    def Obj(self):
        if not isinstance(self.owner._objective, Expr):
            raise UnsupportedSymbolicCapability("linear_objective_attribute_on_nonlinear_expression")
        return self.owner._objective.linear.get(self.name, 0.0)
    @Obj.setter
    def Obj(self, value):
        self.owner._check_active()
        value = _number(value, "variable objective coefficient")
        if not isinstance(self.owner._objective, Expr):
            raise UnsupportedSymbolicCapability("linear_objective_attribute_on_nonlinear_expression")
        proposed = self.owner._objective.copy()
        proposed.linear.pop(self.name, None)
        if value:
            proposed.linear[self.name] = value
        self.owner._guard_model_terms(objective=proposed)
        self.owner._objective = proposed
        self.owner._invalidate_snapshot()
    obj = Obj

    @property
    def X(self):
        self.owner._check_active()
        if self.owner._values is None or self.name not in self.owner._values:
            raise UnsupportedSymbolicCapability("candidate_value_unavailable")
        return self.owner._values[self.name]
    x = X

    @property
    def RC(self):
        self.owner._check_active()
        if self.name not in self.owner._reduced_costs:
            raise UnsupportedSymbolicCapability("reduced_cost_unavailable")
        return self.owner._reduced_costs[self.name]

    @property
    def start(self): return self._start
    @start.setter
    def start(self, value): self._start = _number(value, "initial candidate value")
    Start = start

    @property
    def BranchPriority(self): return self.branch_priority
    @BranchPriority.setter
    def BranchPriority(self, value):
        if type(value) is not int: raise SymbolicError("branch priority must be an integer")
        self.branch_priority = value

    def setAttr(self, name, value): self.__safe_setattr__(name, value)
    def getAttr(self, name): return self.__safe_getattr__(name)

    def __safe_getattr__(self, name):
        if name in {"lb", "LB", "ub", "UB", "VType", "vtype", "VarName", "varName", "Obj", "obj", "X", "x", "RC"}:
            return getattr(self, name)
        if name in {"setAttr", "getAttr"}:
            return getattr(self, name)
        if name in {"Start", "start"}: return self.start
        if name == "BranchPriority": return self.branch_priority
        raise UnsupportedSymbolicCapability("variable_attribute", f"unsupported variable attribute {name!r}")

    def __safe_setattr__(self, name, value):
        if name in {"lb", "LB", "ub", "UB", "VType", "vtype", "VarName", "varName", "Obj", "obj"}:
            setattr(self, name, value)
            return
        if name in {"Start", "start"}:
            self.start = _number(value, "initial candidate value")
            return
        if name == "BranchPriority":
            if type(value) is not int:
                raise SymbolicError("branch priority must be an integer")
            self.branch_priority = value
            return
        raise UnsupportedSymbolicCapability("variable_attribute_assignment", f"unsupported variable attribute {name!r}")

    __frontier_safe_getattr__ = __safe_getattr__
    __frontier_safe_setattr__ = __safe_setattr__


class TupleDict(dict):
    __frontier_math_capability__ = True
    def select(self, *pattern):
        result = []
        for key, value in self.items():
            parts = key if isinstance(key, tuple) else (key,)
            if len(parts) == len(pattern) and all(wanted == "*" or wanted == actual for wanted, actual in zip(pattern, parts)):
                result.append(value)
        return result

    def sum(self, *pattern):
        return quicksum(self.select(*pattern) if pattern else self.values())

    def prod(self, coefficients, *pattern):
        if not isinstance(coefficients, Mapping):
            raise SymbolicError("tupledict.prod requires a coefficient mapping")
        keys = list(self)
        if pattern:
            keys = [key for key in keys if _key_matches(key, pattern)]
        return quicksum(coefficients[key] * self[key] for key in keys if key in coefficients)

    def __safe_getattr__(self, name):
        if name in {"sum", "select", "prod", "keys", "values", "items", "get", "update", "setdefault", "copy"}:
            return getattr(self, name)
        raise UnsupportedSymbolicCapability("tupledict_attribute", f"unsupported tupledict attribute {name!r}")

    __frontier_safe_getattr__ = __safe_getattr__


class TupleList(list):
    def select(self, *pattern): return TupleList(key for key in self if _key_matches(key, pattern))
    def __safe_getattr__(self, name):
        if name in {"select", "append", "extend", "count", "index", "copy"}:
            return getattr(self, name)
        raise UnsupportedSymbolicCapability("tuplelist_attribute")
    __frontier_safe_getattr__ = __safe_getattr__


def _key_matches(key, pattern):
    parts = key if isinstance(key, tuple) else (key,)
    return len(parts) == len(pattern) and all(p == "*" or p == v for p, v in zip(pattern, parts))


class Parameters:
    __frontier_math_capability__ = True
    def __init__(self, model): object.__setattr__(self, "model", model)
    def __getattr__(self, name): return self.__safe_getattr__(name)
    def __setattr__(self, name, value): self.__safe_setattr__(name, value)
    def __safe_getattr__(self, name):
        if name.startswith("_") or name not in self.model.parameters:
            raise UnsupportedSymbolicCapability("unknown_parameter_value", f"parameter {name!r} has no captured value")
        return self.model.parameters[name]
    def __safe_setattr__(self, name, value): self.model.setParam(name, value)
    __frontier_safe_getattr__ = __safe_getattr__
    __frontier_safe_setattr__ = __safe_setattr__


class Constr:
    __frontier_math_capability__ = True
    def __init__(self, model, index, source_name, temporary):
        self.owner, self.index = model, index
        self.name, self.source_name = f"c{index}", source_name
        self.expression, self.sense = temporary.expression, temporary.sense
        self.lazy = 0

    @property
    def Lazy(self): return self.lazy
    @Lazy.setter
    def Lazy(self, value):
        if type(value) is not int or value not in (-1, 0, 1, 2, 3): raise SymbolicError("invalid lazy-row level")
        self.lazy = value

    @property
    def Pi(self):
        self.owner._check_active()
        if self.name not in self.owner._duals:
            raise UnsupportedSymbolicCapability("dual_value_unavailable")
        return self.owner._duals[self.name]

    @property
    def ConstrName(self): return self.source_name
    @ConstrName.setter
    def ConstrName(self, value): self.source_name = self.owner._source_name(value)

    @property
    def RHS(self):
        if not isinstance(self.expression, Expr): raise UnsupportedSymbolicCapability("nonlinear_rhs_attribute")
        return -self.expression.constant
    @RHS.setter
    def RHS(self, value):
        self.owner._check_active()
        if not isinstance(self.expression, Expr): raise UnsupportedSymbolicCapability("nonlinear_rhs_attribute")
        self.expression.constant = -_number(value, "constraint RHS")
        self.owner._invalidate_snapshot()

    def __safe_getattr__(self, name):
        if name in {"Pi", "ConstrName", "RHS"}: return getattr(self, name)
        if name == "Lazy": return self.lazy
        raise UnsupportedSymbolicCapability("constraint_attribute")
    def __safe_setattr__(self, name, value):
        if name in {"ConstrName", "RHS"}: setattr(self, name, value); return
        if name == "Lazy" and type(value) is int and value in (-1, 0, 1, 2, 3): self.lazy = value; return
        raise UnsupportedSymbolicCapability("constraint_attribute_assignment")
    __frontier_safe_getattr__ = __safe_getattr__
    __frontier_safe_setattr__ = __safe_setattr__


class Column:
    """Explicit coefficients in existing linear rows for column workflows."""
    __frontier_math_capability__ = True

    def __init__(self, coefficients=None, constraints=None):
        self.coefficients = {}
        if coefficients is not None or constraints is not None:
            if coefficients is None or constraints is None: raise SymbolicError("Column needs coefficients and rows")
            self.addTerms(coefficients, constraints)

    def addTerms(self, coefficients, constraints):
        if isinstance(constraints, Constr):
            pairs = [(coefficients, constraints)]
        else:
            coefficients, constraints = list(coefficients), list(constraints)
            if len(coefficients) != len(constraints): raise SymbolicError("Column coefficient/row lengths differ")
            pairs = list(zip(coefficients, constraints))
        proposed = dict(self.coefficients)
        owner = None
        for row in proposed: owner = _join_owner(owner, row.owner)
        for coefficient, row in pairs:
            if not isinstance(row, Constr) or not isinstance(row.expression, Expr) or row.expression.quadratic:
                raise UnsupportedSymbolicCapability("column_in_nonlinear_row")
            row.owner._check_active()
            owner = _join_owner(owner, row.owner)
            value = _number(proposed.get(row, 0) + _number(coefficient, "column coefficient"))
            if value: proposed[row] = value
            else: proposed.pop(row, None)
        self.coefficients = proposed

    def size(self): return len(self.coefficients)
    def clear(self): self.coefficients = {}
    def getConstr(self, index): return list(self.coefficients)[index]
    def getCoeff(self, index): return list(self.coefficients.values())[index]
    def __safe_getattr__(self, name):
        if name in {"addTerms", "size", "clear", "getConstr", "getCoeff"}: return getattr(self, name)
        raise UnsupportedSymbolicCapability("column_attribute")
    __frontier_safe_getattr__ = __safe_getattr__


class Model:
    __frontier_math_capability__ = True
    def __init__(self, name="", *, limits=None, solve_handler=None):
        self.name = str(name)
        self.limits = limits or SymbolicLimits()
        self.variables = []
        self._variables_by_name = {}
        self.constraints = []
        self.general_constraints = []
        self._objective = Expr(owner=self)
        self._sense = "min"
        self.parameters = {}
        self.Params = self.params = Parameters(self)
        self._solve_handler = solve_handler
        self._runtime_capabilities = set()
        self._values, self._duals, self._reduced_costs = None, {}, {}
        self._snapshot = None
        self._terms = 0
        self._unsupported = set()
        self._source_attributes = {}
        self._disposed = False
        self._next_constraint_id = 0

    def _check_active(self):
        if self._disposed: raise UnsupportedSymbolicCapability("disposed_model")

    def __getattr__(self, name):
        return self.__safe_getattr__(name)

    def _invalidate_snapshot(self):
        self._values, self._snapshot = None, None
        self._duals, self._reduced_costs = {}, {}

    def _source_name(self, name):
        if not isinstance(name, str): raise SymbolicError("source labels must be strings")
        if len(name.encode()) > self.limits.max_source_name_bytes: raise SymbolicResourceError("source label too long")
        return name

    @staticmethod
    def _validate_bounds(kind, lb, ub):
        if lb is not None and ub is not None and lb > ub:
            raise SymbolicError("inconsistent variable bounds")
        if kind == "binary" and (lb is None or ub is None or lb < 0 or ub > 1):
            raise SymbolicError("binary bounds must lie within [0,1]")

    def _owned_expression(self, value):
        if _foreign_expression(value):
            if not callable(getattr(type(value), "__frontier_expression_ir__", None)):
                raise UnsupportedSymbolicCapability("unknown_nonlinear_expression_protocol")
            _join_owner(self, value.owner)
            return value
        value = _expression(value)
        _join_owner(self, value.owner)
        references = set(value.linear) | {name for pair in value.quadratic for name in pair}
        if not references <= self._variables_by_name.keys():
            raise SymbolicError("expression references an unknown canonical variable")
        return value.copy()

    def _guard_model_terms(self, *, added_terms=0, objective=None):
        objective = self._objective if objective is None else objective
        count = len(objective.linear) + len(objective.quadratic) if isinstance(objective, Expr) else 0
        if self._terms + added_terms + count > self.limits.max_terms:
            raise SymbolicResourceError("model polynomial coefficients exceed construction term limit")

    def addVar(self, lb=0, ub=math.inf, obj=0, vtype="C", name="", column=None):
        self._check_active()
        if column is not None and not isinstance(column, Column):
            raise UnsupportedSymbolicCapability("unknown_column_object")
        column_terms = {} if column is None else dict(column.coefficients)
        for row in column_terms:
            if row.owner is not self or row not in self.constraints:
                raise SymbolicError("Column references a foreign or removed constraint")
        if len(self.variables) >= self.limits.max_variables:
            raise SymbolicResourceError("model exceeds construction variable limit")
        kind = _kind(vtype)
        lower, upper = _bound(lb, lower=True), _bound(ub, lower=False)
        if kind == "binary":
            # Gurobi intersects the requested binary bounds with {0,1}.
            lower = max(0.0, lower) if lower is not None else 0.0
            upper = min(1.0, upper) if upper is not None else 1.0
        self._validate_bounds(kind, lower, upper)
        coefficient = _number(obj, "variable objective coefficient")
        self._guard_model_terms(added_terms=(1 if coefficient else 0) + len(column_terms))
        source_name = self._source_name(name) or f"C{len(self.variables)}"
        variable = Var(self, len(self.variables), source_name, kind, lower, upper)
        self.variables.append(variable)
        self._variables_by_name[variable.name] = variable
        if coefficient:
            self._objective += coefficient * variable
        for row, value in column_terms.items(): row.expression.linear[variable.name] = value
        self._terms += len(column_terms)
        self._invalidate_snapshot()
        return variable

    def addVars(self, *indices, lb=0, ub=math.inf, obj=0, vtype="C", name=""):
        self._check_active()
        if not indices: raise SymbolicError("addVars requires explicit index sets")
        axes = []
        for axis in indices:
            if isinstance(axis, numbers.Integral) and not isinstance(axis, bool):
                if axis < 0: raise SymbolicError("negative addVars dimension")
                axis = range(int(axis))
            try: size = len(axis)
            except TypeError:
                axis = list(itertools.islice(axis, self.limits.max_addvars_entries + 1)); size = len(axis)
            if size > self.limits.max_addvars_entries:
                raise SymbolicResourceError("addVars index set exceeds construction limit")
            axes.append(list(axis))
        count = math.prod(map(len, axes))
        if count > self.limits.max_addvars_entries or len(self.variables) + count > self.limits.max_variables:
            raise SymbolicResourceError("addVars Cartesian product exceeds construction limit")
        keys = axes[0] if len(axes) == 1 else list(itertools.product(*axes))
        result = TupleDict()
        for offset, key in enumerate(keys):
            try: hash(key)
            except TypeError: raise SymbolicError("addVars keys must be hashable scalars or tuples") from None
            if isinstance(key, tuple) and any(isinstance(part, (tuple, list, dict)) for part in key):
                raise SymbolicError("nested addVars index tuples are unsupported")
            if key in result: raise SymbolicError("duplicate addVars key")
            def item(value, label):
                if isinstance(value, Mapping):
                    if key not in value: raise SymbolicError(f"missing {label} for addVars key {key!r}")
                    return value[key]
                if isinstance(value, (list, tuple)):
                    if len(indices) != 1 or len(value) != len(keys):
                        raise SymbolicError(f"list {label} must match one-dimensional explicit indices")
                    return value[offset]
                return value
            if isinstance(name, str):
                parts = key if isinstance(key, tuple) else (key,)
                label = name + "[" + ",".join(str(part) for part in parts) + "]" if name else ""
            else: label = item(name, "name")
            result[key] = self.addVar(lb=item(lb, "lb"), ub=item(ub, "ub"), obj=item(obj, "obj"),
                                     vtype=item(vtype, "vtype"), name=label)
        return result

    def addConstr(self, constraint, *args, name=""):
        self._check_active()
        if len(args) == 1 and isinstance(args[0], str):
            if name: raise SymbolicError("constraint name supplied twice")
            name = args[0]
        elif len(args) in (2, 3):
            if len(args) == 3:
                if name: raise SymbolicError("constraint name supplied twice")
                name = args[2]
            constraint = TempConstr(_expression(constraint) - args[1], _row_sense(args[0]))
        elif args: raise SymbolicError("unsupported addConstr signature")
        if isinstance(constraint, bool): constraint = TempConstr(Expr(0 if constraint else 1), "==")
        if not isinstance(constraint, TempConstr):
            protocol = getattr(type(constraint), "__frontier_constraint_ir__", None)
            if protocol is None: raise SymbolicError("addConstr requires a symbolic comparison")
            record = protocol(constraint)
            expression = getattr(constraint, "expression", None)
            if expression is None: raise SymbolicError("nonlinear constraint needs an owned expression")
            constraint = TempConstr(expression, record["sense"])
        expression = self._owned_expression(constraint.expression)
        if len(self.constraints) + len(self.general_constraints) >= self.limits.max_constraints:
            raise SymbolicResourceError("model exceeds construction constraint limit")
        terms = len(expression.linear) + len(expression.quadratic) if isinstance(expression, Expr) else 0
        self._guard_model_terms(added_terms=terms)
        row = Constr(self, self._next_constraint_id, self._source_name(name) or f"R{self._next_constraint_id}", TempConstr(expression, constraint.sense))
        self._next_constraint_id += 1
        self.constraints.append(row); self._terms += terms
        self._invalidate_snapshot()
        return row

    addQConstr = addConstr
    addLConstr = addConstr

    def addConstrs(self, constraints, name=""):
        if isinstance(constraints, Mapping):
            entries = constraints.items()
        elif callable(getattr(type(constraints), "__frontier_indexed_items__", None)):
            entries = constraints.__frontier_indexed_items__()
        else:
            raise UnsupportedSymbolicCapability("addConstrs_generator_indices", "explicit generator index provenance is required")
        result = TupleDict()
        for key, value in entries:
            if key in result: raise SymbolicError("duplicate addConstrs index")
            label = name + "[" + ",".join(map(str, key if isinstance(key, tuple) else (key,))) + "]" if name else ""
            result[key] = self.addConstr(value, name=label)
        return result

    def addGenConstrIndicator(self, binvar, binval, lhs, sense=None, rhs=None, name=""):
        self._check_active()
        if not isinstance(binvar, Var) or binvar.owner is not self or binvar.kind != "binary":
            raise SymbolicError("indicator trigger must be a binary variable from this model")
        if type(binval) not in (bool, int) or binval not in (0, 1): raise SymbolicError("indicator value must be 0 or 1")
        if isinstance(lhs, TempConstr):
            if sense is not None or rhs is not None: raise SymbolicError("indicator comparison supplied with duplicate sense/RHS")
            temporary = lhs
        else:
            if sense is None or rhs is None: raise SymbolicError("indicator expression requires sense and RHS")
            temporary = TempConstr(_expression(lhs) - rhs, _row_sense(sense))
        expression = self._owned_expression(temporary.expression)
        if not isinstance(expression, Expr) or expression.degree > 1:
            raise UnsupportedSymbolicCapability("nonlinear_indicator")
        if len(self.constraints) + len(self.general_constraints) >= self.limits.max_constraints:
            raise SymbolicResourceError("model exceeds construction constraint limit")
        self._guard_model_terms(added_terms=len(expression.linear))
        record = {"kind": "indicator", "name": f"g{len(self.general_constraints)}", "source_name": self._source_name(name),
                  "binvar": binvar.name, "active": bool(binval), "expression": expression.to_ir(),
                  "sense": temporary.sense, "rhs": 0.0}
        self.general_constraints.append(record)
        self._terms += len(expression.linear)
        self._invalidate_snapshot()
        return record

    def addGenConstrMax(self, resvar, vars, constant=None, name=""):
        """Retain a max equality using owned canonical variable identities."""
        from .general_constraints import GeneralConstraintError, validate_max_constraint

        self._check_active()
        def canonical(variable):
            if (not isinstance(variable, Var) or variable.owner is not self
                    or self._variables_by_name.get(variable.name) is not variable):
                raise SymbolicError("max variables must be current variable objects from this model")
            return variable.name

        result = canonical(resvar)
        if isinstance(vars, Mapping):
            raise UnsupportedSymbolicCapability("max_operand_mapping", "max requires explicit variable values, not mapping keys")
        try:
            operands = list(itertools.islice(iter(vars), self.limits.max_terms + 1))
        except TypeError:
            raise SymbolicError("max operands must be an iterable of model variables") from None
        if len(operands) > self.limits.max_terms:
            raise SymbolicResourceError("max operands exceed construction term limit")
        references = [canonical(variable) for variable in operands]
        record = {"kind": "max", "name": f"g{len(self.general_constraints)}",
                  "source_name": self._source_name(name), "result": result,
                  "operands": references,
                  "constant": None if constant is None else _number(constant, "max constant")}
        try:
            record = validate_max_constraint(record, self._variables_by_name)
        except GeneralConstraintError as error:
            raise SymbolicError(str(error)) from None
        if len(self.constraints) + len(self.general_constraints) >= self.limits.max_constraints:
            raise SymbolicResourceError("model exceeds construction constraint limit")
        terms = len(references) + 1
        self._guard_model_terms(added_terms=terms)
        self.general_constraints.append(record)
        self._terms += terms
        self._invalidate_snapshot()
        return copy.deepcopy(record)

    def setObjective(self, expression, sense=None):
        self._check_active()
        new_sense = self._sense if sense is None else _sense(sense)
        expression = self._owned_expression(expression)
        self._guard_model_terms(objective=expression)
        self._objective = expression
        self._sense = new_sense
        self._invalidate_snapshot()

    def getObjective(self):
        self._check_active()
        return self._objective.copy() if isinstance(self._objective, Expr) else self._objective

    @property
    def ModelSense(self): return 1 if self._sense == "min" else -1
    @ModelSense.setter
    def ModelSense(self, value):
        self._check_active()
        self._sense = _sense(value)
        self._invalidate_snapshot()
    modelSense = ModelSense

    def setParam(self, name, value):
        self._check_active()
        if not isinstance(name, str) or not name or name.startswith("_"):
            raise SymbolicError("parameter name must be a public string")
        if not isinstance(value, (str, bool, int, float, type(None))):
            raise SymbolicError("captured parameters must be JSON scalar values")
        if isinstance(value, float) and not math.isfinite(value): raise SymbolicError("parameter must be finite")
        self.parameters[name] = value

    def setAttr(self, name, *values):
        if len(values) == 1: return self.__safe_setattr__(name, values[0])
        if len(values) == 2:
            objects, attributes = list(values[0]), list(values[1])
            if len(objects) != len(attributes): raise SymbolicError("setAttr vector length mismatch")
            for obj, value in zip(objects, attributes):
                if not isinstance(obj, (Var, Constr)) or obj.owner is not self: raise SymbolicError("foreign setAttr object")
                obj.__safe_setattr__(name, value)
            return
        raise SymbolicError("unsupported setAttr signature")

    def getAttr(self, name, objects=None):
        if objects is None: return self.__safe_getattr__(name)
        def attribute(value):
            if not isinstance(value, (Var, Constr)) or value.owner is not self:
                raise SymbolicError("foreign getAttr object")
            return value.__safe_getattr__(name)
        if isinstance(objects, Mapping): return TupleDict({key: attribute(value) for key, value in objects.items()})
        return [attribute(value) for value in objects]

    def getVars(self): return list(self.variables)
    def getConstrs(self): return list(self.constraints)
    def getVarByName(self, name):
        found = [variable for variable in self.variables if variable.source_name == name]
        if len(found) > 1: raise UnsupportedSymbolicCapability("ambiguous_source_variable_name")
        return found[0] if found else None

    def update(self): self._check_active(); return None

    def chgCoeff(self, row, variable, value):
        self._check_active()
        if not isinstance(row, Constr) or row.owner is not self or row not in self.constraints:
            raise SymbolicError("coefficient update requires a current model constraint")
        if not isinstance(variable, Var) or variable.owner is not self:
            raise SymbolicError("coefficient update requires a model variable")
        if not isinstance(row.expression, Expr) or row.expression.quadratic:
            raise UnsupportedSymbolicCapability("change_coefficient_in_nonlinear_row")
        value = _number(value)
        old = variable.name in row.expression.linear
        delta = int(value != 0) - int(old)
        self._guard_model_terms(added_terms=delta)
        row.expression.linear.pop(variable.name, None)
        if value: row.expression.linear[variable.name] = value
        self._terms += delta
        self._invalidate_snapshot()

    def remove(self, objects):
        self._check_active()
        if isinstance(objects, Constr): objects = [objects]
        elif isinstance(objects, Var): raise UnsupportedSymbolicCapability("remove_variable")
        elif isinstance(objects, Mapping): objects = list(objects.values())
        else: objects = list(objects)
        if any(not isinstance(row, Constr) or row.owner is not self or row not in self.constraints for row in objects):
            raise UnsupportedSymbolicCapability("remove_noncurrent_or_nonconstraint_object")
        identities = {id(row) for row in objects}
        for row in self.constraints:
            if id(row) in identities and isinstance(row.expression, Expr):
                self._terms -= len(row.expression.linear) + len(row.expression.quadratic)
        self.constraints = [row for row in self.constraints if id(row) not in identities]
        self._invalidate_snapshot()

    def copy(self):
        self._check_active()
        result = Model(self.name, limits=self.limits, solve_handler=self._solve_handler)
        def rebound(expression):
            if isinstance(expression, Expr):
                return Expr(expression.constant, linear=expression.linear, quadratic=expression.quadratic, owner=result)
            rebinder = getattr(type(expression), "__frontier_rebind_owner__", None)
            if rebinder is None: raise UnsupportedSymbolicCapability("nonlinear_model_copy")
            return rebinder(expression, result)
        result.variables = [Var(result, var.index, var.source_name, var.kind, var._lb, var._ub) for var in self.variables]
        result._variables_by_name = {var.name: var for var in result.variables}
        result._objective, result._sense = rebound(self._objective), self._sense
        for row in self.constraints:
            clone = Constr(result, row.index, row.source_name, TempConstr(rebound(row.expression), row.sense))
            clone.lazy = row.lazy
            result.constraints.append(clone)
        result.general_constraints = copy.deepcopy(self.general_constraints)
        result.parameters = dict(self.parameters)
        result._runtime_capabilities = set(self._runtime_capabilities)
        result._unsupported = set(self._unsupported)
        result._terms, result._next_constraint_id = self._terms, self._next_constraint_id
        # No native result, warm start, or arbitrary source callback bindings
        # become evidence that this new model was optimized.
        return result

    def relax(self):
        self._check_active()
        if self.general_constraints or self._runtime_capabilities:
            raise UnsupportedSymbolicCapability("relax_general_or_callback_model")
        result = self.copy()
        for variable in result.variables: variable.kind = "continuous"
        return result

    def reset(self, clearall=0):
        self._check_active()
        if clearall not in (0, 1): raise SymbolicError("reset clearall must be 0 or 1")
        self._invalidate_snapshot()
        if clearall:
            for variable in self.variables: variable._start = None

    def dispose(self):
        self._invalidate_snapshot()
        self._disposed = True

    def optimize(self, *args, **kwargs):
        self._check_active()
        if self._solve_handler is not None:
            snapshot = self._solve_handler(self, *args, **kwargs)
            if snapshot is not None: self.apply_snapshot(snapshot)
            return None
        if args or kwargs:
            callback = args[0] if len(args) == 1 and not kwargs else kwargs.get("callback")
            if (len(args) > 1 or set(kwargs) - {"callback"} or (args and kwargs)):
                raise UnsupportedSymbolicCapability("optimize_arguments")
            if callback is not None:
                self._runtime_capabilities.add("callback")
                raise CaptureNeedsCapability(self, "callback", callback=callback)
        raise CaptureComplete(self)

    def apply_snapshot(self, snapshot):
        """Bind an explicitly supplied provider result; no data is synthesized."""
        self._check_active()
        if not isinstance(snapshot, Mapping) or "status" not in snapshot:
            raise SymbolicError("solve snapshot needs an explicit status")
        self._status_code(snapshot["status"])
        values = snapshot.get("values")
        if values is not None:
            if not isinstance(values, Mapping) or set(values) != {v.name for v in self.variables}:
                raise SymbolicError("solve snapshot must provide exactly every canonical variable")
            values = {key: _number(value, "candidate") for key, value in values.items()}
        duals = {key: _number(value, "dual") for key, value in (snapshot.get("duals") or {}).items()}
        reduced = {key: _number(value, "reduced cost") for key, value in (snapshot.get("reduced_costs") or {}).items()}
        if not set(duals) <= {c.name for c in self.constraints} or not set(reduced) <= {v.name for v in self.variables}:
            raise SymbolicError("solve snapshot contains foreign dual/reduced-cost identities")
        for key in ("objective", "bound", "gap", "runtime", "reported_objective"):
            if snapshot.get(key) is not None: _number(snapshot[key], key)
        if snapshot.get("node_count") is not None:
            _node_count(snapshot["node_count"])
        self._values, self._snapshot = values, dict(snapshot)
        self._duals, self._reduced_costs = duals, reduced

    @property
    def Status(self):
        self._check_active()
        if self._snapshot is None: return 1  # GRB.LOADED, not a solve result.
        return self._status_code(self._snapshot["status"])

    @staticmethod
    def _status_code(value):
        names = {"optimal": 2, "infeasible": 3, "unbounded": 5, "timeout": 9,
                 "time_limit": 9, "time_limit_with_feasible": 9,
                 "feasible": 13, "interrupted": 11, "error": 12}
        if type(value) is int and 1 <= value <= 17: return value
        if isinstance(value, str) and value in names: return names[value]
        raise UnsupportedSymbolicCapability("provider_status_mapping", f"unmapped solve status {value!r}")
    status = Status

    @property
    def SolCount(self): return 1 if self._values is not None else 0
    solCount = SolCount
    @property
    def ObjVal(self):
        self._check_active()
        if self._values is None: raise UnsupportedSymbolicCapability("objective_value_unavailable")
        if self._snapshot.get("objective") is not None:
            return _number(self._snapshot["objective"], "provider objective")
        if isinstance(self._objective, Expr): return self._objective.evaluate(self._values)
        if self._snapshot.get("objective") is None: raise UnsupportedSymbolicCapability("nonlinear_objective_value_unavailable")
        return _number(self._snapshot["objective"], "reported objective")
    objVal = ObjVal

    def recomputed_objective(self):
        if self._values is None: raise UnsupportedSymbolicCapability("objective_value_unavailable")
        if isinstance(self._objective, Expr): return self._objective.evaluate(self._values)
        evaluator = getattr(type(self._objective), "evaluate", None)
        if evaluator is None: raise UnsupportedSymbolicCapability("nonlinear_objective_recompute")
        return _number(evaluator(self._objective, self._values), "recomputed objective")

    def callback_attributes(self):
        """Trusted adapters get only fields explicitly assigned by source AST."""
        return dict(self._source_attributes)

    def _snapshot_scalar(self, key):
        if self._snapshot is None or self._snapshot.get(key) is None:
            raise UnsupportedSymbolicCapability(f"{key}_unavailable")
        return _number(self._snapshot[key], key)
    @property
    def ObjBound(self): return self._snapshot_scalar("bound")
    @property
    def MIPGap(self): return self._snapshot_scalar("gap")
    @property
    def Runtime(self): return self._snapshot_scalar("runtime")
    @property
    def NodeCount(self):
        self._check_active()
        if self._snapshot is None or self._snapshot.get("node_count") is None:
            raise UnsupportedSymbolicCapability("node_count_unavailable")
        return _node_count(self._snapshot["node_count"])
    @property
    def NumVars(self): return len(self.variables)
    @property
    def NumConstrs(self):
        # The source API reports the linear and quadratic row classes separately.
        return sum(1 for row in self.constraints if isinstance(row.expression, Expr) and not row.expression.quadratic)
    @property
    def NumQConstrs(self):
        return sum(1 for row in self.constraints if isinstance(row.expression, Expr) and row.expression.quadratic)
    @property
    def NumNZs(self):
        # Gurobi's linear matrix statistic excludes quadratic-constraint rows.
        if any(not isinstance(row.expression, Expr) for row in self.constraints):
            raise UnsupportedSymbolicCapability("nonlinear_constraint_matrix_statistics")
        return sum(len(row.expression.linear) for row in self.constraints if not row.expression.quadratic)

    def to_ir(self):
        self._check_active()
        if self._unsupported:
            raise UnsupportedSymbolicCapability(sorted(self._unsupported)[0])
        def expression_ir(expression):
            encoded = expression.__frontier_expression_ir__()
            if not isinstance(encoded, dict): raise SymbolicError("expression encoder must return JSON object")
            return encoded
        capabilities = set(self._runtime_capabilities)
        for expression in [self._objective] + [row.expression for row in self.constraints]:
            capabilities.update(expression.__frontier_capabilities__())
        for record in self.general_constraints:
            kind = record.get("kind")
            if kind == "indicator": capabilities.add("indicator")
            elif kind == "max": capabilities.add("general_max")
            else: raise UnsupportedSymbolicCapability("general_constraint_kind", f"unsupported general constraint {kind!r}")
        if not capabilities: capabilities.add("linear")
        return {"schema": SCHEMA, "name": self.name,
                "variables": [{"name": var.name, "source_name": var.source_name, "type": var.kind,
                               "lb": var._lb, "ub": var._ub} for var in self.variables],
                "objective": {"sense": self._sense, "expression": expression_ir(self._objective)},
                "constraints": [{"name": row.name, "source_name": row.source_name, "sense": row.sense,
                                 "expression": expression_ir(row.expression), "rhs": 0.0,
                                 **({"lazy": row.lazy} if row.lazy else {})} for row in self.constraints],
                "general_constraints": copy.deepcopy(self.general_constraints), "parameters": dict(self.parameters),
                "required_capabilities": sorted(capabilities), "construction_complete": not bool(self._runtime_capabilities),
                "construction_limits": vars(self.limits).copy(),
                "runtime_result_bound": self._snapshot is not None}

    to_dict = to_ir

    def to_linear_model(self):
        from ..common import LinearModel
        ir = self.to_ir()
        if not ir["construction_complete"] or set(ir["required_capabilities"]) - {"linear"}:
            raise UnsupportedSymbolicCapability("nonlinear_or_runtime_model_cannot_export_linear")
        result = LinearModel(sense=self._sense)
        for var in self.variables:
            result.add_variable(var.name, kind=var.kind, lb=var._lb, ub=var._ub)
        for row in self.constraints:
            if not isinstance(row.expression, Expr) or row.expression.quadratic:
                raise UnsupportedSymbolicCapability("quadratic_constraint_cannot_export_linear")
            result.add_constraint(row.name, row.expression.linear, row.sense, -row.expression.constant)
        result.set_objective(self._objective.linear, sense=self._sense, constant=self._objective.constant)
        return result

    def __safe_getattr__(self, name):
        methods = {"addVar", "addVars", "addConstr", "addQConstr", "addLConstr", "addConstrs", "addGenConstrIndicator", "addGenConstrMax",
                   "setObjective", "getObjective", "setParam", "setAttr", "getAttr", "getVars", "getConstrs", "getVarByName",
                   "update", "optimize", "copy", "relax", "remove", "chgCoeff", "reset", "dispose"}
        attributes = {"Params", "params", "ModelSense", "modelSense", "Status", "status", "SolCount", "solCount",
                      "ObjVal", "objVal", "ObjBound", "MIPGap", "Runtime", "NodeCount", "NumVars", "NumConstrs",
                      "NumQConstrs", "NumNZs"}
        if name != "dispose": self._check_active()
        if name in methods or name in attributes: return getattr(self, name)
        if isinstance(name, str) and name.startswith("_") and not name.startswith("__") and name in self._source_attributes:
            return self._source_attributes[name]
        self._unsupported.add("model_attribute:" + str(name))
        raise UnsupportedSymbolicCapability("model_attribute", f"unsupported model attribute {name!r}")

    def __safe_hasattr__(self, name):
        """Only known optional result metadata can be absent without tainting math."""
        self._check_active()
        optional_snapshot_fields = {"ObjBound": "bound", "MIPGap": "gap",
                                    "Runtime": "runtime", "NodeCount": "node_count"}
        if name in optional_snapshot_fields:
            return self._snapshot is not None and self._snapshot.get(optional_snapshot_fields[name]) is not None
        self.__safe_getattr__(name)
        return True

    def __safe_setattr__(self, name, value):
        if name in {"ModelSense", "modelSense"}: self.ModelSense = value; return
        if (isinstance(name, str) and name.startswith("_") and not name.startswith("__")
                and not hasattr(type(self), name) and name not in vars(self)):
            self._validate_source_binding(value)
            self._source_attributes[name] = value
            return
        self._unsupported.add("model_attribute_assignment:" + str(name))
        raise UnsupportedSymbolicCapability("model_attribute_assignment")
    __frontier_safe_getattr__ = __safe_getattr__
    __frontier_safe_setattr__ = __safe_setattr__
    __frontier_safe_hasattr__ = __safe_hasattr__

    def _validate_source_binding(self, value, seen=None):
        if value is None or isinstance(value, (str, bool, int, float)):
            if isinstance(value, float) and not math.isfinite(value): raise SymbolicError("source math binding is nonfinite")
            return
        if isinstance(value, (Var, Expr, Constr, TempConstr)):
            owner = value.expression.owner if isinstance(value, TempConstr) else value.owner
            _join_owner(self, owner)
            return
        seen = set() if seen is None else seen
        if id(value) in seen: raise SymbolicError("cyclic source math binding")
        seen.add(id(value))
        if isinstance(value, Mapping):
            if len(value) > self.limits.max_addvars_entries: raise SymbolicResourceError("source math binding too large")
            for key, item in value.items():
                self._validate_source_binding(key, seen.copy()); self._validate_source_binding(item, seen.copy())
            return
        if isinstance(value, (list, tuple, set, range)):
            if len(value) > self.limits.max_addvars_entries: raise SymbolicResourceError("source math binding too large")
            for item in value: self._validate_source_binding(item, seen.copy())
            return
        raise UnsupportedSymbolicCapability("source_model_binding", "model source attributes must contain mathematical data only")


def quicksum(values):
    result = Expr()
    iterator = iter(values)
    for value in iterator:
        if _foreign_expression(value): return sum(itertools.chain((result, value), iterator))
        result += value
    return result


def LinExpr(*args):
    if not args: return Expr()
    if len(args) == 1:
        value = args[0]
        if isinstance(value, (Expr, Var, numbers.Real)):
            return _expression(value).copy()
        result = Expr()
        for term in value:
            if not isinstance(term, (tuple, list)) or len(term) != 2:
                raise SymbolicError("LinExpr iterable requires (coefficient,variable) pairs")
            result.addTerms(term[0], term[1])
        return result
    if len(args) == 2:
        result = Expr(); result.addTerms(args[0], args[1]); return result
    raise SymbolicError("unsupported LinExpr constructor")


QuadExpr = LinExpr


class _Constants:
    __frontier_math_capability__ = True
    _values = {"BINARY": "B", "INTEGER": "I", "CONTINUOUS": "C", "SEMICONT": "S", "SEMIINT": "N",
               "MINIMIZE": 1, "MAXIMIZE": -1, "INFINITY": math.inf,
               "LESS_EQUAL": "<", "GREATER_EQUAL": ">", "EQUAL": "=",
               "LOADED": 1, "OPTIMAL": 2, "INFEASIBLE": 3, "INF_OR_UNBD": 4, "UNBOUNDED": 5,
               "CUTOFF": 6, "ITERATION_LIMIT": 7, "NODE_LIMIT": 8, "TIME_LIMIT": 9,
               "SOLUTION_LIMIT": 10, "INTERRUPTED": 11, "NUMERIC": 12, "SUBOPTIMAL": 13,
               "USER_OBJ_LIMIT": 15, "SOS_TYPE1": 1, "SOS_TYPE2": 2}
    def __getattr__(self, name): return self.__safe_getattr__(name)
    def __safe_getattr__(self, name):
        if name in self._values: return self._values[name]
        if name == "Attr": return _AttributeConstants()
        if name == "Callback": return _CallbackConstants()
        raise UnsupportedSymbolicCapability("GRB_constant", f"unsupported GRB constant {name!r}")
    __frontier_safe_getattr__ = __safe_getattr__


class _AttributeConstants:
    def __safe_getattr__(self, name):
        if name in {"ModelSense", "LB", "UB", "VType", "Obj", "VarName", "X", "Pi", "RC", "Lazy", "Start", "BranchPriority"}: return name
        raise UnsupportedSymbolicCapability("GRB_attribute_constant")
    __frontier_safe_getattr__ = __safe_getattr__


class _CallbackConstants:
    # Values match Gurobi's public where-code interface; no callback is invoked.
    _values = {"POLLING": 0, "PRESOLVE": 1, "SIMPLEX": 2, "MIP": 3, "MIPSOL": 4, "MIPNODE": 5, "MESSAGE": 6, "BARRIER": 7}
    def __safe_getattr__(self, name):
        if name in self._values: return self._values[name]
        raise UnsupportedSymbolicCapability("callback_info_constant")
    __frontier_safe_getattr__ = __safe_getattr__


GRB = _Constants()


class GurobiAPI:
    __frontier_math_capability__ = True
    def __init__(self, *, limits=None, solve_handler=None):
        self.limits = limits or SymbolicLimits()
        self.solve_handler = solve_handler
        self.models = []
        self.GRB = GRB

    def Model(self, name="", env=None):
        if env is not None: raise UnsupportedSymbolicCapability("gurobi_environment")
        model = Model(name, limits=self.limits, solve_handler=self.solve_handler)
        self.models.append(model)
        return model

    def __getattr__(self, name):
        return self.__safe_getattr__(name)

    @staticmethod
    def multidict(data):
        if not isinstance(data, Mapping): raise SymbolicError("multidict requires a mapping")
        keys = list(data)
        lengths = {len(v) if isinstance(v, (list, tuple)) else 1 for v in data.values()}
        if len(lengths) > 1: raise SymbolicError("multidict value lengths differ")
        width = next(iter(lengths), 0)
        return (TupleList(keys),) + tuple(TupleDict({k: (data[k][i] if isinstance(data[k], (list, tuple)) else data[k]) for k in keys}) for i in range(width))

    def __safe_getattr__(self, name):
        if name == "Model": return self.Model
        if name == "GRB": return GRB
        if name == "quicksum": return quicksum
        if name == "LinExpr": return LinExpr
        if name == "QuadExpr": return QuadExpr
        if name == "Column": return Column
        if name == "tupledict": return TupleDict
        if name == "tuplelist": return TupleList
        if name == "multidict": return self.multidict
        raise UnsupportedSymbolicCapability("gurobi_math_api", f"unsupported mathematical API gp.{name}")
    __frontier_safe_getattr__ = __safe_getattr__
