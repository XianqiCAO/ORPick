"""CP-SAT for exact, finite-domain integer versions of prepared source models.

The conversion reads canonical JSON number representations as rational numbers.
It never rounds a coefficient, drops a continuous variable, or invents a bound.
Structural exclusions are available before any performance run via preflight().
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
import math
import time

from ..core.types import ErrorType, ExitStatus, Observation, TraceEvent
from ..datasets.source_tasks.common import LinearModel, PreparedTask, SourceTaskError, load_prepared_task
from ..formulations.base import BuiltCP, Formulation
from . import events as E
from .execute import _budget_record, _exhausted, _finish, _rel_gap

CONVERTER_VERSION = "source-cpsat-exact-v1"
# A conservative overflow margin, not a numerical relaxation or solve budget.
MAX_ACTIVITY = 2**62 - 1
MAX_DECIMAL_SCALE = 10**18
FORMULATION = "source_task_cpsat_exact"


class SourceCPSatNotApplicable(SourceTaskError):
    def __init__(self, reason_code, reason):
        self.reason_code = reason_code
        super().__init__(reason)


def _fraction(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SourceCPSatNotApplicable("invalid_number", "model contains a non-finite/non-numeric value")
    return Fraction(str(value))


def _ceil(value):
    return -((-value.numerator) // value.denominator)


def _coefficients(values):
    fractions = {name: _fraction(value) for name, value in values.items() if value != 0}
    scale = 1
    for value in fractions.values():
        scale = math.lcm(scale, value.denominator)
        if scale > MAX_DECIMAL_SCALE:
            raise SourceCPSatNotApplicable("decimal_scale_limit", "exact decimal multiplier exceeds 10^18")
    integers = {name: value.numerator * (scale // value.denominator) for name, value in fractions.items()}
    gcd = reduce(math.gcd, (abs(v) for v in integers.values()), 0) or 1
    return {name: value // gcd for name, value in integers.items()}, Fraction(gcd, scale)


@dataclass
class IntegerPlan:
    bounds: dict
    rows: list
    objective: dict
    objective_unit: Fraction
    constant: Fraction
    sense: str
    empty_integer_domain: bool
    inferred_bounds: int

    def summary(self):
        return {"converter_version": CONVERTER_VERSION, "variables": len(self.bounds),
                "constraints": len(self.rows), "inferred_finite_bounds": self.inferred_bounds,
                "objective_unit": {"numerator": self.objective_unit.numerator,
                                   "denominator": self.objective_unit.denominator},
                "objective_constant": float(self.constant),
                "empty_integer_domain": self.empty_integer_domain,
                "max_activity": MAX_ACTIVITY, "max_decimal_scale": MAX_DECIMAL_SCALE,
                "number_interpretation": "exact rational canonical JSON decimal representation",
                "coefficient_rounding": False, "arbitrary_domain_truncation": False}


def integerize(model: LinearModel) -> IntegerPlan:
    if not model.variables:
        raise SourceCPSatNotApplicable("empty_model", "CP-SAT requires at least one variable")
    if any(v["type"] == "continuous" for v in model.variables.values()):
        raise SourceCPSatNotApplicable("continuous_variables", "continuous variables are not supported by this exact CP-SAT conversion")
    bounds = {name: [None if var["lb"] is None else _ceil(_fraction(var["lb"])),
                     None if var["ub"] is None else math.floor(_fraction(var["ub"]))]
              for name, var in model.variables.items()}
    rows = []
    empty = any(lb is not None and ub is not None and lb > ub for lb, ub in bounds.values())
    for row in model.constraints:
        coefficients, unit = _coefficients(row["coefficients"])
        rhs = _fraction(row["rhs"]) / unit
        if row["sense"] == "==" and rhs.denominator != 1:
            empty = True
            integer_rhs = 0
        else:
            integer_rhs = math.floor(rhs) if row["sense"] == "<=" else _ceil(rhs)
        rows.append({"name": row["name"], "coefficients": coefficients,
                     "sense": row["sense"], "rhs": integer_rhs})
    # Bound implications from linear rows preserve every feasible integer point.
    # The pass cap only controls applicability: it never truncates the model.
    inferred = 0
    need_infer = any(lb is None or ub is None for lb, ub in bounds.values())
    for _ in range(32 if need_infer else 0):
        changed = False
        for row in rows:
            orientations = (1, -1) if row["sense"] == "==" else ((1,) if row["sense"] == "<=" else (-1,))
            for sign in orientations:
                coefficients = {name: sign * value for name, value in row["coefficients"].items()}
                rhs = sign * row["rhs"]
                minimum, unknown, own = 0, 0, {}
                for name, value in coefficients.items():
                    endpoint = bounds[name][0 if value > 0 else 1]
                    own[name] = None if endpoint is None else value * endpoint
                    if endpoint is None:
                        unknown += 1
                    else:
                        minimum += value * endpoint
                for name, coefficient in coefficients.items():
                    if unknown - int(own[name] is None):
                        continue
                    other_min = minimum - (own[name] or 0)
                    candidate = Fraction(rhs - other_min, coefficient)
                    index = 1 if coefficient > 0 else 0
                    candidate = math.floor(candidate) if index == 1 else _ceil(candidate)
                    old = bounds[name][index]
                    if old is None or (index == 1 and candidate < old) or (index == 0 and candidate > old):
                        bounds[name][index] = candidate
                        inferred += 1
                        changed = True
        if any(lb is not None and ub is not None and lb > ub for lb, ub in bounds.values()):
            empty = True
            break
        if all(lb is not None and ub is not None for lb, ub in bounds.values()):
            break
        if not changed:
            break
    if any(lb is None or ub is None for lb, ub in bounds.values()):
        raise SourceCPSatNotApplicable("unproved_finite_domain", "some integer variables have no explicit or linearly implied finite bounds")
    for name, (lb, ub) in bounds.items():
        if max(abs(lb), abs(ub)) > MAX_ACTIVITY:
            raise SourceCPSatNotApplicable("domain_overflow", f"integer domain exceeds safe int64 margin: {name}")
    if sum(max(abs(lb), abs(ub)) for lb, ub in bounds.values()) > MAX_ACTIVITY:
        raise SourceCPSatNotApplicable("domain_sum_overflow", "sum of integer domains exceeds safe int64 margin")
    objective, unit = _coefficients(model.objective)
    for where, coefficients, rhs in ([('objective', objective, 0)] +
                                     [(row["name"], row["coefficients"], row["rhs"]) for row in rows]):
        if any(abs(value) > MAX_ACTIVITY for value in coefficients.values()):
            raise SourceCPSatNotApplicable("coefficient_overflow", f"integer coefficient exceeds safe int64 margin: {where}")
        activity = sum(max(abs(value * bounds[name][0]), abs(value * bounds[name][1]))
                       for name, value in coefficients.items())
        if activity > MAX_ACTIVITY or abs(rhs) > MAX_ACTIVITY:
            raise SourceCPSatNotApplicable("activity_overflow", f"exact integer activity exceeds safe int64 margin: {where}")
    return IntegerPlan(bounds, rows, objective, unit, _fraction(model.constant), model.sense, empty, inferred)


def _model(value):
    if isinstance(value, LinearModel):
        return value
    if isinstance(value, PreparedTask):
        return value.model
    from ..datasets.source_tasks import runtime
    _, destination, digest = runtime._reload(value)
    return load_prepared_task(destination, expected_manifest_sha256=digest).model


def preflight(task_or_inst):
    try:
        plan = integerize(_model(task_or_inst))
    except SourceCPSatNotApplicable as exc:
        return {"applicable": False, "reason_code": exc.reason_code, "reason": str(exc),
                "converter_version": CONVERTER_VERSION}
    return {"applicable": True, "reason_code": None, "reason": None, **plan.summary()}


def build_cp(inst) -> BuiltCP:
    from ortools.sat.python import cp_model
    original = _model(inst)
    plan = integerize(original)
    model = cp_model.CpModel()
    variables = {name: model.NewIntVar(lb if lb <= ub else 0, ub if lb <= ub else 0, name)
                 for name, (lb, ub) in plan.bounds.items()}
    if plan.empty_integer_domain:
        model.AddBoolOr([])
    for row in plan.rows:
        expression = sum(value * variables[name] for name, value in row["coefficients"].items())
        if row["sense"] == "<=":
            constraint = model.Add(expression <= row["rhs"])
        elif row["sense"] == ">=":
            constraint = model.Add(expression >= row["rhs"])
        else:
            constraint = model.Add(expression == row["rhs"])
        constraint.WithName(row["name"])
    objective = sum(value * variables[name] for name, value in plan.objective.items())
    (model.Minimize if plan.sense == "min" else model.Maximize)(objective)
    proto = model.Proto()
    floating_objective = (proto.has_floating_point_objective() if hasattr(proto, "has_floating_point_objective")
                          else proto.HasField("floating_point_objective"))
    if floating_objective:
        raise SourceCPSatNotApplicable("floating_objective", "exact integer objective unexpectedly became a floating objective")
    invalid = model.Validate()
    if invalid:
        raise SourceCPSatNotApplicable("cp_model_validation", invalid)
    return BuiltCP(model=model, extract=lambda solver: {"values": {name: int(solver.Value(var)) for name, var in variables.items()}},
                   sense=getattr(inst, "sense", None), objective_scale=float(plan.objective_unit),
                   n_vars=len(variables), n_constraints=len(plan.rows),
                   meta={**plan.summary(), "original_objective": dict(original.objective),
                         "integer_objective": dict(plan.objective),
                         "original_constant": original.constant})


class SourceCPSatFormulation(Formulation):
    name = FORMULATION
    template = "source_task_mip"
    paradigm = "cp"

    def build_cp(self, inst):
        return build_cp(inst)


def solve_source_cp_sat(inst, time_limit, seed=0, threads=1) -> Observation:
    """Build + solve under one clock; independent source checks occur after it.

    Use this entrypoint rather than the legacy generic CP runner: fractional
    objective units and original constants are explicitly recovered here.
    """
    from ortools.sat.python import cp_model
    import ortools
    if not isinstance(time_limit, (int, float)) or not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be positive and finite")
    if threads != 1:
        raise ValueError("source CP-SAT comparison currently requires exactly one worker")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31:
        raise ValueError("seed must be an integer in [0, 2^31)")
    t0 = time.perf_counter()
    events = [TraceEvent(E.RUN_STARTED, 0.0, {"solver": "CPSAT", "converter_version": CONVERTER_VERSION})]
    built = build_cp(inst)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    solver.parameters.log_search_progress = False
    solver.parameters.log_to_stdout = False
    solver.parameters.relative_gap_limit = 1e-4
    setup = time.perf_counter() - t0
    remaining = max(0.0, float(time_limit) - setup)
    if remaining <= 0:
        return _exhausted(inst, t0, events, time_limit)
    solver.parameters.max_time_in_seconds = remaining
    backend_start = time.perf_counter()
    rc = solver.Solve(built.model)
    backend_elapsed = time.perf_counter() - backend_start
    statuses = {cp_model.OPTIMAL: ExitStatus.OPTIMAL, cp_model.FEASIBLE: ExitStatus.FEASIBLE,
                cp_model.INFEASIBLE: ExitStatus.INFEASIBLE, cp_model.UNKNOWN: ExitStatus.TIMEOUT,
                cp_model.MODEL_INVALID: ExitStatus.ERROR}
    status = statuses.get(rc, ExitStatus.UNKNOWN)
    values, z, bound, integer_primal, raw_primal, raw_bound = None, None, None, None, None, None
    unit = built.objective_scale
    constant = built.meta["original_constant"]
    if status in (ExitStatus.OPTIMAL, ExitStatus.FEASIBLE):
        values = built.extract(solver)
        integer_primal = sum(coefficient * values["values"][name]
                             for name, coefficient in built.meta["integer_objective"].items())
        raw_primal = float(solver.ObjectiveValue())
        z = math.fsum([constant] + [coefficient * values["values"][name]
                                  for name, coefficient in built.meta["original_objective"].items()])
        raw_bound = float(solver.BestObjectiveBound())
        bound = raw_bound * unit + constant if math.isfinite(raw_bound) else None
    elapsed = time.perf_counter() - t0
    if status in (ExitStatus.OPTIMAL, ExitStatus.FEASIBLE):
        events.append(TraceEvent(E.INCUMBENT_FOUND, elapsed, {"objective": z, "observed_at_termination": True}))
        if bound is not None:
            events.append(TraceEvent(E.BOUND_UPDATE, elapsed, {"bound": bound}))
    events.append(TraceEvent(E.RUN_TERMINATED, elapsed, {"status": status.value, "raw_status": int(rc)}))
    error = ErrorType.TIMEOUT if status is ExitStatus.TIMEOUT else ErrorType.RUNTIME if status is ExitStatus.ERROR else ErrorType.NONE
    obs = _finish(inst, values, status, z, bound, elapsed, events, err=error)
    # CP-SAT's OPTIMAL may mean the configured nonzero relative gap was met.
    # Preserve the actual reported bound and gap instead of forcing zero.
    obs.g = _rel_gap(z, bound, inst.sense.sign)
    obs.solution.gap = obs.g
    obs.raw["execution_budget"] = _budget_record(time_limit, setup, remaining, backend_elapsed)
    obs.raw["execution_budget"]["extract_and_recover_s"] = max(0.0, elapsed - setup - backend_elapsed)
    obs.raw["source_cp_sat"] = {**{k: v for k, v in built.meta.items() if k not in ("original_objective", "original_constant", "integer_objective")},
                                "ortools_version": ortools.__version__, "raw_status": int(rc),
                                "response_stats": solver.ResponseStats(), "threads": 1, "seed": seed,
                                "relative_gap_limit": 1e-4,
                                "scaled_integer_primal": integer_primal,
                                "raw_solver_objective": raw_primal, "raw_solver_best_bound": raw_bound,
                                "solver_optimality_scope": "solver-reported with relative gap tolerance 1e-4; not an independent proof",
                                "objective_scope": "original source model units; primal recomputed from original coefficients"}
    return obs
