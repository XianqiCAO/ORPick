"""Exact finite-domain integer CP-SAT bridge for complete Frontier symbolic IR.

The reviewed source CP-SAT encoder owns coefficient integerization, logical
bound inference and int64 guards.  This adapter adds the symbolic IR contract,
including row constants, without converting decimal arithmetic through floats.
Source decoding/checking and the external process-tree resource guard remain
separate gates.  No reference solution or source solver parameter is consumed.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from collections.abc import Mapping

from ..common import LinearModel
from ....runners.source_cp_sat import (
    CONVERTER_VERSION, MAX_ACTIVITY, IntegerPlan, SourceCPSatNotApplicable, _ceil,
    _coefficients, _fraction, integerize,
)
from .scip_backend import IR_SCHEMA, SCIPImportError, SCIPNotApplicable, validate_ir


BACKEND_VERSION = "frontier-cpsat-exact-v1"
SUPPORTED_CAPABILITIES = frozenset({"linear"})


class CPSATImportError(ValueError):
    """Malformed input or rejected execution settings."""
    __frontier_fatal__ = True


class CPSATNotApplicable(CPSATImportError):
    def __init__(self, reason_code, message):
        self.reason_code = reason_code
        super().__init__(message)


def _canonical(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise CPSATImportError(f"IR must have a finite canonical JSON representation: {exc}") from exc


def _rational(value):
    return {"numerator": value.numerator, "denominator": value.denominator}


def _validated_linear_ir(ir):
    try:
        normalized = validate_ir(ir)
    except SCIPNotApplicable as exc:
        raise CPSATNotApplicable(exc.reason_code, str(exc)) from exc
    except SCIPImportError as exc:
        raise CPSATImportError(str(exc)) from exc
    unsupported = set(normalized["required_capabilities"]) - SUPPORTED_CAPABILITIES
    if unsupported:
        raise CPSATNotApplicable("unsupported_capability", f"exact CP-SAT bridge supports complete linear IR only: {sorted(unsupported)}")
    if normalized["general_constraints"]:
        raise CPSATNotApplicable("unsupported_general_constraint", "general constraints require their own faithful CP-SAT importer")
    if any(record["type"] == "continuous" for record in normalized["variables"].values()):
        raise CPSATNotApplicable("continuous_variables", "every original variable must be integer or binary")
    return normalized


def _linear_bridge(ir):
    """Keep canonical IDs and exact decimals; return an equivalent LinearModel.

    LinearModel's public mutators coerce numbers to floats.  The validated
    original records are installed directly instead.  A row is normalized in
    rational arithmetic, then integer LHS activity allows exact floor/ceil of
    its RHS.  An impossible fractional equality is retained as an empty-domain
    flag, as in the reviewed encoder.
    """
    normalized = _validated_linear_ir(ir)
    objective = ir["objective"]
    model = LinearModel(sense=objective["sense"])
    model.variables = {record["name"]: {key: record[key] for key in ("name", "type", "lb", "ub")}
                       for record in ir["variables"]}
    model.objective = dict(objective["expression"].get("linear", {}))
    model.constant = objective["expression"].get("constant", 0)
    impossible_equality = False
    try:
        for record in ir["constraints"]:
            expression = record["expression"]
            coefficients, unit = _coefficients(expression.get("linear", {}))
            rhs = (_fraction(record["rhs"]) - _fraction(expression.get("constant", 0))) / unit
            if record["sense"] == "==" and rhs.denominator != 1:
                impossible_equality = True
                integer_rhs = 0
            else:
                integer_rhs = math.floor(rhs) if record["sense"] == "<=" else _ceil(rhs)
            # Check before the legacy encoder calls math.isfinite(int): a
            # finite decimal RHS divided by a tiny exact unit can exceed even
            # Python's int-to-double range.  Its final activity guard would
            # reject the same row, so retain that typed outcome here.
            if abs(integer_rhs) > MAX_ACTIVITY:
                raise CPSATNotApplicable("activity_overflow", f"exact integer RHS exceeds safe int64 margin: {record['name']}")
            model.constraints.append({"name": record["name"], "coefficients": coefficients,
                                      "sense": record["sense"], "rhs": integer_rhs})
        plan = integerize(model)
    except SourceCPSatNotApplicable as exc:
        raise CPSATNotApplicable(exc.reason_code, str(exc)) from exc
    plan.empty_integer_domain = plan.empty_integer_domain or impossible_equality
    return model, plan, normalized


def preflight(ir):
    """Structural applicability only; no native solver is created or run."""
    try:
        _, plan, _ = _linear_bridge(ir)
    except CPSATNotApplicable as exc:
        return {"applicable": False, "reason_code": exc.reason_code, "reason": str(exc),
                "backend_version": BACKEND_VERSION, "converter_version": CONVERTER_VERSION}
    return {"applicable": True, "reason_code": None, "reason": None,
            "backend_version": BACKEND_VERSION, **plan.summary()}


@dataclass
class BuiltCPSAT:
    model: object
    variables: dict
    plan: IntegerPlan
    original_objective: dict
    metadata: dict


def build_model(ir, *, model_factory=None):
    """Construct and native-Validate only; never calls Solve/optimize."""
    _, plan, normalized = _linear_bridge(ir)
    if model_factory is None:
        from ortools.sat.python import cp_model
        model_factory = cp_model.CpModel
    model = model_factory()
    variables = {name: model.NewIntVar(lb if lb <= ub else 0, ub if lb <= ub else 0, name)
                 for name, (lb, ub) in plan.bounds.items()}
    if plan.empty_integer_domain:
        model.AddBoolOr([])
    for row in plan.rows:
        expression = sum(coefficient * variables[name] for name, coefficient in row["coefficients"].items())
        relation = (expression <= row["rhs"] if row["sense"] == "<=" else
                    expression >= row["rhs"] if row["sense"] == ">=" else expression == row["rhs"])
        model.Add(relation).WithName(row["name"])
    expression = sum(coefficient * variables[name] for name, coefficient in plan.objective.items())
    (model.Minimize if plan.sense == "min" else model.Maximize)(expression)
    proto = model.Proto()
    floating = (proto.has_floating_point_objective() if hasattr(proto, "has_floating_point_objective")
                else proto.HasField("floating_point_objective"))
    if floating:
        raise CPSATNotApplicable("floating_objective", "exact integer objective unexpectedly became a floating objective")
    invalid = model.Validate()
    if invalid:
        raise CPSATNotApplicable("cp_model_validation", invalid)
    metadata = {"backend_version": BACKEND_VERSION, "ir_schema": IR_SCHEMA,
                "ir_sha256": hashlib.sha256(_canonical(ir)).hexdigest(), **plan.summary(),
                "original_variable_count": len(variables), "original_constraint_count": len(plan.rows),
                "source_variable_names": {name: record["source_name"] for name, record in normalized["variables"].items()},
                "source_solver_parameters": normalized["source_parameters"],
                "source_solver_parameters_applied": False,
                "required_capabilities": normalized["required_capabilities"],
                "mandatory_lazy_rows_enforced_statically": sum(row["lazy"] > 0 for row in normalized["constraints"]),
                "row_constant_normalization": "exact rational RHS minus original expression constant before integer comparison",
                "assignment_key_space": "all original canonical variable names; source_name labels preserved separately",
                "objective_constant_exact": _rational(plan.constant),
                "native_model_validated": True, "source_verification_required": True}
    return BuiltCPSAT(model, variables, plan, ir["objective"], metadata)


def _runtime_binding():
    import ortools
    from ortools.sat.python import cp_model, cp_model_helper
    records = {}
    for label, module in (("cp_model", cp_model), ("native_cp_model_helper", cp_model_helper)):
        path = Path(module.__file__).resolve()
        records[label] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return {"python_executable": sys.executable, "python_version": sys.version,
            "ortools_version": ortools.__version__, "modules": records}


def _setting(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CPSATImportError(f"{label} must be a finite number")
    try:
        value = float(value)
    except (ValueError, OverflowError) as exc:
        raise CPSATImportError(f"{label} must be finite") from exc
    if not math.isfinite(value):
        raise CPSATImportError(f"{label} must be finite")
    return value


def _scalar(solver, method):
    raw = None
    try:
        raw = getattr(solver, method)()
        value = _setting(raw, method)
        return {"value": value, "raw": value, "error": None}
    except Exception as exc:
        return {"value": None, "raw": repr(raw) if raw is not None else None,
                "error": f"{type(exc).__name__}: {exc}"}


def _recover_native(value, plan, result, label):
    try:
        recovered = Fraction(str(value)) * plan.objective_unit + plan.constant
        number = float(recovered)
        if not math.isfinite(number):
            raise OverflowError("recovered source value is not finite")
        return number
    except (ValueError, OverflowError) as exc:
        result["errors"].append({"phase": label, "type": type(exc).__name__, "message": str(exc)})
        return None


def _gap(primal, bound):
    # Finite source values of opposite signs can overflow a floating
    # subtraction even though their relative gap is small and finite.
    primal, bound = Fraction(str(primal)), Fraction(str(bound))
    return float(abs(primal - bound) / max(Fraction(1), abs(primal)))


def _observe(phase=None, **metrics):
    """Optional telemetry is distinct from source verification and acceptance."""
    try:
        from ....toolchains import telemetry
    except ImportError:
        return
    if telemetry.enabled():
        telemetry.update(phase=phase, source='CP-SAT callback', **metrics)


def _install_progress_callbacks(solver, built, native_candidate_observer=None,
                                native_bound_observer=None):
    try:
        from ....toolchains import telemetry
    except ImportError:
        telemetry = None
    observe_progress = telemetry is not None and telemetry.enabled()
    if not observe_progress and native_candidate_observer is None and native_bound_observer is None:
        return None, lambda: None
    from ortools.sat.python import cp_model
    errors = []
    previous_bound = getattr(solver, 'best_bound_callback', None)
    interval = max(0., float(telemetry.sampling_interval_s())) if telemetry is not None and hasattr(telemetry, 'sampling_interval_s') else 1.
    last_candidate = float('-inf')
    last_bound_time = float('-inf')
    last_bound = None
    stop_requested = False

    def recovered(raw):
        value = float(Fraction(str(raw)) * built.plan.objective_unit + built.plan.constant)
        if not math.isfinite(value): raise ValueError('nonfinite native progress value')
        return value

    def failed(exc):
        if not errors:
            errors.append(type(exc).__name__)
            try: _observe(telemetry_error=type(exc).__name__)
            except Exception: pass

    def publish_bound(raw, stop):
        nonlocal last_bound, last_bound_time, stop_requested
        if native_bound_observer is None or stop_requested:
            return
        try:
            # The reviewed integerization changes objective coefficients only;
            # restore its exact unit and constant before exposing the bound.
            value = recovered(raw)
            if value == last_bound:
                return
            now = time.monotonic()
            if now - last_bound_time < interval:
                return
            last_bound, last_bound_time = value, now
            native_bound_observer(value)
        except Exception as exc:
            from ....toolchains.tasks import TaskSatisfied
            if isinstance(exc, TaskSatisfied):
                stop_requested = True
                try: stop()
                except Exception as stop_error: failed(stop_error)
            else:
                failed(exc)

    class Progress(cp_model.CpSolverSolutionCallback):
        def on_solution_callback(self):
            nonlocal last_candidate, stop_requested
            try:
                if observe_progress:
                    _observe('searching', reported_objective=recovered(self.ObjectiveValue()),
                        reported_bound=recovered(self.BestObjectiveBound()),
                        raw_scaled_objective=float(self.ObjectiveValue()),
                        raw_scaled_bound=float(self.BestObjectiveBound()),
                        branches=int(self.NumBranches()), conflicts=int(self.NumConflicts()),
                        solver_time_s=float(self.WallTime()), candidate_verified=False,
                        model_scope='input_model', objective_units='input_model')
            except Exception as exc:
                failed(exc)
            if native_bound_observer is not None:
                try: publish_bound(self.BestObjectiveBound(), self.StopSearch)
                except Exception as exc: failed(exc)
            if native_candidate_observer is None or stop_requested:
                return
            try:
                now = time.monotonic()
                if now - last_candidate < interval:
                    return
                last_candidate = now
                # Integerization scales coefficients, not original variable
                # values; the model preserves canonical variable names.
                assignments = {}
                for name, variable in built.variables.items():
                    value = self.Value(variable)
                    if type(value) is not int:
                        raise CPSATImportError(f'native callback assignment must be an exact integer: {name}')
                    assignments[name] = value
                native_candidate_observer(assignments)
            except Exception as exc:
                from ....toolchains.tasks import TaskSatisfied
                if isinstance(exc, TaskSatisfied):
                    stop_requested = True
                    try: self.StopSearch()
                    except Exception as stop_error: failed(stop_error)
                else:
                    failed(exc)

    def bound_callback(value):
        try:
            if observe_progress:
                _observe('searching', reported_bound=recovered(value),
                    raw_scaled_bound=float(value), model_scope='input_model',
                    objective_units='input_model', candidate_verified=False)
        except Exception as exc:
            failed(exc)
        # CP-SAT calls this on global-bound changes even when it finds no new
        # feasible solution. It must stay independent of the solution callback.
        if native_bound_observer is not None:
            try: publish_bound(value, solver.StopSearch)
            except Exception as exc: failed(exc)
        # Preserve a caller's existing observer, if any, without modifying
        # whether it requests search termination.
        if previous_bound is not None:
            try:
                previous_bound(value)
            except Exception as exc:
                failed(exc)

    solver.best_bound_callback = bound_callback
    def cleanup():
        solver.best_bound_callback = previous_bound
    return Progress(), cleanup


def _import_initial_solution(built, initial_solution):
    """Add a complete original-variable hint; acceptance does not mean adoption."""
    receipt = {'status': 'rejected', 'mode': 'hint', 'hint_only': True,
               'native_adoption_confirmed': False, 'fallback': 'cold_start'}
    try:
        if not isinstance(initial_solution, Mapping) or set(initial_solution) != set(built.variables):
            raise CPSATImportError('initial solution must contain every original canonical variable exactly once')
        values = {}
        for name in built.variables:
            raw = initial_solution[name]
            if isinstance(raw, bool):
                raise CPSATImportError(f'initial solution value cannot be boolean: {name}')
            value = _fraction(raw)
            if value.denominator != 1:
                raise CPSATImportError(f'initial solution has a noninteger discrete variable: {name}')
            value = int(value)
            lower, upper = built.plan.bounds[name]
            if not lower <= value <= upper:
                raise CPSATImportError(f'initial solution value outside original variable bounds: {name}')
            values[name] = value
        add_hint = getattr(built.model, 'AddHint', None) or getattr(built.model, 'add_hint', None)
        if add_hint is None:
            receipt.update(status='unavailable', reason='native AddHint API unavailable')
            return receipt
        for name, value in values.items():
            add_hint(built.variables[name], value)
        invalid = built.model.Validate()
        if invalid:
            raise CPSATImportError(f'native model rejected the initial solution hint: {invalid}')
        receipt.update(status='accepted', fallback=None, variable_count=len(values))
    except Exception as exc:
        # Our freshly built model has no hints before this optional import.
        # Remove any partial hint before falling back to the original model.
        clear = getattr(built.model, 'ClearHints', None) or getattr(built.model, 'clear_hints', None)
        if clear is not None:
            clear()
        receipt['reason'] = f'{type(exc).__name__}: {exc}'
    return receipt


def solve(ir, *, time_limit_s, memory_limit_mb, threads=1, seed=0, relative_gap=1e-4,
          model_factory=None, solver_factory=None, clock=time.perf_counter,stop_after_first_solution=False,
          initial_solution=None, native_candidate_observer=None, native_bound_observer=None):
    """Fresh validation/build/configuration/solve/full extraction under one clock.

    CP-SAT's OPTIMAL status may mean the requested relative gap was met.  Raw
    scaled bound/objective are retained, and recovered source fields retain the
    objective constant.  Source feasibility and independent optimality are not
    certified by this numerical bridge.
    """
    from ....core.diagnostics import emit
    started = clock()
    _observe('building')
    emit('cp_sat_build_start')
    budget, memory, gap = (_setting(value, label) for value, label in
                           ((time_limit_s, "time limit"), (memory_limit_mb, "memory limit"),
                            (relative_gap, "relative gap")))
    if budget <= 0 or memory < 1 or not 0 <= gap < 1:
        raise CPSATImportError("time must be positive, memory at least 1 MB, and gap in [0,1)")
    if type(threads) is not int or not 1 <= threads <= 8:
        raise CPSATImportError("CPU8 comparison requires between one and eight workers")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise CPSATImportError("seed must be a nonnegative signed-int32")
    built = build_model(ir, model_factory=model_factory)
    built_at = clock()
    from ortools.sat.python import cp_model
    emit('cp_sat_build_end',elapsed_s=built_at-started)
    solver = (solver_factory or cp_model.CpSolver)()
    requests = {"num_search_workers": threads, "random_seed": seed,
                "relative_gap_limit": gap, "max_memory_in_mb": math.floor(memory),
                "log_search_progress": False, "log_to_stdout": False}
    if stop_after_first_solution:requests['stop_after_first_solution']=True
    for key, value in requests.items():
        setattr(solver.parameters, key, value)
    effective = {key: getattr(solver.parameters, key) for key in requests}
    if effective != requests:
        raise CPSATImportError("native CP-SAT parameter readback differs from requested values")
    result = {**built.metadata, "runtime_binding": _runtime_binding(), "sense": built.plan.sense,
              "raw_status": None, "raw_status_name": None, "solver_reported_optimal": False,
              "independent_optimality_verified": False, "solver_solution_present": False,
              "candidate_available": False, "assignments": None, "partial_assignments": None,
              "original_objective": None, "original_objective_exact": None,
              "reported_objective": None, "reported_bound": None, "reported_gap": None,
              "reported_bound_scope": "native solver-reported bound only; raw UNKNOWN responses may contain a default value and are not independent proof",
              "recovered_source_gap": None, "raw_scaled_objective": None, "raw_scaled_bound": None,
              "node_count": None, "node_count_scope": "CP-SAT does not expose a comparable processed-node count",
              "reported_gap_scope": "computed abs(raw_scaled_objective-raw_scaled_bound)/max(1,abs(raw_scaled_objective)); CP-SAT has no direct gap query",
              "native_queries": {}, "errors": [],
              "actual_effective_parameters": effective,
              "budget": {"nominal_time_s": budget, "solver_time_remaining_s": None,
                         "memory_mb": memory, "requested_threads": threads, "requested_seed": seed,
                         "requested_relative_gap": gap, "parameter_requests": requests,
                         "effective_parameters": effective, "external_process_tree_guard_required": True,
                         "native_memory_limit_is_not_an_external_memory_measurement": True},
              "timing": {"build_s": built_at - started}}
    if initial_solution is not None:
        result['initial_solution'] = _import_initial_solution(built, initial_solution)
    remaining = max(0.0, budget - (clock() - started))
    requests["max_time_in_seconds"] = remaining
    solver.parameters.max_time_in_seconds = remaining
    effective["max_time_in_seconds"] = solver.parameters.max_time_in_seconds
    if effective["max_time_in_seconds"] != remaining:
        raise CPSATImportError("native CP-SAT time-limit readback differs")
    before_solve = clock()
    result["budget"]["solver_time_remaining_s"] = remaining
    result["timing"]["configure_s"] = before_solve - built_at
    if remaining <= 0 or before_solve - started >= budget:
        result["raw_status_name"] = "build_time_limit"
        result["termination"] = "budget_exhausted_before_solve"
    else:
        try:
            emit('cp_sat_solve_start',time_limit_s=remaining)
            _observe('searching', model_scope='input_model', objective_units='input_model')
            progress_callback, cleanup_callback = _install_progress_callbacks(solver, built,
                native_candidate_observer, native_bound_observer)
            try:
                status = solver.Solve(built.model, progress_callback) if progress_callback is not None else solver.Solve(built.model)
            finally:
                cleanup_callback()
            emit('cp_sat_solve_end',status=int(status))
            _observe('extracting', native_status=int(status))
            result["raw_status"] = int(status)
            result["raw_status_name"] = {cp_model.OPTIMAL: "OPTIMAL", cp_model.FEASIBLE: "FEASIBLE",
                                         cp_model.INFEASIBLE: "INFEASIBLE", cp_model.UNKNOWN: "UNKNOWN",
                                         cp_model.MODEL_INVALID: "MODEL_INVALID"}.get(status, "UNRECOGNIZED")
            result["solver_reported_optimal"] = status == cp_model.OPTIMAL
            result["solver_solution_present"] = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
            result["termination"] = "native_return"
        except Exception as exc:
            result["termination"] = "backend_error"
            result["errors"].append({"phase": "solve", "type": type(exc).__name__, "message": str(exc)})
    after_solve = clock()
    if result["termination"] == "native_return":
        for label, method in (("raw_scaled_bound", "BestObjectiveBound"), ("solver_wall_time_s", "WallTime"),
                              ("branches", "NumBranches"), ("conflicts", "NumConflicts")):
            record = _scalar(solver, method)
            result["native_queries"][label] = record
            if label == "raw_scaled_bound":
                result[label] = record["value"]
                if record["value"] is not None and result["raw_status"] in (int(cp_model.OPTIMAL), int(cp_model.FEASIBLE), int(cp_model.UNKNOWN)):
                    result["reported_bound"] = _recover_native(record["value"], built.plan, result, "recover_bound")
        try:
            result["response_stats"] = solver.ResponseStats()
        except Exception as exc:
            result["errors"].append({"phase": "response_stats", "type": type(exc).__name__, "message": str(exc)})
        if result["solver_solution_present"]:
            record = _scalar(solver, "ObjectiveValue")
            result["native_queries"]["raw_scaled_objective"] = record
            result["raw_scaled_objective"] = record["value"]
            if record["value"] is not None:
                result["reported_objective"] = _recover_native(record["value"], built.plan, result, "recover_objective")
            assignments = {}
            try:
                for name, variable in built.variables.items():
                    value = solver.Value(variable)
                    if type(value) is not int:
                        raise CPSATImportError(f"native assignment must be an exact integer: {name}")
                    assignments[name] = value
                expression = built.original_objective["expression"]
                objective = _fraction(expression.get("constant", 0)) + sum(
                    (_fraction(coefficient) * assignments[name] for name, coefficient in expression.get("linear", {}).items()), Fraction(0))
                result.update(assignments=assignments, candidate_available=True,
                              original_objective=float(objective), original_objective_exact=_rational(objective),
                              scaled_integer_primal=sum(coefficient * assignments[name] for name, coefficient in built.plan.objective.items()))
            except Exception as exc:
                result["partial_assignments"] = assignments
                result["errors"].append({"phase": "extract_assignments", "type": type(exc).__name__, "message": str(exc)})
            primal, bound = result["raw_scaled_objective"], result["raw_scaled_bound"]
            if primal is not None and bound is not None:
                result["reported_gap"] = _gap(primal, bound)
            primal, bound = result["original_objective"], result["reported_bound"]
            if primal is not None and bound is not None:
                result["recovered_source_gap"] = _gap(primal, bound)
    finished = clock()
    result["timing"].update(solve_s=after_solve - before_solve, extract_s=finished - after_solve)
    result["observation_t_s"] = finished - started
    result["timing_scope"] = "fresh recursive IR validation + exact integerization + build + configure + solve + full original-variable extraction; source verification separate"
    result["nominal_overrun_s"] = max(0.0, result["observation_t_s"] - budget)
    _observe('native_returned', native_status=result['raw_status_name'],
             reported_objective=result['reported_objective'], reported_bound=result['reported_bound'],
             reported_gap=result['recovered_source_gap'], candidate_verified=False,
             model_scope='input_model', objective_units='input_model')
    return result
