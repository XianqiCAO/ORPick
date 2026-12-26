"""Complete linear Frontier IR through the existing OR-Tools CBC baseline.

The production solve entry requires the CPU native-budget-v5 deadline bridge.
This module neither executes source programs nor certifies source semantics.
Source decoding/checking and the outer process-tree RSS guard remain separate.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from .scip_backend import IR_SCHEMA, SCIPImportError, SCIPNotApplicable, evaluate_expression, validate_ir


BACKEND_VERSION = "frontier-ortools-cbc-linear-v1"
SUPPORTED_CAPABILITIES = frozenset({"linear"})
# A conservative finite range below the CBC/Clp infinity conventions.  The
# public MPSolver.infinity() is IEEE infinity, not a usable finite-range check.
NATIVE_FINITE_LIMIT = 1e20
NATIVE_SMALL_MATRIX_VALUE = 1e-20


class CBCImportError(ValueError):
    """Malformed input or rejected execution settings."""
    __frontier_fatal__ = True


class CBCNotApplicable(CBCImportError):
    def __init__(self, reason_code, message):
        self.reason_code = reason_code
        super().__init__(message)


def _canonical(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise CBCImportError(f"IR must have a finite canonical JSON representation: {exc}") from exc


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CBCImportError(f"{label} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise CBCImportError(f"{label} must be finite") from exc
    if not math.isfinite(result):
        raise CBCImportError(f"{label} must be finite")
    return result


def _range(value, label):
    if value is not None and abs(value) >= NATIVE_FINITE_LIMIT:
        raise CBCNotApplicable("native_number_range", f"{label} reaches the explicit CBC finite-range guard")


def _linear_ir(ir):
    try:
        normalized = validate_ir(ir)
    except SCIPNotApplicable as exc:
        raise CBCNotApplicable(exc.reason_code, str(exc)) from exc
    except SCIPImportError as exc:
        raise CBCImportError(str(exc)) from exc
    unsupported = set(normalized["required_capabilities"]) - SUPPORTED_CAPABILITIES
    if unsupported:
        raise CBCNotApplicable("unsupported_capability", f"CBC bridge supports complete linear IR only: {sorted(unsupported)}")
    if normalized["general_constraints"]:
        raise CBCNotApplicable("unsupported_general_constraint", "general constraints require a dedicated faithful importer")
    for name, variable in normalized["variables"].items():
        _range(variable["lb"], f"{name} lower bound")
        _range(variable["ub"], f"{name} upper bound")
    expressions = [("objective", normalized["objective"]["expression"])]
    expressions.extend((row["name"], row["expression"]) for row in normalized["constraints"])
    for label, expression in expressions:
        _range(expression["constant"], f"{label} constant")
        for coefficient in expression["linear"].values():
            _range(coefficient, f"{label} coefficient")
    # ClpModel::getSmallElementValue defaults to 1e-20; elements below that
    # value can be dropped.  Refuse the boundary too rather than infer the
    # effective Clp setting from a wrapper with no native readback.
    for row in normalized["constraints"]:
        if any(0 < abs(coefficient) <= NATIVE_SMALL_MATRIX_VALUE
               for coefficient in row["expression"]["linear"].values()):
            raise CBCNotApplicable("small_matrix_coefficient", f"{row['name']}: nonzero coefficient reaches Clp's default drop threshold")
    return normalized


def _shift_rhs(rhs, constant, label):
    # Subtracting a very small constant from a large RHS can otherwise silently
    # erase the constant.  Require the exact difference of the supplied binary
    # floats to be representable by the native double interface.
    exact = Fraction.from_float(rhs) - Fraction.from_float(constant)
    try:
        result = float(exact)
    except OverflowError as exc:
        raise CBCNotApplicable("row_shift_overflow", f"{label}: row constant normalization overflow") from exc
    if not math.isfinite(result) or Fraction.from_float(result) != exact:
        raise CBCNotApplicable("inexact_row_shift", f"{label}: RHS minus row constant is not exactly representable")
    _range(result, f"{label} shifted RHS")
    return result


@dataclass
class BuiltCBC:
    solver: Any
    variables: dict
    original_objective: dict
    metadata: dict


def build_model(ir, *, model_factory=None):
    """Validate and construct every linear row/domain without calling Solve."""
    normalized = _linear_ir(ir)
    digest = hashlib.sha256(_canonical(ir)).hexdigest()
    shifted = [_shift_rhs(row["rhs"], row["expression"]["constant"], row["name"])
               for row in normalized["constraints"]]
    if model_factory is None:
        from ortools.linear_solver import pywraplp
        if not pywraplp.Solver.SupportsProblemType(pywraplp.Solver.CBC_MIXED_INTEGER_PROGRAMMING):
            raise CBCNotApplicable("cbc_unavailable", "this OR-Tools runtime has no CBC support")
        model_factory = lambda name: pywraplp.Solver(name, pywraplp.Solver.CBC_MIXED_INTEGER_PROGRAMMING)
    solver = model_factory(normalized["name"])
    if solver is None:
        raise CBCNotApplicable("cbc_unavailable", "CBC model factory returned no solver")
    variables, infinity = {}, solver.infinity()
    for name, record in normalized["variables"].items():
        lb = -infinity if record["lb"] is None else record["lb"]
        ub = infinity if record["ub"] is None else record["ub"]
        # IntVar preserves the explicit binary bounds, including fractional
        # bounds making a binary domain empty.  BoolVar would clamp them.
        constructor = solver.NumVar if record["type"] == "continuous" else solver.IntVar
        variables[name] = constructor(lb, ub, name)
    for row, rhs in zip(normalized["constraints"], shifted):
        lb = rhs if row["sense"] in (">=", "==") else -infinity
        ub = rhs if row["sense"] in ("<=", "==") else infinity
        constraint = solver.RowConstraint(lb, ub, row["name"])
        for name, coefficient in row["expression"]["linear"].items():
            constraint.SetCoefficient(variables[name], coefficient)
    objective = solver.Objective()
    expression = normalized["objective"]["expression"]
    objective.SetOffset(expression["constant"])
    for name, coefficient in expression["linear"].items():
        objective.SetCoefficient(variables[name], coefficient)
    (objective.SetMinimization if normalized["objective"]["sense"] == "min" else objective.SetMaximization)()
    if solver.NumVariables() != len(variables) or solver.NumConstraints() != len(normalized["constraints"]):
        raise CBCImportError("native model dimension readback differs from complete IR")
    metadata = {"backend_version": BACKEND_VERSION, "ir_schema": IR_SCHEMA, "ir_sha256": digest,
                "sense": normalized["objective"]["sense"], "original_variable_count": len(variables),
                "original_constraint_count": len(normalized["constraints"]),
                "source_variable_names": {name: record["source_name"] for name, record in normalized["variables"].items()},
                "source_solver_parameters": normalized["source_parameters"], "source_solver_parameters_applied": False,
                "required_capabilities": normalized["required_capabilities"],
                "mandatory_lazy_rows_enforced_statically": sum(row["lazy"] > 0 for row in normalized["constraints"]),
                "assignment_key_space": "all original canonical variable names; source labels retained separately",
                "native_finite_range_guard": NATIVE_FINITE_LIMIT,
                "native_small_matrix_value_guard": NATIVE_SMALL_MATRIX_VALUE,
                "row_constant_normalization": "exact representable binary-double RHS minus expression constant",
                "source_verification_required": True}
    return BuiltCBC(solver, variables, expression, metadata)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def runtime_binding():
    """Bind OR-Tools files and actual Linux loaded DSOs; no optimization."""
    import ortools
    from ortools.linear_solver import pywraplp, _pywraplp
    modules = {}
    for name, module in (("pywraplp", pywraplp), ("native_pywraplp", _pywraplp)):
        path = Path(module.__file__).resolve(strict=True)
        modules[name] = {"path": str(path), "sha256": _sha(path)}
    loaded = {}
    maps = Path("/proc/self/maps")
    if maps.is_file():
        for line in maps.read_text().splitlines():
            parts = line.split(maxsplit=5)
            if len(parts) != 6 or not parts[5].startswith("/"):
                continue
            path = Path(parts[5])
            if path.is_file() and (".so" in path.name or path.suffix == ".dylib"):
                loaded[str(path.resolve())] = None
        loaded = {path: {"sha256": _sha(path), "bytes": Path(path).stat().st_size} for path in sorted(loaded)}
    bridge = os.environ.get("ORPICK_NATIVE_BRIDGE")
    return {"schema": "frontier-cbc-runtime-binding-v1", "python_executable": sys.executable,
            "python_version": sys.version, "ortools_version": ortools.__version__, "modules": modules,
            "loaded_dso_capture": "proc_self_maps" if maps.is_file() else "unavailable_on_this_platform",
            "loaded_dsos": loaded,
            "native_bridge": {"path": bridge, "sha256": _sha(bridge)} if bridge else None,
            "cpu8_runtime_manifest_binding_required": True}


def _deadline_bridge():
    if os.environ.get("ORPICK_NATIVE_BUDGET") != "1":
        raise CBCImportError("CBC solve requires the cpu8-native-budget-v5 Python runtime")
    if os.environ.get("ORPICK_CBC_TIME_MODE") != "elapsed":
        raise CBCImportError("CBC solve requires the frozen elapsed-time runtime hook")
    library = ctypes.CDLL(None)
    try:
        version = library.orpick_native_budget_version
        setter = library.orpick_set_deadline
    except AttributeError as exc:
        raise CBCImportError("CBC native deadline bridge symbols are missing") from exc
    version.argtypes, version.restype = [], ctypes.c_int
    if version() != 5:
        raise CBCImportError("CBC solve requires native deadline bridge version 5")
    setter.argtypes, setter.restype = [ctypes.c_double], None
    return setter, {"required_version": 5, "observed_version": 5,
                    "absolute_clock": "CLOCK_MONOTONIC via time.perf_counter",
                    "time_mode_env_request": "elapsed", "native_time_mode_readback": None,
                    "time_mode_evidence": "frozen CPU runtime environment hook; not a CBC native readback"}


def _query(call):
    raw = None
    try:
        raw = call()
        value = _number(raw, "native scalar")
        return {"value": value, "raw": raw, "error": None}
    except Exception as exc:
        return {"value": None, "raw": repr(raw) if raw is not None else None,
                "error": f"{type(exc).__name__}: {exc}"}


def _nodes(solver):
    raw = None
    try:
        raw = solver.nodes()
        if type(raw) is not int or raw < 0:
            raise CBCImportError("native node counter is not a nonnegative integer")
        return raw, {"source": "MPSolver.nodes", "raw": raw, "available": True, "error": None}
    except Exception as exc:
        return None, {"source": "MPSolver.nodes", "raw": raw if type(raw) in (int, str, type(None)) else repr(raw),
                      "available": False, "error": f"{type(exc).__name__}: {exc}"}


def solve(ir, *, time_limit_s, memory_limit_mb, threads=1, seed=0, relative_gap=1e-4,
          model_factory=None, parameters_factory=None, deadline_bridge_factory=None,
          runtime_binding_factory=None, clock=time.perf_counter):
    """Build/configure/solve/extract under one clock and the v5 native deadline.

    Factories support pure mocked numerical tests.  In production, unsupported
    seed and unavailable native parameter readbacks remain explicitly null.
    Requested memory is enforced by the caller's process-tree guard, not CBC.
    """
    from ....core.diagnostics import emit
    from ....toolchains import telemetry
    started = clock()
    telemetry.update('building',source='CBC')
    emit('cbc_build_start')
    budget, memory, gap = (_number(value, label) for value, label in
                           ((time_limit_s, "time limit"), (memory_limit_mb, "memory limit"),
                            (relative_gap, "relative gap")))
    if not 0 < budget < (2**63 - 1) / 1000 or memory < 1 or not 0 <= gap < 1:
        raise CBCImportError("time must fit positive int64 milliseconds, memory at least 1 MB, and gap in [0,1)")
    if type(threads) is not int or not 1 <= threads < 2**31:
        raise CBCImportError("threads must be a positive signed-int32")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise CBCImportError("seed must be a nonnegative signed-int32")
    setter, bridge_receipt = (deadline_bridge_factory or _deadline_bridge)()
    deadline = started + budget
    setter(deadline)
    try:
        built = build_model(ir, model_factory=model_factory)
        built_at, solver = clock(), built.solver
        from ortools.linear_solver import pywraplp
        parameters = (parameters_factory or pywraplp.MPSolverParameters)()
        parameters.SetDoubleParam(pywraplp.MPSolverParameters.RELATIVE_MIP_GAP, gap)
        wrapper_gap = parameters.GetDoubleParam(pywraplp.MPSolverParameters.RELATIVE_MIP_GAP)
        if wrapper_gap != gap:
            raise CBCImportError("MPSolver relative-gap parameter readback differs from request")
        if telemetry.enabled() and hasattr(solver,'EnableOutput'):
            solver.EnableOutput()
        else:
            solver.SuppressOutput()
        thread_accepted = solver.SetNumThreads(threads)
        if thread_accepted is not True:
            raise CBCImportError("MPSolver rejected the CBC thread request")
        binding = (runtime_binding_factory or runtime_binding)()
        version = solver.SolverVersion()
        receipts = {
            "threads": {"requested": threads, "interface_accepted": True, "native_readback": None,
                        "scope": "MPSolver.SetNumThreads accepted; native CBC thread count has no public readback"},
            "seed": {"requested": seed, "applied": False, "native_readback": None,
                     "reason": "CBC MPSolver exposes no supported seed setter; native default retained"},
            "relative_gap": {"requested": gap, "wrapper_readback": wrapper_gap, "native_readback": None,
                             "scope": "MPSolverParameters RELATIVE_MIP_GAP passed to Solve; no CBC native readback"},
            "time_mode": {"requested": "elapsed", "native_readback": None, "bridge_receipt": bridge_receipt},
            "memory_mb": {"requested": memory, "applied_by_cbc": False, "external_process_tree_guard_required": True}}
        result = {**built.metadata, "runtime_binding": binding, "solver_version": version,
                  "raw_status": None, "raw_status_name": None, "status": "unknown",
                  "termination": None, "solver_reported_optimal": False, "independent_optimality_verified": False,
                  "solver_solution_present": False, "candidate_available": False,
                  "assignments": None, "partial_assignments": None,
                  "original_objective": None, "raw_native_objective": None, "reported_objective": None,
                  "raw_native_bound": None, "reported_bound": None, "raw_native_gap": None, "reported_gap": None,
                  "reported_gap_scope": "computed abs(native objective - native bound)/max(1,abs(native objective)); no native gap query",
                  "reported_bound_scope": "native CBC bound retained only for OPTIMAL/FEASIBLE, never independent proof",
                  "node_count": None, "native_queries": {}, "errors": [], "parameter_receipts": receipts,
                  "actual_effective_parameters": {"threads": None, "seed": None, "relative_gap": None,
                                                  "time_mode": None, "native_memory_limit_mb": None},
                  "budget": {"nominal_time_s": budget, "absolute_deadline_monotonic": deadline,
                             "solver_time_remaining_s": None, "wrapper_time_limit_ms": None,
                             "memory_mb": memory, "requested_threads": threads, "requested_seed": seed,
                             "requested_relative_gap": gap, "native_deadline_bridge": bridge_receipt,
                             "external_process_tree_guard_required": True},
                  "timing": {"build_s": built_at - started}}
        remaining = max(0.0, deadline - clock())
        result["budget"]["solver_time_remaining_s"] = remaining
        # Zero milliseconds means unlimited to MPSolver.  Never turn an
        # exhausted sub-millisecond budget into an unlimited native solve.
        milliseconds = int(remaining * 1000)
        if milliseconds > 0:
            solver.SetTimeLimit(milliseconds)
            result["budget"]["wrapper_time_limit_ms"] = milliseconds
        before_solve = clock()
        result["timing"]["configure_s"] = before_solve - built_at
        if milliseconds <= 0 or before_solve >= deadline:
            result.update(status="timeout", raw_status_name="build_time_limit", termination="budget_exhausted_before_solve")
        else:
            try:
                emit('cbc_solve_start',time_limit_ms=milliseconds)
                telemetry.update('searching',source='CBC',force=True,
                    monitoring_fields='native_log_progress',live_solution_export='terminal_only')
                if telemetry.enabled():
                    with telemetry.native_output_capture('CBC'):
                        status = solver.Solve(parameters)
                else:
                    status = solver.Solve(parameters)
                emit('cbc_solve_end',status=int(status))
                names = {pywraplp.Solver.OPTIMAL: "OPTIMAL", pywraplp.Solver.FEASIBLE: "FEASIBLE",
                         pywraplp.Solver.INFEASIBLE: "INFEASIBLE", pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
                         pywraplp.Solver.ABNORMAL: "ABNORMAL", pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED",
                         pywraplp.Solver.MODEL_INVALID: "MODEL_INVALID"}
                name = names.get(status, "UNRECOGNIZED")
                result.update(raw_status=int(status), raw_status_name=name, status=name.lower(), termination="native_return",
                              solver_reported_optimal=status == pywraplp.Solver.OPTIMAL,
                              solver_solution_present=status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE))
            except Exception as exc:
                result.update(status="error", termination="backend_error")
                result["errors"].append({"phase": "solve", "type": type(exc).__name__, "message": str(exc)})
        after_solve = clock()
        if result["termination"] == "native_return":
            result["native_return_after_deadline"] = after_solve >= deadline
            result["node_count"], node_receipt = _nodes(solver)
            result["native_queries"]["node_count"] = node_receipt
            for label, call in (("wall_time_ms", solver.WallTime), ("iterations", solver.iterations)):
                result["native_queries"][label] = _query(call)
            if result["solver_solution_present"]:
                for label, call in (("raw_native_objective", solver.Objective().Value),
                                    ("raw_native_bound", solver.Objective().BestBound)):
                    receipt = _query(call)
                    result["native_queries"][label] = receipt
                    result[label] = receipt["value"]
                result["reported_objective"] = result["raw_native_objective"]
                result["reported_bound"] = result["raw_native_bound"]
                assignments = {}
                try:
                    for name, variable in built.variables.items():
                        assignments[name] = _number(variable.solution_value(), f"assignment {name}")
                    original = evaluate_expression(built.original_objective, assignments)
                    result.update(assignments=assignments, candidate_available=True, original_objective=original)
                except Exception as exc:
                    result["partial_assignments"] = assignments
                    result["errors"].append({"phase": "extract_assignments", "type": type(exc).__name__, "message": str(exc)})
                primal, bound = result["raw_native_objective"], result["raw_native_bound"]
                if primal is not None and bound is not None:
                    exact_primal, exact_bound = Fraction.from_float(primal), Fraction.from_float(bound)
                    result["reported_gap"] = float(abs(exact_primal - exact_bound) / max(1, abs(exact_primal)))
            if (after_solve >= deadline and not result["solver_solution_present"]
                    and result["raw_status"] in (pywraplp.Solver.INFEASIBLE, pywraplp.Solver.NOT_SOLVED)):
                # A no-incumbent return after our own phase deadline is a
                # budget failure. Do not use a late native infeasibility flag
                # as an accepted conclusion. Preserve the native code/name
                # and diagnostics; this does not diagnose CBC's internal cause.
                result.update(status="timeout", termination="budget_exhausted_after_native_return",
                              native_termination="native_return")
        finished = clock()
        result["timing"].update(solve_s=after_solve - before_solve, extract_s=finished - after_solve)
        result["observation_t_s"] = finished - started
        result["timing_scope"] = "fresh IR validation + build + configure + solve + complete original-variable extraction; source verification separate"
        result["nominal_overrun_s"] = max(0.0, result["observation_t_s"] - budget)
        telemetry.update('native_return',source='CBC',force=True,
            reported_objective=result.get('reported_objective'),reported_bound=result.get('reported_bound'),
            nodes=result.get('node_count'),model_scope='native_model',
            candidate_verified=False,numeric_evidence='native_report_only')
        return result
    finally:
        setter(0.0)
