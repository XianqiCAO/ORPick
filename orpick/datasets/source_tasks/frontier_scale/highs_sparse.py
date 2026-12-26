"""Direct, source-ordered sparse LP/MILP input for highspy.

This module solves a supplied numerical model. It does not certify that an NPZ
contains a source task's lazy, bilevel, or workflow semantics. Callers must use
the source decoder/checker and an external process/memory guard separately.

Full assignments and native LP duals remain arrays; they are not expanded into
millions of Python dictionary entries. No reference solution is read here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib
from importlib import metadata
import math
from numbers import Integral
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import numpy as np
from scipy import sparse

from .native_runtime import (highspy_runtime_receipt, import_highspy_isolated,
                             legacy_bridge_active, require_isolated_highspy)


VERSION = "frontier-highspy-sparse-linear-v1"
_INT_MAX = np.iinfo(np.int32).max
_SMALL = 1e-12
_LARGE = 1e30
_CAPABILITIES = frozenset({"LP", "MILP", "linear", "linear_constraints", "integer_variables"})


class HighsSparseError(ValueError):
    """An invalid model, rejected setting, or inconsistent native result."""


class UnsupportedSparseModel(HighsSparseError):
    """A model outside this bridge's explicit numerical capability mask."""


def _require(condition, message):
    if not condition:
        raise HighsSparseError(message)


def _number(value, label, *, positive=False):
    _require(not isinstance(value, (bool, np.bool_)), f"{label} cannot be boolean")
    _require(isinstance(value, (int, float, np.integer, np.floating)), f"{label} must be numeric")
    value = float(value)
    _require(math.isfinite(value) and (value > 0 if positive else True), f"invalid {label}")
    return value


def _vector(arrays, key, length=None, *, kinds="iuf", finite=True):
    _require(key in arrays, f"missing sparse array: {key}")
    value = np.asarray(arrays[key])
    _require(value.ndim == 1 and value.dtype.kind in kinds, f"invalid sparse vector: {key}")
    if length is not None:
        _require(len(value) == length, f"incorrect sparse vector length: {key}")
    if finite:
        _require(bool(np.isfinite(value).all()), f"nonfinite sparse vector: {key}")
    return value


def _scalar(arrays, key, *, integer=False):
    _require(key in arrays, f"missing sparse scalar: {key}")
    value = np.asarray(arrays[key])
    _require(value.ndim == 0 and value.dtype.kind in ("iu" if integer else "iuf"), f"invalid sparse scalar: {key}")
    result = _number(value.item(), key)
    return int(result) if integer else result


def _module(module=None):
    if module is not None:
        return require_isolated_highspy(module) if legacy_bridge_active() else module
    if sys.platform == "linux" or legacy_bridge_active():
        return import_highspy_isolated()
    # Local non-Linux construction/mocks have no legacy native interposer.
    return importlib.import_module("highspy")


def _loader_receipt():
    if sys.platform == "linux" or legacy_bridge_active():
        return highspy_runtime_receipt()
    return {"schema": "frontier-highspy-local-construction-runtime-v1",
            "platform": sys.platform, "isolation_certified": False,
            "scope": "non-Linux local construction or mocks only"}


def _enum(value):
    return int(value.value if hasattr(value, "value") else value)


def _finite_or_none(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _native_node_count(info, *, is_mip):
    """Retain exact native MIP counts without interpreting defaults as data."""
    missing = object()
    raw = getattr(info, "mip_node_count", missing)
    # Normalize NumPy integers to Python ints for JSON, never through float.
    diagnostic_raw = (None if raw is missing else int(raw) if isinstance(raw, Integral)
                      and not isinstance(raw, (bool, np.bool_)) else raw)
    if raw is not missing and not isinstance(diagnostic_raw, (str, int, float, bool, type(None))):
        diagnostic_raw = repr(raw)
    if isinstance(diagnostic_raw, float) and not math.isfinite(diagnostic_raw):
        diagnostic_raw = repr(diagnostic_raw)
    count = None
    if raw is missing:
        reason = "native_field_missing"
    elif not is_mip:
        reason = "MIP_counter_not_applicable_to_LP"
    elif not bool(info.valid):
        reason = "native_info_invalid"
    elif isinstance(raw, (bool, np.bool_)) or not isinstance(raw, Integral):
        reason = "native_counter_not_integer"
    elif raw < 0:
        reason = "negative_native_sentinel"
    else:
        count, reason = int(raw), "native_counter_available"
    return count, {"source": "HighsInfo.mip_node_count", "raw": diagnostic_raw,
                   "available": count is not None, "reason": reason}


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def runtime_binding(*, highspy_module=None):
    """Preflight identity; call separately from the measured numerical task.

    Package native binaries are bound individually. A native runtime/preload
    manifest remains the caller's responsibility; a version string alone does
    not imply equivalence to the previous OR-Tools/HiGHS chain.
    """
    hs = _module(highspy_module)
    loader = _loader_receipt()
    path = Path(hs.__file__).resolve(strict=True)
    native = sorted({p.resolve() for root in (path.parent, path.parent.parent / "highspy.libs")
                     if root.is_dir() for p in root.rglob("*") if p.is_file()
                     and (p.suffix in (".so", ".dylib", ".dll") or ".so." in p.name)})
    _require(bool(native), "highspy native binary not found for runtime binding")
    try:
        package_version = metadata.version("highspy")
    except metadata.PackageNotFoundError:
        package_version = None
    return {"schema": "frontier-highspy-runtime-binding-v1", "bridge_version": VERSION,
            "module_path": str(path), "module_sha256": _sha(path),
            "package_version": package_version,
            "native_binaries": {str(p): {"bytes": p.stat().st_size, "sha256": _sha(p)} for p in native},
            "loader_isolation": loader,
            "old_runtime_equivalence_claimed": False}


def _build_lp(model, *, highspy_module=None, required_capabilities=()):
    hs = _module(highspy_module)
    if isinstance(required_capabilities, str) or not isinstance(required_capabilities, (tuple, list, set, frozenset)):
        raise HighsSparseError("required_capabilities must be an explicit collection")
    unknown = set(required_capabilities) - _CAPABILITIES
    if unknown:
        raise UnsupportedSparseModel(f"unsupported source/model capabilities: {sorted(unknown)}")
    arrays = getattr(model, "arrays", None)
    _require(isinstance(arrays, Mapping), "expected a validated SparseModel with arrays")
    names = _vector(arrays, "var_names", kinds="U", finite=False)
    n, m = len(names), _scalar(arrays, "constraint_count", integer=True)
    _require(0 < n <= _INT_MAX and 0 <= m <= _INT_MAX, "native sparse dimensions exceed int32 or are invalid")
    _require(bool(np.all(names != "")) and len(np.unique(names)) == n, "column names must be nonempty and unique")
    costs = _vector(arrays, "linear_objective", n)
    lower = _vector(arrays, "lower_bounds", n, finite=False)
    upper = _vector(arrays, "upper_bounds", n, finite=False)
    _require(not np.isnan(lower).any() and not np.isnan(upper).any(), "NaN variable bound")
    _require(not np.isposinf(lower).any() and not np.isneginf(upper).any(), "variable domain has no finite value")
    _require(bool(np.all(lower <= upper)), "inconsistent variable bounds")
    integer = _vector(arrays, "integer_mask", n, kinds="biu")
    _require(bool(np.isin(integer, [0, 1]).all()), "integer mask must contain only 0/1")
    rows = _vector(arrays, "row_indices", kinds="iu")
    columns = _vector(arrays, "column_indices", len(rows), kinds="iu")
    coefficients = _vector(arrays, "coefficients", len(rows))
    _require(len(rows) <= _INT_MAX, "native sparse nonzero count exceeds int32")
    _require(bool(((rows >= 0) & (rows < m)).all()), "COO row index outside matrix")
    _require(bool(((columns >= 0) & (columns < n)).all()), "COO column index outside matrix")
    senses = _vector(arrays, "senses", m, kinds="iu")
    rhs = _vector(arrays, "rhs", m)
    _require(bool(np.isin(senses, [-1, 0, 1]).all()), "unknown row sense")
    q = _vector(arrays, "quadratic_coefficients")
    if len(q):
        raise UnsupportedSparseModel("this bridge supports linear LP/MILP only; quadratic/QP/MIQP must use another backend")
    for key in ("quadratic_rows", "quadratic_columns"):
        _require(len(_vector(arrays, key, kinds="iu")) == 0, "nonempty quadratic structure without coefficients")
    objective_sense = _scalar(arrays, "model_sense", integer=True)
    _require(objective_sense in (-1, 1), "unknown objective sense")
    constant = _scalar(arrays, "objective_constant")
    # HiGHS otherwise treats sufficiently large finite values as infinity and
    # drops small matrix coefficients. Refuse those inputs rather than silently
    # changing the supplied model. Exact zero cancellation is harmless.
    for key, values in (("cost", costs), ("bound", lower[np.isfinite(lower)]),
                        ("bound", upper[np.isfinite(upper)]), ("RHS", rhs)):
        if np.any(np.abs(values) >= _LARGE):
            raise UnsupportedSparseModel(f"finite {key} reaches the explicit HiGHS infinity threshold")
    if abs(constant) >= _LARGE:
        raise UnsupportedSparseModel("objective offset exceeds the explicit native numeric range")
    matrix = sparse.coo_matrix((coefficients, (rows, columns)), shape=(m, n)).tocsc()
    matrix.sum_duplicates(); matrix.eliminate_zeros(); matrix.sort_indices()
    _require(bool(np.isfinite(matrix.data).all()), "coalesced matrix overflow")
    if np.any(np.abs(matrix.data) <= _SMALL) or np.any(np.abs(matrix.data) >= _LARGE):
        raise UnsupportedSparseModel("nonzero matrix coefficients outside explicit HiGHS retention range")
    lp = hs.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_ = np.asarray(costs, dtype=np.float64)
    lp.col_lower_ = np.asarray(lower, dtype=np.float64)
    lp.col_upper_ = np.asarray(upper, dtype=np.float64)
    lp.row_lower_ = np.where(senses >= 0, rhs, -hs.kHighsInf)
    lp.row_upper_ = np.where(senses <= 0, rhs, hs.kHighsInf)
    lp.offset_ = constant
    lp.sense_ = hs.ObjSense.kMinimize if objective_sense == 1 else hs.ObjSense.kMaximize
    is_mip = bool(np.any(integer))
    if is_mip:
        lp.integrality_ = [hs.HighsVarType.kInteger if x else hs.HighsVarType.kContinuous for x in integer]
    lp.a_matrix_.format_ = hs.MatrixFormat.kColwise
    lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = n, m
    lp.a_matrix_.start_ = np.asarray(matrix.indptr, dtype=np.int32)
    lp.a_matrix_.index_ = np.asarray(matrix.indices, dtype=np.int32)
    lp.a_matrix_.value_ = np.asarray(matrix.data, dtype=np.float64)
    return lp, int(matrix.nnz), is_mip


def build_lp(model, *, highspy_module=None, required_capabilities=()):
    """Construct a HighsLp without invoking any numerical optimization."""
    return _build_lp(model, highspy_module=highspy_module, required_capabilities=required_capabilities)[0]


@dataclass
class SparseSolveResult:
    status: str
    assignment: np.ndarray | None
    observation_t_s: float
    native_model_status: str | None = None
    native_model_status_code: int | None = None
    native_run_status: str | None = None
    reported_objective: float | None = None
    matrix_objective: float | None = None
    reported_bound: float | None = None
    reported_gap: float | None = None
    node_count: int | None = None
    row_duals: np.ndarray | None = None
    column_duals: np.ndarray | None = None
    dual_available: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self):
        """JSON-friendly scalars only; full primal/dual arrays stay separate."""
        result = {name: getattr(self, name) for name in (
            "status", "observation_t_s", "native_model_status", "native_model_status_code",
            "native_run_status", "reported_objective", "matrix_objective", "reported_bound",
            "reported_gap", "node_count", "dual_available")}
        result.update(assignment_count=None if self.assignment is None else int(self.assignment.size),
                      row_dual_count=None if self.row_duals is None else int(self.row_duals.size),
                      column_dual_count=None if self.column_duals is None else int(self.column_duals.size), metadata=self.metadata)
        return result


def _set_option(engine, hs, name, value, receipts):
    status = engine.setOptionValue(name, value)
    _require(_enum(status) == _enum(hs.HighsStatus.kOk), f"HiGHS rejected option {name}={value!r}")
    status, actual = engine.getOptionValue(name)
    _require(_enum(status) == _enum(hs.HighsStatus.kOk) and actual == value, f"HiGHS option did not take effect: {name}")
    receipts[name] = actual


def _close_log(engine, hs, metadata_out):
    # Explicitly close the native stream before hashing. Depending on native
    # logging/version buffering, stat/read alone is not a complete-log proof.
    status = engine.setOptionValue("log_file", "")
    _require(_enum(status) == _enum(hs.HighsStatus.kOk), "native log could not be closed before hashing")
    status, actual = engine.getOptionValue("log_file")
    _require(_enum(status) == _enum(hs.HighsStatus.kOk) and actual == "", "native log stream remained open")
    metadata_out["native_log_closed_before_hash"] = True


def _observe(phase=None, **metrics):
    """Optional, non-authoritative progress; never changes solve acceptance."""
    try:
        from ....toolchains import telemetry
    except ImportError:
        return
    if telemetry.enabled():
        telemetry.update(phase=phase, source='HiGHS callback', **metrics)


def _install_progress_callbacks(engine, *, is_mip, metadata_out,
                                native_candidate_observer=None, native_bound_observer=None,
                                variable_names=None):
    """Observe existing search; export full witnesses only at a bounded rate."""
    try:
        from ....toolchains import telemetry
    except ImportError:
        telemetry = None
    observe_progress = telemetry is not None and telemetry.enabled()
    if not observe_progress and native_candidate_observer is None and native_bound_observer is None:
        return []
    attached = []
    errors = []
    interval = max(0., float(telemetry.sampling_interval_s())) if telemetry is not None and hasattr(telemetry, 'sampling_interval_s') else 1.
    last_candidate = float('-inf')
    last_bound_time = float('-inf')
    last_bound = None
    stop_requested = False

    def failed(exc):
        if not errors:
            errors.append(type(exc).__name__)
            try: _observe(telemetry_error=type(exc).__name__)
            except Exception: pass

    def interrupt(event):
        if hasattr(event, 'interrupt'):
            event.interrupt()
        elif getattr(event, 'data_in', None) is not None:
            event.data_in.user_interrupt = True

    def number(raw, *, bound=False):
        value = _finite_or_none(raw)
        return value if value is not None and (not bound or abs(value) < _LARGE) else None

    def publish_bound(event, *, can_interrupt):
        nonlocal last_bound, last_bound_time, stop_requested
        if not is_mip or native_bound_observer is None or stop_requested:
            return
        try:
            # HiGHS restores the original objective offset and maximization
            # sense in this native field. LP interrupt objectives are not
            # global LP bounds, so they never enter this observer.
            value = number(getattr(event.data_out, 'mip_dual_bound', None), bound=True)
            if value is None or value == last_bound:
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
                if can_interrupt:
                    try: interrupt(event)
                    except Exception as stop_error: failed(stop_error)
            else:
                failed(exc)

    def progress(event, *, can_interrupt=False):
        try:
            # Only the MIP interrupt callback permits user interruption.
            # Solution and logging events require deferred cancellation.
            if stop_requested and can_interrupt:
                interrupt(event)
            publish_bound(event, can_interrupt=can_interrupt)
            if not observe_progress:
                return
            data = event.data_out
            metrics = {'model_scope': 'native_model', 'objective_units': 'native_model',
                       'candidate_verified': False}
            for name, field in [('solver_time_s', 'running_time'),
                                ('simplex_iterations', 'simplex_iteration_count'),
                                ('ipm_iterations', 'ipm_iteration_count')]:
                value = number(getattr(data, field, None))
                if value is not None and value >= 0: metrics[name] = value
            if is_mip:
                for name, field in [('reported_objective', 'mip_primal_bound'),
                                    ('reported_bound', 'mip_dual_bound'),
                                    ('reported_gap', 'mip_gap'), ('nodes', 'mip_node_count')]:
                    value = number(getattr(data, field, None), bound=name in {'reported_objective', 'reported_bound'})
                    if name in {'nodes', 'reported_gap'} and value is not None and value < 0:
                        value = None
                    if value is not None: metrics[name] = value
            _observe('searching', **metrics)
        except Exception as exc:
            # A Python exception must not escape across the native callback ABI.
            failed(exc)

    def improving(event):
        nonlocal last_candidate, stop_requested
        progress(event)
        if native_candidate_observer is None or stop_requested:
            return
        try:
            now = time.monotonic()
            if now - last_candidate < interval:
                return
            last_candidate = now
            # mip_solution is defined on a solution event, not on a logging or
            # interrupt event. Gate before copying a potentially large vector.
            values = np.asarray(event.data_out.mip_solution, dtype=np.float64)
            if variable_names is None or values.shape != (len(variable_names),) or not np.isfinite(values).all():
                raise HighsSparseError('native callback candidate is incomplete or nonfinite')
            native_candidate_observer({str(name): float(value) for name, value in zip(variable_names, values)})
        except Exception as exc:
            from ....toolchains.tasks import TaskSatisfied
            if isinstance(exc, TaskSatisfied):
                stop_requested = True
            else:
                failed(exc)

    def interrupt_progress(event):
        progress(event, can_interrupt=True)

    channels = ('cbMipLogging', 'cbMipImprovingSolution', 'cbMipInterrupt') if is_mip else ('cbSimplexInterrupt', 'cbIpmInterrupt')
    for name in channels:
        channel = getattr(engine, name, None)
        if channel is None or not hasattr(channel, 'subscribe'):
            continue
        try:
            callback = (improving if name == 'cbMipImprovingSolution' else
                        interrupt_progress if name == 'cbMipInterrupt' else progress)
            channel.subscribe(callback)
            attached.append((channel, callback))
        except Exception as exc:
            errors.append(name + ':' + type(exc).__name__)
    metadata_out['telemetry'] = {'callback_channels': [name for name in channels if any(
        getattr(engine, name, None) is item[0] for item in attached)],
        'callback_errors': errors, 'candidate_evidence': 'native_report_only',
        'candidate_observer_installed': native_candidate_observer is not None and any(
            item[1] is improving for item in attached),
        'bound_observer_installed': native_bound_observer is not None and is_mip and bool(attached),
        'bound_observer_units': 'input_model_objective_including_offset_and_sense',
        'original_problem_verification': False}
    _observe(telemetry_available=bool(attached), model_scope='native_model',
             monitoring_fields='native_progress' if attached else 'native_callback_unavailable')
    return attached


def _import_initial_solution(engine, hs, model, initial_solution):
    """Import a named hint without asserting that the search adopted it."""
    receipt = {'status': 'rejected', 'mode': 'hint', 'hint_only': True,
               'native_adoption_confirmed': False, 'fallback': 'cold_start'}
    try:
        names = model.arrays['var_names']
        if not isinstance(initial_solution, Mapping) or set(initial_solution) != set(names):
            raise HighsSparseError('initial solution must contain every original canonical variable exactly once')
        values = np.asarray([_number(initial_solution[str(name)], 'initial solution value') for name in names], dtype=np.float64)
        if np.any(values < model.arrays['lower_bounds']) or np.any(values > model.arrays['upper_bounds']):
            raise HighsSparseError('initial solution value outside original variable bounds')
        integer = np.asarray(model.arrays['integer_mask'], dtype=bool)
        if np.any(values[integer] != np.rint(values[integer])):
            raise HighsSparseError('initial solution has a noninteger discrete variable')
        if not hasattr(engine, 'setSolution'):
            receipt.update(status='unavailable', reason='native setSolution API unavailable')
            return receipt
        status = engine.setSolution(len(names), np.arange(len(names), dtype=np.int32), values)
        receipt['native_status'] = str(status)
        if _enum(status) != _enum(hs.HighsStatus.kOk):
            raise HighsSparseError('native solver rejected the initial solution import')
        receipt.update(status='accepted', fallback=None, variable_count=len(names))
    except Exception as exc:
        receipt['reason'] = f'{type(exc).__name__}: {exc}'
    return receipt


def solve_sparse(model, *, time_limit_s, log_path, deadline_monotonic=None, seed=0,
                 relative_gap=1e-4, required_capabilities=(), highspy_module=None,
                 engine_factory=None, clock=time.monotonic,solution_limit=None,
                 initial_solution=None, native_candidate_observer=None, native_bound_observer=None):
    """Numerical task with build/solve/extraction charged to one wall deadline.

    ``deadline_monotonic`` is a caller's whole-workflow deadline on the same
    host clock. The tighter of it and this call's duration is used. Memory and
    process limits require the surrounding accepted runner. Solver soft return
    overruns are measured and reported, never replaced by the requested limit.
    """
    started = clock()
    _observe('building')
    limit = _number(time_limit_s, "time_limit_s", positive=True)
    deadline = started + limit
    if deadline_monotonic is not None:
        deadline = min(deadline, _number(deadline_monotonic, "deadline_monotonic"))
    _require(type(seed) is int and 0 <= seed <= _INT_MAX, "seed must be a native nonnegative integer")
    gap = _number(relative_gap, "relative_gap")
    _require(0 <= gap < 1, "relative_gap must be in [0,1)")
    path = Path(log_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb"):
        pass
    metadata_out = {"bridge_version": VERSION, "time_limit_s": limit,
                    "whole_task_deadline_monotonic": deadline, "solver_threads": 8,
                    "requested_seed": seed, "requested_relative_gap": gap,
                    "option_receipts": {}, "source_semantics_certified": False,
                    "requires_external_memory_process_guard": True,
                    "time_scope": "model validation/build + native solve + extraction; external source check separate",
                    "log_path": str(path), "log_complete_native_output_requested": True,
                    "native_node_count": {"source": "HighsInfo.mip_node_count", "raw": None,
                                          "available": False, "reason": "no_native_run"},
                    "native_numeric_policy": {"small_matrix_value": _SMALL, "large_matrix_value": _LARGE,
                                              "infinite_cost": _LARGE, "infinite_bound": _LARGE}}
    if hasattr(model, "descriptor"):
        metadata_out["model_descriptor"] = model.descriptor()
    if deadline <= clock():
        metadata_out.update(log_bytes=path.stat().st_size, log_sha256=_sha(path))
        return SparseSolveResult("budget_exhausted_before_build", None, clock() - started, metadata=metadata_out)
    hs = _module(highspy_module)
    if highspy_module is None or legacy_bridge_active():
        metadata_out["native_runtime_binding"] = _loader_receipt()
    else:
        metadata_out["native_runtime_binding"] = {"explicit_module_injection": True,
                                                 "runtime_isolation_certified": False}
    from ....core.diagnostics import emit
    emit('highs_import_start')
    engine = engine_factory() if engine_factory else hs.Highs()
    options = metadata_out["option_receipts"]
    if solution_limit is not None:
        if type(solution_limit) is not int or solution_limit<1:raise ValueError('Positive solution limit required')
        _set_option(engine,hs,'mip_max_improving_sols',solution_limit,options)
    # Configure before importing the matrix, so even import diagnostics go to
    # the unique complete log rather than unbounded Python stdout capture.
    for key, value in (("log_to_console", False), ("log_file", str(path)), ("output_flag", True),
                       ("threads", 8), ("parallel", "on"), ("random_seed", seed), ("mip_rel_gap", gap),
                       ("small_matrix_value", _SMALL), ("large_matrix_value", _LARGE),
                       ("infinite_cost", _LARGE), ("infinite_bound", _LARGE)):
        _set_option(engine, hs, key, value, options)
    metadata_out["native_version"] = engine.version()
    lp, nnz, is_mip = _build_lp(model, highspy_module=hs, required_capabilities=required_capabilities)
    imported = engine.passModel(lp)
    metadata_out["native_import_status"] = str(imported)
    metadata_out["source_coo_terms"] = len(model.arrays["coefficients"])
    metadata_out["imported_matrix_nonzeros"] = nnz
    metadata_out["coo_canonicalization"] = "duplicate coefficients summed and exact zeros removed; original source arrays unchanged"
    _require(_enum(imported) == _enum(hs.HighsStatus.kOk), "native model import was not clean; do not silently accept changes")
    _require(engine.getNumCol() == lp.num_col_ and engine.getNumRow() == lp.num_row_ and engine.getNumNz() == nnz,
             "native imported dimensions/nonzeros differ from the supplied sparse model")
    if initial_solution is not None:
        metadata_out['initial_solution'] = _import_initial_solution(engine, hs, model, initial_solution)
    limit_basis = clock()
    remaining = deadline - limit_basis
    metadata_out["native_limit_basis_monotonic"] = limit_basis
    metadata_out["effective_native_time_limit_s"] = max(0.0, remaining)
    if remaining <= 0:
        elapsed = clock() - started
        _close_log(engine, hs, metadata_out)
        metadata_out.update(log_bytes=path.stat().st_size, log_sha256=_sha(path))
        return SparseSolveResult("budget_exhausted_before_solve", None, elapsed, metadata=metadata_out)
    _set_option(engine, hs, "time_limit", remaining, options)
    progress_callbacks = _install_progress_callbacks(engine, is_mip=is_mip, metadata_out=metadata_out,
        native_candidate_observer=native_candidate_observer, native_bound_observer=native_bound_observer,
        variable_names=model.arrays['var_names'])
    emit('highs_solve_start',time_limit_s=remaining)
    _observe('searching', model_scope='native_model', objective_units='native_model')
    try:
        run_status = engine.run()
    finally:
        for channel, callback in progress_callbacks:
            try: channel.unsubscribe(callback)
            except Exception: pass
    emit('highs_solve_end',status=str(engine.getModelStatus()))
    _observe('extracting', native_status=str(engine.getModelStatus()))
    model_status = engine.getModelStatus()
    info, solution = engine.getInfo(), engine.getSolution()
    n, m = lp.num_col_, lp.num_row_
    assignment = None
    if bool(info.valid) and bool(solution.value_valid) and _enum(info.primal_solution_status) == _enum(hs.SolutionStatus.kSolutionStatusFeasible):
        values = np.asarray(solution.col_value, dtype=np.float64)
        _require(values.shape == (n,) and bool(np.isfinite(values).all()), "native candidate is incomplete or nonfinite")
        assignment = values.copy()
        assignment.setflags(write=False)
    dual = not is_mip and bool(info.valid) and bool(solution.dual_valid) and _enum(info.dual_solution_status) == _enum(hs.SolutionStatus.kSolutionStatusFeasible)
    row_duals = column_duals = None
    if dual:
        row_duals = np.asarray(solution.row_dual, dtype=np.float64)
        column_duals = np.asarray(solution.col_dual, dtype=np.float64)
        _require(row_duals.shape == (m,) and column_duals.shape == (n,) and
                 bool(np.isfinite(row_duals).all()) and bool(np.isfinite(column_duals).all()),
                 "native duals declared valid but incomplete/nonfinite")
        row_duals, column_duals = row_duals.copy(), column_duals.copy()
        row_duals.setflags(write=False); column_duals.setflags(write=False)
    optimal = _enum(model_status) == _enum(hs.HighsModelStatus.kOptimal)
    if assignment is not None:
        status = "optimal" if optimal else "feasible"
        matrix_obj = float(np.dot(np.asarray(model.arrays["linear_objective"], dtype=np.float64), assignment)
                           + _scalar(model.arrays, "objective_constant"))
        _require(math.isfinite(matrix_obj), "native candidate objective recomputation overflow")
        reported_obj = _finite_or_none(info.objective_function_value)
    else:
        matrix_obj = reported_obj = None
        status = {"kTimeLimit": "timeout", "kInfeasible": "infeasible", "kUnbounded": "unbounded",
                  "kUnboundedOrInfeasible": "unbounded_or_infeasible", "kMemoryLimit": "native_memory_limit"}.get(
                      next((name for name in ("kTimeLimit", "kInfeasible", "kUnbounded", "kUnboundedOrInfeasible", "kMemoryLimit")
                            if _enum(model_status) == _enum(getattr(hs.HighsModelStatus, name))), ""), "no_candidate")
    # For LP, mip_dual_bound is an unrelated default. Only an optimal LP has a
    # bound we can report using this API; no zero placeholder is manufactured.
    bound = _finite_or_none(info.mip_dual_bound) if is_mip else (reported_obj if optimal else None)
    reported_gap = _finite_or_none(info.mip_gap) if is_mip else None
    node_count, metadata_out["native_node_count"] = _native_node_count(info, is_mip=is_mip)
    elapsed = clock() - started
    native_runtime = _finite_or_none(engine.getRunTime())
    _close_log(engine, hs, metadata_out)
    metadata_out.update(native_info_valid=bool(info.valid), native_primal_solution_status=_enum(info.primal_solution_status),
                        native_dual_solution_status=_enum(info.dual_solution_status),
                        native_reported_optimal=optimal, source_candidate_not_yet_verified=assignment is not None,
                        native_run_time_s=native_runtime,
                        returned_after_deadline=started + elapsed > deadline,
                        log_bytes=path.stat().st_size, log_sha256=_sha(path),
                        assignment_column_order="exact source var_names order",
                        dual_row_order="exact source constraint order; duplicated names do not identify rows",
                        dual_scope="native HighsSolution dual_valid plus feasible native dual status; no surrogate or zero fill")
    _observe('native_returned', reported_objective=reported_obj, reported_bound=bound,
             reported_gap=reported_gap, nodes=node_count, candidate_verified=False,
             model_scope='native_model', objective_units='native_model')
    return SparseSolveResult(status, assignment, elapsed,
                             native_model_status=engine.modelStatusToString(model_status),
                             native_model_status_code=_enum(model_status), native_run_status=str(run_status),
                             reported_objective=reported_obj, matrix_objective=matrix_obj,
                             reported_bound=bound, reported_gap=reported_gap, node_count=node_count,
                             row_duals=row_duals, column_duals=column_duals, dual_available=dual,
                             metadata=metadata_out)


def sparse_named_assignment(model, result: SparseSolveResult):
    """Build an explicit source witness only on request; omitted entries are zero.

    The full source-ordered vector remains in ``result.assignment``. No rounding
    or tolerance-based pruning is applied to the candidate's nonzero values.
    """
    if result.assignment is None:
        return None
    names = np.asarray(model.arrays["var_names"])
    _require(len(names) == len(result.assignment), "assignment dimension differs from source names")
    count = getattr(model, "source_variable_count", len(names))
    _require(type(count) is int and 0 <= count <= len(names), "invalid source-variable prefix count")
    return {str(names[index]): float(result.assignment[index]) for index in np.flatnonzero(result.assignment[:count])}


@dataclass(frozen=True)
class LinearIRArrays:
    """Canonical variable/constraint order for a complete symbolic linear IR."""
    arrays: Mapping[str, np.ndarray]
    model_name: str

    @property
    def source_variable_count(self):
        return len(self.arrays["var_names"])

    def descriptor(self):
        return {"format": "frontier-symbolic-linear-array-view-v1", "name": self.model_name,
                "variables": len(self.arrays["var_names"]), "constraints": len(self.arrays["rhs"]),
                "source_semantics_certified": False,
                "scope": "complete supplied symbolic linear numerical model; source business check remains external"}


def arrays_from_ir(ir) -> LinearIRArrays:
    """Convert the own symbolic IR, preserving row constants and source order."""
    _require(isinstance(ir, dict) and ir.get("schema") == "frontier-symbolic-model-v1", "unknown symbolic IR schema")
    if ir.get("construction_complete") is not True:
        raise UnsupportedSparseModel("incomplete capture/callback/workflow is not a complete linear model")
    if ir.get("general_constraints") or set(ir.get("required_capabilities", [])) - {"linear"}:
        raise UnsupportedSparseModel("symbolic model requires quadratic, general, or runtime capabilities")
    variables, constraints = ir.get("variables"), ir.get("constraints")
    _require(isinstance(variables, list) and isinstance(constraints, list), "missing symbolic variables/constraints")
    names = [v.get("name") for v in variables]
    _require(all(isinstance(name, str) and name for name in names) and len(set(names)) == len(names), "invalid canonical variable names")
    index = {name: i for i, name in enumerate(names)}
    index_keys = set(index)
    kinds = [v.get("type") for v in variables]
    if set(kinds) - {"continuous", "integer", "binary"}:
        raise UnsupportedSparseModel("unknown symbolic variable domain")
    lower, upper = [], []
    for variable, kind in zip(variables, kinds):
        lb, ub = variable.get("lb"), variable.get("ub")
        lb = -np.inf if lb is None else _number(lb, "symbolic lower bound")
        ub = np.inf if ub is None else _number(ub, "symbolic upper bound")
        if kind == "binary":
            _require(0 <= lb <= ub <= 1, "symbolic binary bounds must lie in [0,1]")
        lower.append(lb); upper.append(ub)

    def expression(value):
        _require(isinstance(value, dict) and set(value) <= {"constant", "linear", "quadratic"}, "unknown expression node")
        if value.get("quadratic"):
            raise UnsupportedSparseModel("quadratic symbolic expression is outside LP/MILP capability")
        linear = value.get("linear", {})
        _require(isinstance(linear, dict) and set(linear) <= index_keys, "symbolic expression references unknown variables")
        return _number(value.get("constant", 0), "symbolic constant"), {
            name: _number(coefficient, "symbolic coefficient") for name, coefficient in linear.items()}

    obj = ir.get("objective", {})
    _require(isinstance(obj, dict) and obj.get("sense") in ("min", "max"), "invalid symbolic objective")
    constant, objective = expression(obj.get("expression"))
    costs = np.zeros(len(names), dtype=np.float64)
    for name, coefficient in objective.items():
        costs[index[name]] = coefficient
    row_ids, col_ids, data, senses, rhs, row_names = [], [], [], [], [], []
    for ri, row in enumerate(constraints):
        _require(isinstance(row, dict) and isinstance(row.get("name"), str), "invalid canonical row")
        _require(row.get("sense") in ("<=", ">=", "=="), "unknown symbolic row sense")
        offset, linear = expression(row.get("expression"))
        row_names.append(row["name"])
        rhs.append(_number(row.get("rhs", 0), "symbolic RHS") - offset)
        senses.append({"<=": -1, "==": 0, ">=": 1}[row["sense"]])
        for name, coefficient in linear.items():
            if coefficient:
                row_ids.append(ri); col_ids.append(index[name]); data.append(coefficient)
    _require(len(set(row_names)) == len(row_names), "canonical row IDs must be unique for dual mapping")
    arrays = {"var_names": np.asarray(names, dtype=str), "lower_bounds": np.asarray(lower, dtype=np.float64),
              "upper_bounds": np.asarray(upper, dtype=np.float64), "integer_mask": np.asarray([k != "continuous" for k in kinds], dtype=np.uint8),
              "constraint_count": np.asarray(len(constraints), dtype=np.int64), "constraint_names": np.asarray(row_names, dtype=str),
              "row_indices": np.asarray(row_ids, dtype=np.int64), "column_indices": np.asarray(col_ids, dtype=np.int64),
              "coefficients": np.asarray(data, dtype=np.float64), "senses": np.asarray(senses, dtype=np.int8),
              "rhs": np.asarray(rhs, dtype=np.float64), "linear_objective": costs,
              "objective_constant": np.asarray(constant), "model_sense": np.asarray(1 if obj["sense"] == "min" else -1),
              "quadratic_rows": np.asarray([], dtype=np.int64), "quadratic_columns": np.asarray([], dtype=np.int64),
              "quadratic_coefficients": np.asarray([], dtype=np.float64)}
    for value in arrays.values():
        value.setflags(write=False)
    return LinearIRArrays(arrays, str(ir.get("name", "")))


def solve_ir(ir, *, time_limit_s, deadline_monotonic=None, clock=time.monotonic,
             initial_solution=None, native_candidate_observer=None, native_bound_observer=None, **kwargs):
    """Symbolic linear entry, with conversion charged to the same task budget."""
    started = clock()
    limit = _number(time_limit_s, "time_limit_s", positive=True)
    deadline = started + limit
    if deadline_monotonic is not None:
        deadline = min(deadline, _number(deadline_monotonic, "deadline_monotonic"))
    model = arrays_from_ir(ir)
    frontend_elapsed = clock() - started
    result = solve_sparse(model, time_limit_s=limit, deadline_monotonic=deadline, clock=clock,
        initial_solution=initial_solution, native_candidate_observer=native_candidate_observer,
        native_bound_observer=native_bound_observer, **kwargs)
    result.observation_t_s += frontend_elapsed
    result.metadata["symbolic_array_conversion_s"] = frontend_elapsed
    result.metadata["canonical_variable_order"] = model.arrays["var_names"].tolist()
    result.metadata["canonical_constraint_order"] = model.arrays["constraint_names"].tolist()
    return result
