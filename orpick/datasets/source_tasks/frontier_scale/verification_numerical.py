"""Explicit numerical subproblem capabilities for source verification.

The default is disabled. Real calls require both an explicit deadline and the
company-CPU verification context. Pure tests inject fake implementations. Each
LP/MIP call records its budget, status, native binding, and elapsed time; a
timeout is unknown, never a proof of mathematical infeasibility.
"""
from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

from .ast_runtime import ASTError, SafeCallable, SafeObject


CONTEXT = "company-cpu-source-verification-v1"


class NumericalCheckerError(ASTError):
    pass


@dataclass
class NumericalCheckerSession:
    modules: dict
    ledger: list
    bindings: dict
    started: float
    clock: object
    total_time_limit_s: float | None
    enabled: bool

    def __iter__(self):
        # Convenient, compatible unpacking of the capability factory result.
        return iter((self.modules, self.ledger, self.bindings))

    def snapshot(self):
        elapsed = max(0.0, self.clock() - self.started)
        exceeded = bool(self.enabled and elapsed > self.total_time_limit_s)
        return {"enabled": self.enabled, "total_time_limit_s": self.total_time_limit_s,
                "total_elapsed_s": elapsed, "total_deadline_exceeded": exceeded,
                "numerical_calls": sum(row.get("subproblem_called") is True for row in self.ledger),
                "numerical_call_attempts": len(self.ledger), "checks": list(self.ledger),
                "unknown": exceeded or any(row.get("outcome") == "unknown" for row in self.ledger)}


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _unwrap(value):
    from .capture import SafeArray
    if isinstance(value, SafeArray):
        return value._array
    if isinstance(value, (_SparseMatrix, _NumericContainer)):
        return value.value
    if isinstance(value, dict):
        return {key: _unwrap(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_unwrap(item) for item in value)
    if isinstance(value, list):
        return [_unwrap(item) for item in value]
    return value


def _dtype(value):
    if isinstance(value, SafeCallable):
        value = value.python_type or value.function
    if value in (None, int, float, bool):
        return value
    raise NumericalCheckerError("numerical source checker dtype is not allowlisted")


def _fingerprint(value):
    """Compact exact mathematical-input evidence, with no reference answers."""
    import numpy as np
    import scipy.optimize as optimize
    import scipy.sparse as sparse
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise NumericalCheckerError("source numerical evidence cannot contain object arrays")
        return {"kind": "array", "shape": list(value.shape), "dtype": value.dtype.str,
                "sha256": hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}
    if sparse.issparse(value):
        coo = value.tocoo()
        return {"kind": "sparse", "shape": list(value.shape), "row": _fingerprint(coo.row),
                "column": _fingerprint(coo.col), "data": _fingerprint(coo.data)}
    if isinstance(value, optimize.Bounds):
        return {"kind": "bounds", "lb": _fingerprint(np.asarray(value.lb)), "ub": _fingerprint(np.asarray(value.ub))}
    if isinstance(value, optimize.LinearConstraint):
        return {"kind": "linear_constraint", "A": _fingerprint(value.A),
                "lb": _fingerprint(np.asarray(value.lb)), "ub": _fingerprint(np.asarray(value.ub))}
    if isinstance(value, dict):
        if not all(type(key) is str for key in value):
            raise NumericalCheckerError("source numerical keyword evidence requires string keys")
        return {key: _fingerprint(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_fingerprint(item) for item in value]
    if isinstance(value, np.generic):
        return _fingerprint(value.item())
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {"nonfinite": str(value)}
    raise NumericalCheckerError("unbound source numerical input type: " + type(value).__name__)


class _SparseMatrix:
    def __init__(self, value):
        self.value = value

    def __safe_getattr__(self, name):
        if name in {"shape", "nnz"}:
            return getattr(self.value, name)
        if name in {"tocsr", "tocsc", "tocoo"}:
            return SafeCallable(lambda: _SparseMatrix(getattr(self.value, name)()), name="source_sparse." + name)
        if name == "toarray":
            from .capture import SafeArray
            def dense():
                if math.prod(self.value.shape) > 2_000_000:
                    raise NumericalCheckerError("dense source checker matrix exceeds explicit element bound")
                return SafeArray(self.value.toarray())
            return SafeCallable(dense, name="source_sparse.toarray")
        raise NumericalCheckerError("sparse verification attribute unavailable: " + name)


class _NumericContainer:
    def __init__(self, value):
        self.value = value


class _OptimizeResult:
    def __init__(self, result):
        self.result = result

    def __safe_getattr__(self, name):
        if name not in {"success", "status", "message", "fun", "x", "mip_gap", "mip_node_count"}:
            raise NumericalCheckerError("source optimization result attribute unavailable: " + name)
        value = getattr(self.result, name, None)
        if name == "x" and value is not None:
            from .capture import SafeArray
            return SafeArray(value)
        if hasattr(value, "item"):
            return value.item()
        return value


def _native_binding():
    import scipy
    result = {"mode": "native", "scipy_version": scipy.__version__,
              "backend": "scipy.optimize bundled HiGHS",
              "scope": "Source feasibility/recourse subproblem, not the selected main solver"}
    bound_modules = []
    for name in ("scipy.optimize._highs._highs_wrapper", "scipy.optimize._highspy._highs_wrapper",
                 "scipy.optimize._highspy._core"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        path = Path(module.__file__).resolve(strict=True)
        bound_modules.append({"module": name, "path": str(path), "sha256": _sha(path),
                              "native_extension": path.suffix.lower() in {".so", ".pyd", ".dll", ".dylib"}})
    if not bound_modules or not any(row["native_extension"] for row in bound_modules):
        raise NumericalCheckerError("cannot bind the actual SciPy HiGHS native wrapper")
    # SciPy's newer _highs_wrapper is Python and imports _highspy._core.
    # Pin both layers; binding only the Python file would miss native drift.
    result["bound_modules"] = bound_modules
    wrapper = next((row for row in bound_modules if row["module"].endswith("_highs_wrapper")), bound_modules[0])
    native = next(row for row in bound_modules if row["native_extension"])
    result.update(wrapper_path=wrapper["path"], wrapper_sha256=wrapper["sha256"],
                  native_extension_path=native["path"], native_extension_sha256=native["sha256"])
    return result


def build_numerical_checker_capabilities(*, enable_solves=False, total_time_limit_s=None,
                                         linprog_impl=None, milp_impl=None, clock=time.monotonic):
    """Return ``(allowed_modules, ledger, binding)`` for the source AST runner.

    The result exposes ``modules``, ``ledger``, and ``bindings`` (also iterable
    for convenient unpacking). Pass the session itself to
    ``verify_source_solution(numerical_context=session)`` so native unknown/timeout
    cannot accidentally be described as a source-confirmed rejection.
    Implementations are injectable solely for pure tests; no test invokes an
    optimizer. Actual calls require the explicit company-CPU environment flag.
    """
    if type(enable_solves) is not bool:
        raise NumericalCheckerError("enable_solves must be explicit boolean")
    if enable_solves and (type(total_time_limit_s) not in (int, float)
                          or not math.isfinite(total_time_limit_s) or total_time_limit_s <= 0):
        raise NumericalCheckerError("enabled source numerical checks need a positive total deadline")
    fake = linprog_impl is not None or milp_impl is not None
    if enable_solves and not fake and os.environ.get("ORPICK_NUMERICAL_SOURCE_CHECKER_CONTEXT") != CONTEXT:
        raise NumericalCheckerError("real numerical source checks require the company-CPU context")
    import scipy.optimize as optimize
    import scipy.sparse as sparse
    binding = ({"mode": "fixture", "native_calls": False} if fake else
               _native_binding() if enable_solves else {"mode": "disabled", "native_calls": False})
    ledger = []
    started = clock()

    def expired_result():
        from types import SimpleNamespace
        return SimpleNamespace(success=False, status=1, message="total source verification deadline exhausted", fun=None, x=None)

    def solve(kind, *args, **kwargs):
        if not enable_solves:
            ledger.append({"kind": kind, "outcome": "unknown", "subproblem_called": False,
                           "message": "numerical source checker calls are disabled", "native_binding": binding})
            raise NumericalCheckerError("numerical source checker calls are disabled")
        if kind == "linprog":
            method = kwargs.get("method", args[6] if len(args) > 6 else "highs")
            if type(method) is not str or method not in {"highs", "highs-ds", "highs-ipm"}:
                raise NumericalCheckerError("only the pinned HiGHS source verification methods are allowlisted")
        before = clock()
        remaining = float(total_time_limit_s) - (before - started)
        options = dict(kwargs.get("options") or {})
        requested = options.get("time_limit")
        if requested is not None and (type(requested) not in (int, float) or not math.isfinite(requested) or requested <= 0):
            raise NumericalCheckerError("invalid source subproblem time limit")
        effective = max(0.0, min(remaining, float(requested)) if requested is not None else remaining)
        row = {"kind": kind, "requested_time_limit_s": requested, "remaining_total_s": max(0.0, remaining),
               "effective_time_limit_s": effective, "native_binding": binding, "subproblem_called": False,
               "source_scope": "source_verification_subproblem", "outcome": "unknown"}
        ledger.append(row)
        if remaining <= 0:
            result = expired_result()
        else:
            options["time_limit"] = effective
            kwargs["options"] = options
            real_args, real_kwargs = tuple(map(_unwrap, args)), _unwrap(kwargs)
            evidence = {"args": _fingerprint(real_args),
                        "kwargs": _fingerprint({key: value for key, value in real_kwargs.items() if key != "options"})}
            row["mathematical_inputs"] = evidence
            row["mathematical_input_sha256"] = hashlib.sha256(
                json.dumps(evidence, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
            implementation = (linprog_impl or optimize.linprog) if kind == "linprog" else (milp_impl or optimize.milp)
            # In fixture mode a missing implementation must not fall through to
            # a real optimizer during a test.
            if fake and ((kind == "linprog" and linprog_impl is None) or (kind == "milp" and milp_impl is None)):
                raise NumericalCheckerError("fixture must explicitly supply the requested numerical operation")
            row["subproblem_called"] = True
            try:
                result = implementation(*real_args, **real_kwargs)
            except Exception as exc:
                row.update(outcome="unknown", error=type(exc).__name__ + ": " + str(exc)[:500],
                           elapsed_s=max(0.0, clock() - before))
                raise
        after = clock()
        status, success = getattr(result, "status", None), getattr(result, "success", False)
        if hasattr(status, "item"):
            status = status.item()
        outcome = "optimal_or_feasible" if bool(success) else "infeasible" if status == 2 else "unknown"
        row.update(status=status, success=bool(success), message=str(getattr(result, "message", ""))[:1000],
                   elapsed_s=max(0.0, after - before), total_elapsed_s=max(0.0, after - started), outcome=outcome,
                   total_deadline_exceeded=after - started > float(total_time_limit_s))
        if row["total_deadline_exceeded"]:
            row["outcome"] = "unknown"
        fun = getattr(result, "fun", None)
        if hasattr(fun, "item"):
            fun = fun.item()
        row["objective"] = float(fun) if type(fun) in (int, float) and math.isfinite(fun) else None
        vector = getattr(result, "x", None)
        row["primal_witness"] = None if vector is None else _fingerprint(vector)
        gap, bound = getattr(result, "mip_gap", None), getattr(result, "mip_dual_bound", None)
        row["solver_reported_gap"] = float(gap) if gap is not None and math.isfinite(float(gap)) else None
        row["solver_reported_bound"] = float(bound) if bound is not None and math.isfinite(float(bound)) else None
        row["proof_scope"] = "Pinned mathematical-input and primal-vector digests plus native solver status; not an independent global optimality certificate"
        return _OptimizeResult(result)

    def coo_matrix(*args, **kwargs):
        if "dtype" in kwargs:
            kwargs["dtype"] = _dtype(kwargs["dtype"])
        result = sparse.coo_matrix(*map(_unwrap, args), **_unwrap(kwargs))
        if result.nnz > 5_000_000 or max(result.shape, default=0) > 2_000_000:
            raise NumericalCheckerError("source sparse checker construction exceeds explicit resource bound")
        return _SparseMatrix(result)

    modules = {
        "scipy.optimize": SafeObject({
            "linprog": SafeCallable(lambda *a, **k: solve("linprog", *a, **k), name="source.linprog"),
            "milp": SafeCallable(lambda *a, **k: solve("milp", *a, **k), name="source.milp"),
            "Bounds": SafeCallable(lambda *a, **k: _NumericContainer(optimize.Bounds(*map(_unwrap, a), **_unwrap(k))), name="source.Bounds"),
            "LinearConstraint": SafeCallable(lambda *a, **k: _NumericContainer(optimize.LinearConstraint(*map(_unwrap, a), **_unwrap(k))), name="source.LinearConstraint"),
        }),
        "scipy.sparse": SafeObject({"coo_matrix": SafeCallable(coo_matrix, name="source.coo_matrix")}),
    }
    bindings = {"numerical_source_checker_enabled": enable_solves,
                "numerical_source_checker_total_deadline_s": total_time_limit_s,
                "numerical_source_checker_native_binding": binding}
    return NumericalCheckerSession(modules, ledger, bindings, started, clock,
                                   None if total_time_limit_s is None else float(total_time_limit_s), enable_solves)
