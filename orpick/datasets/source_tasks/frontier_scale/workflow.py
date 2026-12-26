"""Budgeted numerical sessions for safely interpreted source workflows.

This module does not execute source text or implement an optimizer. A trusted
provider solves each explicitly supplied model. All calls share one task clock;
missing primal, LP dual or reduced-cost evidence is never replaced with zeros.
Session completion alone does not certify the full source task, especially for
column generation, callbacks, Pareto output, or bilevel optimality contracts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Protocol


class WorkflowError(ValueError):
    # A broad except in a reference algorithm must not hide an unsupported
    # capability, corrupted snapshot, or exhausted whole-task budget.
    __frontier_fatal__ = True


class WorkflowUnsupported(WorkflowError):
    pass


class WorkflowBudgetExceeded(WorkflowError):
    pass


class WorkflowEvidenceUnavailable(WorkflowError):
    pass


def _number(value: Any, label: str, *, optional: bool = False) -> float | None:
    if optional and value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise WorkflowError(f"{label} must be a finite real number")
    return float(value)


def _digest(value: Any) -> str:
    try:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise WorkflowError("workflow model/evidence must be finite JSON data") from exc
    return hashlib.sha256(payload).hexdigest()


def _identity(ir: Mapping[str, Any]) -> tuple[str, set[str], set[str]]:
    if not isinstance(ir, Mapping):
        raise WorkflowError("model IR must be a mapping")
    variables, constraints = ir.get("variables"), ir.get("constraints")
    if not isinstance(variables, list) or not isinstance(constraints, list):
        raise WorkflowError("model IR needs explicit variable and constraint lists")
    def names(rows, label):
        result = []
        for row in rows:
            if not isinstance(row, Mapping) or not isinstance(row.get("name"), str) or not row["name"]:
                raise WorkflowError(f"{label} must retain canonical names")
            result.append(row["name"])
        if len(set(result)) != len(result):
            raise WorkflowError(f"{label} canonical names must be unique")
        return set(result)
    return _digest(ir), names(variables, "variables"), names(constraints, "constraints")


def _vector(value, names, label, *, required=False):
    if value is None:
        if required:
            raise WorkflowEvidenceUnavailable(f"provider did not supply {label}")
        return None
    if not isinstance(value, Mapping) or set(value) != names:
        raise WorkflowError(f"{label} must contain exactly this model's canonical identities")
    return {name: _number(v, f"{label}[{name}]") for name, v in value.items()}


@dataclass(frozen=True)
class SolveRequirements:
    primal: bool = False
    duals: bool = False
    reduced_costs: bool = False
    callback: bool = False

    def features(self) -> frozenset[str]:
        return frozenset(name for name in ("primal", "duals", "reduced_costs", "callback")
                         if getattr(self, name))


@dataclass(frozen=True)
class SolveSnapshot:
    status: str
    values: Mapping[str, float] | None = None
    objective: float | None = None
    bound: float | None = None
    gap: float | None = None
    duals: Mapping[str, float] | None = None
    reduced_costs: Mapping[str, float] | None = None
    duals_valid: bool = False
    reduced_costs_valid: bool = False
    raw_status: str | int | None = None
    reported_objective: float | None = None
    runtime_s: float | None = None
    evidence: Mapping[str, Any] = field(default_factory=dict)
    node_count: int | None = None

    def value(self, name: str) -> float:
        if self.values is None or name not in self.values:
            raise WorkflowEvidenceUnavailable(f"no primal value supplied for {name}")
        return self.values[name]

    def dual(self, name: str) -> float:
        if not self.duals_valid or self.duals is None or name not in self.duals:
            raise WorkflowEvidenceUnavailable(f"no valid LP dual supplied for {name}")
        return self.duals[name]

    def reduced_cost(self, name: str) -> float:
        if not self.reduced_costs_valid or self.reduced_costs is None or name not in self.reduced_costs:
            raise WorkflowEvidenceUnavailable(f"no valid reduced cost supplied for {name}")
        return self.reduced_costs[name]

    def as_symbolic_mapping(self) -> dict:
        # Status is an explicit normalized source-compatibility code; the native
        # status remains available and is not turned into an optimality proof.
        status = source_status_code(self.status)
        return {"status": status, "compat_status": status, "native_status": self.raw_status,
                "native_solver_reported_optimal": self.status == "optimal",
                "status_translation_receipt": {"normalized_status": self.status,
                    "source_status_code": status,
                    "scope": ("configured-gap completion for source extraction; not an independent exact optimality certificate"
                              if self.status == "gaplimit" else "native termination translated for source API compatibility")},
                "values": None if self.values is None else dict(self.values),
                "objective": self.objective, "bound": self.bound, "gap": self.gap,
                "reported_objective": self.reported_objective,
                "duals": dict(self.duals) if self.duals_valid and self.duals is not None else None,
                "reduced_costs": dict(self.reduced_costs) if self.reduced_costs_valid and self.reduced_costs is not None else None,
                "runtime": self.runtime_s, "node_count": self.node_count,
                "sol_count": int(self.values is not None)}


def source_status_code(status: str) -> int:
    codes = {"loaded": 1, "optimal": 2, "infeasible": 3, "inforunbd": 4,
             "unbounded": 5, "cutoff": 6, "iterationlimit": 7, "nodelimit": 8,
             "timelimit": 9, "time_limit": 9, "build_time_limit": 9, "solutionlimit": 10,
             "sollimit": 10, "bestsollimit": 10,
             "interrupted": 11, "userinterrupt": 11, "numeric": 12, "suboptimal": 13,
             "feasible": 13, "gaplimit": 2, "userobjlimit": 15,
             "worklimit": 16, "memlimit": 17, "memorylimit": 17}
    if status not in codes:
        raise WorkflowUnsupported(f"no audited source status mapping for {status!r}")
    return codes[status]


class SolveProvider(Protocol):
    capabilities: frozenset[str]

    def solve(self, ir: Mapping[str, Any], *, time_limit_s: float,
              requirements: SolveRequirements, call_context: Mapping[str, Any]) -> SolveSnapshot:
        ...


def _snapshot(value, variables, constraints, requirements):
    if isinstance(value, Mapping):
        allowed = set(SolveSnapshot.__dataclass_fields__)
        if set(value) - allowed:
            raise WorkflowError("provider snapshot contains unknown fields; use an explicit adapter")
        value = SolveSnapshot(**value)
    if not isinstance(value, SolveSnapshot) or not isinstance(value.status, str):
        raise WorkflowError("provider must return an explicit SolveSnapshot")
    source_status_code(value.status)
    if type(value.duals_valid) is not bool or type(value.reduced_costs_valid) is not bool:
        raise WorkflowError("provider validity flags must be booleans")
    if value.duals is not None and not value.duals_valid:
        raise WorkflowError("provider supplied duals without valid LP dual evidence")
    if value.reduced_costs is not None and not value.reduced_costs_valid:
        raise WorkflowError("provider supplied reduced costs without validity evidence")
    if requirements.duals and not value.duals_valid:
        raise WorkflowEvidenceUnavailable("this call requires valid LP dual evidence")
    if requirements.reduced_costs and not value.reduced_costs_valid:
        raise WorkflowEvidenceUnavailable("this call requires valid reduced-cost evidence")
    primal = _vector(value.values, variables, "primal values", required=requirements.primal)
    duals = _vector(value.duals, constraints, "row duals", required=requirements.duals)
    reduced = _vector(value.reduced_costs, variables, "reduced costs", required=requirements.reduced_costs)
    objective = _number(value.objective, "original model objective", optional=True)
    if primal is not None and objective is None:
        raise WorkflowError("a supplied primal requires the original model objective")
    if primal is None and objective is not None:
        raise WorkflowError("an incumbent objective requires an actual primal assignment")
    if value.status == "infeasible" and primal is not None:
        raise WorkflowError("infeasible status contradicts supplied primal assignment")
    runtime = _number(value.runtime_s, "provider runtime", optional=True)
    gap = _number(value.gap, "reported gap", optional=True)
    if (runtime is not None and runtime < 0) or (gap is not None and gap < 0):
        raise WorkflowError("runtime and reported gap must be nonnegative")
    node_count = value.node_count
    if node_count is not None:
        if isinstance(node_count, bool) or not isinstance(node_count, Integral) or node_count < 0:
            raise WorkflowError("native node count must be a nonnegative integer or unavailable")
        node_count = int(node_count)
    _digest(value.evidence)
    return SolveSnapshot(value.status, primal, objective,
        _number(value.bound, "reported bound", optional=True), gap, duals, reduced,
        value.duals_valid, value.reduced_costs_valid, value.raw_status,
        _number(value.reported_objective, "reported objective", optional=True), runtime,
        dict(value.evidence), node_count)


class WorkflowSession:
    """One global numerical clock for all models and all pricing iterations."""

    def __init__(self, provider: SolveProvider, budget_s: float, *,
                 terminal_grace_s: float = 0.0, max_calls: int = 10000,
                 clock: Callable[[], float] = time.monotonic, hierarchy: str = "single_level"):
        self.provider, self.clock = provider, clock
        self.budget_s = _number(budget_s, "task budget")
        self.terminal_grace_s = _number(terminal_grace_s, "terminal grace")
        if self.budget_s <= 0 or self.terminal_grace_s < 0:
            raise WorkflowError("task budget must be positive and terminal grace nonnegative")
        if type(max_calls) is not int or max_calls < 1:
            raise WorkflowError("max_calls must be a positive integer")
        if hierarchy not in ("single_level", "bilevel"):
            raise WorkflowUnsupported("unknown task hierarchy")
        capabilities = getattr(provider, "capabilities", None)
        if not isinstance(capabilities, (set, frozenset)) or not capabilities <= {"primal", "duals", "reduced_costs", "callback"}:
            raise WorkflowError("trusted provider must declare explicit capabilities")
        self.capabilities, self.max_calls, self.hierarchy = frozenset(capabilities), max_calls, hierarchy
        self._last_clock = _number(clock(), "clock")
        self.started = self._last_clock
        self.ledger: list[dict] = []
        self.last_snapshot: SolveSnapshot | None = None

    def elapsed_s(self) -> float:
        now = _number(self.clock(), "clock")
        if now < self._last_clock:
            raise WorkflowError("workflow clock moved backwards")
        self._last_clock = now
        return now - self.started

    def remaining_s(self) -> float:
        return max(0.0, self.budget_s - self.elapsed_s())

    def optimize(self, ir: Mapping[str, Any], *, model_key: str = "model",
                 requested_time_limit_s: float | None = None,
                 requirements: SolveRequirements | None = None,
                 callback_context: Any = None) -> SolveSnapshot:
        requirements = requirements or SolveRequirements()
        if not isinstance(requirements, SolveRequirements):
            raise WorkflowError("explicit SolveRequirements required")
        missing = requirements.features() - self.capabilities
        if missing:
            raise WorkflowUnsupported("provider lacks required capabilities: " + ", ".join(sorted(missing)))
        if callback_context is not None and not requirements.callback:
            raise WorkflowUnsupported("callback state requires an explicitly capable provider")
        if not isinstance(model_key, str) or not model_key:
            raise WorkflowError("model_key must be a nonempty string")
        if len(self.ledger) >= self.max_calls:
            raise WorkflowBudgetExceeded("workflow exceeded explicit model-call limit")
        identity, variable_names, constraint_names = _identity(ir)
        elapsed = self.elapsed_s()
        remaining = self.budget_s - elapsed
        if remaining <= 0:
            raise WorkflowBudgetExceeded("global task budget exhausted; no new model call allowed")
        requested = _number(requested_time_limit_s, "requested model time", optional=True)
        if requested is not None and requested <= 0:
            raise WorkflowBudgetExceeded("model requests no positive remaining solve time")
        granted = remaining if requested is None else min(remaining, requested)
        record = {"call_index": len(self.ledger), "model_key": model_key,
                  "model_sha256": identity, "variable_count": len(variable_names),
                  "constraint_count": len(constraint_names), "started_elapsed_s": elapsed,
                  "remaining_before_call_s": remaining, "requested_time_limit_s": requested,
                  "granted_time_limit_s": granted, "requirements": sorted(requirements.features()),
                  "state": "RUNNING"}
        self.ledger.append(record)
        # Never expose a stale candidate from the preceding master/pricing model.
        self.last_snapshot = None
        try:
            context = {"call_index": record["call_index"], "model_key": model_key,
                       "task_budget_s": self.budget_s,
                       "task_deadline_monotonic": self.started + self.budget_s,
                       "hard_deadline_monotonic": self.started + self.budget_s + self.terminal_grace_s,
                       "hierarchy": self.hierarchy, "callback_context": callback_context}
            value = self.provider.solve(ir, time_limit_s=granted,
                                        requirements=requirements, call_context=context)
            if _identity(ir)[0] != identity:
                raise WorkflowError("provider mutated the supplied model IR")
            snapshot = _snapshot(value, variable_names, constraint_names, requirements)
            finished = self.elapsed_s()
            self.last_snapshot = snapshot
            record.update(state="COMPLETED", finished_elapsed_s=finished,
                          elapsed_s=finished - elapsed, native_status=snapshot.raw_status,
                          status=snapshot.status, primal_available=snapshot.values is not None,
                          compat_status=source_status_code(snapshot.status),
                          native_solver_reported_optimal=snapshot.status == "optimal",
                          duals_valid=snapshot.duals_valid, reduced_costs_valid=snapshot.reduced_costs_valid,
                          objective=snapshot.objective, bound=snapshot.bound, gap=snapshot.gap,
                          reported_objective=snapshot.reported_objective, node_count=snapshot.node_count,
                          evidence_sha256=_digest(snapshot.evidence),
                          nominal_overrun_s=max(0.0, finished - self.budget_s),
                          within_hard_deadline=finished <= self.budget_s + self.terminal_grace_s)
            if not record["within_hard_deadline"]:
                record["state"] = "LATE_RESULT_RETAINED"
                raise WorkflowBudgetExceeded("provider returned after the whole-task hard deadline")
            return snapshot
        except Exception as exc:
            record.setdefault("finished_elapsed_s", self.elapsed_s())
            if record["state"] == "RUNNING":
                record["state"] = "FAILED"
            record.update(error_type=type(exc).__name__, error=str(exc))
            raise

    def summary(self, *, source_execution_completed: bool) -> dict:
        if type(source_execution_completed) is not bool:
            raise WorkflowError("source execution completion must be explicitly declared")
        elapsed = self.elapsed_s()
        return {"schema": "frontier-workflow-session-v1", "task_budget_s": self.budget_s,
                "terminal_grace_s": self.terminal_grace_s, "elapsed_s": elapsed,
                "within_nominal_budget": elapsed <= self.budget_s,
                "within_hard_deadline": elapsed <= self.budget_s + self.terminal_grace_s,
                "source_execution_completed": source_execution_completed,
                "model_calls": len(self.ledger), "ledger": [dict(row) for row in self.ledger],
                "hierarchy": self.hierarchy, "source_task_semantics_certified": False,
                "ready_for_comparison": False,
                "scope": "Numerical session evidence only; independent source output/checker and complete workflow semantics remain required",
                "bilevel_note": ("Ordinary model calls do not certify a lower-level optimum or bilevel feasibility"
                                 if self.hierarchy == "bilevel" else None)}


def make_solve_handler(session: WorkflowSession, *, ir_exporter=None,
                       requirements: SolveRequirements | None = None):
    """Connect a trusted symbolic Model.optimize to the shared task session.

    The symbolic model owns application of the returned mapping and must erase
    old X/Pi/RC fields before applying a new snapshot. Unknown callback arguments
    are rejected; a dedicated callback provider must construct an explicit handler.
    """
    if not isinstance(session, WorkflowSession):
        raise WorkflowError("a WorkflowSession is required")
    def handler(model, *args, **kwargs):
        if args or kwargs:
            raise WorkflowUnsupported("callback/optimize arguments require the dedicated audited callback bridge")
        if ir_exporter is None:
            export = getattr(model, "to_ir", None)
            if not callable(export):
                raise WorkflowUnsupported("symbolic model must expose explicit to_ir()")
            ir = export()
        else:
            ir = ir_exporter(model)
        params = getattr(model, "parameters", None)
        if params is None:
            params = getattr(model, "params", None)
        requested = params.get("TimeLimit") if isinstance(params, Mapping) else None
        snapshot = session.optimize(ir, model_key=str(getattr(model, "name", "model")),
                                    requested_time_limit_s=requested, requirements=requirements)
        return snapshot.as_symbolic_mapping()
    return handler


class ScipWorkflowProvider:
    """Explicit adapter for the companion primal SCIP bridge; no fake LP duals."""

    capabilities = frozenset({"primal"})

    def __init__(self, *, memory_limit_mb: float, threads: int = 1, seed: int = 0,
                 relative_gap: float = 1e-4, solve_function=None):
        self.options = {"memory_limit_mb": memory_limit_mb, "threads": threads,
                        "seed": seed, "relative_gap": relative_gap}
        self.solve_function = solve_function

    def solve(self, ir, *, time_limit_s, requirements, call_context):
        if requirements.features() - self.capabilities:
            raise WorkflowUnsupported("SCIP workflow adapter currently supplies primal evidence only")
        if self.solve_function is None:
            from .scip_backend import solve
        else:
            solve = self.solve_function
        result = solve(ir, time_limit_s=time_limit_s, **self.options)
        status = result.get("raw_status")
        if not isinstance(status, str):
            raise WorkflowError("SCIP bridge must preserve the native status")
        # ObjVal must describe f(x) in this original IR. A lifted quadratic
        # auxiliary objective is retained separately and never sent as ObjVal.
        # The bridge returns assignments only when it actually extracts a solution.
        return SolveSnapshot(status=status, raw_status=status,
            values=result.get("assignments"), objective=result.get("original_objective"),
            reported_objective=result.get("reported_objective"), bound=result.get("reported_bound"),
            gap=result.get("reported_gap"), runtime_s=result.get("observation_t_s"),
            node_count=result.get("node_count"),
            evidence={"provider": "PySCIPOpt", "capability_scope": "primal_only",
                      "call_context": {k: v for k, v in call_context.items() if k != "callback_context"},
                      "bridge_budget_receipt": result.get("budget", result.get("budget_receipt")),
                      "bridge_diagnostics": {key: result[key] for key in (
                          "ir_sha256", "versions", "reformulation", "termination", "errors", "native_queries", "solver_reported_optimal", "node_count_scope")
                          if key in result}})


class HighsWorkflowProvider:
    """Named LP duals from the native sparse bridge, with original row order."""

    capabilities = frozenset({"primal", "duals", "reduced_costs"})

    def __init__(self, log_directory, *, seed=0, relative_gap=1e-4, solve_function=None,
                 native_status_codes=None):
        self.log_directory = Path(log_directory)
        self.seed, self.relative_gap, self.solve_function = seed, relative_gap, solve_function
        self.native_status_codes = native_status_codes

    def solve(self, ir, *, time_limit_s, requirements, call_context):
        if requirements.callback:
            raise WorkflowUnsupported("HiGHS workflow bridge does not implement lazy callbacks")
        if (requirements.duals or requirements.reduced_costs) and any(
                variable.get("type") != "continuous" for variable in ir["variables"]):
            raise WorkflowUnsupported("LP dual consumption is not supplied by a MIP solve")
        if self.solve_function is None:
            from .highs_sparse import solve_ir
        else:
            solve_ir = self.solve_function
        call_index = call_context["call_index"]
        if type(call_index) is not int or call_index < 0:
            raise WorkflowError("explicit session call identity required")
        result = solve_ir(ir, time_limit_s=time_limit_s,
            deadline_monotonic=call_context["task_deadline_monotonic"],
            log_path=self.log_directory / f"model-{call_index:05d}.log",
            seed=self.seed, relative_gap=self.relative_gap)
        variables = [v["name"] for v in ir["variables"]]
        constraints = [r["name"] for r in ir["constraints"]]
        if (result.metadata.get("canonical_variable_order") != variables or
                result.metadata.get("canonical_constraint_order") != constraints):
            raise WorkflowError("HiGHS result ordering does not bind this symbolic model")

        def named(array, names, label):
            if array is None:
                return None
            try:
                if len(array) != len(names):
                    raise WorkflowError(f"incomplete native {label} vector")
                return {name: _number(value, f"native {label}") for name, value in zip(names, array)}
            except TypeError as exc:
                raise WorkflowError(f"native {label} must be a finite vector") from exc

        status = {"timeout": "timelimit", "unbounded_or_infeasible": "inforunbd",
                  "native_memory_limit": "memlimit", "budget_exhausted_before_build": "build_time_limit",
                  "budget_exhausted_before_solve": "build_time_limit"}.get(result.status, result.status)
        # The sparse bridge's candidate status is intentionally broad. Recover
        # the actual termination reason so TIME_LIMIT + incumbent source branches
        # do not discard a legitimate candidate solely because of API translation.
        if result.status == "feasible" and result.native_model_status_code is not None:
            codes = self.native_status_codes
            if codes is None:
                # Reuse the backend's first-load gateway. Under the accepted
                # Linux/v5 bridge this establishes/validates isolation before
                # even metadata reads; ordinary highspy pre-import is unsafe.
                from .native_runtime import import_highspy_isolated, legacy_bridge_active
                if legacy_bridge_active():
                    highspy = import_highspy_isolated()
                else:
                    from .highs_sparse import _module
                    highspy = _module()
                names = {"kTimeLimit": "timelimit", "kIterationLimit": "iterationlimit",
                         "kSolutionLimit": "solutionlimit", "kObjectiveBound": "userobjlimit",
                         "kObjectiveTarget": "userobjlimit", "kInterrupt": "interrupted",
                         "kMemoryLimit": "memlimit"}
                codes = {int(getattr(highspy.HighsModelStatus, name)): normalized
                         for name, normalized in names.items() if hasattr(highspy.HighsModelStatus, name)}
            status = codes.get(result.native_model_status_code, status)
        dual_valid = result.dual_available is True
        if type(result.dual_available) is not bool:
            raise WorkflowError("HiGHS dual availability must be an explicit boolean")
        if not dual_valid and (result.row_duals is not None or result.column_duals is not None):
            raise WorkflowError("HiGHS supplied dual arrays without native validity")
        return SolveSnapshot(status=status, raw_status=result.native_model_status,
            values=named(result.assignment, variables, "primal"), objective=result.matrix_objective,
            reported_objective=result.reported_objective, bound=result.reported_bound,
            gap=result.reported_gap, duals=named(result.row_duals, constraints, "row dual"),
            reduced_costs=named(result.column_duals, variables, "column dual"),
            duals_valid=dual_valid, reduced_costs_valid=dual_valid,
            runtime_s=result.observation_t_s,
            node_count=getattr(result, "node_count", None),
            evidence={"provider": "highspy", "native_model_status_code": result.native_model_status_code,
                      "native_run_status": result.native_run_status,
                      "capability_scope": "native complete LP duals only, no MIP surrogate",
                      "metadata": result.metadata})


def run_source_workflow(source: str | bytes, instance: Mapping[str, Any], *, source_sha: str,
                        provider: SolveProvider, budget_s: float, entry: str = "main",
                        entry_kwargs: Mapping[str, Any] | None = None,
                        terminal_grace_s: float = 0.0, hierarchy: str = "single_level",
                        requirements: SolveRequirements | None = None,
                        interpreter_limits=None, symbolic_limits=None,
                        max_array_elements: int = 2_000_000,
                        max_input_bytes: int = 64 * 1024 * 1024,
                        clock: Callable[[], float] = time.monotonic) -> dict:
    """Interpret a full, explicitly chosen source function with trusted solves.

    Unlike static capture this does not stop at the first optimize. Only the
    companion restricted interpreter and bound virtual JSON I/O are used. The
    returned candidate still needs the independent source checker; it does not
    establish column completeness, Pareto completeness, or lower-level optimality.
    """
    from .ast_runtime import Interpreter, Limits, SafeCallable, SafeObject
    from .capture import make_capabilities
    from .symbolic import GurobiAPI, SymbolicLimits

    session = WorkflowSession(provider, budget_s, terminal_grace_s=terminal_grace_s,
                              clock=clock, hierarchy=hierarchy)
    raw = source.encode() if isinstance(source, str) else source
    if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != source_sha:
        raise WorkflowError("workflow source must match its exact approved SHA-256")
    if not isinstance(instance, Mapping):
        raise WorkflowError("workflow input must be a bound mathematical JSON mapping")
    input_sha = _digest(instance)
    input_ordered_sha = hashlib.sha256(json.dumps(instance, sort_keys=False, ensure_ascii=False,
        allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    api = GurobiAPI(limits=symbolic_limits or SymbolicLimits(),
                    solve_handler=make_solve_handler(session, requirements=requirements))
    capabilities, virtual = make_capabilities(instance, time_limit=budget_s, api=api,
                                             max_array_elements=max_array_elements,
                                             max_input_bytes=max_input_bytes)
    capabilities["_GUROBI_CODE_START_TIME"] = time.time()
    # A source CLI may derive output labels with os.path. These string-only
    # operations do not grant host filesystem access; open still binds two exact
    # virtual JSON paths and refuses reference or auxiliary files.
    import posixpath
    path_api = {name: SafeCallable(getattr(posixpath, name), name="virtual-path." + name)
                for name in ("dirname", "basename", "join", "split", "splitext", "normpath")}
    path_api["abspath"] = SafeCallable(lambda value: posixpath.normpath(
        "/__frontier_virtual__/" + str(value).lstrip("/")), name="virtual-path.abspath")
    capabilities["os"] = SafeObject({"path": SafeObject(path_api)})
    allowed_imports = {name: capabilities[key] for name, key in (
        ("gurobipy", "gurobipy"), ("numpy", "np"), ("math", "math"),
        ("json", "json"), ("time", "time"), ("argparse", "argparse"), ("os", "os"))}
    source_return, candidate, error = None, None, None
    completed = False
    try:
        interpreter = Interpreter(capabilities=capabilities,
            limits=interpreter_limits or Limits(), allowed_imports=allowed_imports).load(raw.decode("utf-8-sig"))
        virtual.interpreter = interpreter
        source_return = interpreter.call(entry, **dict(entry_kwargs or {}))
        completed = True
        if virtual.output_path in virtual.outputs:
            payload = virtual.outputs[virtual.output_path]
            if len(payload.encode()) > max_input_bytes:
                raise WorkflowError("source candidate exceeds explicit output-byte limit")
            candidate = json.loads(payload)
            _digest(candidate)
        elif isinstance(source_return, Mapping):
            # This is a function return, not an invented serialization contract.
            candidate = json.loads(json.dumps(source_return, allow_nan=False))
            _digest(candidate)
    except Exception as exc:
        completed = False
        error = {"type": type(exc).__name__, "detail": str(exc)}
    evidence = session.summary(source_execution_completed=completed)
    return {"schema": "frontier-source-workflow-execution-v1", "candidate": candidate,
            "source_return_is_mapping": isinstance(source_return, Mapping),
            "error": error, "workflow": evidence,
            "source_code_sha256": source_sha, "input_semantic_sha256": input_sha,
            "input_ordered_json_sha256": input_ordered_sha,
            "source_entry": entry, "source_AST_interpreted": True,
            "upstream_python_module_imported_or_exec_called": False,
            "virtual_io_events": list(virtual.io_events),
            "source_checker_passed": None, "ready_for_comparison": False}
