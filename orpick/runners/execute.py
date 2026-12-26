"""In-process execution: run a Recipe on an Instance, return an Observation.

Dispatches on paradigm:
  * mip  -> pywraplp solver (SCIP/CBC/HIGHS/GLOP) with a time limit
  * cp   -> CP-SAT with a solution callback that records the incumbent trajectory
  * graph/heuristic -> a Python procedure with a wall-clock budget

The objective reported by the solver (`z`) is kept as-is; the *independent* re-check uses
the family evaluator (orpick.families) and is attached in `certificate["independent"]`.
Verifiers (orpick.verifiers) compare the two — a mismatch is a danger signal, not patched.
"""
from __future__ import annotations

import math
import os
import resource
import sys
import time
from typing import List, Optional

from ..core.types import (ErrorType, ExitStatus, Instance, Observation, Solution,
                          TraceEvent)
from ..families import get_family
from ..formulations import get_formulation
from ..recipes.recipe import Recipe
from . import events as E


def _peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports kilobytes
    return ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0


def _rel_gap(incumbent: Optional[float], bound: Optional[float], sense_sign: int) -> Optional[float]:
    if incumbent is None or bound is None:
        return None
    if not (math.isfinite(incumbent) and math.isfinite(bound)):
        return None
    denom = max(abs(incumbent), 1e-9)
    # for MIN: gap = (inc - bound)/|inc|; for MAX: (bound - inc)/|inc|
    gap = (incumbent - bound) / denom if sense_sign == 1 else (bound - incumbent) / denom
    return max(0.0, gap)


def solve(recipe: Recipe, inst: Instance, time_limit: float, seed: int = 0) -> Observation:
    """Execute `recipe` on `inst` for at most `time_limit` seconds (in-process)."""
    paradigm = recipe.paradigm
    if paradigm == "mip":
        return _solve_mip(recipe, inst, time_limit, seed)
    if paradigm == "cp":
        return _solve_cp(recipe, inst, time_limit, seed)
    if paradigm in ("heuristic", "graph"):
        return _solve_procedure(recipe, inst, time_limit, seed)
    raise ValueError(f"unknown paradigm '{paradigm}' for recipe {recipe.name}")


def _budget_record(limit, setup, remaining, backend_elapsed=0.0, skipped=False):
    return {"total_limit_s": float(limit), "build_and_setup_s": setup,
            "backend_limit_s": remaining, "backend_call_s": backend_elapsed,
            "backend_skipped": skipped, "clock": "Observation.t includes model build"}


def _exhausted(inst, t0, events, limit):
    elapsed = time.perf_counter() - t0
    events.append(TraceEvent(E.RUN_TERMINATED, elapsed, {"status": "timeout"}))
    obs = _finish(inst, None, ExitStatus.TIMEOUT, None, None, elapsed, events,
                  err=ErrorType.TIMEOUT)
    obs.raw["execution_budget"] = _budget_record(limit, elapsed, 0.0, skipped=True)
    return obs


def _finish(inst, assignment, status, z, bound, t, events, err=ErrorType.NONE,
            budget_time=None):
    """Build an Observation + independent family re-check + danger-aware status."""
    fam = get_family(inst.family)
    sense_sign = inst.sense.sign
    sol = Solution(assignment=assignment or {}, objective=z, status=status, bound=bound)
    cert = {}
    if assignment is not None and status in (ExitStatus.OPTIMAL, ExitStatus.FEASIBLE):
        ev = fam.evaluate(inst, assignment)
        cert["independent"] = {"feasible": ev.feasible, "objective": ev.objective,
                               "violations": ev.violations}
        if not ev.feasible:
            # solver claimed a solution the independent evaluator rejects -> misreport
            err = ErrorType.INFEASIBLE_MISREPORT
    gap = _rel_gap(z, bound, sense_sign)
    if status is ExitStatus.OPTIMAL:
        gap = 0.0
    m = _peak_rss_mb()
    sol.gap = gap
    sol.certificate = cert
    obs = Observation(z=z, g=gap, t=t, m=m, c=0.0, e=err, certificate=cert,
                      status=status, solution=sol, events=events)
    return obs


def _solve_mip(recipe: Recipe, inst: Instance, time_limit: float, seed: int) -> Observation:
    from ortools.linear_solver import pywraplp
    formulation = get_formulation(recipe.formulation)
    t0 = time.perf_counter()
    if recipe.solver in ('CBC', 'HIGHS') and os.environ.get('ORPICK_NATIVE_BUDGET') == '1':
        # The private native bridge reapplies this same absolute deadline after
        # OR-Tools has converted and loaded the model. Missing bridge is a
        # configuration error; never silently fall back to an unadjusted limit.
        import ctypes
        setter = ctypes.CDLL(None).orpick_set_deadline
        setter.argtypes = [ctypes.c_double]
        setter(t0 + float(time_limit))
    events: List[TraceEvent] = [TraceEvent(E.RUN_STARTED, 0.0,
                                           {"recipe": recipe.name, "solver": recipe.solver})]
    built = formulation.build_mip(inst, recipe.solver)
    s = built.solver
    s.SuppressOutput()
    cfg = recipe.config
    specific_parameters = []
    if recipe.solver == "HIGHS":
        specific_parameters.append("output_flag = false")
    if cfg.get("presolve") is False and hasattr(s, "SetSolverSpecificParametersAsString"):
        specific_parameters.append("presolving/maxrounds = 0")
    if cfg.get("solver_parameters"):
        parameters = cfg["solver_parameters"]
        if not isinstance(parameters, str):
            raise ValueError("solver_parameters must be a frozen backend parameter string")
        specific_parameters.append(parameters.replace("{seed}", str(int(seed))))
    if specific_parameters:
        s.SetSolverSpecificParametersAsString("\n".join(specific_parameters))
    if "threads" in cfg:
        s.SetNumThreads(int(cfg["threads"]))
    solve_parameters = None
    if "relative_mip_gap" in cfg:
        gap_limit = float(cfg["relative_mip_gap"])
        if not math.isfinite(gap_limit) or gap_limit < 0:
            raise ValueError("relative_mip_gap must be finite and nonnegative")
        solve_parameters = pywraplp.MPSolverParameters()
        solve_parameters.SetDoubleParam(pywraplp.MPSolverParameters.RELATIVE_MIP_GAP, gap_limit)
    setup = time.perf_counter() - t0
    remaining = max(0.0, float(time_limit) - setup)
    if remaining <= 0:
        return _exhausted(inst, t0, events, time_limit)
    # MPSolver's zero millisecond limit means unlimited, not exhausted.
    s.SetTimeLimit(max(1, int(remaining * 1000)))
    backend_start = time.perf_counter()
    rc = s.Solve() if solve_parameters is None else s.Solve(solve_parameters)
    t = time.perf_counter() - t0
    backend_elapsed = time.perf_counter() - backend_start
    status_map = {
        pywraplp.Solver.OPTIMAL: ExitStatus.OPTIMAL,
        pywraplp.Solver.FEASIBLE: ExitStatus.FEASIBLE,
        pywraplp.Solver.INFEASIBLE: ExitStatus.INFEASIBLE,
        pywraplp.Solver.UNBOUNDED: ExitStatus.UNBOUNDED,
        pywraplp.Solver.ABNORMAL: ExitStatus.ERROR,
        pywraplp.Solver.NOT_SOLVED: ExitStatus.TIMEOUT,
    }
    status = status_map.get(rc, ExitStatus.UNKNOWN)
    native_status = None
    if (recipe.solver == 'HIGHS' and rc == 99 and
            os.environ.get('ORPICK_NATIVE_BUDGET') == '1'):
        # OR-Tools 9.15 leaves UNKNOWN_STATUS (99) on HiGHS kWarning.
        # Use the actual native status, never elapsed time, to classify timeout.
        import ctypes
        native_status = ctypes.CDLL(None).orpick_highs_model_status()
        if native_status == 13:  # HiGHS 1.12: kTimeLimit.
            status = ExitStatus.TIMEOUT
    z = bound = None
    assignment = None
    if status in (ExitStatus.OPTIMAL, ExitStatus.FEASIBLE):
        z = s.Objective().Value()
        extract_started = time.perf_counter() if cfg.get("include_extract_in_budget") else None
        assignment = built.extract()
        if extract_started is not None:
            extraction_s = time.perf_counter() - extract_started
            t = time.perf_counter() - t0
        events.append(TraceEvent(E.INCUMBENT_FOUND, t, {"objective": z}))
    try:
        bound = s.Objective().BestBound()
        events.append(TraceEvent(E.BOUND_UPDATE, t, {"bound": bound}))
    except Exception:
        bound = None
    if status is ExitStatus.OPTIMAL and bound is None:
        bound = z
    events.append(TraceEvent(E.RUN_TERMINATED, t, {"status": status.value}))
    obs = _finish(inst, assignment, status, z, bound, t, events)
    obs.raw["execution_budget"] = _budget_record(time_limit, setup, remaining, backend_elapsed)
    if cfg.get("include_extract_in_budget"):
        obs.raw["execution_budget"]["extraction_and_recovery_s"] = (
            extraction_s if assignment is not None else 0.0)
        obs.raw["execution_budget"]["includes_extraction_and_recovery"] = True
    if native_status is not None:
        obs.raw["execution_budget"]["highs_native_model_status"] = native_status
    return obs


class _CPCallback:
    """Records incumbent trajectory (objective vs time) during CP-SAT search."""

    def __init__(self):
        self.trace = []
        self.t0 = time.perf_counter()


def _solve_cp(recipe: Recipe, inst: Instance, time_limit: float, seed: int) -> Observation:
    from ortools.sat.python import cp_model
    formulation = get_formulation(recipe.formulation)
    t0 = time.perf_counter()
    events: List[TraceEvent] = [TraceEvent(E.RUN_STARTED, 0.0,
                                           {"recipe": recipe.name, "solver": "CPSAT"})]
    built = formulation.build_cp(inst)
    solver = cp_model.CpSolver()
    solver.parameters.random_seed = int(seed)
    if "threads" in recipe.config:
        solver.parameters.num_search_workers = int(recipe.config["threads"])

    captured = {"trace": []}

    class _Cb(cp_model.CpSolverSolutionCallback):
        def __init__(self):
            cp_model.CpSolverSolutionCallback.__init__(self)

        def on_solution_callback(self):
            captured["trace"].append((time.perf_counter() - t0, self.ObjectiveValue()))

    callback = _Cb()
    setup = time.perf_counter() - t0
    remaining = max(0.0, float(time_limit) - setup)
    if remaining <= 0:
        return _exhausted(inst, t0, events, time_limit)
    solver.parameters.max_time_in_seconds = remaining
    backend_start = time.perf_counter()
    rc = solver.Solve(built.model, callback)
    t = time.perf_counter() - t0
    backend_elapsed = time.perf_counter() - backend_start
    status_map = {
        cp_model.OPTIMAL: ExitStatus.OPTIMAL,
        cp_model.FEASIBLE: ExitStatus.FEASIBLE,
        cp_model.INFEASIBLE: ExitStatus.INFEASIBLE,
        cp_model.MODEL_INVALID: ExitStatus.ERROR,
        cp_model.UNKNOWN: ExitStatus.TIMEOUT,
    }
    status = status_map.get(rc, ExitStatus.UNKNOWN)
    z = bound = None
    assignment = None
    if status in (ExitStatus.OPTIMAL, ExitStatus.FEASIBLE):
        z = solver.ObjectiveValue()
        bound = solver.BestObjectiveBound()
        assignment = built.extract(solver)
        for (ts, obj) in captured["trace"]:
            events.append(TraceEvent(E.INCUMBENT_FOUND, ts, {"objective": obj}))
        events.append(TraceEvent(E.BOUND_UPDATE, t, {"bound": bound}))
    if status is ExitStatus.OPTIMAL and bound is None:
        bound = z
    events.append(TraceEvent(E.RUN_TERMINATED, t, {"status": status.value}))
    obs = _finish(inst, assignment, status, z, bound, t, events)
    obs.raw["execution_budget"] = _budget_record(time_limit, setup, remaining, backend_elapsed)
    return obs


def _solve_procedure(recipe: Recipe, inst: Instance, time_limit: float, seed: int) -> Observation:
    formulation = get_formulation(recipe.formulation)
    fam = get_family(inst.family)
    t0 = time.perf_counter()
    events = [TraceEvent(E.RUN_STARTED, 0.0, {"recipe": recipe.name, "solver": "procedure"})]
    setup = time.perf_counter() - t0
    remaining = max(0.0, float(time_limit) - setup)
    if remaining <= 0:
        return _exhausted(inst, t0, events, time_limit)
    backend_start = time.perf_counter()
    assignment = formulation.run_procedure(inst, remaining, seed)
    t = time.perf_counter() - t0
    backend_elapsed = time.perf_counter() - backend_start
    ev = fam.evaluate(inst, assignment)
    if not ev.feasible:
        status = ExitStatus.INFEASIBLE
        z = bound = None
    else:
        z = ev.objective
        if formulation.exact:
            status = ExitStatus.OPTIMAL
            bound = z
        else:
            status = ExitStatus.FEASIBLE
            bound = None
    events.append(TraceEvent(E.INCUMBENT_FOUND, t, {"objective": z}))
    events.append(TraceEvent(E.RUN_TERMINATED, t, {"status": status.value}))
    obs = _finish(inst, assignment, status, z, bound, t, events)
    obs.raw["execution_budget"] = _budget_record(time_limit, setup, remaining, backend_elapsed)
    return obs
