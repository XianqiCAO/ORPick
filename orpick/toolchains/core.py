"""Shared contract for the expanded tool pool, independent of experiment drivers."""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import math
import hashlib
import pickle
import time
from typing import Callable

from ..datasets.source_tasks.frontier_scale import scip_backend as SB
from ..core.diagnostics import emit


class NotApplicable(ValueError):
    pass


@dataclass
class Problem:
    family: str
    ir: dict
    data: dict = field(default_factory=dict)
    # Called on ORIGINAL IR assignments and a recomputed ORIGINAL objective.
    source_check: Callable | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def objective_scale(self):
        # The reviewed batching IR uses exact hundredth weights; the public
        # business objective is weighted tardiness in the original units.
        return self.metadata.get("objective_scale",100 if self.family=="batch" else 1)


@dataclass
class ToolResult:
    tool: str
    status: str
    assignment: dict | None = None
    objective: float | None = None
    bound: float | None = None
    elapsed_s: float = 0.0
    verification: dict = field(default_factory=dict)
    receipt: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)


class Deadline:
    def __init__(self, seconds, *, memory_mb=4096, seed=0):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("time_s must be positive and finite")
        if not math.isfinite(memory_mb) or memory_mb <= 0:
            raise ValueError("memory_mb must be positive and finite")
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError("seed must be a nonnegative int32")
        self.start = time.monotonic()
        self.end = self.start + seconds
        self.memory_mb, self.seed = memory_mb, seed
        self.events = []
        self.parameters = {}
        self.reserve_s = seconds / 6
        self._root = self
        self._view_end = None
        self.phase = 'work'
        self.problem = None
        self._checkpoint = None
        self.delivery_end = None

    def bind_start(self, started):
        seconds = self.end-self.start
        self.start = started
        self.end = started+seconds

    @property
    def hard_end(self):
        root=self._root
        return min(root.end,root.delivery_end) if root.delivery_end is not None else root.end

    @property
    def work_end(self):
        root = self._root
        return min(root.hard_end,self._view_end) if self._view_end is not None else root.hard_end-root.reserve_s

    @property
    def hard_left(self):
        return max(0.0, self.hard_end-time.monotonic())

    @property
    def left(self):
        return max(0.0, self.work_end-time.monotonic())

    def _view(self, end, phase):
        child = object.__new__(Deadline)
        child.__dict__ = dict(self.__dict__)
        child._root = self._root
        child._view_end = min(end, self.hard_end)
        child.phase = phase
        return child

    def child(self, seconds):
        return self._view(min(self.work_end,time.monotonic()+max(0.,seconds)),self.phase)

    def recovery(self):
        return self._view(self.hard_end-self._root.reserve_s/2,'recovery')

    def attach(self, problem):
        root=self._root
        if root.problem is not problem:root.problem=problem;root._checkpoint=None

    def cached(self, problem, values=None, tolerance=1e-5):
        root=self._root;c=root._checkpoint
        if c is None or root.problem is not problem or self.hard_left<=0:return None
        if c['tolerance']!=tolerance:return None
        if values is not None and values!=c['values']:return None
        if _problem_signature(problem)!=c['model_signature']:
            root._checkpoint=None;return None
        return c

    def remember(self, problem, values, check, tolerance=1e-5):
        root=self._root
        # Arbitrary Python callbacks may depend on mutable external state.
        # Reuse verdicts only for the owned, validated public JSON frontends.
        if problem.metadata.get('input_schema')!='orpick-instance-v1':return
        if root.problem is not problem or not check.get('accepted') or self.hard_left<=0:return
        signature=_problem_signature(problem)
        if signature is None or self.hard_left<=0:return
        previous=root._checkpoint
        if previous is not None and previous['model_signature']==signature:
            direction=1 if problem.ir['objective']['sense']=='min' else -1
            if direction*(check['objective']-previous['check']['objective'])>=-1e-8:return
        snapshot=dict(values)
        if self.hard_left<=0:return
        root._checkpoint=dict(values=snapshot,check=deepcopy(check),model_signature=signature,
                              verified_at_s=self.elapsed,tolerance=tolerance)
        from .checkpoints import save_verified_checkpoint
        save_verified_checkpoint(problem,self)

    def policy(self):
        root=self._root
        policy=dict(version='complete-call-reserve-v1',total_s=root.end-root.start,
                    work_deadline_s=root.end-root.reserve_s-root.start,
                    recovery_deadline_s=root.end-root.reserve_s/2-root.start,
                    hard_deadline_s=root.end-root.start,reserve_fraction=1/6,
                    checkpoint_scope='owned JSON frontend; same model/data/checker/tolerance and exact immutable assignment')
        if getattr(root,'time_policy',None)=='shared_global_deadline_v1':
            policy.update(version=root.time_policy,
                reserve_fraction=root.reserve_s/(root.end-root.start),
                verification_return_reserve_s=root.reserve_s,
                shared_execution_end_monotonic_s=root.hard_end)
        if root.delivery_end is not None:
            policy.update(effective_work_deadline_s=root.work_end-root.start,
                effective_recovery_deadline_s=root.recovery().work_end-root.start,
                effective_hard_deadline_s=root.hard_end-root.start,
                outer_delivery_deadline_s=root.delivery_end-root.start)
        return policy

    @property
    def elapsed(self):
        return time.monotonic() - self._root.start


def _problem_signature(problem):
    """Bind a checked vector to the model/data without a second full IR copy.

    Pickle is only written to a hash sink, never loaded. Dict order changes
    conservatively invalidate the cache; mutations must never reuse a verdict.
    """
    digest=hashlib.sha256()
    class Sink:
        def write(self,chunk):digest.update(chunk);return len(chunk)
    try:
        pickle.Pickler(Sink(),protocol=5).dump((problem.family,problem.ir,problem.data,
                                               problem.objective_scale,id(problem.source_check)))
    except (TypeError,AttributeError,pickle.PicklingError,RecursionError):return None
    return digest.hexdigest()


def verify(problem, values, *, tolerance=1e-5, deadline=None):
    """Check the entire original model, then its supplied business checker.

    A matrix-only pass is deliberately distinguishable from source acceptance.
    Missing/extra names, NaNs, bound and integrality failures cannot be accepted.
    """
    if deadline is not None:
        cached=deadline.cached(problem,values,tolerance=tolerance)
        if cached is not None:
            deadline.events.append(dict(kind='verification_cache_hit',at_s=deadline.elapsed))
            from .tasks import observe_verified
            observe_verified(problem,deadline,values,cached['check'])
            return deepcopy(cached['check'])
    errors = []
    def expired():
        return deadline is not None and deadline.hard_left<=max(0.,min(.05,(deadline.end-deadline.start)/100))
    def interrupted():
        return dict(matrix_feasible=False,source_feasible=False,accepted=False,objective=None,
                    errors=['verification_budget_exhausted'],budget_interrupted=True)
    if expired():return interrupted()
    if problem.metadata.get('semantic_scope') == 'original_native_decision_replay':
        objective = values.get('objective_value') if isinstance(values, dict) else None
        if type(objective) not in (int, float) or not math.isfinite(objective):
            source = {'feasible': False, 'objective_matches': False, 'objective_recomputed': None}
        else:
            source = problem.source_check(values, objective)
        accepted = source['feasible'] and source['objective_matches']
        if expired():return interrupted()
        check = dict(matrix_feasible=accepted, source_feasible=accepted, source_check_supplied=True,
                     accepted=accepted, objective=source['objective_recomputed'], source=source,
                     verification_basis='original_native_decision_replay',
                     errors=[] if accepted else ['native_witness_replay_failed'])
        return _record_verification(problem, values, check, deadline, tolerance)
    ir = SB.validate_ir(problem.ir)
    if values is None or set(values) != set(ir["variables"]):
        return dict(matrix_feasible=False, source_feasible=False, accepted=False,
                    objective=None, errors=["original_variable_set_mismatch"])
    for index,(name, v) in enumerate(ir["variables"].items()):
        if index%256==0 and expired():return interrupted()
        x = values[name]
        if not isinstance(x, (int, float)) or not math.isfinite(x):
            errors.append("nonfinite:" + name)
            continue
        if v["lb"] is not None and x < v["lb"] - tolerance:
            errors.append("lower_bound:" + name)
        if v["ub"] is not None and x > v["ub"] + tolerance:
            errors.append("upper_bound:" + name)
        if v["type"] != "continuous" and abs(x - round(x)) > tolerance:
            errors.append("integrality:" + name)
    if errors:
        return dict(matrix_feasible=False, source_feasible=False, accepted=False,
                    objective=None, errors=errors[:20])
    for index,row in enumerate(ir["constraints"]):
        if index%128==0 and expired():return interrupted()
        lhs = SB.evaluate_expression(row["expression"], values)
        rhs = row["rhs"]
        tol = tolerance + 1e-7 * max(abs(lhs), abs(rhs))
        ok = (abs(lhs-rhs) <= tol if row["sense"] == "==" else
              lhs <= rhs+tol if row["sense"] == "<=" else lhs >= rhs-tol)
        if not ok:
            errors.append("row:" + row["name"])
    for row in ir["general_constraints"]:
        if row["kind"] != "indicator":
            raise NotApplicable("expanded tools require explicit rows for general constraints")
        if round(values[row["binvar"]]) == row["active"]:
            lhs = SB.evaluate_expression(row["expression"], values)
            rhs = row["rhs"]
            tol = tolerance + 1e-7 * max(abs(lhs), abs(rhs))
            ok = (abs(lhs-rhs) <= tol if row["sense"] == "==" else
                  lhs <= rhs+tol if row["sense"] == "<=" else lhs >= rhs-tol)
            if not ok:
                errors.append("indicator:" + row["name"])
    z = SB.evaluate_expression(ir["objective"]["expression"], values)
    source = None
    if not errors and problem.source_check is not None:
        if expired():return interrupted()
        source = problem.source_check(values, z)
        if isinstance(source, bool):
            source = dict(feasible=source, objective_matches=source)
    source_ok = bool(source and source.get("feasible") and source.get("objective_matches", True))
    check=dict(matrix_feasible=not errors, source_feasible=source_ok,
                source_check_supplied=problem.source_check is not None,
                accepted=not errors and source_ok, objective=z, source=source,
                errors=errors[:20])
    return _record_verification(problem, values, check, deadline, tolerance)


def _record_verification(problem, values, check, deadline, tolerance):
    if deadline is not None:
        deadline.remember(problem,values,check,tolerance=tolerance)
        from .tasks import observe_verified
        observe_verified(problem,deadline,values,check)
    return check


def finish(tool, problem, deadline, values=None, *, status="unknown", bound=None, receipt=None, errors=None):
    supplied_values=values
    fatal={'backend_error','infeasible','unbounded','not_applicable','invalid_parameters','invalid_input'}
    emit('final_verification_start',tool=tool,candidate_present=values is not None)
    check = verify(problem, values,deadline=deadline if status not in fatal else None) if values is not None else {}
    receipt=dict(receipt or {})
    receipt['budget_policy']=deadline.policy()
    # A valid batch schedule can have slack epigraph tardiness variables.
    # Preserve its physical decisions; normalize only those auxiliaries, then
    # run the unchanged full verifier again within the original hard deadline.
    source=check.get('source') or {}
    if (values is not None and status not in fatal and problem.family=='batch'
            and problem.metadata.get('input_schema')=='orpick-instance-v1'
            and check.get('matrix_feasible') and source.get('feasible')
            and not source.get('objective_matches') and deadline.hard_left>0):
        from ..datasets.batch_v1 import decode
        projected=dict(values)
        for batch in decode(problem.data,values)['batches']:
            for job_id in batch['jobs']:
                job=problem.data['jobs'][job_id-1]
                projected[f't_{job_id-1}']=max(0,batch['start']+job['processing']-job['due'])
        native_auxiliaries={n:values[n] for n in projected if projected[n]!=values[n]}
        if native_auxiliaries:
            receipt['batch_tardiness_projection']=dict(native_auxiliaries=native_auxiliaries,
                original_verification=check,native_status=status,native_bound=bound,
                physical_schedule_unchanged=True)
            values=projected
            supplied_values=values
            check=verify(problem,values,deadline=deadline)
            status,bound='feasible',None
    if values is not None and check and not check.get('accepted'):
        receipt['rejected_candidate_verification']=check
        receipt['rejected_candidate']=dict(assignment=values,verification=check,eligible_for_scoring=False)
    emit('final_verification_end',tool=tool,accepted=bool(check.get('accepted')),
         budget_interrupted=bool(check.get('budget_interrupted')))
    if check.get('budget_interrupted'):status='timeout'
    if values is not None and not check["matrix_feasible"]:
        status, values = ("timeout" if check.get('budget_interrupted') else "invalid_candidate"), None
    if values is not None and problem.source_check is not None and not check["accepted"]:
        status, values = "source_rejected", None
    if values is not None and status in {"backend_error","infeasible","unbounded","not_applicable"}:
        receipt['rejected_backend_candidate']=values
        values,bound=None,None
    if values is not None and status not in ("optimal", "feasible"):
        status = "feasible"
    if values is None and status in {"optimal", "feasible"}:
        status="witness_recovery_failed"
    cached=deadline.cached(problem)
    if cached is not None and status not in fatal:
        direction=1 if problem.ir['objective']['sense']=='min' else -1
        if values is None or not check.get('accepted') or direction*(cached['check']['objective']-check['objective']) < -1e-8:
            receipt['incumbent_reused']=dict(verified_at_s=cached['verified_at_s'],returned_at_s=deadline.elapsed)
            if values is not None:receipt['rejected_current_verification']=check
            values,check=dict(cached['values']),deepcopy(cached['check'])
            status,bound='feasible',None
    scale=problem.objective_scale
    if not isinstance(scale,(int,float)) or not math.isfinite(scale) or scale<=0:
        raise ValueError("objective_scale must be finite and positive")
    if deadline.hard_left<=0:
        if supplied_values is not None and check.get('accepted'):
            receipt['unsubmitted_candidate']=dict(assignment=supplied_values,verification=check,
                reason='hard_deadline_during_verification',at_s=deadline.elapsed)
        status,values="timeout",None
        if bound is not None:receipt['rejected_late_bound']=bound
        bound=None
        errors=[*(errors or []),"total_tool_budget_exhausted_including_build_decode_verify"]
    return ToolResult(tool, status, values, check.get("objective")/scale if values is not None else None,
                      bound/scale if bound is not None else None, deadline.elapsed, check,
                      {"events": deadline.events, "threads": 8,
                       "effective_parameters":deadline.parameters,
                       "model_to_original_objective_scale":scale,
                       "budget_scope": "build+initialization+all_subsolves+decode+verification",
                       "hard_resource_guard_required": True, **receipt}, errors or [])


def finalize_return(result,deadline):
    """The timestamp includes final interface/receipt work; no late success."""
    result.elapsed_s=deadline.elapsed
    if deadline.hard_left<=0:
        if result.assignment is not None:
            result.receipt['unsubmitted_candidate']=dict(assignment=result.assignment,
                verification=result.verification,reason='hard_deadline_at_return',at_s=result.elapsed_s)
        result.assignment=result.objective=result.bound=None
        result.status='timeout'
        marker='total_tool_budget_exhausted_including_build_decode_verify'
        if marker not in result.errors:result.errors.append(marker)
    return result


def as_observation(result, *, peak_memory_mb):
    """Adapt to the existing Agent type; the sole time field is Observation.t."""
    from ..core.types import ErrorType,ExitStatus,Observation,Solution
    if not isinstance(peak_memory_mb,(int,float)) or not math.isfinite(peak_memory_mb) or peak_memory_mb<0:
        raise ValueError('Observation requires the external guard\'s measured peak memory')
    statuses={s.value:s for s in ExitStatus}
    status=statuses.get(result.status,ExitStatus.ERROR if result.errors else ExitStatus.UNKNOWN)
    accepted=bool(result.verification.get('accepted')) and result.assignment is not None
    solution=Solution(assignment=result.assignment or {},objective=result.objective,status=status,bound=result.bound,
                      certificate={'solver_reported_optimal':result.status=='optimal',
                                   'independently_verified_optimality':False,
                                   'source_feasible':accepted}) if result.assignment is not None else None
    error=ErrorType.TIMEOUT if result.status=='timeout' else ErrorType.SEMANTIC if result.status=='source_rejected' else ErrorType.RUNTIME if result.errors else ErrorType.NONE
    return Observation(z=result.objective if accepted else None,g=None,t=result.elapsed_s,
                       m=peak_memory_mb,c=0,e=error,
                       status=status,solution=solution,certificate=solution.certificate if solution else {},
                       raw={'tool':result.tool,'verification':result.verification,'receipt':result.receipt,
                            'errors':result.errors,'memory_measurement_available':peak_memory_mb is not None})


def better(problem, left, right):
    if left is None:
        return False
    if right is None:
        return True
    e = SB.validate_ir(problem.ir)["objective"]
    a, b = (SB.evaluate_expression(e["expression"], v) for v in (left, right))
    return a < b - 1e-8 if e["sense"] == "min" else a > b + 1e-8


def restricted_ir(ir, fixed=None, *, relax=False):
    out = deepcopy(ir)
    for v in out["variables"]:
        if fixed is not None and v["name"] in fixed:
            value = fixed[v["name"]]
            if (v["lb"] is not None and value < v["lb"]-1e-8 or
                    v["ub"] is not None and value > v["ub"]+1e-8):
                raise NotApplicable("fixed decision is outside original bounds: " + v["name"])
            # Values already accepted within the existing bound tolerance must
            # not become illegal importer bounds. Interior values stay exact.
            if v["lb"] is not None and value < v["lb"]:value=v["lb"]
            if v["ub"] is not None and value > v["ub"]:value=v["ub"]
            v["lb"] = v["ub"] = value
        if relax:
            v["type"] = "continuous"
    return out


def row(name, coefficients, sense, rhs, quadratic=None):
    return dict(name=name, sense=sense, rhs=rhs,
                expression=dict(constant=0, linear=dict(coefficients), quadratic=quadratic or []))


def new_ir(name, sense="min"):
    return dict(schema="frontier-symbolic-model-v1", name=name, construction_complete=True,
                variables=[], constraints=[], objective=dict(sense=sense, expression=dict(
                    constant=0, linear={}, quadratic=[])), required_capabilities=["linear"], general_constraints=[])


def var(ir, name, kind="binary", lb=0, ub=1, cost=0):
    ir["variables"].append(dict(name=name, source_name=name, type=kind, lb=lb, ub=ub))
    if cost:
        ir["objective"]["expression"]["linear"][name] = float(cost)
    return name


def scip(ir, deadline, *, seconds=None, profile=None, extra=None,bound_scope=None,verify_original=True,
         original_projector=None,initial_mapper=None):
    """One budgeted subsolve, including model build and extraction."""
    from pyscipopt import Model, SCIP_PARAMEMPHASIS
    allowed = deadline.left if seconds is None else min(deadline.left, seconds)
    if allowed <= 0:
        return dict(assignments=None, solver_reported_optimal=False, raw_status="budget_exhausted")
    receipt = {}

    def factory(name):
        model = Model(name)
        if profile:
            before = model.getParams()
            model.setEmphasis(getattr(SCIP_PARAMEMPHASIS, profile), quiet=True)
            after = model.getParams()
            receipt.update(emphasis=profile, changed_parameters={k: v for k, v in after.items()
                           if before.get(k) != v})
        for key, value in (extra or {}).items():
            model.setParam(key, value)
            if model.getParam(key) != value:
                raise RuntimeError("SCIP parameter readback mismatch: " + key)
        from .tasks import active
        if active(deadline,'F'):
            model.setParam('limits/solutions',1)
            if model.getParam('limits/solutions')!=1:raise RuntimeError('SCIP first solution limit mismatch')
            receipt['task_stop_parameter']={'limits/solutions':1}
        return model
    # The existing backend subtracts build time before optimize; all global
    # resource parameters are applied after the profile, never overwritten by it.
    emit('scip_subsolve_start',allowed_s=allowed)
    from .checkpoints import scip_incumbent_observer
    projection_options={'original_projector':original_projector} if original_projector is not None else {}
    observer=scip_incumbent_observer(deadline._root.problem,deadline,ir,bound_scope,**projection_options) if verify_original else None
    if getattr(deadline._root,'initial_incumbent_ref',None):
        from .transfer import scip_initial_observer
        initial_observer=scip_initial_observer(deadline._root.problem,deadline,ir,initial_mapper)
        if initial_observer is not None:
            progress_observer=observer
            def observer(built):
                initial_observer(built)
                if progress_observer is not None:progress_observer(built)
    live_options={'incumbent_observer':observer} if observer is not None else {}
    problem=deadline._root.problem
    if getattr(deadline._root,'session',None) is not None and problem is not None:
        from .tasks import allowed_bound_scopes,record_bound
        scope=bound_scope or ('full_original' if ir is problem.ir else None)
        tool=getattr(deadline._root,'task_state',{}).get('tool')
        if scope is not None and scope in allowed_bound_scopes(tool):
            def observe_bound(value):
                record_bound(problem,deadline,value,scope=scope,engine='SCIP',
                             origin='live native global dual bound of '+ir['name'])
            live_options['native_bound_observer']=observe_bound
    result = SB.solve(ir, time_limit_s=allowed, memory_limit_mb=deadline.memory_mb,
                      threads=8, seed=deadline.seed, relative_gap=deadline.parameters.get('relative_gap',0),
                      model_factory=factory,**live_options)
    receipt.update(status=result.get("raw_status"), elapsed_s=result.get("observation_t_s"),
                   timing=result.get('timing'),termination=result.get('termination'),
                   candidate_present=result.get('assignments') is not None)
    emit('scip_subsolve_end',status=result.get('raw_status'),timing=result.get('timing'))
    deadline.events.append(receipt)
    problem=deadline._root.problem
    if problem is not None and (ir is problem.ir or bound_scope is not None):
        from .tasks import record_bound
        record_bound(problem,deadline,result.get('reported_bound'),scope=bound_scope or 'full_original',
                     engine='SCIP',origin='native global dual bound of '+ir['name'])
    values=result.get('assignments')
    if (verify_original and problem is not None and problem.metadata.get('input_schema')=='orpick-instance-v1'
            and values is not None and deadline.hard_left>0
            and result.get('raw_status') not in {'backend_error','infeasible','unbounded','not_applicable'}
            and set(values)=={v['name'] for v in problem.ir['variables']}):
        verify(problem,values,deadline=deadline)
    return result


def complete(problem, fixed, deadline, *, seconds=None):
    """Solve ONLY the unfixed original variables; never silently repair a decision."""
    from .tasks import active
    task_delivery=active(deadline,'F') or active(deadline,'C')
    if set(fixed)=={v['name'] for v in problem.ir['variables']}:
        # A complete domain witness needs no optimizer. finish() still checks
        # every original row and the source semantics under the same deadline.
        values=dict(fixed)
    else:
        # For task early stops, check fixed decisions before observing the
        # recovered witness. Other callers retain their existing live path.
        options={'verify_original':False} if task_delivery else {}
        r = scip(restricted_ir(problem.ir, fixed), deadline.recovery(), seconds=seconds,**options)
        values = r.get("assignments")
        if values is not None and any(abs(values[n]-v) > 1e-5 for n, v in fixed.items()):
            raise RuntimeError("completion changed a fixed domain decision")
    if values is not None and task_delivery:
        verify(problem,values,deadline=deadline)
    return values
