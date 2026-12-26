"""Verified original-space checkpoints from one continuing recipe execution."""
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid

from .artifacts import save_result, sha, write_json


def enabled(deadline):
    root = deadline._root
    return (getattr(root, 'time_policy', None) == 'shared_global_deadline_v1'
            and getattr(getattr(root, 'task', None), 'kind', None) in {'Q', 'C'}
            and bool(os.environ.get('ORPICK_TOOL_ARTIFACT_DIR')))


def save_verified_checkpoint(problem, deadline):
    try:
        _save_verified_checkpoint(problem, deadline)
    except Exception as exc:
        from ..core.diagnostics import emit
        emit('verified_checkpoint_write_error', error_type=type(exc).__name__,message=str(exc)[:300])


def _save_verified_checkpoint(problem, deadline):
    if not enabled(deadline) or deadline.hard_left <= 0:
        return
    root = deadline._root
    now = time.monotonic()
    if now - getattr(root, '_checkpoint_emitted_at', -math.inf) < 1.:
        return
    cached = deadline.cached(problem)
    if cached is None:
        return
    state = root.task_state
    bound = state.get('bound')
    fingerprint = (cached['check']['objective'], bound.get('value') if bound else None)
    if fingerprint == getattr(root, '_checkpoint_emitted_value', None):
        return
    folder = Path(os.environ['ORPICK_TOOL_ARTIFACT_DIR'])
    entry = json.loads((folder / 'ENTRY.json').read_bytes())
    binding = {k: entry[k] for k in ['call_sha256', 'plan_sha256']}
    from .core import ToolResult
    from .tasks import finish_receipt
    if state['first_verified_s'] is None:
        state['first_verified_s'] = cached['verified_at_s']
    result = ToolResult(state['tool'], 'feasible', dict(cached['values']),
        cached['check']['objective'] / problem.objective_scale,
        bound['value'] if bound else None, deadline.elapsed, dict(cached['check']),
        {'model_to_original_objective_scale': problem.objective_scale,
         'checkpoint_scope': 'complete original model and original business checker',
         'snapshot_is_not_a_terminal_solver_result': True})
    finish_receipt(result, problem, deadline)
    key = uuid.uuid4().hex
    relative = Path('CHECKPOINTS') / key
    target = folder / relative
    saved = save_result(target, result, binding)
    pointer = {**binding, 'folder': relative.as_posix(),
        'result_sha256': sha(target / 'RESULT.json'),
        'original_ir_sha256': state['original_ir_sha256'],
        'created_monotonic_s': time.monotonic(), 'schema': 'verified-original-checkpoint-v1'}
    write_json(folder / 'LATEST_CHECKPOINT.json', pointer)
    from . import telemetry
    if telemetry.enabled():
        telemetry.mark_verified(result.objective, pointer['folder'],
            original_ir_sha256=state['original_ir_sha256'], result_sha256=pointer['result_sha256'],
            values_sha256=saved['values_sha256'], global_bound=result.bound)
    root._checkpoint_emitted_at = time.monotonic()
    root._checkpoint_emitted_value = fingerprint
    # Two complete versions bound storage and collection cost. A concurrent
    # reader losing an older version skips it and reads the next atomic pointer.
    versions = sorted((folder / 'CHECKPOINTS').iterdir(), key=lambda p: p.stat().st_mtime)
    for old in versions[:-2]:
        shutil.rmtree(old, ignore_errors=True)


def scip_incumbent_observer(problem, deadline, ir, bound_scope=None, *, original_projector=None):
    if not enabled(deadline):
        return None

    def install(built):
        expected = {v['name'] for v in problem.ir['variables']}
        if original_projector is None and set(built.variables) != expected:
            return  # A master/alternative representation needs its own lift.
        from pyscipopt import Eventhdlr, SCIP_EVENTTYPE
        from .core import verify
        from .tasks import record_bound, TaskSatisfied
        from .domain_observation import _verification_interval, _publish_cost
        from ..core.diagnostics import emit

        class OriginalIncumbent(Eventhdlr):
            def eventinit(self):
                self.model.catchEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)

            def eventexit(self):
                self.model.dropEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)

            def eventexec(self, event):
                root = deadline._root
                now = time.monotonic()
                state = getattr(root, '_scip_incumbent_observation_state', None)
                if state is None:
                    state = root._scip_incumbent_observation_state = {}
                interval, _ = _verification_interval(root, state, 1.)
                _publish_cost(root, state, 1., source='SCIP_original_observation_cost')
                if now - getattr(root, '_incumbent_checked_at', -math.inf) < interval:
                    return
                root._incumbent_checked_at = now
                attempted = False
                try:
                    solution = self.model.getBestSol()
                    if solution is None or deadline.hard_left <= 0:
                        return
                    if ir is problem.ir or bound_scope is not None:
                        try:
                            value = float(self.model.getDualbound())
                            if math.isfinite(value) and not self.model.isInfinity(abs(value)):
                                record_bound(problem, deadline, value,
                                    scope=bound_scope or 'full_original', engine='SCIP',
                                    origin='live native global dual bound of the declared complete model')
                        except Exception as exc:
                            emit('live_bound_unavailable',error_type=type(exc).__name__)
                    attempted = True
                    state['encoding_attempts'] = state.get('encoding_attempts', 0) + 1
                    started = time.monotonic()
                    try:
                        values = {n: float(self.model.getSolVal(solution, var))
                                  for n, var in built.variables.items()}
                        if original_projector is not None:
                            values = original_projector(values)
                    finally:
                        state['encoding_wall_s'] = state.get('encoding_wall_s', 0.) + time.monotonic() - started
                    if values is None:
                        return
                    started = time.monotonic()
                    try:
                        check=verify(problem, values, deadline=deadline)
                    finally:
                        state['verification_wall_s'] = state.get('verification_wall_s', 0.) + time.monotonic() - started
                        state['original_checks'] = state.get('original_checks', 0) + 1
                    emit('live_incumbent_checked',accepted=bool(check.get('accepted')))
                except TaskSatisfied:
                    # Never propagate a Python exception across the SCIP event ABI.
                    emit('live_incumbent_checked',accepted=True,task_goal_met=True)
                    self.model.interruptSolve()
                except Exception as exc:
                    emit('incumbent_checkpoint_error', error_type=type(exc).__name__,message=str(exc)[:300])
                finally:
                    if attempted:
                        _publish_cost(root, state, 1., source='SCIP_original_observation_cost')

        handler = OriginalIncumbent()
        built.model.includeEventhdlr(handler, 'original_delivery_checkpoint',
            'Verify original-space incumbents without restarting optimization')
    return install
