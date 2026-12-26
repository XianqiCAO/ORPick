"""A model-directed episode on one clock, retaining verified results across runs."""
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

from .async_session import AsyncSession, _DecisionJob, _finite
from .toolchain import digest
from .session_overview import SessionOverview
from ..toolchains.artifacts import write_json


@dataclass(frozen=True)
class AutonomousPolicy:
    poll_interval_s: float = .05
    observation_interval_s: float = 1.
    publication_reserve_s: float = 2.
    stop_timeout_s: float = 1.
    history_size: int = 6

    def __post_init__(self):
        for seconds in (self.poll_interval_s, self.observation_interval_s,
                        self.publication_reserve_s, self.stop_timeout_s):
            if not _finite(seconds) or seconds <= 0:
                raise ValueError('session intervals must be positive and finite')
        if type(self.history_size) is not int or self.history_size <= 0:
            raise ValueError('history size must be positive')


class AutonomousSession(AsyncSession):
    """Decisions run asynchronously; a worker completion also wakes the controller."""

    def __init__(self, *, folder, budget, ledger, candidates, launch, decide, read_data,
                 policy=None, clock=time.monotonic, sleep=time.sleep, decision_finalizer=None,
                 validate_parameters=None, stage_task=None):
        super().__init__(folder=folder, budget=budget, ledger=ledger, candidates=candidates,
                         launch=launch, review=decide, policy=policy or AutonomousPolicy(),
                         clock=clock, sleep=sleep, review_finalizer=decision_finalizer)
        self.read_data = read_data
        self.validate_parameters = validate_parameters
        self.stage_task = stage_task
        self.next_decision = self.clock()
        self.terminal_notified = None
        self.overview = SessionOverview(self.budget.start, self.budget.deadline)
        self._overview_last_observation = None

    def event(self, kind, **details):
        value = super().event(kind, **details)
        if hasattr(self, 'overview'):
            self.overview.event(value)
        return value

    def _start_stage(self, recipe_id, initial=None, **launch_options):
        stage = super()._start_stage(recipe_id, initial, **launch_options)
        self.overview.stage_started(stage['stage_id'], recipe_id, stage['launch_monotonic_s'],
            parameters=launch_options.get('parameters', {}),
            initial_incumbent_requested=initial is not None)
        return stage

    def _observe(self, stage, *, force=False):
        state = super()._observe(stage, force=force)
        if self.history and self.history[-1]['monotonic_s'] != self._overview_last_observation:
            self.overview.observe(self.history[-1])
            self._overview_last_observation = self.history[-1]['monotonic_s']
        return state

    def _session_plan(self):
        plan = super()._session_plan()
        plan.update(schema='orpick-autonomous-session-v1', decision_timing='model_directed',
                    model_observation_format='orpick-compact-observation-v1',
                    final_delivery='verified_portfolio',
                    first_feasible_delivery='publish_on_verified_F')
        return plan

    def _action_snapshot(self, stage, state, index):
        now = self.clock()
        recent = self.decisions[-self.policy.history_size:]
        # Keep result feedback across turns, including data reads and tool errors.
        actions = [{k: deepcopy(record[k]) for k in
                    ('action_index', 'raw_action', 'outcome', 'result', 'error') if k in record}
                   for record in recent]
        if stage and stage['handle'].done and 'terminal_summary' not in stage:
            terminal = {'guard_reason': state.get('guard_reason'), 'worker_error': state.get('error')}
            path = Path(state['destination']) / 'RESULT.json'
            try:
                native = json.loads(path.read_bytes())
                if all(native.get(k) == v for k, v in stage['binding'].items()):
                    result = native['result']
                    terminal.update(status=result.get('status'), errors=result.get('errors', []))
            except (OSError, ValueError, KeyError, TypeError):
                pass
            stage['terminal_summary'] = terminal
        value = {'schema': 'orpick-autonomous-snapshot-v1', 'action_index': index,
                 'snapshot_monotonic_s': now, 'remaining_global_s': max(0., self.budget.deadline-now),
                 'stage_id': stage['stage_id'] if stage else None,
                 'recipe_id': stage['recipe_id'] if stage else None,
                 'parameters': deepcopy(stage['parameters']) if stage else None,
                 'worker_done': stage['handle'].done if stage else None,
                 'worker_terminal': stage.get('terminal_summary') if stage else None,
                 'task': self.ledger.task.model_dump(), 'original_ir_sha256': self.ledger.ir_hash,
                 'current_reported_state': state.get('observation'),
                 'verified_state': self.ledger.delivery(), 'recent_history': list(self.history),
                 'recent_actions': actions, 'last_action_result': actions[-1] if actions else None}
        self.overview.observe({'stage_id': value['stage_id'], 'elapsed_s': now-self.budget.start,
            'reported': value['current_reported_state'], 'verified': value['verified_state'],
            'worker_terminal': value['worker_terminal']})
        value['session_overview'] = self.overview.snapshot(now)
        value['snapshot_id'] = digest(value)
        write_json(self.folder / ('ACTION_%04d_SNAPSHOT.json' % index), value)
        return value

    def _record(self, snapshot, job, *, raw, outcome, applied=False, **fields):
        index = snapshot['action_index']
        record = {'action_index': index, 'snapshot_id': snapshot['snapshot_id'],
                  'started_monotonic_s': job.started, 'finished_monotonic_s': getattr(job, 'finished', None),
                  'revalidated_monotonic_s': self.clock(), 'raw_action': raw, 'outcome': outcome,
                  'applied': applied, **fields}
        self.decisions.append(record)
        self.overview.decision(record)
        write_json(self.folder / ('ACTION_%04d_DECISION.json' % index), record)
        self.event('action_decision', action_index=index, snapshot_id=snapshot['snapshot_id'],
                   outcome=outcome)

    def _schedule(self, delay):
        self.next_decision = math.inf if delay is None else self.clock() + min(delay, self.budget.remaining)

    def _outcome(self, reason, decision_count, **details):
        write_json(self.folder / 'SESSION_OVERVIEW.json', self.overview.snapshot(self.clock()))
        return super()._outcome(reason, decision_count, **details)

    def _stop_predecessor(self, stage):
        self._observe(stage, force=True)
        if self.resource_violation:
            return 'resource_violation'
        if self._first_feasible():
            return 'task_target_met'
        stopped = stage['handle'].process_tree_exited or stage['handle'].stop(
            'policy_switch', timeout=min(self.policy.stop_timeout_s, self.budget.remaining))
        self.event('switch_exit_barrier', stage_id=stage['stage_id'], process_tree_exited=bool(stopped))
        if not stopped or not stage['handle'].process_tree_exited:
            return 'stop_unconfirmed'
        self._close_stage(stage, 'policy_switch')
        if self.resource_violation:
            return 'resource_violation'
        if self._first_feasible():
            return 'task_target_met'
        return None

    def _first_feasible(self):
        return self.ledger.task.kind == 'F' and self.ledger.delivery()['requirement_met']

    def _apply(self, raw, stage, snapshot):
        if not isinstance(raw, dict):
            raise ValueError('return one action object')
        if raw.get('error') is not None:
            raise ValueError(str(raw['error'])[:480])
        if raw.get('snapshot_id', snapshot['snapshot_id']) != snapshot['snapshot_id']:
            raise ValueError('snapshot_id does not match the pending action')
        name = raw.get('action')
        fields = {'start': {'recipe_id', 'parameters', 'next_review_s'},
                  'switch': {'recipe_id', 'parameters', 'next_review_s'},
                  'wait': {'next_review_s'}, 'read_data': {'query'}, 'submit': set()}
        if not isinstance(name, str) or name not in fields:
            raise ValueError('unknown action')
        if set(raw) - ({'action', 'reason', 'snapshot_id'} | fields[name]):
            raise ValueError('unexpected fields for action')
        delay = raw.get('next_review_s')
        if delay is not None and (not _finite(delay) or delay < 0):
            raise ValueError('next_review_s must be a finite nonnegative delay')
        if name == 'submit':
            return 'model_delivery', {'outcome': 'submitted', 'applied': True}
        if name == 'read_data':
            if not isinstance(raw.get('query'), dict):
                raise ValueError('read_data requires a query object')
            result = self.read_data(raw['query'])
            self._schedule(0.)
            return None, {'outcome': 'data_read', 'applied': True, 'result': result}
        active = stage is not None and not stage['handle'].done
        if name == 'wait':
            if delay is None and not active:
                raise ValueError('wait requires an active stage or a wake-up delay')
            self._schedule(delay)
            return None, {'outcome': 'waiting', 'applied': True}
        target, parameters = raw.get('recipe_id'), raw.get('parameters', {})
        if target not in self.candidates or not isinstance(parameters, dict):
            raise ValueError('invalid recipe_id or parameters')
        if name == 'start' and active:
            raise ValueError('use switch to replace an active stage')
        if self.validate_parameters:
            self.validate_parameters(target, parameters)
        stage_task = self.stage_task(target) if self.stage_task else None
        if stage is not None:
            self.switch_attempts += 1
            end_reason = self._stop_predecessor(stage)
            if end_reason:
                return end_reason, {'outcome': end_reason, 'applied': False}
        # Any immediate pre-launch error is returned to the agent for correction.
        new = self._start_stage(target, self.ledger.initial_reference(), parameters=deepcopy(parameters))
        new['parameters'] = deepcopy(parameters)
        if stage_task is not None:
            self.ledger.bind_stage_contract(new['stage_id'], target, new['binding'], stage_task)
        self._schedule(delay)
        return None, {'outcome': 'started' if name == 'start' else 'switched', 'applied': True,
                      'stage_id': new['stage_id'], 'recipe_id': target, 'parameters': deepcopy(parameters)}

    def run(self):
        job = snapshot = None
        index, failures = 0, 0
        reason = 'deadline'
        decision_window_exhausted = False
        try:
            while self.budget.remaining > self.policy.publication_reserve_s:
                stage = self.stages[-1] if self.stages else None
                state = self._observe(stage) if stage else {}
                if self.resource_violation or self._first_feasible():
                    reason = 'resource_violation' if self.resource_violation else 'task_target_met'
                    break
                if self.budget.remaining <= self.policy.publication_reserve_s:
                    break
                if job and job.done.is_set():
                    raw = job.value
                    try:
                        json.dumps(raw, allow_nan=False)
                    except (ValueError, TypeError, OverflowError):
                        raw = {'error': 'action was not a finite JSON object'}
                    if job.error:
                        failures += 1
                        model_failure = job.error.get('model_failure')
                        if model_failure:
                            self._record(snapshot, job, raw=raw, outcome='decision_error', error=job.error)
                            job = snapshot = None
                            transport = model_failure.get('transport') or {}
                            if (model_failure.get('error_category') == 'admission_timeout'
                                    and transport.get('http_attempts') == 0):
                                # Admission consumed this trial's decision window before dispatch.
                                # Let the solver reach the ordinary delivery cutoff.
                                decision_window_exhausted = True
                                continue
                            reason = 'model_infrastructure_failure'
                            break
                        # Transport failures back off in wall time, never by an action quota.
                        self._schedule(min(2., .25 * 2**min(failures - 1, 3)))
                        fields = {'outcome': 'decision_error', 'error': job.error}
                        end = None
                    else:
                        failures = 0
                        try:
                            end, fields = self._apply(raw, stage, snapshot)
                        except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
                            end = None
                            fields = {'outcome': 'invalid_action', 'error': str(exc)[:480]}
                            self._schedule(0.)
                    self._record(snapshot, job, raw=raw, **fields)
                    job = snapshot = None
                    if end:
                        reason = end
                        break
                    # A successful launch changed the active handle and its observable state.
                    continue
                if stage and stage['handle'].done and self.terminal_notified != stage['stage_id']:
                    self.terminal_notified = stage['stage_id']
                    self.next_decision = self.clock()
                if job is None and not decision_window_exhausted and self.clock() >= self.next_decision:
                    snapshot = self._action_snapshot(stage, state, index)
                    self.event('action_started', action_index=index, snapshot_id=snapshot['snapshot_id'],
                               stage_id=snapshot['stage_id'])
                    job = _DecisionJob(self.review, snapshot)
                    index += 1
                self.sleep(min(self.policy.poll_interval_s,
                               max(0., self.budget.remaining-self.policy.publication_reserve_s)))
        finally:
            try:
                if job is not None:
                    if self.review_finalizer:
                        self.review_finalizer(snapshot=snapshot, reason=reason, cutoff_monotonic_s=self.clock())
                    self._record(snapshot, job, raw=None, outcome='abandoned', error=reason)
            finally:
                for stage in self.stages:
                    if not (stage.get('exit_evidence') and stage['handle'].done and stage['handle'].process_tree_exited):
                        self._close_stage(stage, reason)
        return self._outcome(reason, index, schema='orpick-autonomous-session-outcome-v1',
                             action_count=index)
