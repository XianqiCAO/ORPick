"""Opt-in asynchronous review of a single active, verifiable recipe.

The recipe keeps running while a decision is pending. This module never pauses
or restores a solver, and it never launches a successor before the exit barrier.
Legacy one-shot execution does not import this module.
"""
from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import threading
import time

from .toolchain import digest, verify_quality_result, verify_task_result
from ..toolchains.artifacts import sha, write_json
from ..toolchains.tasks import TaskContract, allowed_bound_scopes, gap_check, select_c_bound


@dataclass(frozen=True)
class ReviewPolicy:
    review_fractions: tuple = (1 / 3,)
    max_switches: int = 1
    poll_interval_s: float = .05
    observation_interval_s: float = 1.
    publication_reserve_s: float = 2.
    stop_timeout_s: float = 1.
    history_size: int = 6

    def __post_init__(self):
        if self.max_switches not in (0, 1):
            raise ValueError('this harness permits at most one switch')
        fractions = tuple(self.review_fractions)
        if (any(type(x) not in (float, int) or not math.isfinite(x) or not 0 < x < 1 for x in fractions)
                or tuple(sorted(set(fractions))) != fractions):
            raise ValueError('review fractions must be strictly increasing in (0,1)')
        for value in (self.poll_interval_s, self.observation_interval_s,
                      self.publication_reserve_s, self.stop_timeout_s):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('session intervals must be positive and finite')
        if not 1 <= self.history_size <= 32:
            raise ValueError('invalid review history size')


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


class ArtifactLedger:
    """Own verified artifacts independently of the worker which produced them."""
    def __init__(self, *, task, ir_hash, instance_id, objective_scale, sense):
        self.task = task if isinstance(task, TaskContract) else TaskContract.model_validate(task)
        self.ir_hash, self.instance_id = ir_hash, instance_id
        self.scale, self.sense = objective_scale, sense
        self.best = None
        self.bound = None
        self._bound_candidates = {}
        self.accepted = []
        self.rejected = []
        self._stage_contracts = {}

    def bind_stage_contract(self, stage_id, recipe_id, binding, task):
        # The caller freezes the worker call before registering its purpose.
        # C episodes may use a primal-only Q stage as an intermediate step.
        if task != self.task and (self.task.kind != 'C' or task != self.task.model_copy(update={'kind': 'Q'})):
            raise ValueError('invalid_intermediate_stage_task')
        if stage_id in self._stage_contracts:
            raise ValueError('stage_contract_already_registered')
        self._stage_contracts[stage_id] = (recipe_id, deepcopy(binding), task.model_copy(deep=True))

    def _stage_task(self, stage_id, recipe_id, binding):
        registered = self._stage_contracts.get(stage_id)
        if registered is None:
            return self.task
        if registered[:2] != (recipe_id, binding):
            raise ValueError('stage_contract_binding_mismatch')
        return registered[2]

    def consider_bound(self, envelope, *, stage_id, recipe_id, binding, artifact_ref=None):
        if not envelope:
            return False
        try:
            stage_task = self._stage_task(stage_id, recipe_id, binding)
            if self.task.kind == 'C' and stage_task.kind != 'C':
                raise ValueError('intermediate_stage_cannot_certify_original_task')
            if any(envelope.get(k) != v for k, v in binding.items()):
                raise ValueError('bound_binding_mismatch')
            if envelope.get('original_ir_sha256') != self.ir_hash:
                raise ValueError('bound_model_mismatch')
            bound = envelope.get('bound_evidence') or envelope.get('bound')
            if not isinstance(bound, dict):
                raise ValueError('missing_bound_evidence')
            if (bound.get('original_ir_sha256') != self.ir_hash
                    or bound.get('scope') not in allowed_bound_scopes(recipe_id)
                    or bound.get('evidence_standard') != 'solver_reported'
                    or bound.get('units') != 'original_objective'
                    or not _finite(bound.get('value'))):
                raise ValueError('ineligible_original_global_bound')
            value = bound['value']
            better = self.bound is None or (value > self.bound['evidence']['value']
                if self.sense == 'min' else value < self.bound['evidence']['value'])
            candidate = self._bound_candidates.get(value) if self.task.kind == 'C' else self.bound
            new_candidate = self.task.kind == 'C' and candidate is None
            if better or new_candidate:
                candidate = {'stage_id': stage_id, 'recipe_id': recipe_id,
                             'evidence': deepcopy(bound), 'binding': deepcopy(binding)}
                if artifact_ref is not None:
                    candidate['artifact_ref'] = deepcopy(artifact_ref)
                if self.task.kind == 'C':
                    self._bound_candidates[value] = candidate
                if better:
                    self.bound = candidate
            elif (artifact_ref is not None and candidate['stage_id'] == stage_id
                    and candidate['binding'] == binding and candidate['evidence'] == bound):
                candidate['artifact_ref'] = deepcopy(artifact_ref)
            return better or new_candidate
        except (ValueError, TypeError, KeyError) as exc:
            self.rejected.append({'stage_id': stage_id, 'kind': 'bound', 'reason': str(exc)})
            return False

    def consider(self, folder, *, stage_id, recipe_id, binding, guard, allowance_s,
                 live=False):
        """Validate receipts and hashes; do not re-solve or repeat row checking."""
        folder = Path(folder)
        try:
            native = json.loads((folder / 'RESULT.json').read_bytes())
            if any(native.get(k) != v for k, v in binding.items()):
                raise ValueError('result_binding_mismatch')
            result = native['result']
            contract = (result.get('receipt') or {}).get('task_contract') or {}
            stage_task = self._stage_task(stage_id, recipe_id, binding)
            if (contract.get('original_ir_sha256') != self.ir_hash
                    or contract.get('request') != stage_task.model_dump()
                    or contract.get('tool') != recipe_id):
                raise ValueError('result_model_or_task_mismatch')
            witness = folder / 'VALUES.json.gz'
            expected = native.get('values_sha256')
            present = bool(expected and witness.is_file() and sha(witness) == expected)
            verifier = verify_task_result if self.task.kind == 'F' else verify_quality_result
            extra = {'task': self.task, 'expected_ir_sha256': self.ir_hash} if self.task.kind == 'F' else {}
            delivery = verifier(result, guard, assignment_present=present,
                objective_scale=self.scale, objective_sense=self.sense,
                time_s=allowance_s, memory_mb=8192., live_snapshot=live, **extra)
            if not delivery['requirement_met']:
                raise ValueError(','.join(delivery['failure_reasons']))
            candidate = {'stage_id': stage_id, 'recipe_id': recipe_id,
                'folder': str(folder), 'values_path': str(witness), 'values_sha256': expected,
                'objective': delivery['objective'], 'result': deepcopy(result),
                'binding': deepcopy(binding), 'resource_guard': deepcopy(guard),
                'result_sha256': sha(folder / 'RESULT.json'), 'live_snapshot': live,
                'allowance_s': allowance_s, 'accepted_monotonic_s': time.monotonic()}
            self.consider_bound({**binding, 'original_ir_sha256': self.ir_hash,
                'bound_evidence': contract.get('bound_evidence')}, stage_id=stage_id,
                recipe_id=recipe_id, binding=binding) if contract.get('bound_evidence') else None
            sign = 1 if self.sense == 'min' else -1
            if self.best is None or sign * (candidate['objective'] - self.best['objective']) < -1e-8:
                self.best = candidate
            if not any(x['values_sha256'] == expected for x in self.accepted):
                self.accepted.append({k: candidate[k] for k in
                    ('stage_id', 'recipe_id', 'values_sha256', 'result_sha256', 'objective',
                     'folder', 'binding', 'resource_guard', 'allowance_s', 'live_snapshot')})
            return True
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.rejected.append({'stage_id': stage_id, 'kind': 'incumbent', 'reason': str(exc)[:500]})
            return False

    def initial_reference(self):
        if self.best is None:
            return None
        return {'path': self.best['values_path'], 'sha256': self.best['values_sha256'],
                'original_ir_sha256': self.ir_hash, 'instance_id': self.instance_id,
                'objective': self.best['objective']}

    def delivery(self):
        primal = self.best is not None
        z = self.best['objective'] if primal else None
        bound = self.bound
        if primal and self.task.kind == 'C':
            bound = select_c_bound(z, self.sense, self.task, self._bound_candidates.values())
        b = bound['evidence']['value'] if bound else None
        gap = gap_check(z, b, self.sense, self.task)
        met = primal and (self.task.kind != 'C' or gap['met'])
        return {'task_contract': self.task.kind, 'primal_valid': primal,
            'requirement_met': bool(met), 'objective': z, 'objective_sense': self.sense,
            'global_bound': b, 'gap_check': gap,
            'bound_evidence': deepcopy(bound),
            'verification_status': 'pass' if primal else 'unknown',
            'delivery_status': ('gap_target_met' if self.task.kind == 'C' else 'verified_feasible') if met else 'not_completed',
            'failure_reasons': [] if met else [gap['reason'] if primal and self.task.kind == 'C' else 'no_verified_original_witness'],
            'artifact_source': None if not primal else {k: self.best[k] for k in
                ('stage_id', 'recipe_id', 'values_sha256')},
            'quality_claim': 'solver-reported numerical evidence; no independent exact optimality proof'}


class _DecisionJob:
    def __init__(self, function, snapshot):
        self.done = threading.Event()
        self.value = self.error = None
        self.started = time.monotonic()
        self.thread = threading.Thread(target=self._run, args=(function, deepcopy(snapshot)),
                                       name='async-recipe-review', daemon=True)
        self.thread.start()

    def _run(self, function, snapshot):
        try:
            self.value = function(snapshot)
        except BaseException as exc:
            self.error = {'type': type(exc).__name__, 'message': str(exc)[:300]}
            metadata = getattr(exc, 'orpick_error_metadata', None)
            if isinstance(metadata, dict):
                self.error['model_failure'] = deepcopy(metadata)
        finally:
            self.finished = time.monotonic()
            self.done.set()


class AsyncSession:
    """One task clock, one active recipe, sparse asynchronous review calls."""
    def __init__(self, *, folder, policy, budget, ledger, candidates, launch, review,
                 clock=time.monotonic, sleep=time.sleep, review_finalizer=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.policy, self.budget, self.ledger = policy, budget, ledger
        self.candidates = tuple(candidates)
        self.launch, self.review = launch, review
        self.review_finalizer = review_finalizer
        self.clock, self.sleep = clock, sleep
        self.stages, self.decisions, self.events = [], [], []
        self.history = deque(maxlen=policy.history_size)
        self.resource_violation = False
        self._last_checkpoint = {}
        self._checkpoint_attempts = {}
        self._last_bound = {}
        self._last_observation = -math.inf
        self.switch_attempts = 0
        self.plan = self._session_plan()
        self.plan_hash = digest(self.plan)
        write_json(self.folder / 'SESSION_PLAN.json', {**self.plan, 'plan_sha256': self.plan_hash})

    def _session_plan(self):
        ledger, budget = self.ledger, self.budget
        return {'schema': 'orpick-async-session-v1', 'policy': asdict(self.policy),
            'candidate_ids': list(self.candidates), 'original_ir_sha256': ledger.ir_hash,
            'instance_id': ledger.instance_id, 'task': ledger.task.model_dump(),
            'global_start_monotonic_s': budget.start, 'global_end_monotonic_s': budget.deadline,
            'single_active_recipe': True, 'review_while_solver_runs': True,
            'initial_incumbent_policy': 'supported_import_else_explicit_cold',
            'automatic_model_retry': False, 'new_algorithmic_bounds': False}

    def event(self, kind, **details):
        now = self.clock()
        value = {'kind': kind, 'monotonic_s': now,
                 'elapsed_s': now - self.budget.start, **details}
        self.events.append(value)
        with (self.folder / 'EVENTS.jsonl').open('a') as stream:
            stream.write(json.dumps(value, allow_nan=False, ensure_ascii=False) + '\n')
        return value

    def _launch(self, recipe_id, initial=None):
        if len(self.stages) >= 2:
            raise RuntimeError('a third recipe is forbidden')
        return self._start_stage(recipe_id, initial)

    def _start_stage(self, recipe_id, initial=None, **launch_options):
        if self.stages and not self.stages[-1]['handle'].process_tree_exited:
            raise RuntimeError('predecessor process tree is still active')
        stage_id = 'stage-%d' % len(self.stages)
        remaining = self.budget.remaining - self.policy.publication_reserve_s
        if remaining <= 0:
            raise TimeoutError('no time remains for a recipe and publication')
        handle, binding, allowance = self.launch(recipe_id=recipe_id, stage_id=stage_id,
            remaining_s=remaining, initial_incumbent_ref=initial, plan_sha256=self.plan_hash, **launch_options)
        stage = {'stage_id': stage_id, 'recipe_id': recipe_id, 'handle': handle,
                 'binding': binding, 'allowance_s': allowance, 'terminal_read': False,
                 'launch_monotonic_s': self.clock()}
        self.stages.append(stage)
        self.event('recipe_started', stage_id=stage_id, recipe_id=recipe_id,
                   initial_incumbent_requested=initial is not None)
        return stage

    @staticmethod
    def _live_guard(state):
        return {'evidence_kind': 'live_process_tree_sample',
            'worker_alive': state.get('worker_alive') is True,
            'guard_reason': state.get('guard_reason'), 'terminal_exit_claimed': False,
            'sampled_monotonic_s': state.get('sampled_monotonic_s'),
            'cpu_affinity_verified': state.get('cpu_affinity_verified') is True,
            'peak_rss_mb': state.get('peak_rss_mb'), 'returncode': None}

    def _observe(self, stage, *, force=False):
        handle = stage['handle']
        state = handle.snapshot()
        uid = stage['stage_id']
        if state.get('resource_valid') is False:
            self.resource_violation = True
        bound = state.get('bound')
        if (bound and state.get('resource_valid') is True
                and state.get('cpu_affinity_verified') is True
                and digest(bound) != self._last_bound.get(uid)):
            reference = None
            try:
                path = self.folder / 'artifacts' / uid / 'bounds' / (digest(bound) + '.json')
                if not path.exists():
                    write_json(path, bound)
                reference = {'path': str(path), 'sha256': sha(path),
                             'source': 'worker_original_global_bound_envelope'}
            except OSError as exc:
                self.event('bound_pin_error', stage_id=uid, error_type=type(exc).__name__)
            accepted = self.ledger.consider_bound(bound, stage_id=uid, recipe_id=stage['recipe_id'],
                binding=stage['binding'], artifact_ref=reference)
            if reference is not None or not accepted:
                self._last_bound[uid] = digest(bound)
        pointer = state.get('checkpoint')
        key = pointer.get('result_sha256') if pointer else None
        previous_attempt = self._checkpoint_attempts.get(uid)
        attempt_due = (force or previous_attempt is None or previous_attempt[0] != key
            or self.clock() - previous_attempt[1] >= self.policy.observation_interval_s)
        if (key and key != self._last_checkpoint.get(uid) and attempt_due
                and state.get('resource_valid') is not False):
            self._checkpoint_attempts[uid] = (key, self.clock())
            try:
                pin = handle.pin_checkpoint(self.folder / 'artifacts' / uid)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                pin = None
                self.event('checkpoint_pin_error', stage_id=uid,
                    error_type=type(exc).__name__, message=str(exc)[:200])
            if pin:
                accepted = self.ledger.consider(pin['checkpoint_folder'], stage_id=uid,
                    recipe_id=stage['recipe_id'], binding=stage['binding'],
                    guard=self._live_guard(state), allowance_s=stage['allowance_s'], live=True)
                if accepted:
                    self._last_checkpoint[uid] = key
        if handle.done and not stage['terminal_read']:
            stage['terminal_read'] = True
            try:
                publication = handle.finish(timeout=0)
                stage['publication'] = publication
                destination = Path(state['destination'])
                guard = json.loads((destination / 'GUARD.json').read_bytes())
                if guard.get('guard_reason') in {'memory_limit', 'cpu_affinity_violation', 'cpu_quota_violation'}:
                    self.resource_violation = True
                if (destination / 'RESULT.json').is_file():
                    self.ledger.consider(destination, stage_id=uid, recipe_id=stage['recipe_id'],
                        binding=stage['binding'], guard=guard, allowance_s=stage['allowance_s'])
                self.event('recipe_terminated', stage_id=uid,
                    guard_reason=guard.get('guard_reason'), process_tree_exited=handle.process_tree_exited)
            except Exception as exc:
                self.event('recipe_collection_error', stage_id=uid, error_type=type(exc).__name__, message=str(exc)[:200])
        observed_at = self.clock()
        if force or observed_at - self._last_observation >= self.policy.observation_interval_s:
            self._last_observation = observed_at
            observation = {'stage_id': uid, 'recipe_id': stage['recipe_id'],
                'monotonic_s': observed_at, 'elapsed_s': observed_at - self.budget.start,
                'remaining_s': max(0., self.budget.deadline - observed_at),
                'worker_alive': state.get('worker_alive', False),
                'process_tree_exited': handle.process_tree_exited, 'done': handle.done,
                'reported': state.get('observation'), 'verified': self.ledger.delivery(),
                'resources': {k: state.get(k) for k in
                    ('peak_rss_mb', 'current_rss_mb', 'cpu_affinity_verified', 'resource_valid')}}
            self.history.append(observation)
            with (self.folder / 'OBSERVATIONS.jsonl').open('a') as stream:
                stream.write(json.dumps(observation, ensure_ascii=False, allow_nan=False) + '\n')
        return state

    def _snapshot(self, stage, state, number):
        now = self.clock()
        value = {'schema': 'orpick-async-review-v1', 'review_index': number,
            'stage_id': stage['stage_id'], 'recipe_id': stage['recipe_id'],
            'snapshot_monotonic_s': now, 'remaining_global_s': max(0., self.budget.deadline - now),
            'task': self.ledger.task.model_dump(), 'original_ir_sha256': self.ledger.ir_hash,
            'current_reported_state': state.get('observation'),
            'verified_state': self.ledger.delivery(), 'recent_history': list(self.history),
            'can_continue': not stage['handle'].process_tree_exited,
            'eligible_target_ids': [x for x in self.candidates if x != stage['recipe_id']]
                if len(self.stages) - 1 < self.policy.max_switches else [],
            'switches_remaining': self.policy.max_switches - (len(self.stages) - 1)}
        value['snapshot_id'] = digest(value)
        write_json(self.folder / ('REVIEW_%02d_SNAPSHOT.json' % number), value)
        return value

    def run(self, initial_recipe):
        stage = None
        origin = origin_remaining = None
        job = snapshot = None
        next_review = 0
        reason = 'deadline'
        try:
            try:
                stage = self._launch(initial_recipe)
            except Exception as exc:
                reason = 'initial_launch_failed'
                self.event('recipe_launch_error', error_type=type(exc).__name__, message=str(exc)[:200])
            while self.budget.remaining > self.policy.publication_reserve_s:
                if stage is None:
                    break
                state = self._observe(stage)
                if (self.policy.review_fractions and origin is None
                        and _finite(state.get('started_monotonic_s'))):
                    origin = state['started_monotonic_s']
                    origin_remaining = max(0., self.budget.deadline - origin)
                    self.event('review_schedule_anchored', first_recipe_started_s=origin,
                        remaining_at_first_start_s=origin_remaining,
                        review_at_s=[origin + origin_remaining * f for f in self.policy.review_fractions])
                delivery = self.ledger.delivery()
                if self.resource_violation:
                    reason = 'resource_violation'
                    break
                if delivery['requirement_met'] and self.ledger.task.kind in {'F', 'C'}:
                    reason = 'task_target_met'
                    break
                if job is not None and job.done.is_set():
                    raw = job.value
                    record = {'snapshot_id': snapshot['snapshot_id'], 'started_monotonic_s': job.started,
                              'finished_monotonic_s': job.finished, 'raw_action': raw, 'error': job.error}
                    action = raw.get('action') if isinstance(raw, dict) and job.error is None else None
                    legal = (isinstance(raw, dict) and raw.get('snapshot_id') == snapshot['snapshot_id']
                        and set(raw) <= {'action', 'recipe_id', 'reason', 'snapshot_id'}
                        and isinstance(raw.get('reason'), str) and 0 < len(raw['reason']) <= 1200)
                    record['revalidated_monotonic_s'] = self.clock()
                    record['latest_verified_state'] = delivery
                    record['decision_age_s'] = (record['revalidated_monotonic_s']
                                                - snapshot['snapshot_monotonic_s'])
                    record['applied'] = False
                    if not legal or action not in {'continue', 'deliver', 'switch'}:
                        record['outcome'] = 'invalid_or_failed_review_keep_current'
                    elif action == 'deliver':
                        if delivery['requirement_met']:
                            record.update(outcome='deliver', applied=True)
                            reason = 'model_delivery'
                        else:
                            record['outcome'] = 'delivery_rejected_keep_current'
                    elif action == 'continue':
                        record.update(outcome='continue_noop' if not stage['handle'].process_tree_exited else 'current_recipe_already_ended', applied=True)
                    else:
                        target = raw.get('recipe_id')
                        if (target not in self.candidates or target == stage['recipe_id']
                                or len(self.stages) - 1 >= self.policy.max_switches):
                            record['outcome'] = 'switch_rejected_ineligible'
                        elif self.budget.remaining <= self.policy.publication_reserve_s + self.policy.stop_timeout_s:
                            record['outcome'] = 'switch_rejected_remaining_budget'
                        else:
                            # Capture and pin the latest incumbent before terminating A.
                            self._observe(stage, force=True)
                            latest = self.ledger.delivery()
                            record['latest_verified_state'] = latest
                            if self.resource_violation:
                                record['outcome'] = 'switch_cancelled_resource_violation'
                                reason = 'resource_violation'
                                stopped = False
                            elif latest['requirement_met'] and self.ledger.task.kind in {'F', 'C'}:
                                record['outcome'] = 'switch_superseded_by_verified_delivery'
                                reason = 'task_target_met'
                                stopped = False
                            else:
                                self.switch_attempts += 1
                                stopped = stage['handle'].process_tree_exited or stage['handle'].stop(
                                    'policy_switch', timeout=min(self.policy.stop_timeout_s, self.budget.remaining))
                            if reason == 'deadline':
                                self.event('switch_exit_barrier', stage_id=stage['stage_id'],
                                           process_tree_exited=bool(stopped))
                            if stopped:
                                try:
                                    stage = self._launch(target, self.ledger.initial_reference())
                                    state = self._observe(stage, force=True)
                                    record.update(outcome='switched', applied=True)
                                except Exception as exc:
                                    record.update(outcome='successor_launch_failed', error={
                                        'type': type(exc).__name__, 'message': str(exc)[:200]})
                                    reason = 'successor_launch_failed'
                            elif reason == 'deadline':
                                record['outcome'] = 'switch_exit_unconfirmed_no_successor'
                                reason = 'stop_unconfirmed'
                    self.decisions.append(record)
                    write_json(self.folder / ('REVIEW_%02d_DECISION.json' % (next_review - 1)), record)
                    self.event('review_decision', outcome=record['outcome'], snapshot_id=snapshot['snapshot_id'])
                    job = snapshot = None
                    if reason != 'deadline':
                        break
                if (job is None and origin is not None and next_review < len(self.policy.review_fractions)
                        and self.clock() >= origin + origin_remaining * self.policy.review_fractions[next_review]):
                    snapshot = self._snapshot(stage, state, next_review)
                    job = _DecisionJob(self.review, snapshot)
                    next_review += 1
                    self.event('review_started', snapshot_id=snapshot['snapshot_id'],
                               recipe_continues=True, stage_id=stage['stage_id'])
                if stage['handle'].done and job is None and next_review >= len(self.policy.review_fractions):
                    reason = 'recipe_completed'
                    break
                self.sleep(min(self.policy.poll_interval_s,
                               max(0., self.budget.remaining - self.policy.publication_reserve_s)))
        finally:
            if job is not None:
                self.event('review_not_applied', reason='task_ended_or_review_deadline',
                           snapshot_id=snapshot['snapshot_id'])
                if self.review_finalizer is not None:
                    # Close local evidence without joining the daemon or waiting
                    # for an HTTP request after the task is ready to return.
                    try:
                        self.review_finalizer(snapshot=snapshot, reason=reason,
                                              cutoff_monotonic_s=self.clock())
                    except Exception as exc:
                        # A failed evidence write must not bypass worker exit.
                        # Missing lifecycle evidence remains an audit failure.
                        try:
                            self.event('review_finalization_error', error_type=type(exc).__name__)
                        except Exception:
                            pass
            for item in self.stages:
                self._close_stage(item, reason)
        return self._outcome(reason, next_review)

    def _close_stage(self, item, reason):
        if not item['handle'].process_tree_exited:
            stopped = item['handle'].stop('policy_deliver' if reason in
                {'model_delivery', 'task_target_met'} else 'session_cancelled',
                timeout=max(0., self.budget.remaining - .5))
            self.event('final_exit_barrier', stage_id=item['stage_id'],
                       process_tree_exited=bool(stopped))
        # Archival is separate from the exit barrier. Give it a bounded
        # part of the return window; never restart a completed recipe.
        if not item['handle'].done and self.budget.remaining > .5:
            try:
                item['handle'].finish(timeout=min(.25, self.budget.remaining - .5))
            except Exception:
                pass
        self._observe(item, force=True)
        final_state = item['handle'].snapshot()
        item['exit_evidence'] = {k: final_state.get(k) for k in
            ('worker_pid', 'worker_birth', 'started_monotonic_s', 'process_tree_exited', 'exit_monotonic_s',
             'remaining_processes', 'guard_reason', 'cpu_affinity_verified', 'resource_valid',
             'family_verified', 'family_all_children_reaped', 'termination_family_quiesced',
             'identity_scope')}

    def _outcome(self, reason, decision_count, *, schema='orpick-async-session-outcome-v1', **details):
        delivery = self.ledger.delivery()
        if self.resource_violation:
            delivery['requirement_met'] = False
            delivery['failure_reasons'].append('session_resource_violation')
        exited = all(x['handle'].process_tree_exited for x in self.stages)
        if not exited:
            delivery['requirement_met'] = False
            delivery['failure_reasons'].append('recipe_process_exit_unconfirmed')
        completed_at = self.clock()
        result = {'schema': schema, 'reason': reason, **details,
            'delivery': delivery, 'review_count': decision_count, 'switch_count': max(0, len(self.stages) - 1),
            'switch_attempt_count': self.switch_attempts,
            'stages': [{k: value for k, value in x.items() if k != 'handle'} for x in self.stages],
            'decisions': self.decisions, 'accepted_artifacts': self.ledger.accepted,
            'rejected_artifacts': self.ledger.rejected, 'plan_sha256': self.plan_hash,
            'elapsed_s': completed_at - self.budget.start,
            'remaining_s': max(0., self.budget.deadline - completed_at),
            'all_recipe_processes_exited': exited}
        write_json(self.folder / 'SESSION_OUTCOME.json', result)
        return result
