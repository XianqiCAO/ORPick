"""Read-only acceptance of the opt-in asynchronous session artifact protocol.

This audit never calls a model or an optimizer. It replays the existing primal
receipt gate and the original gap convention. A complete failed development run
can be accepted as evidence while ``task_success`` remains false. Missing Linux
whole-task guard evidence is pending, never company-CPU acceptance.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

from .async_session import ReviewPolicy
from .budget import classify_delivery
from .toolchain import (SELECTION_REASON_PREVIEW_POLICY, digest,
                        verify_quality_result, verify_task_result)
from ..toolchains import prepare_instance
from ..toolchains.artifacts import sha
from ..toolchains.pool import AUTONOMOUS_CONTRACT, POOL_ID, fixed_parameters, recipe_ids
from ..toolchains.method_ids import METHOD_ID_SCHEME, model_recipe_view
from ..toolchains.tasks import TaskContract, allowed_bound_scopes, gap_check, model_digest
from ..toolchains.cpu_allocation import BOUNDARY_CHECK, FIXED_POLICY, QUOTA_POLICY, quota_evidence_valid


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _close(left, right):
    return _number(left) and _number(right) and abs(left - right) <= 1e-7 * max(1., abs(left), abs(right))


def _outer_command_digest(value):
    # The independent guard entry uses ASCII JSON for its argv binding.
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
        separators=(',', ':')).encode()).hexdigest()


class _Checks:
    def __init__(self):
        self.issues = []

    def require(self, condition, code, detail='', *, pending=False):
        if not condition:
            self.issues.append({'severity': 'pending' if pending else 'error',
                                'code': code, 'detail': str(detail)[:500]})
        return bool(condition)

    def read(self, path, *, optional=False):
        path = Path(path)
        try:
            if path.stat().st_size > 64 * 1024 * 1024:
                raise ValueError('metadata exceeds 64MiB')
            return json.loads(path.read_bytes())
        except FileNotFoundError:
            if not optional:
                self.require(False, 'missing_artifact', path, pending=True)
        except (OSError, ValueError) as exc:
            self.require(False, 'unreadable_artifact', f'{path}: {type(exc).__name__}')
        return None

    def file_hash(self, path, expected, code):
        try:
            return self.require(isinstance(expected, str) and sha(path) == expected, code, path)
        except FileNotFoundError:
            return self.require(False, 'missing_artifact', path, pending=True)
        except OSError as exc:
            return self.require(False, code, f'{path}: {type(exc).__name__}')


def _json_lines(checks, path):
    try:
        values = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        if not all(isinstance(row, dict) for row in values):
            raise ValueError('event must be an object')
        return values
    except FileNotFoundError:
        checks.require(False, 'missing_artifact', path, pending=True)
    except (OSError, ValueError):
        checks.require(False, 'invalid_event_stream', path)
    return []


def _structural_selection_provenance(checks, work, method, selection, policy, outcome, start, end):
    """Replay the exact fixed expert; this path has no model provenance fiction."""
    from .async_service import (STRUCTURAL_RULE_VERSION, BLIND_RULE_VERSION,
                                STRUCTURAL_POOL_SHA256, frozen_selector_files)
    version = method.get('initial_selection_policy')
    if not checks.require(version in {STRUCTURAL_RULE_VERSION, BLIND_RULE_VERSION},
                          'unregistered_expert_version'):
        return
    expected = frozen_selector_files(version)
    context = checks.read(work / 'STRUCTURAL_CONTEXT.json')
    decision = checks.read(work / 'STRUCTURAL_DECISION.json')
    binding = checks.read(work / 'STRUCTURAL_RULE_BINDING.json')
    checks.require(method.get('structural_selector_sha256') == expected['selector.py']
        and method.get('structural_pool_sha256') == STRUCTURAL_POOL_SHA256,
        'structural_method_binding')
    checks.require(not policy.review_fractions and policy.max_switches == 0
        and outcome.get('review_count') == 0 and outcome.get('switch_count') == 0,
        'structural_one_execution_policy')
    checks.require('model_configuration' not in method
        and not any((work / 'selection').glob('*.json'))
        and not any((work / 'reviews').glob('*.json')),
        'structural_has_no_model_exchanges')
    trusted = all(checks.file_hash(work / 'structural_selector' / name, value,
                                  'structural_source_hash') for name, value in expected.items())
    if not all(isinstance(value, dict) for value in (context, decision, binding)):
        return
    card = checks.read(work / 'INSTANCE_CARD.json')
    menu = checks.read(work / 'AGENT_MENU.json')
    keys = {'task_contract', 'tool_pool_id', 'problem_context', 'eligible_tool_cards'}
    if version == BLIND_RULE_VERSION:
        keys.add('budget_s')
        checks.require(_close(context.get('budget_s'), end - start), 'blind_original_budget_binding')
    checks.require(set(context) == keys
        and context.get('task_contract') == (method.get('task') or {}).get('kind')
        and context.get('tool_pool_id') == POOL_ID
        and context.get('problem_context') == card
        and context.get('eligible_tool_cards') == (menu or {}).get('cards'),
        'structural_common_initial_context')
    checks.require(binding.get('schema') == 'orpick-structural-selection-binding-v1'
        and binding.get('method_version') == version
        and binding.get('files_sha256') == expected
        and binding.get('canonical_selection_sha256') == digest(selection)
        and binding.get('feature_scope') == 'same_initial_problem_card_and_eligible_menu'
        and binding.get('historical_outcomes_read') is False
        and binding.get('model_calls') == binding.get('optimizer_calls') == 0,
        'structural_provenance_binding')
    checks.file_hash(work / 'STRUCTURAL_CONTEXT.json', binding.get('context_sha256'), 'structural_context_hash')
    checks.file_hash(work / 'STRUCTURAL_DECISION.json', binding.get('decision_sha256'), 'structural_decision_hash')
    first, last = binding.get('started_monotonic_s'), binding.get('finished_monotonic_s')
    checks.require(_number(first) and _number(last) and start <= first <= last <= end,
                   'structural_selection_charged_to_task_clock')
    if not trusted:
        return
    try:
        spec = importlib.util.spec_from_file_location('orpick_frozen_structural_r1_audit',
            work / 'structural_selector/selector.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        replayed = module.select_context(context)
        stable = lambda value: {k: v for k, v in value.items() if k != 'selector_elapsed_s'}
        checks.require(stable(decision) == stable(replayed), 'structural_fixed_rule_replay')
        checks.require(selection == {key: decision.get(key) for key in ('recipe_id', 'reason')},
                       'structural_selection_matches_decision')
        checks.require(_number(decision.get('selector_elapsed_s'))
                       and decision['selector_elapsed_s'] >= 0, 'structural_selector_duration')
    except (OSError, KeyError, TypeError, ValueError) as exc:
        checks.require(False, 'structural_replay_failed', type(exc).__name__)


def _ready_clock(checks, folder, intent, guard, receipt, *, start, end, method):
    """Separate protocol branch; never reinterpret legacy family timing."""
    ready = checks.read(folder / 'READY.json')
    clock = checks.read(folder / 'CLOCK.json')
    if not isinstance(ready, dict) or not isinstance(clock, dict):
        return None
    checks.require(method.get('timing_protocol') == 'ready-dispatch-v1'
        and intent.get('timing_protocol') == 'ready-dispatch-v1'
        and receipt.get('timing_protocol') == 'ready-dispatch-v1'
        and clock.get('timing_protocol') == 'ready-dispatch-v1', 'ready_protocol_binding')
    if method.get('mode_contract_version') is not None or intent.get('mode_contract_version') is not None:
        from .ready_protocol import MODE_CONTRACT, RUN_MODES
        checks.require(method.get('mode_contract_version') == intent.get('mode_contract_version')
            == receipt.get('mode_contract_version')
            and method.get('mode_contract_version') in (MODE_CONTRACT, AUTONOMOUS_CONTRACT)
            and method.get('run_mode') == intent.get('run_mode') == receipt.get('run_mode')
            and method.get('run_mode') in RUN_MODES
            and intent.get('entry_point') == 'orpick.agent.entry', 'outer_mode_binding')
    checks.require(guard.get('dispatch_clock') == clock and receipt.get('clock') == clock,
                   'ready_guard_clock_binding')
    checks.require(_close(clock.get('global_start_monotonic_s'), start)
        and _close(clock.get('global_end_monotonic_s'), end)
        and _close(clock.get('budget_s'), end - start), 'ready_deadline_binding')
    checks.require(clock.get('question_sha256') == intent.get('question_sha256')
        == method.get('question_sha256')
        and intent.get('release_sha256') == ready.get('release_sha256')
        == method.get('ready_release_sha256'), 'ready_public_input_binding')
    checks.file_hash(folder / 'READY.json', clock.get('ready_sha256'), 'ready_receipt_hash')
    checks.file_hash(folder / 'RECIPE_PYTHON.sh', ready.get('recipe_python_entry_sha256'),
                     'ready_interpreter_binding')
    stamp = ready.get('ready_monotonic_s')
    checks.require(ready.get('schema') == 'orpick-environment-ready-v1'
        and ready.get('token') == clock.get('token') == intent.get('family_token')
        and _number(stamp) and stamp == clock.get('ready_monotonic_s') and stamp <= start,
        'ready_precedes_dispatch')
    return stamp


def _outer_guard(checks, folder, *, start, end, method=None):
    intent = checks.read(folder / 'INTENT.json')
    guard = checks.read(folder / 'GUARD.json')
    receipt = checks.read(folder / 'RESULT.json')
    if not all(isinstance(x, dict) for x in (intent, guard, receipt)):
        return False
    # These markers are written by the Linux-only outer entry, not inferred
    # from the host on which this offline audit happens to run.
    linux = intent.get('platform_system') in {'Linux', 'linux'}
    engine = intent.get('guard_engine') in {'linux_proc_taskset_subreaper_v1', 'linux_cgroup_quota_subreaper_v1'}
    checks.require(linux and engine, 'missing_real_linux_guard_evidence', pending=True)
    intent_scope = intent.get('resource_scope')
    supervisor_scope = (guard.get('resource_scope') == 'guard supervisor and dedicated process family'
                        and isinstance(intent_scope, str) and 'guard supervisor' in intent_scope)
    checks.require(supervisor_scope, 'missing_outer_supervisor_resource_scope', pending=True)
    ready_mode = (method or {}).get('timing_protocol') == 'ready-dispatch-v1'
    expected_schema = 'async-ready-task-intent-v1' if ready_mode else 'async-whole-task-intent-v1'
    checks.require(intent.get('schema') == expected_schema, 'outer_guard_schema')
    ready_stamp = _ready_clock(checks, folder, intent, guard, receipt,
        start=start, end=end, method=method) if ready_mode else None
    anchor = receipt if ready_mode else intent
    checks.require(_close(anchor.get('global_start_monotonic_s'), start)
                   and _close(anchor.get('global_end_monotonic_s'), end)
                   and _close(intent.get('budget_s'), end - start), 'outer_deadline_binding')
    checks.require(intent.get('memory_mb') == 8192., 'outer_memory_budget')
    affinity = intent.get('affinity')
    policy = intent.get('cpu_limit_policy', FIXED_POLICY)
    dynamic = policy == QUOTA_POLICY
    cpu = guard.get('cpu_evidence') or {}
    boundary = dynamic and cpu.get('quota_check') == BOUNDARY_CHECK
    checks.require(not engine or intent.get('guard_engine') == ('linux_cgroup_quota_subreaper_v1' if dynamic
                   else 'linux_proc_taskset_subreaper_v1'), 'outer_cpu_guard_engine_binding')
    checks.require(policy in (FIXED_POLICY, QUOTA_POLICY), 'unknown_outer_cpu_limit_policy')
    checks.require((method or {}).get('cpu_limit_policy', FIXED_POLICY) == policy, 'outer_cpu_policy_binding')
    valid_mask = (affinity == [] if boundary else
                  isinstance(affinity, list) and (len(affinity) >= 8 if dynamic else len(affinity) == 8)
                  and all(type(v) is int and v >= 0 for v in affinity)
                  and len(set(affinity)) == len(affinity))
    checks.require(valid_mask, 'outer_cpu_budget')
    if receipt.get('intent_sha256') is not None:
        checks.file_hash(folder / 'INTENT.json', receipt['intent_sha256'], 'outer_intent_hash')
    else:
        checks.require(False, 'missing_outer_intent_hash', pending=True)
    if receipt.get('guard_sha256') is not None:
        checks.file_hash(folder / 'GUARD.json', receipt['guard_sha256'], 'outer_guard_hash')
    else:
        checks.require(False, 'missing_outer_guard_hash', pending=True)
    command = intent.get('command') or intent.get('argv')
    command_hash = intent.get('command_sha256') or intent.get('argv_sha256')
    checks.require(isinstance(command, list) and command_hash ==
        (digest(command) if ready_mode else _outer_command_digest(command)), 'outer_command_binding')
    masks = cpu.get('observed_masks') or []
    measured = (_number(cpu.get('samples')) and cpu['samples'] > 0 and (boundary or bool(masks))
                and valid_mask and cpu.get('requested_affinity') == affinity)
    mask_ok = measured and all(isinstance(mask, list) and mask
                              and set(mask).issubset(affinity) for mask in masks)
    checks.require(measured, 'missing_outer_cpu_samples', pending=True)
    affinity_ok = bool(measured and (quota_evidence_valid(cpu) if dynamic else mask_ok)
                      and not cpu.get('affinity_violations'))
    checks.require(cpu.get('limit_policy', FIXED_POLICY) == policy, 'outer_cpu_enforcement_binding')
    rss = guard.get('peak_rss_mb')
    sampled_limits = bool(affinity_ok and _number(rss) and 0 <= rss <= 8192.
                        and guard.get('guard_reason') not in {'memory_limit', 'cpu_affinity_violation', 'cpu_quota_violation'})
    state = guard.get('session_control') or {}
    exited = state.get('process_tree_exited') is True
    containment = state.get('family_verified') is True and exited
    resources_ok = bool(sampled_limits and containment and linux and engine)
    checks.require(receipt.get('process_tree_exited') is exited, 'outer_exit_receipt_mismatch')
    checks.require(receipt.get('resource_valid') is resources_ok, 'outer_resource_receipt_mismatch')
    checks.require(receipt.get('containment_valid') is containment, 'outer_containment_receipt_mismatch')
    checks.require(containment, 'unverified_whole_task_process_family', pending=True)
    family = checks.read(folder / 'FAMILY.json')
    if isinstance(family, dict):
        checks.file_hash(folder / 'FAMILY.json', receipt.get('family_sha256'), 'outer_family_hash')
        checks.require(family.get('schema') == 'linux-process-family-v1'
                       and family.get('token') == intent.get('family_token')
                       and family.get('subreaper_verified') is True
                       and family.get('pid') == state.get('worker_pid')
                       and family.get('birth') == state.get('worker_birth')
                       and _number(family.get('ready_monotonic_s'))
                       and ((ready_mode and _number(ready_stamp)
                             and family['ready_monotonic_s'] <= ready_stamp <= start)
                            or (not ready_mode and start <= family['ready_monotonic_s'])),
                       'outer_family_identity')
        reaped = family.get('all_children_reaped') is True
        checks.require(state.get('family_all_children_reaped') is reaped, 'outer_family_waitall_mismatch')
        checks.require(not exited or reaped or state.get('termination_family_quiesced') is True, 'unproven_outer_family_exit')
    exit_time = (guard.get('session_control') or {}).get('exit_monotonic_s')
    on_time = _number(exit_time) and start <= exit_time <= end
    checks.require(receipt.get('worker_exit_before_deadline') is on_time, 'outer_deadline_receipt_mismatch')
    normal = guard.get('returncode') == 0 and guard.get('guard_reason') is None
    return bool(linux and engine and supervisor_scope and resources_ok and exited and on_time and normal)


def _audit_session(work_dir, output_dir, outer_guard_dir=None):
    """Return protocol acceptance separately from the task's delivered success.

    Paths name saved, already-finished artifacts. No files are modified. Missing
    evidence returns ``status='pending'``; contradictory evidence is rejected.
    """
    checks = _Checks()
    work, output = Path(work_dir), Path(output_dir)
    outer = Path(outer_guard_dir) if outer_guard_dir is not None else output.with_name(output.name + '.outer_guard')
    plan = checks.read(work / 'session/SESSION_PLAN.json')
    outcome = checks.read(work / 'session/SESSION_OUTCOME.json')
    method = checks.read(work / 'METHOD.json')
    autonomous = isinstance(method, dict) and method.get('mode_contract_version') == AUTONOMOUS_CONTRACT
    selection = {} if autonomous else checks.read(work / 'SELECTION.json')
    delivery = checks.read(output / 'DELIVERY.json')
    ack = checks.read(work / 'DELIVERY_ACK.json')
    base = {'schema': 'orpick-async-session-audit-v1', 'work_dir': str(work),
            'output_dir': str(output), 'outer_guard_dir': str(outer),
            'optimizer_calls': 0, 'model_calls': 0}
    if not all(isinstance(v, dict) for v in (plan, outcome, method, selection, delivery, ack)):
        return _result(base, checks, False, False, None)
    plan_hash = plan.get('plan_sha256')
    checks.require(plan_hash == digest({k: v for k, v in plan.items() if k != 'plan_sha256'}), 'session_plan_hash')
    checks.require(outcome.get('plan_sha256') == plan_hash, 'outcome_plan_binding')
    if autonomous:
        from .autonomous_session import AutonomousPolicy
    session_kind = 'autonomous' if autonomous else 'async'
    checks.require(plan.get('schema') == f'orpick-{session_kind}-session-v1'
                   and outcome.get('schema') == f'orpick-{session_kind}-session-outcome-v1', 'session_schema')
    try:
        policy = (AutonomousPolicy if autonomous else ReviewPolicy)(**plan['policy'])
        task = TaskContract.model_validate(plan['task'])
        start, end = plan['global_start_monotonic_s'], plan['global_end_monotonic_s']
        if not (_number(start) and _number(end) and 0 < end - start):
            raise ValueError('invalid global task clock')
    except (KeyError, TypeError, ValueError) as exc:
        checks.require(False, 'invalid_session_plan', type(exc).__name__)
        return _result(base, checks, False, False, delivery.get('routing_mode'))
    checks.require(plan.get('single_active_recipe') is True
                   and plan.get('review_while_solver_runs') is True
                   and plan.get('automatic_model_retry') is False
                   and plan.get('new_algorithmic_bounds') is False, 'session_semantics')
    candidates = plan.get('candidate_ids') or []
    checks.require(len(candidates) == len(set(candidates)) and bool(candidates)
                   and set(candidates).issubset(recipe_ids(include_native=True)), 'session_candidate_menu')
    checks.require(method.get('harness_version') == f'{session_kind}-session-v1'
                   and method.get('policy') == plan['policy']
                   and method.get('pool_id') == POOL_ID
                   and method.get('task') == task.model_dump()
                   and method.get('global_start_monotonic_s') == start
                   and method.get('global_end_monotonic_s') == end
                   and method.get('all_online_costs_charged') is True, 'method_plan_binding')
    if autonomous:
        checks.require(method.get('run_mode') == delivery.get('run_mode') == 'orpick-switch'
                       and delivery.get('mode_contract_version') == method['mode_contract_version']
                       and delivery.get('harness_version') == method['harness_version'], 'autonomous_mode_binding')
    elif method.get('mode_contract_version') is not None:
        from .ready_protocol import MODE_CONTRACT, RUN_MODES
        mode = method.get('run_mode')
        checks.require(method.get('mode_contract_version') == MODE_CONTRACT and mode in RUN_MODES,
                       'execution_mode_contract')
        checks.require(delivery.get('run_mode') == mode
            and delivery.get('mode_contract_version') == MODE_CONTRACT, 'published_mode_binding')
        if mode == 'orpick':
            checks.require(not policy.review_fractions and policy.max_switches == 0
                and outcome.get('review_count') == 0 and outcome.get('switch_count') == 0
                and outcome.get('switch_attempt_count', 0) == 0
                and not any((work / 'session').glob('REVIEW_*'))
                and not any((work / 'reviews').glob('*')), 'orpick_no_review_or_switch')
        elif mode == 'orpick-switch':
            checks.require(len(policy.review_fractions) == 1 and policy.max_switches == 1,
                           'orpick_switch_one_review_policy')
    id_scheme = method.get('recipe_id_scheme')
    checks.require(id_scheme in (None, METHOD_ID_SCHEME), 'unknown_recipe_id_scheme')
    reason_policy = method.get('selection_reason_policy')
    checks.require(reason_policy in (None, SELECTION_REASON_PREVIEW_POLICY),
                   'unknown_selection_reason_policy')
    from .async_service import REVIEW_TEXT_POLICY
    review_text_policy = method.get('review_text_policy')
    checks.require(review_text_policy in (None, REVIEW_TEXT_POLICY),
                   'unknown_review_text_policy')
    _model_configuration_provenance(checks, work, method,
                                    phases=('actions',) if autonomous else ('selection', 'reviews'))
    if not autonomous:
        _model_exchange_lifecycle_provenance(checks, work, method, outcome)
    for key, value in outcome.items():
        checks.require(delivery.get(key) == value, 'published_outcome_mismatch', key)
    checks.require(delivery.get('task') == task.model_dump()
                   and delivery.get('original_ir_sha256') == plan.get('original_ir_sha256')
                   and delivery.get('instance_id') == plan.get('instance_id')
                   and delivery.get('pool_id') == POOL_ID, 'delivery_original_task_binding')
    mode = delivery.get('routing_mode')
    checks.require(mode in {'LLM', 'development_control', 'structural_expert_r1', 'blind_expert_r1'}, 'missing_decision_provenance')
    if autonomous:
        checks.require(mode == 'LLM' and isinstance(method.get('model_configuration'), dict)
                       and not (work / 'SELECTION.json').exists()
                       and not any((work / 'selection').glob('*'))
                       and not any((work / 'reviews').glob('*')), 'autonomous_llm_actions_only')
    elif mode == 'LLM':
        _selection_provenance(checks, work, selection, candidates, id_scheme=id_scheme,
                              reason_policy=reason_policy)
    if mode in {'structural_expert_r1', 'blind_expert_r1'}:
        from .async_service import BLIND_RULE_VERSION
        checks.require((mode == 'blind_expert_r1') ==
            (method.get('initial_selection_policy') == BLIND_RULE_VERSION), 'expert_label_binding')
        _structural_selection_provenance(checks, work, method, selection, policy, outcome, start, end)
    else:
        checks.require(method.get('initial_selection_policy') is None
            and not any((work / 'structural_selector').glob('*'))
            and not any(work.glob('STRUCTURAL_*.json')), 'unexpected_structural_selection_provenance')
    stages = outcome.get('stages') or []
    minimum = 0 if outcome.get('reason') == 'initial_launch_failed' else 1
    if not autonomous:
        checks.require(minimum <= len(stages) <= policy.max_switches + 1, 'recipe_stage_count')
    checks.require(outcome.get('switch_count') == max(0, len(stages) - 1), 'switch_count_mismatch')
    attempts = outcome.get('switch_attempt_count', outcome.get('switch_count'))
    checks.require(type(attempts) is int and outcome.get('switch_count') <= attempts
                   and (autonomous or attempts <= policy.max_switches), 'switch_attempt_count')
    checks.require(outcome.get('all_recipe_processes_exited') is True, 'recipe_exit_unconfirmed', pending=True)
    event_file = work / 'session/EVENTS.jsonl'
    never_dispatched = autonomous and outcome.get('action_count') == 0 and not stages and not event_file.exists()
    events = [] if never_dispatched else _json_lines(checks, event_file)
    stamps = [e.get('monotonic_s') for e in events]
    checks.require(all(_number(t) and start <= t for t in stamps)
                   and stamps == sorted(stamps), 'event_clock_order')
    by_stage, problems = {}, {}
    for i, stage in enumerate(stages):
        sid = 'stage-%d' % i
        if not isinstance(stage, dict):
            checks.require(False, 'invalid_stage', sid)
            continue
        rid = stage.get('recipe_id')
        checks.require(stage.get('stage_id') == sid and rid in candidates, 'stage_identity', sid)
        frozen = checks.read(work / sid / 'FROZEN_CALL.json')
        if not isinstance(frozen, dict):
            continue
        request, binding = frozen.get('request') or {}, stage.get('binding') or {}
        checks.require(frozen.get('plan_sha256') == plan_hash
                       and frozen.get('call_sha256') == digest(request)
                       and binding == {k: frozen.get(k) for k in ('call_sha256', 'plan_sha256')}, 'frozen_call_binding', sid)
        stage_task = task
        if autonomous:
            from ..toolchains.tasks import autonomous_stage_task
            stage_task = autonomous_stage_task(rid, task)
        checks.require(request.get('tool_id') == rid and request.get('pool_id') == POOL_ID
                       and request.get('task') == stage_task.model_dump(), 'frozen_original_task', sid)
        session = request.get('session') or {}
        checks.require(session.get('stage_id') == sid
                       and session.get('observation_interval_s') == policy.observation_interval_s, 'frozen_session_binding', sid)
        if autonomous:
            checks.require(session.get('mode_contract_version') == method['mode_contract_version'],
                           'worker_mode_contract', sid)
        if method.get('mode_contract_version') is not None:
            checks.require(session.get('enabled') is (method.get('run_mode') == 'orpick-switch'),
                           'mode_observation_transport_binding', sid)
        execution, budget = request.get('execution') or {}, request.get('budget') or {}
        checks.require(execution == {'policy': 'shared_global_deadline_v1', 'hard_end_monotonic_s': end}
                       and budget.get('memory_mb') == 8192.
                       and _number(budget.get('time_s')) and 0 < budget['time_s'] <= end - start
                       and stage.get('allowance_s') == budget.get('time_s'), 'stage_budget_binding', sid)
        try:
            problem = prepare_instance(request['instance'])
            problems[sid] = problem
            checks.require(model_digest(problem) == plan.get('original_ir_sha256')
                           and request['instance']['instance_id'] == plan.get('instance_id'), 'frozen_model_binding', sid)
            if autonomous:
                checks.require(isinstance(request.get('parameters'), dict)
                               and request['parameters'] == stage.get('parameters'), 'applied_stage_configuration', sid)
            else:
                checks.require(request.get('parameters') == fixed_parameters(rid, problem, task), 'changed_recipe_parameters', sid)
        except (KeyError, TypeError, ValueError) as exc:
            checks.require(False, 'invalid_frozen_problem', f'{sid}: {type(exc).__name__}')
        launches = [e for e in events if e.get('kind') == 'recipe_started' and e.get('stage_id') == sid]
        checks.require(len(launches) == 1 and launches[0].get('recipe_id') == rid, 'stage_launch_event', sid)
        checks.require(_number(stage.get('launch_monotonic_s')) and start <= stage['launch_monotonic_s'] <= end, 'stage_launch_time', sid)
        by_stage[sid] = {'stage': stage, 'binding': binding, 'request': request}
        if i == 0:
            checks.require((autonomous or selection.get('recipe_id') == rid) and 'initial_incumbent_ref' not in request, 'initial_selection_binding')
        else:
            prev = stages[i - 1]
            barrier = [e for e in events if e.get('kind') == 'switch_exit_barrier'
                       and e.get('stage_id') == prev.get('stage_id') and e.get('process_tree_exited') is True
                       and _number(e.get('monotonic_s')) and e['monotonic_s'] <= stage['launch_monotonic_s']]
            checks.require(bool(barrier), 'missing_switch_exit_barrier')
            guard = checks.read(work / prev['stage_id'] / 'call/GUARD.json', optional=True)
            proof = (guard.get('session_control') or {}) if isinstance(guard, dict) else prev.get('exit_evidence') or {}
            checks.require(bool(proof), 'missing_stage_exit_evidence', prev['stage_id'], pending=True)
            checks.require(proof.get('process_tree_exited') is True
                           and _number(proof.get('exit_monotonic_s'))
                           and proof['exit_monotonic_s'] <= stage['launch_monotonic_s'], 'overlapping_recipe_process_trees')
    if autonomous:
        from .autonomous_acceptance import audit_actions
        audit_actions(checks, work, method, plan, outcome, events, by_stage, task)
    else:
        _reviews(checks, work, plan, outcome, events, by_stage, policy, task, mode, start, end,
                 id_scheme=id_scheme, text_policy=review_text_policy)
        _review_text_provenance(checks, work, id_scheme=id_scheme, text_policy=review_text_policy)
    verified = _artifacts(checks, outcome, by_stage, problems, task, plan, work)
    if autonomous:
        from .autonomous_acceptance import verify_witnesses
        verify_witnesses(checks, verified, problems)
    for sid, entry in by_stage.items():
        ref = entry['request'].get('initial_incumbent_ref')
        if ref is None:
            continue
        checks.require(sid != 'stage-0' and isinstance(ref, dict), 'invalid_initial_incumbent_stage', sid)
        if isinstance(ref, dict):
            origins = [v for v in verified if v['stage_id'] != sid and
                       (not autonomous or int(v['stage_id'][6:]) < int(sid[6:])) and
                       str(Path(v['folder']) / 'VALUES.json.gz') == ref.get('path') and
                       v.get('values_sha256') == ref.get('sha256') and
                       _close(v.get('objective'), ref.get('objective'))]
            checks.require(bool(origins) and ref.get('original_ir_sha256') == plan['original_ir_sha256']
                           and ref.get('instance_id') == plan['instance_id'], 'initial_incumbent_origin_binding', sid)
    claimed = outcome.get('delivery') or {}
    requirement = _delivery(checks, claimed, verified, by_stage, problems, task, plan, work, output)
    checks.require(ack.get('requirement_met') is requirement, 'delivery_ack_requirement')
    checks.require(ack.get('global_start_monotonic_s') == start
                   and ack.get('global_end_monotonic_s') == end, 'ack_global_clock')
    classification = classify_delivery({**ack, 'requirement_met': requirement},
                                       task_deadline_s=end - start, execution_limit_s=end - start)
    for key, value in classification.items():
        checks.require(ack.get(key) == value, 'delivery_classification_mismatch', key)
    published = ack.get('publication') or {}
    checks.require(published.get('published') is True and ack.get('published_and_read_back') is True, 'publication_not_confirmed', pending=True)
    hashes = published.get('files_sha256') or {}
    checks.file_hash(output / 'DELIVERY.json', hashes.get('DELIVERY.json'), 'published_delivery_hash')
    if claimed.get('primal_valid'):
        checks.file_hash(output / 'SOLUTION.json.gz', hashes.get('SOLUTION.json.gz'), 'published_solution_hash')
    checks.require(method.get('timing_protocol') in (None, 'ready-dispatch-v1'), 'unknown_timing_protocol')
    outer_valid = _outer_guard(checks, outer, start=start, end=end, method=method)
    return _result(base, checks, bool(classification['task_success'] and outer_valid), requirement, mode)


def _reviews(checks, work, plan, outcome, events, by_stage, policy, task, mode, start, end,
             *, id_scheme=None, text_policy=None):
    count = outcome.get('review_count')
    if not checks.require(type(count) is int and 0 <= count <= len(policy.review_fractions), 'review_count'):
        return
    decisions = outcome.get('decisions') or []
    checks.require(len(decisions) <= count, 'too_many_decisions')
    seen, applied_switches = set(), 0
    for i in range(count):
        snapshot = checks.read(work / 'session' / ('REVIEW_%02d_SNAPSHOT.json' % i))
        if not isinstance(snapshot, dict):
            continue
        key = snapshot.get('snapshot_id')
        checks.require(key == digest({k: v for k, v in snapshot.items() if k != 'snapshot_id'}), 'review_snapshot_hash', i)
        checks.require(snapshot.get('review_index') == i and snapshot.get('task') == task.model_dump()
                       and snapshot.get('original_ir_sha256') == plan.get('original_ir_sha256')
                       and snapshot.get('stage_id') in by_stage, 'review_snapshot_binding', i)
        checks.require(_number(snapshot.get('snapshot_monotonic_s'))
                       and start <= snapshot['snapshot_monotonic_s'] <= end, 'review_snapshot_clock', i)
        if _number(snapshot.get('snapshot_monotonic_s')):
            checks.require(_close(snapshot.get('remaining_global_s'), end - snapshot['snapshot_monotonic_s']), 'review_remaining_budget', i)
        started = [e for e in events if e.get('kind') == 'review_started' and e.get('snapshot_id') == key]
        checks.require(len(started) == 1 and started[0].get('recipe_continues') is True, 'review_start_event', i)
        record = checks.read(work / 'session' / ('REVIEW_%02d_DECISION.json' % i), optional=True)
        if record is None:
            checks.require(any(e.get('kind') == 'review_not_applied' and e.get('snapshot_id') == key for e in events), 'unaccounted_review', i)
            continue
        checks.require(record in decisions and record.get('snapshot_id') == key and key not in seen, 'decision_snapshot_binding', i)
        seen.add(key)
        times = [snapshot.get('snapshot_monotonic_s'), record.get('started_monotonic_s'),
                 record.get('finished_monotonic_s'), record.get('revalidated_monotonic_s')]
        checks.require(all(_number(t) for t in times) and times == sorted(times), 'decision_clock_order', i)
        if all(_number(t) for t in (times[0], times[-1])):
            checks.require(_close(record.get('decision_age_s'), times[-1] - times[0]), 'decision_age_mismatch', i)
        latest = record.get('latest_verified_state') or {}
        checks.require(latest.get('task_contract') == task.kind and type(latest.get('requirement_met')) is bool, 'missing_action_revalidation', i)
        applied_events = [e for e in events if e.get('kind') == 'review_decision' and e.get('snapshot_id') == key]
        checks.require(len(applied_events) == 1 and applied_events[0].get('outcome') == record.get('outcome'), 'decision_event_binding', i)
        raw = record.get('raw_action') or {}
        if record.get('applied'):
            checks.require(isinstance(raw, dict) and raw.get('snapshot_id') == key
                           and raw.get('action') in {'continue', 'deliver', 'switch'}, 'applied_invalid_decision', i)
            if raw.get('action') == 'deliver':
                checks.require(latest.get('requirement_met') is True, 'unverified_model_delivery', i)
            if raw.get('action') == 'switch':
                applied_switches += 1
                checks.require(raw.get('recipe_id') in snapshot.get('eligible_target_ids', [])
                               and snapshot.get('switches_remaining', 0) > 0, 'ineligible_applied_switch', i)
                checks.require(not (task.kind in {'F', 'C'} and latest.get('requirement_met')), 'stale_switch_after_target_met', i)
                checks.require(len(by_stage) == 2 and by_stage['stage-1']['stage']['recipe_id'] == raw.get('recipe_id'), 'switch_target_binding', i)
        if mode == 'LLM':
            prefix = work / 'reviews' / ('review_%02d' % i)
            request = checks.read(str(prefix) + '_request.json')
            intent = checks.read(str(prefix) + '_intent.json')
            response = checks.read(str(prefix) + '_response.json', optional=True)
            error = checks.read(str(prefix) + '_error.json', optional=True)
            checks.require(isinstance(request, dict) and isinstance(intent, dict)
                           and intent.get('request_sha256') == digest(request), 'review_model_request_binding', i)
            checks.require((response is None) != (error is None), 'review_model_terminal_evidence', i)
            if isinstance(request, dict):
                try:
                    user = [m for m in request['messages'] if m['role'] == 'user'][-1]
                    context = json.loads(user['content'])
                    expected = model_recipe_view(snapshot) if id_scheme == METHOD_ID_SCHEME else snapshot
                    checks.require(context['review'] == expected, 'review_model_snapshot_binding', i)
                    if id_scheme == METHOD_ID_SCHEME:
                        _method_menu_binding(checks, work, context, i)
                except (KeyError, TypeError, ValueError, IndexError):
                    checks.require(False, 'review_model_snapshot_binding', i)
            if isinstance(response, dict):
                from .async_service import _review_action
                try:
                    checks.require(_review_action(response,
                        resolve_method_ids=id_scheme == METHOD_ID_SCHEME,
                        text_policy=text_policy) == record.get('raw_action'),
                        'review_response_action_binding', i)
                except (KeyError, ValueError, TypeError):
                    checks.require(not record.get('applied'), 'malformed_review_applied', i)
            else:
                checks.require(not record.get('applied'), 'failed_review_applied', i)
    checks.require(len(seen) == len(decisions), 'unbound_decision_record')
    checks.require(applied_switches == outcome.get('switch_count') and applied_switches <= policy.max_switches, 'applied_switch_count')
    anchored = [e for e in events if e.get('kind') == 'review_schedule_anchored']
    if count:
        checks.require(len(anchored) == 1, 'missing_first_recipe_review_clock')
        if len(anchored) == 1:
            anchor = anchored[0]
            origin = anchor.get('first_recipe_started_s')
            if checks.require(_number(origin) and start <= origin <= end, 'invalid_review_clock_origin'):
                first = by_stage.get('stage-0') or {}
                guard = checks.read(work / 'stage-0/call/GUARD.json', optional=True)
                proof = (guard.get('session_control') or {}) if isinstance(guard, dict) else (first.get('stage') or {}).get('exit_evidence') or {}
                checks.require(_number(proof.get('started_monotonic_s')), 'missing_first_worker_start_evidence', pending=True)
                if _number(proof.get('started_monotonic_s')):
                    checks.require(_close(proof['started_monotonic_s'], origin), 'review_not_anchored_to_first_worker')
                due = [origin + (end - origin) * f for f in policy.review_fractions]
                checks.require(_close(anchor.get('remaining_at_first_start_s'), end - origin)
                               and anchor.get('review_at_s') == due, 'review_schedule_mismatch')
                for i in range(count):
                    ss = checks.read(work / 'session' / ('REVIEW_%02d_SNAPSHOT.json' % i), optional=True)
                    if isinstance(ss, dict) and _number(ss.get('snapshot_monotonic_s')):
                        checks.require(ss['snapshot_monotonic_s'] >= due[i], 'review_before_configured_time', i)


def _review_text_provenance(checks, work, *, id_scheme=None, text_policy=None):
    """Bind optional transport-marker handling without rewriting raw replies."""
    from .async_service import _review_action
    folder = work / 'reviews'
    receipts = {p.name for p in folder.glob('*_text_normalization.json')}
    if text_policy is None:
        checks.require(not receipts, 'undeclared_review_text_normalization')
        return
    bound_receipts = set()
    for path in sorted(folder.glob('*_response.json')):
        stage = path.name[:-len('_response.json')]
        name = stage + '_text_normalization.json'
        response = checks.read(path)
        if not isinstance(response, dict):
            continue
        try:
            normalization = {}
            _review_action(response, resolve_method_ids=id_scheme == METHOD_ID_SCHEME,
                           text_policy=text_policy, normalization_record=normalization)
            normalization['response_artifact_sha256'] = sha(path)
        except (KeyError, TypeError, ValueError):
            checks.require(name not in receipts, 'malformed_review_has_normalization', stage)
            continue
        # A controller cutoff can occur after the raw response is saved but
        # before its daemon finishes parsing. Only a consumed decision requires
        # the receipt; any receipt present must still bind exactly to the raw.
        decision_path = work / 'session' / (stage.upper() + '_DECISION.json')
        if decision_path.exists() or name in receipts:
            bound_receipts.add(name)
            checks.require(checks.read(folder / name) == normalization,
                           'review_text_normalization_binding', stage)
    checks.require(receipts == bound_receipts, 'review_text_normalization_closure')


def _method_menu_binding(checks, work, context, detail=''):
    """Verify the model view against saved canonical cards, without editing either."""
    if not checks.require(isinstance(context, dict), 'model_method_menu_binding', detail):
        return
    checks.require(context.get('recipe_id_scheme') == METHOD_ID_SCHEME,
                   'model_recipe_id_scheme_binding', detail)
    menu = checks.read(work / 'AGENT_MENU.json')
    checks.require(isinstance(menu, dict) and isinstance(menu.get('cards'), list)
                   and context.get('tool_cards') == model_recipe_view(menu['cards']),
                   'model_method_menu_binding', detail)


def _model_configuration_provenance(checks, work, method, *, phases=('selection', 'reviews')):
    """Bind explicit settings on every request, including unconsumed reviews."""
    configuration = method.get('model_configuration')
    if configuration is None:
        checks.require('model_configuration_sha256' not in method,
                       'unbound_model_configuration')
    else:
        from .async_service import MODEL_CONFIGURATION_SCHEMA, _endpoint, _registered_model_route
        valid = (isinstance(configuration, dict)
            and set(configuration) == {'schema', 'provider', 'model', 'base_url', 'generation_options'}
            and configuration.get('schema') == MODEL_CONFIGURATION_SCHEMA
            and configuration.get('provider') in ('openai', 'vllm', 'anthropic')
            and isinstance(configuration.get('model'), str) and bool(configuration['model'])
            and (configuration.get('base_url') is None or isinstance(configuration['base_url'], str))
            and isinstance(configuration.get('generation_options'), dict))
        if not checks.require(valid, 'invalid_model_configuration'):
            return
        try:
            _endpoint(configuration['base_url'])
            valid_route = _registered_model_route(configuration['provider'], configuration['model'],
                                                  configuration['base_url'])
        except (TypeError, ValueError):
            valid_route = False
        checks.require(valid_route, 'invalid_model_configuration_route')
        options = configuration['generation_options']
        allowed = {'reasoning_effort', 'extra_body', 'temperature', 'response_format', 'stream', 'service_tier'}
        valid_options = set(options).issubset(allowed)
        if 'response_format' in options:
            valid_options = valid_options and options['response_format'] == {'type': 'json_object'}
        if 'reasoning_effort' in options:
            valid_options = valid_options and options['reasoning_effort'] in ('low', 'medium', 'high', 'xhigh', 'max')
        checks.require(valid_options, 'invalid_model_generation_options')
        checks.require(method.get('model_configuration_sha256') == digest(configuration),
                       'method_model_configuration_binding')
    for phase in phases:
        folder = work / phase
        prefixes = {p.name[:-len(suffix)] for suffix in ('_request.json', '_intent.json')
                    for p in folder.glob('*' + suffix)}
        for prefix in sorted(prefixes):
            path = folder / (prefix + '_request.json')
            request = checks.read(path)
            if not isinstance(request, dict):
                checks.require(False, 'invalid_model_request', path.name)
                continue
            if configuration is None:
                checks.require('generation_options' not in request
                    and 'model_configuration_sha256' not in request,
                    'unbound_model_generation_options', path.name)
            else:
                intent = checks.read(path.with_name(prefix + '_intent.json'))
                checks.require(isinstance(intent, dict)
                    and intent.get('request_sha256') == digest(request),
                    'configured_model_request_binding', path.name)
                checks.require(request.get('generation_options') == configuration['generation_options']
                    and request.get('model_configuration_sha256') == digest(configuration)
                    and request.get('model') == configuration['model']
                    and ('temperature' not in configuration['generation_options']
                         or request.get('temperature') == configuration['generation_options']['temperature']),
                    'model_request_configuration_binding', path.name)


def _model_exchange_lifecycle_provenance(checks, work, method, outcome):
    """New lifecycle records distinguish local abandonment from an API error."""
    version = method.get('model_exchange_lifecycle')
    if version is None:
        return  # Historical records are not retrofitted with a new terminal kind.
    from .async_service import MODEL_EXCHANGE_LIFECYCLE
    if not checks.require(version == MODEL_EXCHANGE_LIFECYCLE, 'unknown_model_exchange_lifecycle'):
        return

    def abandoned_binding(marker, stage, *, before_request=False):
        valid = (isinstance(marker, dict) and marker.get('schema') == version
            and marker.get('stage') == stage and marker.get('reason') == outcome.get('reason')
            and marker.get('model_configuration_sha256') == method.get('model_configuration_sha256')
            and marker.get('applied') is False and marker.get('completion_observed') is False
            and marker.get('remote_cancellation_confirmed') is False
            and marker.get('http_attempts') is None and marker.get('usage') is None
            and 'error_type' not in marker and 'latency_s' not in marker
            and _number(marker.get('cutoff_monotonic_s'))
            and _number(method.get('global_start_monotonic_s'))
            and _number(method.get('global_end_monotonic_s'))
            and method['global_start_monotonic_s'] <= marker['cutoff_monotonic_s']
                <= method['global_end_monotonic_s'])
        if not checks.require(valid, 'invalid_abandoned_model_record', stage):
            return
        try:
            number = int(stage.removeprefix('review_'))
            if (stage != 'review_%02d' % number or type(outcome.get('review_count')) is not int
                    or not 0 <= number < outcome['review_count']):
                raise ValueError('invalid review stage')
            snapshot = checks.read(work / 'session' / ('REVIEW_%02d_SNAPSHOT.json' % number))
            checks.require(isinstance(snapshot, dict)
                and marker.get('snapshot_id') == snapshot.get('snapshot_id')
                and _number(snapshot.get('snapshot_monotonic_s'))
                and snapshot['snapshot_monotonic_s'] <= marker['cutoff_monotonic_s'],
                'abandoned_review_snapshot_binding', stage)
            checks.require(not any(d.get('snapshot_id') == marker.get('snapshot_id') and d.get('applied')
                for d in outcome.get('decisions', [])), 'abandoned_review_was_applied', stage)
        except (ValueError, TypeError):
            checks.require(False, 'invalid_abandoned_review_stage', stage)
        expected = ('review_abandoned_before_request' if before_request
                    else 'model_request_abandoned_by_controller')
        checks.require(marker.get('status') == expected, 'invalid_abandoned_model_status', stage)

    for phase in ('selection', 'reviews'):
        folder = work / phase
        suffixes = ('_request.json', '_intent.json', '_response.json', '_error.json', '_abandoned.json')
        stages = {p.name[:-len(suffix)] for suffix in suffixes for p in folder.glob('*' + suffix)}
        for stage in sorted(stages):
            request_path, intent_path = folder / (stage + '_request.json'), folder / (stage + '_intent.json')
            request, intent = checks.read(request_path), checks.read(intent_path)
            checks.require(isinstance(request, dict) and isinstance(intent, dict)
                and intent.get('request_sha256') == digest(request), 'lifecycle_request_intent_binding', stage)
            terminals = {kind: checks.read(folder / (stage + '_' + kind + '.json'), optional=True)
                         for kind in ('response', 'error', 'abandoned')}
            checks.require(sum(value is not None for value in terminals.values()) == 1,
                           'model_exchange_terminal_count', phase + '/' + stage)
            marker = terminals['abandoned']
            if marker is not None:
                checks.require(phase == 'reviews', 'only_reviews_may_be_abandoned', stage)
                abandoned_binding(marker, stage)
                if isinstance(marker, dict) and isinstance(request, dict) and isinstance(intent, dict):
                    checks.require(marker.get('request_sha256') == digest(request)
                        and marker.get('request_artifact_sha256') == sha(request_path)
                        and marker.get('intent_artifact_sha256') == sha(intent_path)
                        and _number(marker.get('cutoff_monotonic_s'))
                        and _number(intent.get('started_monotonic_s'))
                        and intent['started_monotonic_s'] <= marker['cutoff_monotonic_s'],
                        'abandoned_model_request_binding', stage)
        for path in sorted(folder.glob('*_not_started.json')):
            stage = path.name[:-len('_not_started.json')]
            checks.require(phase == 'reviews' and stage not in stages,
                           'abandoned_before_request_was_started', stage)
            abandoned_binding(checks.read(path), stage, before_request=True)


def _selection_provenance(checks, work, selected, candidates, *, id_scheme=None,
                          reason_policy=None):
    folder = work / 'selection'
    turns = checks.read(folder / 'MODEL_TURNS.json')
    if not isinstance(turns, dict):
        return
    records = turns.get('turns') or []
    checks.require(1 <= len(records) <= 3 and turns.get('model_requests_started') == len(records)
                   and turns.get('optimizer_probe_calls') == 0, 'initial_model_turns')
    expected_normalization_files = set()
    for i, turn in enumerate(records):
        stage = 'selection' if i == 0 else 'selection_%02d' % i
        checks.require(turn.get('stage') == stage, 'initial_model_turn_order')
        if i != len(records) - 1:
            checks.require('normalization_file' not in turn,
                           'selection_reason_normalization_on_read_turn')
        request = checks.read(folder / (stage + '_request.json'))
        intent = checks.read(folder / (stage + '_intent.json'))
        response = checks.read(folder / (stage + '_response.json'))
        checks.require(isinstance(request, dict) and isinstance(intent, dict)
                       and intent.get('request_sha256') == digest(request), 'initial_model_request_binding')
        if id_scheme == METHOD_ID_SCHEME and isinstance(request, dict):
            try:
                # Later selection turns append raw-data observations. The
                # initial user context still owns the immutable tool menu.
                user = [m for m in request['messages'] if m['role'] == 'user'][0]
                _method_menu_binding(checks, work, json.loads(user['content']), i)
            except (KeyError, TypeError, ValueError, IndexError):
                checks.require(False, 'model_method_menu_binding', i)
        if i == len(records) - 1 and isinstance(response, dict):
            from .toolchain import normalize_action
            try:
                normalization = {}
                action, _ = normalize_action(response, stage='selection', eligible_ids=candidates,
                    resolve_method_ids=id_scheme == METHOD_ID_SCHEME,
                    reason_policy=reason_policy, normalization_record=normalization)
                checks.require(action == selected, 'initial_model_selection_binding')
                if reason_policy is not None:
                    name = stage + '_selection_normalization.json'
                    expected_normalization_files.add(name)
                    checks.require(turn.get('normalization_file') == name,
                                   'initial_selection_normalization_reference')
                    checks.require(checks.read(folder / name) == normalization,
                                   'initial_selection_reason_normalization_binding')
                else:
                    checks.require('normalization_file' not in turn,
                                   'undeclared_selection_reason_normalization')
            except (KeyError, TypeError, ValueError):
                checks.require(False, 'initial_model_selection_unparseable')
    checks.require({p.name for p in folder.glob('*_selection_normalization.json')}
                   == expected_normalization_files, 'selection_reason_normalization_closure')


def _artifacts(checks, outcome, by_stage, problems, task, plan, work):
    verified = []
    for row in outcome.get('accepted_artifacts') or []:
        sid = row.get('stage_id')
        if not checks.require(sid in by_stage and sid in problems, 'artifact_stage_binding', sid):
            continue
        stage, problem = by_stage[sid]['stage'], problems[sid]
        folder = Path(row.get('folder', ''))
        # Session-pinned artifacts live under the work root; terminal artifacts
        # do too. Do not follow arbitrary references supplied by a model.
        if not checks.require(folder.resolve().is_relative_to(work.resolve()), 'artifact_outside_session', folder):
            continue
        native = checks.read(folder / 'RESULT.json')
        if not isinstance(native, dict):
            continue
        checks.file_hash(folder / 'RESULT.json', row.get('result_sha256'), 'accepted_result_hash')
        checks.file_hash(folder / 'VALUES.json.gz', row.get('values_sha256'), 'accepted_witness_hash')
        binding = by_stage[sid]['binding']
        checks.require(row.get('binding') == binding and all(native.get(k) == v for k, v in binding.items()), 'accepted_artifact_binding', sid)
        checks.require(row.get('recipe_id') == stage['recipe_id'] and type(row.get('live_snapshot')) is bool, 'accepted_artifact_provenance', sid)
        result = native.get('result') or {}
        contract = (result.get('receipt') or {}).get('task_contract') or {}
        checks.require(contract.get('original_ir_sha256') == plan.get('original_ir_sha256')
                       and contract.get('request') == by_stage[sid]['request'].get('task')
                       and contract.get('tool') == stage['recipe_id']
                       and native.get('values_sha256') == row.get('values_sha256'), 'accepted_original_task_binding', sid)
        proof = row.get('resource_guard')
        if not isinstance(proof, dict):
            checks.require(False, 'missing_accepted_resource_proof', sid, pending=True)
            continue
        if row.get('live_snapshot') is True:
            guard = checks.read(work / sid / 'call/GUARD.json', optional=True)
            lifetime = (guard.get('session_control') or {}) if isinstance(guard, dict) else stage.get('exit_evidence') or {}
            sampled, began, ended = (proof.get('sampled_monotonic_s'), lifetime.get('started_monotonic_s'),
                                    lifetime.get('exit_monotonic_s'))
            checks.require(all(_number(v) for v in (sampled, began, ended))
                           and began <= sampled <= ended <= plan['global_end_monotonic_s'], 'live_sample_outside_stage_lifetime', sid)
        else:
            guard = checks.read(work / sid / 'call/GUARD.json')
            checks.require(guard == proof, 'terminal_resource_proof_binding', sid)
        kwargs = dict(assignment_present=True, objective_scale=problem.objective_scale,
                      objective_sense=problem.ir['objective']['sense'], time_s=stage['allowance_s'],
                      memory_mb=8192., live_snapshot=row.get('live_snapshot') is True)
        gate = (verify_task_result(result, proof, task=task, expected_ir_sha256=plan['original_ir_sha256'], **kwargs)
                if task.kind == 'F' else verify_quality_result(result, proof, **kwargs))
        checks.require(gate['requirement_met'], 'accepted_artifact_receipt_failed', ','.join(gate['failure_reasons']))
        checks.require(row.get('allowance_s') == stage['allowance_s']
                       and _close(row.get('objective'), gate.get('objective')), 'accepted_artifact_measurement', sid)
        if gate['requirement_met']:
            verified.append({**row, 'result': result, 'objective': gate['objective']})
    return verified


def _delivery(checks, claimed, verified, by_stage, problems, task, plan, work, output):
    source = claimed.get('artifact_source')
    best = None
    if isinstance(source, dict):
        matches = [v for v in verified if all(v.get(k) == value for k, value in source.items())]
        checks.require(len(matches) == 1, 'delivery_artifact_source')
        best = matches[0] if len(matches) == 1 else None
    checks.require(claimed.get('primal_valid') is (best is not None), 'delivery_primal_claim')
    sense = claimed.get('objective_sense')
    checks.require(sense in {'min', 'max'} and claimed.get('task_contract') == task.kind, 'delivery_task_contract')
    checks.require(all(p.ir['objective']['sense'] == sense for p in problems.values()), 'delivery_original_objective_sense')
    if best is not None:
        checks.require(_close(claimed.get('objective'), best['objective']), 'delivered_objective_mismatch')
        checks.file_hash(output / 'SOLUTION.json.gz', best['values_sha256'], 'delivered_source_witness_hash')
        sign = 1 if sense == 'min' else -1
        checks.require(all(sign * (best['objective'] - v['objective']) <= 1e-8 for v in verified), 'discarded_better_verified_witness')
    bound = claimed.get('bound_evidence')
    value = None
    if bound is not None:
        sid = bound.get('stage_id')
        if checks.require(sid in by_stage, 'bound_source_stage'):
            evidence = bound.get('evidence') or {}
            stage = by_stage[sid]
            if plan.get('schema') == 'orpick-autonomous-session-v1' and task.kind == 'C':
                checks.require(stage['request']['task']['kind'] == 'C', 'bound_from_primal_only_stage', sid)
            valid = (bound.get('recipe_id') == stage['stage']['recipe_id'] and bound.get('binding') == stage['binding']
                     and evidence.get('scope') in allowed_bound_scopes(bound.get('recipe_id'))
                     and evidence.get('original_ir_sha256') == plan.get('original_ir_sha256')
                     and evidence.get('units') == 'original_objective'
                     and evidence.get('evidence_standard') == 'solver_reported' and _number(evidence.get('value')))
            checks.require(valid, 'ineligible_cross_stage_bound')
            origins = [(v['result'].get('receipt') or {}).get('task_contract', {}).get('bound_evidence')
                       for v in verified if v['stage_id'] == sid]
            reference = bound.get('artifact_ref')
            if reference is not None:
                if checks.require(isinstance(reference, dict), 'invalid_bound_artifact_reference', sid):
                    pinned = Path(reference.get('path', ''))
                    root = work / 'session/artifacts' / sid / 'bounds'
                    within_stage = pinned.resolve().is_relative_to(root.resolve())
                    checks.require(within_stage and reference.get('source') == 'worker_original_global_bound_envelope',
                                   'bound_artifact_outside_stage', pinned)
                    if within_stage:
                        hash_ok = checks.file_hash(pinned, reference.get('sha256'), 'pinned_bound_hash')
                        envelope = checks.read(pinned)
                        if isinstance(envelope, dict):
                            bound_ok = (all(envelope.get(k) == v for k, v in stage['binding'].items())
                                        and envelope.get('original_ir_sha256') == plan.get('original_ir_sha256')
                                        and envelope.get('bound_evidence') == evidence)
                            checks.require(bound_ok, 'pinned_bound_binding', sid)
                            if hash_ok and bound_ok:
                                origins.append(envelope['bound_evidence'])
            saved = checks.read(work / sid / 'call/LATEST_BOUND.json', optional=True)
            if isinstance(saved, dict):
                checks.require(all(saved.get(k) == v for k, v in stage['binding'].items())
                               and saved.get('original_ir_sha256') == plan.get('original_ir_sha256'), 'saved_bound_binding')
                origins.append(saved.get('bound_evidence'))
            checks.require(evidence in origins, 'missing_bound_origin', sid, pending=True)
            if valid:
                value = evidence['value']
    checks.require(claimed.get('global_bound') == value, 'delivered_bound_mismatch')
    gap = gap_check(best['objective'] if best else None, value, sense, task) if sense in {'min', 'max'} else {'met': False}
    met = bool(best is not None and (task.kind != 'C' or gap['met']))
    # A genuine resource failure makes delivery unqualified even if the saved
    # primal is still useful for diagnostics or a later, separately budgeted run.
    if outcome_resource_failure(claimed):
        met = False
    checks.require(claimed.get('requirement_met') is met, 'delivery_requirement_claim')
    if task.kind == 'C':
        checks.require(claimed.get('gap_check') == gap, 'delivery_gap_recalculation')
    return met


def outcome_resource_failure(delivery):
    return bool({'session_resource_violation', 'recipe_process_exit_unconfirmed'}
                & set(delivery.get('failure_reasons') or []))


def _result(base, checks, success, requirement, mode):
    invalid = any(x['severity'] == 'error' for x in checks.issues)
    pending = any(x['severity'] == 'pending' for x in checks.issues)
    status = 'rejected' if invalid else 'pending' if pending else 'accepted'
    return {**base, 'status': status, 'accepted': status == 'accepted',
            'protocol_valid': not invalid, 'evidence_complete': not pending,
            'task_success': bool(success and status == 'accepted'),
            'requirement_met_from_saved_evidence': bool(requirement),
            'routing_mode': mode, 'issues': checks.issues}


def audit_session(work_dir, output_dir, outer_guard_dir=None):
    """Audit saved artifacts without execution or mutation; malformed data fail closed."""
    try:
        return _audit_session(work_dir, output_dir, outer_guard_dir)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        checks = _Checks()
        checks.require(False, 'malformed_session_artifacts', type(exc).__name__)
        return _result({'schema': 'orpick-async-session-audit-v1', 'work_dir': str(work_dir),
                        'output_dir': str(output_dir), 'optimizer_calls': 0, 'model_calls': 0},
                       checks, False, False, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--outer-guard-dir')
    args = parser.parse_args()
    result = audit_session(args.work_dir, args.output, args.outer_guard_dir)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 0 if result['accepted'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
