"""Replay the model-driven ORPick-Switch decisions against their actual worker calls."""
import gzip
import json
from pathlib import Path

from .async_acceptance import _close, _number
from .async_service import MODEL_EXCHANGE_LIFECYCLE
from .instance_reader import InstanceDataReader
from .observation_view import model_state_view
from .solver_catalog import component_catalog
from .toolchain import digest
from ..toolchains.artifacts import sha
from ..toolchains.method_ids import model_recipe_view


def _public_inputs(checks, work, method, plan, by_stage):
    card = checks.read(work / 'INSTANCE_CARD.json')
    menu = (checks.read(work / 'AGENT_MENU.json') or {}).get('cards')
    data = checks.read(work / 'INPUT.json')
    if not all(isinstance(obj, dict) for obj in (card, data)) or not isinstance(menu, list):
        return None
    input_hash = sha(work / 'INPUT.json')
    checks.require(card['raw_data']['input_sha256'] == input_hash
                   and data.get('instance_id') == plan['instance_id']
                   and [row.get('recipe_id') for row in menu] == plan['candidate_ids'],
                   'autonomous_public_inputs')
    if method.get('timing_protocol') == 'ready-dispatch-v1':
        question = checks.read(work / 'PUBLIC_QUESTION.json')
        if isinstance(question, dict):
            checks.require(digest(question) == method.get('question_sha256')
                           and question['input_sha256'] == input_hash
                           and question.get('mode_contract_version') == method['mode_contract_version']
                           and question.get('release_sha256') == method.get('ready_release_sha256') == method.get('release_sha256')
                           and _close(question['budget_s'], plan['global_end_monotonic_s'] - plan['global_start_monotonic_s'])
                           and question['original_ir_sha256'] == plan['original_ir_sha256']
                           and question['task'] == plan['task'] and question['card'] == card
                           and question['menu'] == menu, 'autonomous_ready_question')
    else:
        checks.require(False, 'missing_autonomous_ready_dispatch', pending=True)
    for sid, values in by_stage.items():
        checks.require(values['request'].get('instance') == data, 'autonomous_worker_input', sid)
    return card, menu, data, InstanceDataReader(data, input_sha256=input_hash)


def _exchange(checks, folder, number, *, method, snap, decision, context, menu, family, task, end):
    from .autonomous_actions import SYSTEM, normalize_action
    prefix = 'action_%04d' % number
    paths = {kind: folder / f'{prefix}_{kind}.json'
             for kind in ('request', 'intent', 'response', 'error', 'abandoned', 'not_started')}
    terminals = [k for k in ('response', 'error', 'abandoned', 'not_started') if paths[k].exists()]
    if not checks.require(len(terminals) == 1, 'autonomous_exchange_terminal', number):
        return
    kind = terminals[0]
    terminal = checks.read(paths[kind])
    if not isinstance(terminal, dict):
        return
    began = snap['snapshot_monotonic_s']
    if kind in ('abandoned', 'not_started'):
        cutoff = terminal.get('cutoff_monotonic_s')
        checks.require(decision.get('outcome') == 'abandoned' and decision.get('applied') is False
                       and terminal.get('schema') == MODEL_EXCHANGE_LIFECYCLE
                       and terminal.get('stage') == prefix and terminal.get('snapshot_id') == snap['snapshot_id']
                       and terminal.get('model_configuration_sha256') == method['model_configuration_sha256']
                       and terminal.get('applied') is False and _number(cutoff) and began <= cutoff <= end,
                       'autonomous_abandonment_binding', number)
    if kind == 'not_started':
        checks.require(not paths['request'].exists() and not paths['intent'].exists()
                       and terminal.get('status') == 'review_abandoned_before_request',
                       'autonomous_abandoned_before_request', number)
        return
    request = checks.read(paths['request'])
    intent = checks.read(paths['intent'])
    if not isinstance(request, dict) or not isinstance(intent, dict):
        return
    sent = intent.get('started_monotonic_s')
    checks.require(intent.get('request_sha256') == digest(request) and _number(sent) and began <= sent <= end,
                   'autonomous_exchange_intent', number)
    try:
        system, user = request['messages']
        checks.require(system == {'role': 'system', 'content': SYSTEM}
                       and user['role'] == 'user' and json.loads(user['content']) == context,
                       'autonomous_model_context', number)
    except (KeyError, IndexError, TypeError, ValueError):
        checks.require(False, 'invalid_autonomous_model_context', number)
    if kind == 'abandoned':
        checks.require(terminal.get('status') == 'model_request_abandoned_by_controller'
                       and terminal.get('request_sha256') == digest(request)
                       and terminal.get('request_artifact_sha256') == sha(paths['request'])
                       and terminal.get('intent_artifact_sha256') == sha(paths['intent']),
                       'autonomous_abandoned_request', number)
        return
    if decision.get('outcome') == 'abandoned':
        # The network can finish before the controller's final poll.
        checks.require(decision.get('applied') is False, 'autonomous_abandoned_applied', number)
        return
    if kind == 'error':
        checks.require(decision.get('applied') is False and decision.get('outcome') == 'decision_error',
                       'autonomous_transport_error_applied', number)
        return
    action = normalize_action(terminal, menu, family=family, task=task)
    checks.require(action == decision.get('raw_action'), 'autonomous_model_action_binding', number)


def audit_actions(checks, work, method, plan, outcome, events, by_stage, task):
    """Check every decision, including invalid responses and abandoned final calls."""
    checks.require(outcome.get('reason') != 'model_infrastructure_failure',
                   'model_infrastructure_failure', pending=True)
    inputs = _public_inputs(checks, work, method, plan, by_stage)
    if inputs is None:
        return
    card, menu, data, reader = inputs
    family = card['family']
    catalog = component_catalog(menu, family=family, task=task)
    task_definition = checks.read(work / 'TASK_DEFINITION.json')
    from .async_service import _task_context
    checks.require(task_definition == _task_context(task), 'autonomous_task_definition')
    count, decisions = outcome.get('action_count'), outcome.get('decisions')
    if not checks.require(type(count) is int and isinstance(decisions, list)
                          and count == len(decisions) == outcome.get('review_count'), 'autonomous_action_count'):
        return
    start, end = plan['global_start_monotonic_s'], plan['global_end_monotonic_s']
    expected = {'ACTION_%04d_%s.json' % (i, kind) for i in range(count) for kind in ('SNAPSHOT', 'DECISION')}
    session = work / 'session'
    actual = {p.name for p in session.glob('ACTION_*.json')}
    checks.require(actual == expected, 'autonomous_action_evidence_closure')
    suffixes = ('request', 'intent', 'error', 'response', 'abandoned', 'not_started')
    allowed_files = {f'action_{i:04d}_{suffix}.json' for i in range(count) for suffix in suffixes}
    checks.require(all(p.name in allowed_files for p in (work / 'actions').glob('*.json')),
                   'autonomous_model_exchange_closure')
    checks.require(plan.get('decision_timing') == 'model_directed'
                   and plan.get('final_delivery') == 'verified_portfolio'
                   and plan.get('first_feasible_delivery') == 'publish_on_verified_F',
                   'autonomous_decision_semantics')
    checks.require(method.get('model_exchange_lifecycle') == MODEL_EXCHANGE_LIFECYCLE,
                   'autonomous_model_lifecycle')
    for sid, entry in by_stage.items():
        guard = checks.read(work / sid / 'call/GUARD.json', optional=True)
        exit_proof = entry['stage'].get('exit_evidence') or {}
        guard_state = (guard or {}).get('session_control') or exit_proof
        checks.require(guard_state.get('process_tree_exited') is True
                       and _number(guard_state.get('exit_monotonic_s')) and _number(guard_state.get('started_monotonic_s'))
                       and start <= guard_state['started_monotonic_s'] <= guard_state['exit_monotonic_s'] <= end,
                       'autonomous_stage_lifetime', sid)
        if isinstance(guard, dict) and (guard.get('guard_reason') in ('memory_limit', 'cpu_affinity_violation', 'cpu_quota_violation')
                                        or exit_proof.get('resource_valid') is False):
            checks.require('session_resource_violation' in outcome['delivery']['failure_reasons'],
                           'autonomous_resource_failure_not_recorded', sid)
    launched = 0
    observations = None
    action_events = {}
    for event in events:
        if event.get('kind') in ('action_started', 'action_decision'):
            event_key = (event['action_index'], event['kind'])
            checks.require(event_key not in action_events, 'duplicate_autonomous_action_event', event_key)
            action_events[event_key] = event
    checks.require(len(action_events) == count * 2, 'autonomous_action_event_count')
    last_stamp = start
    for number, decision in enumerate(decisions):
        key = 'ACTION_%04d' % number
        snap = checks.read(session / (key + '_SNAPSHOT.json'))
        if not isinstance(snap, dict):
            continue
        ts = snap.get('snapshot_monotonic_s')
        snap_id = snap.get('snapshot_id')
        checks.require(snap.get('schema') == 'orpick-autonomous-snapshot-v1'
                       and snap.get('action_index') == decision.get('action_index') == number
                       and snap_id == digest({k: v for k, v in snap.items() if k != 'snapshot_id'})
                       and decision.get('snapshot_id') == snap_id and snap.get('task') == task.model_dump()
                       and _number(ts) and last_stamp <= ts <= end and _close(snap.get('remaining_global_s'), end - ts),
                       'autonomous_snapshot_binding', number)
        checks.require(checks.read(session / (key + '_DECISION.json')) == decision,
                       'autonomous_decision_archive', number)
        started, decided = decision.get('started_monotonic_s'), decision.get('revalidated_monotonic_s')
        checks.require(_number(started) and _number(decided) and ts <= started <= decided <= end,
                       'autonomous_action_clock', number)
        last_stamp = decided
        for kind in ('action_started', 'action_decision'):
            matched = action_events.get((number, kind), {})
            checks.require(matched.get('snapshot_id') == snap_id,
                           'autonomous_action_event', (number, kind))
        current = by_stage.get(f'stage-{launched - 1}') if launched else None
        checks.require(snap.get('stage_id') == (current['stage']['stage_id'] if current else None)
                       and snap.get('recipe_id') == (current['stage']['recipe_id'] if current else None)
                       and snap.get('parameters') == (current['stage']['parameters'] if current else None)
                       and snap.get('original_ir_sha256') == plan['original_ir_sha256'],
                       'autonomous_snapshot_stage', number)
        prior = decisions[max(0, number - plan['policy']['history_size']):number]
        trail = [{key: row[key] for key in ('action_index', 'raw_action', 'outcome', 'result', 'error')
                  if key in row} for row in prior]
        checks.require(snap.get('recent_actions') == trail
                       and snap.get('last_action_result') == (trail[-1] if trail else None),
                       'autonomous_action_feedback', number)
        if snap.get('recent_history'):
            if observations is None:
                from .async_acceptance import _json_lines
                observations = {digest(row) for row in _json_lines(checks, session / 'OBSERVATIONS.jsonl')}
            checks.require(all(digest(row) in observations and start <= row['monotonic_s'] <= ts
                               for row in snap['recent_history']), 'autonomous_observation_history', number)
        observation_format = plan.get('model_observation_format', 'full')
        checks.require(observation_format in ('full', 'orpick-compact-observation-v1'),
                       'autonomous_observation_format', number)
        projected = (model_state_view(snap) if observation_format == 'orpick-compact-observation-v1'
                     else model_recipe_view(snap))
        context = {'problem_card': card, 'task_definition': task_definition, 'catalog': catalog,
                   'data_tool': reader.tool_card(), 'state': projected}
        _exchange(checks, work / 'actions', number, method=method, snap=snap, decision=decision,
                  context=context, menu=menu, family=family, task=task, end=end)
        action, result = decision.get('raw_action'), decision.get('outcome')
        if decision.get('applied') is not True:
            checks.require(decision.get('applied') is False
                           and result not in ('started', 'switched', 'waiting', 'data_read', 'submitted'),
                           'autonomous_action_not_applied', number)
            continue
        typ = action.get('action') if isinstance(action, dict) else None
        if result in ('started', 'switched'):
            sid = f'stage-{launched}'
            stage = by_stage.get(sid)
            checks.require(typ in ('start', 'switch') and stage is not None
                           and decision.get('stage_id') == sid
                           and decision.get('recipe_id') == action.get('recipe_id') == stage['stage']['recipe_id']
                           and decision.get('parameters') == action.get('parameters') == stage['request']['parameters']
                           and _number(decision.get('finished_monotonic_s'))
                           and ts <= decision['finished_monotonic_s'] <= stage['stage']['launch_monotonic_s'] <= decided,
                           'autonomous_applied_stage_binding', number)
            launched += 1
        elif result == 'data_read':
            checks.require(typ == 'read_data' and decision.get('result') == reader.read(action['query']),
                           'autonomous_data_read_replay', number)
        elif result == 'waiting':
            checks.require(typ == 'wait' and (current is not None or _number(action.get('next_review_s'))),
                           'autonomous_wait_action', number)
        elif result == 'submitted':
            checks.require(typ == 'submit' and number + 1 == count, 'autonomous_submit_action', number)
        else:
            checks.require(False, 'unknown_autonomous_action_outcome', result)
    checks.require(launched == len(by_stage), 'autonomous_unaccounted_stage')
    if count == 0:
        checks.require(outcome.get('reason') == 'deadline' and not launched
                       and _number(outcome.get('remaining_s'))
                       and 0 <= outcome['remaining_s'] <= plan['policy']['publication_reserve_s'],
                       'autonomous_zero_action_outcome')



def verify_witnesses(checks, verified, problems):
    """Recompute original feasibility and objective for each distinct admitted solution."""
    from ..toolchains.core import verify
    verified_hashes = {}
    for row in verified:
        key = row['values_sha256']
        if key not in verified_hashes:
            try:
                with gzip.open(Path(row['folder']) / 'VALUES.json.gz', 'rt') as stream:
                    assignment = json.load(stream)
                proof = verify(problems[row['stage_id']], assignment)
                # Replay returns internal IR units; deliveries use original objective units.
                verified_hashes[key] = (proof['objective'] / problems[row['stage_id']].objective_scale
                                        if proof['accepted'] else None)
            except (OSError, EOFError, UnicodeError, ValueError, KeyError, TypeError):
                verified_hashes[key] = None
        checks.require(_close(verified_hashes[key], row['objective']),
                       'autonomous_original_witness_replay', row['stage_id'])
