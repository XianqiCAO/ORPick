"""Model interface for an autonomous, deadline-bounded ORPick-Switch episode."""
import json

from .autonomous_session import AutonomousSession
from .solver_catalog import component_catalog, resolve_choice
from .toolchain import _json_object, digest
from .observation_view import model_state_view


SYSTEM = '''You control the solve from release until submission or the shared deadline.
Choose your own first action and each subsequent action. Only a verified original-problem
solution counts. C also needs an eligible original-problem bound. A solver may contribute
an incumbent even if it cannot produce this bound. F automatically publishes the first
verified feasible solution. For Q and C you can submit the best verified evidence so far.
Your worker keeps running while you decide. Switching stops it before the next worker
starts. A verified incumbent is retained and passed to a successor that can accept it.
Model inference, data reads, execution and publication share the wall clock. The state
separates reported worker progress from verified outcomes. Return one JSON action per turn:
{"action":"read_data","query":{"path":["data"],"offset":0,"limit":8}}
{"action":"start","choice":{"formulation":"<catalog value>","solver":"<catalog value>","procedure":"<catalog value>","configuration":{}},"next_review_s":3}
{"action":"switch","choice":{"method_id":"<catalog shortcut>","configuration":{}}}
{"action":"wait","next_review_s":2}
{"action":"submit"}
Use start when idle or when the previous run has finished. Use switch to replace a running
solver, including restarting it with new settings. Both actions support either choice form.
Omit procedure when formulation and solver identify one implementation. Configuration is
optional. next_review_s is the delay in seconds until you inspect progress again. If omitted,
wait until the worker completes or time runs out. You can add a short reason to any action.'''

SYSTEM += '''
OUTPUT CONTRACT: Your entire response must be exactly one JSON object. Put any brief
explanation ONLY in its "reason" string; no prose before/after JSON, no Markdown fences.
For choice, use EITHER {"method_id":"<catalog shortcut>","configuration":{}}
OR {"formulation":"<catalog value>","solver":"<catalog value>","procedure":"<catalog value>","configuration":{}}.
Never combine method_id with formulation/solver/procedure. Configuration keys must be
supported by that catalog entry. If ready to submit, output {"action":"submit","reason":"..."};
describing an intent to submit in ordinary text does not execute it.
Configured relative_gap is a stopping target, not an observed gap; null feedback is unknown.'''

SYSTEM += '''
state.session_overview contains the whole episode's compact stage/action history and
verified improvement milestones, maintained by the harness without model summarization.
Milestone times mean when the controller received evidence at an observation/snapshot
boundary, not the exact time the solver discovered it. A stage's verified contribution
counts only improvements to the global best, not all its feasible candidates. Native
reported values are not verified witnesses. Check sample ages: an old report does not
establish stagnation. Decision and worker wall times overlap and must not be added.'''

SYSTEM += '''
recent_history is a compact view of the archived observations, with no samples removed.
reported.metrics retains values, sources and source-provided ages (or timestamps when
ages are unavailable). Ages are as of parent_sampled_monotonic_s, not now. Observation
cost metrics keep their values and grouped source timestamps. Task, objective direction
and gap targets are provided once in the enclosing task/current verified state.
reported.verified_checkpoint is a worker marker; only verified is the harness-accepted
original-problem delivery state. Bound scope and evidence standard remain explicit.
Hashes and full artifact paths stay in audit logs. snapshot_id binds the full archived
snapshot; this model view does not replace it. Null remains unknown, never zero.'''


def build_messages(card, task_context, catalog, data_tool, snapshot):
    """The shared live/offline prompt builder; no model request is made here."""
    context = {'problem_card': card, 'task_definition': task_context, 'catalog': catalog,
               'data_tool': data_tool, 'state': model_state_view(snapshot)}
    return [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': json.dumps(context, ensure_ascii=False, allow_nan=False)}]


def normalize_action(response, menu, *, family, task):
    """Convert a recorded model response to the exact action applied by the controller."""
    try:
        choices = (response.get('raw_response') or {}).get('choices') or []
        if choices and choices[0].get('finish_reason') not in (None, 'stop'):
            raise ValueError('return one complete action as JSON text')
        action = _json_object(response['text'])
        name = action.get('action')
        if name in ('start', 'switch'):
            if 'recipe_id' in action or 'parameters' in action:
                raise ValueError('put the method or component selection and configuration in choice')
            recipe_id, parameters = resolve_choice(action.pop('choice'), menu, family=family, task=task)
            action.update(recipe_id=recipe_id, parameters=parameters)
        return action
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return {'error': str(exc)[:480]}


def run_agent(*, work, budget, ledger, launch, stage_task, policy, card, menu, reader,
              task_context, client, exchange, lifecycle, model_configuration):
    family, task = card['family'], ledger.task
    catalog = component_catalog(menu, family=family, task=task)
    folder = work / 'actions'
    folder.mkdir()

    def decide(snapshot):
        stage = 'action_%04d' % snapshot['action_index']
        messages = build_messages(card, task_context, catalog, reader.tool_card(), snapshot)
        response = exchange(client, folder, stage, messages, budget=budget,
                            reserve_s=policy.publication_reserve_s, model_configuration=model_configuration,
                            exchange_lifecycle=lifecycle)
        return normalize_action(response, menu, family=family, task=task)

    def finalize(*, snapshot, reason, cutoff_monotonic_s):
        lifecycle.abandon(folder, 'action_%04d' % snapshot['action_index'],
                          snapshot_id=snapshot['snapshot_id'], reason=reason,
                          cutoff_monotonic_s=cutoff_monotonic_s,
                          model_configuration_sha256=digest(model_configuration))

    session = AutonomousSession(folder=work / 'session', budget=budget, ledger=ledger,
                                candidates=[item['recipe_id'] for item in menu], launch=launch,
                                stage_task=stage_task, decide=decide, read_data=reader.read,
                                policy=policy, decision_finalizer=finalize)
    return session.run()
