"""Public preparation and a one-shot, host-local READY/dispatch handoff.

Preparation constructs only the existing symbolic reference and public cards.
No solver instance, solution, model request or search state is retained.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import time

from .toolchain import digest
from ..toolchains.artifacts import sha, write_json
from ..toolchains.pool import AUTONOMOUS_CONTRACT, POOL_ID, recipe_ids
from ..toolchains.tasks import TaskContract


TIMING_PROTOCOL = 'ready-dispatch-v1'
QUESTION_SCHEMA = 'orpick-public-question-v1'
MODE_CONTRACT = 'orpick-modes-v1'
RUN_MODES = ('orpick', 'orpick-switch')


def autonomous_mode(args):
    return getattr(args, 'mode_contract_version', None) == AUTONOMOUS_CONTRACT


def require_autonomous_pins(pins):
    required = {'code/orpick/' + name for name in (
        'agent/autonomous_actions.py', 'agent/autonomous_session.py', 'agent/solver_catalog.py',
        'agent/async_session.py', 'agent/async_service.py', 'agent/candidate_menu.py',
        'toolchains/interface.py', 'toolchains/tasks.py', 'toolchains/pool.py',
        'toolchains/benchmark_pool.json', 'toolchains/parameters.py', 'toolchains/registry.py',
        'agent/autonomous_acceptance.py', 'agent/toolchain.py', 'toolchains/worker.py',
        'agent/async_acceptance.py', 'toolchains/session.py')}
    if not required.issubset(pins):
        raise ValueError('autonomous ORPick-Switch requires a release binding its agent and solver implementations')


def normalize_mode(args):
    """Resolve once at the outer entry and enforce again before any model call.

    Absence of a mode is reserved for legacy internal callers. The public entry
    requires an explicit mode and dispatches its fully resolved fixed policy.
    """
    mode = getattr(args, 'mode', None)
    if mode is None:
        if getattr(args, 'gap', None) is None:
            args.gap = .0001
        if getattr(args, 'mode_contract_version', None):
            raise ValueError('a versioned contract needs an execution mode')
        return
    if mode not in RUN_MODES:
        raise ValueError('unknown ORPick execution mode')
    version = getattr(args, 'mode_contract_version', None)
    args.mode_contract_version = version or (AUTONOMOUS_CONTRACT if mode == 'orpick-switch' else MODE_CONTRACT)
    if getattr(args, 'gap', None) is None:
        args.gap = .001 if autonomous_mode(args) and getattr(args, 'task', None) == 'C' else .0001
    if autonomous_mode(args):
        if (mode != 'orpick-switch' or args.review_fractions is not None or args.max_switches is not None
                or args.review_control or args.switch_recipe or args.review_delay_s
                or getattr(args, 'initial_selector_dir', None) or getattr(args, 'recipe', None)
                or getattr(args, 'max_data_reads', None) is not None):
            raise ValueError('autonomous ORPick-Switch requires agent-selected actions and timing; use the v1 contract for fixed controls')
        return
    if args.mode_contract_version != MODE_CONTRACT:
        raise ValueError('unknown ORPick mode contract version')
    if getattr(args, 'max_data_reads', None) is None:
        args.max_data_reads = 2
    fractions, switches = args.review_fractions, args.max_switches
    if mode == 'orpick':
        if (fractions not in (None, []) or switches not in (None, 0)
                or args.review_control or args.switch_recipe or args.review_delay_s):
            raise ValueError('ORPick forbids intermediate model review and switching')
        args.review_fractions, args.max_switches = [], 0
    else:
        fractions = [1 / 3] if fractions is None else fractions
        switches = 1 if switches is None else switches
        if len(fractions) != 1 or switches != 1:
            raise ValueError('ORPick-Switch requires one review and at most one switch')
        args.review_fractions, args.max_switches = fractions, switches


def validate_release(release):
    """Validate immutable public code/assets once, before READY, fail closed."""
    release = Path(release).resolve(strict=True)
    prepared = json.loads((release / 'PREPARED.json').read_bytes())
    pins = prepared.get('pins') or {}
    required = {'assets/TOOL_CARDS.json', 'assets/RUNTIME_CAPABILITIES.json',
        'code/orpick/agent/async_service.py', 'code/orpick/agent/entry.py',
        'code/orpick/agent/ready_protocol.py',
        'code/orpick/agent/ready_worker.py', 'code/orpick/toolchains/process_guard.py',
        'code/orpick/toolchains/process_family.py'}
    if not required.issubset(pins):
        raise ValueError('READY release is missing required code or asset pins')
    for relative, expected in pins.items():
        path = Path(relative)
        if path.is_absolute() or '..' in path.parts or not isinstance(expected, str):
            raise ValueError('invalid release pin path')
        source = release / path
        if source.is_symlink() or sha(source) != expected:
            raise ValueError('release binding mismatch: ' + relative)
        if path.parts[0] == 'code':
            running = Path(__file__).resolve().parents[2] / Path(*path.parts[1:])
            if not running.is_file() or sha(running) != expected:
                raise ValueError('running code differs from the frozen release: ' + relative)
    cards = json.loads((release / 'assets/TOOL_CARDS.json').read_bytes())
    if (cards.get('pool_id') != POOL_ID
            or {x['recipe_id'] for x in cards['cards']} != set(recipe_ids(include_native=cards.get('native_family_extension') is True))):
        raise ValueError('release does not bind the complete declared recipe menu')
    return {'release_path': str(release), 'release_sha256': sha(release / 'PREPARED.json'),
        'pins': pins, 'cards': cards,
        'inventory': json.loads((release / 'assets/RUNTIME_CAPABILITIES.json').read_bytes())}


def prepare_question(args):
    """Benchmark-side preparation; its temporary symbolic model is discarded."""
    from . import async_service as service
    normalize_mode(args)
    raw = Path(args.input).read_bytes()
    data = json.loads(raw)
    problem = service.prepare_instance(data)
    ir_hash = service.model_digest(problem)
    task = TaskContract(kind=args.task, relative_gap=args.gap, absolute_gap=args.absolute_gap)
    release = Path(args.release).resolve(strict=True)
    cards = json.loads((release / 'assets/TOOL_CARDS.json').read_bytes())
    inventory = json.loads((release / 'assets/RUNTIME_CAPABILITIES.json').read_bytes())
    menu, checks, parameters = service.candidate_menu(cards['cards'], problem, task, inventory,
                                                     autonomous=autonomous_mode(args))
    menu = [{**deepcopy(card), 'session_interfaces': service.session_capability(card['recipe_id'])}
        for card in menu]
    if not menu:
        raise ValueError('no recipe eligible for this original task')
    return {'schema': QUESTION_SCHEMA, 'release_sha256': sha(release / 'PREPARED.json'),
        'asset_sha256': {name: sha(release / 'assets' / name)
            for name in ('TOOL_CARDS.json', 'RUNTIME_CAPABILITIES.json')},
        'input_text': raw.decode('utf-8'), 'input_sha256': service.hashlib.sha256(raw).hexdigest(),
        'instance_id': data['instance_id'], 'task': task.model_dump(),
        'budget_s': args.budget_s, 'original_ir_sha256': ir_hash,
        'objective_scale': problem.objective_scale, 'sense': problem.ir['objective']['sense'],
        'card': service.make_problem_card(data, problem,
            input_sha256=service.hashlib.sha256(raw).hexdigest(), original_ir_sha256=ir_hash),
        **({'mode_contract_version': AUTONOMOUS_CONTRACT} if autonomous_mode(args) else {}),
        'menu': menu, 'checks': checks, 'parameters': parameters}


def consume_question(question, resources, args):
    """Verify prepared-input bindings without rebuilding a reference or solver."""
    import hashlib
    task = TaskContract(kind=args.task, relative_gap=args.gap, absolute_gap=args.absolute_gap)
    if autonomous_mode(args) != (question.get('mode_contract_version') == AUTONOMOUS_CONTRACT):
        raise ValueError('prepared menu belongs to a different execution contract')
    if (question.get('schema') != QUESTION_SCHEMA
            or question.get('release_sha256') != resources['release_sha256']
            or str(Path(args.release).resolve()) != resources['release_path']
            or question.get('task') != task.model_dump()
            or question.get('budget_s') != args.budget_s):
        raise ValueError('prepared question does not match this dispatch')
    for name, expected in question['asset_sha256'].items():
        if resources['pins'].get('assets/' + name) != expected:
            raise ValueError('prepared question uses different public assets')
    if set(question['asset_sha256']) != {'TOOL_CARDS.json', 'RUNTIME_CAPABILITIES.json'}:
        raise ValueError('prepared question is missing public asset bindings')
    raw = question['input_text'].encode('utf-8')
    if hashlib.sha256(raw).hexdigest() != question['input_sha256']:
        raise ValueError('prepared question input hash mismatch')
    data = json.loads(raw)
    card = question['card']
    ids = [x['recipe_id'] for x in question['menu']]
    include_native = resources.get('cards', {}).get('native_family_extension') is True
    if (not ids or len(ids) != len(set(ids)) or not set(ids).issubset(recipe_ids(include_native=include_native))
            or set(question['parameters']) != set(ids)
            or data['instance_id'] != question['instance_id']
            or card['raw_data']['input_sha256'] != question['input_sha256']
            or card.get('original_ir_sha256', card.get('reference_model', {}).get('original_ir_sha256'))
                != question['original_ir_sha256']):
        raise ValueError('prepared public information binding mismatch')
    return raw, data, task


class DispatchGate:
    """Called by the resource guard only after its subreaper is verified.

    The worker receives no task arguments or question bytes before this call
    binds the clock. READY and dispatch files live in a fresh private local spool.
    """
    def __init__(self, folder, *, token, question, service_argv, clock=time.monotonic):
        self.folder, self.token, self.clock = Path(folder), token, clock
        # Histogram keys become strings on the JSON wire. Hash that exact
        # representation, so numeric and lexicographic key ordering cannot drift.
        self.question = json.loads(json.dumps(question, ensure_ascii=False, allow_nan=False))
        self.service_argv = list(service_argv)
        self.bound = None
        self.question_sha256 = digest(self.question)
        budget = question['budget_s']
        if type(budget) not in (float, int) or not math.isfinite(budget) or budget <= 0:
            raise ValueError('positive finite task budget required')
        if any((self.folder / name).exists() for name in ('READY.json', 'CLOCK.json', 'DISPATCH.json')):
            raise FileExistsError('handoff spool is not fresh')

    def __call__(self):
        if self.bound is not None:
            raise RuntimeError('dispatch clock is already bound')
        path = self.folder / 'READY.json'
        if not path.exists():
            return None
        ready = json.loads(path.read_bytes())
        now = self.clock()
        stamp = ready.get('ready_monotonic_s')
        if (ready.get('schema') != 'orpick-environment-ready-v1'
                or ready.get('token') != self.token
                or ready.get('release_sha256') != self.question['release_sha256']
                or type(stamp) not in (float, int) or not math.isfinite(stamp)
                or stamp > now or stamp < 0):
            raise ValueError('invalid READY receipt')
        self.bound = {'timing_protocol': TIMING_PROTOCOL, 'token': self.token,
            'ready_monotonic_s': stamp, 'ready_sha256': sha(path),
            'global_start_monotonic_s': now,
            'global_end_monotonic_s': now + self.question['budget_s'],
            'budget_s': self.question['budget_s'], 'question_sha256': self.question_sha256,
            'service_argv_sha256': digest(self.service_argv)}
        # Both writes and all receiving/decoding work use the newly bound budget.
        write_json(self.folder / 'CLOCK.json', self.bound)
        write_json(self.folder / 'DISPATCH.json', {'clock': self.bound,
            'question': self.question, 'service_argv': self.service_argv})
        return dict(self.bound)
