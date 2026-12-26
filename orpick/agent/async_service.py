"""Versioned, opt-in service for asynchronous recipe review.

Use the guarded company entry for numerical development runs. This module does
not activate a deployment or submit a batch. The old task_service is unchanged.
"""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import threading
import time
from urllib.parse import urlsplit

from .async_session import AsyncSession, ArtifactLedger, ReviewPolicy
from .budget import DualDeadlineBudget, DualDeadlinePolicy, publish_delivery, classify_delivery
from .candidate_menu import candidate_menu
from .problem_card import make_problem_card
from .instance_reader import InstanceDataReader
from .parametric_loop import PARAMETRIC_SELECT_SYSTEM, select_with_reads
from .approved_descriptions import task_fields
from .toolchain import (PipelineConfig, SELECTION_REASON_PREVIEW_POLICY,
                        _json_object, digest)
from ..toolchains import prepare_instance
from ..toolchains.artifacts import write_json, sha
from ..toolchains.tasks import TaskContract, model_digest
from ..toolchains.pool import NATIVE_RECIPES, POOL_ID, recipe_ids
from ..toolchains.method_ids import (METHOD_ID_SCHEME, model_recipe_view,
    recipe_id_choices, resolve_recipe_id)
from ..toolchains.session import RunHandle
from ..toolchains.session_capabilities import capability as session_capability


REVIEW_SYSTEM = '''You review a running OR recipe using the supplied immutable
problem card, tool cards, verified artifacts, reported progress and remaining
budget. The current recipe CONTINUES RUNNING while you reason. A reported metric
is not a verified solution; stale or absent observations do not establish no
progress. Do not claim a global bound from a restricted neighborhood.
Return one JSON object only, echoing snapshot_id:
{"action":"continue","snapshot_id":"...","reason":"brief reason"}
{"action":"deliver","snapshot_id":"...","reason":"brief reason"}
{"action":"switch","recipe_id":"eligible ID","snapshot_id":"...","reason":"brief reason"}
There is at most one switch and one active recipe. Switching terminates the old
recipe before building the next. The session keeps previously verified results.
The next recipe receives a verified original-space incumbent when supported,
otherwise an explicitly recorded cold start. You cannot change data, solver
parameters, task requirements, verification or total budget. All online work
consumes the same deadline. The controller rechecks current evidence and action
eligibility before acting. Delivery requires the programmatic task verifier.
Do not request code, extra diagnostics, a third recipe or unlisted actions.
'''


MODEL_CONFIGURATION_SCHEMA = 'orpick-async-model-configuration-v1'
MODEL_EXCHANGE_LIFECYCLE = 'orpick-async-model-exchange-lifecycle-v1'
REVIEW_TEXT_POLICY = 'orpick-review-text-prefix-v1'
DEFAULT_OPENAI_BASE_URL = 'https://api.openai.com/v1'
DEFAULT_VLLM_BASE_URL = 'http://127.0.0.1:8000/v1'
STRUCTURAL_RULE_VERSION = 'orpick-structural-expert-r1'
STRUCTURAL_SELECTOR_SHA256 = '72ac697ab6715c45b785c9bd89aa94864cafd65bc4317a266000a5ec0b5d872c'
STRUCTURAL_POOL_SHA256 = 'dfdaa0f52f238639ebba565e85f2320df77c9d35865744ceb96df4495ea406ea'
BLIND_RULE_VERSION = 'orpick-blind-expert-r1'
BLIND_SELECTOR_SHA256 = 'd28ed01a63e1758ef414dc8047b1f2fdc9bf6398812ad9cf10d1666aa042eb99'


def frozen_selector_files(version):
    if version == STRUCTURAL_RULE_VERSION:
        return {'selector.py': STRUCTURAL_SELECTOR_SHA256, 'TOOL_POOL.json': STRUCTURAL_POOL_SHA256}
    if version == BLIND_RULE_VERSION:
        return {'selector.py': BLIND_SELECTOR_SHA256, 'TOOL_POOL.json': STRUCTURAL_POOL_SHA256,
            'BLIND_POLICY.json': '5a440d68187506d30afc4c9304531755f6ba1b7416a92ebeb9bba8b824a06277',
            'policy_runtime.py': '95feab74f797b92a4e7f44962f686c3a8d100c230888a7a6e7292568b736614f'}
    raise ValueError('Unregistered frozen expert version')


def frozen_selector_version(directory):
    selector = Path(directory) / 'selector.py'
    if selector.is_symlink() or not selector.is_file():
        raise ValueError('A regular frozen selector is required')
    actual = sha(selector)
    for version in (STRUCTURAL_RULE_VERSION, BLIND_RULE_VERSION):
        if frozen_selector_files(version)['selector.py'] == actual:
            return version
    raise ValueError('Unregistered frozen expert source')


def _structural_selection(directory, *, context, work, budget, reserve_s):
    """Run only the unchanged frozen expert, after the common task preparation."""
    started = time.monotonic()
    if budget.remaining <= reserve_s:
        raise TimeoutError('no time remains for structural selection and publication')
    directory = Path(directory)
    target = Path(work) / 'structural_selector'
    target.mkdir()
    version = frozen_selector_version(directory)
    expected = frozen_selector_files(version)
    for name, value in expected.items():
        source = directory / name
        if source.is_symlink() or not source.is_file() or sha(source) != value:
            raise ValueError('structural expert differs from the unchanged frozen r1')
        (target / name).write_bytes(source.read_bytes())
        if sha(target / name) != value:
            raise ValueError('structural expert copy differs')
    write_json(Path(work) / 'STRUCTURAL_CONTEXT.json', context)
    spec = importlib.util.spec_from_file_location('orpick_frozen_structural_r1', target / 'selector.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    decision = module.select_context(context)
    if (decision.get('method_version') != version
            or decision.get('raw_data_reads') != 0
            or decision.get('optimizer_probes') != 0 or decision.get('llm_calls') != 0):
        raise ValueError('unexpected structural expert decision provenance')
    selected = {key: decision[key] for key in ('recipe_id', 'reason')}
    write_json(Path(work) / 'STRUCTURAL_DECISION.json', decision)
    write_json(Path(work) / 'STRUCTURAL_RULE_BINDING.json', {
        'schema': 'orpick-structural-selection-binding-v1',
        'method_version': version, 'files_sha256': expected,
        'context_sha256': sha(Path(work) / 'STRUCTURAL_CONTEXT.json'),
        'decision_sha256': sha(Path(work) / 'STRUCTURAL_DECISION.json'),
        'canonical_selection_sha256': digest(selected),
        'started_monotonic_s': started, 'finished_monotonic_s': time.monotonic(),
        'feature_scope': 'same_initial_problem_card_and_eligible_menu',
        'historical_outcomes_read': False, 'model_calls': 0, 'optimizer_calls': 0})
    return selected


class _ModelExchangeLifecycle:
    """One atomic local terminal record; the lock never covers inference."""
    def __init__(self):
        self.lock = threading.Lock()
        self.states = {}

    @staticmethod
    def _key(folder, stage):
        return str(Path(folder).resolve()), stage

    def begin(self, folder, stage, request):
        with self.lock:
            state = self.states.setdefault(self._key(folder, stage), {'closed': False})
            if state['closed']:
                return False
            intent = Path(folder) / (stage + '_intent.json')
            if intent.exists():
                raise RuntimeError('model request already has an intent; never retry blindly')
            write_json(Path(folder) / (stage + '_request.json'), request)
            write_json(intent, {'request_sha256': digest(request),
                                'started_monotonic_s': time.monotonic()})
            state['request'] = deepcopy(request)
            return True

    def complete(self, folder, stage, kind, value):
        with self.lock:
            state = self.states[self._key(folder, stage)]
            if state['closed']:
                return False
            write_json(Path(folder) / (stage + '_' + kind + '.json'), value)
            state['closed'] = True
            return True

    def abandon(self, folder, stage, *, snapshot_id, reason, cutoff_monotonic_s,
                model_configuration_sha256):
        with self.lock:
            state = self.states.setdefault(self._key(folder, stage), {'closed': False})
            if state['closed']:
                return
            actual_cutoff_monotonic_s = time.monotonic()
            state['closed'] = True
            value = {'schema': MODEL_EXCHANGE_LIFECYCLE, 'stage': stage,
                'snapshot_id': snapshot_id, 'reason': reason,
                'cutoff_monotonic_s': actual_cutoff_monotonic_s,
                'controller_cutoff_monotonic_s': cutoff_monotonic_s,
                'model_configuration_sha256': model_configuration_sha256,
                'applied': False, 'completion_observed': False,
                'remote_cancellation_confirmed': False,
                'http_attempts': None, 'usage': None}
            if 'request' not in state:
                # The finalizer may win the race before the daemon enters the
                # exchange. Keep that distinction and prevent later dispatch.
                value['status'] = 'review_abandoned_before_request'
                suffix = '_not_started.json'
            else:
                value.update(status='model_request_abandoned_by_controller',
                    request_sha256=digest(state['request']),
                    request_artifact_sha256=sha(Path(folder) / (stage + '_request.json')),
                    intent_artifact_sha256=sha(Path(folder) / (stage + '_intent.json')))
                suffix = '_abandoned.json'
            write_json(Path(folder) / (stage + suffix), value)


def _generation_options(args):
    """Bind inference settings in the selected OpenAI-compatible wire format."""
    effort = getattr(args, 'reasoning_effort', None)
    thinking = getattr(args, 'thinking', None)
    if effort is not None and effort not in {'low', 'medium', 'high', 'xhigh', 'max'}:
        raise ValueError('unsupported explicit reasoning effort')
    if thinking is not None and thinking not in {'enabled', 'disabled'}:
        raise ValueError('unsupported explicit thinking mode')
    if thinking == 'disabled' and effort is not None:
        raise ValueError('disabled thinking cannot also request a reasoning effort')
    options = {}
    if effort is not None:
        options['reasoning_effort'] = effort
    if thinking is not None:
        if getattr(args, 'model_provider', None) == 'vllm':
            options['extra_body'] = {'chat_template_kwargs': {'enable_thinking': thinking == 'enabled'}}
        else:
            options['extra_body'] = {'thinking': {'type': thinking}}
    return options


def _endpoint(value):
    parsed = urlsplit(str(value))
    if (parsed.scheme not in {'http', 'https'} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment):
        raise ValueError('model endpoint must be an HTTP URL without credentials or query')
    return parsed.hostname, parsed.port or (443 if parsed.scheme == 'https' else 80)


def _registered_model_route(provider, model, base_url):
    return provider in ('openai', 'vllm', 'anthropic') and bool(model) and bool(base_url)


def _make_client(args, budget, policy):
    from ..llm import LLMClient
    provider = getattr(args, 'model_provider', 'openai')
    base_url = getattr(args, 'model_base_url', None)
    default_url = DEFAULT_VLLM_BASE_URL if provider == 'vllm' else DEFAULT_OPENAI_BASE_URL
    settings = {'provider': provider, 'model': args.model,
                'timeout': budget.remaining, 'max_retries': 0}
    cache_directory = getattr(args, 'model_cache_dir', None)
    if cache_directory:
        from ..llm.cache import LLMCache
        work = Path(args.work_dir) if getattr(args, 'work_dir', None) else Path(args.output).with_name(Path(args.output).name + '.work')
        if Path(cache_directory).resolve() != (work / 'model_cache').resolve():
            raise ValueError('an isolated model cache must be inside the current episode work directory')
        settings['cache'] = LLMCache(root=cache_directory)
    if base_url is not None:
        _endpoint(base_url)
        settings['base_url'] = base_url
    client = LLMClient(**settings)
    host, port = _endpoint(getattr(client, 'base_url', None) or base_url or default_url)
    with socket.create_connection((host, port),
            timeout=max(.001, budget.remaining - policy.publication_reserve_s)):
        pass
    return client


def _model_configuration(args, client, generation_options):
    provider = getattr(client, 'provider', getattr(args, 'model_provider', 'openai'))
    default_url = DEFAULT_VLLM_BASE_URL if provider == 'vllm' else DEFAULT_OPENAI_BASE_URL
    configuration = {'schema': MODEL_CONFIGURATION_SCHEMA,
        'provider': provider,
        'model': getattr(client, 'model', args.model),
        'base_url': getattr(client, 'base_url', None) or getattr(args, 'model_base_url', None)
                    or default_url,
        'generation_options': deepcopy(generation_options)}
    _endpoint(configuration['base_url'])
    if not _registered_model_route(configuration['provider'], configuration['model'],
                                   configuration['base_url']):
        raise ValueError('explicit model configuration must use its registered transport')
    return configuration


def _model_exchange(client, folder, stage, messages, *, budget, reserve_s,
                    model_configuration=None, exchange_lifecycle=None):
    """Persist intent before one bounded model request, with no implicit retry."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    intent = folder / (stage + '_intent.json')
    if exchange_lifecycle is None and intent.exists():
        raise RuntimeError('model request already has an intent; never retry blindly')
    allowance = budget.remaining - reserve_s
    if allowance <= 0:
        raise TimeoutError('no time remains for model inference and publication')
    generation_options = deepcopy(model_configuration['generation_options']) if model_configuration else {}
    call_options = dict(generation_options)
    default_temperature = 0.
    temperature = call_options.pop('temperature', default_temperature)
    request = {'model': client.model if hasattr(client, 'model') else None,
               'messages': messages, 'max_tokens': None, 'temperature': temperature,
               'timeout_s': allowance}
    if model_configuration is not None:
        request.update(generation_options=generation_options,
                       model_configuration_sha256=digest(model_configuration))
    if exchange_lifecycle is None:
        write_json(folder / (stage + '_request.json'), request)
        write_json(intent, {'request_sha256': digest(request), 'started_monotonic_s': time.monotonic()})
    elif not exchange_lifecycle.begin(folder, stage, request):
        raise RuntimeError('review was abandoned before request dispatch')
    started = time.monotonic()
    try:
        result = client.chat(messages, max_tokens=None, temperature=temperature, timeout=allowance,
                             **call_options)
        value = {'text': result.text, 'model': result.model, 'usage': result.usage,
                 'cached': result.cached, 'raw_response': result.raw_response,
                 'transport': getattr(result, 'transport', {}),
                 'latency_s': time.monotonic() - started}
        if exchange_lifecycle is None:
            write_json(folder / (stage + '_response.json'), value)
        else:
            exchange_lifecycle.complete(folder, stage, 'response', value)
        return value
    except Exception as exc:
        from ..llm.errors import model_error_metadata
        details = getattr(exc, 'orpick_error_metadata', None)
        if not isinstance(details, dict) or not details:
            details = model_error_metadata(exc)
        value = {**details, 'latency_s': time.monotonic() - started}
        if exchange_lifecycle is None:
            write_json(folder / (stage + '_error.json'), value)
        else:
            exchange_lifecycle.complete(folder, stage, 'error', value)
        failure = RuntimeError('model call failed; inspect sanitized model artifacts')
        failure.orpick_error_metadata = details
        raise failure from None


def _review_action(response, *, resolve_method_ids=True, text_policy=None,
                   normalization_record=None):
    if text_policy not in (None, REVIEW_TEXT_POLICY):
        raise ValueError('unknown review text policy')
    raw = response.get('raw_response') or {}
    choices = raw.get('choices') or []
    message = choices[0].get('message', {}) if choices else {}
    if choices and choices[0].get('finish_reason') not in (None, 'stop', 'tool_calls'):
        raise ValueError('review output did not finish normally')
    calls = message.get('tool_calls') or []
    if calls:
        if len(calls) != 1 or calls[0].get('function', {}).get('name') != 'review_recipe':
            raise ValueError('unexpected review tool call')
        source = calls[0]['function'].get('arguments', '')
        value = _json_object(source, allow_thinking_prefix=False)
        source_kind = 'native_function_call'
        prefix_removed = False
    else:
        source = response.get('text', '')
        text = source.strip()
        prefix_removed = text_policy is not None and text.startswith('</think>')
        if prefix_removed:
            text = text[len('</think>'):].lstrip()
            # Accept one transport marker, never extract JSON from prose or
            # discard a model's reasoning block. The ordinary strict parser
            # still rejects duplicate keys, trailing text and nonfinite data.
            if not text.startswith('{'):
                raise ValueError('review marker must precede one JSON object')
        value = _json_object(text, allow_thinking_prefix=False)
        source_kind = 'json_text'
    if resolve_method_ids and value.get('action') == 'switch' and 'recipe_id' in value:
        value['recipe_id'] = resolve_recipe_id(value['recipe_id'])
    if text_policy is not None and normalization_record is not None:
        normalization_record.update({
            'schema': REVIEW_TEXT_POLICY,
            'response_content_sha256': digest(response),
            'source_kind': source_kind,
            'source_text_sha256': hashlib.sha256(source.encode('utf-8')).hexdigest(),
            'prefix_removed': prefix_removed,
            'removed_prefix': '</think>' if prefix_removed else None,
            'canonical_action_sha256': digest(value),
            'scope': 'leading_review_text_marker_only',
        })
    return value


def _task_context(task):
    # Keep the approved task goal, without the legacy one-execution controller
    # instruction. The async control rights are supplied separately.
    approved = task_fields(task)
    return {key: approved[key] for key in
        ('task_contract', 'task_request', 'goal', 'evaluation_focus', 'description_version')}


def run_request(args, *, client=None, handle_class=RunHandle,
                prepared_question=None, ready_resources=None):
    from .ready_protocol import normalize_mode, autonomous_mode
    normalize_mode(args)
    run_mode = getattr(args, 'mode', None)
    autonomous = autonomous_mode(args)
    if run_mode is None:  # Unversioned historical async-service callers.
        if args.review_fractions is None:
            args.review_fractions = [1 / 3]
        if args.max_switches is None:
            args.max_switches = 1
        if args.max_data_reads is None:
            args.max_data_reads = 2
    run_started = time.monotonic()
    generation_options = _generation_options(args)
    if autonomous and getattr(args, 'model_provider', None) != 'poe':
        generation_options['response_format'] = {'type':'json_object'}
    exchange_lifecycle = _ModelExchangeLifecycle()
    initial_recipe = resolve_recipe_id(args.recipe)
    switch_recipe = resolve_recipe_id(args.switch_recipe)
    structural_directory = getattr(args, 'initial_selector_dir', None)
    if structural_directory and (initial_recipe or args.review_control or switch_recipe
            or args.review_fractions or args.max_switches != 0 or args.max_data_reads != 0):
        raise ValueError('the fixed structural expert requires one execution and no model review or data reads')
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('session output already exists; do not overwrite or retry')
    work = Path(args.work_dir) if getattr(args, 'work_dir', None) else output.with_name(output.name + '.work')
    if work.exists():
        raise FileExistsError('session work directory already exists; inspect uncertain prior run')
    work.mkdir(parents=True)
    start = float(os.environ.get('ORPICK_SERVICE_START', time.monotonic()))
    deadline = float(os.environ.get('ORPICK_SERVICE_END', start + args.budget_s))
    if deadline <= time.monotonic():
        raise TimeoutError('global deadline exhausted before preparation')
    if autonomous:
        from .autonomous_session import AutonomousPolicy
        policy = AutonomousPolicy(observation_interval_s=args.observation_interval_s,
                                  publication_reserve_s=args.publication_reserve_s)
    else:
        policy = ReviewPolicy(review_fractions=tuple(args.review_fractions),
            max_switches=args.max_switches, observation_interval_s=args.observation_interval_s,
            publication_reserve_s=args.publication_reserve_s)
    budget = DualDeadlineBudget(DualDeadlinePolicy(task_deadline_s=args.budget_s,
        total_s=args.budget_s, service_return_reserve_s=policy.publication_reserve_s),
        start=start, deadline=deadline)
    phase_started = time.monotonic()
    preparation = {'service_setup_s': phase_started - run_started}
    ready_mode = prepared_question is not None
    if ready_mode:
        from .ready_protocol import consume_question
        data_bytes, data, task = consume_question(prepared_question, ready_resources, args)
        if autonomous:
            write_json(work / 'PUBLIC_QUESTION.json', prepared_question)
    else:
        data_bytes = Path(args.input).read_bytes()
        data = json.loads(data_bytes)
    (work / 'INPUT.json').write_bytes(data_bytes)
    now = time.monotonic()
    preparation['input_read_and_copy_s'] = now - phase_started
    phase_started = now
    if ready_mode:
        ir_hash = prepared_question['original_ir_sha256']
        objective_scale, sense = prepared_question['objective_scale'], prepared_question['sense']
    else:
        problem = prepare_instance(data)
        ir_hash = model_digest(problem)
        objective_scale, sense = problem.objective_scale, problem.ir['objective']['sense']
    now = time.monotonic()
    preparation['reference_model_construction_and_hash_s'] = now - phase_started
    phase_started = now
    task = TaskContract(kind=args.task, relative_gap=args.gap, absolute_gap=args.absolute_gap)
    task_context = _task_context(task)
    write_json(work / 'TASK_DEFINITION.json', task_context)
    card = (deepcopy(prepared_question['card']) if ready_mode else make_problem_card(data, problem,
        input_sha256=hashlib.sha256(data_bytes).hexdigest(), original_ir_sha256=ir_hash))
    reader = InstanceDataReader(data, input_sha256=card['raw_data']['input_sha256'])
    now = time.monotonic()
    preparation['task_card_and_reader_s'] = now - phase_started
    phase_started = now
    release = Path(args.release)
    prepared = ({'pins': ready_resources['pins']} if ready_mode else
                json.loads((release / 'PREPARED.json').read_bytes()))
    pins = prepared.get('pins') or {}
    own_pin = 'code/orpick/agent/async_service.py'
    if not ready_mode and (own_pin not in pins or sha(Path(__file__)) != pins[own_pin]):
        raise ValueError('running service is not bound to the frozen release source')
    pin_started = time.monotonic()
    for relative, expected in (() if ready_mode else pins.items()):
        path = Path(relative)
        if path.is_absolute() or '..' in path.parts or not isinstance(expected, str):
            raise ValueError('invalid release pin path')
        if budget.remaining <= policy.publication_reserve_s:
            raise TimeoutError('deadline reached during frozen release validation')
        if sha(release / path) != expected:
            raise ValueError('release source or asset binding mismatch: ' + relative)
    assets = (ready_resources['cards'] if ready_mode else
              json.loads((release / 'assets/TOOL_CARDS.json').read_bytes()))
    inventory = (ready_resources['inventory'] if ready_mode else
                 json.loads((release / 'assets/RUNTIME_CAPABILITIES.json').read_bytes()))
    for name in (() if ready_mode else ('TOOL_CARDS.json', 'RUNTIME_CAPABILITIES.json')):
        expected = prepared.get('pins', {}).get('assets/' + name)
        if not expected or sha(release / 'assets' / name) != expected:
            raise ValueError('release asset binding mismatch: ' + name)
    expected = recipe_ids(include_native=assets.get('native_family_extension') is True)
    if assets.get('pool_id') != POOL_ID or {x['recipe_id'] for x in assets['cards']} != set(expected):
        raise ValueError('release does not bind the complete declared recipe menu')
    if ready_mode:
        menu, checks, parameters = (deepcopy(prepared_question[key])
                                    for key in ('menu', 'checks', 'parameters'))
    else:
        menu, checks, parameters = candidate_menu(assets['cards'], problem, task, inventory, **({'autonomous': True} if autonomous else {}))
        menu = [{**deepcopy(card), 'session_interfaces': session_capability(card['recipe_id'])}
                for card in menu]
    ids = [x['recipe_id'] for x in menu]
    if not ids:
        raise ValueError('no recipe eligible for this original task')
    write_json(work / 'PREFLIGHT.json', {'checks': checks, 'eligible_ids': ids,
        'optimizer_calls': 0, 'release_pin_count': len(pins),
        'release_pin_validation_s': time.monotonic() - pin_started})
    write_json(work / 'INSTANCE_CARD.json', card)
    write_json(work / 'AGENT_MENU.json', {'cards': menu})
    now = time.monotonic()
    preparation['frozen_release_validation_and_menu_s'] = now - phase_started
    phase_started = now
    method = {'harness_version': 'async-session-v1',
        'recipe_id_scheme': METHOD_ID_SCHEME,
        'policy': policy.__dict__, 'pool_id': POOL_ID, 'release_sha256': sha(release / 'PREPARED.json'),
        'release_path': str(release.resolve()),
        'task': task.model_dump(), 'global_start_monotonic_s': start,
        'global_end_monotonic_s': deadline, 'all_online_costs_charged': True,
        'automatic_model_retry': False, 'new_algorithmic_computation': False,
        'model_exchange_lifecycle': MODEL_EXCHANGE_LIFECYCLE,
        'selection_reason_policy': SELECTION_REASON_PREVIEW_POLICY,
        'review_text_policy': REVIEW_TEXT_POLICY}
    from ..toolchains.cpu_allocation import limit_policy
    method['cpu_limit_policy'] = limit_policy()
    if autonomous:
        method['harness_version'] = 'autonomous-session-v1'
        for legacy_field in ('selection_reason_policy', 'review_text_policy'):
            method.pop(legacy_field)
    if run_mode:
        method.update(run_mode=run_mode, mode_contract_version=args.mode_contract_version)
    if ready_mode:
        from .ready_protocol import TIMING_PROTOCOL
        method.update(timing_protocol=TIMING_PROTOCOL, question_sha256=digest(prepared_question),
                      ready_release_sha256=ready_resources['release_sha256'])
    if getattr(args, 'model_cache_dir', None):
        method['model_cache_policy'] = 'isolated_episode_v1'
    if structural_directory:
        selector_version = frozen_selector_version(structural_directory)
        method.update(initial_selection_policy=selector_version,
            structural_selector_sha256=frozen_selector_files(selector_version)['selector.py'],
            structural_pool_sha256=STRUCTURAL_POOL_SHA256)
    model_needed = autonomous or (not initial_recipe and not structural_directory) or (bool(policy.review_fractions) and not args.review_control)
    configured_model = autonomous or bool(generation_options or getattr(args, 'model_base_url', None)
                            or getattr(args, 'model_provider', 'openai') != 'openai')
    model_configuration = None
    if configured_model:
        if client is None and model_needed:
            client = _make_client(args, budget, policy)
        model_configuration = _model_configuration(args, client, generation_options)
        method.update(model_configuration=model_configuration,
                      model_configuration_sha256=digest(model_configuration))
    write_json(work / 'METHOD.json', method)
    if client is None and model_needed:
        client = _make_client(args, budget, policy)
    now = time.monotonic()
    preparation['client_configuration_and_method_record_s'] = now - phase_started
    phase_started = now
    if autonomous:
        selected = None  # The agent can inspect data or submit before it launches a worker.
    elif structural_directory:
        expert_context = {'task_contract': task.kind, 'tool_pool_id': POOL_ID,
            'problem_context': card, 'eligible_tool_cards': menu}
        if selector_version == BLIND_RULE_VERSION:
            expert_context['budget_s'] = args.budget_s
        selected = _structural_selection(structural_directory,
            context=expert_context,
            work=work, budget=budget, reserve_s=policy.publication_reserve_s)
        if selected['recipe_id'] not in ids:
            raise ValueError('structural expert selected outside the eligible menu')
    elif initial_recipe:
        if initial_recipe not in ids:
            raise ValueError('fixed initial recipe is outside the eligible menu')
        selected = {'recipe_id': initial_recipe, 'reason': 'explicit development control'}
    else:
        context = {'problem_card': card, 'task': task.model_dump(),
            'task_definition': task_context, 'tool_cards': model_recipe_view(menu),
            'recipe_id_scheme': METHOD_ID_SCHEME,
            'remaining_global_s': budget.remaining, 'observation_tool': reader.tool_card(),
            'observations_remaining': args.max_data_reads,
            'harness': {'asynchronous_review': bool(policy.review_fractions) if run_mode else True,
                        'review_fractions': args.review_fractions,
                        'max_switches': args.max_switches, 'single_active_recipe': True}}
        messages = [{'role': 'system', 'content': PARAMETRIC_SELECT_SYSTEM},
                    {'role': 'user', 'content': json.dumps(context, ensure_ascii=False)}]
        selection_folder = work / 'selection'; selection_folder.mkdir()
        config = PipelineConfig(model=args.model, context_encoding='parametric_v1',
                                max_data_reads=args.max_data_reads)
        def exchange(stage, msgs, _tokens):
            return _model_exchange(client, selection_folder, stage, msgs,
                budget=budget, reserve_s=policy.publication_reserve_s,
                model_configuration=model_configuration, exchange_lifecycle=exchange_lifecycle)
        selected, _, _ = select_with_reads(out=selection_folder, config=config,
            messages=messages, exchange=exchange, ids=ids, reader=reader, budget=budget,
            event=lambda kind, **fields: None,
            selection_reason_policy=SELECTION_REASON_PREVIEW_POLICY)
    if not autonomous:
        write_json(work / 'SELECTION.json', selected)
    selected_at = time.monotonic()
    if not autonomous:
        preparation['initial_selection_s'] = selected_at - phase_started
    write_json(work / 'PREPARATION_TRACE.json', {
        'schema': 'orpick-async-preparation-trace-v1',
        'global_start_monotonic_s': start, 'global_end_monotonic_s': deadline,
        'run_request_started_monotonic_s': run_started,
        ('controller_ready_monotonic_s' if autonomous else 'initial_selection_finished_monotonic_s'): selected_at,
        'elapsed_before_run_request_s': max(0., run_started - start),
        'substeps_s': preparation,
        'all_online_costs_charged_to_global_budget': True,
        'optimizer_probes': 0, 'preselection_reference_builds': 0 if ready_mode else 1,
        'scope': ('Preparation before the first agent action' if autonomous else
                  'Function-entry through initial selection; prior wrapper/import time is '
                  'the global-start offset; excludes trace write and subsequent session setup')})
    ledger = ArtifactLedger(task=task, ir_hash=ir_hash, instance_id=data['instance_id'],
                            objective_scale=objective_scale, sense=sense)

    from ..toolchains.tasks import autonomous_stage_task

    defaults = parameters

    def stage_task(recipe_id):
        return autonomous_stage_task(recipe_id, task) if autonomous else task

    def launch(*, recipe_id, stage_id, remaining_s, initial_incumbent_ref, plan_sha256, parameters=None):
        folder = work / stage_id
        folder.mkdir(exist_ok=False)
        request = {'tool_id': recipe_id, 'pool_id': POOL_ID, 'instance': data,
            'parameters': defaults[recipe_id] if parameters is None else parameters,
            'task': stage_task(recipe_id).model_dump(),
            'budget': {'time_s': remaining_s, 'memory_mb': 8192.},
            'execution': {'policy': 'shared_global_deadline_v1', 'hard_end_monotonic_s': deadline},
            'session': {'session_id': output.name, 'stage_id': stage_id,
                'observation_interval_s': policy.observation_interval_s}}
        if run_mode:
            # ORPick keeps resource checks and verified checkpoints, without
            # the optional progress transport thread or selected-runtime preload.
            request['session']['enabled'] = run_mode == 'orpick-switch'
        if autonomous:
            request['session']['mode_contract_version'] = args.mode_contract_version
        if initial_incumbent_ref:
            request['initial_incumbent_ref'] = deepcopy(initial_incumbent_ref)
        binding = {'call_sha256': digest(request), 'plan_sha256': plan_sha256}
        write_json(folder / 'FROZEN_CALL.json', {**binding, 'request': request})
        python_entry = (ready_resources['recipe_python_entry'] if ready_mode
                        else str(release / 'python.sh'))
        handle = handle_class(request, python_entry=python_entry,
            destination=folder / 'call', binding=binding).start()
        return handle, binding, remaining_s

    review_number = [0]
    def review(snapshot):
        number = review_number[0]; review_number[0] += 1
        # Scripted decisions are explicit development controls, never LLM scores.
        if args.review_control:
            value = {'action': args.review_control, 'snapshot_id': snapshot['snapshot_id'],
                     'reason': 'explicit development control'}
            if switch_recipe:
                value['recipe_id'] = switch_recipe
            if args.review_delay_s:
                time.sleep(args.review_delay_s)
            return value
        response = _model_exchange(client, work / 'reviews', 'review_%02d' % number,
            [{'role': 'system', 'content': REVIEW_SYSTEM},
             {'role': 'user', 'content': json.dumps({'problem_card': card,
                'task_definition': task_context,
                'recipe_id_scheme': METHOD_ID_SCHEME,
                'tool_cards': model_recipe_view(menu),
                'review': model_recipe_view(snapshot)}, ensure_ascii=False, allow_nan=False)}],
            budget=budget, reserve_s=policy.publication_reserve_s,
            model_configuration=model_configuration, exchange_lifecycle=exchange_lifecycle)
        normalization = {}
        action = _review_action(response, text_policy=REVIEW_TEXT_POLICY,
                                normalization_record=normalization)
        prefix = work / 'reviews' / ('review_%02d' % number)
        normalization['response_artifact_sha256'] = sha(str(prefix) + '_response.json')
        write_json(str(prefix) + '_text_normalization.json', normalization)
        return action

    def finalize_review(*, snapshot, reason, cutoff_monotonic_s):
        exchange_lifecycle.abandon(work / 'reviews',
            'review_%02d' % snapshot['review_index'], snapshot_id=snapshot['snapshot_id'],
            reason=reason, cutoff_monotonic_s=cutoff_monotonic_s,
            model_configuration_sha256=digest(model_configuration) if model_configuration else None)

    if autonomous:
        from .autonomous_actions import run_agent
        outcome = run_agent(work=work, budget=budget, ledger=ledger, launch=launch, stage_task=stage_task,
            policy=policy, card=card, menu=menu, reader=reader, task_context=task_context,
            client=client, exchange=_model_exchange, lifecycle=exchange_lifecycle,
            model_configuration=model_configuration)
    else:
        session = AsyncSession(folder=work / 'session', policy=policy, budget=budget,
            ledger=ledger, candidates=ids, launch=launch, review=review,
            review_finalizer=finalize_review if not args.review_control else None)
        outcome = session.run(selected['recipe_id'])
    delivery = outcome['delivery']
    witness = ledger.best['values_path'] if ledger.best else None
    witness_hash = ledger.best['values_sha256'] if ledger.best else None
    payload = {**outcome, 'instance_id': data['instance_id'], 'pool_id': POOL_ID,
        'original_ir_sha256': ir_hash, 'task': task.model_dump(),
        'harness_version': method['harness_version'], 'routing_mode': (('blind_expert_r1'
            if selector_version == BLIND_RULE_VERSION else 'structural_expert_r1') if structural_directory else
            'development_control' if args.review_control or initial_recipe else 'LLM'),
        'assignment_artifact': 'SOLUTION.json.gz' if witness else None,
        'whole_task_resource_acceptance': 'requires_external_guard_audit'}
    if run_mode:
        payload.update(run_mode=run_mode, mode_contract_version=args.mode_contract_version)
    published = publish_delivery(output, payload, timeout_s=budget.remaining,
        witness=witness, witness_sha=witness_hash)
    ack = {'published_and_read_back': True, 'delivered_elapsed_s': budget.elapsed,
           'requirement_met': delivery['requirement_met'], 'publication': published,
           'global_start_monotonic_s': start, 'global_end_monotonic_s': deadline}
    ack.update(classify_delivery(ack, task_deadline_s=args.budget_s, execution_limit_s=args.budget_s))
    write_json(work / 'DELIVERY_ACK.json', ack)
    return {**ack, 'review_count': outcome['review_count'], 'switch_count': outcome['switch_count'],
            'work_dir': str(work), 'output': str(output)}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['orpick', 'orpick-switch'],
        help='Execution mode supplied by the public entry')
    from .ready_protocol import MODE_CONTRACT, AUTONOMOUS_CONTRACT
    p.add_argument('--mode-contract-version', choices=(MODE_CONTRACT, AUTONOMOUS_CONTRACT),
                   help='ORPick-Switch defaults to agent-controlled scheduling; v1 replays fixed review')
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--work-dir')
    p.add_argument('--release', required=True)
    p.add_argument('--budget-s', type=float, required=True)
    p.add_argument('--task', choices=['F', 'Q', 'C'], default='Q')
    p.add_argument('--gap', type=float, help='C relative gap; autonomous C defaults to the panel target 0.001')
    p.add_argument('--absolute-gap', type=float, default=1e-6)
    p.add_argument('--model', default='Qwen/Qwen3.5-9B')
    p.add_argument('--model-provider', choices=['openai', 'vllm', 'anthropic'], default='openai')
    p.add_argument('--model-base-url')
    p.add_argument('--model-cache-dir', help='Optional isolated current-episode work/model_cache directory')
    p.add_argument('--reasoning-effort', choices=['low', 'medium', 'high', 'xhigh', 'max'])
    p.add_argument('--thinking', choices=['enabled', 'disabled'])
    p.add_argument('--review-fractions', nargs='*', type=float)
    p.add_argument('--max-switches', type=int, choices=[0, 1])
    p.add_argument('--observation-interval-s', type=float, default=1.)
    p.add_argument('--publication-reserve-s', type=float, default=2.)
    p.add_argument('--max-data-reads', type=int, choices=[0, 1, 2])
    p.add_argument('--recipe', choices=(*recipe_id_choices(), *NATIVE_RECIPES))
    p.add_argument('--initial-selector-dir', help='Exact frozen StructuralR1 or BlindExpertR1 directory')
    p.add_argument('--review-control', choices=['continue', 'deliver', 'switch'])
    p.add_argument('--switch-recipe', choices=(*recipe_id_choices(), *NATIVE_RECIPES))
    p.add_argument('--review-delay-s', type=float, default=0.)
    return p


def main():
    print(json.dumps(run_request(parser().parse_args()), ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
