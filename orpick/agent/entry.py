"""Single public entry for ORPick and ORPick-Switch.

Public preparation precedes t0. One family guard covers bootstrap and the task;
the task deadline is bound exactly once when the question is first released.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import uuid

from .async_entry import MEMORY_MB, _mask, _sampled_limits_valid, _archive_family_receipt, _digest
from .ready_protocol import (TIMING_PROTOCOL, RUN_MODES,
                             DispatchGate, prepare_question, normalize_mode, autonomous_mode)
from ..toolchains.artifacts import sha, write_json
from ..toolchains.process_guard import run_guarded
from ..toolchains.session import RunControl
from ..toolchains.cpu_allocation import limit_policy, QUOTA_POLICY


def run(argv=None, *, guard_runner=None, affinity=None, question_preparer=prepare_question):
    outer = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    outer.add_argument('--python-entry', required=True, help='Pinned Linux Python wrapper')
    outer.add_argument('--readiness-timeout-s', type=float, default=120.)
    outer.add_argument('--mode', choices=RUN_MODES, required=True,
        help='Initial selection or autonomous ORPick-Switch; use --mode-contract-version for legacy replay')
    options, service_argv = outer.parse_known_args(sys.argv[1:] if argv is None else argv)
    from .async_service import parser
    service_parser = parser()
    service_parser.set_defaults(review_fractions=None, max_switches=None)
    args = service_parser.parse_args(service_argv)
    missing_fractions = args.review_fractions is None
    missing_switches = args.max_switches is None
    args.mode = options.mode
    normalize_mode(args)
    # Freeze the resolved policy in the actual dispatch, not just in the caller.
    service_argv += ['--mode', options.mode]
    if '--mode-contract-version' not in service_argv and not any(
            arg.startswith('--mode-contract-version=') for arg in service_argv):
        service_argv += ['--mode-contract-version', args.mode_contract_version]
    if not autonomous_mode(args) and missing_fractions:
        service_argv += ['--review-fractions', *map(str, args.review_fractions)]
    if not autonomous_mode(args) and missing_switches:
        service_argv += ['--max-switches', str(args.max_switches)]
    if any(not math.isfinite(v) or v <= 0 for v in (args.budget_s, options.readiness_timeout_s)):
        raise ValueError('positive finite task budget and readiness timeout required')
    injected = guard_runner is not None
    selected = _mask(affinity, injected=injected)
    if not injected and selected:
        os.sched_setaffinity(0, selected)
    python_entry = Path(options.python_entry).resolve(strict=True)
    output = Path(args.output).resolve()
    work = Path(args.work_dir).resolve() if args.work_dir else output.with_name(output.name + '.work')
    folder = output.with_name(output.name + '.outer_guard')
    if any(p.exists() for p in (output, work, folder)):
        raise FileExistsError('existing task artifacts must never be overwritten or retried')
    question = question_preparer(args)
    folder.mkdir(parents=True, mode=0o700)
    spool = Path(tempfile.mkdtemp(prefix='orpick-ready-', dir='/tmp'))
    token = uuid.uuid4().hex
    family = spool / 'FAMILY.json'
    gate = DispatchGate(spool, token=token, question=question, service_argv=service_argv)
    command = ['/bin/bash', str(python_entry), '-m', 'orpick.toolchains.process_family', '--',
        '/bin/bash', str(python_entry), '-m', 'orpick.agent.ready_worker',
        '--control-dir', str(spool), '--release', str(Path(args.release).resolve())]
    intent = {'schema': 'async-ready-task-intent-v1', 'timing_protocol': TIMING_PROTOCOL,
        'entry_point': 'orpick.agent.entry', 'run_mode': options.mode,
        'mode_contract_version': args.mode_contract_version,
        'platform_system': sys.platform,
        'guard_engine': ('injected_test_runner' if injected else
                         'linux_cgroup_quota_subreaper_v1' if limit_policy() == QUOTA_POLICY
                         else 'linux_proc_taskset_subreaper_v1'),
        'development_control': injected, 'budget_s': args.budget_s,
        'readiness_timeout_s': options.readiness_timeout_s,
        'memory_mb': MEMORY_MB, 'affinity': selected, 'cpu_limit_policy': limit_policy(), 'command': command,
        'command_sha256': _digest(command), 'python_entry': str(python_entry),
        'python_entry_sha256': sha(python_entry), 'entry_source_sha256': sha(__file__),
        'question_sha256': gate.question_sha256, 'release_sha256': question['release_sha256'],
        'resource_scope': 'guard supervisor, READY worker, model threads and recipe descendants',
        'family_token': token, 'family_status_path': str(family),
        'family_archive_path': str(folder / 'FAMILY.json'), 'family_local_spool': str(spool),
        'output': str(output), 'work_dir': str(work)}
    write_json(folder / 'INTENT.json', intent)
    env = {key: value for key, value in os.environ.items()
        if key not in {'ORPICK_SERVICE_START', 'ORPICK_SERVICE_END', 'ORPICK_OUTER_END'}}
    env.update(ORPICK_FAMILY_STATUS=str(family), ORPICK_FAMILY_TOKEN=token)
    result = {'schema': 'async-ready-task-result-v1', 'timing_protocol': TIMING_PROTOCOL,
        'run_mode': options.mode, 'mode_contract_version': args.mode_contract_version,
        'outer_guard': str(folder), 'intent_sha256': sha(folder / 'INTENT.json'),
        'guard_complete': False, 'process_tree_exited': False, 'containment_valid': False,
        'resource_valid': False, 'worker_exit_before_deadline': False,
        'development_control': injected, 'family_local_spool': str(spool),
        'new_protocol_score': None, 'score_computed': False}
    try:
        guard = (run_guarded if guard_runner is None else guard_runner)(command, b'{}',
            env=env, wall_limit_s=options.readiness_timeout_s, memory_mb=MEMORY_MB,
            affinity=selected, control=RunControl(), family_status_path=family,
            family_token=token, include_guard_process=True, deadline_handoff=gate)
        guard = dict(guard)
        for name in ('stdout', 'stderr'):
            stream = guard.pop(name)
            if not isinstance(stream, bytes):
                raise TypeError('guard streams must be bytes')
            (folder / ('WORKER.' + name + '.log')).write_bytes(stream)
        write_json(folder / 'GUARD.json', guard)
        state = guard.get('session_control') or {}
        containment = state.get('family_verified') is True and state.get('process_tree_exited') is True
        sampled = _sampled_limits_valid(guard, selected)
        family_sha = _archive_family_receipt(family, folder / 'FAMILY.json')
        if containment and family_sha is None:
            raise RuntimeError('confirmed family receipt missing during archival')
        for name in ('READY.json', 'CLOCK.json', 'RECIPE_PYTHON.sh'):
            path = spool / name
            if path.exists():
                _archive_family_receipt(path, folder / name)
        exited = state.get('exit_monotonic_s')
        bound = gate.bound
        on_time = bool(bound and type(exited) in (int, float) and math.isfinite(exited)
            and bound['global_start_monotonic_s'] <= exited <= bound['global_end_monotonic_s'])
        result.update(guard_complete=True, guard_sha256=sha(folder / 'GUARD.json'),
            family_sha256=family_sha, sampled_limits_valid=sampled, containment_valid=containment,
            resource_valid=bool(sampled and containment and not injected),
            process_tree_exited=state.get('process_tree_exited') is True,
            worker_exit_monotonic_s=exited, worker_exit_before_deadline=on_time,
            returncode=guard.get('returncode'), guard_reason=guard.get('guard_reason'),
            task_dispatched=bound is not None, clock=bound,
            status='guard_completed' if bound else 'readiness_failed')
        if bound:
            result.update(global_start_monotonic_s=bound['global_start_monotonic_s'],
                          global_end_monotonic_s=bound['global_end_monotonic_s'])
    except Exception as exc:
        result.update(status='guard_error', error_type=type(exc).__name__)
        write_json(folder / 'ERROR.json', {'error_type': type(exc).__name__})
    result['guard_returned_monotonic_s'] = time.monotonic()
    result['delivery_ack_present'] = (work / 'DELIVERY_ACK.json').is_file()
    write_json(folder / 'RESULT.json', result)
    return result


def main():
    result = run()
    print(json.dumps({key: result.get(key) for key in
        ('status', 'outer_guard', 'guard_complete', 'process_tree_exited', 'resource_valid')},
        allow_nan=False), flush=True)
    return 0 if (result['guard_complete'] and result['resource_valid']
        and result.get('worker_exit_before_deadline') and result.get('returncode') == 0) else 1


if __name__ == '__main__':
    raise SystemExit(main())
