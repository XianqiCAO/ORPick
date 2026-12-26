"""Opt-in whole-task guard for the asynchronous recipe service.

The controller, model request threads and all recipe processes share one
CPU budget, 8 GiB limit and absolute deadline. Worker output is archived,
never forwarded to the caller. This entry does not activate a deployment.
"""
import time
_ENTRY_START_MONOTONIC_S = time.monotonic()

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import uuid

from ..toolchains.artifacts import sha, write_json
from ..toolchains.process_guard import run_guarded
from ..toolchains.session import RunControl
from ..toolchains.cpu_allocation import BOUNDARY_CHECK, limit_policy, QUOTA_POLICY, quota_evidence_valid


MEMORY_MB = 8192


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False,
        separators=(',', ':')).encode()).hexdigest()


def _arguments(argv):
    outer = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    outer.add_argument('--python-entry', required=True,
        help='Frozen company native-budget Python wrapper')
    outer.add_argument('--task-start-monotonic-s', type=float,
        help='Original request start on this host; may only reduce the remaining budget')
    options, service_argv = outer.parse_known_args(argv)
    # Do not import async_service here: its imports belong inside the guard.
    service = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    service.add_argument('--output', required=True)
    service.add_argument('--work-dir')
    service.add_argument('--budget-s', required=True, type=float)
    known, _ = service.parse_known_args(service_argv)
    return options, known, service_argv


def _mask(affinity, *, injected):
    available = None
    if not injected:
        if sys.platform != 'linux' or not Path('/proc/self/status').is_file():
            raise RuntimeError('The whole-task resource guard requires Linux /proc')
    if limit_policy() == QUOTA_POLICY:
        return []
    if not injected:
        if not Path('/usr/bin/taskset').is_file() or not hasattr(os, 'sched_getaffinity'):
            raise RuntimeError('The whole-task resource guard requires Linux taskset affinity')
        available = set(os.sched_getaffinity(0))
    if affinity is None:
        if available is None:
            raise ValueError('An injected runner requires an explicit test affinity')
        affinity = sorted(available)[:8]
    mask = list(affinity)
    if (len(mask) != 8 or len(set(mask)) != 8 or
            any(type(cpu) is not int or cpu < 0 for cpu in mask)):
        raise ValueError('Exactly eight distinct nonnegative CPU IDs are required')
    if available is not None and not set(mask).issubset(available):
        raise ValueError('Requested CPUs are outside the inherited allocation')
    return sorted(mask)


def _sampled_limits_valid(guard, affinity):
    evidence = guard.get('cpu_evidence') or {}
    masks = evidence.get('observed_masks') or []
    peak = guard.get('peak_rss_mb')
    dynamic = evidence.get('limit_policy') == QUOTA_POLICY
    boundary = dynamic and evidence.get('quota_check') == BOUNDARY_CHECK
    cpu_ok = quota_evidence_valid(evidence) if dynamic else bool(
        not evidence.get('allocation_violations') and all(
            isinstance(mask, (list, tuple)) and mask and
            all(type(cpu) is int for cpu in mask) and set(mask).issubset(affinity) for mask in masks))
    return bool(type(peak) in (int, float) and math.isfinite(peak) and 0 <= peak <= MEMORY_MB
        and evidence.get('samples', 0) > 0 and (boundary or masks)
        and evidence.get('requested_affinity') == affinity
        and not evidence.get('affinity_violations')
        and cpu_ok
        and guard.get('guard_reason') not in {'memory_limit', 'cpu_affinity_violation', 'cpu_quota_violation'})


def _archive_family_receipt(source, destination):
    """Archive exact local control bytes only after the process family exits."""
    if not source.is_file():
        return None
    payload = source.read_bytes()
    expected = hashlib.sha256(payload).hexdigest()
    temporary = destination.with_name(destination.name + '.copy-' + uuid.uuid4().hex)
    temporary.write_bytes(payload)
    os.replace(temporary, destination)
    if destination.read_bytes() != payload:
        raise OSError('Archived process-family receipt differs from its local source')
    return expected


def run(argv=None, *, guard_runner=None, affinity=None, entry_start_monotonic_s=None):
    """Run once; ``guard_runner`` is a mock-only seam, never Linux evidence."""
    received = time.monotonic()
    options, args, service_argv = _arguments(sys.argv[1:] if argv is None else list(argv))
    if not math.isfinite(args.budget_s) or args.budget_s <= 0:
        raise ValueError('A positive finite whole-task budget is required')
    started = received if entry_start_monotonic_s is None else float(entry_start_monotonic_s)
    anchor = 'api_call_start' if entry_start_monotonic_s is None else 'entry_module_start'
    if not math.isfinite(started) or started > received:
        raise ValueError('Entry start must be finite and cannot be in the future')
    if options.task_start_monotonic_s is not None:
        supplied = options.task_start_monotonic_s
        if not math.isfinite(supplied) or supplied > started:
            raise ValueError('Task start must be finite and cannot be later than the entry start')
        started = supplied
        anchor = 'provided_task_start_monotonic_s'
    deadline = started + args.budget_s
    if not math.isfinite(deadline):
        raise ValueError('The absolute whole-task deadline must be finite')
    injected = guard_runner is not None
    selected = _mask(affinity, injected=injected)
    if not injected and selected:
        os.sched_setaffinity(0, selected)
    python_entry = Path(options.python_entry).resolve(strict=True)
    if not python_entry.is_file():
        raise ValueError('Python entry must be a frozen wrapper file')
    output = Path(args.output).resolve()
    work = Path(args.work_dir).resolve() if args.work_dir else output.with_name(output.name + '.work')
    folder = output.with_name(output.name + '.outer_guard')
    if any(path.exists() for path in (output, work, folder)):
        raise FileExistsError('Existing task artifacts must be inspected; never overwrite or retry')
    folder.mkdir(parents=True, mode=0o700)
    family_token = uuid.uuid4().hex
    # Lifecycle signalling must not block on shared-storage publication. Keep
    # the private spool for diagnosis if the later archival step fails.
    family_spool = Path(tempfile.mkdtemp(prefix='orpick-whole-family-', dir='/tmp'))
    family_path = family_spool / 'FAMILY.json'
    family_archive = folder / 'FAMILY.json'
    service_command = ['/bin/bash', str(python_entry), '-m', 'orpick.agent.async_service', *service_argv]
    command = ['/bin/bash', str(python_entry), '-m', 'orpick.toolchains.process_family',
        '--', *service_command]
    intent = {'schema': 'async-whole-task-intent-v1', 'platform_system': sys.platform,
        'guard_engine': ('injected_test_runner' if injected else
                         'linux_cgroup_quota_subreaper_v1' if limit_policy() == QUOTA_POLICY
                         else 'linux_proc_taskset_subreaper_v1'),
        'development_control': injected, 'global_start_monotonic_s': started,
        'clock_anchor': anchor, 'request_received_monotonic_s': received,
        'global_end_monotonic_s': deadline, 'budget_s': args.budget_s,
        'memory_mb': MEMORY_MB, 'affinity': selected, 'cpu_limit_policy': limit_policy(),
        'command': command, 'command_sha256': _digest(command),
        'python_entry': str(python_entry), 'python_entry_sha256': sha(python_entry),
        'entry_source_sha256': sha(__file__), 'service_module': 'orpick.agent.async_service',
        'family_launcher_source_sha256': sha(Path(__file__).parents[1]/'toolchains'/'process_family.py'),
        'guard_source_sha256': sha(Path(__file__).parents[1]/'toolchains'/'process_guard.py'),
        'output': str(output), 'work_dir': str(work),
        'family_status_path': str(family_path), 'family_token': family_token,
        'family_archive_path': str(family_archive), 'family_local_spool': str(family_spool),
        'resource_scope': 'guard supervisor, controller, model request threads, recipe descendants and publication IO'}
    write_json(folder / 'INTENT.json', intent)
    env = {**os.environ, 'ORPICK_SERVICE_START': str(started),
        'ORPICK_SERVICE_END': str(deadline), 'ORPICK_FAMILY_STATUS': str(family_path),
        'ORPICK_FAMILY_TOKEN': family_token}
    control = RunControl()
    result = {'schema': 'async-whole-task-result-v1', 'outer_guard': str(folder),
        'intent_sha256': sha(folder / 'INTENT.json'), 'guard_sha256': None,
        'platform_system': sys.platform, 'guard_engine': intent['guard_engine'],
        'development_control': injected, 'global_start_monotonic_s': started,
        'clock_anchor': anchor, 'request_received_monotonic_s': received,
        'global_end_monotonic_s': deadline, 'budget_s': args.budget_s,
        'memory_mb': MEMORY_MB, 'affinity': selected,
        'output': str(output), 'work_dir': str(work), 'guard_complete': False,
        'family_local_spool': str(family_spool),
        'resource_valid': False, 'containment_valid': False, 'process_tree_exited': False,
        'worker_exit_before_deadline': False, 'worker_exit_monotonic_s': None}
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Whole-task budget exhausted before service launch')
        guard = (run_guarded if guard_runner is None else guard_runner)(command, b'{}',
            env=env, wall_limit_s=remaining, memory_mb=MEMORY_MB, affinity=selected,
            hard_end_monotonic_s=deadline, control=control,
            family_status_path=family_path, family_token=family_token, include_guard_process=True)
        guard = dict(guard)
        for name in ('stdout', 'stderr'):
            stream = guard.pop(name)
            if not isinstance(stream, bytes):
                raise TypeError('Guard output streams must be bytes')
            (folder / ('WORKER.' + name + '.log')).write_bytes(stream)
        write_json(folder / 'GUARD.json', guard)
        state = guard.get('session_control') or control.snapshot()
        exited = state.get('exit_monotonic_s')
        valid_exit = type(exited) in (int, float) and math.isfinite(exited)
        sampled = _sampled_limits_valid(guard, selected)
        containment = (state.get('family_verified') is True and
            state.get('process_tree_exited') is True)
        family_sha = _archive_family_receipt(family_path, family_archive)
        if containment and family_sha is None:
            raise RuntimeError('Confirmed process-family receipt is missing during archival')
        if family_sha is not None:
            result['family_sha256'] = family_sha
        result.update(guard_complete=True, guard_sha256=sha(folder / 'GUARD.json'),
            returncode=guard.get('returncode'), guard_reason=guard.get('guard_reason'),
            sampled_limits_valid=sampled,
            containment_valid=containment,
            resource_valid=bool(sampled and containment and not injected),
            resource_evidence_status='mock_only' if injected else 'sampled_linux_process_family',
            process_tree_exited=state.get('process_tree_exited') is True,
            worker_exit_monotonic_s=exited if valid_exit else None,
            worker_exit_before_deadline=bool(valid_exit and started <= exited <= deadline))
    except Exception as exc:
        # Exceptions may contain environment or model data. Retain their type,
        # without copying exception text or tracebacks into shared artifacts.
        result.update(error_type=type(exc).__name__, status='guard_error')
        write_json(folder / 'ERROR.json', {'error_type': type(exc).__name__})
    result['guard_returned_monotonic_s'] = time.monotonic()
    result['elapsed_s'] = result['guard_returned_monotonic_s'] - started
    result['delivery_ack_present'] = (work / 'DELIVERY_ACK.json').is_file()
    result.setdefault('status', 'guard_completed')
    write_json(folder / 'RESULT.json', result)
    return result


def main():
    result = run(entry_start_monotonic_s=_ENTRY_START_MONOTONIC_S)
    # Worker logs can contain model responses. Only these metadata leave stdout.
    print(json.dumps({key: result[key] for key in ('status', 'outer_guard',
        'guard_complete', 'process_tree_exited', 'resource_valid')}, allow_nan=False), flush=True)
    return 0 if (result['guard_complete'] and result['resource_valid'] and result['process_tree_exited']
        and result.get('returncode') == 0) else 1


if __name__ == '__main__':
    raise SystemExit(main())
