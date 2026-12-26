"""Bound solver process groups and sample their real affinity, threads and RSS."""
import os
import json
import math
from pathlib import Path
import signal
import subprocess
import tempfile
import time
from contextlib import nullcontext

from .cpu_allocation import (BOUNDARY_CHECK, QUOTA_BINDING_FIELDS, QUOTA_POLICY,
                             limit_policy, quota_snapshot, whole_task_quota_owner)


def process_birth(pid):
    try: return (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[19]
    except (FileNotFoundError, ProcessLookupError): return None


def process_handle(pid):
    birth = process_birth(pid)
    if birth is None: return None
    try:
        fd = os.pidfd_open(pid) if hasattr(os, 'pidfd_open') else None
    except ProcessLookupError: return None
    except OSError: fd = None
    if fd is not None and process_birth(pid) != birth:
        # Opening a pidfd can race PID reuse. Never associate the old birth
        # identity with a descriptor that may refer to the replacement process.
        os.close(fd)
        return None
    return fd, birth


def kill_handle(pid, handle):
    fd, birth = handle
    try:
        if fd is not None and hasattr(signal, 'pidfd_send_signal'):
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        elif process_birth(pid) == birth:
            # The portable Python was built against older kernel headers;
            # match /proc's start tick before touching an observed descendant.
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError: pass


def _stop_handle(pid, handle):
    fd, birth = handle
    try:
        if fd is not None and hasattr(signal, 'pidfd_send_signal'):
            signal.pidfd_send_signal(fd, signal.SIGSTOP)
        elif process_birth(pid) == birth:
            os.kill(pid, signal.SIGSTOP)
    except ProcessLookupError:
        pass


def _quiesce_for_termination(proc, descendants):
    """Prevent new forks while discovering separate-session descendants.

    This is a short termination step, not a solver pause/resume API. Keep the
    parent alive until the repeated tree walk has found and stopped children.
    """
    try:
        os.killpg(proc.pid, signal.SIGSTOP)
    except ProcessLookupError:
        return False
    root_birth = process_birth(proc.pid)
    if root_birth is None:
        return False
    previous = None
    until = time.monotonic()+.1
    while True:
        current = tree_snapshot(proc.pid, sample_affinity=False)
        if proc.pid not in current:
            return False
        for pid in current:
            if pid == proc.pid:
                continue
            if pid not in descendants or process_birth(pid) != descendants[pid][1]:
                handle = process_handle(pid)
                if handle is not None:
                    descendants[pid] = handle
            if pid in descendants:
                _stop_handle(pid, descendants[pid])
        identities = {(pid, handle[1]) for pid, handle in descendants.items()}
        if (identities == previous and _stopped_or_exited(proc.pid, root_birth)
                and all(_stopped_or_exited(pid, handle[1])
                        for pid, handle in descendants.items())):
            return True
        if time.monotonic() >= until:
            return False
        previous = identities
        time.sleep(.005)


def _finish_verified_family(proc, descendants, *, until):
    """Keep a verified subreaper alive to publish its real wait-all receipt.

    A failed freeze can leave the root stopped while a child is still in an
    uninterruptible operation. Killing that root would destroy the only owner
    capable of proving all adopted descendants exited. This bounded fallback
    kills descendants and resumes only the root, then discovers adopted children
    until the root exits. The caller must still validate its bound receipt.
    """
    if proc.poll() is not None:
        return True
    for child, handle in reversed(list(descendants.items())):
        kill_handle(child, handle)
    try:
        os.kill(proc.pid, signal.SIGCONT)
    except ProcessLookupError:
        pass
    while proc.poll() is None:
        for child in tree_snapshot(proc.pid, sample_affinity=False):
            if child == proc.pid:
                continue
            if child not in descendants or process_birth(child) != descendants[child][1]:
                handle = process_handle(child)
                if handle is not None:
                    descendants[child] = handle
            if child in descendants:
                kill_handle(child, descendants[child])
        remaining = until - time.monotonic()
        if remaining <= 0:
            return proc.poll() is not None
        time.sleep(min(.01, remaining))
    return True


def tree_snapshot(pid, *, follow_children=True, sample_affinity=True):
    pending, found = [pid], {}
    while pending:
        current = pending.pop()
        if current in found: continue
        root = Path('/proc') / str(current)
        try:
            fields = dict(s.split(':', 1) for s in (root / 'status').read_text().splitlines() if ':' in s)
            tasks = list((root / 'task').iterdir())
            affinities = []
            for task in tasks:
                try:
                    if sample_affinity:
                        affinities.append(sorted(os.sched_getaffinity(int(task.name))))
                    if follow_children:
                        pending.extend(int(s) for s in (task / 'children').read_text().split())
                except (FileNotFoundError, ProcessLookupError): pass
            found[current] = {'rss': float(fields.get('VmRSS', '0 kB').split()[0]) / 1024,
                              'hwm': float(fields.get('VmHWM', '0 kB').split()[0]) / 1024,
                              'threads': len(tasks), 'affinities': affinities}
        except (FileNotFoundError, ProcessLookupError): pass
    return found


def _same_running_process(pid, birth):
    """A zombie has exited even if its parent has not reaped it yet."""
    try:
        fields = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
        return fields[19] == birth and fields[0] not in {'Z', 'X'}
    except (FileNotFoundError, ProcessLookupError):
        return False


def _stopped_or_exited(pid, birth):
    try:
        fields = (Path('/proc')/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()
        return fields[19] != birth or fields[0] in {'T', 't', 'Z', 'X'}
    except (FileNotFoundError, ProcessLookupError):
        return True


def _family_ready(path, token, pid, birth, require_complete=False):
    if path is None or token is None:
        return False
    try:
        data = Path(path).read_bytes()
        if len(data) > 4096:
            return False
        value = json.loads(data)
        return (value.get('schema') == 'linux-process-family-v1'
                and value.get('token') == token and value.get('pid') == pid
                and value.get('birth') == birth
                and value.get('subreaper_verified') is True
                and (not require_complete or value.get('all_children_reaped') is True))
    except (OSError, ValueError, AttributeError):
        return False


def run_guarded(command, payload, *, env, wall_limit_s, memory_mb, affinity,
                solve_clock_path=None, solve_limit_s=None, on_poll=None, control=None,
                hard_end_monotonic_s=None, family_status_path=None, family_token=None,
                include_guard_process=False, deadline_handoff=None):
    policy = limit_policy(env)
    use_quota = policy == QUOTA_POLICY
    if use_quota:
        affinity = []
    else:
        assert len(affinity) == len(set(affinity)) == 8
    quota_start = quota_snapshot() if use_quota else None
    owner = whole_task_quota_owner(quota_start) if use_quota and include_guard_process else nullcontext()
    quota_last = None
    quota_violations = []
    peak = tree_peak = 0.0
    peak_threads = peak_processes = samples = 0
    solve_peak_threads = solve_samples = 0
    observed_masks, bootstrap_masks, violations = set(), set(), []
    reason = None
    pending_stop_reason = None
    family_verified = quiesced = False
    solve_clock = None
    handoff = None
    handoff_error = None
    if deadline_handoff is not None and (control is None or hard_end_monotonic_s is not None):
        raise ValueError('READY handoff requires family control and an unbound task deadline')
    ticks = os.sysconf('SC_CLK_TCK')
    thread_ticks = {}
    # Bind cleanup to observed process identity, including setsid engines.
    # The shared Python's old build does not always expose the pidfd API.
    known_descendants = {}
    started = time.monotonic(); start_ns = time.time_ns()
    guard_end = started+wall_limit_s
    if hard_end_monotonic_s is not None:
        guard_end = min(guard_end, float(hard_end_monotonic_s))
        if not guard_end > started:
            raise TimeoutError('Absolute task deadline reached before worker launch')
    env={**env,'ORPICK_OUTER_END':str(guard_end)}
    with owner, tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        inp.write(payload); inp.seek(0)
        # taskset applies the mask before the compatibility loader or Python starts.
        launch = command if use_quota else ['/usr/bin/taskset', '-c', ','.join(map(str, affinity))] + command
        proc = subprocess.Popen(launch,
                                stdin=inp, stdout=stdout, stderr=stderr, env=env, start_new_session=True)
        worker_birth = process_birth(proc.pid)
        if control is not None:
            control.worker_started(proc.pid, worker_birth, started)
        while proc.poll() is None:
            if control is not None and not family_verified:
                family_verified = _family_ready(family_status_path, family_token,
                                                proc.pid, worker_birth)
            if solve_clock_path:
                try: solve_clock = json.loads(Path(solve_clock_path).read_text())
                except (FileNotFoundError, json.JSONDecodeError): pass
            found = tree_snapshot(proc.pid, sample_affinity=not use_quota); samples += 1
            for child in found:
                if child != proc.pid and (child not in known_descendants or
                        process_birth(child) != known_descendants[child][1]):
                    handle = process_handle(child)
                    if handle is not None: known_descendants[child] = handle
            if include_guard_process:
                # Only the outer entry opts in: count the supervisor itself in
                # the same aggregate cap, without treating it as a kill target.
                own = tree_snapshot(os.getpid(), follow_children=False, sample_affinity=not use_quota)
                if os.getpid() in own:
                    found = {**found, os.getpid(): own[os.getpid()]}
            if solve_clock and not solve_clock.get('end_ns'):
                solve_samples += 1
                solve_peak_threads = max(solve_peak_threads, sum(v['threads'] for v in found.values()))
            if found:
                for process in found:
                    try: tasks = list((Path('/proc') / str(process) / 'task').iterdir())
                    except (FileNotFoundError, ProcessLookupError): continue
                    for task in tasks:
                        try:
                            fields = (task / 'stat').read_text().rsplit(')', 1)[1].split()
                            used = int(fields[11]) + int(fields[12])
                            row = thread_ticks.setdefault(task.name, {'first': used, 'last': used, 'main': int(task.name) == process})
                            row['last'] = max(row['last'], used)
                        except (FileNotFoundError, ProcessLookupError): pass
                peak = max([peak] + [v['hwm'] for v in found.values()])
                tree_peak = max(tree_peak, sum(v['rss'] for v in found.values()))
                peak_threads = max(peak_threads, sum(v['threads'] for v in found.values()))
                peak_processes = max(peak_processes, len(found))
                for value in found.values():
                    for mask in value['affinities']:
                        bucket = observed_masks if time.monotonic() - started > .1 else bootstrap_masks
                        bucket.add(tuple(mask))
                        # Very first sample may catch taskset before it applies its mask.
                        if time.monotonic() - started > .1 and not set(mask).issubset(affinity):
                            violations.append(mask)
            if max(peak, tree_peak) > memory_mb + 1: reason = 'memory_limit'
            elif violations: reason = 'cpu_affinity_violation'
            elif (solve_clock and not solve_clock.get('end_ns') and
                  time.monotonic() - solve_clock['start_monotonic'] > solve_limit_s):
                reason = 'solve_wall_timeout'
            elif handoff_error is not None: reason = 'dispatch_error'
            elif time.monotonic() > guard_end:
                reason = ('readiness_timeout' if deadline_handoff is not None and handoff is None
                          else 'wall_timeout')
            elif control is not None and control.stop_reason is not None:
                reason = control.stop_reason
            if (reason is None and deadline_handoff is not None and handoff is None
                    and family_verified and handoff_error is None):
                try:
                    bound = deadline_handoff()
                    if bound is not None:
                        begin, end = bound['global_start_monotonic_s'], bound['global_end_monotonic_s']
                        now = time.monotonic()
                        if (type(begin) not in (int, float) or type(end) not in (int, float)
                                or not math.isfinite(begin) or not math.isfinite(end)
                                or not started <= begin <= now or not begin < end):
                            raise ValueError('invalid one-shot dispatch deadline')
                        handoff = dict(bound)
                        guard_end = hard_end_monotonic_s = end
                except Exception as exc:
                    handoff_error = type(exc).__name__
                    reason = 'dispatch_error'
            if pending_stop_reason is not None and reason not in {'memory_limit', 'cpu_affinity_violation', 'cpu_quota_violation'}:
                reason = pending_stop_reason
            if control is not None:
                control.sample({'worker_pid': proc.pid, 'worker_birth': worker_birth,
                    'worker_alive': True, 'sampled_monotonic_s': time.monotonic(),
                    'elapsed_s': time.monotonic()-started,
                    'peak_rss_mb': max(peak, tree_peak),
                    'current_rss_mb': sum(v['rss'] for v in found.values()),
                    'processes': len(found), 'threads': sum(v['threads'] for v in found.values()),
                    'cpu_affinity_verified': not violations,
                    'family_verified': family_verified,
                    'guard_reason': reason,
                    'resource_valid': reason not in {'memory_limit', 'cpu_affinity_violation', 'cpu_quota_violation'}})
            if reason:
                if (control is not None and not family_verified
                        and reason not in {'memory_limit', 'cpu_affinity_violation', 'cpu_quota_violation'}
                        and hard_end_monotonic_s is not None
                        and time.monotonic() < float(hard_end_monotonic_s) - .5
                        and _same_running_process(proc.pid, worker_birth)):
                    # Bootstrap may still be publishing its first ready record.
                    # Continue the existing resource sampler before freezing it;
                    # the worker's original execution deadline is unchanged.
                    pending_stop_reason = reason
                    if on_poll is not None:
                        on_poll()
                    time.sleep(min(.03, max(0., float(hard_end_monotonic_s) - .5 - time.monotonic())))
                    continue
                # External engines may create their own sessions. Kill every
                # currently observed descendant, not just the worker group.
                if control is not None:
                    quiesced = _quiesce_for_termination(proc, known_descendants)
                reaper_exited = False
                if family_verified and not quiesced:
                    # Use a bounded part of the existing cleanup window, never
                    # extend the task deadline or infer exit from an empty scan.
                    until = time.monotonic() + .5
                    if hard_end_monotonic_s is not None:
                        until = min(until, float(hard_end_monotonic_s))
                    reaper_exited = _finish_verified_family(proc, known_descendants, until=until)
                for child, handle in reversed(list(known_descendants.items())):
                    kill_handle(child, handle)
                if not reaper_exited:
                    try: os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                break
            if on_poll is not None:
                on_poll()
            time.sleep(.03)
        code = proc.wait(timeout=10)
        if control is not None and not family_verified:
            family_verified = _family_ready(family_status_path, family_token,
                                            proc.pid, worker_birth)
        # New session callers may launch another recipe only after this barrier.
        # Track escaped process groups by PID plus birth, not by group alone.
        remaining = {}
        if control is not None:
            cleanup_end = time.monotonic()+1.
            while True:
                remaining = {pid: handle for pid, handle in known_descendants.items()
                    if _same_running_process(pid, handle[1])}
                if not remaining or time.monotonic() >= cleanup_end:
                    break
                for pid, handle in remaining.items():
                    kill_handle(pid, handle)
                time.sleep(.01)
        for child, handle in reversed(list(known_descendants.items())):
            try: kill_handle(child, handle)
            finally:
                if handle[0] is not None: os.close(handle[0])
        family_exit_time = time.monotonic()
        if use_quota:
            try:
                quota_last = quota_snapshot()
                if any(quota_last[key] != quota_start[key] for key in QUOTA_BINDING_FIELDS):
                    quota_violations.append({'reason': 'container_budget_changed'})
            except (OSError, ValueError, RuntimeError) as exc:
                quota_violations.append({'reason': 'cannot_verify_final_budget', 'error_type': type(exc).__name__})
            if quota_violations and reason != 'memory_limit':
                reason = 'cpu_quota_violation'
        if control is not None:
            # A dedicated subreaper must either have exited normally after
            # wait-all, or have been frozen before complete-family termination.
            # Observed PID cleanup alone cannot rule out double-fork escape.
            reaped = _family_ready(family_status_path, family_token,
                                   proc.pid, worker_birth, True)
            complete_family = family_verified and (reaped or quiesced)
            control.worker_exited({'worker_pid': proc.pid, 'worker_birth': worker_birth,
                **({'cpu_affinity_verified': False, 'resource_valid': False} if quota_violations else {}),
                'worker_alive': False, 'returncode': code, 'guard_reason': reason,
                'process_tree_exited': complete_family and not remaining,
                'family_verified': family_verified, 'termination_family_quiesced': quiesced,
                'family_all_children_reaped': reaped,
                'remaining_processes': sorted(remaining),
                'exit_monotonic_s': family_exit_time,
                'identity_scope': ('dedicated_linux_subreaper_family' if family_verified
                    else 'unproven_observed_descendants_only')})
        if solve_clock_path:
            try: solve_clock = json.loads(Path(solve_clock_path).read_text())
            except (FileNotFoundError, json.JSONDecodeError): pass
        stdout.seek(0); stderr.seek(0)
        result = {'returncode': code, 'guard_reason': reason, 'peak_rss_mb': max(peak, tree_peak),
                'elapsed_s': time.monotonic() - started, 'start_ns': start_ns, 'end_ns': time.time_ns(),
                'solve_clock': solve_clock,
                'stdout': stdout.read(), 'stderr': stderr.read(),
                'cpu_evidence': {'requested_affinity': affinity, 'observed_masks': sorted(observed_masks),
                                 'limit_policy': policy,
                                 **({'quota_check': BOUNDARY_CHECK, 'quota_start': quota_start,
                                     'quota_last': quota_last, 'quota_violations': quota_violations}
                                    if use_quota else {}),
                                 'bootstrap_masks_before_100ms': sorted(bootstrap_masks),
                                 'affinity_violations': violations[:10], 'samples': samples,
                                 'solve_peak_os_threads': solve_peak_threads, 'solve_samples': solve_samples,
                                 'peak_os_threads': peak_threads, 'peak_processes': peak_processes,
                                 'thread_cpu_seconds': {tid: {'cpu_s_lower_bound': (v['last']-v['first'])/ticks,
                                                            'is_main_thread': v['main']} for tid,v in thread_ticks.items()}}}
        if control is not None:
            result['session_control'] = control.snapshot()
        if hard_end_monotonic_s is not None:
            result['hard_end_monotonic_s'] = guard_end
        if include_guard_process:
            result['resource_scope'] = 'guard supervisor and dedicated process family'
        if deadline_handoff is not None:
            result.update(dispatch_clock=handoff, dispatch_error_type=handoff_error,
                          readiness_timeout_s=wall_limit_s)
        return result
