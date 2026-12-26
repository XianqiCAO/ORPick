"""Dedicated Linux subreaper for one guarded command.

The launcher stays alive until its command and every adopted descendant have
exited. A double fork or setsid therefore cannot disappear between guard polls.
This is used only by the opt-in session path, through the pinned interpreter.
"""
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def _enable_subreaper():
    if sys.platform != 'linux':
        raise RuntimeError('process-family containment requires Linux')
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), 'cannot enable child subreaper')
    enabled = ctypes.c_int()
    if libc.prctl(37, ctypes.byref(enabled), 0, 0, 0) != 0 or enabled.value != 1:
        raise RuntimeError('child subreaper could not be verified')
    # An inherited SIG_IGN would allow automatic reaping and invalidate a
    # wait-all proof. This dedicated launcher owns all of its children.
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)


def run(command, *, status_path, token):
    if not command or not token:
        raise ValueError('process family requires a command and binding token')
    _enable_subreaper()
    # Publish before the first fork; setup failure never launches an optimizer.
    path = Path(status_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (Path('/proc')/str(os.getpid())/'stat').read_text().rsplit(')', 1)[1].split()
    record = {'schema': 'linux-process-family-v1', 'token': token,
              'pid': os.getpid(), 'birth': fields[19],
              'subreaper_verified': True, 'ready_monotonic_s': time.monotonic()}
    def publish():
        temp = path.with_name(path.name+'.tmp-'+str(os.getpid()))
        with temp.open('x') as stream:
            json.dump(record, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    publish()
    primary = None
    launch_error = None
    try:
        primary = subprocess.Popen(command)
    except Exception as exc:
        # A failed Popen is not itself an exit proof. Reap even a child created
        # before the launch error, then publish an ordinary attributable failure.
        launch_error = type(exc).__name__
    primary_code = None
    while True:
        try:
            pid, status = os.wait()
        except InterruptedError:
            continue
        except ChildProcessError:
            break
        if primary is not None and pid == primary.pid:
            primary_code = os.waitstatus_to_exitcode(status)
            primary.returncode = primary_code
    if primary is None:
        primary_code = 127
    elif primary_code is None:
        raise RuntimeError('primary process did not produce an exit status')
    # An ordinary nonzero process exit is not by itself a wait-all proof: an
    # unexpected launcher exception could otherwise orphan a live descendant.
    record.update(all_children_reaped=True, primary_returncode=primary_code,
                  completed_monotonic_s=time.monotonic())
    if launch_error is not None:
        record.update(primary_launch_failed=True, primary_launch_error_type=launch_error)
    publish()
    return primary_code if primary_code >= 0 else 128-primary_code


def main():
    command = sys.argv[1:]
    if command[:1] == ['--']:
        command = command[1:]
    return run(command, status_path=os.environ['ORPICK_FAMILY_STATUS'],
               token=os.environ['ORPICK_FAMILY_TOKEN'])


if __name__ == '__main__':
    raise SystemExit(main())
