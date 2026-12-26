"""Process-lifetime local admission; waits consume the original budget.

Cross-host CFS gates still require the single-owner HTTP coordinator. Local
locks bound client lifetimes; releasing one does not prove remote cancellation.
"""
from contextlib import contextmanager
import fcntl
import json
import math
import os
import stat
from pathlib import Path
import tempfile
import time


ADMISSION_VERSION = 'local-flock-atomic-state-v3'
STATE_FILENAME = 'starts-v3.json'


class AdmissionTimeout(TimeoutError):
    pass


class AdmissionStateError(RuntimeError):
    category = 'local_admission_state_error'
    admission_version = ADMISSION_VERSION


class AdmissionCoordinationError(RuntimeError):
    category = 'local_admission_coordination_error'
    admission_version = ADMISSION_VERSION


def _try_lease(path):
    """Keep a stable inode; the kernel releases ownership on process death."""
    fd = None
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise AdmissionCoordinationError('Admission lock is not a regular file')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        held, current = os.fstat(fd), path.stat(follow_symlinks=False)
        if (held.st_dev, held.st_ino) != (current.st_dev, current.st_ino):
            raise AdmissionCoordinationError('Admission lock inode changed')
        lease = fd
        fd = None
        return lease
    except OSError:
        raise AdmissionCoordinationError('Cannot acquire local admission lock') from None
    finally:
        if fd is not None:
            os.close(fd)


def _release(lease):
    # Never unlink: another waiter must open the same inode while we hold it.
    try:
        os.close(lease)
    except OSError:
        raise AdmissionCoordinationError('Cannot release local admission lock') from None


def _check_gate_version(root):
    # No deletion, stale-PID guesses, or migration of a possibly active gate.
    if ((root / 'starts.lock').exists() or (root / 'starts-v2.json').exists()
            or any(root.glob('*.lease'))):
        raise AdmissionStateError('Legacy admission state requires a new gate directory')


def _wait(deadline):
    if time.monotonic() >= deadline:
        raise AdmissionTimeout('Global budget exhausted waiting for model admission')
    time.sleep(min(.05, max(0., deadline - time.monotonic())))


def _last_start(root):
    try:
        _check_gate_version(root)
        try:
            raw = (root / STATE_FILENAME).read_bytes()
        except FileNotFoundError:
            return 0.
        value = json.loads(raw)
    except (ValueError, UnicodeError):
        raise AdmissionStateError('Admission state is not one complete JSON document') from None
    except OSError:
        raise AdmissionCoordinationError('Cannot read admission state') from None
    if (not isinstance(value, dict) or set(value) != {'last_start_wall_s'}
            or type(value['last_start_wall_s']) not in (int, float)
            or not math.isfinite(value['last_start_wall_s'])
            or value['last_start_wall_s'] < 0):
        raise AdmissionStateError('Admission state has invalid scheduling fields')
    return value['last_start_wall_s']


def _save_start(root, started):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=root, prefix='.starts-v3-',
                                         delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({'last_start_wall_s': started}, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        # The mutex inode remains stable; only the separate data is replaced.
        os.replace(temporary, root / STATE_FILENAME)
        temporary = None
    except OSError:
        raise AdmissionCoordinationError('Cannot publish admission state') from None
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


@contextmanager
def admit(directory, *, deadline, max_inflight=2, min_interval_s=1., coordinator_url=None,
          token_file=None, owner_id=None, rate_group=None, instance_id=None):
    if coordinator_url:
        from .coordinator import remote_admit
        with remote_admit(directory, deadline=deadline, max_inflight=max_inflight,
                min_interval_s=min_interval_s, url=coordinator_url, token_file=token_file,
                owner_id=owner_id, rate_group=rate_group, instance_id=instance_id) as receipt:
            yield receipt
        return
    if (type(max_inflight) is not int or max_inflight < 1
            or not math.isfinite(min_interval_s) or min_interval_s < 0
            or not math.isfinite(deadline)):
        raise AdmissionCoordinationError('Invalid model admission policy')
    root=Path(directory)
    try:
        root.mkdir(parents=True,exist_ok=True)
    except OSError:
        raise AdmissionCoordinationError('Cannot open shared admission directory') from None
    _check_gate_version(root)
    start=time.monotonic();slot=None
    try:
        while slot is None:
            if time.monotonic()>=deadline:raise AdmissionTimeout('Global budget exhausted waiting for model admission')
            for i in range(max_inflight):
                slot=_try_lease(root/('slot-'+str(i)+'.flock'))
                if slot is not None:break
            if slot is None:_wait(deadline)
        while True:
            if time.monotonic()>=deadline:raise AdmissionTimeout('Global budget exhausted pacing model starts')
            pacing=_try_lease(root/'pacing.flock')
            if pacing is None:
                _wait(deadline)
                continue
            try:
                last=_last_start(root)
                delay=max(0.,last+min_interval_s-time.time())
                if delay<=0:
                    _save_start(root,time.time())
            finally:
                _release(pacing)
            if delay<=0:break
            _wait(deadline)
        if time.monotonic()>=deadline:raise AdmissionTimeout('Global budget exhausted before model dispatch')
        yield {'admission_wait_s':time.monotonic()-start,'max_inflight':max_inflight,
               'min_start_interval_s':min_interval_s,'admission_version':ADMISSION_VERSION}
    finally:
        if slot is not None:
            _release(slot)


def retry_delay(metadata):
    """Only confirmed pre-admission throttling; never retry ambiguous timeouts."""
    if metadata.get('http_status')!=429:return None
    codes={str(x.get('code','')) for x in metadata.get('error_chain',[])}
    if '2008' not in codes:return None
    try:return max(1.,float(metadata.get('response_headers',{}).get('retry-after',1.)))
    except (ValueError,TypeError):return 1.
