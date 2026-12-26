"""Opt-in, bounded runtime observations; never a solution acceptance verdict.

Callbacks update scalar observations.  Complete assignments remain in the
separately verified checkpoint channel.  A session may poll this local file at
its own cadence without asking the solver to stop or to produce a new result.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import threading
import time
import weakref
from contextlib import contextmanager
import re


_channel = None
_external_samples = {}


def _flush_pending(reference, stop, wake):
    """Deliver cached samples only; never query a solver or refresh source time."""
    while not stop.is_set():
        channel=reference()
        if channel is None:return
        delay=1.
        try:
            with channel.lock:
                if channel._closed:return
                if channel._dirty:
                    due=max(channel.last_publication+channel.interval,channel._retry_after)
                    delay=max(.001,min(1.,due-channel.clock()))
        except Exception:
            pass
        finally:
            # The daemon must not keep a replaced/discarded channel alive.
            channel=None
        wake.wait(delay);wake.clear()
        if stop.is_set():return
        channel=reference()
        if channel is None:return
        try:channel.flush_if_due()
        except Exception:pass
        finally:channel=None


def _small(value, depth=0):
    if value is None or type(value) in (bool, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value[:512]
    if depth >= 2:
        return str(type(value).__name__)
    if isinstance(value, dict):
        return {str(k)[:80]: _small(v, depth + 1) for k, v in list(value.items())[:32]}
    if isinstance(value, (list, tuple)):
        return [_small(v, depth + 1) for v in value[:16]]
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError, OverflowError):
        return str(value)[:160]


class ObservationChannel:
    def __init__(self, request, folder, binding, settings, *, clock=time.monotonic):
        self.clock = clock
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.interval = float(settings.get('sampling_interval_s', settings.get('observation_interval_s', 1.)))
        if not math.isfinite(self.interval) or not .01 <= self.interval <= 60.:
            raise ValueError('Observation interval must be between .01 and 60 seconds')
        self.lock = threading.RLock()
        self.last_publication = -math.inf
        self._dirty=True
        self._closed=False
        self._retry_after=-math.inf
        self._flush_stop=threading.Event()
        self._flush_wake=threading.Event()
        self._flush_thread=None
        now = clock()
        self.record = {'schema_version': 'orpick-observation-v1',
            'tool_id': request.get('tool_id'), 'pool_id': request.get('pool_id'),
            'session_id': settings.get('session_id'), 'stage_id': settings.get('stage_id'),
            'worker_pid': os.getpid(), 'binding': dict(binding or {}),
            'started_monotonic_s': now, 'phase': 'worker_ready',
            'phase_observed_monotonic_s': now, 'metrics': {}, 'verified': None,
            'publication_seq': 0, 'monitoring_errors': 0,
            'telemetry_cost': {'update_calls': 0, 'publication_wall_s': 0., 'publication_bytes': 0}}

    def update(self, phase=None, *, force=False, source=None, verified=None, **metrics):
        with self.lock:
            if self._closed:return False
            now = self.clock()
            self.record['telemetry_cost']['update_calls'] += 1
            changed=False
            if phase is not None:
                self.record['phase'] = str(phase)[:80]
                self.record['phase_observed_monotonic_s'] = now
                changed=True
            for key, value in metrics.items():
                # Prevent native vectors or solver objects from entering the
                # lightweight status channel accidentally.
                if key in {'assignments', 'solution', 'values', 'mip_solution'}:
                    continue
                self.record['metrics'][str(key)[:80]] = {'value': _small(value),
                    'source': str(source or 'recipe_adapter')[:160], 'observed_monotonic_s': now}
                changed=True
            if verified is not None:
                self.record['verified'] = {**_small(verified), 'observed_monotonic_s': now}
                changed=True
            if changed:
                if not self._dirty:self._flush_wake.set()
                self._dirty=True
            if not force and (not self._dirty or now - self.last_publication < self.interval
                              or now < self._retry_after):
                return False
            return self._publish_locked(now,'update')

    def _publish_locked(self, now, reason):
        started=self.clock()
        self.record['publication_seq'] += 1
        self.record['published_monotonic_s']=now
        self.record['elapsed_s']=now-self.record['started_monotonic_s']
        self.record['publication_reason']=reason
        try:
            blob=json.dumps(self.record,allow_nan=False,separators=(',',':')).encode()
            if len(blob)>32768:raise ValueError('Observation exceeds 32KiB bound')
            target=self.folder/'OBSERVATION.json'
            temporary=self.folder/('.OBSERVATION.'+str(os.getpid())+'-'+str(threading.get_ident()))
            with temporary.open('wb') as stream:stream.write(blob)
            os.replace(temporary,target)
            self.last_publication=now
            self._retry_after=-math.inf
            self._dirty=False
            self.record['telemetry_cost']['publication_bytes'] += len(blob)
            self.record['telemetry_cost']['publication_wall_s'] += self.clock()-started
            return True
        except Exception:
            # Keep the cached sample for a bounded-rate retry. No failed
            # publication is allowed to advance its source observation time.
            self._dirty=True
            self._retry_after=now+self.interval
            self.record['monitoring_errors'] += 1
            return False

    def flush_if_due(self):
        with self.lock:
            if self._closed or not self._dirty:return False
            now=self.clock()
            if now-self.last_publication < self.interval or now < self._retry_after:return False
            return self._publish_locked(now,'dirty_flush')

    def start_flushing(self):
        with self.lock:
            if self._closed or self._flush_thread is not None:return
            stop,wake=self._flush_stop,self._flush_wake
            def discarded(_):stop.set();wake.set()
            reference=weakref.ref(self,discarded)
            thread=threading.Thread(target=_flush_pending,args=(reference,stop,wake),
                name='orpick-observation-flush',daemon=True)
            self._flush_thread=thread
            try:thread.start()
            except Exception:
                self._flush_thread=None
                self.record['monitoring_errors'] += 1

    def stop_flushing(self, *, status=None, terminal=False):
        with self.lock:
            if terminal and not self._closed:
                self.update('finished',force=True,source='worker',terminal_status=status)
            self._closed=True
            self._flush_stop.set();self._flush_wake.set()
            thread=self._flush_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=.25)


def configure(request, folder, binding=None, *, start_background=True):
    """Enable only for a new explicit session/observation request."""
    global _channel
    previous=_channel
    if previous is not None:previous.stop_flushing()
    observation = request.get('observation')
    session = request.get('session')
    settings = {}
    for value in (session, observation):
        if isinstance(value, dict):
            settings.update(value)
    active = bool(session is not None or observation is not None) and settings.get('enabled', True)
    _channel = ObservationChannel(request, folder, binding, settings) if active else None
    if _channel is not None:
        _channel.update(force=True, source='worker')
        if start_background:_channel.start_flushing()
    return _channel


def enabled():
    return _channel is not None


def sampling_interval_s():
    return _channel.interval if _channel is not None else 1.


def update(phase=None, *, force=False, source=None, **metrics):
    if _channel is None:
        return False
    return _channel.update(phase, force=force, source=source, **metrics)


def mark_verified(objective, artifact_ref=None, **fields):
    if _channel is None:
        return False
    return _channel.update(force=True, source='original_problem_verifier',
        verified={'objective': objective, 'artifact_ref': artifact_ref, **fields})


def close(status=None):
    if _channel is not None:
        _channel.stop_flushing(status=status,terminal=True)


@contextmanager
def native_output_capture(engine):
    """Expose native C stdout to the parent without a solver-thread callback."""
    if _channel is None:
        yield
        return
    path = _channel.folder / ('NATIVE_' + engine + '.stdout.log')
    update(source=engine, force=True, native_progress_log=path.name,
        numeric_evidence='displayed_report_only', live_solution_export='terminal_only')
    original = descriptor = None
    try:
        original = os.dup(1)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.dup2(descriptor, 1)
    except OSError as exc:
        if original is not None:
            os.close(original)
        if descriptor is not None:
            os.close(descriptor)
        update(source=engine, native_log_error=type(exc).__name__)
        yield
        return
    try:
        yield
    finally:
        # Native libraries may buffer stdout. fflush does not invoke any
        # optimizer and makes final log bytes available before restoration.
        try:
            import ctypes
            ctypes.CDLL(None).fflush(None)
        except Exception:
            pass
        os.dup2(original, 1)
        os.close(original)
        os.close(descriptor)


def read_external_progress(folder):
    """Parent-side CBC log observation; never proof or a solution artifact."""
    path = Path(folder) / 'NATIVE_CBC.stdout.log'
    if not path.is_file():
        return None
    stat=path.stat()
    cache_key=str(path.resolve())
    cached=_external_samples.get(cache_key)
    if cached is not None and cached['native_log_mtime_ns']==stat.st_mtime_ns:
        return cached
    with path.open('rb') as stream:
        stream.seek(max(0, stat.st_size - 131072))
        text = stream.read(131072).decode(errors='replace')
    values = {'model_scope': 'native_model', 'objective_units': 'native_model',
        'numeric_evidence': 'displayed_report_only', 'live_solution_export': 'terminal_only'}
    number = r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'
    for line in text.splitlines():
        match = re.search(r'After\s+(\d+)\s+nodes.*?,\s*' + number + r'\s+best solution,\s*best possible\s+' + number, line, re.I)
        if match:
            values.update(nodes=int(match.group(1)), reported_objective=float(match.group(2)),
                reported_bound=float(match.group(3)))
        match = re.search(r'Integer solution of\s+' + number + r'.*?\((?:[^)]*?)(\d+)\s+nodes', line, re.I)
        if match:
            values.update(reported_objective=float(match.group(1)), nodes=int(match.group(2)))
        match = re.search(r'(?:best objective|best solution)\s+' + number, line, re.I)
        if match:
            values['reported_objective'] = float(match.group(1))
    for key in ('reported_objective', 'reported_bound'):
        if key in values and (not math.isfinite(values[key]) or abs(values[key]) >= 1e19):
            values[key] = None
    result={'source': 'CBC_native_display', 'observed_monotonic_s': time.monotonic(),
        'native_log_mtime_ns': stat.st_mtime_ns, 'metrics': values}
    if len(_external_samples)>=256:
        _external_samples.pop(next(iter(_external_samples)))
    _external_samples[cache_key]=result
    return result

