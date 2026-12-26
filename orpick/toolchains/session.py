"""Nonblocking handles for one guarded recipe; legacy execution stays synchronous.

The monitor runs independently of model inference. This module does not pause or
resume solvers, select recipes, or relax the existing resource guard.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import threading
import time
import uuid

from . import guarded
from .artifacts import sha
from .method_ids import normalize_recipe_request


def _age(now, observed):
    """An unavailable/future timestamp is not a zero-age observation."""
    if (type(observed) not in (int, float) or not math.isfinite(observed)
            or observed > now):
        return None
    return now - observed


def observation_freshness(observation, state, received_at, *, now):
    """Distinguish a current process sample from cached native event values.

    This is receiver metadata, never a new solver measurement. In particular,
    polling an unchanged report does not refresh any source observation time.
    """
    if not isinstance(observation, dict):
        return None
    metrics = observation.get('metrics')
    metrics = metrics if isinstance(metrics, dict) else {}
    metric_ages = {key: _age(now, value.get('observed_monotonic_s'))
        for key, value in metrics.items()
        if isinstance(value, dict)}
    source_times = [value.get('observed_monotonic_s')
        for value in metrics.values() if isinstance(value, dict)]
    source_times = [at for at in source_times if _age(now, at) is not None]
    latest = max(source_times) if source_times else None
    published = observation.get('published_monotonic_s')
    verified = observation.get('verified')
    external = observation.get('external_native')
    return {'schema': 'orpick-observation-freshness-v1',
        'parent_sampled_monotonic_s': now,
        'worker_alive': state.get('worker_alive') is True,
        'process_tree_exited': state.get('process_tree_exited') is True,
        'process_sample_age_s': _age(now, state.get('sampled_monotonic_s')),
        'report_first_received_monotonic_s': received_at,
        'report_capture_age_s': _age(now, received_at),
        'native_report_age_s': _age(now, published),
        'publication_to_first_capture_s': _age(received_at, published)
            if _age(now, received_at) is not None else None,
        'latest_metric_sample_to_publication_s': _age(published, latest)
            if _age(now, published) is not None else None,
        'no_new_reported_metric_sample_for_s': _age(now, latest),
        'reported_metric_ages_s': metric_ages,
        'phase_observation_age_s': _age(now, observation.get('phase_observed_monotonic_s')),
        'verified_marker_age_s': _age(now, verified.get('observed_monotonic_s'))
            if isinstance(verified, dict) else None,
        'external_native_display_age_s': _age(now, external.get('observed_monotonic_s'))
            if isinstance(external, dict) else None,
        'native_report_terminal': observation.get('phase') == 'finished',
        'source_timestamps_preserved': True,
        'new_native_measurement': False}


class RunControl:
    """Small in-process control channel read by the independent guard loop."""
    STOP_REASONS = frozenset({'policy_switch', 'policy_deliver', 'session_cancelled', 'session_error'})

    def __init__(self):
        self._lock = threading.Lock()
        self._reason = None
        self._state = {'worker_alive': False, 'process_tree_exited': False}
        self.started = threading.Event()
        self.exited = threading.Event()

    @property
    def stop_reason(self):
        with self._lock:
            return self._reason

    def request_stop(self, reason):
        if reason not in self.STOP_REASONS:
            raise ValueError('unknown session stop reason')
        with self._lock:
            if self._reason is None and not self.exited.is_set():
                self._reason = reason
                self._state['stop_requested_monotonic_s'] = time.monotonic()
            return self._reason

    def spool_started(self, folder, binding):
        with self._lock:
            self._state.update(local_spool=str(folder), binding=dict(binding))

    def worker_started(self, pid, birth, started):
        with self._lock:
            self._state.update(worker_pid=pid, worker_birth=birth,
                started_monotonic_s=started, worker_alive=True)
        self.started.set()

    def sample(self, value):
        with self._lock:
            self._state.update(value)

    def worker_exited(self, value):
        with self._lock:
            self._state.update(value)
        self.exited.set()

    def snapshot(self):
        with self._lock:
            return deepcopy({**self._state, 'stop_requested': self._reason})


class RunHandle:
    """Run exactly one recipe in the background and preserve its collected files.

    ``stop`` waits for a process-exit barrier, not for shared-storage publication.
    ``finish`` separately waits for publication and propagates any collection
    failure. A caller must require a true stop result before launching a successor.
    """
    def __init__(self, request, *, python_entry, destination, affinity=None, binding=None):
        self.request = normalize_recipe_request(request)
        self._submitted_request = deepcopy(request) if request.get('tool_id')!=self.request.get('tool_id') else None
        self.python_entry = str(python_entry)
        self.destination = Path(destination)
        self.affinity = None if affinity is None else list(affinity)
        self.binding = dict(binding or {})
        self.control = RunControl()
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._thread = None
        self._publication = None
        self._error = None
        self._observation = None
        self._observation_identity = None
        self._observation_first_received = None
        self._freshness_enabled = any(self.request.get(name) is not None
                                      for name in ('session', 'observation'))
        self._checkpoint = None
        self._bound = None
        self._capture_errors = []
        self._last_capture = -float('inf')

    def start(self):
        with self._lock:
            if self._thread is not None:
                raise RuntimeError('recipe handle has already been started')
            self._thread = threading.Thread(target=self._run,
                name='recipe-'+str(self.request.get('tool_id', 'unknown')), daemon=True)
            self._thread.start()
        return self

    def _run(self):
        try:
            request=self.request if self._submitted_request is None else self._submitted_request
            if self._submitted_request is not None and normalize_recipe_request(request)!=self.request:
                raise ValueError('Recipe handle request changed after method ID normalization')
            publication = guarded.execute_guarded(request,
                python_entry=self.python_entry, destination=self.destination,
                affinity=self.affinity, binding=self.binding, on_checkpoint=self._capture,
                control=self.control, retain_spool=True)
            with self._lock:
                self._publication = publication
        except BaseException as exc:
            # Do not retry a launch whose native outcome may be uncertain.
            with self._lock:
                self._error = exc
        finally:
            self._done.set()

    @staticmethod
    def _small_json(path):
        with Path(path).open('rb') as stream:
            blob = stream.read(256*1024+1)
        if len(blob) > 256*1024:
            raise ValueError('observation metadata exceeds 256KiB')
        def reject_constant(value):
            raise ValueError('non-finite JSON number: '+value)
        value = json.loads(blob, parse_constant=reject_constant)
        if not isinstance(value, dict):
            raise ValueError('observation metadata must be an object')
        return value

    def _capture(self, folder, binding):
        now = time.monotonic()
        if now-self._last_capture < .1 and not self.control.exited.is_set():
            return
        self._last_capture = now
        folder = Path(folder)
        updates = {}
        for name, field in [('OBSERVATION.json', '_observation'),
                            ('LATEST_CHECKPOINT.json', '_checkpoint'),
                            ('LATEST_BOUND.json', '_bound')]:
            try:
                value = self._small_json(folder/name)
                if field in {'_checkpoint', '_bound'}:
                    if any(value.get(k) != v for k, v in binding.items()):
                        raise ValueError('artifact call/plan binding differs')
                if field == '_checkpoint':
                    relative = Path(value['folder'])
                    if relative.is_absolute() or '..' in relative.parts:
                        raise ValueError('unsafe checkpoint path')
                    value = {**value, 'artifact_root': str(folder),
                        'checkpoint_folder': str(folder/relative)}
                updates[field] = value
                if field == '_observation':
                    # Save first receipt of this publication, not the latest
                    # poll of unchanged bytes. Repeated reads are not lag.
                    identity = (value.get('worker_pid'), value.get('publication_seq'),
                                value.get('published_monotonic_s'))
                    updates['_observation_receipt'] = (identity, time.monotonic())
            except FileNotFoundError:
                pass
            except Exception as exc:
                with self._lock:
                    self._capture_errors = [*self._capture_errors[-9:],
                        {'file': name, 'error_type': type(exc).__name__,
                         'message': str(exc)[:200]}]
        # Some native bindings hold the worker GIL. Read their display-only
        # progress from this parent thread; never promote it to verified bounds.
        try:
            from .telemetry import read_external_progress
            native = read_external_progress(folder)
            if native is not None:
                with self._lock:
                    previous = deepcopy(self._observation)
                observation = updates.get('_observation', previous) or {}
                updates['_observation'] = {**observation, 'external_native': native}
        except Exception as exc:
            with self._lock:
                self._capture_errors = [*self._capture_errors[-9:],
                    {'file': 'external_native', 'error_type': type(exc).__name__,
                     'message': str(exc)[:200]}]
        with self._lock:
            receipt = updates.pop('_observation_receipt', None)
            if receipt is not None and receipt[0] != self._observation_identity:
                self._observation_identity, self._observation_first_received = receipt
            for field, value in updates.items():
                setattr(self, field, value)

    @property
    def done(self):
        return self._done.is_set()

    @property
    def process_tree_exited(self):
        return self.control.snapshot().get('process_tree_exited') is True

    def snapshot(self):
        state = self.control.snapshot()
        with self._lock:
            observation = deepcopy(self._observation)
            received_at = self._observation_first_received
            if observation is not None and self._freshness_enabled:
                observation['freshness'] = observation_freshness(
                    observation, state, received_at, now=time.monotonic())
            return {**state, 'recipe_id': self.request.get('tool_id'),
                'destination': str(self.destination), 'done': self.done,
                'observation': observation,
                'checkpoint': deepcopy(self._checkpoint),
                'bound': deepcopy(self._bound),
                'capture_errors': deepcopy(self._capture_errors),
                'error': None if self._error is None else {
                    'type': type(self._error).__name__, 'message': str(self._error)[:500]}}

    poll = snapshot

    def stop(self, reason='policy_switch', *, timeout=None):
        if self._thread is None:
            raise RuntimeError('recipe handle has not been started')
        self.control.request_stop(reason)
        end = None if timeout is None else time.monotonic()+max(0., timeout)
        while not self.control.exited.is_set():
            if self.done:
                return False
            left = None if end is None else end-time.monotonic()
            if left is not None and left <= 0:
                return False
            self.control.exited.wait(.02 if left is None else min(.02, left))
        return self.process_tree_exited

    def finish(self, timeout=None):
        if self._thread is None:
            raise RuntimeError('recipe handle has not been started')
        if not self._done.wait(timeout):
            raise TimeoutError('recipe publication is still running')
        with self._lock:
            if self._error is not None:
                raise RuntimeError('guarded recipe failed: '+str(self._error)) from self._error
            return deepcopy(self._publication)

    def pin_checkpoint(self, destination):
        """Copy a bound checkpoint before rotation or deliberate worker stop.

        This checks storage identity; task/model/source validation remains the
        task controller's responsibility. A rotated-away source returns None.
        """
        with self._lock:
            pointer = deepcopy(self._checkpoint)
        if pointer is None:
            return None
        source = Path(pointer['checkpoint_folder'])
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        target = destination/pointer['result_sha256']
        temp = destination/(target.name+'.tmp-'+uuid.uuid4().hex)
        try:
            if not target.exists():
                shutil.copytree(source, temp)
            checked = target if target.exists() else temp
            if sha(checked/'RESULT.json') != pointer['result_sha256']:
                raise ValueError('pinned checkpoint result digest differs')
            record = json.loads((checked/'RESULT.json').read_bytes())
            if any(record.get(k) != v for k, v in self.binding.items()):
                raise ValueError('pinned checkpoint call/plan binding differs')
            witness_hash = record.get('values_sha256')
            if not witness_hash or sha(checked/'VALUES.json.gz') != witness_hash:
                raise ValueError('pinned checkpoint witness digest differs')
            if not target.exists():
                temp.rename(target)
            return {**pointer, 'checkpoint_folder': str(target),
                'values_path': str(target/'VALUES.json.gz'), 'values_sha256': witness_hash,
                'pinned_monotonic_s': time.monotonic()}
        except FileNotFoundError:
            return None
        finally:
            if temp.exists():
                shutil.rmtree(temp)
