"""Single-owner request admission; CFS holds evidence, never distributed locks."""
from contextlib import contextmanager
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlsplit
import uuid

VERSION = 'coordinator-owner-v5'


class Coordinator:
    def __init__(self, *, require_owner=False):
        self.changed = threading.Condition()
        self.gates = {}
        self.rate_groups = {}
        self.closed_owners = {}
        self.retired_leases = {}
        self.require_owner = require_owner

    def acquire(self, gate, maximum, interval, wait_s, owner=None, rate_group=None):
        if (not isinstance(gate, str) or not 0 < len(gate) <= 4096
                or type(maximum) is not int or not 1 <= maximum <= 128
                or type(interval) not in (int, float) or not 0 <= interval <= 60
                or type(wait_s) not in (int, float) or not 0 < wait_s <= 1200):
            raise ValueError('Invalid coordinator policy')
        if ((self.require_owner or owner is not None)
                and (not isinstance(owner, str) or not 0 < len(owner) <= 256)):
            raise ValueError('An explicit episode owner is required')
        if rate_group is not None and (not isinstance(rate_group, str) or not 0 < len(rate_group) <= 256):
            raise ValueError('Invalid shared request-rate group')
        deadline = time.monotonic() + wait_s
        ticket = uuid.uuid4().hex
        with self.changed:
            state = self.gates.get(gate)
            if state and (state['maximum'], state['interval'], state['rate_group']) != (maximum, interval, rate_group):
                raise ValueError('Coordinator gate policy differs')
            pacing = self.rate_groups.setdefault((rate_group is not None, rate_group or gate),
                {'interval': interval, 'last': float('-inf'), 'resume': float('-inf')})
            if pacing['interval'] != interval:
                raise ValueError('Coordinator shared request-rate policy differs')
            state = self.gates.setdefault(gate, {'maximum': maximum, 'interval': interval,
                'rate_group': rate_group, 'active': {}, 'queue': [], 'sequence': 0,
                'peak': 0, 'wait_timeouts': 0, 'responses': 0, 'errors': 0,
                'client_timeouts': 0, 'throttles': 0})
            state['queue'].append(ticket)
            try:
                while True:
                    if (gate, owner) in self.closed_owners:
                        raise ValueError('Episode owner is permanently closed')
                    now = time.monotonic()
                    if now >= deadline:
                        state['wait_timeouts'] += 1
                        raise TimeoutError('Coordinator admission deadline exhausted')
                    if (state['queue'][0] == ticket and len(state['active']) < maximum
                            and now >= max(pacing['last'] + interval, pacing['resume'])):
                        pacing['last'] = now
                        state['sequence'] += 1
                        state['active'][ticket] = owner
                        state['peak'] = max(state['peak'], len(state['active']))
                        stamp = {'sequence': state['sequence'], 'wall_s': time.time()}
                        return {'lease_id': ticket, 'admission_version': VERSION,
                            'owner_id': owner,
                            'coordinator_admitted_wall_s': stamp['wall_s'],
                            'coordinator_active_count': len(state['active']),
                            'state_sha256': hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest(),
                            'max_inflight': maximum, 'min_start_interval_s': interval}
                    self.changed.wait(min(.05, deadline - now))
            finally:
                state['queue'].remove(ticket)
                self.changed.notify_all()

    def release(self, gate, lease, owner=None, outcome=None, retry_after_s=0.):
        if (outcome not in (None, 'response', 'error', 'timeout', 'throttle')
                or type(retry_after_s) not in (int, float) or not 0 <= retry_after_s <= 86400):
            raise ValueError('Invalid request outcome')
        with self.changed:
            state = self.gates.get(gate)
            if state is None or lease not in state['active']:
                if (gate, lease) in self.retired_leases and self.retired_leases[gate, lease] == owner:
                    return {'released': True, 'already_closed': True,
                        'coordinator_released_wall_s': time.time(),
                        'coordinator_active_count': len(state['active']) if state else 0}
                raise ValueError('Unknown coordinator lease; no state was reset')
            if state['active'][lease] != owner:
                raise ValueError('Coordinator lease belongs to another episode')
            del state['active'][lease]
            if outcome == 'response':
                state['responses'] += 1
            elif outcome is not None:
                state['errors'] += 1
                if outcome == 'timeout':
                    state['client_timeouts'] += 1
                if outcome == 'throttle':
                    state['throttles'] += 1
                    group = state['rate_group']
                    pacing = self.rate_groups[group is not None, group or gate]
                    pacing['resume'] = max(pacing['resume'], time.monotonic() + max(1., retry_after_s))
            self.changed.notify_all()
            return {'released': True, 'coordinator_released_wall_s': time.time(),
                    'coordinator_active_count': len(state['active'])}

    def close_owner(self, gate, owner, *, process_tree_exited, proof_sha256):
        if (not isinstance(owner, str) or not 0 < len(owner) <= 256
                or process_tree_exited is not True
                or not isinstance(proof_sha256, str)
                or re.fullmatch('[0-9a-f]{64}', proof_sha256) is None):
            raise ValueError('Confirmed whole-task process exit proof is required')
        with self.changed:
            key = (gate, owner)
            if key in self.closed_owners:
                result = self.closed_owners[key]
                if result['proof_sha256'] != proof_sha256:
                    raise ValueError('Closed owner exit proof differs')
                return {**result, 'already_closed': True}
            state = self.gates.get(gate)
            leases = [lease for lease, held_owner in state['active'].items()
                if held_owner == owner] if state else []
            result = {'owner_id': owner, 'owner_closed': True, 'leases_released': len(leases),
                'process_tree_exited': True, 'proof_sha256': proof_sha256,
                'local_client_inflight_closed': True, 'remote_cancellation_confirmed': False,
                'coordinator_closed_wall_s': time.time()}
            self.closed_owners[key] = result
            for lease in leases:
                del state['active'][lease]
                self.retired_leases[gate, lease] = owner
            self.changed.notify_all()
            return result


def _rpc(url, token_file, endpoint, payload, timeout):
    from .admission import AdmissionCoordinationError, AdmissionTimeout
    parsed = urlsplit(url)
    if parsed.scheme != 'http' or not parsed.hostname or parsed.path not in ('', '/') or parsed.query or parsed.fragment:
        raise AdmissionCoordinationError('Invalid internal admission coordinator URL')
    connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=max(.001, timeout))
    try:
        token = Path(token_file).read_text().strip()
        if not token:
            raise ValueError('Missing private coordinator credential')
        body = json.dumps(payload, allow_nan=False).encode()
        connection.request('POST', endpoint, body, {'Authorization': 'Bearer ' + token,
            'Content-Type': 'application/json'})
        response = connection.getresponse()
        data = json.loads(response.read(65536))
        if response.status == 408:
            raise AdmissionTimeout('Global budget exhausted waiting for coordinator admission')
        if response.status != 200 or not isinstance(data, dict):
            raise ValueError('Coordinator rejected scheduling request')
        return data
    except AdmissionTimeout:
        raise
    except Exception:
        failure = AdmissionCoordinationError('Admission coordinator request failed; no automatic retry')
        failure.admission_version = VERSION
        raise failure from None
    finally:
        connection.close()


@contextmanager
def remote_admit(directory, *, deadline, max_inflight, min_interval_s, url, token_file, owner_id=None, rate_group=None, instance_id=None):
    from .admission import AdmissionTimeout
    start = time.monotonic()
    remaining = deadline - start
    if remaining <= 0:
        raise AdmissionTimeout('Global budget exhausted before coordinator admission')
    # Let the coordinator return an explicit no-dispatch timeout before the
    # client socket gives up. An ambiguous RPC still fails closed.
    if rate_group is not None and remaining <= .1:
        raise AdmissionTimeout('Insufficient budget for coordinator admission')
    payload = {'gate': str(directory), 'maximum': max_inflight,
        'interval': min_interval_s, 'wait_s': remaining - .1 if rate_group is not None else remaining}
    if owner_id is not None:
        payload['owner'] = owner_id
    if rate_group is not None:
        payload['rate_group'] = rate_group
    if instance_id is not None:
        payload['instance_id'] = instance_id
    receipt = _rpc(url, token_file, '/acquire', payload, remaining)
    outcome, retry_after = None, 0.
    try:
        if time.monotonic() >= deadline:
            raise AdmissionTimeout('Global budget exhausted before model dispatch')
        receipt['admission_wait_s'] = time.monotonic() - start
        try:
            yield receipt
        except Exception as exc:
            if rate_group is not None and receipt.get('http_started'):
                if getattr(exc, 'status_code', None) == 429:
                    outcome = 'throttle'
                    headers = getattr(getattr(exc, 'response', None), 'headers', {})
                    try:
                        retry_after = min(86400., max(0., float(headers.get('retry-after', 0))))
                    except (TypeError, ValueError):
                        pass
                else:
                    outcome = 'timeout' if type(exc).__name__ == 'APITimeoutError' else 'error'
            raise
        else:
            if rate_group is not None and receipt.get('http_started'):
                outcome = 'response'
    finally:
        # No lease reclamation or ambiguous inference retry. Failure is explicit.
        release = {'gate': str(directory), 'lease': receipt['lease_id']}
        if owner_id is not None:
            release['owner'] = owner_id
        if outcome is not None:
            release.update(outcome=outcome, retry_after_s=retry_after)
        if instance_id is not None:
            release['instance_id'] = instance_id
        released = _rpc(url, token_file, '/release', release,
                        1. if rate_group is not None else max(.01, min(1., deadline - time.monotonic())))
        receipt['coordinator_released_wall_s'] = released['coordinator_released_wall_s']


def close_episode(url, control_token_file, gate, owner_id, *, process_tree_exited,
                  proof_sha256, timeout=5., instance_id=None):
    # The frozen outer harness verifies the original guard locally before this
    # authenticated control request. The broker never guesses that a task died.
    if process_tree_exited is not True:
        from .admission import AdmissionCoordinationError
        raise AdmissionCoordinationError('Cannot close an owner without confirmed process exit')
    payload = {'gate': str(gate), 'owner': owner_id, 'process_tree_exited': True, 'proof_sha256': proof_sha256}
    if instance_id is not None:
        payload['instance_id'] = instance_id
    return _rpc(url, control_token_file, '/close_owner', payload, timeout)


def serve(host, port, token_file, ready_file, *, control_token_file=None, require_owner=False):
    token = Path(token_file).read_text().strip()
    if not token:
        raise ValueError('Missing private coordinator credential')
    control_token = Path(control_token_file).read_text().strip() if control_token_file else None
    if control_token_file and not control_token:
        raise ValueError('Missing private coordinator control credential')
    state = Coordinator(require_owner=require_owner)
    instance_id = uuid.uuid4().hex

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            status, output = 200, {}
            expected_token = control_token if self.path == '/close_owner' else token
            if not expected_token or not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + expected_token):
                status = 403
            else:
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 8192:
                        raise ValueError('Invalid scheduling payload size')
                    data = json.loads(self.rfile.read(length))
                    if not isinstance(data, dict) or ('instance_id' in data and data['instance_id'] != instance_id):
                        raise ValueError('Coordinator instance changed')
                    if self.path == '/acquire':
                        output = state.acquire(data['gate'], data['maximum'], data['interval'], data['wait_s'],
                            data.get('owner'), data.get('rate_group'))
                    elif self.path == '/release':
                        output = state.release(data['gate'], data['lease'], data.get('owner'),
                            data.get('outcome'), data.get('retry_after_s', 0.))
                    elif self.path == '/close_owner':
                        output = state.close_owner(data['gate'], data['owner'],
                            process_tree_exited=data.get('process_tree_exited'), proof_sha256=data.get('proof_sha256'))
                    elif self.path in ('/health', '/status'):
                        with state.changed:
                            output = {'healthy': True, 'admission_version': VERSION,
                                'instance_id': instance_id, 'require_owner': require_owner,
                                'control_credential_configured': bool(control_token),
                                'active_leases': sum(len(g['active']) for g in state.gates.values()),
                                'queued_requests': sum(len(g['queue']) for g in state.gates.values())}
                            if self.path == '/status':
                                output['gates'] = {name: {**{k: v for k, v in gate.items() if k not in ('active', 'queue')},
                                    'active': len(gate['active']), 'waiting': len(gate['queue'])}
                                    for name, gate in state.gates.items()}
                    else:
                        raise ValueError('Unknown scheduling endpoint')
                except TimeoutError:
                    status = 408
                except (KeyError, TypeError, ValueError):
                    status = 409
            body = json.dumps(output).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # An unreceived lease remains held; it is never guessed free.

    server = ThreadingHTTPServer((host, port), Handler)
    with Path(ready_file).open('x') as out:
        json.dump({'host': host, 'port': server.server_port, 'admission_version': VERSION,
            'instance_id': instance_id,
            'require_owner': require_owner, 'control_credential_configured': bool(control_token)}, out)
    server.serve_forever()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    for name in ['host', 'token-file', 'ready-file']:
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--control-token-file')
    parser.add_argument('--require-owner', action='store_true')
    args = parser.parse_args()
    serve(args.host, args.port, args.token_file, args.ready_file,
          control_token_file=args.control_token_file, require_owner=args.require_owner)
