"""One preloaded, isolated task worker; no task is visible until dispatch."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import sys
import time

from . import async_service
from .ready_protocol import TIMING_PROTOCOL, autonomous_mode, normalize_mode, require_autonomous_pins, validate_release
from .toolchain import digest
from ..toolchains.artifacts import sha, write_json


def interpreter_prefix(argv):
    """Keep an explicit compatibility loader, if this Python needs one."""
    marker = ['-m', 'orpick.agent.ready_worker']
    for i in range(len(argv) - 1):
        if argv[i:i + 2] == marker and i:
            return argv[:i]
    raise ValueError('cannot identify the verified worker interpreter command')


def make_recipe_entry(folder):
    # Reuse the exact loader/interpreter already checked before READY, with its
    # inherited native environment. This private per-task entry is never a
    # global "skip validation" flag and is bound in the READY receipt.
    argv = Path('/proc/self/cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    command = interpreter_prefix(argv)
    preload = ''
    from ..datasets.source_tasks.frontier_scale.native_runtime import legacy_bridge_active, _bridge_binding
    if legacy_bridge_active():
        # The native bridge clears LD_PRELOAD inside its host process. A new
        # exec must explicitly preload the same validated bridge again.
        bridge = _bridge_binding()
        preload = 'export LD_PRELOAD=' + shlex.quote(bridge['path']) + '\n'
    entry = Path(folder) / 'RECIPE_PYTHON.sh'
    with entry.open('x') as stream:
        stream.write('#!/bin/bash\nset -euo pipefail\n' + preload + 'exec ' + shlex.join(command) + ' "$@"\n')
    entry.chmod(0o500)
    return entry


def wait_for_dispatch(folder, *, token):
    path = Path(folder) / 'DISPATCH.json'
    while not path.exists():
        time.sleep(.005)
    packet = json.loads(path.read_bytes())
    clock = packet['clock']
    start, end = clock['global_start_monotonic_s'], clock['global_end_monotonic_s']
    if (clock != json.loads((Path(folder) / 'CLOCK.json').read_bytes())
            or clock.get('timing_protocol') != TIMING_PROTOCOL or clock.get('token') != token
            or any(type(t) not in (int, float) or not math.isfinite(t) for t in (start, end))
            or not start <= time.monotonic() < end
            or end != start + packet['question']['budget_s']
            or clock['question_sha256'] != digest(packet['question'])
            or clock['service_argv_sha256'] != digest(packet['service_argv'])):
        raise ValueError('invalid or expired one-shot dispatch')
    return packet


def run(folder, release, *, token):
    folder = Path(folder)
    resources = validate_release(release)
    entry = make_recipe_entry(folder)
    resources['recipe_python_entry'] = str(entry)
    write_json(folder / 'READY.json', {'schema': 'orpick-environment-ready-v1',
        'token': token, 'pid': os.getpid(), 'release_sha256': resources['release_sha256'],
        'ready_monotonic_s': time.monotonic(), 'recipe_python_entry_sha256': sha(entry),
        'release_pin_count': len(resources['pins'])})
    packet = wait_for_dispatch(folder, token=token)
    clock = packet['clock']
    os.environ.update(ORPICK_SERVICE_START=str(clock['global_start_monotonic_s']),
        ORPICK_SERVICE_END=str(clock['global_end_monotonic_s']),
        ORPICK_OUTER_END=str(clock['global_end_monotonic_s']))
    args = async_service.parser().parse_args(packet['service_argv'])
    normalize_mode(args)
    if autonomous_mode(args):
        require_autonomous_pins(resources['pins'])
    return async_service.run_request(args, prepared_question=packet['question'],
                                     ready_resources=resources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-dir', required=True)
    parser.add_argument('--release', required=True)
    args = parser.parse_args()
    result = run(args.control_dir, args.release, token=os.environ['ORPICK_FAMILY_TOKEN'])
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
