"""Read and verify the trial container's CPU and memory limits."""
from pathlib import Path, PurePosixPath
from contextlib import contextmanager
import fcntl
import hashlib
import os
import re


FIXED_POLICY = 'fixed-affinity-8-v1'
QUOTA_POLICY = 'cgroup-vcpu8-v1'
BOUNDARY_CHECK = 'quota-before-after-v1'
QUOTA_BINDING_FIELDS = ('cgroup_version', 'cpu_cgroup_path', 'memory_cgroup_path',
                        'quota_us', 'period_us', 'memory_limit_bytes')


def limit_policy(env=None):
    policy = (os.environ if env is None else env).get('ORPICK_CPU_LIMIT_POLICY', FIXED_POLICY)
    if policy not in (FIXED_POLICY, QUOTA_POLICY):
        raise ValueError('Unknown CPU resource policy')
    return policy


def _unescape(value):
    return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), value)


def _controller(proc, controller):
    groups = [line.split(':', 2) for line in (proc/'self/cgroup').read_text().splitlines()]
    for line in (proc/'self/mountinfo').read_text().splitlines():
        before, after = line.split(' - ', 1)
        fields, filesystem = before.split(), after.split()
        version = 2 if filesystem[0] == 'cgroup2' else 1
        if version == 2:
            if any(controller in g[1].split(',') for g in groups):
                continue
            matching = [g for g in groups if g[0] == '0' and not g[1]]
        elif filesystem[0] == 'cgroup' and controller in filesystem[2].split(','):
            matching = [g for g in groups if controller in g[1].split(',')]
        else:
            continue
        for group in matching:
            try:
                relative = PurePosixPath(group[2]).relative_to(_unescape(fields[3]))
            except ValueError:
                continue
            return version, group[2], Path(_unescape(fields[4]))/relative
    raise RuntimeError('Cannot resolve process cgroup '+controller)


def quota_snapshot(*, proc=Path('/proc')):
    """The entire caller cgroup is capped, including all of its descendants."""
    proc = Path(proc)
    version, cpu_group, cpu_folder = _controller(proc, 'cpu')
    memory_version, memory_group, memory_folder = _controller(proc, 'memory')
    if memory_version != version:
        raise RuntimeError('Mixed cgroup controllers cannot certify the task budget')
    if version == 1:
        quota = int((cpu_folder/'cpu.cfs_quota_us').read_text())
        period = int((cpu_folder/'cpu.cfs_period_us').read_text())
        memory = int((memory_folder/'memory.limit_in_bytes').read_text())
        paths = ['cpu.cfs_quota_us', 'cpu.cfs_period_us', 'memory.limit_in_bytes']
        try:
            usage_ns = int((cpu_folder/'cpuacct.usage').read_text())
        except FileNotFoundError:
            usage_ns = None
    else:
        quota_text, period_text = (cpu_folder/'cpu.max').read_text().split()
        quota = -1 if quota_text == 'max' else int(quota_text)
        period = int(period_text)
        memory_text = (memory_folder/'memory.max').read_text().strip()
        memory = -1 if memory_text == 'max' else int(memory_text)
        paths = ['cpu.max', 'memory.max']
        try:
            stats = dict(line.split() for line in (cpu_folder/'cpu.stat').read_text().splitlines())
            usage_ns = int(stats['usage_usec'])*1000
        except (FileNotFoundError, KeyError):
            usage_ns = None
    if quota <= 0 or period <= 0 or quota != 8*period or memory != 8192*1024**2:
        raise RuntimeError('Dynamic CPU policy requires an actual 8-vCPU / 8-GiB cgroup limit')
    return {'policy': QUOTA_POLICY, 'cgroup_version': version, 'cpu_cgroup_path': cpu_group,
            'memory_cgroup_path': memory_group, 'cpu_controller_path': str(cpu_folder),
            'memory_controller_path': str(memory_folder), 'quota_us': quota, 'period_us': period,
            'vcpu_limit': 8, 'memory_limit_bytes': memory, 'kernel_files': paths,
            'cpu_usage_ns': usage_ns}


@contextmanager
def whole_task_quota_owner(snapshot):
    """One outer trial per capped container; nested recipe guards do not acquire."""
    identity = hashlib.sha256(snapshot['cpu_cgroup_path'].encode()).hexdigest()
    path = '/tmp/orpick-quota-owner-'+identity+'.flock'
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another whole trial is already using this eight-vCPU container') from None
        yield
    finally:
        os.close(fd)


def quota_evidence_valid(cpu):
    """Validate the recorded enforcement policy; legacy fixed masks use their own checks."""
    start, end = cpu.get('quota_start'), cpu.get('quota_last')
    def valid(snapshot):
        return (isinstance(snapshot, dict) and snapshot.get('policy') == QUOTA_POLICY
                and type(snapshot.get('period_us')) is int and snapshot['period_us'] > 0
                and type(snapshot.get('quota_us')) is int
                and snapshot.get('quota_us') == 8*snapshot['period_us']
                and snapshot.get('vcpu_limit') == 8
                and snapshot.get('memory_limit_bytes') == 8192*1024**2
                and isinstance(snapshot.get('cpu_cgroup_path'), str)
                and isinstance(snapshot.get('memory_cgroup_path'), str))
    if (cpu.get('limit_policy') != QUOTA_POLICY or not valid(start) or not valid(end)
            or cpu.get('quota_violations') != []):
        return False
    if cpu.get('quota_check') == BOUNDARY_CHECK:
        return (start.get('cgroup_version') in (1, 2)
                and all(start[key] == end.get(key) for key in QUOTA_BINDING_FIELDS))
    # Frozen runs used periodic samples. Keep their evidence requirements.
    return ('quota_check' not in cpu
            and start['cpu_cgroup_path'] == end['cpu_cgroup_path']
            and start['memory_cgroup_path'] == end['memory_cgroup_path']
            and type(cpu.get('quota_samples')) is int and cpu['quota_samples'] > 0
            and cpu.get('cgroup_violations') == [])
