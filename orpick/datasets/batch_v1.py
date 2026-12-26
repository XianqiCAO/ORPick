"""Chiang parallel batch scheduling: exact anchor formulation and source checker.

Each batch contains jobs from one family, of unit size, with the family's
processing time. Machines are identical. Native decimal weights stay exact.
"""
from decimal import Decimal
import math

VERSION = 'chiang-anchor-linear-v1'


def parse_native(text):
    rows = [line.split() for line in text.splitlines() if line.strip()]
    machines, per_family, capacity = map(int, rows[0])
    family, *processing = map(int, rows[1])
    if min(machines, per_family, capacity, family) <= 0 or len(processing) != family:
        raise ValueError('invalid native header')
    if min(processing) <= 0 or len(rows[2:]) != family * per_family:
        raise ValueError('incomplete native job vector')
    jobs = []
    for j, row in enumerate(rows[2:]):
        if len(row) != 3:
            raise ValueError('invalid job row')
        release, due = map(int, row[:2])
        weight = Decimal(row[2])
        if release < 0 or due < 0 or not weight.is_finite() or weight < 0:
            raise ValueError('invalid native job domain')
        if weight * 100 != int(weight * 100):
            raise ValueError('weight is not an exact number of hundredths')
        f = j // per_family
        jobs.append(dict(id=j + 1, family=f + 1, processing=processing[f],
                         release=release, due=due, weight=row[2]))
    return dict(machines=machines, max_batch_size=capacity, jobs=jobs)


def build_ir(data):
    jobs, machines, capacity = data['jobs'], data['machines'], data['max_batch_size']
    n = len(jobs)
    horizon = max(j['release'] for j in jobs) + sum(j['processing'] for j in jobs)
    variables, constraints = [], []
    def var(name, upper=1, kind='binary', lower=0):
        variables.append(dict(name=name, type=kind, lb=lower, ub=upper))
    def row(name, linear, sense, rhs):
        constraints.append(dict(name=name, sense=sense, rhs=rhs,
            expression=dict(constant=0, linear=linear, quadratic=[])))
    incoming = [[] for _ in jobs]
    for i, anchor in enumerate(jobs):
        var(f's_{i}', horizon-anchor['processing'], 'integer')
        var(f't_{i}', max(0, horizon-anchor['due']), 'integer')
        for m in range(machines):
            var(f'a_{i}_{m}', upper=0 if i == 0 and m else 1,
                lower=1 if i == 0 and m == 0 else 0)
        capacity_row = {f'x_{i}_{i}': -capacity}
        for j in range(i, n):
            if jobs[j]['family'] != anchor['family']:
                continue
            assert jobs[j]['processing'] == anchor['processing']
            x = f'x_{i}_{j}'
            var(x)
            incoming[j].append(x)
            capacity_row[x] = capacity_row.get(x, 0) + 1
            row(f'release_{i}_{j}', {f's_{i}': 1, x: -horizon}, '>=', jobs[j]['release']-horizon)
            row(f'tardy_{i}_{j}', {f't_{j}': 1, f's_{i}': -1, x: -horizon},
                '>=', anchor['processing']-jobs[j]['due']-horizon)
        row(f'cap_{i}', capacity_row, '<=', 0)
        row(f'active_time_{i}', {f's_{i}': 1, f'x_{i}_{i}': -(horizon-anchor['processing'])}, '<=', 0)
        row(f'machine_{i}', {**{f'a_{i}_{m}': 1 for m in range(machines)}, f'x_{i}_{i}': -1}, '==', 0)
    for j, names in enumerate(incoming):
        row(f'assign_{j}', dict.fromkeys(names, 1), '==', 1)
    for i in range(n):
        for k in range(i + 1, n):
            order = f'o_{i}_{k}'
            var(order)
            row(f'order_active_i_{i}_{k}', {order: 1, f'x_{i}_{i}': -1}, '<=', 0)
            row(f'order_active_k_{i}_{k}', {order: 1, f'x_{k}_{k}': -1}, '<=', 0)
            for m in range(machines):
                row(f'nonoverlap_f_{i}_{k}_{m}',
                    {f's_{i}': 1, f's_{k}': -1, order: horizon,
                     f'a_{i}_{m}': horizon, f'a_{k}_{m}': horizon}, '<=',
                    3*horizon-jobs[i]['processing'])
                row(f'nonoverlap_b_{i}_{k}_{m}',
                    {f's_{k}': 1, f's_{i}': -1, order: -horizon,
                     f'a_{i}_{m}': horizon, f'a_{k}_{m}': horizon}, '<=',
                    2*horizon-jobs[k]['processing'])
    ir = dict(schema='frontier-symbolic-model-v1', name=VERSION, construction_complete=True,
        variables=variables, constraints=constraints, required_capabilities=['linear'],
        general_constraints=[], objective=dict(sense='min', expression=dict(constant=0,
        linear={f't_{j}': int(Decimal(job['weight'])*100) for j, job in enumerate(jobs)}, quadratic=[])))
    return ir


def decode(data, values, tolerance=1e-4):
    """Decode model variables only; feasibility is checked by check_schedule."""
    jobs, n = data['jobs'], len(data['jobs'])
    def integer(name):
        value = values[name]
        if not isinstance(value, (float, int)) or not math.isfinite(value) or abs(value-round(value)) > tolerance:
            raise ValueError('noninteger or missing candidate: ' + name)
        return round(value)
    batches = []
    for i in range(n):
        if integer(f'x_{i}_{i}') != 1:
            continue
        members = [j+1 for j in range(i,n) if jobs[j]['family'] == jobs[i]['family'] and integer(f'x_{i}_{j}') == 1]
        assigned = [m for m in range(data['machines']) if integer(f'a_{i}_{m}') == 1]
        if len(assigned) != 1:
            raise ValueError('active batch needs one machine')
        batches.append(dict(jobs=members, machine=assigned[0], start=integer(f's_{i}')))
    return dict(batches=batches)


def check_schedule(data, schedule, reported_objective=None):
    """Independent business check: reads jobs/machines/times, never IR rows."""
    try:
        jobs = {j['id']: j for j in data['jobs']}
        seen, machine_batches, objective = [], {}, Decimal(0)
        for batch in schedule['batches']:
            members, machine, start = batch['jobs'], batch['machine'], batch['start']
            if not isinstance(members, list) or not 1 <= len(members) <= data['max_batch_size']:
                raise ValueError('batch capacity')
            if type(machine) is not int or not 0 <= machine < data['machines']:
                raise ValueError('machine')
            if type(start) not in (int,float) or not math.isfinite(start) or start < 0:
                raise ValueError('start time')
            records = [jobs[j] for j in members]
            if len({j['family'] for j in records}) != 1:
                raise ValueError('incompatible families')
            if start < max(j['release'] for j in records):
                raise ValueError('release date')
            end = Decimal(str(start)) + max(j['processing'] for j in records)
            for job in records:
                objective += Decimal(job['weight']) * max(Decimal(0), end-job['due'])
            machine_batches.setdefault(machine, []).append((Decimal(str(start)),end))
            seen.extend(members)
        if len(seen) != len(jobs) or set(seen) != set(jobs):
            raise ValueError('duplicate or missing job')
        for intervals in machine_batches.values():
            ordered = sorted(intervals)
            if any(left[1] > right[0] for left,right in zip(ordered,ordered[1:])):
                raise ValueError('machine overlap')
        matches = reported_objective is None or abs(Decimal(str(reported_objective))-objective) <= Decimal('0.000001') * max(Decimal(1),abs(objective))
        return dict(feasible=True, objective_matches=matches, objective_recomputed=float(objective),
                    objective_exact=str(objective), certificate_valid=False, reason=None)
    except (ValueError,KeyError,TypeError,ArithmeticError) as exc:
        return dict(feasible=False, objective_matches=False, objective_recomputed=None,
                    certificate_valid=False, reason=str(exc))


def encode_schedule(data, schedule, ir=None):
    """Witness for formulation validation; not used as a numerical warm start."""
    ir = ir or build_ir(data)
    values = {v['name']: 0 for v in ir['variables']}
    anchor_batches = {}
    for batch in schedule['batches']:
        i = min(batch['jobs'])-1
        anchor_batches[i] = batch
        values[f's_{i}'] = batch['start']
        values[f'a_{i}_{batch["machine"]}'] = 1
        for j in batch['jobs']:
            values[f'x_{i}_{j-1}'] = 1
            values[f't_{j-1}'] = max(0,batch['start']+data['jobs'][j-1]['processing']-data['jobs'][j-1]['due'])
    for i,left in anchor_batches.items():
        for k,right in anchor_batches.items():
            if i < k and left['start']+data['jobs'][i]['processing'] <= right['start']:
                values[f'o_{i}_{k}'] = 1
    return values
