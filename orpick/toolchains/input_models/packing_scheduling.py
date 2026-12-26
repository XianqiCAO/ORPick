"""Source-complete linear models with original-decision replay."""
from collections import defaultdict
from graphlib import TopologicalSorter

from ..core import new_ir, row, var


def kpcg(data):
    ir = new_ir('knapsack_with_conflicts', 'max')
    names = [var(ir, f'x_{i}', cost=profit) for i, profit in enumerate(data['profits'])]
    ir['constraints'].append(row('capacity', dict(zip(names, data['weights'])), '<=', data['capacity']))
    for i, (u, v) in enumerate(data['edges']):
        ir['constraints'].append(row(f'conflict_{i}', {names[u]: 1, names[v]: 1}, '<=', 1))

    def replay(values):
        chosen = {i for i, name in enumerate(names) if round(values[name])}
        if sum(data['weights'][i] for i in chosen) > data['capacity']:
            raise ValueError('Selected items exceed original capacity')
        if any(u in chosen and v in chosen for u, v in data['edges']):
            raise ValueError('Selected items violate an original conflict edge')
        return sum(data['profits'][i] for i in chosen)

    return ir, replay


def rkp(data):
    ir = new_ir('robust_knapsack', 'max')
    deviations = [b-a for a, b in zip(data['nominal_weights'], data['maximum_weights'])]
    var(ir, 'rho', 'integer', 0, max(deviations))
    budget = {'rho': data['gamma']}
    for i, (profit, weight, deviation) in enumerate(zip(data['profits'], data['nominal_weights'], deviations)):
        item = var(ir, f'x_{i}', cost=profit)
        excess = var(ir, f'q_{i}', 'integer', 0, deviation)
        ir['constraints'].append(row(f'deviation_{i}', {excess: 1, 'rho': 1, item: -deviation}, '>=', 0))
        budget.update({item: weight, excess: 1})
    ir['constraints'].append(row('robust_capacity', budget, '<=', data['capacity']))

    def replay(values):
        chosen = [i for i in range(len(deviations)) if round(values[f'x_{i}'])]
        weights = sum(data['nominal_weights'][i] for i in chosen)
        worst = sorted((deviations[i] for i in chosen), reverse=True)[:data['gamma']]
        if weights + sum(worst) > data['capacity']:
            raise ValueError('Selected items exceed capacity under the original uncertainty budget')
        return sum(data['profits'][i] for i in chosen)

    return ir, replay


def mmkp(data):
    ir = new_ir('multiple_choice_knapsack', 'max')
    for i, group in enumerate(data['groups']):
        choices = {var(ir, f'x_{i}_{j}', cost=option['profit']): 1 for j, option in enumerate(group)}
        ir['constraints'].append(row(f'one_configuration_{i}', choices, '==', 1))
    for k, capacity in enumerate(data['capacities']):
        usage = {f'x_{i}_{j}': option['resources'][k] for i, group in enumerate(data['groups'])
                 for j, option in enumerate(group)}
        ir['constraints'].append(row(f'resource_{k}', usage, '<=', capacity))

    def replay(values):
        chosen = []
        for i, group in enumerate(data['groups']):
            picked = [option for j, option in enumerate(group) if round(values[f'x_{i}_{j}'])]
            if len(picked) != 1:
                raise ValueError('Exactly one configuration per original group is required')
            chosen.extend(picked)
        for k, capacity in enumerate(data['capacities']):
            if sum(option['resources'][k] for option in chosen) > capacity:
                raise ValueError('Chosen configurations exceed an original resource budget')
        return sum(option['profit'] for option in chosen)

    return ir, replay


def _schedule(modes, successors, *, horizon, renewable, resource_limits=None, resource_costs=None):
    purchase = resource_costs is not None
    ir = new_ir('hard_deadline_resource_investment' if purchase else 'resource_constrained_project_schedule')
    job_count = len(modes)
    # The public RCPSP instances have one zero-duration dummy sink.
    sink = job_count - 1
    order = list(reversed(list(TopologicalSorter(dict(enumerate(successors))).static_order())))
    duration = [min(option['duration'] for option in job) for job in modes]
    earliest = [0] * job_count
    latest_finish = [horizon] * job_count
    for i in order:
        for j in successors[i]:
            earliest[j] = max(earliest[j], earliest[i] + duration[i])
    for i in reversed(order):
        for j in successors[i]:
            latest_finish[i] = min(latest_finish[i], latest_finish[j] - duration[j])

    options = []
    use = defaultdict(dict)
    for i, job in enumerate(modes):
        starts = []
        for m, option in enumerate(job):
            length = option['duration']
            for t in range(earliest[i], latest_finish[i] - length + 1):
                name = var(ir, f'x_{i}_{m}_{t}', cost=t if not purchase and i == sink else 0)
                starts.append((name, t, option))
                for k, demand in enumerate(option['resources']):
                    if demand and k < renewable:
                        for slot in range(t, t + length):
                            use[k, slot][name] = demand
                    elif demand:
                        use[k, None][name] = demand
        options.append(starts)
        ir['constraints'].append(row(f'one_mode_start_{i}', {name: 1 for name, _, _ in starts}, '==', 1))
    for i, edges in enumerate(successors):
        for j in edges:
            finish = {name: t+a['duration'] for name, t, a in options[i]}
            start = {name: -t for name, t, _ in options[j]}
            ir['constraints'].append(row(f'precedence_{i}_{j}', finish | start, '<=', 0))
    if purchase:
        for k, cost in enumerate(resource_costs):
            maximum = sum(max(a['resources'][k] for a in job) for job in modes)
            var(ir, f'capacity_{k}', 'integer', 0, maximum, cost=cost)
    for (k, slot), loads in sorted(use.items()):
        name = f'peak_resource_{k}_{slot}' if slot is not None else f'total_resource_{k}'
        if purchase:
            loads = loads | {f'capacity_{k}': -1}
        ir['constraints'].append(row(name, loads, '<=', 0 if purchase else resource_limits[k]))

    def replay(values):
        selected = []
        for starts in options:
            chosen = [(t, a) for name, t, a in starts if round(values[name])]
            if len(chosen) != 1:
                raise ValueError('Each job must have exactly one mode and start time')
            selected.extend(chosen)
        for i, (t, option) in enumerate(selected):
            end = t + option['duration']
            if t < 0 or end > horizon or any(end > selected[j][0] for j in successors[i]):
                raise ValueError('Schedule violates its original horizon or precedence')
        limits = [round(values[f'capacity_{k}']) for k in range(len(resource_costs))] if purchase else resource_limits
        for k, capacity in enumerate(limits):
            if k >= renewable:
                peak = sum(a['resources'][k] for _, a in selected)
            else:
                changes = defaultdict(int)
                for t, a in selected:
                    changes[t] += a['resources'][k]
                    changes[t+a['duration']] -= a['resources'][k]
                peak = occupied = 0
                for t in sorted(changes):
                    occupied += changes[t]
                    peak = max(peak, occupied)
            if peak > capacity:
                raise ValueError('Schedule exceeds an original resource capacity')
        if purchase:
            return sum(price*capacity for price, capacity in zip(resource_costs, limits))
        return selected[sink][0]

    return ir, replay


def mrip(data):
    return _schedule(data['modes'], data['successors'], horizon=data['due'],
                     renewable=data['renewable'], resource_costs=data['costs'])


def rcpsp(data):
    horizon = sum(job['duration'] for job in data['jobs'])
    return _schedule([[job] for job in data['jobs']], data['successors'], horizon=horizon,
                     renewable=len(data['capacities']), resource_limits=data['capacities'])
