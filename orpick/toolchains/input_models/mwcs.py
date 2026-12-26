"""Pure source-level models/checkers, copied with provenance; no task-file lookup."""
import math
from collections import Counter, deque
from decimal import Decimal, localcontext

def validate(data):
    n = data['nodes']
    assert type(n) is int and n > 0 and len(data['weights']) == n
    assert all(isinstance(w, str) and Decimal(w).is_finite() for w in data['weights'])
    # The existing IR uses native floats. Require lossless decimal text recovery,
    # rather than rounding weights to force applicability of any backend.
    assert all(Decimal(str(float(w))) == Decimal(w) for w in data['weights'])
    assert len({tuple(e) for e in data['edges']}) == len(data['edges'])
    assert data['edges'] == sorted(data['edges'])
    assert all(len(e) == 2 and all(type(v) is int for v in e) and 1 <= e[0] < e[1] <= n for e in data['edges'])

def build_model(task, data, instance_id):
    validate(data)
    n = data['nodes']
    arcs = sorted([(u, v) for a, b in data['edges'] for u, v in [(a, b), (b, a)]])
    variables, rows, objective = [], [], {}
    incoming = {i: [] for i in range(1, n+1)}
    outgoing = {i: [] for i in range(1, n+1)}

    def var(name, kind, upper, profit=0):
        variables.append(dict(name=name, source_name=name, type=kind, lb=0, ub=upper))
        if profit:
            objective[name] = profit

    def row(name, linear, sense, rhs):
        rows.append(dict(name=name, sense=sense, rhs=rhs,
                         expression=dict(constant=0, linear={k:v for k,v in linear.items() if v}, quadratic=[])))

    for i in range(1, n+1):
        var(f'y_{i}', 'binary', 1, float(data['weights'][i-1]))
        var(f'r_{i}', 'binary', 1)
        var(f'g_{i}', 'integer', n)
        row(f'root_selected_{i}', {f'r_{i}':1, f'y_{i}':-1}, '<=', 0)
        row(f'root_supply_{i}', {f'g_{i}':1, f'r_{i}':-n}, '<=', 0)
    row('one_free_root', {f'r_{i}':1 for i in range(1,n+1)}, '==', 1)
    for u, v in arcs:
        name = f'f_{u}_{v}'
        var(name, 'integer', n-1)
        incoming[v].append(name)
        outgoing[u].append(name)
        row(f'arc_tail_{u}_{v}', {name:1, f'y_{u}':-(n-1)}, '<=', 0)
        row(f'arc_head_{u}_{v}', {name:1, f'y_{v}':-(n-1)}, '<=', 0)
    for i in range(1,n+1):
        row(f'node_balance_{i}', {f'g_{i}':1, f'y_{i}':-1,
                                **{a:1 for a in incoming[i]}, **{a:-1 for a in outgoing[i]}}, '==', 0)
    ir = dict(schema='frontier-symbolic-model-v1', name='MWCS_complete_free_root_integer_flow',
              construction_complete=True, variables=variables, constraints=rows,
              objective=dict(sense='max', expression=dict(constant=0, linear=objective, quadratic=[])),
              required_capabilities=['linear'], general_constraints=[])
    provenance = dict(formulation='Complete unrooted node-weight MWCS via one free root and integer connectivity flows',
                      original_nodes=n, original_undirected_edges=len(data['edges']), directed_arcs=len(arcs),
                      original_signed_objective=True, objective_shift=0, weights_rounded=False,
                      physical_decision='Nonempty connected node subset in complete unchanged original graph',
                      integer_flow_equivalence='Every connected subset admits integral subtree-size flows from any selected root',
                      input_cropped=False, fixed_root=False, warm_start=False, source_preprocessing_optimizer_calls=0)
    return ir, provenance

def check_nodes(data, selected, reported=None):
    """Original graph and decimal weights only; does not inspect model flows."""
    try:
        assert len(selected) == len(set(selected)) and selected
        selected = set(selected)
        assert all(type(i) is int and 1 <= i <= data['nodes'] for i in selected)
        adjacency = {i: [] for i in selected}
        for u, v in data['edges']:
            if u in selected and v in selected:
                adjacency[u].append(v)
                adjacency[v].append(u)
        first = min(selected)
        seen, queue = {first}, deque([first])
        while queue:
            for other in adjacency[queue.popleft()]:
                if other not in seen:
                    seen.add(other)
                    queue.append(other)
        assert seen == selected
        with localcontext() as context:
            context.prec = 100
            exact = sum((Decimal(data['weights'][i-1]) for i in selected), Decimal(0))
        z = float(exact)
        matches = reported is None or isinstance(reported,(int,float)) and math.isfinite(reported) and abs(z-reported) <= 1e-4+1e-6*max(abs(z),abs(reported))
        return dict(feasible=True, objective_matches=bool(matches), objective_recomputed=z,
                    details=dict(selected_nodes=len(selected), original_graph_connected_check=True, objective_exact=str(exact)))
    except (AssertionError, KeyError, TypeError, ValueError, OverflowError):
        return dict(feasible=False, objective_matches=False, objective_recomputed=None)

def check_decision(task, data, ir, values, reported):
    try:
        assert set(values) == {v['name'] for v in ir['variables']}
        decoded = {}
        for variable in ir['variables']:
            value = values[variable['name']]
            assert isinstance(value,(int,float)) and math.isfinite(value) and abs(value-round(value)) <= 1e-5
            decoded[variable['name']] = int(round(value))
            assert variable['lb'] <= decoded[variable['name']] <= variable['ub']
        selected = [i for i in range(1,data['nodes']+1) if decoded[f'y_{i}']]
        return check_nodes(data, selected, reported)
    except (AssertionError, KeyError, TypeError, ValueError, OverflowError):
        return dict(feasible=False, objective_matches=False, objective_recomputed=None)
