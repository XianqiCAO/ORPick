"""Native CPMP and TSPLIB witnesses under the shared verified-delivery clock."""
from ..core.types import Instance, Sense
from ..datasets import public_cpmp, public_tsp
from .core import Problem, finish, verify
from .transfer import initial_values, note_transfer


SCHEMA = 'orpick-native-decision-v1'
OBJECTIVE = 'objective_value'


def source_instance(family, data):
    if family == 'cpmp':
        stacks = data['stacks']
        return Instance(family='public_cpmp', template='public_cpmp', size=sum(map(len, stacks)),
                        seed=0, sense=Sense.MIN, data=data)
    coords = data['coords']
    nodes = list(range(1, len(coords) + 1))
    geometry = {'coords': coords, 'node_ids': nodes, 'edge_weight_type': data['edge_weight_type']}
    return Instance(family='tsp', template='tsp', size=len(nodes), seed=0, sense=Sense.MIN,
                    data={**data, 'n': len(nodes), 'depot': 0, 'source_node_ids': nodes},
                    gold={'tsplib_source': geometry},
                    meta={'public_adapter': public_tsp.ADAPTER,
                          'source_geometry_sha256': public_tsp._geometry_hash(geometry)})


def prepare(family, data, metadata):
    source = source_instance(family, data)
    if family == 'cpmp':

        def replay(values):
            count = (len(values) - 1) // 2
            if len(values) != 1 + 2 * count:
                raise ValueError('Expected one source and destination per move')
            moves = [[values[f'from_{i}'], values[f'to_{i}']] for i in range(count)]
            return public_cpmp.CPMPFamily().evaluate(source, {'moves': moves})
    else:
        def replay(values):
            if len(values) != source.size + 1:
                raise ValueError('Expected one visit per original city')
            tour = [values[f'node_{i}'] for i in range(source.size)]
            return public_tsp.evaluate(source, {'tour': tour})

    def source_check(values, reported):
        try:
            outcome = replay(values)
        except (KeyError, TypeError, ValueError):
            return {'feasible': False, 'objective_matches': False, 'objective_recomputed': None}
        return {'feasible': outcome.feasible, 'objective_matches': outcome.objective == reported,
                'objective_recomputed': outcome.objective}

    ref = {'schema': SCHEMA, 'family': family, 'source': data, 'variables': [], 'constraints': [],
           'objective': {'sense': 'min', 'expression': {'constant': 0, 'linear': {OBJECTIVE: 1},
                                                        'quadratic': []}}}
    return Problem(family, ref, data, source_check,
                   {**metadata, 'semantic_scope': 'original_native_decision_replay'})


def run(problem, deadline, recipe):
    source = source_instance(problem.family, problem.data)
    if initial_values(problem, deadline) is not None:
        note_transfer(deadline, 'accepted', 'original_candidate_preserved_as_fallback')
    if problem.family == 'cpmp':
        strategy = 'astar' if recipe == 'CPMP_ASTAR' else 'greedy'

        def encode(moves):
            values = {OBJECTIVE: len(moves)}
            for i, (start, end) in enumerate(moves):
                values[f'from_{i}'] = start
                values[f'to_{i}'] = end
            return values

        result = public_cpmp.search_cpmp(source, deadline.left, strategy=strategy,
                                        on_incumbent=lambda moves: verify(problem, encode(moves), deadline=deadline))
        values = encode(result['moves']) if 'moves' in result else None
        receipt = {'native_search': result['_procedure_search']}
        if strategy == 'greedy' and result['_procedure_search']['reason'] == 'state_limit' and values is None:
            moves = public_cpmp.beam_cpmp(source, deadline.left, seed=deadline.seed)
            receipt['bounded_beam_fallback'] = {'candidate_found': moves is not None}
            if moves is not None:
                values = encode(moves)
        return finish(recipe, problem, deadline, values,
                      status='feasible' if values is not None else result['_procedure_status'],
                      receipt=receipt)

    solver = public_tsp.PublicTSPNearestNeighbor2Opt if recipe == 'TSP_NN2OPT' else public_tsp.PublicTSPSweep2Opt
    dist = public_tsp.LazyTSPLIBDistances(source.data['coords'], source.data['edge_weight_type'])

    def encode(tour):
        values = {f'node_{i}': node for i, node in enumerate(tour)}
        values[OBJECTIVE] = sum(dist.edge(u, v) for u, v in zip(tour, tour[1:] + tour[:1]))
        return values

    result = solver().run_procedure(source, deadline.left, deadline.seed,
                                    on_incumbent=lambda tour: verify(problem, encode(tour), deadline=deadline))
    return finish(recipe, problem, deadline, encode(result['tour']), status='feasible')
