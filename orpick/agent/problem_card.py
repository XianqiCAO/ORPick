"""Initial instance facts from data and the already constructed reference model."""
from collections import Counter
import hashlib,json,math,statistics

from .instance_reader import field_catalog
from .parametric_definitions import mathematical_definition


def distribution(values):
    values=list(values)
    if not values:return {'count':0}
    return {'count':len(values),'minimum':min(values),'median':statistics.median(values),
        'maximum':max(values),'mean':math.fsum(values)/len(values),
        'zero_count':sum(v==0 for v in values),'negative_count':sum(v<0 for v in values)}


def flatten(value):
    if type(value) in (int,float):yield value
    elif isinstance(value,list):
        for v in value:yield from flatten(v)


def graph_facts(n,edges,offset=0):
    adjacency=[[] for _ in range(n)]
    for edge in edges:
        a,b=edge[:2];a-=offset;b-=offset
        adjacency[a].append(b);adjacency[b].append(a)
    seen=set();sizes=[]
    for root in range(n):
        if root in seen:continue
        seen.add(root);stack=[root];size=0
        while stack:
            node=stack.pop();size+=1
            for v in adjacency[node]:
                if v not in seen:seen.add(v);stack.append(v)
        sizes.append(size)
    return {'nodes':n,'undirected_edges':len(edges),'degree':distribution(map(len,adjacency)),
        'connected_components':len(sizes),'component_sizes':distribution(sizes)}


def family_facts(family,d):
    if family=='cpmp':
        return {'stacks':len(d['stacks']), 'stack_capacity':d['capacity'],
                'containers':sum(map(len,d['stacks'])), 'stack_heights':distribution(map(len,d['stacks']))}
    if family=='tsp':
        return {'cities':len(d['coords']), 'edge_weight_type':d['edge_weight_type']}
    if family=='kpcg':
        return {**graph_facts(len(d['weights']),d['edges']), 'capacity':d['capacity'],
                'weights':distribution(d['weights']), 'profits':distribution(d['profits'])}
    if family=='rkp':
        return {'items':len(d['profits']), 'capacity':d['capacity'], 'uncertainty_budget':d['gamma'],
                'nominal_weights':distribution(d['nominal_weights']),
                'deviations':distribution(b-a for a,b in zip(d['nominal_weights'],d['maximum_weights']))}
    if family=='mmkp':
        return {'groups':len(d['groups']), 'configurations_per_group':distribution(map(len,d['groups'])),
                'resource_capacities':d['capacities']}
    if family=='mrip':
        return {'jobs':len(d['modes']), 'deadline':d['due'], 'renewable_resources':d['renewable'],
                'resource_prices':d['costs'], 'modes_per_job':distribution(map(len,d['modes'])),
                'precedence_arcs':sum(map(len,d['successors']))}
    if family=='rcpsp':
        return {'jobs_including_dummy_jobs':len(d['jobs']), 'resource_capacities':d['capacities'],
                'precedence_arcs':sum(map(len,d['successors'])),
                'durations':distribution(job['duration'] for job in d['jobs'])}
    if family=='hub':
        n=d['n'];w=d['w']
        return {'nodes':n,'required_hubs':d['p'],'required_undirected_hub_links':d['q'],
            'transport_multipliers':d['coef'],'distance_entries':distribution(flatten(d['c'])),
            'flow_entries':distribution(flatten(w)),
            'outgoing_flow_totals':distribution(map(sum,w)),
            'incoming_flow_totals':distribution(sum(w[i][j] for i in range(n)) for j in range(n))}
    if family=='gub':
        groups=Counter(d['groups']);degrees=Counter(j for row in d['rows'] for j in row)
        return {'candidates':len(d['costs']),'cover_rows':len(d['rows']),'groups':len(d['limits']),
            'cover_incidence_count':sum(map(len,d['rows'])),
            'row_cardinality':distribution(map(len,d['rows'])),
            'column_cover_degree':distribution(degrees[j] for j in range(len(d['costs']))),
            'group_cardinality':distribution(groups[k] for k in range(len(d['limits']))),
            'costs':distribution(d['costs']),'cover_demand_histogram':dict(Counter(d['demand'])),
            'group_limit_histogram':dict(Counter(d['limits']))}
    if family=='sukp':return {'items':len(d['profits']),'elements':len(d['weights']),
        'capacity':d['capacity'],'profits':distribution(d['profits']),'weights':distribution(d['weights']),
        'set_cardinality':distribution(map(len,d['sets'])),'item_element_incidence_count':sum(map(len,d['sets']))}
    if family=='qsap':return {'clients':d['n_clients'],'servers':d['n_servers'],
        'original_assignment_binaries':d['n_clients']*d['n_servers'],
        'linear_costs':distribution(flatten(d['linear_costs'])),
        'quadratic_term_records':len(d['quadratic_costs']),
        'quadratic_coefficients':distribution(t[4] for t in d['quadratic_costs']),
        'same_client_term_records':sum(t[0]==t[2] for t in d['quadratic_costs'])}
    if family=='mlclsp':
        N=d['items'];arcs=[(i,j) for i in range(N) for j in range(N) if d['bom'][i][j]!=0]
        outgoing=Counter(i for i,j in arcs);incoming=Counter(j for i,j in arcs)
        return {'items':N,'periods':d['periods'],'resources':d['resources'],'bom_arcs':len(arcs),
            'bom_out_degree':distribution(outgoing[i] for i in range(N)),
            'bom_in_degree':distribution(incoming[i] for i in range(N)),
            **{k:distribution(flatten(d[k])) for k in ['setup_cost','holding_cost','overtime_cost','demand','capacity','production_capacity','setup_capacity']}}
    if family=='mwcs':return {**graph_facts(d['nodes'],d['edges'],1),
        'node_weights':distribution(float(w) for w in d['weights']),
        'weight_statistics_scope':'numerical statistics only; full exact decimal weights remain in raw data'}
    if family=='stprbh':return {**graph_facts(d['n'],d['edges']),
        'root':d['root'],'hop_limit':d['hops'],'edge_budget':d['budget'],
        'node_revenues':distribution(d['revenues']),'edge_costs':distribution(e[2] for e in d['edges'])}
    if family=='clrp':return {'customers':d['customers'],'depots':d['depots'],
        'vehicle_capacity':d['vehicle_capacity'],'route_cost':d['route_cost'],
        **{k:distribution(d[k]) for k in ['demand','depot_capacity','opening_cost']}}
    if family=='cut':return {'patterns':d['num_patterns'],'products':len(d['products']),
        'machine_length':d['machine_length'],'setup_cost':d['cost_setup_pattern'],
        'repeat_cost':d['cost_repetition'],
        'lengths':distribution(p['length'] for p in d['products']),
        'demands':distribution(p['demand'] for p in d['products'])}
    if family=='batch':return {'jobs':len(d['jobs']),'machines':d['machines'],
        'max_batch_size':d['max_batch_size'],'family_sizes':dict(Counter(j['family'] for j in d['jobs'])),
        **{k:distribution(float(j[k]) for j in d['jobs']) for k in ['processing','release','due','weight']}}
    if family=='control':
        scenes=d['scenarios'];first=scenes[0]
        return {'scenarios':len(scenes),'objective_aggregation':d['objective'],
            'horizon':first['horizon'],'shared_modes':len(first['matrices']),
            'state_dimensions':[len(s['initial']) for s in scenes],
            'minimum_dwell':[s['minimum_dwell'] for s in scenes],
            'max_switches':[s['max_switches'] for s in scenes],
            'scenes_with_state_corridors':sum(s.get('state_bounds') is not None for s in scenes),
            'transition_entries':distribution(v for s in scenes for v in flatten(s['matrices']))}
    if family=='linear_model':return {'semantic_scope':'supplied_mathematical_model_only'}
    raise ValueError('No facts schema for this registered input family')


def make_problem_card(data,problem,*,input_sha256,original_ir_sha256):
    ir=problem.ir;variables=ir['variables'];rows=ir['constraints'];linear=[];row_nnz=[]
    for row in rows:
        values=list(row['expression']['linear'].values());linear.extend(values)
        row_nnz.append(sum(v!=0 for v in values))
    facts={'reference_model':{'variables':len(variables),'constraints':len(rows),
        'variable_domains':dict(Counter(v['type'] for v in variables)),
        'row_senses':dict(Counter(r['sense'] for r in rows)),
        'stored_linear_entries':len(linear),'nonzero_linear_entries':sum(row_nnz),
        'nonzeros_per_row':distribution(row_nnz),'stored_linear_coefficients':distribution(linear),
        'objective_sense':ir['objective']['sense'],
        'stored_objective_coefficients':distribution(ir['objective']['expression']['linear'].values())},
        'instance_structure':family_facts(problem.family,data['data']),
        'interpretation':'Observed data/model facts only. No optimizer probe, difficulty label, recipe recommendation or historical outcome.'}
    construction=problem.metadata.get('construction',{})
    scalar_construction={k:v for k,v in construction.items() if type(v) in (str,int,float,bool) or v is None}
    card={'schema_version':'orpick-parametric-instance-v1','family':problem.family,
        'instance_id':data['instance_id'],'mathematical_definition':mathematical_definition(problem.family,ir),
        'instance_facts':facts,'construction_scalar_facts':scalar_construction,
        'raw_data':{'artifact':'original_business_input','input_sha256':input_sha256,
            'available_root':'data','field_catalog':field_catalog(data),
            'access':'read_instance_data returns exact bounded slices from this immutable original instance'},
        'reference_model':{'artifact':'REFERENCE_MODEL.json.gz','original_ir_sha256':original_ir_sha256,
            'purpose':'complete canonical reference model for original verification; not an imposed execution recipe'},
        'objective_units':{'model_units_per_business_unit':problem.objective_scale,
            'conversion':'business_objective = model_objective / model_units_per_business_unit'},
        'input_scope':{'complete_parameterized_definition':True,'all_reference_row_families_covered':True,
            'complete_numeric_input_in_prompt':False,'full_numeric_input_available_readonly':True,
            'optimizer_probes':0,'historical_results_exposed':False}}
    blob=json.dumps(card,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    if len(blob.encode())>65536:raise ValueError('Initial instance card exceeds its registered 64KiB limit')
    return card
