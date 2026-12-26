"""Closed parameter schemas shared by discovery, preflight and execution."""
from dataclasses import dataclass
import math

from pydantic import ConfigDict, Field, create_model


@dataclass(frozen=True)
class Parameter:
    kind: type
    default: object
    description: str
    minimum: float | None = None
    maximum: float | None = None
    exclusive_minimum: float | None = None
    exclusive_maximum: float | None = None
    auto: bool = False


def integer(default, description, minimum=1, maximum=1000000, *, auto=False):
    return Parameter(int, default, description, minimum, maximum, auto=auto)


def fraction(default, description):
    return Parameter(float, default, description, exclusive_minimum=0, exclusive_maximum=1)


def positive(default, description):
    return Parameter(float, default, description, exclusive_minimum=0, maximum=1e6)


SEED=integer(0,"Native/random search seed; never a reference-solution selector",0,2**31-1)
GAP=Parameter(float,0.0,"Relative MIP/CP stopping gap; all original constraints remain",0,exclusive_maximum=1)
SCHEMAS={}


def group(ids, **specs):
    for uid in ids.split():
        SCHEMAS[uid]={"seed":SEED,**specs}


group("U01 U02 U03 U04 U05 U06 U07 U15 LOT_EXT BATCH_CP BATCH_SLOT CTRL_AUTOMATON",relative_gap=GAP)
SCHEMAS['U03']['seed']=integer(0,"Compatibility sentinel only: this CBC v5 bridge cannot set the native seed; 0 retains the unknown native default, nonzero is rejected",0,0)
group("U08 U09 LOT_FO CUT_PATTERN_LNS SUKP_LNS",relative_gap=GAP,
      initial_fraction=fraction(.3,"Fraction of total budget for internal feasible initialization"),
      initial_time_cap_s=positive(30.,"Maximum seconds for initialization, within the total budget"),
      subproblem_time_s=positive(10.,"Maximum seconds per neighborhood"),
      max_iterations=integer(1000,"Maximum neighborhood subsolves"),
      stall_cycles=integer(2,"Stop after this many cycles without improvement"))
SCHEMAS['U08']['initial_radius']=integer(None,"Initial Hamming radius; null=max(1,min(20,binary_count//10))",auto=True)
SCHEMAS['U09']['block_width']=integer(8,"Maximum number of integer decisions in a generic matrix-connected block")
SCHEMAS['LOT_FO']['window_periods']=integer(3,"Length of the overlapping setup-variable time window")
group("U10 QSAP_QIP",relative_gap=GAP,solve_fraction=fraction(.85,"Budget fraction reserved for the native alternative solve; remainder recovers the original witness"))
group("STPRBH_LAYER",relative_gap=GAP,solve_fraction=fraction(.85,"Budget fraction for the layered model before original-witness recovery"))
group("U11 LOT_BEND HUB_BEND CTRL_DECOMP CUT_LBBD",relative_gap=GAP,
      master_time_s=positive(15.,"Maximum seconds per master solve"),
      master_fraction=fraction(.4,"Maximum fraction of remaining budget per master solve"),
      max_iterations=integer(1000,"Maximum Benders master/recourse iterations"),
      optimality_tolerance=Parameter(float,1e-6,"Absolute bound convergence tolerance",1e-9,1e-4),
      phase_one_tolerance=Parameter(float,1e-7,"Minimum phase-I violation for a feasibility cut",1e-9,1e-4))
group("U12 U13",solve_fraction=fraction(.8,"QSAP alternative frontend solve share; other families use the full remaining budget"))
group("U14",relative_gap=GAP)
group("CPMP_ASTAR CPMP_GREEDY TSP_NN2OPT TSP_SWEEP2OPT")
group("BATCH_ILS",max_iterations=integer(None,"Dispatch perturbations; null=max(50,10*jobs)",auto=True),
      perturb_every=integer(20,"Shuffle the incumbent ordering after this many unsuccessful steps"))
group("QSAP_TS",max_iterations=integer(None,"Tabu steps; null=max(40,5*clients)",auto=True),
      tabu_tenure=integer(None,"Tabu tenure; null=max(3,floor(sqrt(clients)))",auto=True),
      pair_move_interval=integer(3,"Include paired reassignment every k iterations"),
      pair_samples=integer(100,"Maximum sampled paired reassignment moves per paired step"),
      search_fraction=fraction(.8,"Search share before full original-witness recovery"))
group("SUKP_TS",max_iterations=integer(None,"Tabu steps; null=max(40,5*items)",auto=True),
      tabu_tenure=integer(None,"Tabu tenure; null=max(3,floor(sqrt(items)))",auto=True),
      search_fraction=fraction(.8,"Search share before final verification"))
group("QSAP_CP GUB_CP SUKP_CP",relative_gap=GAP,solve_fraction=fraction(.8,"Native CP solve share before full original-witness recovery"))
group("GUB_LR",max_iterations=integer(None,"Lagrangian iterations; null=max(30,2*cover_rows)",auto=True),
      step_size=positive(1.,"Initial projected subgradient step"),
      step_decay=Parameter(float,.5,"Power of (iteration+1) in subgradient step decay",0,1),
      search_fraction=fraction(.75,"Lagrangian search/repair share of total budget"))
group("GUB_CORE",relative_gap=GAP,
      relaxation_fraction=fraction(.2,"Budget fraction for the full LP relaxation"),
      initial_core_fraction=fraction(.1,"Extra core fraction beyond positive LP support"),
      expansion_factor=Parameter(float,2.,"Multiplicative core expansion",exclusive_minimum=1,maximum=100),
      subproblem_time_s=positive(10.,"Maximum seconds per restricted core solve"),
      max_iterations=integer(1000,"Maximum core expansions"))
group("MWCS_CUT",relative_gap=GAP,max_iterations=integer(1000,"Maximum integer connectivity-separation rounds"),
      subproblem_time_s=positive(10.,"Maximum seconds per cut-model solve"),
      search_fraction=fraction(.85,"Cut-loop share before original flow-witness recovery"))
group("MWCS_LNS",max_restarts=integer(None,"Growth start nodes; null=all nodes",auto=True),
      search_fraction=fraction(.8,"Connected-growth search share before original-witness recovery"))
group("CLRP_TWOLEVEL CLRP_ALNS CLRP_ROUTEPOOL",relative_gap=GAP,
      outer_fraction=fraction(.25,"Budget fraction for depot/assignment initialization"),
      outer_time_cap_s=positive(20.,"Maximum seconds for the outer assignment solve"),
      two_opt=Parameter(bool,True,"Apply same-depot route 2-opt after construction"))
for uid in ('CLRP_ALNS','CLRP_ROUTEPOOL'):
    SCHEMAS[uid].update(
        max_iterations=integer(None,"ALNS iterations; null=max(50,5*customers)",auto=True),
        destroy_size=integer(None,"Customers removed per step; null=floor(sqrt(customers)), at least one",auto=True),
        search_fraction=fraction(.55 if uid=='CLRP_ROUTEPOOL' else .95,"Total budget share for ALNS pool generation/search"),
        temperature_fraction=fraction(.02,"Initial annealing temperature as a fraction of best cost"),
        cooling_steps=positive(20.,"Annealing temperature divisor uses 1+iteration/cooling_steps"),
        adaptation_rate=fraction(.1,"Operator weight exponential update rate"),
        repair_noise=Parameter(float,.01,"Randomized repair cost noise fraction",0,1))
group("HUB_SWAP",relative_gap=GAP,initial_fraction=fraction(.3,"Initial complete-model solve share"),
      subproblem_time_s=positive(5.,"Maximum seconds per hub/assignment neighborhood"),
      max_iterations=integer(1000,"Maximum pairs of hub and assignment neighborhoods"),
      stall_limit=integer(None,"Stale hub moves; null=max(4,nodes)",auto=True))
group("STPRBH_LNS",max_restarts=integer(None,"Tree growth restarts; null=max(20,nodes)",auto=True),
      rcl_size=integer(4,"Size of the randomized growth restricted candidate list"),
      search_fraction=fraction(.8,"Growth share before full original-witness recovery"))
group("CUT_POOL",relative_gap=GAP,random_orders=integer(None,"Random pattern filling orders; null=min(100,max(10,2*products))",auto=True),
      solve_fraction=fraction(.8,"Restricted pattern master solve share before recovery"))
group("CTRL_BLOCK",relative_gap=GAP,initial_fraction=fraction(.3,"Initial shared-scenario feasible solve share"),
      search_fraction=fraction(.8,"Total budget share for initialization and sequence search"),
      max_sweeps=integer(1000,"Maximum full mode-block/boundary search sweeps"))


def _model(tool):
    if tool not in SCHEMAS:raise ValueError('unknown tool: '+str(tool))
    fields={}
    for name,p in SCHEMAS[tool].items():
        kind=p.kind|None if p.auto else p.kind
        fields[name]=(kind,Field(default=p.default,description=p.description,ge=p.minimum,le=p.maximum,
                                 gt=p.exclusive_minimum,lt=p.exclusive_maximum))
    return create_model('Parameters_'+tool,__config__=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False),**fields)


MODELS={tool:_model(tool) for tool in SCHEMAS}


def parameter_schema(tool):
    from .method_ids import resolve_recipe_id
    tool=resolve_recipe_id(tool)
    return MODELS[tool].model_json_schema()


def resolve_parameters(tool,values=None,problem=None):
    from .method_ids import resolve_recipe_id
    tool=resolve_recipe_id(tool)
    if values is None:values={}
    resolved=MODELS[tool].model_validate(values).model_dump()
    if problem is None:return resolved
    d=problem.data
    for name,value in list(resolved.items()):
        if value is not None:continue
        n=d.get('n_clients',len(d.get('profits',[])))
        if name=='max_iterations':
            if tool=='BATCH_ILS':resolved[name]=max(50,10*len(d['jobs']))
            elif tool=='GUB_LR':resolved[name]=max(30,2*len(d['rows']))
            elif tool.startswith('CLRP'):resolved[name]=max(50,5*d['customers'])
            else:resolved[name]=max(40,5*n)
        elif name=='tabu_tenure':resolved[name]=max(3,int(math.sqrt(n)))
        elif name=='initial_radius':resolved[name]=max(1,min(20,sum(v['type']=='binary' for v in problem.ir['variables'])//10))
        elif name=='max_restarts':resolved[name]=max(20,d['n']) if tool=='STPRBH_LNS' else d['nodes']
        elif name=='destroy_size':resolved[name]=max(1,int(math.sqrt(d['customers'])))
        elif name=='stall_limit':resolved[name]=max(4,d['n'])
        elif name=='random_orders':resolved[name]=min(100,max(10,2*d['num_products']))
    if tool=='CTRL_BLOCK' and resolved['initial_fraction']>=resolved['search_fraction']:
        raise ValueError('initial_fraction must be smaller than search_fraction')
    if tool.startswith('CLRP') and 'search_fraction' in resolved and resolved['outer_fraction']>=resolved['search_fraction']:
        raise ValueError('outer_fraction must be smaller than search_fraction')
    binaries=sum(v['type']=='binary' for v in problem.ir['variables'])
    if 'initial_radius' in resolved and binaries and resolved['initial_radius']>binaries:
        raise ValueError('initial_radius exceeds the number of binary variables')
    if 'destroy_size' in resolved and resolved['destroy_size']>d['customers']:
        raise ValueError('destroy_size exceeds customer count')
    return resolved


def setting(deadline,name,default):
    """Legacy callers retain previous defaults; formal callers use closed schemas."""
    return getattr(deadline,'parameters',{}).get(name,default)
