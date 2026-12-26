"""Agent-facing explicit tool catalog and dispatch. No winner labels or routing."""
from dataclasses import asdict
from copy import deepcopy
import json
from pathlib import Path
import re

from .core import Deadline, NotApplicable, Problem, finish, finalize_return
from .parameters import resolve_parameters,setting
from .method_ids import resolve_recipe_id
from .pool import NATIVE_RECIPES, is_autonomous_session, native_cards


def catalog(*, include_legacy=False, include_native=False):
    """Default to the confirmed pool; historical IDs remain discoverable."""
    value = json.loads(Path(__file__).with_name("catalog.json").read_text())
    if include_legacy:
        return {**value, 'tools': value['tools'] + (native_cards() if include_native else [])}
    from .pool import definition
    pool = definition()
    registered = {c['id']: c for c in value['tools']}
    partition = {r['id'] for r in pool['recipes']} | set(pool['aliases']) | set(pool['excluded'])
    if partition != set(registered):
        raise ValueError('Benchmark pool and legacy registry differ')
    return {**value, 'pool_id': pool['pool_id'], 'solver_configuration_choice': False,
            'tools': [{**registered[r['id']], **r} for r in pool['recipes']]
                     + (native_cards() if include_native else [])}


def availability():
    from .external import runtime_availability
    return runtime_availability()


def _blocks(problem,tool,parameters=None):
    from .representations import source_names
    names=source_names(problem);blocks=[]
    if tool=="LOT_FO":
        N,T=problem.data["items"],problem.data["periods"]
        for i in range(N):blocks.append({names[f"setup_{i}_{t}"] for t in range(T)})
        width=(parameters or {}).get('window_periods',3)
        for t in range(T):blocks.append({names[f"setup_{i}_{s}"] for i in range(N) for s in range(t,min(T,t+width))})
    elif tool=="CUT_PATTERN_LNS":
        for j in range(problem.data["num_patterns"]):
            blocks.append({canonical for source,canonical in names.items() if source in (f"s[{j}]",f"z[{j}]") or re.fullmatch(rf"w_\d+_{j}_\d+",source)})
        blocks += [a|b for a,b in zip(blocks,blocks[1:])]
    elif tool=="SUKP_LNS":
        d=problem.data
        for i,S in enumerate(d["sets"]):
            items={k for k,R in enumerate(d["sets"]) if set(S)&set(R)}|{i}
            elements=set().union(*(set(d["sets"][k]) for k in items))
            blocks.append({names[f"x_{k}"] for k in items}|{names[f"e_{j}"] for j in elements})
    return blocks


def run(tool,problem,*,time_s=60,memory_mb=4096,seed=None,parameters=None,_deadline=None,_prepared=None,task=None):
    """Execute one explicitly selected tool; never start a batch or LLM call.

    The existing process-tree guard must surround production/research calls.
    This in-process entry point is also usable for small development controls.
    A source checker is required for source acceptance; matrix-only results are
    always labeled with accepted=False. Optional engines never fall back.
    """
    tool=resolve_recipe_id(tool)
    if not isinstance(problem,Problem):raise TypeError("problem must be a toolchains.Problem")
    entries={c["id"]:c for c in catalog(include_legacy=True,include_native=True)["tools"]}
    if tool not in entries:raise ValueError("unknown tool: "+tool)
    requested=dict(parameters or {})
    if seed is not None:
        if 'seed' in requested and requested['seed']!=seed:raise ValueError('conflicting seed argument and parameter')
        requested['seed']=seed
    deadline=_deadline or Deadline(time_s,memory_mb=memory_mb,seed=requested.get('seed',0))
    deadline.attach(problem)
    try:deadline.parameters=resolve_parameters(tool,requested,problem)
    except Exception as exc:return finish(tool,problem,deadline,status='invalid_parameters',errors=[str(exc)])
    deadline.seed=deadline.parameters['seed']
    from .tasks import TaskContract,TaskSatisfied,configure,finish_receipt
    if task is not None:
        task=task if isinstance(task,TaskContract) else TaskContract.model_validate(task)
        configure(deadline,problem,task,tool)
        if task.kind=='C' and 'relative_gap' in deadline.parameters:
            solver_gap=requested.get('relative_gap',task.relative_gap)
            if not is_autonomous_session(getattr(deadline._root, 'session', None)):
                solver_gap=min(task.relative_gap,solver_gap)
            deadline.parameters['relative_gap']=solver_gap
    card=entries[tool]
    universal=tool.startswith('U') and tool!='U10'
    if problem.family not in card["families"] and not universal:
        return finish(tool,problem,deadline,status="not_applicable",errors=["unsupported_family:"+problem.family])
    if (problem.metadata.get('semantic_scope') == 'original_native_decision_replay') != (tool in NATIVE_RECIPES):
        return finish(tool,problem,deadline,status='not_applicable',errors=['incompatible_reference_representation'])
    try:
        from . import general,external,representations,batching,selection,network,location_routing,planning
        if tool in NATIVE_RECIPES:
            from .procedures import run as run_native
            result=run_native(problem,deadline,tool)
        elif tool in {"U01","U02","U03","U04","U05","U06","U07"}:
            result=general.direct(problem,deadline,tool)
        elif tool in {"U08","U09","LOT_FO","CUT_PATTERN_LNS","SUKP_LNS"}:
            result=general.neighborhood(problem,deadline,tool,local_branch=tool=="U08",blocks=_blocks(problem,tool,deadline.parameters) or None)
        elif tool in {"U10","QSAP_QIP"}:result=representations.native(problem,deadline,tool)
        elif tool in {"U11","LOT_BEND","HUB_BEND","CTRL_DECOMP","CUT_LBBD"}:
            result=general.benders(problem,deadline,tool,logic=tool=="CUT_LBBD")
        elif tool in {"U12","U13"}:
            result=external.minizinc(problem,deadline,tool,prepared_model=(_prepared or {}).get('minizinc'))
        elif tool=="U14":result=external.gcg(problem,deadline,tool)
        elif tool=="U15":result=external.gurobi(problem,deadline,tool)
        else:
            fn={"LOT_EXT":representations.lot_extended,"BATCH_CP":batching.cp_batch,
                "BATCH_SLOT":batching.slot_batch,"BATCH_ILS":batching.ils_batch,
                "QSAP_TS":selection.qsap_tabu,"QSAP_CP":selection.native_cp,
                "GUB_CP":selection.native_cp,"SUKP_CP":selection.native_cp,
                "SUKP_TS":selection.sukp_tabu,"GUB_LR":selection.gub_relaxation,
                "GUB_CORE":selection.gub_core,"MWCS_CUT":network.mwcs_cut,
                "MWCS_LNS":network.mwcs_search,"STPRBH_LAYER":representations.stprbh_layered,
                "STPRBH_LNS":network.stprbh_search,"HUB_SWAP":network.hub_swap,
                "CLRP_TWOLEVEL":location_routing.two_level,"CLRP_ALNS":location_routing.alns,
                "CLRP_ROUTEPOOL":location_routing.route_pool,"CUT_POOL":planning.pattern_pool,
                "CTRL_BLOCK":planning.control_blocks,"CTRL_AUTOMATON":planning.control_automaton}[tool]
            result=fn(problem,deadline,tool)
    except TaskSatisfied:
        state=deadline._root.task_state
        bound=state['bound']['value']*problem.objective_scale if state['bound'] else None
        result=finish(tool,problem,deadline,state['stop_values'],status='feasible',bound=bound,
                      receipt={'task_stop':'first_original_verified' if task.kind=='F' else 'original_gap_target_met'})
    except NotApplicable as exc:
        result=finish(tool,problem,deadline,status="not_applicable",errors=[str(exc)])
    except Exception as exc:
        # Preserve a terminal record rather than silently switching tools or
        # hiding unsupported libraries behind a successful substitute call.
        result=finish(tool,problem,deadline,status="not_applicable" if hasattr(exc,'reason_code') else "backend_error",
                      errors=[f"{type(exc).__name__}: {exc}"])
    result.receipt.update(priority=card["priority"],independent_method=card["independent_method"],
                          implementation_version="tool-pool-v2")
    if getattr(deadline._root,'initial_incumbent_ref',None):
        from .transfer import receipt
        result.receipt['initial_incumbent']=receipt(deadline)
        result.receipt['execution_extension']='session-initial-incumbent-v1'
    return finish_receipt(finalize_return(result,deadline),problem,deadline)
