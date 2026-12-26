"""Task overlays for the registered recipes; original feasibility is immutable.

Bounds here are numerical solver evidence, never independently checked proofs.
Restricted subproblem bounds must never enter the original-model bound ledger.
"""
from copy import deepcopy
import hashlib
import json
import math
from typing import Literal

from pydantic import Field
from .input_schema import DataModel
from .pool import is_autonomous_session


class TaskContract(DataModel):
    kind: Literal['F', 'Q', 'C'] = 'Q'
    relative_gap: float = Field(default=.0001, ge=0, lt=1)
    absolute_gap: float = Field(default=1e-6, ge=0)
    evidence_standard: Literal['solver_reported'] = 'solver_reported'


class TaskSatisfied(Exception):
    """Internal early return after a complete original witness was verified."""


def model_digest(problem):
    return hashlib.sha256(json.dumps(problem.ir,sort_keys=True,separators=(',',':'),
                                    allow_nan=False).encode()).hexdigest()


def capability(tool):
    domain_first = {
        'CPMP_ASTAR':'first_legal_move_sequence_replayed_when_discovered',
        'CPMP_GREEDY':'first_legal_move_sequence_replayed_when_discovered',
        'TSP_NN2OPT':'first_complete_tour_after_nearest_neighbor',
        'TSP_SWEEP2OPT':'first_complete_tour_after_angular_sweep',
        'LOT_EXT':'exact_extended_model_first_solution_then_original_projection',
        'LOT_FO':'initial_full_model_first_verified_solution',
        'MWCS_CUT':'first_connected_cut_candidate_then_original_recovery',
        'MWCS_LNS':'initial_connected_singleton_then_original_recovery',
        'BATCH_CP':'native_CP_first_solution_then_original_schedule_encoding',
        'BATCH_SLOT':'slot_model_first_solution_then_original_schedule_encoding',
        'BATCH_ILS':'initial_complete_dispatch_before_order_search',
        'QSAP_CP':'native_CP_first_solution_then_original_recovery',
        'QSAP_TS':'initial_greedy_assignment_before_tabu_search',
        'CUT_LBBD':'first_integer_master_with_original_feasible_recourse',
        'CUT_PATTERN_LNS':'initial_full_model_first_verified_solution',
        'CLRP_TWOLEVEL':'first_complete_capacity_routes_before_2opt',
        'CLRP_ALNS':'first_complete_capacity_routes_before_destroy_repair',
        'GUB_CP':'native_CP_first_solution_then_original_recovery',
        'GUB_LR':'first_cover_repair_before_cost_pruning',
        'GUB_CORE':'first_original_integral_LP_or_core_candidate',
        'HUB_SWAP':'initial_full_model_first_verified_solution',
        'STPRBH_LAYER':'layered_model_first_solution_then_original_recovery',
        'STPRBH_LNS':'initial_root_only_tree_before_growth',
        'SUKP_CP':'native_CP_first_solution_then_original_recovery',
        'SUKP_TS':'initial_empty_union_before_greedy_and_tabu_search',
        'SUKP_LNS':'initial_full_model_first_verified_solution',
        'CTRL_BLOCK':'initial_full_model_first_verified_solution',
        'CTRL_AUTOMATON':'automaton_first_solution_then_original_projection',
    }
    domain_bound = {
        **{uid:'exact_alternative_model_global_bound' for uid in
           ('LOT_EXT','BATCH_CP','BATCH_SLOT','QSAP_CP','GUB_CP','STPRBH_LAYER','SUKP_CP','CTRL_AUTOMATON')},
        **{uid:'initial_full_model_bound_only; restricted bounds excluded' for uid in
           ('LOT_FO','CUT_PATTERN_LNS','SUKP_LNS','HUB_SWAP','CTRL_BLOCK')},
        'MWCS_CUT':'valid_connectivity_cut_master_global_bound',
        'CUT_LBBD':'finite_logic_master_bound_with_valid_original_recourse',
        'GUB_CORE':'complete_LP_relaxation_bound_and_unrestricted_final_core_bound_only',
    }
    if tool in domain_first:
        return {'F':True,'Q':True,'C':tool in domain_bound,
            'F_stop_mechanism':domain_first[tool],
            'C_bound_mechanism':domain_bound.get(tool,'no_reviewed_engine_reported_original_global_bound'),
            'C_evidence_standard':'solver_reported','C_target_attainment_guaranteed':False,
            'requires_instance_and_runtime_preflight':True,'independent_exact_proof_supported':False}
    if tool not in {'U%02d'%i for i in range(1,15)}:
        return {'F':False,'Q':True,'C':False,'reason':'task overlays not reviewed for this legacy ID'}
    first = ('feasibility_objective' if tool=='U03' else 'satisfaction_model' if tool in {'U12','U13'}
             else 'first_improving_native_solution' if tool=='U02'
             else 'stop_after_first_solution' if tool=='U05' else 'native_solution_limit_then_original_verification')
    proof = ('initial_full_model_bound_only; restricted bounds excluded' if tool in {'U08','U09'}
             else 'validated_LP_duals_and_relaxed_master_bound' if tool=='U11'
             else 'exact_conversion_terminal_optimality_only' if tool in {'U12','U13'}
             else 'exact_alternative_model_global_bound' if tool=='U10'
             else 'original_full_model_global_bound')
    return {'F':True,'Q':True,'C':True,'F_stop_mechanism':first,'C_bound_mechanism':proof,
            'C_evidence_standard':'solver_reported','C_target_attainment_guaranteed':False,
            'requires_instance_and_runtime_preflight':True,'independent_exact_proof_supported':False}


def autonomous_stage_task(tool, episode_task):
    """A primal-only stage can contribute an incumbent to a certification task."""
    if episode_task.kind == 'C' and not capability(tool)['C']:
        return episode_task.model_copy(update={'kind': 'Q'})
    return episode_task


def allowed_bound_scopes(tool):
    """Reviewed recipe/scope pairs, in the original objective's units.

    Equivalent models and valid master relaxations have global bounds too.
    Restricted cores, neighborhoods and incomplete pattern pools do not.
    Unknown and F/Q-only recipes fail closed rather than inheriting a scope.
    """
    if tool in {'U10','LOT_EXT','BATCH_CP','BATCH_SLOT','QSAP_CP','GUB_CP',
                'STPRBH_LAYER','SUKP_CP','CTRL_AUTOMATON'}:
        return frozenset({'exact_equivalent'})
    if tool in {'U11','MWCS_CUT','CUT_LBBD'}:
        return frozenset({'valid_master_relaxation'})
    if tool in {'U12','U13'}:
        return frozenset({'terminal_exact_conversion'})
    if tool=='GUB_CORE':
        return frozenset({'valid_master_relaxation','full_original'})
    if tool in {'U01','U02','U03','U04','U05','U06','U07','U08','U09','U14',
                'LOT_FO','CUT_PATTERN_LNS','SUKP_LNS','HUB_SWAP','CTRL_BLOCK'}:
        return frozenset({'full_original'})
    return frozenset()


def configure(deadline, problem, task, tool):
    root=deadline._root
    root.task=task
    root.task_state={'tool':tool,'original_ir_sha256':model_digest(problem),
                     'first_verified_s':None,'stop_requested':False,'bound':None,
                     'bound_events':[],'capability':capability(tool)}
    if not capability(tool)[task.kind]:
        raise ValueError('task not supported by reviewed recipe')


def active(deadline,kind=None):
    task=getattr(deadline._root,'task',None)
    return bool(task is not None and (kind is None or task.kind==kind))


def record_bound(problem, deadline, value, *, scope, engine, origin):
    if not active(deadline) or value is None:return
    if type(value) not in (int,float) or not math.isfinite(value):return
    if scope not in {'full_original','exact_equivalent','valid_master_relaxation','terminal_exact_conversion'}:
        raise ValueError('Unreviewed global bound scope')
    state=deadline._root.task_state
    if (is_autonomous_session(getattr(deadline._root, 'session', None))
            and scope not in allowed_bound_scopes(state['tool'])):
        return
    value=float(value)/problem.objective_scale
    old=state['bound']
    better=old is None or (value>old['value'] if problem.ir['objective']['sense']=='min' else value<old['value'])
    event={'value':value,'units':'original_objective','scope':scope,'engine':engine,'origin':origin,
           'evidence_standard':'solver_reported','original_ir_sha256':state['original_ir_sha256'],
           'at_s':deadline.elapsed,'independently_verified':False}
    state['bound_events'].append(event)
    if better:state['bound']=event
    if better:
        # An independent existing global-bound event is useful even before a
        # new incumbent exists. Publish it only in the explicitly enabled
        # session channel; displayed/restricted bounds never enter this file.
        from . import telemetry
        if telemetry.enabled() and scope in allowed_bound_scopes(state['tool']):
            try:
                import os
                from pathlib import Path
                from .artifacts import write_json
                folder=Path(os.environ['ORPICK_TOOL_ARTIFACT_DIR'])
                entry=json.loads((folder/'ENTRY.json').read_bytes())
                write_json(folder/'LATEST_BOUND.json', {
                    'schema':'original-global-bound-v1',
                    **{k:entry[k] for k in ('call_sha256','plan_sha256')},
                    'original_ir_sha256':state['original_ir_sha256'],
                    'bound_evidence':deepcopy(event)})
            except Exception as exc:
                from ..core.diagnostics import emit
                emit('bound_observation_write_error',error_type=type(exc).__name__)
        if not active(deadline, 'Q'):
            # A new bound does not change Q's already verified primal. Its
            # independent bound channel above remains available to Session.
            from .checkpoints import save_verified_checkpoint
            save_verified_checkpoint(problem,deadline)


def gap_check(objective,bound,sense,task):
    """An explicit common gap convention, including zero and negative objectives."""
    if not all(type(v) in (int,float) and math.isfinite(v) for v in [objective,bound]):
        return {'met':False,'reason':'missing_finite_original_global_bound'}
    if sense not in {'min','max'}:raise ValueError('Invalid objective sense')
    delta=objective-bound if sense=='min' else bound-objective
    roundoff=False
    if delta<0:
        # Independently accumulated floating objectives may straddle one ULP.
        # Keep that residual as a positive gap; never turn it into exact zero.
        # Zero objectives and larger inversions retain the strict rejection.
        neighbor=math.nextafter(objective,math.inf if sense=='min' else -math.inf)
        if objective!=0 and bound==neighbor:
            delta=-delta
            roundoff=True
        else:
            return {'met':False,'reason':'inconsistent_global_bound_direction'}
    relative=delta/abs(objective) if objective!=0 else 0. if delta==0 else None
    absolute_met=delta<=task.absolute_gap
    relative_met=relative is not None and relative<=task.relative_gap
    return {'met':bool(absolute_met or relative_met),'absolute_gap':delta,'relative_gap':relative,
            'target_relative_gap':task.relative_gap,'target_absolute_gap':task.absolute_gap,
            'reason':'absolute_gap_met' if absolute_met else 'relative_gap_met' if relative_met else 'gap_target_not_met',
            'one_ulp_direction_roundoff':roundoff,
            'definition':'directional original primal-dual difference / abs(original primal); one-ULP inversion kept as positive gap; absolute alternative'}


def select_c_bound(objective, sense, task, candidates):
    """Choose the tightest direction-compatible certificate for the verified primal."""
    def rank(candidate):
        value = candidate['evidence']['value']
        gap = gap_check(objective, value, sense, task)
        # Preserve the strongest raw bound for diagnostics when none is compatible.
        strength = -value if sense == 'min' else value
        return (gap.get('absolute_gap', math.inf), gap.get('one_ulp_direction_roundoff', False), strength)

    return min(candidates, key=rank, default=None)


def observe_verified(problem,deadline,values,check):
    if not active(deadline) or not check.get('accepted'):return
    root=deadline._root;state=root.task_state
    if state['first_verified_s'] is None:state['first_verified_s']=deadline.elapsed
    if state['stop_requested']:return
    satisfied=root.task.kind=='F'
    if root.task.kind=='C' and state['bound'] is not None:
        satisfied=gap_check(check['objective']/problem.objective_scale,state['bound']['value'],
                            problem.ir['objective']['sense'],root.task)['met']
    if satisfied:
        # Keep the witness even for non-JSON development Problems. The caller
        # catches this within this one invocation; it is not a reusable cache.
        state['stop_values']=dict(values);state['stop_check']=deepcopy(check)
        state['stop_requested']=True
        raise TaskSatisfied()


def finish_receipt(result,problem,deadline):
    if not active(deadline):return result
    root=deadline._root;state=root.task_state;task=root.task
    evidence=deepcopy(state['bound'])
    # A terminal exact CP conversion can prove the original objective only
    # after complete original-variable recovery and acceptance.
    if (state['tool'] in {'U12','U13'} and task.kind=='C' and result.status=='optimal'
            and result.assignment is not None and result.verification.get('accepted')):
        record_bound(problem,deadline,result.objective*problem.objective_scale,
                     scope='terminal_exact_conversion',engine=state['tool'],origin='complete optimality marker, exit 0, exact integer conversion')
        evidence=deepcopy(state['bound'])
    primal=bool(result.assignment is not None and result.verification.get('accepted'))
    gap=gap_check(result.objective,evidence['value'] if evidence else None,
                  problem.ir['objective']['sense'],task)
    if task.kind=='C' or is_autonomous_session(getattr(root, 'session', None)):
        result.bound=evidence['value'] if evidence else None
    result.receipt['task_contract']={'tool':state['tool'],'request':task.model_dump(),'capability':state['capability'],
        'first_original_verified_s':state['first_verified_s'],'early_stop_requested':state['stop_requested'],
        'original_ir_sha256':state['original_ir_sha256'],'bound_evidence':evidence,
        'gap_check':gap,'primal_valid':primal,
        'requirement_met_inside_tool':bool(primal and (task.kind!='C' or gap['met'])),
        'delivery_time_requires_outer_publication':True,'independently_verified_optimality':False}
    return result


def validate_lp_duals(result, cost, A_ub, b_ub, A_eq, b_eq, bounds):
    """Numerical primal/dual validation before C-mode Benders uses a cut.

    Row dual signs, bound dual signs, stationarity, finite dual objective and
    primal/dual agreement are checked. This is numerical, not rational proof.
    """
    import numpy as np
    c=np.asarray(cost,float);yu=np.asarray(result.ineqlin.marginals,float)
    ye=np.asarray(result.eqlin.marginals,float);lo=np.asarray(result.lower.marginals,float)
    hi=np.asarray(result.upper.marginals,float)
    arrays=[c,yu,ye,lo,hi,np.asarray(result.x,float)]
    if not all(np.isfinite(a).all() for a in arrays):raise ValueError('Nonfinite LP dual evidence')
    tol=1e-7
    if (yu>tol).any() or (lo<-tol).any() or (hi>tol).any():raise ValueError('LP dual sign mismatch')
    # Use the checked signs, rather than allowing a tiny wrong-sign multiplier
    # to silently produce an invalid cut.
    if (yu>0).any() or (lo<0).any() or (hi>0).any():raise ValueError('LP dual sign not conservative')
    residual=c-lo-hi
    dual=0.
    if len(yu):residual=residual-A_ub.T@yu;dual+=float(np.dot(b_ub,yu))
    if len(ye):residual=residual-A_eq.T@ye;dual+=float(np.dot(b_eq,ye))
    for i,(lb,ub) in enumerate(bounds):
        if lo[i]!=0:
            if lb is None:raise ValueError('Nonzero lower dual on infinite bound')
            dual+=lb*lo[i]
        if hi[i]!=0:
            if ub is None:raise ValueError('Nonzero upper dual on infinite bound')
            dual+=ub*hi[i]
    stationarity=float(np.max(np.abs(residual),initial=0.))
    scale=max(1.,abs(float(result.fun)),abs(dual))
    if stationarity>tol or abs(float(result.fun)-dual)>tol*scale:
        raise ValueError('LP primal-dual consistency failed')
    # Move tiny wrong-direction reduced costs into the feasible dual domain.
    # Scaling ALL multipliers preserves their signs; the gradient must use the
    # same repaired row multipliers. Zero-cost unbounded directions still fail.
    dual_scaling=1.
    def unsupported():
        return [i for i,(lb,ub) in enumerate(bounds)
                if residual[i]!=0 and (lb if residual[i]>0 else ub) is None]
    for _ in range(8):
        unsafe=unsupported()
        if not unsafe:break
        if any(c[i]*residual[i]>=0 for i in unsafe):
            raise ValueError('LP dual residual on unbounded domain')
        factor=float(np.nextafter(min(c[i]/(c[i]-residual[i]) for i in unsafe),0.))
        if not 0<factor<1:raise ValueError('LP dual residual on unbounded domain')
        yu,ye,lo,hi=(a*factor for a in (yu,ye,lo,hi));dual_scaling*=factor;dual*=factor
        residual=c-lo-hi
        if len(yu):residual=residual-A_ub.T@yu
        if len(ye):residual=residual-A_eq.T@ye
    stationarity=float(np.max(np.abs(residual),initial=0.))
    if stationarity>tol or abs(float(result.fun)-dual)>tol*scale:
        raise ValueError('LP primal-dual consistency failed after conservative scaling')
    # A dual residual on an unbounded variable cannot be bounded safely.
    # On finite domains, explicitly subtract its worst possible error.
    correction=0.
    for i,(lb,ub) in enumerate(bounds):
        r=float(residual[i])
        if r==0:continue
        endpoint=lb if r>0 else ub
        if endpoint is None:raise ValueError('LP dual residual on unbounded domain')
        correction+=r*endpoint
    safe_dual=float(dual+correction)
    result.ineqlin.marginals=yu;result.eqlin.marginals=ye
    result.lower.marginals=lo;result.upper.marginals=hi
    return {'dual_objective':safe_dual,'stationarity_residual':stationarity,
            'primal_dual_difference':float(result.fun)-safe_dual,'dual_scaling':dual_scaling,'checked':True}
