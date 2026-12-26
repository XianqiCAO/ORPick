"""Tool contract independent of how a Router chooses/exposes registered tools."""
from dataclasses import asdict
import importlib.metadata
import importlib.util
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Literal

from pydantic import Field,field_validator

from .core import Deadline,NotApplicable,Problem,SB,ToolResult,finish,finalize_return
from .input_schema import DataModel,InstanceInput,INPUT_MODELS
from .inputs import prepare_instance,input_schemas
from .parameters import parameter_schema,resolve_parameters
from .registry import catalog,run
from .runtime import resolve_executable
from .tasks import TaskContract,capability
from .pool import AUTONOMOUS_CONTRACT,NATIVE_RECIPES,POOL_ID,definition,fixed_parameters,is_autonomous_session,require_recipe
from .method_ids import METHOD_ID_SCHEME,method_recipe_id,resolve_recipe_id
from ..core.diagnostics import emit


class CallBudget(DataModel):
    time_s:float=Field(default=60.,gt=0)
    memory_mb:float=Field(default=4096.,ge=1)


class SharedExecutionClock(DataModel):
    policy:Literal['shared_global_deadline_v1']='shared_global_deadline_v1'
    hard_end_monotonic_s:float=Field(gt=0)


class ToolCall(DataModel):
    schema_version:Literal['orpick-tool-call-v1']='orpick-tool-call-v1'
    tool_id:str
    pool_id:Literal['orpick-benchmark-v1']|None=None
    instance:dict
    parameters:dict=Field(default_factory=dict)
    budget:CallBudget=Field(default_factory=CallBudget)
    task:TaskContract|None=None
    execution:SharedExecutionClock|None=None
    session:dict|None=None
    initial_incumbent_ref:dict|None=None

    @field_validator('tool_id',mode='before')
    @classmethod
    def resolve_method_id(cls,value):
        return resolve_recipe_id(value)


def describe(tool_ids=None,*,include_legacy=False,include_native=False):
    """Discovery only; a future Router can request a subset without execution."""
    cards=catalog(include_legacy=include_legacy,include_native=include_native)['tools'];known={c['id'] for c in cards}
    if tool_ids is not None:
        if not isinstance(tool_ids,(list,tuple)):raise ValueError('unknown tool in requested discovery subset')
        tool_ids=[resolve_recipe_id(uid) for uid in tool_ids]
        if set(tool_ids)-known:raise ValueError('unknown tool in requested discovery subset')
    result=[]
    for card in cards:
        if tool_ids is not None and card['id'] not in tool_ids:continue
        universal=card['id'].startswith('U') and card['id']!='U10'
        result.append({**card,'method_id':method_recipe_id(card['id']),
                       'interface_version':'orpick-tool-call-v1',
                       'task_capability':capability(card['id']),
                       'input_families':([family for family in INPUT_MODELS if family not in {'cpmp','tsp'}]
                                         if universal else card['families']),
                       'parameter_schema':parameter_schema(card['id']),
                       'requires_agent_code_adaptation':False,
                       'selection_policy':'explicit_legacy' if include_legacy else POOL_ID})
    return result


def contract_schema():
    return {'call':ToolCall.model_json_schema(),'instance_envelope':InstanceInput.model_json_schema(),
            'input_data':input_schemas(),'tools':describe(),'benchmark_pool':definition(),
            'units':'ToolResult.objective and bound use original business units',
            'time':'Observation.t includes input validation/build, preflight, execution, recovery and verification',
            'hard_resource_guard':'existing cpu8 process-tree time/memory guard required for production'}


def _minizinc_metadata(engine, backend, timeout_s,*,shared_clock=False):
    """One unchanged, bounded probe; retain failure evidence without retrying."""
    from ..core.diagnostics import native_log_paths
    started=time.monotonic()
    probe=dict(timeout_s=timeout_s if shared_clock else min(5.,timeout_s),optimizer_calls=0)
    stdout=stderr=b''
    available=False
    metadata_unavailable=False
    emit('runtime_metadata_probe_start',timeout_s=probe['timeout_s'])
    try:
        result=subprocess.run([engine,'--solvers-json'],capture_output=True,text=True,
                              timeout=probe['timeout_s'],check=False)
        stdout,stderr=result.stdout,result.stderr
        probe['returncode']=result.returncode
        installed=json.loads(result.stdout)
        if not isinstance(installed,list) or not all(isinstance(s,dict) for s in installed):
            raise ValueError('solver metadata must be an array of objects')
        available=not result.returncode and any(
            backend in str(s.get('id','')).lower() or backend in str(s.get('name','')).lower()
            for s in installed)
        probe['outcome']='available' if available else 'nonzero_exit' if result.returncode else 'backend_absent'
    except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
        metadata_unavailable=True
        probe.update(outcome='timeout' if isinstance(exc,subprocess.TimeoutExpired) else
                     'os_error' if isinstance(exc,OSError) else 'invalid_metadata',
                     exception_type=type(exc).__name__,errno=getattr(exc,'errno',None))
        if isinstance(exc,subprocess.TimeoutExpired):
            stdout,stderr=exc.stdout or b'',exc.stderr or b''
    probe['elapsed_s']=time.monotonic()-started
    paths=native_log_paths()
    for index,(name,payload) in enumerate([('stdout',stdout),('stderr',stderr)]):
        data=payload.encode() if isinstance(payload,str) else payload
        evidence=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        if paths:
            paths[index].write_bytes(data)
            evidence['path']=paths[index].name
        probe[name]=evidence
    emit('runtime_metadata_probe_end',outcome=probe['outcome'],elapsed_s=probe['elapsed_s'])
    return available,metadata_unavailable,probe


def runtime_check(tool,problem=None,*,timeout_s=5.,shared_clock=False):
    """Read dependency/engine metadata only; never optimize or check out a license."""
    modules=['pyscipopt']
    if tool in {'U05','BATCH_CP'}:modules=['ortools']
    elif tool=='U02':modules=['highspy']
    elif tool=='U03':modules=['ortools']
    elif tool=='U15':modules=['gurobipy']
    elif tool in {'GUB_LR','SUKP_TS','BATCH_ILS'}:modules=[]
    elif tool in NATIVE_RECIPES:modules=[]
    elif tool in {'QSAP_CP','GUB_CP','SUKP_CP'}:modules+=['ortools']
    elif tool in {'U11','LOT_BEND','HUB_BEND','CTRL_DECOMP','CUT_LBBD'}:modules+=['scipy']
    elif tool in {'U12','U13'}:modules=['pyscipopt'] if problem and problem.family=='qsap' else []
    missing=[];versions={};warnings=[]
    for name in modules:
        if importlib.util.find_spec(name) is None:missing.append(name)
        else:
            try:versions[name]=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:versions[name]=None
    engine=None;metadata_probe=None
    if tool in {'U12','U13'}:
        engine=resolve_executable('minizinc');backend='chuffed' if tool=='U12' else 'gecode'
        if engine is None:missing.append('minizinc+'+backend)
        else:
            available,unavailable,metadata_probe=_minizinc_metadata(engine,backend,timeout_s,shared_clock=shared_clock)
            if unavailable:missing.append('minizinc solver metadata unavailable')
            elif not available:missing.append('minizinc backend:'+backend)
    if tool=='U14':
        engine=resolve_executable('gcg')
        if engine is None:missing.append('gcg')
        warnings.append('useful decomposition is instance dependent; detection is performed only during execution')
    if tool=='U03':
        try:
            from ..datasets.source_tasks.frontier_scale.cbc_backend import _deadline_bridge
            _deadline_bridge()  # Checks symbols/version; never calls the setter.
        except Exception as exc:missing.append('cpu8-native-budget-v5:'+str(exc))
    if tool=='U15':warnings.append('license availability is checked by the native engine only when execution starts')
    return dict(available=not missing,missing=missing,module_versions=versions,executable=engine,
                evidence='dependency and backend metadata; no optimization performed',warnings=warnings,
                actual_instance_success_guaranteed=False,license_checked=False,
                **({'metadata_probe':metadata_probe} if metadata_probe is not None else {}))


def _structure(tool,problem,*,prepared=None):
    if tool in NATIVE_RECIPES:
        if problem.family != NATIVE_RECIPES[tool][0]:
            raise NotApplicable('unsupported_family:'+problem.family)
        return dict(semantic_scope='original_native_decision_replay', representation_checked=True)
    if problem.family in {'cpmp','tsp'}:raise NotApplicable('native_decision_representation_required')
    card=next(c for c in catalog(include_legacy=True)['tools'] if c['id']==tool)
    universal=tool.startswith('U') and tool!='U10'
    if not universal and problem.family not in card['families']:raise NotApplicable('unsupported_family:'+problem.family)
    n=SB.validate_ir(problem.ir);variables=n['variables'];conditions=[]
    # All public domain frontends produce complete linear mathematical models.
    from .external import _linear_only
    _linear_only(n)
    if tool=='U02':
        from ..datasets.source_tasks.frontier_scale.highs_sparse import arrays_from_ir,_SMALL,_LARGE
        arrays=arrays_from_ir(problem.ir).arrays
        if any(0<abs(c)<_SMALL or abs(c)>=_LARGE for c in arrays['coefficients']):raise NotApplicable('HiGHS original row coefficient outside supported non-dropping range')
    if tool=='U03':
        from ..datasets.source_tasks.frontier_scale.cbc_backend import _linear_ir
        _linear_ir(problem.ir)
    if tool in {'U05','BATCH_CP','GUB_CP','SUKP_CP','QSAP_CP'}:
        from ..datasets.source_tasks.frontier_scale.cp_sat_backend import preflight
        candidate=problem.ir
        if tool=='QSAP_CP':
            from .representations import qsap_ir
            candidate=qsap_ir(problem.data,quadratic=False)
        check=preflight(candidate)
        if not check['applicable']:raise NotApplicable(check['reason_code']+':'+str(check['reason']))
    if tool in {'U12','U13'}:
        from .external import minizinc_model
        candidate=problem.ir
        if problem.family=='qsap':
            from .representations import qsap_ir
            candidate=qsap_ir(problem.data,quadratic=False)
        converted=minizinc_model(candidate)  # Independent range gate; no compiler.
        if prepared is not None:prepared['minizinc']=converted
    if tool in {'U08','U09','LOT_FO','CUT_PATTERN_LNS','SUKP_LNS'}:
        if not any(v['type']!='continuous' for v in variables.values()):raise NotApplicable('no_integer_decisions')
        if tool=='U08' and not any(v['type']=='binary' for v in variables.values()):raise NotApplicable('no_binary_decisions')
        conditions.append('complete feasible seed must be found internally within the same budget')
    if tool in {'U11','LOT_BEND','HUB_BEND','CTRL_DECOMP','CUT_LBBD'}:
        from .general import _split
        ir,x,y=_split(problem);e=ir['objective']['expression'];sign=1 if ir['objective']['sense']=='min' else -1
        for name,v in y.items():
            c=sign*e['linear'].get(name,0)
            if c and v['lb' if c>0 else 'ub'] is None:raise NotApplicable('unproved_finite_recourse_lower_bound:'+name)
        if tool=='CUT_LBBD':
            if any(e['linear'].get(name,0) for name in y):raise NotApplicable('logic_recource_objective_must_be_zero')
            if any(v['lb'] is None or v['ub'] is None for v in x.values()):raise NotApplicable('logic_master_domain_must_be_finite')
    if tool=='U10' or tool=='QSAP_QIP':
        from .representations import qsap_ir,cut_ir,control_native
        alternate={'qsap':lambda:qsap_ir(problem.data),'cut':lambda:cut_ir(problem.data),'control':lambda:control_native(problem)}[problem.family]()
        SB.validate_ir(alternate)
    if tool=='CTRL_AUTOMATON':
        scenes=problem.data['scenarios']
        if len({s['minimum_dwell'] for s in scenes})!=1:raise NotApplicable('automaton_requires_shared_minimum_dwell')
    return dict(variables=len(variables),constraints=len(n['constraints']),conditions=conditions,
                semantic_scope=problem.metadata.get('semantic_scope','declared_domain_structure'),
                representation_checked=True)


def _parse(request):
    value=ToolCall.model_validate_json(json.dumps(request,allow_nan=False))
    if value.tool_id not in {c['id'] for c in catalog(include_legacy=True,include_native=True)['tools']}:raise ValueError('unknown_tool:'+value.tool_id)
    if value.pool_id is not None:
        require_recipe(value.tool_id)
        if value.task is None:raise ValueError('benchmark_task_required')
    if value.initial_incumbent_ref is not None and value.session is None:
        raise ValueError('initial_incumbent_requires_session_protocol')
    version=(value.session or {}).get('mode_contract_version')
    if version is not None:
        if version not in ('orpick-modes-v1', AUTONOMOUS_CONTRACT):
            raise ValueError('unsupported_session_mode_contract')
        if version==AUTONOMOUS_CONTRACT and (value.pool_id!=POOL_ID or value.execution is None):
            raise ValueError('autonomous_stage_requires_benchmark_pool_and_shared_deadline')
    return value


def _inspect(request,*,check_runtime=True,started=None,prepared=None,delivery_end=None):
    result=dict(interface_version='orpick-tool-call-v1',input_valid=False,parameters_valid=False,
                applicable=False,runtime_available=None,ready=False,issues=[],solver_calls=0)
    problem=None;call=None
    try:call=_parse(request)
    except Exception as exc:result['issues'].append(dict(stage='request',code='invalid_request',message=str(exc)));return result,None,None
    result['tool_id']=call.tool_id;result['budget']=call.budget.model_dump()
    if call.pool_id is not None:result['pool_id']=call.pool_id
    autonomous=is_autonomous_session(call.session)
    if autonomous:result['mode_contract_version']=AUTONOMOUS_CONTRACT
    if call.task is not None:
        result['task']=call.task.model_dump();result['task_capability']=capability(call.tool_id)
        if not result['task_capability'].get(call.task.kind,False):
            result['issues'].append(dict(stage='task',code='task_not_supported',message='Unreviewed recipe/task pair'))
            return result,None,call
    try:resolve_parameters(call.tool_id,call.parameters)
    except Exception as exc:result['issues'].append(dict(stage='parameters',code='invalid_parameters',message=str(exc)));return result,None,call
    emit('input_prepare_start',tool=call.tool_id)
    try:problem=prepare_instance(call.instance);result['input_valid']=True
    except Exception as exc:result['issues'].append(dict(stage='input',code='invalid_input',message=str(exc)));return result,None,call
    emit('input_prepare_end',tool=call.tool_id)
    try:
        result['parameters']=resolve_parameters(call.tool_id,call.parameters,problem)
        if autonomous:
            if call.task.kind=='C' and 'relative_gap' in result['parameters']:
                result['parameters']['relative_gap']=call.parameters.get('relative_gap',call.task.relative_gap)
        elif call.pool_id is not None:
            expected=fixed_parameters(call.tool_id,problem,call.task)
            if any(result['parameters'][key]!=expected[key] for key in call.parameters):
                raise ValueError('benchmark_parameters_are_fixed')
            result['parameters']=expected
        elif call.task is not None and call.task.kind=='C' and 'relative_gap' in result['parameters']:
            result['parameters']['relative_gap']=min(call.task.relative_gap,call.parameters.get('relative_gap',call.task.relative_gap))
        result['parameters_valid']=True
    except Exception as exc:result['issues'].append(dict(stage='parameters',code='invalid_parameters',message=str(exc)));return result,problem,call
    emit('structure_preflight_start',tool=call.tool_id)
    try:result['structure']=_structure(call.tool_id,problem,prepared=prepared);result['applicable']=True
    except Exception as exc:result['issues'].append(dict(stage='applicability',code='not_applicable',message=str(exc)))
    if check_runtime:
        left=call.budget.time_s-(time.monotonic()-started) if started is not None else 5.
        if call.execution is not None:left=min(call.budget.time_s,call.execution.hard_end_monotonic_s-time.monotonic())
        if delivery_end is not None:left=min(left,delivery_end-time.monotonic())
        if left<=0:
            result['issues'].append(dict(stage='budget',code='timeout',message='call budget exhausted during input/preflight'))
            return result,problem,call
        emit('runtime_preflight_start',tool=call.tool_id,remaining_s=left)
        try:
            if call.execution is None:result['runtime']=runtime_check(call.tool_id,problem,timeout_s=left)
            else:result['runtime']=runtime_check(call.tool_id,problem,timeout_s=left,shared_clock=True)
        except Exception as exc:result['runtime']={'available':False,'missing':[str(exc)],'evidence':'runtime metadata check failed'}
        result['runtime_available']=result['runtime']['available']
        if not result['runtime_available']:result['issues'].append(dict(stage='runtime',code='runtime_unavailable',message=';'.join(result['runtime']['missing'])))
    result['ready']=result['applicable'] and result['runtime_available'] is True
    return result,problem,call


def preflight(request,*,check_runtime=True):
    """No optimizer call. Input, parameters, structure and environment are separate."""
    return _inspect(request,check_runtime=check_runtime)[0]


def _method_request_receipt(result,request):
    """Trace a new public spelling without changing old execution identities."""
    requested=request.get('tool_id') if isinstance(request,dict) else None
    if isinstance(requested,str) and resolve_recipe_id(requested)!=requested:
        result.receipt.update(recipe_id_scheme=METHOD_ID_SCHEME,
            requested_tool_id=requested,method_id=method_recipe_id(requested))
    return result


def execute(request,*,_delivery_end=None):
    """Execute exactly one selected tool under the complete call's time budget."""
    started=time.monotonic()
    # Keep prepared artifacts local to this invocation, never on a shared
    # Problem or in the public preflight receipt. New calls always rebuild.
    prepared={}
    if _delivery_end is not None and not math.isfinite(_delivery_end):raise ValueError('delivery deadline must be finite')
    emit('selected_preflight_start',tool=request.get('tool_id') if isinstance(request,dict) else None)
    try:
        checked,problem,call=_inspect(request,started=started,prepared=prepared,delivery_end=_delivery_end)
    finally:
        emit('selected_preflight_end',elapsed_s=time.monotonic()-started)
    tool=checked.get('tool_id',str(request.get('tool_id','unknown')) if isinstance(request,dict) else 'unknown')
    if not checked['ready']:
        status=checked['issues'][0]['code'] if checked['issues'] else 'not_applicable'
        return _method_request_receipt(ToolResult(tool,status,elapsed_s=time.monotonic()-started,
                          receipt={'preflight':checked,'interface_version':'orpick-tool-call-v1'},
                          errors=[i['message'] for i in checked['issues']]),request)
    deadline=Deadline(call.budget.time_s,memory_mb=call.budget.memory_mb,seed=checked['parameters']['seed'])
    deadline.bind_start(started)
    deadline.delivery_end=_delivery_end
    if call.execution is not None:
        deadline.delivery_end=min(deadline.hard_end,call.execution.hard_end_monotonic_s)
        deadline.reserve_s=min(5.,call.budget.time_s/6)
        deadline.time_policy='shared_global_deadline_v1'
    deadline.attach(problem)
    deadline.parameters=checked['parameters']
    if call.session is not None:
        deadline.session=dict(call.session)
        if call.initial_incumbent_ref is not None:
            deadline.initial_incumbent_ref=dict(call.initial_incumbent_ref)
    deadline.events.append(dict(kind='preflight_complete',at_s=deadline.elapsed))
    if deadline.left<=0:return _method_request_receipt(finish(tool,problem,deadline,status='timeout',receipt={'preflight':checked}),request)
    emit('selected_tool_start',tool=tool,remaining_work_s=deadline.left)
    result=run(tool,problem,time_s=call.budget.time_s,memory_mb=call.budget.memory_mb,
               parameters=checked['parameters'],_deadline=deadline,_prepared=prepared,task=call.task)
    result.receipt.update(preflight=checked,interface_version='orpick-tool-call-v1',
                          instance_id=problem.metadata['instance_id'],selection_policy='explicit_tool_id',
                          semantic_scope=problem.metadata.get('semantic_scope','declared_domain_structure'))
    emit('selected_tool_end',tool=tool,status=result.status)
    return finalize_return(_method_request_receipt(result,request),deadline)
