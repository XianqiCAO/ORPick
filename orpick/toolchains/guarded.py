"""Fresh-process calls: local completion first, then collector-side publication."""
import json
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import time
import uuid
from copy import deepcopy

from .artifacts import sha,write_json
from .process_guard import run_guarded
from .method_ids import METHOD_ID_SCHEME,normalize_recipe_request,resolve_recipe_id
from .cpu_allocation import limit_policy, QUOTA_POLICY


def _local_python_entry(python_entry):
    """Use only the matching infrastructure-owned deployment, never another release."""
    root=Path(os.environ.get('ORPICK_LOCAL_DEPLOYMENT_ROOT',''))
    shared=os.environ.get('ORPICK_SHARED_PYTHON_ENTRY')
    local=os.environ.get('ORPICK_TOOL_PYTHON_ENTRY')
    if (str(python_entry)==shared and local==str(root/'company_python.sh')
            and Path(__file__).is_relative_to(root/'code')):
        return local
    return str(python_entry)


def publish_spool(local,destination):
    """Finish an interrupted copy using the saved terminal call, never solve."""
    local,destination=Path(local),Path(destination)
    started=time.monotonic()
    artifacts=json.loads((local/'ARTIFACT_MANIFEST.json').read_bytes())
    for name,expected in artifacts.items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('unsafe artifact path')
        if sha(local/name)!=expected:raise IOError('local artifact changed: '+name)
    destination.mkdir(parents=True,exist_ok=True)
    for name,expected in artifacts.items():
        target=destination/name
        if target.exists():
            if sha(target)!=expected:raise IOError('conflicting saved artifact: '+name)
            continue
        target.parent.mkdir(parents=True,exist_ok=True)
        temp=target.with_name(target.name+'.copy-'+str(os.getpid()))
        shutil.copyfile(local/name,temp)
        if sha(temp)!=expected:raise IOError('artifact copy mismatch: '+name)
        try:os.replace(temp,target)
        except FileNotFoundError:
            os.listdir(target.parent)
            if not target.is_file() or sha(target)!=expected:raise
    write_json(destination/'ARTIFACT_MANIFEST.json',artifacts)
    guard=json.loads((destination/'GUARD.json').read_bytes())
    if artifacts.get('GUARD.json')!=sha(destination/'GUARD.json'):
        raise ValueError('saved guard is not bound to the artifact manifest')
    write_json(destination/'PUBLICATION.json',dict(status='ARTIFACTS_PUBLISHED',
        local_spool=str(local),local_spool_retained=True,
        collector_copy_s=time.monotonic()-started,guard=guard,
        result_present=(destination/'RESULT.json').is_file(),artifacts=artifacts))
    return artifacts


def execute_guarded(request,*,python_entry,destination,affinity=None,binding=None,on_checkpoint=None,
                    control=None,retain_spool=False):
    submitted=None
    if resolve_recipe_id(request.get('tool_id'))!=request.get('tool_id'):
        submitted=deepcopy(request)
        request=normalize_recipe_request(request)
    destination=Path(destination)
    if destination.exists():raise FileExistsError('call destination already exists; do not rerun a collected call')
    binding=dict(binding or {})
    if set(binding)-{'call_sha256','plan_sha256'}:raise ValueError('unsupported call binding')
    if limit_policy() == QUOTA_POLICY:
        affinity = []
    elif affinity is None:
        affinity = sorted(os.sched_getaffinity(0))[:8]
    else:
        affinity = list(affinity)
    budget=request.get('budget',{});seconds=float(budget.get('time_s',60));memory=float(budget.get('memory_mb',4096))
    # This directory is retained if publication fails. No optimizer retry.
    local=Path(tempfile.mkdtemp(prefix='orpick-call-',dir='/tmp'))
    # Reserve durably before any native execution. A collector restart must
    # not mistake a completed-but-unpublished call for one never started.
    destination.mkdir(parents=True,exist_ok=False)
    launch=dict(binding=binding,request_sha256=hashlib.sha256(
        json.dumps(request,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest(),
        local_spool=str(local),launch_intent_ns=time.time_ns())
    if submitted is not None:
        submitted_sha=hashlib.sha256(json.dumps(submitted,sort_keys=True,
            allow_nan=False,separators=(',',':')).encode()).hexdigest()
        record={'schema':'orpick-submitted-method-request-v1','recipe_id_scheme':METHOD_ID_SCHEME,
            'submitted_request':submitted,'submitted_request_sha256':submitted_sha,
            'canonical_request_sha256':launch['request_sha256']}
        write_json(destination/'SUBMITTED_REQUEST.json',record)
        shutil.copyfile(destination/'SUBMITTED_REQUEST.json',local/'SUBMITTED_REQUEST.json')
        launch.update(recipe_id_scheme=METHOD_ID_SCHEME,submitted_request_sha256=submitted_sha,
            submitted_request_artifact='SUBMITTED_REQUEST.json',
            submitted_request_artifact_sha256=sha(local/'SUBMITTED_REQUEST.json'))
    write_json(destination/'LAUNCH.json',launch)
    shutil.copyfile(destination/'LAUNCH.json',local/'LAUNCH.json')
    if control is not None:
        control.spool_started(local, binding)
    payload=dict(request=request,folder=str(local),binding=binding)
    shared=request.get('execution')
    wall_limit=seconds*7/6
    if shared is not None:
        if shared.get('policy')!='shared_global_deadline_v1':raise ValueError('Unknown execution clock policy')
        wall_limit=min(seconds,float(shared['hard_end_monotonic_s'])-time.monotonic())
        if wall_limit<=0:raise TimeoutError('Global execution deadline reached before worker launch')
    poll=(lambda:on_checkpoint(local,binding)) if on_checkpoint is not None else None
    command = ['/bin/bash',_local_python_entry(python_entry),'-m','orpick.toolchains.worker']
    worker_env = {**os.environ,'TMPDIR':str(local),'ORPICK_BOOTSTRAP_ARTIFACT_DIR':str(local)}
    control_options = {}
    if control is not None:
        family_status, family_token = local/'PROCESS_FAMILY.json', uuid.uuid4().hex
        command = ['/bin/bash',_local_python_entry(python_entry),'-m',
                   'orpick.toolchains.process_family','--',*command]
        worker_env.update(ORPICK_FAMILY_STATUS=str(family_status), ORPICK_FAMILY_TOKEN=family_token)
        control_options.update(control=control, family_status_path=family_status, family_token=family_token)
        if shared is not None:
            control_options['hard_end_monotonic_s'] = float(shared['hard_end_monotonic_s'])
    guard=run_guarded(command,
        json.dumps(payload,allow_nan=False).encode(),env=worker_env,
        wall_limit_s=wall_limit,memory_mb=memory,affinity=affinity,on_poll=poll,**control_options)
    if poll is not None:poll()
    for key in ['stdout','stderr']:(local/('WORKER.'+key+'.log')).write_bytes(guard.pop(key))
    write_json(local/'GUARD.json',guard)
    artifacts={str(p.relative_to(local)):sha(p) for p in local.rglob('*') if p.is_file()}
    write_json(local/'ARTIFACT_MANIFEST.json',artifacts)
    destination.parent.mkdir(parents=True,exist_ok=True)
    # Never merge into an existing call. Partial collection remains a gap;
    # the retained local directory can be republished without solving again.
    try:publish_spool(local,destination)
    except Exception as exc:
        raise RuntimeError('artifact publication failed; reuse local spool without solving: '+str(local)) from exc
    publication=json.loads((destination/'PUBLICATION.json').read_bytes())
    if not retain_spool:
        try:shutil.rmtree(local)
        except OSError:publication['local_spool_retained']=True
        else:publication['local_spool_retained']=False
    write_json(destination/'PUBLICATION.json',publication)
    return publication


def collect_call(call,plan_sha256,base,*,python_entry,affinity=None):
    """Drop-in collection bridge for new frozen plans and the unchanged normalizer."""
    from ..evaluation.acceptance import _digest
    if resolve_recipe_id(call['tool_id'])!=call['tool_id']:
        raise ValueError('Frozen calls require canonical tool_id; normalize the method ID before freezing the plan')
    base=Path(base);cid=call['call_id']
    if Path(cid).name!=cid or cid in {'.','..'}:raise ValueError('invalid call id')
    source=Path(call['instance_input_ref'])
    if sha(source)!=call['instance_sha256']:raise ValueError('input digest mismatch')
    request=dict(tool_id=call['tool_id'],instance=json.loads(source.read_bytes()),
                 parameters=call['parameters'],budget=call['budget'])
    for key in ('execution','task','pool_id'):
        if key in call:request[key]=call[key]
    execute_guarded(request,python_entry=python_entry,destination=base/'calls'/cid,
        affinity=affinity,binding=dict(call_sha256=_digest(call),plan_sha256=plan_sha256))
    return finalize_collection(base,cid)


def finalize_collection(base,call_id):
    """Resume guard publication after a collector interruption; no execution."""
    if Path(call_id).name!=call_id or call_id in {'.','..'}:raise ValueError('invalid call id')
    source=Path(base)/'calls'/call_id
    publication=json.loads((source/'PUBLICATION.json').read_bytes())
    if publication['status']!='ARTIFACTS_PUBLISHED':raise ValueError('call publication incomplete')
    guard=json.loads((source/'GUARD.json').read_bytes())
    if guard!=publication['guard']:raise ValueError('guard publication mismatch')
    folder=Path(base)/'guards'/call_id;folder.mkdir(parents=True,exist_ok=True)
    for original,name in [('GUARD.json','GUARD.json'),('WORKER.stdout.log','stdout.log'),('WORKER.stderr.log','stderr.log')]:
        expected=sha(source/original);target=folder/name
        if publication['artifacts'].get(original)!=expected:raise ValueError('saved guard artifact digest mismatch')
        if target.exists():
            if sha(target)!=expected:raise ValueError('conflicting guard artifact')
        else:
            temp=target.with_name(target.name+'.copy-'+str(os.getpid()))
            shutil.copyfile(source/original,temp)
            try:os.replace(temp,target)
            except FileNotFoundError:
                os.listdir(folder)
                if not target.is_file() or sha(target)!=expected:raise
    return guard
