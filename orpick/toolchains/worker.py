"""One fresh guarded worker, with local artifacts and a propagated outer limit."""
import json
import os
from pathlib import Path
import sys
import time


def _configure_observation(request, folder, binding):
    """Load only an observed Linux U02 runtime before adding a Python thread."""
    from . import telemetry
    settings={}
    for value in (request.get('session'),request.get('observation')):
        if isinstance(value,dict):settings.update(value)
    observed=(request.get('session') is not None or request.get('observation') is not None) and settings.get('enabled',True)
    bootstrap=sys.platform=='linux' and request.get('tool_id')=='U02' and observed
    background=True;error=None;elapsed=None
    if bootstrap:
        started=time.monotonic()
        try:
            from ..datasets.source_tasks.frontier_scale.highs_sparse import _module
            _module()  # Existing platform accessor and complete native gates, unchanged.
        except Exception as exc:
            # Keep the normal selected preflight/backend error path. In
            # particular, a missing runtime must not become an early worker
            # exit or gain a new monitoring thread before that path runs.
            background=False
            error={'type':type(exc).__name__,'code':getattr(exc,'code',None),'message':str(exc)[:300]}
        ended=time.monotonic();elapsed=ended-started
        from ..core.diagnostics import emit
        emit('observation_runtime_bootstrap',tool='U02',background_requested=background,
            started_monotonic_s=started,ended_monotonic_s=ended,elapsed_s=elapsed,error=error)
    channel=telemetry.configure(request,folder,binding,start_background=background)
    if bootstrap:
        telemetry.update(force=True,source='observation transport bootstrap',
            selected_runtime_bootstrap='ready' if error is None else 'normal_error_path_deferred',
            selected_runtime_bootstrap_elapsed_s=elapsed,
            background_flush_requested=background,selected_runtime_bootstrap_error=error)
    return channel


def main():
    payload=json.load(sys.stdin)
    folder=Path(payload['folder'])
    os.environ['ORPICK_TOOL_ARTIFACT_DIR']=str(folder)
    from ..core.diagnostics import emit
    from .artifacts import write_json,save_result
    from .interface import execute
    request=payload['request'];binding=payload.get('binding',{})
    from . import telemetry
    _configure_observation(request,folder,binding)
    reserve=min(5.,float(request.get('budget',{}).get('time_s',60))/12)
    outer_end=float(os.environ['ORPICK_OUTER_END'])
    delivery_end=outer_end-reserve
    shared=request.get('execution')
    if shared is not None:
        if shared.get('policy')!='shared_global_deadline_v1':raise ValueError('Unknown execution clock policy')
        reserve=min(2.,float(request.get('budget',{}).get('time_s',60))/12)
        delivery_end=min(outer_end,float(shared['hard_end_monotonic_s']))-reserve
    from .process_guard import process_birth
    write_json(folder/'ENTRY.json',dict(**binding,start_ns=time.time_ns(),
        worker_pid=os.getpid(),worker_birth=process_birth(os.getpid()),
        outer_deadline_monotonic_s=outer_end,delivery_deadline_monotonic_s=delivery_end,
        artifact_exit_reserve_s=reserve))
    emit('worker_ready',outer_deadline_s=outer_end,delivery_deadline_s=delivery_end)
    output=execute(request,_delivery_end=delivery_end)
    emit('artifact_write_start',status=output.status)
    save_result(folder,output,binding)
    telemetry.close(output.status)
    emit('artifact_write_end',status=output.status)


if __name__=='__main__':main()
