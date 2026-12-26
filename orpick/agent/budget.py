"""One monotonic service deadline, stage allowances and interruptible file IO."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import signal
import tempfile
import threading
import time


class BudgetExhausted(TimeoutError):
    pass


class StageTimeout(TimeoutError):
    pass


@dataclass(frozen=True)
class BudgetPolicy:
    total_s: float = 90.0
    selection_cap_s: float = 25.0
    tool_cap_s: float = 30.0
    minimum_tool_s: float = 10.0
    finish_cap_s: float = 15.0
    finish_reserve_s: float = 10.0
    read_cap_s: float = 5.0
    publication_reserve_s: float = 8.0
    safety_s: float = 3.0
    tool_setup_s: float = 2.0
    guard_factor: float = 7/6


class GlobalBudget:
    def __init__(self, policy=BudgetPolicy(), *, start=None, deadline=None, clock=time.monotonic):
        if any(not math.isfinite(v) or v <= 0 for v in asdict(policy).values()):
            raise ValueError("Positive finite budget policy required")
        self.policy, self.clock = policy, clock
        self.start = clock() if start is None else float(start)
        self.deadline = self.start + policy.total_s if deadline is None else float(deadline)
        if self.deadline <= self.start:
            raise ValueError("Deadline must follow request start")
        self.events = []

    @property
    def elapsed(self): return self.clock()-self.start

    @property
    def remaining(self): return max(0.0,self.deadline-self.clock())

    def allowance(self, stage, cap, reserve=0.0):
        value=min(cap,self.remaining-reserve)
        if value <= 0:
            raise BudgetExhausted(stage+": no time after mandatory tail reservation")
        return value

    def model_allowance(self, stage):
        p=self.policy
        reserve=p.publication_reserve_s+p.safety_s
        cap=p.finish_cap_s
        if stage=='selection':
            cap=p.selection_cap_s
            reserve += p.minimum_tool_s*p.guard_factor+p.tool_setup_s+p.read_cap_s+p.finish_reserve_s
        return self.allowance(stage,cap,reserve)

    def tool_allowance(self):
        p=self.policy
        tail=p.read_cap_s+p.finish_reserve_s+p.publication_reserve_s+p.safety_s+p.tool_setup_s
        value=min(p.tool_cap_s,max(0.0,self.remaining-tail)/p.guard_factor)
        if value < p.minimum_tool_s:
            raise BudgetExhausted("Insufficient remaining time for minimum tool call and delivery")
        return value

    def verification_allowance(self):
        return self.allowance('verification',1.,self.policy.publication_reserve_s+.2)

    @contextmanager
    def stage(self, name, seconds):
        seconds=min(seconds,self.remaining)
        if seconds <= 0: raise BudgetExhausted(name)
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Stage timer requires the main controller thread")
        start=self.clock();row={'stage':name,'start_elapsed_s':start-self.start,
            'remaining_at_start_s':self.remaining,'allocated_s':seconds}
        old_handler=signal.getsignal(signal.SIGALRM)
        old_timer=signal.getitimer(signal.ITIMER_REAL)
        def expired(*_): raise StageTimeout(name+": stage allowance exhausted")
        signal.signal(signal.SIGALRM,expired)
        signal.setitimer(signal.ITIMER_REAL,seconds)
        try:
            yield
            row['status']='completed'
        except BaseException as exc:
            row['status']='timeout' if isinstance(exc,TimeoutError) else 'error'
            row['error_type']=type(exc).__name__
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,old_handler)
            if old_timer[0]>0:
                signal.setitimer(signal.ITIMER_REAL,max(.000001,old_timer[0]-(self.clock()-start)),old_timer[1])
            row['elapsed_s']=self.clock()-start
            row['remaining_at_end_s']=self.remaining
            self.events.append(row)

    def snapshot(self):
        return {'policy':asdict(self.policy),'elapsed_s':self.elapsed,'remaining_s':self.remaining,
                'deadline_enforced_by_outer_process_tree_guard':True,'stages':list(self.events)}


@dataclass(frozen=True)
class DualDeadlinePolicy:
    task_deadline_s: float = 60.
    total_s: float = 120.
    service_return_reserve_s: float = 6.


class DualDeadlineBudget(GlobalBudget):
    """Observe the task deadline; only the shared execution end interrupts work.

    Model inference has no independent stage cap. The selected tool leaves a
    physical return window inside the shared hard end; verified checkpoints
    may be delivered while that same tool continues running.
    """
    def __init__(self,policy=DualDeadlinePolicy(),*,progress=None,**kwargs):
        if not 0<policy.task_deadline_s<=policy.total_s:
            raise ValueError('Task deadline must be positive and within the execution limit')
        if not math.isfinite(policy.service_return_reserve_s) or policy.service_return_reserve_s<0:
            raise ValueError('Return reserve must be finite and nonnegative')
        super().__init__(policy,**kwargs)
        self.progress=progress;self.active_stage=None

    def allowance(self,stage,cap=None,reserve=0.):
        value=self.remaining
        if value<=0:raise BudgetExhausted('Global execution limit reached at '+stage)
        return value

    def model_allowance(self,stage):return self.allowance('model_'+stage)

    def tool_allowance(self):
        value = self.remaining - min(self.policy.service_return_reserve_s,self.policy.total_s/10)
        if value <= 0:
            raise BudgetExhausted('No time for a tool and its verified return')
        return value

    def verification_allowance(self):return self.allowance('verification')

    @contextmanager
    def stage(self,name,seconds=None):
        self.active_stage=name
        if self.progress:self.progress(self.snapshot())
        try:
            with super().stage(name,self.allowance(name)):
                yield
        finally:
            self.active_stage=None
            if self.progress:self.progress(self.snapshot())

    def snapshot(self):
        return {**super().snapshot(),'mode':'task_deadline_with_continuation',
            'task_deadline_s':self.policy.task_deadline_s,
            'task_deadline_reached':self.elapsed>=self.policy.task_deadline_s,
            'active_stage':self.active_stage,'independent_stage_time_caps':False}


def classify_delivery(ack,*,task_deadline_s,execution_limit_s):
    """Late proof remains late; an on-time usable witness is never backdated."""
    if not 0<task_deadline_s<=execution_limit_s:raise ValueError('Invalid dual deadlines')
    elapsed=ack.get('delivered_elapsed_s') if isinstance(ack,dict) else None
    valid_time=type(elapsed) in (int,float) and math.isfinite(elapsed) and elapsed>=0
    published=bool(ack and ack.get('published_and_read_back') and valid_time and elapsed<=execution_limit_s)
    qualified=bool(published and ack.get('requirement_met'))
    on_time=bool(published and elapsed<=task_deadline_s)
    state=('on_time_qualified' if on_time and qualified else 'late_qualified' if qualified
           else 'unqualified_response' if published else 'no_usable_response')
    return {'task_deadline_s':task_deadline_s,'execution_limit_s':execution_limit_s,
        'usable_response_published':published,'qualified_delivery_s':elapsed if qualified else None,
        'response_delivery_s':elapsed if published else None,'task_success':bool(on_time and qualified),
        'eventually_requirement_met':qualified,'delivery_class':state,
        'lateness_s':max(0.,elapsed-task_deadline_s) if qualified else None}


def _io_worker(operation, source, destination, value, expected_sha, output, metadata_records=None):
    """Potentially blocked filesystem work stays in a killable child."""
    try:
        if operation=='read':
            blob=Path(source).read_bytes()
            if len(blob)>64*1024*1024:raise ValueError('JSON exceeds 64MiB IO limit')
            h=hashlib.sha256(blob).hexdigest()
            if expected_sha and h!=expected_sha:raise ValueError('Input hash mismatch')
            result={'value':json.loads(blob),'sha256':h}
        elif operation=='publish':
            dest=Path(destination);dest.mkdir(parents=True,exist_ok=True)
            hashes={}
            for name,record in (metadata_records or {}).items():
                relative=Path(name)
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Unsafe publication metadata path')
                blob=json.dumps(record['value'],allow_nan=False,separators=(',',':')).encode()
                if hashlib.sha256(blob).hexdigest()!=record['sha256']:
                    raise ValueError('Publication metadata digest differs')
                target=dest/relative;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(blob)
                if target.read_bytes()!=blob:raise ValueError('Published metadata differs')
                hashes[name]=record['sha256']
            # Publish the usable witness before its delivery record.
            if source:
                blob=Path(source).read_bytes();h=hashlib.sha256(blob).hexdigest()
                if h!=expected_sha:raise ValueError('Witness hash mismatch')
                p=dest/'SOLUTION.json.gz';tmp=p.with_suffix('.tmp')
                tmp.write_bytes(blob);os.replace(tmp,p)
                if hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise ValueError('Published witness differs')
                hashes[p.name]=h
            p=dest/'DELIVERY.json';tmp=p.with_suffix('.tmp')
            blob=json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2).encode()
            tmp.write_bytes(blob);os.replace(tmp,p)
            if p.read_bytes()!=blob:raise ValueError('Published delivery differs')
            hashes[p.name]=hashlib.sha256(blob).hexdigest()
            result={'files_sha256':hashes,'published':True}
        else:raise ValueError('Unknown IO operation')
        payload={'ok':True,'result':result}
    except Exception as exc:
        payload={'ok':False,'error_type':type(exc).__name__}
    Path(output).write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False))


def _bounded_io(operation, *, timeout_s, source=None, destination=None, value=None, expected_sha=None,metadata_records=None):
    if timeout_s<=0:raise BudgetExhausted('No time for IO')
    with tempfile.TemporaryDirectory(prefix='orpick-bounded-io-') as folder:
        output=str(Path(folder)/'response.json')
        proc=multiprocessing.get_context('fork').Process(target=_io_worker,
             args=(operation,source,destination,value,expected_sha,output,metadata_records))
        proc.daemon=True
        proc.start()
        def stop():
            proc.terminate();proc.join(.2)
            if proc.is_alive():proc.kill();proc.join(.2)
        try:proc.join(timeout_s)
        except BaseException:
            if proc.is_alive():stop()
            raise
        if proc.is_alive():
            stop()
            raise StageTimeout(operation+': filesystem operation timed out')
        if proc.exitcode!=0 or not Path(output).is_file():
            raise RuntimeError(operation+': IO worker failed')
        response=json.loads(Path(output).read_bytes())
        if not response['ok']:raise RuntimeError(operation+': '+response['error_type'])
        return response['result']


def read_json(path, *, timeout_s=5., expected_sha=None):
    return _bounded_io('read',timeout_s=timeout_s,source=str(path),expected_sha=expected_sha)['value']


def read_json_receipt(path, *, timeout_s=5.):
    """Return the parsed value and digest of the exact bytes read in one IO."""
    return _bounded_io('read',timeout_s=timeout_s,source=str(path))


def publish_delivery(destination, value, *, timeout_s, witness=None, witness_sha=None,metadata_records=None):
    return _bounded_io('publish',timeout_s=timeout_s,source=str(witness) if witness else None,
                       destination=str(destination),value=value,expected_sha=witness_sha,metadata_records=metadata_records)
