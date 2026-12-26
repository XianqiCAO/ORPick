"""Optional per-call diagnostics on local disk; no solver or acceptance policy."""
import json
import os
from pathlib import Path
import time
import uuid


def directory():
    value=os.environ.get('ORPICK_TOOL_ARTIFACT_DIR')
    if not value:return None
    path=Path(value)
    path.mkdir(parents=True,exist_ok=True)
    return path


def emit(stage, **fields):
    path=directory()
    if path is None:return
    record=dict(stage=stage,pid=os.getpid(),monotonic_s=time.monotonic(),**fields)
    payload=(json.dumps(record,allow_nan=False,separators=(',',':'))+'\n').encode()
    fd=os.open(path/'STAGES.jsonl',os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
    try:
        if os.write(fd,payload)!=len(payload):raise OSError('incomplete diagnostic event write')
    finally:os.close(fd)


def native_log_paths():
    path=directory()
    if path is None:return None
    stem='NATIVE_'+uuid.uuid4().hex
    return path/(stem+'.stdout.log'),path/(stem+'.stderr.log')
