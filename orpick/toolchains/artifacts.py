"""Serialize a terminal call on local disk before the collector publishes it."""
from dataclasses import fields
import gzip
import hashlib
import json
import os
from pathlib import Path
import uuid


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    with temp.open('x') as stream:
        json.dump(value,stream,allow_nan=False,separators=(',',':'))
        stream.flush();os.fsync(stream.fileno())
    expected=sha(temp)
    try:os.replace(temp,path)
    except FileNotFoundError:
        os.listdir(path.parent)
        if not path.is_file() or sha(path)!=expected:raise


def save_result(folder,output,binding=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    result={f.name:getattr(output,f.name) for f in fields(output) if f.name!='assignment'}
    receipt=dict(result['receipt']);result['receipt']=receipt
    saved={};primal=None
    def vector(name,values,eligible=False,**metadata):
        if id(values) in saved:return {**saved[id(values)],'eligible_for_scoring':eligible,**metadata}
        if primal is not None and values==output.assignment:return {**primal,'eligible_for_scoring':eligible,**metadata}
        path=folder/(name+'.json.gz')
        with gzip.open(path,'wt',compresslevel=1) as stream:
            json.dump(values,stream,allow_nan=not eligible,separators=(',',':'))
        artifact=dict(path=path.name,sha256=sha(path),eligible_for_scoring=eligible,**metadata)
        saved[id(values)]=artifact
        return artifact
    primal=vector('VALUES',output.assignment,True,original_variable_space=True) if output.assignment is not None else None
    for key,name in [('rejected_candidate','REJECTED'),('unsubmitted_candidate','UNSUBMITTED')]:
        candidate=receipt.pop(key,None)
        if candidate is not None:
            payload=dict(candidate)
            values=payload.pop('assignment',None)
            if values is not None:payload['assignment_artifact']=vector(name+'_VALUES',values)
            path=folder/(name+'.json');write_json(path,payload)
            receipt[key+'_artifact']=dict(path=path.name,sha256=sha(path),eligible_for_scoring=False)
    rejected_backend=receipt.pop('rejected_backend_candidate',None)
    if rejected_backend is not None:
        receipt['rejected_backend_candidate_artifact']=vector('REJECTED_BACKEND',rejected_backend)
    backend=receipt.get('backend')
    if isinstance(backend,dict):
        backend=dict(backend);receipt['backend']=backend
        for key in ['assignments','partial_assignments']:
            values=backend.get(key)
            if isinstance(values,dict):
                backend[key]=None
                backend[key+'_artifact']=vector('NATIVE_'+key.upper(),values)
    for key in ['stdout','stderr']:
        text=receipt.pop(key,None)
        if text is not None:
            path=folder/('RETURNED_NATIVE.'+key+'.log');path.write_text(text)
            receipt[key+'_artifact']=dict(path=path.name,sha256=sha(path))
    import time
    record=dict(**(binding or {}),result=result,values_sha256=primal['sha256'] if primal else None,
                returned_ns=time.time_ns())
    write_json(folder/'RESULT.json',record)
    return record
