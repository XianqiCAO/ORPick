"""Bounded, immutable views into the current task's original business data."""
from copy import deepcopy
import hashlib
import json
from typing import Union

from pydantic import BaseModel,ConfigDict,Field,field_validator


class ReadInstanceAction(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    action: str='read_instance_data'
    path: list[Union[str,int]]=Field(min_length=1,max_length=12)
    offset: int=Field(default=0,ge=0)
    limit: int=Field(default=8,ge=1,le=32)

    @field_validator('action')
    @classmethod
    def action_name(cls,value):
        if value!='read_instance_data':raise ValueError('Unknown observation action')
        return value

    @field_validator('path')
    @classmethod
    def data_path(cls,value):
        if value[0]!='data':raise ValueError('Paths must start at data')
        if any(type(p) not in (str,int) or (isinstance(p,int) and p<0)
               or (isinstance(p,str) and len(p)>128) for p in value):
            raise ValueError('Invalid data path component')
        return value


class ResultTooLarge(ValueError):pass


def bounded_json(value,limit):
    parts=[];size=0
    for part in json.JSONEncoder(ensure_ascii=False,allow_nan=False,separators=(',',':')).iterencode(value):
        size+=len(part.encode())
        if size>limit:raise ResultTooLarge('Observation exceeds byte limit; use a deeper path')
        parts.append(part)
    return ''.join(parts)


def field_catalog(data):
    def shape(value):
        out={'type':type(value).__name__}
        if isinstance(value,(list,dict,str)):out['length']=len(value)
        if isinstance(value,list) and value:
            out['first_item_type']=type(value[0]).__name__
            if isinstance(value[0],(list,dict)):out['first_item_length']=len(value[0])
        return out
    return {key:shape(value) for key,value in data['data'].items()}


class InstanceDataReader:
    def __init__(self,data,*,input_sha256,max_output_bytes=16384):
        if len(input_sha256)!=64:raise ValueError('Original file hash required')
        self._data=deepcopy(data)
        self.input_sha256=input_sha256
        self.max_output_bytes=max_output_bytes
        self.parsed_sha256=hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False,
            separators=(',',':')).encode()).hexdigest()

    def tool_card(self):
        return {'name':'read_instance_data','display_name_zh':'读取当前实例的原始数据片段',
            'description':'Read exact values from this immutable task instance. Supply a path starting at data; '
                'string components select dictionary fields, integer components select list elements. '
                'offset/limit paginate the selected list or dictionary. Scalars are returned directly. '
                'Responses report exact ranges, totals and omitted items. If an item is too large, '
                'a deeper path is required. This tool never runs an optimizer, diagnoses a method, '
                'changes data or accesses arbitrary files. All reads consume the task global budget.',
            'action_schema':ReadInstanceAction.model_json_schema(),
            'max_output_bytes':self.max_output_bytes,'instance_sha256':self.input_sha256,
            'parsed_instance_sha256':self.parsed_sha256,
            'example':{'action':'read_instance_data','path':['data'],'offset':0,'limit':8}}

    def read(self,request):
        action=ReadInstanceAction.model_validate(request)
        base={'tool':'read_instance_data','input_sha256':self.input_sha256,
              'parsed_instance_sha256':self.parsed_sha256,'path':action.path,
              'max_output_bytes':self.max_output_bytes,'optimizer_calls':0}
        value=self._data
        try:
            for component in action.path:
                if isinstance(value,dict) and isinstance(component,str):value=value[component]
                elif isinstance(value,list) and type(component) is int:value=value[component]
                else:raise KeyError('Path type does not match the source value')
        except (KeyError,IndexError):
            return {**base,'ok':False,'error':'invalid_path','source_data_unchanged':True}
        if isinstance(value,(list,dict)):
            total=len(value);start=min(action.offset,total);stop=min(total,start+action.limit)
            keys=list(value) if isinstance(value,dict) else None
            result={**base,'ok':True,'value_type':type(value).__name__,'total_items':total,
                'requested_range':[start,stop],'returned_range':[start,start],
                'has_more':start<total,'output_limited':False,'items':[]}
            for i in range(start,stop):
                item={'key':keys[i],'value':value[keys[i]]} if keys is not None else value[i]
                candidate={**result,'items':result['items']+[item],
                    'returned_range':[start,i+1],'has_more':i+1<total,'next_offset':i+1 if i+1<total else None}
                try:bounded_json(candidate,self.max_output_bytes-256)
                except ResultTooLarge:
                    result.update(output_limited=True,next_offset=i,
                        deeper_path_hint=action.path+[keys[i] if keys is not None else i]);break
                result=candidate
            if not result['items'] and start==total:result.update(has_more=False,next_offset=None)
        else:
            result={**base,'ok':True,'value_type':type(value).__name__,'value':value,'has_more':False}
            try:bounded_json(result,self.max_output_bytes-256)
            except ResultTooLarge:result={**base,'ok':False,'error':'scalar_exceeds_output_limit','has_more':False}
        result['source_data_unchanged']=True
        return json.loads(bounded_json(result,self.max_output_bytes))
