"""Lossless, readable tables for the complete existing mathematical model.

This is transport encoding only. No coefficients, variables, rows or input values
are removed; decoding must reproduce the source IR before the model is called.
"""
from collections import defaultdict
import json
import re


LEGEND = (
    'The complete mathematical model uses lossless tables, not a summary. '
    'linear.indices are zero-based positions in the original ordered variable list; '
    'linear.coefficients are the corresponding exact coefficients. '
    'Constraint blocks retain original positions, so every row is present. '
    '$repeat=[count,value] repeats a value; $range=[count,start,step] is an integer sequence; '
    '$cycle=[count,pattern] repeats/truncates the pattern to count; '
    '$delta=[first,differences] reconstructs an integer vector by cumulative sums; '
    '$strings holds columns of alternating text and digit substrings, concatenated per row; '
    '$records=[keys,columns,count] reconstructs a list of objects from named columns; '
    '$matrix=[columns,count] reconstructs a list of rows from columns; '
    '$input_ref is an exact path into the complete business_input; '
    '$object escapes an ordinary object containing a reserved key. '
    'All nested columns use these same rules. No solver recommendation is encoded.'
)


def _size(x):
    return len(json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False))


def _same(a,b):
    if type(a) is not type(b) or a!=b:return False
    if isinstance(a,float):return a.hex()==b.hex()
    if isinstance(a,list):return all(_same(x,y) for x,y in zip(a,b))
    if isinstance(a,dict):return all(_same(a[k],b[k]) for k in a)
    return True


def _pack(value, references, *, delta=True, strings=True):
    if isinstance(value, dict):
        out={k:_pack(v,references) for k,v in value.items()}
        return {'$object':out} if any(k.startswith('$') for k in out) else out
    if not isinstance(value,list) or not value:
        return value
    n=len(value)
    if n>=16:
        for path,other in references.get(n,[]):
            if value is other or _same(value,other):
                return {'$input_ref':path}
    first=value[0]
    if n>=4 and all(_same(v,first) for v in value):
        return {'$repeat':[n,_pack(first,references)]}
    integers=all(type(x) is int for x in value)
    if n>=4 and integers:
        step=value[1]-first
        if all(v==first+i*step for i,v in enumerate(value)):
            return {'$range':[n,first,step]}
    if n>=12:
        for period in (2,3,4,5,8,10,12,16,20,32,50,64):
            if n<3*period:break
            if all(_same(value[i],value[i%period]) for i in range(period,n)):
                return {'$cycle':[n,_pack(value[:period],references)]}
    if n>=16 and strings and all(isinstance(v,str) for v in value):
        parts=[re.split(r'(\d+)',v) for v in value]
        width=len(parts[0])
        if width>=3 and all(len(v)==width for v in parts):
            # Digit substrings stay strings, preserving leading zeroes exactly.
            columns=[_pack([row[i] for row in parts],references,strings=False) for i in range(width)]
            return {'$strings':columns}
    if n>=8 and isinstance(first,dict):
        keys=list(first)
        if all(isinstance(v,dict) and list(v)==keys for v in value):
            columns=[_pack([v[k] for v in value],references) for k in keys]
            return {'$records':[keys,columns,n]}
    if n>=16 and isinstance(first,list) and 0<len(first)<=8:
        width=len(first)
        if all(isinstance(v,list) and len(v)==width for v in value):
            return {'$matrix':[[_pack([v[i] for v in value],references) for i in range(width)],n]}
    plain=[_pack(v,references) for v in value]
    if n>=16 and delta and integers:
        differences=[b-a for a,b in zip(value,value[1:])]
        alternative={'$delta':[first,_pack(differences,references,delta=False)]}
        if _size(alternative)<_size(plain):return alternative
    return plain


def _unpack(value,business):
    if isinstance(value,list):return [_unpack(v,business) for v in value]
    if not isinstance(value,dict):return value
    if '$input_ref' in value:
        out=business
        for part in value['$input_ref']:out=out[part]
        return out
    if '$repeat' in value:
        n,v=value['$repeat'];return [_unpack(v,business) for _ in range(n)]
    if '$range' in value:
        n,start,step=value['$range'];return [start+i*step for i in range(n)]
    if '$cycle' in value:
        n,pattern=value['$cycle'];pattern=_unpack(pattern,business)
        return [pattern[i%len(pattern)] for i in range(n)]
    if '$delta' in value:
        first,differences=value['$delta'];out=[first]
        for d in _unpack(differences,business):out.append(out[-1]+d)
        return out
    if '$strings' in value:
        columns=[_unpack(c,business) for c in value['$strings']]
        return [''.join(row) for row in zip(*columns)]
    if '$records' in value:
        keys,columns,n=value['$records'];columns=[_unpack(c,business) for c in columns]
        assert all(len(c)==n for c in columns)
        return [dict(zip(keys,row)) for row in zip(*columns)]
    if '$matrix' in value:
        columns,n=value['$matrix'];columns=[_unpack(c,business) for c in columns]
        assert all(len(c)==n for c in columns)
        return [list(row) for row in zip(*columns)]
    if '$object' in value:return {k:_unpack(v,business) for k,v in value['$object'].items()}
    return {k:_unpack(v,business) for k,v in value.items()}


def encode_model(ir,business):
    references=defaultdict(list)
    # Only whole top-level input vectors can be shared. There is no search,
    # numerical approximation or statistical judgement about the instance.
    for key,value in business.get('data',{}).items():
        if isinstance(value,list) and len(value)>=16:
            references[len(value)].append((['data',key],value))
    names=[v['name'] for v in ir['variables']]
    indices={n:i for i,n in enumerate(names)}
    def expression(e):
        return {**{k:v for k,v in e.items() if k!='linear'},
                'linear':{'indices':[indices[k] for k in e['linear']],
                          'coefficients':list(e['linear'].values())}}
    blocks=defaultdict(list)
    positions=defaultdict(list)
    for i,r in enumerate(ir['constraints']):
        key=r['sense'];positions[key].append(i)
        blocks[key].append({**r,'expression':expression(r['expression'])})
    transformed={**{k:v for k,v in ir.items() if k not in {'constraints','objective'}},
        'constraints':[{"positions":positions[k],"rows":rows} for k,rows in blocks.items()],
        'objective':{**ir['objective'],'expression':expression(ir['objective']['expression'])}}
    packed=_pack(transformed,references)
    return {'encoding':'orpick-lossless-ir-tables-v1','legend':LEGEND,'model':packed}


def decode_model(encoded,business):
    if encoded.get('encoding')!='orpick-lossless-ir-tables-v1':raise ValueError('Unknown model encoding')
    ir=_unpack(encoded['model'],business)
    names=[v['name'] for v in ir['variables']]
    def expression(e):
        data=e['linear']
        return {**{k:v for k,v in e.items() if k!='linear'},
                'linear':{names[i]:v for i,v in zip(data['indices'],data['coefficients'])}}
    rows=[None]*sum(len(b['rows']) for b in ir['constraints'])
    for block in ir['constraints']:
        for i,row in zip(block['positions'],block['rows']):
            assert rows[i] is None
            rows[i]={**row,'expression':expression(row['expression'])}
    ir['constraints']=rows
    ir['objective']={**ir['objective'],'expression':expression(ir['objective']['expression'])}
    return ir
