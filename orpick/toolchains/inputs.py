"""Build/check declared problem structures without archived task identities."""
from collections import defaultdict,deque
from fractions import Fraction
import math

from .core import Problem,SB,new_ir,row,var
from .input_schema import validate_input,input_schemas


def _cover(d):
    ir=new_ir('structured_gub_multicover')
    for j,c in enumerate(d['costs']):var(ir,f'x_{j}',cost=c)
    for i,(members,b) in enumerate(zip(d['rows'],d['demand'])):
        ir['constraints'].append(row(f'cover_{i}',{f'x_{j}':1 for j in members},'>=',b))
    for g,limit in enumerate(d['limits']):
        ir['constraints'].append(row(f'gub_{g}',{f'x_{j}':1 for j,h in enumerate(d['groups']) if h==g},'<=',limit))
    def check(v):
        chosen={j for j in range(len(d['costs'])) if round(v[f'x_{j}'])}
        assert all(len(chosen&set(r))>=b for r,b in zip(d['rows'],d['demand']))
        assert all(sum(d['groups'][j]==g for j in chosen)<=b for g,b in enumerate(d['limits']))
        return sum(d['costs'][j] for j in chosen)
    return ir,check


def _union(d):
    ir=new_ir('structured_set_union_knapsack','max')
    for i,p in enumerate(d['profits']):var(ir,f'x_{i}',cost=p)
    for j in range(len(d['weights'])):var(ir,f'e_{j}')
    for i,S in enumerate(d['sets']):
        for j in S:ir['constraints'].append(row(f'union_{i}_{j}',{f'x_{i}':1,f'e_{j}':-1},'<=',0))
    ir['constraints'].append(row('union_capacity',{f'e_{j}':w for j,w in enumerate(d['weights'])},'<=',d['capacity']))
    def check(v):
        chosen=[i for i in range(len(d['profits'])) if round(v[f'x_{i}'])]
        union=set().union(*(set(d['sets'][i]) for i in chosen)) if chosen else set()
        assert sum(d['weights'][j] for j in union)<=d['capacity']
        return sum(d['profits'][i] for i in chosen)
    return ir,check


def _tree(d):
    ir=new_ir('structured_root_budget_hop_tree','max');n,r,H=d['n'],d['root'],d['hops']
    incoming=defaultdict(dict);cost={}
    for i in range(n):
        var(ir,f'y_{i}',lb=int(i==r),cost=d['revenues'][i]);var(ir,f'h_{i}','integer',0,0 if i==r else H)
    for a,b,c in d['edges']:
        for u,v in ((a,b),(b,a)):
            x=var(ir,f'x_{u}_{v}',ub=int(v!=r));incoming[v][x]=1;cost[x]=c
            ir['constraints'] += [row(x+'_tail',{x:1,f'y_{u}':-1},'<=',0),
                                  row(x+'_depth',{f'h_{v}':1,f'h_{u}':-1,x:-(H+1)},'>=',-H)]
    for i in range(n):ir['constraints'].append(row(f'parent_{i}',{**incoming[i],**({f'y_{i}':-1} if i!=r else {})},'==',0))
    ir['constraints'].append(row('budget',cost,'<=',d['budget']))
    def check(v):
        selected={i for i in range(n) if round(v[f'y_{i}'])};edges=[];spent=0
        for a,b,c in d['edges']:
            for u,w in ((a,b),(b,a)):
                if round(v[f'x_{u}_{w}']):edges.append((u,w));spent+=c
        assert r in selected and spent<=d['budget']+1e-6 and len(edges)==len(selected)-1
        adjacency=defaultdict(list);indegree=defaultdict(int)
        for u,w in edges:assert u in selected and w in selected;adjacency[u].append(w);indegree[w]+=1
        assert not indegree[r] and all(indegree[i]==1 for i in selected-{r})
        depth={r:0};queue=deque([r])
        while queue:
            u=queue.popleft()
            for w in adjacency[u]:assert w not in depth;depth[w]=depth[u]+1;queue.append(w)
        assert set(depth)==selected and max(depth.values())<=H
        return sum(d['revenues'][i] for i in selected)
    return ir,check


def _hub(d):
    ir=new_ir('structured_incomplete_hub_flow');n=d['n'];c,w=d['c'],d['w'];co=d['coef']
    O=[sum(a) for a in w];D=[sum(w[i][j] for i in range(n)) for j in range(n)]
    for i in range(n):
        for k in range(n):
            var(ir,f'Y_{i}_{k}',cost=co[0]*O[i]*c[i][k]+co[2]*D[i]*c[k][i])
            ir['constraints'].append(row(f'assign_hub_{i}_{k}',{f'Y_{i}_{k}':1,f'Y_{k}_{k}':-1} if i!=k else {},'<=',0))
        ir['constraints'].append(row(f'unique_{i}',{f'Y_{i}_{k}':1 for k in range(n)},'==',1))
        for k in range(n):
            for m in range(n):var(ir,f'X_{i}_{k}_{m}','continuous',0,None,cost=co[1]*c[k][m])
    ir['constraints'].append(row('p_hubs',{f'Y_{k}_{k}':1 for k in range(n)},'==',d['p']))
    for k in range(n):
        for m in range(k):
            z=var(ir,f'Z_{k}_{m}')
            for hub in (k,m):ir['constraints'].append(row(z+f'_hub_{hub}',{z:1,f'Y_{hub}_{hub}':-1},'<=',0))
            for i in range(n):ir['constraints'].append(row(f'edge_flow_{i}_{k}_{m}',{f'X_{i}_{k}_{m}':1,f'X_{i}_{m}_{k}':1,z:-O[i]},'<=',0))
    ir['constraints'].append(row('q_edges',{f'Z_{k}_{m}':1 for k in range(n) for m in range(k)},'==',d['q']))
    for i in range(n):
        for k in range(n):
            a={f'X_{i}_{k}_{m}':1 for m in range(n) if m!=k}
            a.update({f'X_{i}_{m}_{k}':-1 for m in range(n) if m!=k})
            for j in range(n):a[f'Y_{j}_{k}']=w[i][j]
            a[f'Y_{i}_{k}']-=O[i]
            ir['constraints'].append(row(f'flow_balance_{i}_{k}',a,'==',0))
    def check(v):
        assignment=[]
        for i in range(n):
            chosen=[k for k in range(n) if round(v[f'Y_{i}_{k}'])];assert len(chosen)==1;assignment.append(chosen[0])
        hubs={k for k in range(n) if assignment[k]==k};assert len(hubs)==d['p'] and set(assignment)<=hubs
        links={(k,m) for k in range(n) for m in range(k) if round(v[f'Z_{k}_{m}'])}
        assert len(links)==d['q'] and all(k in hubs and m in hubs for k,m in links)
        z=sum(co[0]*O[i]*c[i][assignment[i]]+co[2]*D[i]*c[assignment[i]][i] for i in range(n))
        for i in range(n):
            for k in range(n):
                net=sum(v[f'X_{i}_{k}_{m}']-v[f'X_{i}_{m}_{k}'] for m in range(n) if m!=k)
                required=O[i]*int(assignment[i]==k)-sum(w[i][j] for j in range(n) if assignment[j]==k)
                assert abs(net-required)<=1e-5+1e-7*abs(required)
                for m in range(n):
                    x=v[f'X_{i}_{k}_{m}'];assert x>=-1e-6;z+=co[1]*c[k][m]*x
                    if k>m:assert x+v[f'X_{i}_{m}_{k}']<=O[i]*int((k,m) in links)+1e-5
        return z
    return ir,check


def _assignment(d):
    from .representations import qsap_ir
    ir=qsap_ir(d,quadratic=False)
    # Continuous pair auxiliaries preserve the existing general MILP input
    # distinction from QSAP's separately declared exact finite-domain frontend.
    for v in ir['variables']:
        if v['name'].startswith('pair_'):v['type']='continuous'
    from .selection import qsap_cost
    def check(v):
        choices=[]
        for i in range(d['n_clients']):
            selected=[j for j in range(d['n_servers']) if round(v[f'x_{i}_{j}'])];assert len(selected)==1;choices.append(selected[0])
        return qsap_cost(d,choices)
    return ir,check


def _cut(d):
    from .representations import cut_ir
    ir=cut_ir(d);extra=[];products={}
    for r in ir['constraints']:
        for term in r['expression']['quadratic']:
            w,z=term['variables'];u='u_'+w[2:]
            if u not in products:
                var(ir,u,'continuous',0,d['M']);products[u]=True
                extra += [row(u+'_w',{u:1,w:-d['M']},'<=',0),row(u+'_z',{u:1,z:-1},'<=',0),
                          row(u+'_exact',{u:1,z:-1,w:-d['M']},'>=',-d['M'])]
            r['expression']['linear'][u]=r['expression']['linear'].get(u,0)+term['coefficient']
        r['expression']['quadratic']=[]
    ir['constraints']+=extra;ir['required_capabilities']=['linear']
    from .input_models.assignment_cut import check_decision
    return ir,lambda v,z:check_decision('delage2022',d,ir,v,z)


def _control(d):
    ir=new_ir('structured_shared_scenario_control','max');first=d['scenarios'][0]
    T,M=first['horizon'],len(first['matrices']);terminal=[]
    for t in range(T):
        for k in range(M):var(ir,f'mode_{t}_{k}');var(ir,f'start_{t}_{k}')
        ir['constraints'].append(row(f'one_mode_{t}',{f'mode_{t}_{k}':1 for k in range(M)},'==',1))
        for k in range(M):
            a,x=f'start_{t}_{k}',f'mode_{t}_{k}'
            if t==0:ir['constraints'].append(row(a+'_initial',{a:1,x:-1},'==',0))
            else:
                prev=f'mode_{t-1}_{k}'
                ir['constraints'] += [row(a+'_lower',{a:1,x:-1,prev:1},'>=',0),row(a+'_current',{a:1,x:-1},'<=',0),row(a+'_previous',{a:1,prev:1},'<=',1)]
    for s,scene in enumerate(d['scenarios']):
        n=len(scene['initial']);prefix=f'scenario{s}_';L=scene['minimum_dwell']
        for t in range(T+1):
            for j in range(n):
                name=prefix+f'state_{t}_{j}';var(ir,name,'continuous',scene['initial'][j] if t==0 else 0,scene['initial'][j] if t==0 else 1)
                if scene.get('state_bounds'):
                    lo,hi=scene['state_bounds'][t][j]
                    ir['constraints'] += [row(name+'_safety_lower',{name:1},'>=',lo),row(name+'_safety_upper',{name:1},'<=',hi)]
        terminal.append({prefix+f'state_{T}_{j}':c for j,c in enumerate(scene['reward'])})
        for t in range(T):
            for k in range(M):
                mode=f'mode_{t}_{k}';a=f'start_{t}_{k}'
                for j in range(n):
                    p=prefix+f'product_{t}_{k}_{j}';state=prefix+f'state_{t}_{j}';var(ir,p,'continuous',0,1)
                    ir['constraints'] += [row(prefix+f'prod_mode_{t}_{k}_{j}',{p:1,mode:-1},'<=',0),
                        row(prefix+f'prod_state_{t}_{k}_{j}',{p:1,state:-1},'<=',0),
                        row(prefix+f'prod_exact_{t}_{k}_{j}',{p:1,state:-1,mode:-1},'>=',-1)]
                co={f'mode_{u}_{k}':1 for u in range(t,t+L)} if t+L<=T else {}
                co[a]=-L if t+L<=T else 1
                ir['constraints'].append(row(prefix+f'dwell_{t}_{k}',co,'>=' if t+L<=T else '==',0))
            for j in range(n):
                ir['constraints'].append(row(prefix+f'disaggregate_state_{t}_{j}',{prefix+f'product_{t}_{k}_{j}':1 for k in range(M)}|{prefix+f'state_{t}_{j}':-1},'==',0))
                ir['constraints'].append(row(prefix+f'original_state_transition_{t}_{j}',
                    {prefix+f'state_{t+1}_{j}':1}|{prefix+f'product_{t}_{k}_{i}':-scene['matrices'][k][j][i] for k in range(M) for i in range(n)},'==',0))
        ir['constraints'].append(row(prefix+'switch_budget',{f'start_{t}_{k}':1 for t in range(1,T) for k in range(M)},'<=',scene['max_switches']))
        for k,c in enumerate(scene['mode_time_caps']):ir['constraints'].append(row(prefix+f'occupation_{k}',{f'mode_{t}_{k}':1 for t in range(T)},'<=',c))
    if d['objective']=='worst':
        var(ir,'guaranteed_reward','continuous',0,1,cost=1)
        for s,co in enumerate(terminal):ir['constraints'].append(row(f'worst_scenario_{s}',{'guaranteed_reward':1}|{n:-c for n,c in co.items()},'<=',0))
    else:ir['objective']['expression']['linear']={n:c/len(terminal) for co in terminal for n,c in co.items()}
    def check(v):
        from .planning import replay
        sequence=[next(k for k in range(M) if round(v[f'mode_{t}_{k}'])) for t in range(T)]
        score=replay(d,sequence);assert score is not None
        for s,scene in enumerate(d['scenarios']):
            state=scene['initial'][:]
            for t in range(T+1):
                assert all(abs(v[f'scenario{s}_state_{t}_{j}']-x)<=1e-5 for j,x in enumerate(state))
                if t<T:state=[sum(a*x for a,x in zip(line,state)) for line in scene['matrices'][sequence[t]]]
        if d['objective']=='worst':assert -1e-6<=v['guaranteed_reward']<=score+1e-6;return v['guaranteed_reward']
        return score
    return ir,check


def _source_checker(check):
    def wrapped(values,reported):
        try:
            z=check(values)
            return dict(feasible=True,objective_matches=abs(z-reported)<=1e-5+1e-7*max(abs(z),abs(reported)),objective_recomputed=z)
        except (AssertionError,KeyError,ValueError,StopIteration,IndexError,TypeError) as exc:
            import traceback
            location=traceback.extract_tb(exc.__traceback__)[-1]
            return dict(feasible=False,objective_matches=False,objective_recomputed=None,
                        reason=dict(type=type(exc).__name__,message=str(exc),
                                    function=location.name,line=location.lineno))
    return wrapped


def prepare_instance(value):
    """One public input path for unseen instances; no file names or callbacks."""
    family,d,identity=validate_input(value)
    metadata=dict(input_schema='orpick-instance-v1',instance_id=identity)
    if family in {'cpmp','tsp'}:
        from .procedures import prepare
        return prepare(family,d,metadata)
    if family=='mwcs':d['weights']=[str(w) for w in d['weights']];d['edges']=sorted(d['edges'])
    if family=='cut':
        for p in d['products']:p['N_i']=int(Fraction(str(d['machine_length']))//Fraction(str(p['length'])))
        d.update(num_products=len(d['products']),M=max(p['demand'] for p in d['products']),problem_type='open_ended_cscp')
    if family in {'mlclsp','mwcs','clrp'}:
        from .input_models import mlclsp,mwcs,clrp
        module={'mlclsp':mlclsp,'mwcs':mwcs,'clrp':clrp}[family]
        ir,provenance=module.build_model(family,d,identity)
        checker=lambda v,z:module.check_decision(family,d,ir,v,z)
        metadata['construction']=provenance
    elif family=='batch':
        from ..datasets.batch_v1 import build_ir,decode,check_schedule
        ir=build_ir(d);checker=lambda v,z:check_schedule(d,decode(d,v),z/100)
    elif family=='cut':ir,checker=_cut(d)
    elif family in {'kpcg','rkp','mmkp','mrip','rcpsp'}:
        from .input_models import packing_scheduling
        ir,replay=getattr(packing_scheduling,family)(d)
        checker=_source_checker(replay)
    elif family=='linear_model':
        ir=d['model'];n=SB.validate_ir(ir)
        expressions=[r['expression'] for r in n['constraints']]+[n['objective']['expression']]
        if n['general_constraints'] or any(e.get('quadratic') or e.get('nonlinear') for e in expressions):raise ValueError('linear_model requires explicit complete linear rows and objective')
        metadata['semantic_scope']='supplied_mathematical_model_only'
        checker=lambda v,z:dict(feasible=True,objective_matches=True,semantic_scope='supplied_mathematical_model_only')
    else:
        ir,check={'qsap':_assignment,'gub':_cover,'sukp':_union,'hub':_hub,'stprbh':_tree,'control':_control}[family](d)
        checker=_source_checker(check)
    SB.validate_ir(ir)
    return Problem(family,ir,d,checker,metadata)


__all__=['prepare_instance','input_schemas']
