"""Pure source-level models/checkers, copied with provenance; no task-file lookup."""
import math
from collections import Counter, deque
from decimal import Decimal, localcontext

def validate(d):
    n,m=d['customers'],d['depots'];assert n>0 and m>0 and d['vehicle_capacity']>0 and d['distance_flag']==0
    assert len(d['coordinates'])==n+m and all(len(p)==2 and all(type(x) is int for x in p) for p in d['coordinates'])
    assert len(d['demand'])==n and all(type(x) is int and 0<x<=d['vehicle_capacity'] for x in d['demand'])
    assert len(d['depot_capacity'])==m and all(type(x) is int and x>0 for x in d['depot_capacity'])
    assert len(d['opening_cost'])==m and all(type(x) is int and x>=0 for x in d['opening_cost'])
    assert type(d['route_cost']) is int and d['route_cost']>=0

def distance(d,i,j):
    a,b=d['coordinates'][i],d['coordinates'][j]
    return math.isqrt(10000*((a[0]-b[0])**2+(a[1]-b[1])**2))

def arcs(d):
    m,n=d['depots'],d['customers'];return [(i,j) for i in range(m+n) for j in range(m+n) if i!=j and (i>=m or j>=m)]

def build_model(task,d,instance_id):
    validate(d);m,n=d['depots'],d['customers'];Q=d['vehicle_capacity'];K=m-1;V=list(range(m,m+n));A=arcs(d);variables=[];rows=[];cost={}
    def var(name,kind,lb,ub,c=0):
        variables.append(dict(name=name,source_name=name,type=kind,lb=lb,ub=ub))
        if c:cost[name]=c
    def row(name,a,s,r):rows.append(dict(name=name,sense=s,rhs=r,expression=dict(constant=0,linear={k:v for k,v in a.items() if v},quadratic=[])))
    incoming={i:[] for i in range(m+n)};outgoing={i:[] for i in range(m+n)}
    for i,j in A:
        incoming[j].append((i,j));outgoing[i].append((i,j))
        var(f'x_{i}_{j}','binary',0,1,distance(d,i,j)+(d['route_cost'] if i<m else 0));var(f'f_{i}_{j}','integer',0,Q)
        upper=Q-(d['demand'][i-m] if i>=m else 0)
        row(f'load_link_{i}_{j}',{f'f_{i}_{j}':1,f'x_{i}_{j}':-upper},'<=',0)
        if j>=m:row(f'load_lower_{i}_{j}',{f'f_{i}_{j}':1,f'x_{i}_{j}':-d['demand'][j-m]},'>=',0)
    for k in range(m):var(f'open_{k}','binary',0,1,d['opening_cost'][k])
    for i in V:
        for k in range(m):var(f'a_{i}_{k}','binary',0,1)
        var(f'h_{i}','integer',1,m)
        row(f'in_{i}',{f'x_{a}_{b}':1 for a,b in incoming[i]},'==',1)
        row(f'out_{i}',{f'x_{a}_{b}':1 for a,b in outgoing[i]},'==',1)
        row(f'load_balance_{i}',{**{f'f_{a}_{b}':1 for a,b in incoming[i]},**{f'f_{a}_{b}':-1 for a,b in outgoing[i]}},'==',d['demand'][i-m])
        row(f'assign_{i}',{f'a_{i}_{k}':1 for k in range(m)},'==',1)
        row(f'label_{i}',{f'h_{i}':1,**{f'a_{i}_{k}':-(k+1) for k in range(m)}},'==',0)
        for k in range(m):
            row(f'open_link_{i}_{k}',{f'a_{i}_{k}':1,f'open_{k}':-1},'<=',0)
            for u,v in [(k,i),(i,k)]:
                row(f'boundary_assign_{u}_{v}',{f'x_{u}_{v}':1,f'a_{i}_{k}':-1},'<=',0)
                row(f'boundary_hi_{u}_{v}',{f'h_{i}':1,f'x_{u}_{v}':K},'<=',k+1+K)
                row(f'boundary_lo_{u}_{v}',{f'h_{i}':-1,f'x_{u}_{v}':K},'<=',K-k-1)
    for k in range(m):
        row(f'depot_balance_{k}',{**{f'x_{a}_{b}':1 for a,b in outgoing[k]},**{f'x_{a}_{b}':-1 for a,b in incoming[k]}},'==',0)
        row(f'depot_capacity_{k}',{f'open_{k}':-d['depot_capacity'][k],**{f'a_{i}_{k}':d['demand'][i-m] for i in V}},'<=',0)
    for i in V:
        for j in V:
            if i==j:continue
            row(f'label_hi_{i}_{j}',{f'h_{i}':1,f'h_{j}':-1,f'x_{i}_{j}':K},'<=',K)
            row(f'label_lo_{i}_{j}',{f'h_{i}':-1,f'h_{j}':1,f'x_{i}_{j}':K},'<=',K)
    ir=dict(schema='frontier-symbolic-model-v1',name='CLRP_complete_arc_load_depot_label',construction_complete=True,variables=variables,constraints=rows,
        objective=dict(sense='min',expression=dict(constant=0,linear=cost,quadratic=[])),required_capabilities=['linear'],general_constraints=[])
    return ir,dict(formulation='Complete directed arc/load/depot-label CLRP; no route/arc restriction',arcs=len(A),customers=n,depots=m,vehicle_capacity=Q,
        distance_rule='floor(100*Euclidean), exact integer square root for original integer coordinates',integer_load_justification='Every physical route admits integral remaining-demand loads because original demands and capacity are integers; no feasible route is lost.',
        depot_label_big_m=K,depot_label_big_m_rule='Maximum difference of depot labels1..m',source_preprocessing_optimizer_calls=0,input_cropped=False,costs_rescaled=False,
        unlimited_homogeneous_fleet=True,every_customer_once=True,same_depot_return=True)

def check_routes(d,opened,routes,reported=None):
    try:
        m,n=d['depots'],d['customers'];opened=set(opened);assert all(type(k) is int and 0<=k<m for k in opened)
        seen=[];loads=[0]*m;travel=0
        for route in routes:
            assert len(route)>=3 and route[0]==route[-1] and route[0] in opened
            assert all(type(i) is int and m<=i<m+n for i in route[1:-1]);q=sum(d['demand'][i-m] for i in route[1:-1]);assert q<=d['vehicle_capacity']
            seen.extend(route[1:-1]);loads[route[0]]+=q
            travel+=sum(distance(d,a,b) for a,b in zip(route,route[1:]))
        assert Counter(seen)==Counter(range(m,m+n)) and all(loads[k]<=d['depot_capacity'][k] for k in range(m))
        z=travel+sum(d['opening_cost'][k] for k in opened)+len(routes)*d['route_cost']
        matches=reported is None or isinstance(reported,(int,float)) and math.isfinite(reported) and abs(z-reported)<=1e-4+1e-6*max(abs(z),abs(reported))
        return dict(feasible=True,objective_matches=matches,objective_recomputed=z,details=dict(customers=n,depots=m,routes=len(routes),opened_depots=sorted(opened),depot_loads=loads,travel_cost=travel,vehicle_cost=len(routes)*d['route_cost'],depot_cost=sum(d['opening_cost'][k] for k in opened)))
    except (AssertionError,KeyError,TypeError,ValueError,OverflowError):return dict(feasible=False,objective_matches=False,objective_recomputed=None)

def check_decision(task,d,ir,values,reported):
    try:
        m,n=d['depots'],d['customers'];V=range(m,m+n);A=arcs(d);q=d['vehicle_capacity'];decoded={}
        for name,v in values.items():
            assert isinstance(v,(int,float)) and math.isfinite(v) and abs(v-round(v))<=1e-5;decoded[name]=int(round(v))
        assert set(decoded)=={v['name'] for v in ir['variables']}
        for v in ir['variables']:assert v['lb']<=decoded[v['name']]<=v['ub']
        opened=[k for k in range(m) if decoded[f'open_{k}']];selected={(i,j) for i,j in A if decoded[f'x_{i}_{j}']}
        successor={}
        for i in V:
            out=[j for a,j in selected if a==i];incoming=[a for a,j in selected if j==i];assert len(out)==len(incoming)==1;successor[i]=out[0]
        routes=[];used=set();served=set()
        for k in range(m):
            starts=sorted(j for i,j in selected if i==k)
            for first in starts:
                route=[k];node=first
                while node>=m:
                    assert node not in served and node in V;served.add(node);route.append(node)
                    assert decoded[f'a_{node}_{k}']==1 and sum(decoded[f'a_{node}_{h}'] for h in range(m))==1 and decoded[f'h_{node}']==k+1
                    node=successor[node]
                assert node==k;route.append(node);routes.append(route);used.update(zip(route,route[1:]))
        assert served==set(V) and used==selected
        return check_routes(d,opened,routes,reported)
    except (AssertionError,KeyError,TypeError,ValueError,OverflowError):return dict(feasible=False,objective_matches=False,objective_recomputed=None)
