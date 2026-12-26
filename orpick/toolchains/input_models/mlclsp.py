"""Pure source-level models/checkers, copied with provenance; no task-file lookup."""
import math
from collections import Counter, deque
from decimal import Decimal, localcontext

def validate(d):
    N,T,R=d['items'],d['periods'],d['resources']
    assert all(x==0 for x in d['lead_time']) and all(x==0 for x in d['initial_inventory'])
    assert min(d['setup_cost'])>0 and min(d['holding_cost'])>0 and min(d['overtime_cost'])>0
    assert all(sum(d['production_capacity'][r][i]>0 for r in range(R))==1 for i in range(N))
    # Component i feeds successor j. Topological order works for any acyclic item numbering.
    adj=[[j for j in range(N) if d['bom'][i][j]>0] for i in range(N)];degree=[sum(d['bom'][i][j]>0 for i in range(N)) for j in range(N)]
    queue=[i for i in range(N) if degree[i]==0];order=[]
    for i in queue:
        order.append(i)
        for j in adj[i]:
            degree[j]-=1
            if degree[j]==0:queue.append(j)
    assert len(order)==N,'cyclic BOM'
    gross=[math.fsum(row) for row in d['demand']]
    for j in reversed(order):
        for i in range(N):gross[i]+=d['bom'][i][j]*gross[j]
    assert max(gross)>0
    return gross

def build_model(task,d,instance_id):
    gross=validate(d);B=max(gross);N,T,R=d['items'],d['periods'],d['resources'];variables=[];rows=[];objective={}
    def var(name,kind,cost=0):
        variables.append(dict(name=name,source_name=name,type=kind,lb=0,ub=1 if kind=='binary' else None))
        if cost:objective[name]=cost
    def row(name,coefficients,sense,rhs):rows.append(dict(name=name,sense=sense,rhs=rhs,expression=dict(constant=0,linear={k:v for k,v in coefficients.items() if v},quadratic=[])))
    for i in range(N):
        for t in range(T):
            var(f'q_{i}_{t}','continuous');var(f'inv_{i}_{t}','continuous',d['holding_cost'][i]);var(f'setup_{i}_{t}','binary',d['setup_cost'][i])
    for r in range(R):
        for t in range(T):var(f'ot_{r}_{t}','continuous',d['overtime_cost'][r])
    for i in range(N):
        for t in range(T):
            coefficients={f'q_{i}_{t}':1,f'inv_{i}_{t}':-1}
            if t:coefficients[f'inv_{i}_{t-1}']=1
            for j in range(N):
                if d['bom'][i][j]:coefficients[f'q_{j}_{t}']=-d['bom'][i][j]
            row(f'balance_{i}_{t}',coefficients,'==',d['demand'][i][t]-(d['initial_inventory'][i] if t==0 else 0))
            row(f'setup_link_{i}_{t}',{f'q_{i}_{t}':1,f'setup_{i}_{t}':-B},'<=',0)
        row(f'terminal_{i}',{f'inv_{i}_{T-1}':1},'==',0)
    for r in range(R):
        for t in range(T):
            coefficients={f'ot_{r}_{t}':-1}
            for i in range(N):coefficients[f'q_{i}_{t}']=d['production_capacity'][r][i];coefficients[f'setup_{i}_{t}']=d['setup_capacity'][r][i]
            row(f'capacity_{r}_{t}',coefficients,'<=',d['capacity'][r][t])
    ir=dict(schema='frontier-symbolic-model-v1',name='MLCLSP_complete_compact',construction_complete=True,variables=variables,constraints=rows,
        objective=dict(sense='min',expression=dict(constant=0,linear=objective,quadratic=[])),required_capabilities=['linear'],general_constraints=[])
    return ir,dict(formulation='Helber-Sahling compact MLCLSP equations1-8, zero-lead original inputs',big_m=B,gross_horizon_requirements=gross,
        big_m_rule='Single scalar B=max product total gross requirements. With zero initial/end inventories and nonnegative production, summing material balances fixes each total production to gross requirements, hence this bound excludes no feasible plan.',
        all_horizon_modeled=True,continuous_production_inventory_overtime=True,paid_overtime_unbounded=True,zero_terminal_inventory=True,
        source_preprocessing_optimizer_calls=0,input_cropped=False,input_costs_rescaled=False)

def check_decision(task,d,ir,values,reported):
    try:
        N,T,R=d['items'],d['periods'],d['resources'];tol=lambda a,b:1e-4+1e-6*max(abs(a),abs(b))
        def value(name,binary=False):
            v=values[name];assert isinstance(v,(int,float)) and math.isfinite(v) and v>=-1e-5
            if binary:assert abs(v-round(v))<=1e-5 and round(v) in [0,1]
            return v
        q=[[value(f'q_{i}_{t}') for t in range(T)] for i in range(N)]
        inv=[[value(f'inv_{i}_{t}') for t in range(T)] for i in range(N)]
        setup=[[value(f'setup_{i}_{t}',True) for t in range(T)] for i in range(N)]
        ot=[[value(f'ot_{r}_{t}') for t in range(T)] for r in range(R)]
        for i in range(N):
            for t in range(T):
                available=(inv[i][t-1] if t else d['initial_inventory'][i])+q[i][t]
                consumed=d['demand'][i][t]+math.fsum(d['bom'][i][j]*q[j][t] for j in range(N))+inv[i][t]
                assert abs(available-consumed)<=tol(available,consumed)
                assert setup[i][t]>1e-5 or q[i][t]<=1e-4
            assert abs(inv[i][-1])<=1e-4
        for r in range(R):
            for t in range(T):
                load=math.fsum(d['production_capacity'][r][i]*q[i][t]+d['setup_capacity'][r][i]*setup[i][t] for i in range(N));available=d['capacity'][r][t]+ot[r][t]
                assert load<=available+tol(load,available)
        z=math.fsum(d['setup_cost'][i]*setup[i][t]+d['holding_cost'][i]*inv[i][t] for i in range(N) for t in range(T))+math.fsum(d['overtime_cost'][r]*ot[r][t] for r in range(R) for t in range(T))
        agrees=isinstance(reported,(int,float)) and math.isfinite(reported) and abs(z-reported)<=tol(z,reported)
        return dict(feasible=True,objective_matches=agrees,objective_recomputed=z,details=dict(periods=T,items=N,resources=R,inventory_balances_checked=N*T,paid_overtime=math.fsum(v for a in ot for v in a)))
    except (AssertionError,KeyError,TypeError,ValueError,OverflowError):return dict(feasible=False,objective_matches=False,objective_recomputed=None)
