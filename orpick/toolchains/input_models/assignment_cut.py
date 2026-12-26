"""Pure source-level models/checkers, copied with provenance; no task-file lookup."""
import math
from collections import Counter, deque
from decimal import Decimal, localcontext

def check_decision(task,data,ir,values,reported):
    """Interpret original decisions, not captured linearization constraints."""
    try:
        named={v.get('source_name',v['name']):values[v['name']] for v in ir['variables']}
        def integral(name,lower=0,upper=None):
            x=named[name];assert math.isfinite(x) and abs(x-round(x))<=1e-5
            x=round(x);assert x>=lower and (upper is None or x<=upper);return x
        if task=='bayani2024':
            n,h=data['n_clients'],data['n_servers'];assignment=[]
            for i in range(n):
                servers=[j for j in range(h) if integral(f'x_{i}_{j}',0,1)]
                assert len(servers)==1;assignment.append(servers[0])
            z=math.fsum(data['linear_costs'][i][j] for i,j in enumerate(assignment))
            z+=math.fsum(q for i,j,k,l,q in data['quadratic_costs'] if assignment[i]==j and assignment[k]==l)
            details=dict(unique_assignments=n)
        else:
            assert data['problem_type']=='open_ended_cscp'
            n,p=data['num_products'],data['num_patterns'];L=data['machine_length'];M=data['M']
            used=[integral(f's[{j}]',0,1) for j in range(p)]
            repeat=[integral(f'z[{j}]',0,M) for j in range(p)]
            assert all(repeat[j]<=M*used[j] for j in range(p))
            assert all(repeat[j-1]>=repeat[j] for j in range(1,p))
            pieces=[]
            for i in range(n):
                bits=max(1,math.ceil(math.log2(data['products'][i]['N_i']+1)))
                pieces.append([sum(2**(k-1)*integral(f'w_{i}_{j}_{k}',0,1) for k in range(1,bits+1)) for j in range(p)])
            for j in range(p):
                width=math.fsum(data['products'][i]['length']*pieces[i][j] for i in range(n))
                assert width<=L*used[j]+1e-4+1e-6*max(abs(width),abs(L*used[j]))
            extra=[named[f'x[{i}]'] for i in range(n)]
            assert all(math.isfinite(x) and x>=-1e-5 for x in extra)
            assert math.fsum(extra)<=sum(repeat)+1e-4+1e-6*max(abs(math.fsum(extra)),sum(repeat))
            for i in range(n):
                actual=sum(pieces[i][j]*repeat[j] for j in range(p))+extra[i];demand=data['products'][i]['demand']
                assert actual>=demand-(1e-4+1e-6*max(abs(actual),demand))
            z=data['cost_setup_pattern']*sum(used)+data['cost_repetition']*sum(repeat)
            details=dict(products=n,pattern_slots=p,used_patterns=sum(used),strokes=sum(repeat),extra_domain='continuous, unchanged provided model')
        matches=isinstance(reported,(int,float)) and math.isfinite(reported) and abs(z-reported)<=1e-4+1e-6*max(abs(z),abs(reported))
        return dict(feasible=True,objective_matches=matches,objective_recomputed=z,details=details)
    except (AssertionError,KeyError,ValueError,TypeError,OverflowError):
        return dict(feasible=False,objective_matches=False,objective_recomputed=None)
