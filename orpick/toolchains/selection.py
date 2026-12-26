"""Generalizable selection/assignment search and native finite-domain CP."""
from collections import Counter, defaultdict
from copy import deepcopy
import math
import random

from .core import NotApplicable, better, complete, finish, restricted_ir, scip
from .representations import source_names
from .parameters import setting
from .tasks import active,record_bound
from . import telemetry
from .domain_observation import report
from .transfer import initial_values,note_transfer


def _original_values(problem, source_values):
    """Encode only a complete witness; observing must never start a subsolver."""
    names=source_names(problem)
    values={names[n]:v for n,v in source_values.items() if n in names}
    return values if set(values)=={v['name'] for v in problem.ir['variables']} else None


def _qsap_values(problem, assignment):
    d=problem.data
    values={f'x_{i}_{j}':int(assignment[i]==j)
            for i in range(d['n_clients']) for j in range(d['n_servers'])}
    values.update({f'pair_{index}':int(assignment[i]==j and assignment[k]==l)
                   for index,(i,j,k,l,c) in enumerate(d['quadratic_costs'])})
    return _original_values(problem,values)


def _set_values(problem, selected):
    d=problem.data
    values={f'x_{i}':int(i in selected) for i in range(len(d.get('costs',d.get('profits',[]))))}
    if problem.family=='sukp':
        union=set().union(*(set(d['sets'][i]) for i in selected)) if selected else set()
        values.update({f'e_{j}':int(j in union) for j in range(len(d['weights']))})
    return _original_values(problem,values)


def qsap_cost(d,a):
    return math.fsum(d["linear_costs"][i][j] for i,j in enumerate(a))+math.fsum(
        c for i,j,k,l,c in d["quadratic_costs"] if a[i]==j and a[k]==l)


def qsap_tabu(problem,deadline,tool="QSAP_TS"):
    d,rng=problem.data,random.Random(deadline.seed)
    n,h=d["n_clients"],d["n_servers"]
    a=[min(range(h),key=lambda j:d["linear_costs"][i][j]) for i in range(n)]
    warm=initial_values(problem,deadline)
    if warm is not None:
        names=source_names(problem)
        a=[max(range(h),key=lambda j:warm[names[f'x_{i}_{j}']]) for i in range(n)]
        note_transfer(deadline,'accepted','complete original assignment initializes tabu search',target=tool)
    if active(deadline,'F'):
        names=source_names(problem)
        fixed={names[f'x_{i}_{j}']:int(a[i]==j) for i in range(n) for j in range(h)}
        for index,(i,j,k,l,c) in enumerate(d['quadratic_costs']):
            if f'pair_{index}' in names:
                fixed[names[f'pair_{index}']]=int(a[i]==j and a[k]==l)
        complete(problem,fixed,deadline)
    best,best_z=a[:],qsap_cost(d,a);tabu={};iteration=0
    report(problem,deadline,tool,objective=best_z,iterations=iteration,
           values_factory=lambda:_qsap_values(problem,best))
    stop=min(deadline.work_end,deadline.start+(deadline.end-deadline.start)*setting(deadline,'search_fraction',.8))
    while __import__('time').monotonic()<stop and iteration<setting(deadline,'max_iterations',max(40,5*n)):
        choice=None
        # Single reassignment and pair moves do not assume one-to-one matching.
        moves=[[(i,j)] for i in range(n) for j in range(h) if j!=a[i]]
        if iteration%setting(deadline,'pair_move_interval',3)==setting(deadline,'pair_move_interval',3)-1 and n>1:
            for _ in range(min(n*h,setting(deadline,'pair_samples',100))):
                i,k=rng.sample(range(n),2)
                moves.append([(i,rng.randrange(h)),(k,rng.randrange(h))])
        for move in moves:
            if __import__('time').monotonic()>=stop:break
            b=a[:]
            for i,j in move:b[i]=j
            z=qsap_cost(d,b)
            forbidden=any(tabu.get((i,j),-1)>iteration for i,j in move)
            if forbidden and z>=best_z-1e-9:continue
            if choice is None or z<choice[0]:choice=(z,b,move)
        if choice is None:break
        z,b,move=choice
        for i,j in move:tabu[i,a[i]]=iteration+setting(deadline,'tabu_tenure',max(3,int(math.sqrt(n))))
        a=b
        if z<best_z-1e-9:best,best_z=b[:],z
        iteration+=1
        report(problem,deadline,tool,objective=best_z,iterations=iteration,
               values_factory=lambda:_qsap_values(problem,best))
    names=source_names(problem)
    fixed={names[f"x_{i}_{j}"]:int(best[i]==j) for i in range(n) for j in range(h)}
    values=complete(problem,fixed,deadline)
    return finish(tool,problem,deadline,values,status="feasible",receipt={"iterations":iteration,"search_cost":best_z,"cross_server_terms_retained":True})


def native_cp(problem,deadline,tool):
    import time
    from ..core.diagnostics import emit
    started=time.monotonic()
    emit('native_selection_cp_build_start',tool=tool)
    from ortools.sat.python import cp_model
    from ..runners.source_cp_sat import _coefficients
    d=problem.data;model=cp_model.CpModel();named={};unit=1
    if tool=="QSAP_CP":
        n,h=d["n_clients"],d["n_servers"]
        servers=[model.NewIntVar(0,h-1,f"server_{i}") for i in range(n)]
        costs={f"unary_{i}_{j}":c for i in range(n) for j,c in enumerate(d["linear_costs"][i])}
        costs.update({f"pair_{k}":q[4] for k,q in enumerate(d["quadratic_costs"])})
        integers,unit=_coefficients(costs);objective=[]
        for i in range(n):
            for j in range(h):
                b=model.NewBoolVar(f"x_{i}_{j}");named[f"x_{i}_{j}"]=b
                model.Add(servers[i]==j).OnlyEnforceIf(b)
                model.Add(servers[i]!=j).OnlyEnforceIf(b.Not())
                objective.append(integers.get(f"unary_{i}_{j}",0)*b)
        for index,(i,j,k,l,c) in enumerate(d["quadratic_costs"]):
            b=model.NewBoolVar(f"pair_{index}")
            left,right=named[f"x_{i}_{j}"],named[f"x_{k}_{l}"]
            model.AddBoolAnd([left,right]).OnlyEnforceIf(b)
            model.AddBoolOr([left.Not(),right.Not()]).OnlyEnforceIf(b.Not())
            objective.append(integers.get(f"pair_{index}",0)*b)
        model.Minimize(sum(objective))
    elif tool=="SUKP_CP":
        if any(w<0 for w in d["weights"]):raise NotApplicable("SUKP OR representation requires nonnegative element weights")
        x=[model.NewBoolVar(f"x_{i}") for i in range(len(d["profits"]))]
        e=[model.NewBoolVar(f"e_{j}") for j in range(len(d["weights"]))]
        for j in range(len(e)):
            users=[x[i] for i,s in enumerate(d["sets"]) if j in s]
            if users:model.AddMaxEquality(e[j],users)
            else:model.Add(e[j]==0)
        model.Add(sum(w*b for w,b in zip(d["weights"],e))<=d["capacity"])
        model.Maximize(sum(p*b for p,b in zip(d["profits"],x)))
        named={**{f"x_{i}":b for i,b in enumerate(x)},**{f"e_{j}":b for j,b in enumerate(e)}}
    elif tool=="GUB_CP":
        x=[model.NewBoolVar(f"x_{i}") for i in range(len(d["costs"]))]
        for members,demand in zip(d["rows"],d["demand"]):
            if demand==1:model.AddBoolOr([x[j] for j in members])
            else:model.Add(sum(x[j] for j in members)>=demand)
        for g,limit in enumerate(d["limits"]):
            members=[x[j] for j,h in enumerate(d["groups"]) if h==g]
            if limit==1:model.AddAtMostOne(members)
            else:model.Add(sum(members)<=limit)
        model.Minimize(sum(c*b for c,b in zip(d["costs"],x)))
        named={f"x_{i}":b for i,b in enumerate(x)}
    else:raise NotApplicable("unknown native selection CP")
    warm=initial_values(problem,deadline)
    if warm is not None:
        names=source_names(problem)
        initial={n:round(warm[names[n]]) for n in named if n in names}
        if tool=='SUKP_CP':
            # The original union envelope permits redundant active elements;
            # the exact CP OR representation determines them from item choices.
            union={j for i,S in enumerate(d['sets']) if initial.get(f'x_{i}') for j in S}
            initial.update({f'e_{j}':int(j in union) for j in range(len(d['weights']))})
        hints=[(v,initial[n]) for n,v in named.items() if n in initial]
        if len(hints)==len(named):
            for variable,value in hints:model.AddHint(variable,value)
            note_transfer(deadline,'accepted','original decisions supplied as CP-SAT hints',target=tool,
                          mechanism='CP-SAT.AddHint',hinted_variables=len(hints),solver_adoption_confirmed=False)
        else:
            note_transfer(deadline,'unsupported','native CP variables lack a complete original-name mapping',target=tool)
    error=model.Validate()
    if error:raise NotApplicable("native CP model validation: "+error)
    solver=cp_model.CpSolver();solver.parameters.num_search_workers=8
    solver.parameters.random_seed=deadline.seed;solver.parameters.max_time_in_seconds=max(.001,deadline.left*setting(deadline,'solve_fraction',.8))
    solver.parameters.relative_gap_limit=setting(deadline,'relative_gap',0)
    solver.parameters.max_memory_in_mb=int(deadline.memory_mb)
    if active(deadline,'F'):solver.parameters.stop_after_first_solution=True
    built_at=time.monotonic()
    emit('native_selection_cp_solve_start',tool=tool,time_limit_s=solver.parameters.max_time_in_seconds)
    callback=None
    if telemetry.enabled():
        telemetry.update(phase='searching',source='CP-SAT:'+tool)
        class Progress(cp_model.CpSolverSolutionCallback):
            def on_solution_callback(self):
                from .tasks import TaskSatisfied
                try:
                    bound=self.BestObjectiveBound()*float(unit)
                    record_bound(problem,deadline,bound,scope='exact_equivalent',engine='CP-SAT',
                        origin='live complete native selection model; exact objective multiplier '+str(unit))
                    def encode():
                        source={n:self.Value(v) for n,v in named.items()}
                        if tool=='QSAP_CP':
                            assignment=[max(range(d['n_servers']),key=lambda j:source[f'x_{i}_{j}'])
                                        for i in range(d['n_clients'])]
                            return _qsap_values(problem,assignment)
                        return _original_values(problem,source)
                    report(problem,deadline,tool,objective=self.ObjectiveValue()*float(unit),
                           iterations=self.NumBranches(),values_factory=encode,
                           reported_bound=bound,bound_scope='exact_equivalent')
                except TaskSatisfied:self.StopSearch()
                except Exception as exc:
                    telemetry.update(source='CP-SAT:'+tool,observation_error=type(exc).__name__)
        callback=Progress()
        if hasattr(solver,'best_bound_callback'):
            def observe_bound(value):
                from .tasks import TaskSatisfied
                try:
                    bound=float(value)*float(unit)
                    if not math.isfinite(bound):return
                    # A complete native CP model's global bound can improve
                    # without a new incumbent. Keep that evidence independent
                    # of the lazily checked original-witness channel.
                    record_bound(problem,deadline,bound,scope='exact_equivalent',engine='CP-SAT',
                        origin='live native selection global bound callback; exact objective multiplier '+str(unit))
                    telemetry.update(phase='searching',source='CP-SAT:'+tool,
                        reported_bound=bound/problem.objective_scale,bound_scope='exact_equivalent')
                except TaskSatisfied:solver.StopSearch()
                except Exception as exc:
                    telemetry.update(source='CP-SAT:'+tool,bound_observation_error=type(exc).__name__)
            solver.best_bound_callback=observe_bound
    code=(solver.Solve(model,callback) if callback is not None else solver.Solve(model)) if deadline.left>0 else None
    solved_at=time.monotonic()
    emit('native_selection_cp_solve_end',tool=tool,status=int(code) if code is not None else None)
    values=None;bound=None
    if code in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        bound=solver.BestObjectiveBound()*float(unit)
        record_bound(problem,deadline,bound,scope='exact_equivalent',engine='CP-SAT',
            origin='complete native selection model; exact objective multiplier '+str(unit))
        if tool=='QSAP_CP':
            # Pair auxiliaries are determined by the native assignment; encode
            # the complete original witness without starting another optimizer.
            values=_qsap_values(problem,[solver.Value(server) for server in servers])
        if values is None:
            names=source_names(problem)
            fixed={names[n]:solver.Value(v) for n,v in named.items() if n in names}
            values=complete(problem,fixed,deadline)
    return finish(tool,problem,deadline,values,status="optimal" if code==cp_model.OPTIMAL else "unknown",bound=bound,
                  receipt={"native_boolean_constraints":True,"coefficient_rounding":False,
                      "native_status":int(code) if code is not None else None,
                      "response_stats":solver.ResponseStats() if code is not None else None,
                      "timing":dict(build_s=built_at-started,solve_s=solved_at-built_at,
                                    recovery_s=time.monotonic()-solved_at),
                      "native_time_limit_s":solver.parameters.max_time_in_seconds})


def sukp_tabu(problem,deadline,tool="SUKP_TS"):
    d,rng=problem.data,random.Random(deadline.seed);n=len(d["profits"])
    warm=initial_values(problem,deadline)
    if active(deadline,'F') and warm is None:
        complete(problem,{v['name']:0 for v in problem.ir['variables']},deadline)
    incidence=[set(s) for s in d["sets"]]
    def score(selected):
        union=set().union(*(incidence[i] for i in selected)) if selected else set()
        return sum(d["profits"][i] for i in selected),sum(d["weights"][j] for j in union)
    chosen=set();counts=Counter();weight=0
    if warm is not None:
        names=source_names(problem)
        chosen={i for i in range(n) if warm[names[f'x_{i}']]>.5}
        for i in chosen:counts.update(incidence[i])
        weight=score(chosen)[1]
        note_transfer(deadline,'accepted','original selected items initialize greedy/tabu search',target=tool)
    stop=min(deadline.work_end,deadline.start+(deadline.end-deadline.start)*setting(deadline,'search_fraction',.8))
    while __import__('time').monotonic()<stop:
        options=[]
        for i in set(range(n))-chosen:
            if __import__('time').monotonic()>=stop:break
            extra=sum(d['weights'][j] for j in incidence[i] if counts[j]==0)
            if weight+extra<=d["capacity"]:options.append((d["profits"][i]/max(1,extra),i,extra))
        if not options:break
        _,i,extra=max(options);chosen.add(i);weight+=extra;counts.update(incidence[i])
        if telemetry.enabled():
            report(problem,deadline,tool,phase='constructing',objective=score(chosen)[0],
                   values_factory=lambda:_set_values(problem,chosen))
    best,best_z=chosen.copy(),score(chosen)[0];tabu={};iteration=0
    report(problem,deadline,tool,objective=best_z,iterations=iteration,
           values_factory=lambda:_set_values(problem,best))
    while __import__('time').monotonic()<stop and iteration<setting(deadline,'max_iterations',max(40,5*n)):
        choice=None;profit=sum(d['profits'][i] for i in chosen)
        for add in [None]+sorted(set(range(n))-chosen):
            if __import__('time').monotonic()>=stop:break
            removals=[None]+sorted(chosen) if add is not None else sorted(chosen)
            for remove in removals:
                if __import__('time').monotonic()>=stop:break
                plus=incidence[add] if add is not None else set()
                minus=incidence[remove] if remove is not None else set()
                w=weight
                for j in plus|minus:
                    after=counts[j]+int(j in plus)-int(j in minus)
                    w+=d['weights'][j]*(int(after>0)-int(counts[j]>0))
                z=profit+(d['profits'][add] if add is not None else 0)-(d['profits'][remove] if remove is not None else 0)
                if w>d["capacity"]:continue
                if any(tabu.get(i,-1)>iteration for i in (add,remove) if i is not None) and z<=best_z:continue
                priority=(z,rng.random())
                if choice is None or priority>choice[:2]:choice=(*priority,add,remove,w)
        if choice is None:break
        z,_,add,remove,weight=choice
        if remove is not None:chosen.remove(remove);counts.subtract(incidence[remove])
        if add is not None:chosen.add(add);counts.update(incidence[add])
        for i in (add,remove):
            if i is not None:tabu[i]=iteration+setting(deadline,'tabu_tenure',max(3,int(math.sqrt(n))))
        if z>best_z:best,best_z=chosen.copy(),z
        iteration+=1
        report(problem,deadline,tool,objective=best_z,iterations=iteration,
               values_factory=lambda:_set_values(problem,best))
    union=set().union(*(incidence[i] for i in best)) if best else set();names=source_names(problem)
    fixed={names[f"x_{i}"]:int(i in best) for i in range(n)}
    fixed.update({names[f"e_{j}"]:int(j in union) for j in range(len(d["weights"]))})
    return finish(tool,problem,deadline,complete(problem,fixed,deadline),status="feasible",
                  receipt={"iterations":iteration,"union_weight":score(best)[1],"element_multiplicity_counted_once":True})


def gub_relaxation(problem,deadline,tool="GUB_LR"):
    """Cover Lagrangian, exact GUB subproblem, deficit repair and two-flips."""
    d=problem.data;n=len(d["costs"]);multipliers=[0.0]*len(d["rows"])
    incidence=[[] for _ in range(n)]
    for i,r in enumerate(d["rows"]):
        for j in r:incidence[j].append(i)
    members=defaultdict(list)
    for j,g in enumerate(d['groups']):members[g].append(j)
    best=None;best_cost=math.inf;lower=-math.inf;iterations=0
    warm=initial_values(problem,deadline)
    if warm is not None:
        names=source_names(problem)
        best={j for j in range(n) if warm[names[f'x_{j}']]>.5}
        best_cost=sum(d['costs'][j] for j in best)
        note_transfer(deadline,'accepted','original covering set initializes incumbent',target=tool)
    report(problem,deadline,tool,objective=best_cost if best is not None else None,iterations=iterations,
           values_factory=(lambda:_set_values(problem,best)) if best is not None else None)
    stop=min(deadline.work_end,deadline.start+(deadline.end-deadline.start)*setting(deadline,'search_fraction',.75))
    while __import__('time').monotonic()<stop and iterations<setting(deadline,'max_iterations',max(30,2*len(d["rows"]))):
        reduced=[d["costs"][j]-sum(multipliers[i] for i in incidence[j]) for j in range(n)]
        selected=set()
        for g,limit in enumerate(d["limits"]):
            ordered=sorted((j for j in members[g] if reduced[j]<0),key=lambda j:reduced[j])
            selected.update(ordered[:limit])
        lag=sum(multipliers[i]*b for i,b in enumerate(d["demand"]))+sum(reduced[j] for j in selected)
        lower=max(lower,lag)
        counts=[sum(j in selected for j in r) for r in d["rows"]]
        step=setting(deadline,'step_size',1)/(iterations+1)**setting(deadline,'step_decay',.5)
        for i,b in enumerate(d["demand"]):multipliers[i]=max(0,multipliers[i]+step*(b-counts[i]))
        # Repair respects every GUB; when saturated, evaluate exchanges.
        trial=selected.copy()
        for _ in range(2*n):
            if __import__('time').monotonic()>=stop:break
            trial_counts=[sum(j in trial for j in r) for r in d['rows']]
            deficit=[max(0,b-c) for c,b in zip(trial_counts,d["demand"])]
            if not any(deficit):break
            usage=Counter(d["groups"][j] for j in trial);choice=None
            for j in set(range(n))-trial:
                if __import__('time').monotonic()>=stop:break
                g=d["groups"][j]
                removals=[None] if usage[g]<d["limits"][g] else [k for k in members[g] if k in trial]
                for k in removals:
                    plus=set(incidence[j]);minus=set(incidence[k]) if k is not None else set()
                    gain=sum(deficit[i]-max(0,d['demand'][i]-(trial_counts[i]+int(i in plus)-int(i in minus))) for i in plus|minus)
                    score=gain/max(1,d["costs"][j]-(d["costs"][k] if k is not None else 0))
                    if gain>0 and (choice is None or score>choice[0]):choice=(score,j,k)
            if choice is None:break
            _,j,k=choice
            if k is not None:trial.remove(k)
            trial.add(j)
        if all(sum(j in trial for j in r)>=b for r,b in zip(d["rows"],d["demand"])):
            if active(deadline,'F'):
                names=source_names(problem)
                complete(problem,{names[f'x_{j}']:int(j in trial) for j in range(n)},deadline)
            trial_counts=[sum(j in trial for j in r) for r in d['rows']]
            for j in sorted(trial,key=lambda j:d["costs"][j],reverse=True):
                if __import__('time').monotonic()>=stop:break
                if all(trial_counts[i]-1>=d['demand'][i] for i in incidence[j]):
                    trial.remove(j)
                    for i in incidence[j]:trial_counts[i]-=1
            z=sum(d["costs"][j] for j in trial)
            if z<best_cost:best,best_cost=trial.copy(),z
        iterations+=1
        report(problem,deadline,tool,objective=best_cost if best is not None else None,iterations=iterations,
               values_factory=(lambda:_set_values(problem,best)) if best is not None else None,
               lagrangian_bound=lower if math.isfinite(lower) else None,
               lagrangian_bound_evidence='algorithm_reported_not_registered_C_evidence')
    names=source_names(problem);values=None
    if best is not None:values=complete(problem,{names[f"x_{j}"]:int(j in best) for j in range(n)},deadline)
    return finish(tool,problem,deadline,values,status="unknown",bound=lower if math.isfinite(lower) else None,
                  receipt={"iterations":iterations,"lagrangian_gub_subproblem":True,"no_hidden_full_mip_fallback":True})


def gub_core(problem,deadline,tool="GUB_CORE"):
    names=source_names(problem);d=problem.data;n=len(d["costs"])
    best=initial_values(problem,deadline)
    if best is not None:note_transfer(deadline,'accepted','complete original incumbent retained during core expansion',target=tool)
    report(problem,deadline,tool,phase='relaxation',
           objective=sum(d['costs'][j]*best[names[f'x_{j}']] for j in range(n)) if best is not None else None,
           values_factory=(lambda:dict(best)) if best is not None else None)
    lp=scip(restricted_ir(problem.ir,relax=True),deadline,seconds=deadline.left*setting(deadline,'relaxation_fraction',.2),
            bound_scope='valid_master_relaxation')
    v=lp.get("assignments")
    if v is None:return finish(tool,problem,deadline,best,status="feasible" if best is not None else "relaxation_failed")
    ordered=sorted(range(n),key=lambda j:(-v[names[f"x_{j}"]],d["costs"][j]))
    size=max(1,min(n,sum(v[names[f"x_{j}"]]>1e-8 for j in range(n))+max(1,int(n*setting(deadline,'initial_core_fraction',.1)))))
    attempts=0
    while deadline.left>.002 and attempts<setting(deadline,'max_iterations',1000):
        core=set(ordered[:size]);fixed={names[f"x_{j}"]:0 for j in range(n) if j not in core}
        r=scip(restricted_ir(problem.ir,fixed),deadline,seconds=min(setting(deadline,'subproblem_time_s',10),deadline.left*.8),
               bound_scope='full_original' if not fixed else None);attempts+=1
        if better(problem,r.get("assignments"),best):best=r["assignments"]
        if telemetry.enabled():
            report(problem,deadline,tool,iterations=attempts,core_size=size,
                   objective=sum(d['costs'][j]*best[names[f'x_{j}']] for j in range(n)) if best is not None else None,
                   values_factory=(lambda:dict(best)) if best is not None else None)
        if size==n:break
        size=min(n,max(size+1,int(size*setting(deadline,'expansion_factor',2))))
    return finish(tool,problem,deadline,best,status="unknown",receipt={"restricted_core_attempts":attempts,
        "final_core_size":size,"restricted_bounds_discarded":True,"relaxation_guided":True})
