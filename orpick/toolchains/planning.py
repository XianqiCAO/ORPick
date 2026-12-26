"""Cutting pattern pool and exact shared-scenario control adaptations."""
from copy import deepcopy
import math
import random

from .core import NotApplicable, better, complete, finish, new_ir, row, scip, var
from .representations import source_names
from .parameters import setting
from .domain_observation import report
from .transfer import initial_values, note_transfer
from . import telemetry


def pattern_pool(problem,deadline,tool="CUT_POOL"):
    d=problem.data;n=d["num_products"];L=d["machine_length"];rng=random.Random(deadline.seed)
    pool=set()
    for i,p in enumerate(d["products"]):
        for count in {1,p["N_i"]}:
            a=[0]*n;a[i]=count;pool.add(tuple(a))
    orders=[sorted(range(n),key=lambda i:d["products"][i]["length"],reverse=reverse) for reverse in (False,True)]
    for i in range(setting(deadline,'random_orders',min(100,max(10,n*2)))):
        a=list(range(n));rng.shuffle(a);orders.append(a)
    for order in orders:
        width=0;a=[0]*n
        for i in order:
            length=d["products"][i]["length"]
            a[i]=min(d["products"][i]["N_i"],int(math.floor((L-width+1e-10)/length)))
            width+=a[i]*length
        if any(a) and width<=L+1e-8:pool.add(tuple(a))
    pool=sorted(pool);ir=new_ir("open_ended_restricted_pattern_pool")
    for j,a in enumerate(pool):
        var(ir,f"use_{j}",cost=d["cost_setup_pattern"])
        var(ir,f"repeat_{j}","integer",0,d["M"],cost=d["cost_repetition"])
        ir["constraints"].append(row(f"activation_{j}",{f"repeat_{j}":1,f"use_{j}":-d["M"]},"<=",0))
    ir["constraints"].append(row("slots",{f"use_{j}":1 for j in range(len(pool))},"<=",d["num_patterns"]))
    for i,p in enumerate(d["products"]):
        x=var(ir,f"extra_{i}","continuous",0,None)
        ir["constraints"].append(row(f"coverage_{i}",{x:1,**{f"repeat_{j}":a[i] for j,a in enumerate(pool) if a[i]}},">=",p["demand"]))
    ir["constraints"].append(row("original_open_extra",{**{f"extra_{i}":1 for i in range(n)},
        **{f"repeat_{j}":-1 for j in range(len(pool))}},"<=",0))
    names=source_names(problem)
    def project(candidate):
        patterns=sorted([(round(candidate[f'repeat_{j}']),pool[j]) for j in range(len(pool)) if candidate[f'use_{j}']>.5],reverse=True)
        source={}
        for j in range(d['num_patterns']):
            z,a=patterns[j] if j<len(patterns) else (0,(0,)*n)
            source[f's[{j}]']=int(j<len(patterns));source[f'z[{j}]']=z
            for i,p in enumerate(d['products']):
                bits=max(1,math.ceil(math.log2(p['N_i']+1)))
                for bit in range(1,bits+1):
                    w=(a[i]>>(bit-1))&1
                    source[f'w_{i}_{j}_{bit}']=w;source[f'u_{i}_{j}_{bit}']=w*z
        for i in range(n):source[f'x[{i}]']=candidate[f'extra_{i}']
        return {canonical:source[name] for name,canonical in names.items()}
    def lift(original):
        values={v['name']:0. for v in ir['variables']};used=set()
        for j in range(d['num_patterns']):
            if original[names[f's[{j}]']]<=.5:continue
            pattern=tuple(sum(round(original[names[f'w_{i}_{j}_{bit}']])*2**(bit-1)
                for bit in range(1,max(1,math.ceil(math.log2(p['N_i']+1)))+1)) for i,p in enumerate(d['products']))
            if pattern not in pool:return None
            index=pool.index(pattern)
            if index in used:return None
            used.add(index);values[f'use_{index}']=1.;values[f'repeat_{index}']=original[names[f'z[{j}]']]
        for i in range(n):values[f'extra_{i}']=original[names[f'x[{i}]']]
        return values
    kwargs={}
    if telemetry.enabled() or getattr(deadline._root,'initial_incumbent_ref',None):
        kwargs=dict(original_projector=project,initial_mapper=lift)
    r=scip(ir,deadline,seconds=deadline.left*setting(deadline,'solve_fraction',.8),**kwargs);v=r.get("assignments");values=None
    if v is not None:
        patterns=sorted([(round(v[f"repeat_{j}"]),pool[j]) for j in range(len(pool)) if v[f"use_{j}"]>.5],reverse=True)
        names=source_names(problem);fixed={}
        for j in range(d["num_patterns"]):
            z,a=patterns[j] if j<len(patterns) else (0,(0,)*n)
            fixed[names[f"s[{j}]"]]=int(j<len(patterns));fixed[names[f"z[{j}]"]]=z
            for i,p in enumerate(d["products"]):
                bits=max(1,math.ceil(math.log2(p["N_i"]+1)))
                for k in range(1,bits+1):fixed[names[f"w_{i}_{j}_{k}"]]=(a[i]>>(k-1))&1
        for i in range(n):fixed[names[f"x[{i}]"]]=v[f"extra_{i}"]
        values=complete(problem,fixed,deadline)
    return finish(tool,problem,deadline,values,status="unknown",receipt={"pattern_pool_size":len(pool),
        "restricted_master_optimal":bool(r.get("solver_reported_optimal")),"global_optimality_claim":False,
        "continuous_open_end_extras_retained":True,"pricing_complete":False})


def mode_sequence(d,values,names):
    scene=d["scenarios"][0]
    return [max(range(len(scene["matrices"])),key=lambda k:values[names[f"mode_{t}_{k}"]]) for t in range(scene["horizon"])]


def replay(d,sequence):
    """Original continuous dynamics for every scenario, with full legal modes."""
    rewards=[]
    for scene in d["scenarios"]:
        T=scene["horizon"];M=len(scene["matrices"]);L=scene["minimum_dwell"]
        if len(sequence)!=T or any(type(k) is not int or not 0<=k<M for k in sequence):return None
        starts=[0]+[t for t in range(1,T) if sequence[t]!=sequence[t-1]]
        if any(b-a<L for a,b in zip(starts,starts[1:]+[T])):return None
        if len(starts)-1>scene["max_switches"]:return None
        if any(sequence.count(k)>cap for k,cap in enumerate(scene["mode_time_caps"])):return None
        state=scene["initial"][:]
        for t in range(T+1):
            bounds=scene.get("state_bounds")
            if bounds and any(v<lo-1e-7 or v>hi+1e-7 for v,(lo,hi) in zip(state,bounds[t])):return None
            if t<T:
                A=scene["matrices"][sequence[t]]
                state=[math.fsum(a*v for a,v in zip(line,state)) for line in A]
        rewards.append(math.fsum(a*b for a,b in zip(scene["reward"],state)))
    return min(rewards) if d["objective"]=="worst" else sum(rewards)/len(rewards)


def control_values(problem, sequence):
    """Encode the already evaluated dynamics; never start a recovery solve."""
    d=problem.data;names=source_names(problem);scene=d['scenarios'][0]
    T,M=scene['horizon'],len(scene['matrices'])
    if len(sequence)!=T:return None
    source={}
    for t,k in enumerate(sequence):
        for mode in range(M):
            source[f'mode_{t}_{mode}']=int(k==mode)
            source[f'start_{t}_{mode}']=int(k==mode and (t==0 or sequence[t-1]!=mode))
    rewards=[]
    for s,scene in enumerate(d['scenarios']):
        state=scene['initial'][:];prefix=f'scenario{s}_'
        for t in range(T+1):
            for j,value in enumerate(state):source[prefix+f'state_{t}_{j}']=value
            if t<T:
                for k in range(M):
                    for j,value in enumerate(state):source[prefix+f'product_{t}_{k}_{j}']=value if sequence[t]==k else 0.
                state=[math.fsum(a*v for a,v in zip(line,state)) for line in scene['matrices'][sequence[t]]]
        rewards.append(math.fsum(a*b for a,b in zip(scene['reward'],state)))
    if d['objective']=='worst':source['guaranteed_reward']=min(rewards)
    if set(source)!=set(names):return None
    return {names[n]:value for n,value in source.items()}


def control_blocks(problem,deadline,tool="CTRL_BLOCK"):
    d=problem.data;names=source_names(problem);scene=d["scenarios"][0]
    v=initial_values(problem,deadline)
    if v is not None:
        sequence=mode_sequence(d,v,names)
        if replay(d,sequence) is None:
            note_transfer(deadline,'rejected','transferred mode sequence failed full replay',target=tool)
            v=None
        else:note_transfer(deadline,'accepted','original mode sequence initializes block search',target=tool,mechanism='mode_sequence')
    if v is None:
        r=scip(problem.ir,deadline,seconds=deadline.left*setting(deadline,'initial_fraction',.3),profile="FEASIBILITY");v=r.get("assignments")
    if v is None:return finish(tool,problem,deadline,status="no_internal_seed")
    best=mode_sequence(d,v,names);z=replay(d,best)
    if z is None:raise RuntimeError("initial control sequence failed independent full replay")
    iteration=0;sweeps=0;stop=min(deadline.work_end,deadline.start+(deadline.end-deadline.start)*setting(deadline,'search_fraction',.8));T=len(best);M=len(scene["matrices"])
    report(problem,deadline,tool,objective=z,iterations=iteration,values_factory=lambda:control_values(problem,best))
    while __import__('time').monotonic()<stop and sweeps<setting(deadline,'max_sweeps',1000):
        sweeps+=1
        improved=False;starts=[0]+[t for t in range(1,T) if best[t]!=best[t-1]]
        intervals=list(zip(starts,starts[1:]+[T]))
        # Change a full mode block, or transfer one period at a boundary.
        trials=[]
        for a,b in intervals:
            for k in range(M):trials.append(best[:a]+[k]*(b-a)+best[b:])
        for boundary in starts[1:]:
            for t,k in ((boundary,best[boundary-1]),(boundary-1,best[boundary])):
                trial=best[:];trial[t]=k;trials.append(trial)
        for trial in trials:
            if __import__('time').monotonic()>=stop:break
            value=replay(d,trial);iteration+=1
            if value is not None and value>z+1e-10:best,z=trial,value;improved=True
            report(problem,deadline,tool,objective=z,iterations=iteration,sweeps=sweeps,
                   values_factory=lambda:control_values(problem,best))
        if not improved:break
    fixed={names[f"mode_{t}_{k}"]:int(best[t]==k) for t in range(T) for k in range(M)}
    return finish(tool,problem,deadline,complete(problem,fixed,deadline),status="feasible",receipt={"replay_candidates":iteration,
        "full_scenarios_replayed":len(d["scenarios"]),"state_quantization":False,"shared_mode_sequence":best})


def control_automaton(problem,deadline,tool="CTRL_AUTOMATON"):
    """Exact regular-language flow extension, coupled to the FULL state MILP.

    Run length is capped at L only in the discrete automaton; no continuous
    state is quantized and neither scenario count nor horizon is truncated.
    """
    d=problem.data;names=source_names(problem);scene=d["scenarios"][0]
    T,M,L=scene["horizon"],len(scene["matrices"]),scene["minimum_dwell"]
    if any((s["horizon"],len(s["matrices"]),s["minimum_dwell"])!=(T,M,L) for s in d["scenarios"]):
        raise NotApplicable("automaton expects a shared horizon/mode alphabet/dwell across scenarios")
    ir=deepcopy(problem.ir);states=[(k,r) for k in range(M) for r in range(1,L+1)]
    incoming={};outgoing={};layer_modes={};arcs=[]
    for t in range(T):
        if t==0:transitions=[(None,(k,1)) for k in range(M)]
        else:
            transitions=[]
            for k,r in states:
                transitions.append(((k,r),(k,min(L,r+1))))
                if r==L:transitions.extend([((k,r),(j,1)) for j in range(M) if j!=k])
        for index,(a,b) in enumerate(transitions):
            if t==T-1 and b[1]<L:continue
            arc=var(ir,f"__automaton_{t}_{index}")
            arcs.append((arc,t,a,b))
            incoming.setdefault((t,b),{})[arc]=1
            if a is not None:outgoing.setdefault((t-1,a),{})[arc]=1
            layer_modes.setdefault((t,b[0]),{})[arc]=1
    ir["constraints"].append(row("__automaton_source",{n:1 for (t,s),co in incoming.items() if t==0 for n in co},"==",1))
    for t in range(T-1):
        for s in states:
            co=dict(incoming.get((t,s),{}))
            co.update({n:-1 for n in outgoing.get((t,s),{})})
            ir["constraints"].append(row(f"__automaton_flow_{t}_{s[0]}_{s[1]}",co,"==",0))
    for t in range(T):
        for k in range(M):ir["constraints"].append(row(f"__automaton_mode_{t}_{k}",
            {**layer_modes.get((t,k),{}),names[f"mode_{t}_{k}"]:-1},"==",0))
    def lift(original):
        sequence=mode_sequence(d,original,names);out=dict(original)
        previous=None;run=0;states_by_time=[]
        for k in sequence:
            run=min(L,run+1) if previous is not None and previous[0]==k else 1
            current=(k,run);states_by_time.append((previous,current));previous=current
        for name,t,a,b in arcs:out[name]=int((a,b)==states_by_time[t])
        return out
    kwargs={}
    if telemetry.enabled() or getattr(deadline._root,'initial_incumbent_ref',None):
        kwargs={'original_projector':lambda candidate:{v['name']:candidate[v['name']] for v in problem.ir['variables']},
                'initial_mapper':lift}
    r=scip(ir,deadline,bound_scope='exact_equivalent',**kwargs);v=r.get("assignments")
    values={x["name"]:v[x["name"]] for x in problem.ir["variables"]} if v is not None else None
    return finish(tool,problem,deadline,values,status="optimal" if r.get("solver_reported_optimal") else "unknown",bound=r.get("reported_bound"),
                  receipt={"representation":"dwell_automaton_network+full_scenario_MILP","continuous_states_unchanged":True})
