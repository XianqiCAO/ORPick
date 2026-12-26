"""Complete capacitated location-routing heuristics and a restricted route master."""
from collections import defaultdict
import math
import random

from .core import SB, NotApplicable, finish, new_ir, row, scip, var,verify
from .representations import source_names
from .parameters import setting
from .tasks import active
from . import telemetry
from .domain_observation import report
from .transfer import initial_values, note_transfer


def distances(d):
    if d.get("distance_flag",0)!=0:raise NotApplicable("CLRP distance flag is not the reviewed floor(100*Euclidean) convention")
    coordinates=d["coordinates"]
    return [[math.isqrt(10000*((x-u)**2+(y-v)**2)) for u,v in coordinates] for x,y in coordinates]


def initial_assignment(problem,deadline):
    d=problem.data;m,n=d["depots"],d["customers"];c=distances(d)
    if any(q>d["vehicle_capacity"] for q in d["demand"]):return None,c
    ir=new_ir("clrp_outer_location_assignment")
    for k in range(m):var(ir,f"open_{k}",cost=d["opening_cost"][k])
    for i in range(n):
        for k in range(m):
            a=var(ir,f"assign_{i}_{k}",cost=2*c[k][m+i])
            ir["constraints"].append(row(a+"_open",{a:1,f"open_{k}":-1},"<=",0))
        ir["constraints"].append(row(f"unique_{i}",{f"assign_{i}_{k}":1 for k in range(m)},"==",1))
    for k in range(m):
        ir["constraints"].append(row(f"capacity_{k}",{f"open_{k}":-d["depot_capacity"][k],
            **{f"assign_{i}_{k}":d["demand"][i] for i in range(n)}},"<=",0))
    r=scip(ir,deadline,seconds=min(setting(deadline,'outer_time_cap_s',20),deadline.left*setting(deadline,'outer_fraction',.25)),profile="FEASIBILITY")
    v=r.get("assignments")
    return (None if v is None else [next(k for k in range(m) if v[f"assign_{i}_{k}"]>.5) for i in range(n)]),c


def route_assignment(d,c,assignment,*,priority=None,two_opt=True):
    m,n=d["depots"],d["customers"];routes=[]
    for k in range(m):
        left={i for i in range(n) if assignment[i]==k}
        while left:
            route=[k];load=0
            while True:
                feasible=[i for i in left if load+d["demand"][i]<=d["vehicle_capacity"]]
                if not feasible:break
                i=min(feasible,key=lambda i:(c[route[-1]][m+i],0 if priority is None else priority[i],i))
                route.append(m+i);left.remove(i);load+=d["demand"][i]
            if len(route)==1:raise ValueError("customer exceeds vehicle capacity")
            route.append(k)
            # Exact matrix 2-opt within a depot route.
            changed=two_opt
            while changed:
                changed=False
                for a in range(1,len(route)-2):
                    for b in range(a+1,len(route)-1):
                        if c[route[a-1]][route[b]]+c[route[a]][route[b+1]]<c[route[a-1]][route[a]]+c[route[b]][route[b+1]]:
                            route[a:b+1]=reversed(route[a:b+1]);changed=True;break
                    if changed:break
            routes.append(route)
    return routes


def route_cost(d,c,routes):
    opened={r[0] for r in routes}
    return sum(d["opening_cost"][k] for k in opened)+sum(d["route_cost"]+sum(c[a][b] for a,b in zip(r,r[1:])) for r in routes)


def encode(problem,routes):
    d=problem.data;m,n=d["depots"],d["customers"];names=source_names(problem)
    values={v["name"]:0.0 for v in problem.ir["variables"]}
    for i in range(m,m+n):values[names[f"h_{i}"]]=1
    for route in routes:
        k=route[0]
        if route[-1]!=k:raise ValueError("CLRP route must return to its own depot")
        values[names[f"open_{k}"]]=1
        remaining=sum(d["demand"][v-m] for v in route[1:-1])
        for a,b in zip(route,route[1:]):
            values[names[f"x_{a}_{b}"]]=1;values[names[f"f_{a}_{b}"]]=remaining
            if b>=m:
                i=b-m;values[names[f"a_{b}_{k}"]]=1;values[names[f"h_{b}"]]=k+1;remaining-=d["demand"][i]
    return values


def _incumbent_routes(problem,values):
    """Read existing physical routes without changing their order or solving."""
    d=problem.data;m,n=d['depots'],d['customers'];names=source_names(problem)
    arcs=set();successors=defaultdict(list);incoming=defaultdict(int)
    for name,canonical in names.items():
        if name.startswith('x_') and values[canonical]>.5:
            _,a,b=name.split('_');a,b=int(a),int(b)
            if not (0<=a<m+n and 0<=b<m+n) or a==b or a<m and b<m:
                raise ValueError('incoming_route_arc_outside_original_graph')
            arcs.add((a,b));successors[a].append(b);incoming[b]+=1
    if any(len(successors[i])!=1 or incoming[i]!=1 for i in range(m,m+n)):
        raise ValueError('incoming_customer_requires_unique_successor_and_predecessor')
    routes=[];seen=set();used=set();assignment=[None]*n;depot_load=[0]*m
    for k in range(m):
        for start in sorted(successors[k]):
            route=[k];v=start;previous=k;load=0
            while v>=m:
                if v in seen:raise ValueError('incoming_route_cycle_or_duplicate_customer')
                seen.add(v);used.add((previous,v));route.append(v)
                selected=[q for q in range(m) if values[names[f'a_{v}_{q}']]>.5]
                if selected!=[k]:raise ValueError('incoming_route_assignment_mismatch')
                assignment[v-m]=k;load+=d['demand'][v-m]
                previous,v=v,successors[v][0]
            if v!=k:raise ValueError('incoming_route_returns_to_another_depot')
            if load>d['vehicle_capacity']:raise ValueError('incoming_route_vehicle_capacity')
            used.add((previous,k));route.append(k);routes.append(route);depot_load[k]+=load
    if seen!=set(range(m,m+n)) or used!=arcs:
        raise ValueError('incoming_routes_do_not_cover_original_arcs_and_customers')
    if any(q>d['depot_capacity'][k] for k,q in enumerate(depot_load)):
        raise ValueError('incoming_route_depot_capacity')
    c=distances(d)
    original_z=SB.evaluate_expression(problem.ir['objective']['expression'],values)/problem.objective_scale
    if not math.isclose(route_cost(d,c,routes),original_z,rel_tol=1e-9,abs_tol=1e-7):
        raise ValueError('incoming_routes_do_not_preserve_original_objective')
    return routes,assignment,c


def _initial_routes(problem,deadline,tool,*,keep_routes):
    incoming=initial_values(problem,deadline)
    if incoming is not None:
        try:routes,assignment,c=_incumbent_routes(problem,incoming)
        except (KeyError,ValueError,TypeError,IndexError) as exc:
            note_transfer(deadline,'unsupported',str(exc)[:200],target=tool)
        else:
            note_transfer(deadline,'accepted','original_routes_as_current_and_best' if keep_routes else 'original_depot_assignment_as_initialization',target=tool)
            return assignment,c,routes if keep_routes else None
    report(problem,deadline,tool,phase='initializing')
    assignment,c=initial_assignment(problem,deadline)
    return assignment,c,None


def two_level(problem,deadline,tool="CLRP_TWOLEVEL"):
    assignment,c,_=_initial_routes(problem,deadline,tool,keep_routes=False)
    if assignment is None:return finish(tool,problem,deadline,status="outer_assignment_failed")
    report(problem,deadline,tool,phase='constructing_routes')
    routes=route_assignment(problem.data,c,assignment,two_opt=False if active(deadline,'F') else setting(deadline,'two_opt',True))
    if telemetry.enabled():
        report(problem,deadline,tool,objective=route_cost(problem.data,c,routes),values_factory=lambda:encode(problem,routes),routes=len(routes))
    return finish(tool,problem,deadline,encode(problem,routes),status="feasible",receipt={"routes":routes,
        "outer_depot_and_assignment":True,"inner_capacity_routes":True,"algorithm":"location_assignment_MIP+nearest_neighbor+2opt"})


def alns(problem,deadline,tool="CLRP_ALNS",*,return_pool=False):
    assignment,c,routes=_initial_routes(problem,deadline,tool,keep_routes=True);d=problem.data;rng=random.Random(deadline.seed)
    if assignment is None:
        if return_pool:return None,c,[]
        return finish(tool,problem,deadline,status="outer_assignment_failed")
    current=assignment[:]
    if routes is None:
        report(problem,deadline,tool,phase='constructing_routes')
        routes=route_assignment(d,c,current,two_opt=False if active(deadline,'F') else setting(deadline,'two_opt',True))
    if active(deadline,'F'):verify(problem,encode(problem,routes),deadline=deadline)
    best_routes=routes;best_z=route_cost(d,c,routes)
    pool={tuple(r) for r in routes};weights=[1.0,1.0];iterations=0;current_z=best_z
    report(problem,deadline,tool,objective=best_z,iterations=iterations,values_factory=lambda:encode(problem,best_routes),routes=len(best_routes))
    stop=min(deadline.work_end,deadline.start+(deadline.end-deadline.start)*setting(deadline,'search_fraction',.55 if return_pool else .95))
    while __import__('time').monotonic()<stop and iterations<setting(deadline,'max_iterations',max(50,5*d["customers"])):
        operator=rng.choices([0,1],weights=weights)[0]
        trial=current[:]
        count=max(1,min(d["customers"],setting(deadline,'destroy_size',int(math.sqrt(d["customers"])))))
        if operator==0:destroy=rng.sample(range(d["customers"]),count)
        else:
            depot=rng.randrange(d["depots"]);destroy=[i for i,k in enumerate(trial) if k==depot]
            rng.shuffle(destroy);destroy=destroy[:count]
        load=[sum(d["demand"][i] for i,k0 in enumerate(trial) if k0==k and i not in destroy) for k in range(d["depots"])]
        rng.shuffle(destroy);valid=True
        for i in destroy:
            candidates=[k for k in range(d["depots"]) if load[k]+d["demand"][i]<=d["depot_capacity"][k]]
            if not candidates:valid=False;break
            # Randomized regret repair considers opening and complete depot cap.
            k=min(candidates,key=lambda k:2*c[k][d["depots"]+i]+(d["opening_cost"][k] if not load[k] else 0)+rng.random()*max(1,best_z)*setting(deadline,'repair_noise',.01))
            trial[i]=k;load[k]+=d["demand"][i]
        if not valid:
            iterations+=1
            report(problem,deadline,tool,objective=best_z,iterations=iterations,values_factory=lambda:encode(problem,best_routes),repair_feasible=False)
            continue
        candidate=route_assignment(d,c,trial,priority=[rng.random() for i in trial],two_opt=setting(deadline,'two_opt',True));z=route_cost(d,c,candidate)
        pool.update(tuple(r) for r in candidate)
        reward=0
        if z<best_z:best_routes,best_z=candidate,z;reward=5
        temp=max(1,best_z*setting(deadline,'temperature_fraction',.02)/(1+iterations/setting(deadline,'cooling_steps',20)))
        if z<current_z or rng.random()<math.exp(min(0,(current_z-z)/temp)):current,current_z=trial,z;reward+=1
        rate=setting(deadline,'adaptation_rate',.1)
        weights[operator]=(1-rate)*weights[operator]+rate*(1+reward);iterations+=1
        report(problem,deadline,tool,objective=best_z,iterations=iterations,values_factory=lambda:encode(problem,best_routes),
               current_objective=current_z,routes=len(best_routes),repair_feasible=True)
    if return_pool:return best_routes,c,sorted(pool)
    return finish(tool,problem,deadline,encode(problem,best_routes),status="feasible",receipt={"iterations":iterations,
        "routes":best_routes,"cross_depot_destroy_repair":True,"adaptive_operator_weights":weights})


def route_pool(problem,deadline,tool="CLRP_ROUTEPOOL"):
    best,c,pool=alns(problem,deadline,tool=tool,return_pool=True);d=problem.data;m,n=d["depots"],d["customers"]
    if best is None:return finish(tool,problem,deadline,status="route_pool_seed_failed")
    # Universal singleton routes enrich the pool without fixing an assignment.
    pool=sorted(set(pool)|{(k,m+i,k) for k in range(m) for i in range(n) if d["demand"][i]<=d["vehicle_capacity"]})
    ir=new_ir("clrp_restricted_route_master")
    for k in range(m):var(ir,f"open_{k}",cost=d["opening_cost"][k])
    cover=defaultdict(dict);capacity=defaultdict(dict)
    for index,r in enumerate(pool):
        name=var(ir,f"route_{index}",cost=d["route_cost"]+sum(c[a][b] for a,b in zip(r,r[1:])))
        k=r[0];load=sum(d["demand"][v-m] for v in r[1:-1]);capacity[k][name]=load
        ir["constraints"].append(row(name+"_open",{name:1,f"open_{k}":-1},"<=",0))
        for v in r[1:-1]:cover[v-m][name]=1
    for i in range(n):ir["constraints"].append(row(f"cover_{i}",cover[i],"==",1))
    for k in range(m):ir["constraints"].append(row(f"depot_capacity_{k}",{**capacity[k],f"open_{k}":-d["depot_capacity"][k]},"<=",0))
    kwargs={}
    if telemetry.enabled():
        kwargs['original_projector']=lambda native:encode(problem,[list(pool[i]) for i in range(len(pool)) if native[f'route_{i}']>.5])
    r=scip(ir,deadline,**kwargs);v=r.get("assignments")
    if v is not None:
        candidate=[list(pool[i]) for i in range(len(pool)) if v[f"route_{i}"]>.5]
        if route_cost(d,c,candidate)<route_cost(d,c,best):best=candidate
    return finish(tool,problem,deadline,encode(problem,best),status="feasible",receipt={"route_pool_size":len(pool),
        "restricted_master_optimal":bool(r.get("solver_reported_optimal")),"global_optimality_claim":False,"routes":best})
