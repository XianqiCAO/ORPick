"""Incompatible-family parallel batching: interval CP, slot MIP and ILS."""
from collections import defaultdict
from copy import deepcopy
from decimal import Decimal
import math
import random

from .core import finish, new_ir, row, scip, var,verify
from .parameters import setting
from .tasks import active as task_active,record_bound,TaskSatisfied
from .domain_observation import report
from .transfer import initial_values,note_transfer
from . import telemetry
from .representations import source_names
from ..datasets.batch_v1 import encode_schedule,decode


def slots(d):
    groups = defaultdict(list)
    for j, job in enumerate(d["jobs"]):
        groups[job["family"]].append(j)
    return [(family, members, d["jobs"][members[0]]["processing"])
            for family, members in groups.items() for _ in members]


def _encode(problem, schedule):
    # The original anchor formulation fixes the batch containing job 1 to
    # machine zero. Identical-machine relabeling is exact, not a repair.
    schedule = deepcopy(schedule)
    first = next(b for b in schedule["batches"] if 1 in b["jobs"])["machine"]
    for b in schedule["batches"]:
        b["machine"] = 0 if b["machine"] == first else first if b["machine"] == 0 else b["machine"]
    return encode_schedule(problem.data, schedule, problem.ir)


def _slot_schedule(d, bs, value):
    batches=[]
    for b,(f,members,p) in enumerate(bs):
        js=[j+1 for j in members if value(f'job_{j}_{b}')>.5]
        if js:
            batches.append(dict(jobs=js,start=value(f'start_{b}'),
                machine=next(m for m in range(d['machines']) if value(f'machine_{b}_{m}')>.5)))
    return dict(batches=batches)


def _slot_start(problem, original, bs, ir=None):
    """Lift a verified physical schedule into complete equivalent slot values."""
    names=source_names(problem)
    schedule=decode(problem.data,{source:original[canonical] for source,canonical in names.items()});d=problem.data
    out={v['name']:0. for v in ir['variables']} if ir is not None else {}
    used=set()
    for batch in schedule['batches']:
        jobs=[j-1 for j in batch['jobs']]
        family=d['jobs'][jobs[0]]['family']
        b=next(b for b,(f,members,p) in enumerate(bs) if b not in used and f==family)
        start=batch['start']
        if not math.isfinite(start) or abs(start-round(start))>1e-5:return None
        used.add(b);out[f'active_{b}']=1;out[f'start_{b}']=round(start)
        out[f'machine_{b}_{batch["machine"]}']=1
        for j in jobs:
            out[f'job_{j}_{b}']=1
            out[f'tardy_{j}']=max(0,round(start)+d['jobs'][j]['processing']-d['jobs'][j]['due'])
    if ir is not None:
        for b in range(len(bs)):
            for k in range(b+1,len(bs)):
                out[f'order_{b}_{k}']=int(out[f'start_{b}']<=out[f'start_{k}'])
    return out


def cp_batch(problem, deadline, tool="BATCH_CP"):
    from ortools.sat.python import cp_model
    d = problem.data
    jobs, bs, M = d["jobs"], slots(d), d["machines"]
    H = max(j["release"] for j in jobs)+sum(j["processing"] for j in jobs)
    model = cp_model.CpModel()
    starts, machines, assignments, intervals,actives = {}, {}, {}, defaultdict(list),{}
    for b, (f, members, p) in enumerate(bs):
        active = model.NewBoolVar(f"active_{b}")
        actives[b]=active
        starts[b] = model.NewIntVar(0, H-p, f"start_{b}")
        model.Add(starts[b] == 0).OnlyEnforceIf(active.Not())
        aa = []
        for j in members:
            x = model.NewBoolVar(f"assign_{j}_{b}")
            assignments[j,b] = x
            aa.append(x)
            model.Add(starts[b] >= jobs[j]["release"]).OnlyEnforceIf(x)
        model.Add(sum(aa) <= d["max_batch_size"]*active)
        model.Add(sum(aa) >= active)
        for m in range(M):
            a = model.NewBoolVar(f"machine_{b}_{m}")
            machines[b,m] = a
            intervals[m].append(model.NewOptionalFixedSizeIntervalVar(starts[b], p, a, f"interval_{b}_{m}"))
        model.Add(sum(machines[b,m] for m in range(M)) == active)
    tardy, objective = {}, []
    for j, job in enumerate(jobs):
        model.Add(sum(x for (k,b),x in assignments.items() if k == j) == 1)
        t = model.NewIntVar(0, max(0,H-job["due"]), f"tardy_{j}")
        tardy[j] = t
        for (k,b), x in assignments.items():
            if k == j:
                model.Add(t >= starts[b]+job["processing"]-job["due"]).OnlyEnforceIf(x)
        coefficient = Decimal(job["weight"])*100
        if coefficient != int(coefficient):
            raise ValueError("batch weights must retain exact source hundredths")
        objective.append(int(coefficient)*t)
    for m in range(M):
        model.AddNoOverlap(intervals[m])
    model.Minimize(sum(objective))
    original=initial_values(problem,deadline)
    if original is not None:
        lifted=_slot_start(problem,original,bs)
        if lifted is not None:
            for b,v in actives.items():model.AddHint(v,int(lifted.get(f'active_{b}',0)))
            for b,v in starts.items():model.AddHint(v,int(lifted.get(f'start_{b}',0)))
            for (j,b),v in assignments.items():model.AddHint(v,int(lifted.get(f'job_{j}_{b}',0)))
            for (b,m),v in machines.items():model.AddHint(v,int(lifted.get(f'machine_{b}_{m}',0)))
            for j,v in tardy.items():model.AddHint(v,int(lifted.get(f'tardy_{j}',0)))
            note_transfer(deadline,'accepted','verified batching schedule submitted as CP hints',target=tool,mechanism='cp_hint',acceptance_standard='registered_with_model')
        else:note_transfer(deadline,'rejected','batching schedule cannot be represented with integer CP starts',target=tool)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 8
    solver.parameters.random_seed = deadline.seed
    solver.parameters.max_memory_in_mb = int(deadline.memory_mb)
    solver.parameters.max_time_in_seconds = max(.001, deadline.left)
    solver.parameters.relative_gap_limit = setting(deadline,'relative_gap',0)
    if task_active(deadline,'F'):solver.parameters.stop_after_first_solution=True
    callback=None
    if telemetry.enabled():
        class Progress(cp_model.CpSolverSolutionCallback):
            def on_solution_callback(self):
                objective_value=self.ObjectiveValue()/problem.objective_scale
                bound_value=self.BestObjectiveBound()
                record_bound(problem,deadline,bound_value,scope='exact_equivalent',engine='CP-SAT',
                    origin='live complete batching interval model bound')
                def values():
                    schedule=_slot_schedule(d,bs,lambda name:self.Value(
                        assignments[int(name.split('_')[1]),int(name.split('_')[2])] if name.startswith('job_') else
                        starts[int(name.split('_')[1])] if name.startswith('start_') else
                        machines[int(name.split('_')[1]),int(name.split('_')[2])]))
                    return _encode(problem,schedule)
                try:report(problem,deadline,tool,objective=objective_value,
                    reported_bound=bound_value/problem.objective_scale,bound_scope='exact_equivalent',values_factory=values)
                except TaskSatisfied:self.StopSearch()
                except Exception as exc:
                    telemetry.update(source='CP-SAT:'+tool,observation_error=type(exc).__name__)
        callback=Progress()
        if hasattr(solver,'best_bound_callback'):
            def bound_progress(value):
                try:
                    value=float(value)
                    if not math.isfinite(value):return
                    record_bound(problem,deadline,value,scope='exact_equivalent',engine='CP-SAT',
                        origin='live complete batching interval model bound; no candidate verification')
                    telemetry.update(phase='searching',source='CP-SAT:'+tool,
                        reported_bound=value/problem.objective_scale,bound_scope='exact_equivalent')
                except TaskSatisfied:solver.StopSearch()
                except Exception as exc:
                    telemetry.update(source='CP-SAT:'+tool,bound_observation_error=type(exc).__name__)
            solver.best_bound_callback=bound_progress
        telemetry.update(phase='searching',source=tool)
    code = (solver.Solve(model,callback) if callback is not None else solver.Solve(model)) if deadline.left > 0 else None
    schedule, values = None, None
    if code in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        record_bound(problem,deadline,solver.BestObjectiveBound(),scope='exact_equivalent',
            engine='CP-SAT',origin='complete original batching interval model; exact hundredth objective')
        batches = []
        for b in range(len(bs)):
            members = [j+1 for (j,k),x in assignments.items() if k == b and solver.Value(x)]
            if members:
                batches.append(dict(jobs=members, machine=next(m for m in range(M) if solver.Value(machines[b,m])),
                                    start=solver.Value(starts[b])))
        schedule = dict(batches=batches)
        values = _encode(problem, schedule)
    return finish(tool, problem, deadline, values, status="optimal" if code == cp_model.OPTIMAL else "unknown",
                  bound=solver.BestObjectiveBound() if code in (cp_model.FEASIBLE,cp_model.OPTIMAL) else None,
                  receipt={"native_intervals":True,"family_batch_capacity_retained":True,"schedule":schedule})


def slot_ir(d):
    jobs, bs, M = d["jobs"], slots(d), d["machines"]
    H = max(j["release"] for j in jobs)+sum(j["processing"] for j in jobs)
    ir = new_ir("parallel_family_batch_slots")
    assign = defaultdict(dict)
    for b, (f, members, p) in enumerate(bs):
        a = var(ir, f"active_{b}")
        s = var(ir, f"start_{b}", "integer", 0, H-p)
        capacity = {a:-d["max_batch_size"]}
        nonempty = {a:-1}
        for j in members:
            x = var(ir, f"job_{j}_{b}")
            assign[j][x] = 1
            capacity[x] = nonempty[x] = 1
            ir["constraints"].append(row(x+"_release", {s:1,x:-H}, ">=", jobs[j]["release"]-H))
        ir["constraints"] += [row(a+"_capacity",capacity,"<=",0),row(a+"_nonempty",nonempty,">=",0)]
        for m in range(M):
            var(ir, f"machine_{b}_{m}")
        ir["constraints"].append(row(a+"_machine", {a:-1,**{f"machine_{b}_{m}":1 for m in range(M)}},"==",0))
    for j, job in enumerate(jobs):
        ir["constraints"].append(row(f"assign_{j}",assign[j],"==",1))
        t = var(ir,f"tardy_{j}","integer",0,max(0,H-job["due"]),int(Decimal(job["weight"])*100))
        for x in assign[j]:
            b = int(x.rsplit("_",1)[1])
            ir["constraints"].append(row(x+"_tardy",{t:1,f"start_{b}":-1,x:-H},">=",job["processing"]-job["due"]-H))
    for b in range(len(bs)):
        for k in range(b+1,len(bs)):
            order = var(ir,f"order_{b}_{k}")
            for m in range(M):
                a,z = f"machine_{b}_{m}",f"machine_{k}_{m}"
                ir["constraints"] += [row(f"before_{b}_{k}_{m}",{f"start_{b}":1,f"start_{k}":-1,order:H,a:H,z:H},"<=",3*H-bs[b][2]),
                                      row(f"after_{b}_{k}_{m}",{f"start_{k}":1,f"start_{b}":-1,order:-H,a:H,z:H},"<=",2*H-bs[k][2])]
    return ir,bs


def slot_batch(problem,deadline,tool="BATCH_SLOT"):
    ir,bs = slot_ir(problem.data)
    kwargs={}
    if telemetry.enabled() or getattr(deadline._root,'initial_incumbent_ref',None):
        kwargs={'original_projector':lambda candidate:_encode(problem,_slot_schedule(problem.data,bs,candidate.__getitem__)),
                'initial_mapper':lambda original:_slot_start(problem,original,bs,ir)}
    r = scip(ir,deadline,bound_scope='exact_equivalent',**kwargs)
    v,values = r.get("assignments"),None
    if v is not None:
        batches=[]
        for b,(f,members,p) in enumerate(bs):
            js=[j+1 for j in members if v[f"job_{j}_{b}"]>.5]
            if js:
                batches.append(dict(jobs=js,start=v[f"start_{b}"],machine=next(m for m in range(problem.data["machines"]) if v[f"machine_{b}_{m}"]>.5)))
        values=_encode(problem,dict(batches=batches))
    return finish(tool,problem,deadline,values,status="optimal" if r.get("solver_reported_optimal") else "unknown",bound=r.get("reported_bound"),
                  receipt={"alternative_slot_formulation":True})


def ils_batch(problem,deadline,tool="BATCH_ILS"):
    d,rng=problem.data,random.Random(deadline.seed)
    jobs=d["jobs"]
    order=sorted(range(len(jobs)),key=lambda j:(jobs[j]["due"],jobs[j]["release"],-float(jobs[j]["weight"])))
    if getattr(deadline._root,'initial_incumbent_ref',None):
        note_transfer(deadline,'unsupported','arbitrary batching schedules do not uniquely initialize the fixed dispatch order',target=tool)
    def schedule(sequence):
        batches=[]
        for j in sequence:
            family=jobs[j]["family"]
            target=next((b for b in reversed(batches) if jobs[b[0]]["family"]==family and len(b)<d["max_batch_size"]),None)
            if target is None:batches.append([j])
            else:target.append(j)
        available=[0]*d["machines"];out=[];cost=0
        for b in batches:
            m=min(range(d["machines"]),key=lambda m:available[m])
            start=max(available[m],max(jobs[j]["release"] for j in b));end=start+jobs[b[0]]["processing"]
            available[m]=end
            cost+=sum(float(jobs[j]["weight"])*max(0,end-jobs[j]["due"]) for j in b)
            out.append(dict(jobs=[j+1 for j in b],machine=m,start=start))
        return cost,dict(batches=out)
    best_z,best=schedule(order);iteration=0
    if task_active(deadline,'F'):verify(problem,_encode(problem,best),deadline=deadline)
    report(problem,deadline,tool,objective=best_z,iterations=iteration,values_factory=lambda:_encode(problem,best))
    while deadline.left>.002 and iteration<setting(deadline,'max_iterations',max(50,10*len(jobs))):
        candidate=order[:]
        if len(candidate)>1:
            a,b=rng.sample(range(len(candidate)),2);candidate[a],candidate[b]=candidate[b],candidate[a]
        z,s=schedule(candidate)
        if z<best_z-1e-9:best_z,best,order=z,s,candidate
        elif iteration%setting(deadline,'perturb_every',20)==setting(deadline,'perturb_every',20)-1:rng.shuffle(order)
        iteration+=1
        report(problem,deadline,tool,objective=best_z,iterations=iteration,values_factory=lambda:_encode(problem,best))
    return finish(tool,problem,deadline,_encode(problem,best),status="feasible",receipt={"iterations":iteration,"schedule":best,"algorithm":"EDD_family_regroup_machine_dispatch_ILS"})
