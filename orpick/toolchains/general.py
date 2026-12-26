"""Budgeted full-model tools, primal neighborhoods and valid LP Benders cuts."""
from copy import deepcopy
from collections import defaultdict
import math
import re
import sys
import time
import warnings

import numpy as np

from .core import (NotApplicable, SB, better, complete, finish, new_ir,
                   restricted_ir, row, scip, var, verify)
from .parameters import setting
from ..core.diagnostics import emit
from .tasks import active,record_bound,validate_lp_duals


def _session_progress(deadline, phase, **metrics):
    if getattr(deadline._root,'session',None) is not None:
        from .telemetry import update
        update(phase=phase,source='recipe',**metrics)


def direct(problem, deadline, tool):
    _session_progress(deadline,'direct_search',recipe=tool)
    native_options={}
    requested_initial=getattr(deadline._root,'initial_incumbent_ref',None)
    if tool in {'U02','U05'}:
        if getattr(deadline._root,'session',None) is not None:
            candidate_observation_state = {}
            def observe_candidate(values):
                # Native reports are not accepted artifacts until original verification.
                if active(deadline, 'Q'):
                    from .domain_observation import _verification_interval, _publish_cost
                    state, root = candidate_observation_state, deadline._root
                    interval, _ = _verification_interval(root, state, 1.)
                    _publish_cost(root, state, 1., source=tool + '_original_observation_cost')
                    now = time.monotonic()
                    if now - state.get('attempted_at', -math.inf) < interval:
                        return
                    state['attempted_at'] = now
                    state['encoding_attempts'] = state.get('encoding_attempts', 0) + 1
                    started = time.monotonic()
                    try:
                        verify(problem,values,deadline=deadline)
                    finally:
                        state['verification_wall_s'] = state.get('verification_wall_s', 0.) + time.monotonic() - started
                        state['original_checks'] = state.get('original_checks', 0) + 1
                        _publish_cost(root, state, 1., source=tool + '_original_observation_cost')
                    return
                verify(problem,values,deadline=deadline)
            native_options['native_candidate_observer']=observe_candidate
            def observe_bound(value):
                record_bound(problem,deadline,value,scope='full_original',engine=tool,
                             origin='live native full-model global bound')
            native_options['native_bound_observer']=observe_bound
        if requested_initial:
            from .transfer import initial_values
            supplied=initial_values(problem,deadline)
            if supplied is not None:native_options['initial_solution']=supplied
    profiles = {"U06": "FEASIBILITY", "U07": "OPTIMALITY"}
    if tool in ("U01", "U04", "U06", "U07"):
        r = scip(problem.ir, deadline, profile=profiles.get(tool),
                 extra={"presolving/maxrounds": 0} if tool == "U04" else None)
    elif tool == "U05":
        from ..datasets.source_tasks.frontier_scale.cp_sat_backend import solve
        r = solve(problem.ir, time_limit_s=deadline.left, memory_limit_mb=deadline.memory_mb,
                  threads=8, seed=deadline.seed, relative_gap=setting(deadline,'relative_gap',0),
                  **native_options,
                  **({'stop_after_first_solution':True} if active(deadline,'F') else {}))
        if requested_initial:
            from .transfer import note_native_import
            note_native_import(deadline,r.get('initial_solution'),tool)
    elif tool == "U02":
        # macOS OR-Tools and highspy bundle different libhighs builds. Import
        # OR-Tools first only on macOS. Linux must leave highspy's first load
        # to its existing DEEPBIND loader, before another libhighs is resident.
        if sys.platform == 'darwin':
            try:
                from ortools.sat.python import cp_model
            except ImportError:
                pass
        import tempfile
        from ..datasets.source_tasks.frontier_scale.highs_sparse import solve_ir
        with tempfile.TemporaryDirectory(prefix="orpick-highs-") as tmp:
            remaining = deadline.left
            if remaining <= 0:
                return finish(tool, problem, deadline, status="timeout",
                              receipt={"stopped_stage": "highs_backend_entry", "optimizer_calls": 0})
            r0 = solve_ir(problem.ir, time_limit_s=remaining, deadline_monotonic=deadline.work_end,
                          log_path=tmp + "/highs.log", seed=deadline.seed, relative_gap=setting(deadline,'relative_gap',0),
                          **native_options,
                          **({'solution_limit':1} if active(deadline,'F') else {}))
        if requested_initial:
            from .transfer import note_native_import
            note_native_import(deadline,r0.metadata.get('initial_solution'),tool)
        names = r0.metadata.get("canonical_variable_order", [v["name"] for v in problem.ir["variables"]])
        r = dict(assignments=None if r0.assignment is None else dict(zip(names, map(float, r0.assignment))),
                 solver_reported_optimal=r0.status == "optimal", reported_bound=r0.reported_bound,
                 raw_status=r0.native_model_status or r0.status,native_summary=r0.summary())
    elif tool == "U03":
        from ..datasets.source_tasks.frontier_scale.cbc_backend import solve
        candidate_ir=problem.ir
        if active(deadline,'F'):
            # CBC's supported wrapper has no solution-limit setter. A zero
            # objective keeps exactly the feasible set and closes at any
            # feasible incumbent. Original cost is recomputed by verify.
            candidate_ir=deepcopy(problem.ir)
            candidate_ir['objective']['expression']={'constant':0.,'linear':{},'quadratic':[]}
        r = solve(candidate_ir, time_limit_s=deadline.left, memory_limit_mb=deadline.memory_mb,
                  threads=8, seed=deadline.seed, relative_gap=setting(deadline,'relative_gap',0))
        if active(deadline,'F'):
            r['reported_bound']=None;r['solver_reported_optimal']=False
            r['task_stop_mechanism']='zero_objective_same_feasible_set'
    else:
        raise NotApplicable("unknown direct tool")
    status = "optimal" if r.get("solver_reported_optimal") else str(r.get("raw_status", "unknown"))
    if tool == "U03":
        # Keep MPSolver's numeric status in the backend receipt. The public
        # contract must retain the backend's timeout/failure classification,
        # including paths that never reached Solve and have raw_status=None.
        status = "backend_error" if r.get("termination") == "backend_error" else r["status"]
        if active(deadline,'F') and r.get('assignments') is not None and status in {'optimal','feasible'}:status='feasible'
    elif tool == "U05":
        # Numeric CP-SAT codes are native evidence, not public status names.
        name=r.get('raw_status_name')
        if r.get('termination')=='backend_error':status='backend_error'
        elif name in {'OPTIMAL','FEASIBLE','INFEASIBLE','UNKNOWN','MODEL_INVALID','build_time_limit'}:
            status=name.lower()
        else:status='unknown'
    if tool in {'U02','U03','U05'}:
        record_bound(problem,deadline,r.get('reported_bound'),scope='full_original',engine=tool,origin='native full-model global bound')
    return finish(tool, problem, deadline, r.get("assignments"),
                  status=status,
                  bound=r.get("reported_bound"), receipt={"backend": r})


def decision_blocks(problem, names, *, width=8):
    """Generic matrix-connected blocks; family adapters supply natural blocks."""
    allowed = set(names)
    supplied = problem.metadata.get("decision_blocks")
    if supplied:
        blocks = [set(b) & allowed for b in supplied]
        covered = set().union(*blocks) if blocks else set()
        blocks += [{n} for n in names if n not in covered]
        return [b for b in blocks if b]
    adjacency = defaultdict(set)
    for r in problem.ir["constraints"]:
        members = sorted(set(r["expression"].get("linear", {})) & allowed)
        # A row can be huge: neighboring entries form a connected skeleton,
        # rather than materializing a quadratic clique.
        for a, b in zip(members, members[1:]):
            adjacency[a].add(b)
            adjacency[b].add(a)
    remaining, blocks = set(names), []
    while remaining:
        start = min(remaining)
        queue, block = [start], set()
        while queue and len(block) < width:
            n = queue.pop(0)
            if n not in remaining:
                continue
            remaining.remove(n)
            block.add(n)
            queue.extend(sorted(adjacency[n] & remaining))
        blocks.append(block)
    return blocks


def neighborhood(problem, deadline, tool, *, local_branch=False, blocks=None):
    _session_progress(deadline,'neighborhood_initialization',recipe=tool)
    integer = [v["name"] for v in problem.ir["variables"] if v["type"] != "continuous"]
    binary = [v["name"] for v in problem.ir["variables"] if v["type"] == "binary"]
    if not integer or local_branch and not binary:
        raise NotApplicable("neighborhood needs original integer/binary decisions")
    from .transfer import initial_values,note_transfer
    best=initial_values(problem,deadline)
    if best is not None:
        note_transfer(deadline,'accepted','original_incumbent_used_as_neighborhood_center',target=tool,
                      mechanism='hamming_neighborhood' if local_branch else 'fix_and_optimize')
        initial={'assignments':best,'solver_reported_optimal':False,'external_initial_incumbent':True}
    else:
        initial = scip(problem.ir, deadline, seconds=min(deadline.left * setting(deadline,'initial_fraction',.3), setting(deadline,'initial_time_cap_s',30)), profile="FEASIBILITY")
        best = initial.get("assignments")
    if best is None:
        return finish(tool, problem, deadline, status="no_internal_seed",
                      receipt={"initialization": initial, "reference_solution_used": False})
    if initial.get("solver_reported_optimal"):
        return finish(tool, problem, deadline, best, status="optimal", bound=initial.get("reported_bound"))
    blocks = blocks or decision_blocks(problem, integer,width=setting(deadline,'block_width',8))
    k, iteration, stale = setting(deadline,'initial_radius',max(1, min(20, len(binary)//10))), 0, 0
    while deadline.left > .002 and stale < max(2, len(blocks)*setting(deadline,'stall_cycles',2)) and iteration<setting(deadline,'max_iterations',1000):
        _session_progress(deadline,'neighborhood_search',recipe=tool,iterations=iteration,
                          stalled_iterations=stale)
        if local_branch:
            ir = deepcopy(problem.ir)
            ones = [n for n in binary if best[n] > .5]
            coefficients = {n: -1 if n in ones else 1 for n in binary}
            ir["constraints"].append(row(f"tool_local_branch_{iteration}", coefficients, "<=", k-len(ones)))
        else:
            free = blocks[iteration % len(blocks)]
            ir = restricted_ir(problem.ir, {n: round(best[n]) for n in integer if n not in free})
        candidate = scip(ir, deadline, seconds=min(setting(deadline,'subproblem_time_s',10), deadline.left / max(1, len(blocks))))
        values = candidate.get("assignments")
        if values is not None and verify(problem, values,deadline=deadline)["matrix_feasible"] and better(problem, values, best):
            best, stale = values, 0
        else:
            stale += 1
        if local_branch and candidate.get("solver_reported_optimal"):
            k = min(len(binary), max(k+1, k*2))
        iteration += 1
    # Bounds of restricted neighborhoods are never global bounds.
    return finish(tool, problem, deadline, best, status="feasible",
                  receipt={"iterations": iteration, "restricted_bounds_discarded": True,
                           "reference_solution_used": False, "blocks": len(blocks),
                           "neighborhood": "hamming_ball" if local_branch else "fix_and_optimize"})


def _split(problem):
    ir = SB.validate_ir(problem.ir)
    if ir["general_constraints"] or any(r["expression"].get("quadratic") or r["expression"].get("nonlinear")
                                        for r in ir["constraints"]):
        raise NotApplicable("Benders requires a complete linear model")
    e = ir["objective"]["expression"]
    if e.get("quadratic") or e.get("nonlinear"):
        raise NotApplicable("Benders requires a linear objective")
    x = {n: v for n, v in ir["variables"].items() if v["type"] != "continuous"}
    y = {n: v for n, v in ir["variables"].items() if v["type"] == "continuous"}
    if not x or not y:
        raise NotApplicable("Benders needs discrete master and continuous recourse")
    return ir, x, y


def _finite_recourse_bounds(ir, recourse, deadline):
    """Expose implicit bounds using original rows over ALL master decisions.

    Exact rational arithmetic and outward float conversion keep these bounds
    conservative. A bound derived after fixing a master candidate would not
    be valid for the next Benders cut, so no fixed values enter this routine.
    """
    from fractions import Fraction
    bounds={n:[None if v[k] is None else Fraction(v[k]) for k in ('lb','ub')]
            for n,v in ir['variables'].items()}
    rows=[]
    for r in ir['constraints']:
        coefficients={n:Fraction(c) for n,c in r['expression']['linear'].items() if c}
        rhs=Fraction(r['rhs'])-Fraction(r['expression']['constant'])
        if r['sense'] in ('<=','=='):rows.append((coefficients,rhs))
        if r['sense'] in ('>=','=='):rows.append(({n:-c for n,c in coefficients.items()},-rhs))
    changed=True
    while changed and deadline.left>0:
        changed=False
        for coefficients,rhs in rows:
            if deadline.left<=0:break
            terms={n:None if bounds[n][0 if c>0 else 1] is None
                   else c*bounds[n][0 if c>0 else 1] for n,c in coefficients.items()}
            missing=sum(v is None for v in terms.values())
            total=sum(v for v in terms.values() if v is not None)
            for n,c in coefficients.items():
                target=1 if c>0 else 0
                if n not in recourse or bounds[n][target] is not None:continue
                if missing-(terms[n] is None):continue
                value=(rhs-total+(terms[n] or 0))/c
                other=bounds[n][1-target]
                if other is not None and (value<other if target else value>other):continue
                bounds[n][target]=value;changed=True
    out={}
    for n in recourse:
        converted=[]
        for index,value in enumerate(bounds[n]):
            if value is None:converted.append(None);continue
            f=float(value)
            if not math.isfinite(f):converted.append(None);continue
            if (Fraction(f)<value if index else Fraction(f)>value):
                f=math.nextafter(f,math.inf if index else -math.inf)
            converted.append(f)
        out[n]=tuple(converted)
    return out


def benders(problem, deadline, tool="U11", *, logic=False):
    """All original rows are assigned to master or LP recourse, never dropped.

    Feasibility cuts use optimal phase-I duals. Optimality cuts use optimal
    original LP duals. A timeout, unbounded LP or missing dual never creates a
    cut or an optimality claim. Logic mode uses finite-domain exact no-goods.
    """
    from scipy.optimize import linprog
    _session_progress(deadline,'benders_partition',recipe=tool)
    ir, x, y = _split(problem)
    sign = 1 if ir["objective"]["sense"] == "min" else -1
    e = ir["objective"]["expression"]
    xn, yn = list(x), list(y)
    cy = np.array([sign*e["linear"].get(n, 0) for n in yn], float)
    master = new_ir("tool_benders_master")
    master["variables"] = [deepcopy(v) for v in problem.ir["variables"] if v["name"] in x]
    master["objective"]["expression"]["linear"] = {n: sign*c for n, c in e["linear"].items() if n in x}
    master["objective"]["expression"]["constant"] = sign*e["constant"]
    recourse, lower = [], 0.0
    continuous_names=set(y)
    emit('benders_partition_start',variables=len(ir['variables']),rows=len(ir['constraints']))
    for r in ir["constraints"]:
        if deadline.left<=0:
            return finish(tool,problem,deadline,status='timeout',receipt={'stopped_stage':'benders_partition'})
        if not continuous_names.isdisjoint(r["expression"]["linear"]):
            recourse.append(r)
        else:
            master["constraints"].append(deepcopy(r))
    emit('benders_partition_end',master_rows=len(master['constraints']),recourse_rows=len(recourse))
    if logic and any(cy):
        raise NotApplicable("logic feasibility Benders requires zero recourse objective")
    for n, c in zip(yn, cy):
        if not c:
            continue
        endpoint = y[n]["lb"] if c > 0 else y[n]["ub"]
        if endpoint is None:
            raise NotApplicable("no finite valid recourse lower bound from variable bounds")
        lower += c*endpoint
    if not logic:
        var(master, "__tool_theta", "continuous", lower, None, cost=1)
    elif any(v["lb"] is None or v["ub"] is None for v in x.values()):
        raise NotApplicable("logic no-goods require proved finite master domains")
    inequalities, equalities = [], []
    yi={n:i for i,n in enumerate(yn)}
    for r in recourse:
        if deadline.left<=0:
            return finish(tool,problem,deadline,status='timeout',receipt={'stopped_stage':'benders_recourse_build'})
        mult = -1 if r["sense"] == ">=" else 1
        entry = ({yi[n]:mult*c for n,c in r["expression"]["linear"].items() if n in yi},
                 mult*(r["rhs"]-r["expression"]["constant"]),
                 {n: mult*c for n, c in r["expression"]["linear"].items() if n in x})
        (equalities if r["sense"] == "==" else inequalities).append(entry)
    bounds = [(v["lb"], v["ub"]) for v in y.values()]
    if active(deadline,'C') and not logic:
        inferred=_finite_recourse_bounds(ir,y,deadline)
        tightened=sum(tuple(bounds[i])!=inferred[n] for i,n in enumerate(yn))
        bounds=[inferred[n] for n in yn]
        deadline.events.append({'benders_implicit_bound_variables':tightened,
                                'scope':'original rows over the full master domain'})
    best, best_min, global_lb, iterations, proof = None, math.inf, -math.inf, 0, False
    from .transfer import initial_values,note_transfer
    supplied=initial_values(problem,deadline)
    if supplied is not None:
        best=supplied
        best_min=sign*SB.evaluate_expression(problem.ir['objective']['expression'],supplied)
        note_transfer(deadline,'accepted','original_incumbent_used_as_benders_primal',target=tool,
                      mechanism='initial_primal_incumbent')

    def lp(values, phase=False):
        _session_progress(deadline,'benders_phase_one' if phase else 'benders_recourse',
                          recipe=tool,iterations=iterations)
        from scipy.sparse import csr_matrix, eye, hstack
        def matrix(entries):
            data,columns,indptr=[],[],[0]
            for coefficients,_,_ in entries:
                for index,value in coefficients.items():columns.append(index);data.append(value)
                indptr.append(len(data))
            return csr_matrix((data,columns,indptr),shape=(len(entries),len(yn)))
        ub,eq=matrix(inequalities),matrix(equalities)
        bu = np.array([b-sum(c[n]*values[n] for n in c) for a, b, c in inequalities])
        be = np.array([b-sum(c[n]*values[n] for n in c) for a, b, c in equalities])
        cost, bb = cy, bounds
        if phase:
            nu, ne = len(inequalities), len(equalities)
            # Every inequality gets one relaxation slack, every equality two.
            ub = hstack([ub, -eye(nu), csr_matrix((nu, 2*ne))], format="csr")
            eq = hstack([eq, csr_matrix((ne, nu)), eye(ne), -eye(ne)], format="csr")
            cost = np.r_[np.zeros(len(yn)), np.ones(nu+2*ne)]
            bb = bounds + [(0, None)]*(nu+2*ne)
        if deadline.left <= 0:
            return None
        with warnings.catch_warnings():
            # scipy passes the authorized CPU8 HiGHS setting through.
            warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
            result=linprog(cost, A_ub=ub if len(inequalities) else None,
                           b_ub=bu if len(inequalities) else None,
                           A_eq=eq if len(equalities) else None,
                           b_eq=be if len(equalities) else None, bounds=bb, method="highs",
                           options={"time_limit": max(.001, deadline.left), "threads": 8})
        if active(deadline,'C') and result.status==0:
            result['task_dual_validation']=validate_lp_duals(result,cost,ub,bu,eq,be,bb)
        return result

    def gradient(result):
        g = defaultdict(float)
        for entries, dual in ((inequalities, result.ineqlin.marginals),
                              (equalities, result.eqlin.marginals)):
            for (_, _, coefficients), pi in zip(entries, dual):
                for n, c in coefficients.items():
                    g[n] -= float(pi)*c
        return dict(g)

    while deadline.left > .002 and iterations<setting(deadline,'max_iterations',1000):
        _session_progress(deadline,'benders_master',recipe=tool,iterations=iterations,
                          master_rows=len(master['constraints']))
        emit('benders_master_start',iteration=iterations)
        mr = scip(master, deadline, seconds=min(setting(deadline,'master_time_s',15), deadline.left*setting(deadline,'master_fraction',.4)))
        mv = mr.get("assignments")
        if mr.get("raw_status") == "infeasible":
            proof = best is not None
            break
        if mv is None:
            break
        if mr.get("reported_bound") is not None:
            global_lb = max(global_lb, mr["reported_bound"])
            if active(deadline,'C'):
                record_bound(problem,deadline,sign*global_lb,scope='valid_master_relaxation',engine='SCIP+HiGHS-LP',
                    origin='complete master relaxation with finite recourse lower bound and numerically validated dual cuts')
        fixed = {n: round(mv[n]) for n in xn}
        sub = lp(fixed)
        iterations += 1
        if sub is None:
            break
        if sub.status == 0:
            values = {**fixed, **dict(zip(yn, map(float, sub.x)))}
            value = float(sub.fun)+sum(master["objective"]["expression"]["linear"].get(n, 0)*fixed[n] for n in xn)+sign*e["constant"]
            if verify(problem, values,deadline=deadline)["matrix_feasible"] and value < best_min:
                best, best_min = values, value
            if logic:
                # A globally optimal feasible master is globally optimal here.
                proof = bool(mr.get("solver_reported_optimal")) and best is not None
                break
            if best is not None and global_lb >= best_min-setting(deadline,'optimality_tolerance',1e-6):
                proof = True
                break
            g = gradient(sub)
            dual_value=sub['task_dual_validation']['dual_objective'] if active(deadline,'C') else float(sub.fun)
            intercept = dual_value-sum(g[n]*fixed[n] for n in g)
            master["constraints"].append(row(f"tool_optcut_{iterations}",
                {"__tool_theta": 1, **{n: -c for n, c in g.items()}}, ">=", intercept))
        elif sub.status == 2:
            if logic:
                terms = {}
                for index, n in enumerate(xn):
                    lb, ub = math.ceil(x[n]["lb"]), math.floor(x[n]["ub"])
                    for direction in (-1, 1):
                        possible = fixed[n] > lb if direction < 0 else fixed[n] < ub
                        if not possible:
                            continue
                        b = var(master, f"__nogood_{iterations}_{index}_{direction}")
                        terms[b] = 1
                        if direction < 0:
                            M = ub-fixed[n]+1
                            master["constraints"].append(row(b+"_row", {n:1,b:M}, "<=", ub))
                        else:
                            M = fixed[n]+1-lb
                            master["constraints"].append(row(b+"_row", {n:1,b:-M}, ">=", lb))
                master["constraints"].append(row(f"tool_nogood_{iterations}", terms, ">=", 1))
            else:
                phase = lp(fixed, True)
                if phase is None or phase.status != 0 or phase.fun <= setting(deadline,'phase_one_tolerance',1e-7):
                    break
                g = gradient(phase)
                dual_value=phase['task_dual_validation']['dual_objective'] if active(deadline,'C') else float(phase.fun)
                if active(deadline,'C') and dual_value<=setting(deadline,'phase_one_tolerance',1e-7):break
                rhs = sum(g[n]*fixed[n] for n in g)-dual_value
                master["constraints"].append(row(f"tool_feascut_{iterations}", g, "<=", rhs))
        else:
            deadline.events.append({"LP_status": int(sub.status), "message": sub.message, "cut_created": False})
            break
    return finish(tool, problem, deadline, best, status="optimal" if proof else "unknown",
                  bound=sign*global_lb if math.isfinite(global_lb) else None,
                  receipt={"iterations": iterations, "phase_one_dual_cuts": not logic,
                           "finite_domain_logic_cuts": logic, "global_proof": proof,
                           "full_original_recourse": True, "reference_solution_used": False})
