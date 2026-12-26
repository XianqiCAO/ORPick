"""Source-level alternative representations, with full-model witness recovery."""
from copy import deepcopy
import math
import re

from .core import NotApplicable, complete, finish, new_ir, row, scip, var
from .parameters import setting
from . import telemetry


def source_names(problem):
    out = {v.get("source_name", v["name"]):v["name"] for v in problem.ir["variables"]}
    if len(out) != len(problem.ir["variables"]):
        raise NotApplicable("source variable names must be unique for domain decoding")
    return out


def qsap_ir(d, *, quadratic=True):
    n, h = d["n_clients"], d["n_servers"]
    ir = new_ir("qsap_native_quadratic" if quadratic else "qsap_exact_pair_cost")
    for i in range(n):
        for j in range(h):
            var(ir, f"x_{i}_{j}", cost=d["linear_costs"][i][j])
        ir["constraints"].append(row(f"assign_{i}", {f"x_{i}_{j}":1 for j in range(h)}, "==", 1))
    for index, (i, j, k, l, c) in enumerate(d["quadratic_costs"]):
        a, b = f"x_{i}_{j}", f"x_{k}_{l}"
        if quadratic:
            ir["objective"]["expression"]["quadratic"].append(dict(variables=[a, b], coefficient=float(c)))
        else:
            p = var(ir, f"pair_{index}", cost=c)
            ir["constraints"] += [row(p+"_a", {p:1,a:-1}, "<=", 0),
                                  row(p+"_b", {p:1,b:-1}, "<=", 0)]
            # Handle a==b without losing the doubled coefficient in a dict.
            coefficients = {p:1}
            for q in (a, b):
                coefficients[q] = coefficients.get(q, 0)-1
            ir["constraints"].append(row(p+"_and", coefficients, ">=", -1))
    if quadratic:
        ir["required_capabilities"] = ["linear", "quadratic"]
    return ir


def cut_ir(d):
    ir = new_ir("open_ended_cscp_native_bilinear")
    p, n, M, L = d["num_patterns"], d["num_products"], d["M"], d["machine_length"]
    pieces = {}
    for j in range(p):
        var(ir, f"s[{j}]", cost=d["cost_setup_pattern"])
        var(ir, f"z[{j}]", "integer", 0, M, cost=d["cost_repetition"])
        ir["constraints"].append(row(f"active_{j}", {f"z[{j}]":1,f"s[{j}]":-M}, "<=", 0))
        if j:
            ir["constraints"].append(row(f"sort_{j}", {f"z[{j-1}]":1,f"z[{j}]":-1}, ">=", 0))
        width = {f"s[{j}]":-L}
        for i, product in enumerate(d["products"]):
            N = product["N_i"]
            bits = max(1, math.ceil(math.log2(N+1)))
            pieces[i, j] = {}
            for bit in range(1, bits+1):
                w = var(ir, f"w_{i}_{j}_{bit}")
                pieces[i, j][w] = 2**(bit-1)
                width[w] = product["length"]*2**(bit-1)
            # The unchanged source model bounds a_ij by its binary expansion
            # AND machine capacity, not by an invented rounded coefficient.
        ir["constraints"].append(row(f"width_{j}", width, "<=", 0))
    for i, product in enumerate(d["products"]):
        extra = var(ir, f"x[{i}]", "continuous", 0, None)
        terms = [dict(variables=[w, f"z[{j}]"], coefficient=c)
                 for j in range(p) for w, c in pieces[i, j].items()]
        ir["constraints"].append(row(f"demand_{i}", {extra:1}, ">=", product["demand"], terms))
    ir["constraints"].append(row("open_ended_extra", {**{f"x[{i}]":1 for i in range(n)},
        **{f"z[{j}]":-1 for j in range(p)}}, "<=", 0))
    ir["required_capabilities"] = ["linear", "quadratic"]
    return ir


def control_native(problem):
    """Eliminate only exact mode*state auxiliaries; retain every scenario/row."""
    out = deepcopy(problem.ir)
    names = source_names(problem)
    inverse = {v:k for k, v in names.items()}
    products = {}
    for source, canonical in names.items():
        m = re.fullmatch(r"(scenario\d+_)?product_(\d+)_(\d+)_(\d+)", source)
        if m:
            prefix, t, k, j = m.groups()
            products[canonical] = [names[f"mode_{t}_{k}"], names[f"{prefix or ''}state_{t}_{j}"]]
    if not products:
        raise NotApplicable("control source product variables not found")
    out["variables"] = [v for v in out["variables"] if v["name"] not in products]
    rows = []
    removed = 0
    for r in out["constraints"]:
        # Use the named source rows, never infer constraints from coefficients.
        if re.fullmatch(r"(scenario\d+_)?prod_(mode|state|exact)_\d+_\d+_\d+", r["name"]):
            removed += 1
            continue
        e = r["expression"]
        for n in list(e["linear"]):
            if n in products:
                e.setdefault("quadratic", []).append(dict(variables=products[n], coefficient=e["linear"].pop(n)))
        rows.append(r)
    if removed != 3*len(products):
        raise NotApplicable("control product envelope rows cannot be identified completely")
    out["constraints"] = rows
    out["required_capabilities"] = ["linear", "quadratic"]
    return out


def native(problem, deadline, tool="U10"):
    family = problem.family
    if family == "qsap":
        alternate = qsap_ir(problem.data)
    elif family == "cut":
        alternate = cut_ir(problem.data)
    elif family in ("control", "robustswitch"):
        alternate = control_native(problem)
    else:
        raise NotApplicable("native quadratic representation supports qsap/cut/shared-scenario control")
    names=source_names(problem)
    def project(candidate):
        if family in ('control','robustswitch'):
            values=dict(candidate)
            for source,canonical in names.items():
                match=re.fullmatch(r'(scenario\d+_)?product_(\d+)_(\d+)_(\d+)',source)
                if match:
                    prefix,t,k,j=match.groups()
                    values[canonical]=candidate[names[f'mode_{t}_{k}']]*candidate[names[f'{prefix or ""}state_{t}_{j}']]
            return {v['name']:values[v['name']] for v in problem.ir['variables']}
        source=dict(candidate)
        if family=='qsap':
            for index,(i,j,k,l,c) in enumerate(problem.data['quadratic_costs']):
                source[f'pair_{index}']=candidate[f'x_{i}_{j}']*candidate[f'x_{k}_{l}']
        else:
            for name in names:
                match=re.fullmatch(r'u_(\d+)_(\d+)_(\d+)',name)
                if match:
                    i,j,bit=match.groups();source[name]=candidate[f'w_{i}_{j}_{bit}']*candidate[f'z[{j}]']
        return {canonical:source[name] for name,canonical in names.items()}
    def lift(original):
        if family in ('control','robustswitch'):
            return {v['name']:original[v['name']] for v in alternate['variables']}
        return {v['name']:original[names[v['name']]] for v in alternate['variables']}
    kwargs={}
    if telemetry.enabled() or getattr(deadline._root,'initial_incumbent_ref',None):
        kwargs=dict(original_projector=project,initial_mapper=lift)
    r = scip(alternate, deadline, seconds=deadline.left*setting(deadline,'solve_fraction',.85),bound_scope='exact_equivalent',**kwargs)
    values = r.get("assignments")
    restored = None
    if values is not None:
        names = source_names(problem)
        fixed = {names[n]:v for n, v in values.items() if n in names}
        # Fix the discrete control plan exactly, then recover continuous states
        # in the complete original model. Native near-integers are not legal
        # floating equality bounds for original binary variables.
        if family in ("control", "robustswitch"):
            fixed={}
            max_rounding=0.
            for v in problem.ir['variables']:
                if v['type']=='continuous':continue
                value=values[v['name']]
                if not math.isfinite(value) or abs(value-round(value))>1e-6:
                    raise NotApplicable('native control decision is not integral: '+v['name'])
                fixed[v['name']]=round(value)
                max_rounding=max(max_rounding,abs(value-round(value)))
            deadline.events.append({'control_projection':'exact discrete decisions; original continuous recovery',
                                    'maximum_integer_rounding':max_rounding})
        restored = complete(problem, fixed, deadline)
    return finish(tool, problem, deadline, restored,
                  status="optimal" if r.get("solver_reported_optimal") else "unknown",
                  bound=r.get("reported_bound"), receipt={"alternative_model": alternate["name"],
                    "original_witness_recovered": restored is not None, "complete_source_projection": True})


def lot_extended(problem, deadline, tool="LOT_EXT"):
    """Disaggregated production-to-consumption flows, including BOM demand.

    Original balances, all resources, setup capacity and overtime remain.
    Flow allocation is a time-expanded extended representation, not independent
    single-item planning. Initial stock is allocated explicitly as well.
    """
    d, out, names = problem.data, deepcopy(problem.ir), source_names(problem)
    N, T = d["items"], d["periods"]
    for i in range(N):
        initial = []
        for t in range(T):
            n = var(out, f"__tool_initial_{i}_{t}", "continuous", 0, d["initial_inventory"][i])
            initial.append(n)
        out["constraints"].append(row(f"__tool_initial_sum_{i}", {n:1 for n in initial}, "==", d["initial_inventory"][i]))
        allocations = {}
        for s in range(T):
            for t in range(s, T):
                allocations[s,t] = var(out, f"__tool_alloc_{i}_{s}_{t}", "continuous", 0, None)
                if not any(d["bom"][i]):
                    # For a finished product with no dependent demand, this
                    # strong facility-location bound is exact and data-derived.
                    out["constraints"].append(row(f"__tool_fl_{i}_{s}_{t}",
                        {allocations[s,t]:1, names[f"setup_{i}_{s}"]:-d["demand"][i][t]}, "<=", 0))
            out["constraints"].append(row(f"__tool_production_{i}_{s}",
                {names[f"q_{i}_{s}"]:-1, **{allocations[s,t]:1 for t in range(s,T)}}, "==", 0))
        for t in range(T):
            coefficients = {initial[t]:1, **{allocations[s,t]:1 for s in range(t+1)}}
            for j in range(N):
                if d["bom"][i][j]:
                    coefficients[names[f"q_{j}_{t}"]] = -d["bom"][i][j]
            out["constraints"].append(row(f"__tool_consumption_{i}_{t}", coefficients, "==", d["demand"][i][t]))
    def lift(original):
        lifted=dict(original)
        # A deterministic material-flow decomposition of this same plan.
        # No optimization, repair, or new production is introduced.
        for i in range(N):
            supply=[float(d['initial_inventory'][i])]+[float(original[names[f'q_{i}_{s}']]) for s in range(T)]
            for t in range(T):
                lifted[f'__tool_initial_{i}_{t}']=0.
                for s in range(t+1):lifted[f'__tool_alloc_{i}_{s}_{t}']=0.
                need=d['demand'][i][t]+math.fsum(d['bom'][i][j]*original[names[f'q_{j}_{t}']] for j in range(N))
                for source in range(t+2):
                    amount=min(max(0.,supply[source]),max(0.,need))
                    key=f'__tool_initial_{i}_{t}' if source==0 else f'__tool_alloc_{i}_{source-1}_{t}'
                    lifted[key]=amount;supply[source]-=amount;need-=amount
                if need>1e-5:return None
            if any(abs(x)>1e-5 for x in supply):return None
        return lifted
    kwargs={}
    if telemetry.enabled() or getattr(deadline._root,'initial_incumbent_ref',None):
        kwargs={'original_projector':lambda candidate:{v['name']:candidate[v['name']] for v in problem.ir['variables']},
                'initial_mapper':lift}
    r = scip(out, deadline,bound_scope='exact_equivalent',**kwargs)
    values = r.get("assignments")
    values = {v["name"]:values[v["name"]] for v in problem.ir["variables"]} if values is not None else None
    return finish(tool, problem, deadline, values, status="optimal" if r.get("solver_reported_optimal") else "unknown",
                  bound=r.get("reported_bound"), receipt={"representation":"full_BOM_production_flow", "original_rows_retained":True})


def stprbh_layered(problem, deadline, tool="STPRBH_LAYER"):
    d = problem.data
    n, root, H = d["n"], d["root"], d["hops"]
    ir = new_ir("stprbh_full_layered", "max")
    for i in range(n):
        for h in range(H+1):
            var(ir, f"layer_{i}_{h}", lb=int(i == root and h == 0),
                ub=int((i == root) == (h == 0)), cost=d["revenues"][i])
        ir["constraints"].append(row(f"once_{i}", {f"layer_{i}_{h}":1 for h in range(H+1)}, "<=", 1))
    budget, incoming = {}, {(i,h):{} for i in range(n) for h in range(1,H+1)}
    for u, v, c in d["edges"]:
        for a, b in ((u,v), (v,u)):
            if b == root:
                continue
            for h in range(1,H+1):
                name = var(ir, f"arc_{a}_{b}_{h}")
                incoming[b,h][name] = 1
                budget[name] = c
                ir["constraints"].append(row(name+"_tail", {name:1,f"layer_{a}_{h-1}":-1}, "<=", 0))
    for (i,h), co in incoming.items():
        ir["constraints"].append(row(f"incoming_{i}_{h}", {**co,f"layer_{i}_{h}":-1}, "==", 0))
    ir["constraints"].append(row("budget", budget, "<=", d["budget"]))
    names=source_names(problem)
    def project(candidate):
        source={}
        for i in range(n):
            selected=[h for h in range(H+1) if candidate[f'layer_{i}_{h}']>.5]
            source[f'y_{i}']=int(bool(selected));source[f'h_{i}']=selected[0] if selected else 0
        for u,v,c in d['edges']:
            for a,b in ((u,v),(v,u)):
                source[f'x_{a}_{b}']=int(any(candidate.get(f'arc_{a}_{b}_{h}',0)>.5 for h in range(1,H+1)))
        return {canonical:source[name] for name,canonical in names.items()}
    def lift(original):
        depths={root:0};arcs=[];adjacency={i:[] for i in range(n)}
        for u,v,c in d['edges']:
            for a,b in ((u,v),(v,u)):
                if original[names[f'x_{a}_{b}']]>.5:
                    arcs.append((a,b));adjacency[a].append(b)
        queue=[root]
        for a in queue:
            for b in adjacency[a]:
                if b in depths:return None
                depths[b]=depths[a]+1;queue.append(b)
        if any(h>H for h in depths.values()):return None
        lifted={v['name']:0. for v in ir['variables']}
        for i,h in depths.items():lifted[f'layer_{i}_{h}']=1.
        for a,b in arcs:
            if b not in depths:return None
            lifted[f'arc_{a}_{b}_{depths[b]}']=1.
        return lifted
    kwargs={}
    if telemetry.enabled() or getattr(deadline._root,'initial_incumbent_ref',None):
        kwargs=dict(original_projector=project,initial_mapper=lift)
    r = scip(ir, deadline, seconds=deadline.left*setting(deadline,'solve_fraction',.85),bound_scope='exact_equivalent',**kwargs)
    candidate, values = r.get("assignments"), None
    if candidate is not None:
        names, fixed = source_names(problem), {}
        for i in range(n):
            fixed[names[f"y_{i}"]] = int(any(candidate[f"layer_{i}_{h}"] > .5 for h in range(H+1)))
        for u,v,c in d["edges"]:
            for a,b in ((u,v),(v,u)):
                if f"x_{a}_{b}" in names:
                    fixed[names[f"x_{a}_{b}"]] = int(any(candidate.get(f"arc_{a}_{b}_{h}",0) > .5 for h in range(1,H+1)))
        values = complete(problem, fixed, deadline)
    return finish(tool, problem, deadline, values, status="optimal" if r.get("solver_reported_optimal") else "unknown",
                  bound=r.get("reported_bound"), receipt={"full_layered_graph":True, "hop_limit":H})
