"""Connected subgraphs, hop trees and incomplete-hub flow neighborhoods."""
from collections import defaultdict
import heapq
import math
import random

from .core import SB, better, complete, finish, new_ir, restricted_ir, row, scip, var
from .representations import source_names
from .parameters import setting
from .tasks import active
from . import telemetry
from .domain_observation import report
from .transfer import initial_values, note_transfer


def components(nodes,adjacency):
    unseen=set(nodes);out=[]
    while unseen:
        reached={min(unseen)};queue=list(reached)
        while queue:
            a=queue.pop()
            for b in adjacency[a]&unseen-reached:reached.add(b);queue.append(b)
        unseen-=reached;out.append(reached)
    return out


def _mwcs_values(problem,selected,adjacency):
    """Encode an existing connected set; this does no optimization/recovery solve."""
    if not selected:return None
    root=min(selected);parent={root:None};order=[root]
    for u in order:
        for v in sorted(adjacency[u]&selected):
            if v not in parent:parent[v]=u;order.append(v)
    if set(parent)!=set(selected):return None
    source={v.get('source_name',v['name']):0. for v in problem.ir['variables']}
    required={f'{prefix}_{i}' for i in adjacency for prefix in ('y','r','g')}
    required|={f'f_{a}_{b}' for a in adjacency for b in adjacency[a]}
    if set(source)!=required:return None
    size={i:1 for i in selected}
    for v in reversed(order[1:]):
        source[f'f_{parent[v]}_{v}']=size[v];size[parent[v]]+=size[v]
    for i in selected:source[f'y_{i}']=1.
    source[f'r_{root}']=1.;source[f'g_{root}']=len(selected)
    return {canonical:source[name] for name,canonical in source_names(problem).items()}


def _tree_edges(problem,values):
    """Decode only a complete rooted tree already verified in original space."""
    d=problem.data;names=source_names(problem);root=d['root']
    selected={i for i in range(d['n']) if values[names[f'y_{i}']]>.5}
    edges=[];children=defaultdict(list);indegree=defaultdict(int);cost=0
    for index,(u,v,c) in enumerate(d['edges']):
        for a,b in ((u,v),(v,u)):
            if values[names[f'x_{a}_{b}']]>.5:
                edges.append((a,b,index));children[a].append(b);indegree[b]+=1;cost+=c
    if root not in selected or indegree[root] or len(edges)!=len(selected)-1:return None
    if any(indegree[i]!=1 for i in selected-{root}):return None
    depths={root:0};order=[root]
    for u in order:
        for v in children[u]:
            if v not in selected or v in depths:return None
            depths[v]=depths[u]+1;order.append(v)
    if set(depths)!=selected or max(depths.values())>d['hops'] or cost>d['budget']+1e-8:return None
    return edges


def _tree_values(problem,edges):
    d=problem.data;root=d['root'];depth={root:0};children=defaultdict(list)
    for a,b,index in edges:children[a].append(b)
    order=[root]
    for u in order:
        for v in children[u]:
            if v in depth:return None
            depth[v]=depth[u]+1;order.append(v)
    source={f'y_{i}':int(i in depth) for i in range(d['n'])}
    source.update({f'h_{i}':depth.get(i,0) for i in range(d['n'])})
    selected={(a,b) for a,b,index in edges}
    for u,v,c in d['edges']:
        for a,b in ((u,v),(v,u)):source[f'x_{a}_{b}']=int((a,b) in selected)
    names=source_names(problem)
    if set(names)!=set(source):return None
    return {canonical:source[name] for name,canonical in names.items()}


def mwcs_cut(problem,deadline,tool="MWCS_CUT"):
    d=problem.data;n=d["nodes"];adj={i:set() for i in range(1,n+1)}
    for a,b in d["edges"]:adj[a].add(b);adj[b].add(a)
    ir=new_ir("mwcs_separated_node_connectivity","max")
    for i in range(1,n+1):
        var(ir,f"y_{i}",cost=float(d["weights"][i-1]));var(ir,f"r_{i}")
        ir["constraints"].append(row(f"root_selected_{i}",{f"r_{i}":1,f"y_{i}":-1},"<=",0))
    ir["constraints"].append(row("one_root",{f"r_{i}":1 for i in range(1,n+1)},"==",1))
    best=None;bound=None;proof=False;iterations=0;cuts=0
    incoming=initial_values(problem,deadline)
    if incoming is not None:
        names=source_names(problem);best={i for i in adj if incoming[names[f'y_{i}']]>.5}
        note_transfer(deadline,'accepted','original_connected_nodes_as_incumbent',target=tool)
    kwargs={}
    if getattr(deadline._root,'initial_incumbent_ref',None):
        names=source_names(problem)
        kwargs['initial_mapper']=lambda values:{f'{p}_{i}':values[names[f'{p}_{i}']] for i in adj for p in ('y','r')}
    if telemetry.enabled():
        kwargs['original_projector']=lambda native:_mwcs_values(problem,{i for i in adj if native[f'y_{i}']>.5},adj)
    report(problem,deadline,tool,phase='separating',iterations=0,cuts=0)
    stop=min(deadline.work_end,deadline.start+(deadline.end-deadline.start)*setting(deadline,'search_fraction',.85))
    while __import__('time').monotonic()<stop and iterations<setting(deadline,'max_iterations',1000):
        r=scip(ir,deadline,seconds=min(setting(deadline,'subproblem_time_s',10),stop-__import__('time').monotonic()),
               bound_scope='valid_master_relaxation',**kwargs)
        v=r.get("assignments");iterations+=1
        bound=r.get("reported_bound",bound)
        if v is None:break
        selected={i for i in adj if v[f"y_{i}"]>.5};cc=components(selected,adj)
        if len(cc)==1:
            if best is None or sum(float(d['weights'][i-1]) for i in selected)>sum(float(d['weights'][i-1]) for i in best):best=selected
            proof=bool(r.get("solver_reported_optimal"))
            report(problem,deadline,tool,objective=sum(float(d['weights'][i-1]) for i in best),iterations=iterations,
                   values_factory=lambda:_mwcs_values(problem,best,adj),cuts=cuts)
            break
        for S in cc:
            boundary=set().union(*(adj[i] for i in S))-S
            for i in S:
                co={f"y_{j}":1 for j in boundary};co.update({f"r_{j}":1 for j in S});co[f"y_{i}"]=-1
                ir["constraints"].append(row(f"connectivity_{cuts}",co,">=",0));cuts+=1
        report(problem,deadline,tool,phase='separating',iterations=iterations,cuts=cuts,
               reported_bound=bound,bound_scope='valid_master_relaxation')
    values=None
    if best is not None:
        names=source_names(problem);values=complete(problem,{names[f"y_{i}"]:int(i in best) for i in adj},deadline)
    return finish(tool,problem,deadline,values,status="optimal" if proof else "unknown",bound=bound,
                  receipt={"separation":"iterative_integer_connectivity_cuts","cuts":cuts,"iterations":iterations,
                           "nonempty_free_root":True,"SCIPJack_claim":False})


def mwcs_search(problem,deadline,tool="MWCS_LNS"):
    d=problem.data;n=d["nodes"];rng=random.Random(deadline.seed)
    adj={i:set() for i in range(1,n+1)}
    for a,b in d["edges"]:adj[a].add(b);adj[b].add(a)
    weights={i:float(d["weights"][i-1]) for i in adj}
    best={max(adj,key=weights.get)};best_z=sum(weights[i] for i in best);iterations=0
    incoming=initial_values(problem,deadline)
    if incoming is not None:
        names=source_names(problem);selected={i for i in adj if incoming[names[f'y_{i}']]>.5}
        if selected and len(components(selected,adj))==1:
            best=selected;best_z=sum(weights[i] for i in best)
            note_transfer(deadline,'accepted','original_connected_nodes_as_best',target=tool)
        else:note_transfer(deadline,'unsupported','incoming_nodes_not_connected',target=tool)
    report(problem,deadline,tool,objective=best_z,iterations=iterations,
           values_factory=lambda:_mwcs_values(problem,best,adj))
    if active(deadline,'F'):
        names=source_names(problem)
        complete(problem,{names[f'y_{i}']:int(i in best) for i in adj},deadline)
    stop=min(deadline.work_end,deadline.start+(deadline.end-deadline.start)*setting(deadline,'search_fraction',.8))
    starts=sorted(adj,key=weights.get,reverse=True)[:setting(deadline,'max_restarts',n)]
    for start in starts:
        if __import__('time').monotonic()>=stop:break
        chosen={start}
        while __import__('time').monotonic()<stop:
            # Node-penalty shortest paths can bridge through negative nodes.
            distances={i:0.0 for i in chosen};parents={};heap=[(0.0,i) for i in chosen];heapq.heapify(heap)
            while heap:
                dist,u=heapq.heappop(heap)
                if dist!=distances[u]:continue
                for v in adj[u]:
                    candidate=dist+max(0,-weights[v])
                    if candidate<distances.get(v,math.inf):distances[v]=candidate;parents[v]=u;heapq.heappush(heap,(candidate,v))
            targets=[i for i in distances if i not in chosen and weights[i]>distances[i]+1e-9]
            if not targets:break
            target=max(targets,key=lambda i:weights[i]-distances[i]+rng.random()*1e-8)
            while target not in chosen:chosen.add(target);target=parents[target]
            iterations+=1
            report(problem,deadline,tool,objective=best_z,iterations=iterations,
                   values_factory=lambda:_mwcs_values(problem,best,adj),current_nodes=len(chosen))
        # Remove negative non-articulation vertices, preserving connectivity.
        changed=True
        while changed and __import__('time').monotonic()<stop:
            changed=False
            for i in sorted(chosen,key=weights.get):
                if len(chosen)>1 and weights[i]<0 and len(components(chosen-{i},adj))==1:
                    chosen.remove(i);changed=True;break
        z=sum(weights[i] for i in chosen)
        if z>best_z:best,best_z=chosen.copy(),z
        report(problem,deadline,tool,objective=best_z,iterations=iterations,
               values_factory=lambda:_mwcs_values(problem,best,adj),current_nodes=len(chosen))
    names=source_names(problem)
    return finish(tool,problem,deadline,complete(problem,{names[f"y_{i}"]:int(i in best) for i in adj},deadline),
                  status="feasible",receipt={"growth_steps":iterations,"negative_bridge_paths":True,"connectivity_preserved":True})


def stprbh_search(problem,deadline,tool="STPRBH_LNS"):
    d=problem.data;rng=random.Random(deadline.seed);root=d["root"]
    incoming=initial_values(problem,deadline)
    if active(deadline,'F'):
        values={v['name']:0 for v in problem.ir['variables']}
        values[source_names(problem)[f'y_{root}']]=1
        complete(problem,values,deadline)
    adjacency=defaultdict(list)
    for index,(u,v,c) in enumerate(d["edges"]):adjacency[u].append((v,c,index));adjacency[v].append((u,c,index))
    best_edges=[];best_profit=d["revenues"][root];iterations=0
    if incoming is not None:
        imported=_tree_edges(problem,incoming)
        if imported is not None:
            best_edges=imported;best_profit=sum(d['revenues'][i] for i in {root}|{v for u,v,e in best_edges})
            note_transfer(deadline,'accepted','original_rooted_tree_as_best',target=tool)
        else:note_transfer(deadline,'unsupported','incoming_tree_cannot_be_decoded',target=tool)
    report(problem,deadline,tool,objective=best_profit,iterations=iterations,
           values_factory=lambda:_tree_values(problem,best_edges))
    stop=min(deadline.work_end,deadline.start+(deadline.end-deadline.start)*setting(deadline,'search_fraction',.8))
    for restart in range(setting(deadline,'max_restarts',max(20,d["n"]))):
        if __import__('time').monotonic()>=stop:break
        chosen={root};depth={root:0};edges=[];cost=0
        while __import__('time').monotonic()<stop:
            candidates=[]
            # Layered shortest paths from the existing tree, retaining hop cost.
            heap=[(0.0,depth[i],i,i,[]) for i in chosen];heapq.heapify(heap);seen={}
            while heap:
                c,h,u,start,path=heapq.heappop(heap)
                if c>=seen.get((u,h),math.inf):continue
                seen[u,h]=c
                if u not in chosen:
                    vertices={b for a,b,e in path};profit=sum(d["revenues"][v] for v in vertices)
                    if c+cost<=d["budget"] and profit>0:candidates.append((profit/max(c,1e-9),rng.random(),start,path,c))
                if h>=d["hops"]:continue
                visited={start}|{b for a,b,e in path}
                for v,w,index in adjacency[u]:
                    if v not in chosen and v not in visited and c+w+cost<=d["budget"]:
                        heapq.heappush(heap,(c+w,h+1,v,start,path+[(u,v,index)]))
            if not candidates:break
            candidates.sort(reverse=True)
            # Restricted candidate list gives broadly applicable restarts.
            _,_,start,path,c=candidates[0 if restart==0 else rng.randrange(min(setting(deadline,'rcl_size',4),len(candidates))) ]
            for u,v,index in path:chosen.add(v);depth[v]=depth[u]+1;edges.append((u,v,index))
            cost+=c;iterations+=1
            report(problem,deadline,tool,objective=best_profit,iterations=iterations,
                   values_factory=lambda:_tree_values(problem,best_edges),current_nodes=len(chosen),current_cost=cost)
        z=sum(d["revenues"][i] for i in chosen)
        if z>best_profit:best_profit,best_edges=z,edges[:]
        report(problem,deadline,tool,objective=best_profit,iterations=iterations,
               values_factory=lambda:_tree_values(problem,best_edges),restarts=restart+1)
    names=source_names(problem);selected={root}|{v for u,v,e in best_edges};parents={(u,v) for u,v,e in best_edges}
    fixed={names[f"y_{i}"]:int(i in selected) for i in range(d["n"])}
    for u,v,c in d["edges"]:
        for a,b in ((u,v),(v,u)):
            if f"x_{a}_{b}" in names:fixed[names[f"x_{a}_{b}"]]=int((a,b) in parents)
    return finish(tool,problem,deadline,complete(problem,fixed,deadline),status="feasible",
                  receipt={"growth_steps":iterations,"hop_and_budget_feasible":True,"path_pricing_global_claim":False})


def hub_swap(problem,deadline,tool="HUB_SWAP"):
    d=problem.data;names=source_names(problem);n=d["n"]
    best=initial_values(problem,deadline)
    if best is None:
        report(problem,deadline,tool,phase='initializing')
        initial=scip(problem.ir,deadline,seconds=deadline.left*setting(deadline,'initial_fraction',.3),profile="FEASIBILITY");best=initial.get("assignments")
    else:note_transfer(deadline,'accepted','complete_original_assignment_as_best',target=tool)
    if best is None:return finish(tool,problem,deadline,status="no_internal_seed")
    iterations=0;stale=0
    def observe():
        if telemetry.enabled():
            objective=SB.evaluate_expression(problem.ir['objective']['expression'],best)/problem.objective_scale
            report(problem,deadline,tool,objective=objective,iterations=iterations,values_factory=lambda:best,stale=stale)
    observe()
    # Reoptimize ALL flows, and all edge choices after a hub swap. For a node
    # assignment move retain hubs but release its whole assignment row + edges.
    while deadline.left>.002 and stale<setting(deadline,'stall_limit',max(4,n)) and iterations<setting(deadline,'max_iterations',1000):
        hubs=[i for i in range(n) if best[names[f"Y_{i}_{i}"]]>.5]
        candidates=[(a,b) for a in hubs for b in range(n) if b not in hubs]
        if not candidates:break
        a,b=candidates[iterations%len(candidates)];fixed={}
        for i in range(n):fixed[names[f"Y_{i}_{i}"]]=int(i in (set(hubs)-{a})|{b})
        r=scip(restricted_ir(problem.ir,fixed),deadline,seconds=min(setting(deadline,'subproblem_time_s',5),deadline.left*.5));v=r.get("assignments")
        if better(problem,v,best):best=v;stale=0
        else:stale+=1
        iterations+=1
        observe()
        if deadline.left<=.002:break
        # Assignment/edge neighborhood with unchanged selected hubs.
        customer=iterations%n
        fixed={names[f"Y_{i}_{i}"]:round(best[names[f"Y_{i}_{i}"]]) for i in range(n)}
        for i in range(n):
            if i!=customer:
                fixed.update({names[f"Y_{i}_{k}"]:round(best[names[f"Y_{i}_{k}"]]) for k in range(n) if k!=i})
        r=scip(restricted_ir(problem.ir,fixed),deadline,seconds=min(setting(deadline,'subproblem_time_s',5),deadline.left*.5))
        if better(problem,r.get("assignments"),best):best=r["assignments"];stale=0
        observe()
    return finish(tool,problem,deadline,best,status="feasible",receipt={"iterations":iterations,
        "all_original_OD_flows_reoptimized":True,"incomplete_hub_edge_count_retained":True,"restricted_bounds_discarded":True})
