"""Version-bound mathematical definitions of the registered input structures.

Templates expose all constraint families; they do not recommend a recipe or
generate a new optimization model. The existing frontends remain authoritative.
"""
from copy import deepcopy
import hashlib,json,re
from pathlib import Path


def definition(business,indices,variables,objective,constraints,pattern,sources):
    return dict(business_description_zh=business,indices_and_parameter_bindings=indices,
        variables_and_domains=variables,objective=objective,
        constraint_families=constraints,reference_row_pattern=pattern,frontend_sources=sources)


DEFINITIONS={
'hub':definition(
    '选择固定数量的枢纽和枢纽间连接，将各节点分配给枢纽，并运送原始节点间流量以最小化运输成本。',
    ['N={0,...,data.n-1}; c[i,k]=data.c[i][k]; w[i,j]=data.w[i][j]',
     'p=data.p; q=data.q; (alpha,beta,gamma)=data.coef',
     'O_i=sum_j w[i,j]; D_i=sum_j w[j,i]; L={(k,m):0<=m<k<n}'],
    ['Y_ik in {0,1} for i,k in N (assignment; Y_kk indicates an open hub)',
     'Z_km in {0,1} for (k,m) in L (undirected hub link)',
     'X_ikm >= 0 continuous for all i,k,m in N, including k=m'],
    'min sum_ik (alpha*O_i*c[i,k]+gamma*D_i*c[k,i])*Y_ik + beta*sum_ikm c[k,m]*X_ikm',
    ['sum_k Y_ik=1 for every i; Y_ik<=Y_kk for every i,k (k=i is a tautology)',
     'sum_k Y_kk=p; sum_(k,m in L) Z_km=q',
     'Z_km<=Y_kk and Z_km<=Y_mm for every (k,m) in L',
     'X_ikm+X_imk<=O_i*Z_km for every i and (k,m) in L',
     'sum_(m!=k) X_ikm - sum_(m!=k) X_imk + sum_j w[i,j]*Y_jk - O_i*Y_ik=0 for every i,k'],
    r'(assign_hub_\d+_\d+|unique_\d+|p_hubs|q_edges|Z_\d+_\d+_hub_\d+|edge_flow_\d+_\d+_\d+|flow_balance_\d+_\d+)',
    ['toolchains/inputs.py']),
'gub':definition(
    '选择带成本的候选项，满足每行覆盖数量要求，并遵守各分组的选择数量上限。',
    ['J=indices(data.costs); I=indices(data.rows); K=indices(data.limits)',
     'c_j=data.costs[j]; S_i=data.rows[i]; d_i=data.demand[i]; g(j)=data.groups[j]; b_k=data.limits[k]'],
    ['x_j in {0,1} for j in J'],'min sum_j c_j*x_j',
    ['sum_(j in S_i) x_j>=d_i for every i in I',
     'sum_(j:g(j)=k) x_j<=b_k for every k in K'],
    r'(cover_\d+|gub_\d+)',['toolchains/inputs.py']),
'sukp':definition(
    '选择有收益的集合；所选集合并集的元素总重量不超过容量。',
    ['I=indices(data.profits); E=indices(data.weights); S_i=data.sets[i]',
     'p_i=data.profits[i]; w_e=data.weights[e]; C=data.capacity'],
    ['x_i in {0,1}; e_j in {0,1}'],'max sum_i p_i*x_i',
    ['x_i<=e_j for every i and j in S_i',
     'sum_j w_j*e_j<=C; extra unneeded e_j=1 is permitted only within the same capacity'],
    r'(union_\d+_\d+|union_capacity)',['toolchains/inputs.py']),
'qsap':definition(
    '将每个客户分配到一个服务器，最小化单项分配成本和成对分配成本。',
    ['I={0,...,data.n_clients-1}; J={0,...,data.n_servers-1}',
     'a_ij=data.linear_costs[i][j]; T=data.quadratic_costs, each record (i,j,k,l,c) is retained, including repetitions'],
    ['x_ij in {0,1}',
     'Reference MILP: p_t continuous in [0,1] for each pair-cost record t'],
    'min sum_ij a_ij*x_ij + sum_(i,j,k,l,c in T) c*x_ij*x_kl; reference MILP replaces each product by p_t',
    ['sum_j x_ij=1 for every i',
     'Reference exact product envelopes: p_t<=x_ij; p_t<=x_kl; p_t>=x_ij+x_kl-1, including i=k,j=l without dropping doubled coefficients'],
    r'(assign_\d+|pair_\d+_(a|b|and))',['toolchains/inputs.py','toolchains/representations.py']),
'mlclsp':definition(
    '在完整多时期和BOM结构下安排生产、设置、库存及付费加班，满足物料平衡和资源容量。',
    ['i=0..data.items-1; t=0..data.periods-1; r=0..data.resources-1',
     'a_ij=data.bom[i][j]; d_it=data.demand[i][t]; P_ri=data.production_capacity[r][i]; S_ri=data.setup_capacity[r][i]; C_rt=data.capacity[r][t]',
     'setup/holding/overtime costs bind data.setup_cost/holding_cost/overtime_cost; initial inventory and lead times are explicitly zero',
     'gross_i=sum_t d_it+sum_j a_ij*gross_j on the acyclic BOM; B=max_i gross_i'],
    ['q_it,inv_it,ot_rt >=0 continuous; setup_it in {0,1}'],
    'min sum_it (setup_cost_i*setup_it+holding_cost_i*inv_it)+sum_rt overtime_cost_r*ot_rt',
    ['inv_i,t-1+q_it-inv_it-sum_j a_ij*q_jt=d_it for every i,t; inv_i,-1=data.initial_inventory[i]=0',
     'q_it<=B*setup_it; inv_i,T-1=0 for every i',
     'sum_i (P_ri*q_it+S_ri*setup_it)<=C_rt+ot_rt for every r,t; paid overtime has no upper bound'],
    r'(balance_\d+_\d+|setup_link_\d+_\d+|terminal_\d+|capacity_\d+_\d+)',
    ['toolchains/inputs.py','toolchains/input_models/mlclsp.py']),
'mwcs':definition(
    '在原始带正负节点权重的无向图中选择非空连通节点集，使节点总权重最大。',
    ['V={1,...,data.nodes}; E=data.edges; A contains both orientations of every E edge',
     'w_i=data.weights[i-1] in exact supplied decimal units; n=data.nodes'],
    ['y_i,r_i in {0,1}; g_i integer in [0,n]; f_uv integer in [0,n-1] for (u,v) in A'],
    'max sum_i w_i*y_i; no objective shift or fixed root',
    ['r_i<=y_i; g_i<=n*r_i; sum_i r_i=1',
     'f_uv<=(n-1)*y_u and f_uv<=(n-1)*y_v for every directed arc',
     'g_i+sum_(u,i) f_ui-sum_(i,v) f_iv-y_i=0 for every i'],
    r'(root_selected_\d+|root_supply_\d+|one_free_root|arc_(tail|head)_\d+_\d+|node_balance_\d+)',
    ['toolchains/inputs.py','toolchains/input_models/mwcs.py']),
'stprbh':definition(
    '选择包含指定根的收益树，同时满足边费用预算和从根出发的跳数上限。',
    ['V={0,...,data.n-1}; r=data.root; H=data.hops; B=data.budget; p_i=data.revenues[i]',
     'For each undirected (a,b,c) in data.edges create both directed arcs with cost c'],
    ['y_i in {0,1}, y_r=1; h_i integer in [0,H], h_r=0',
     'x_uv in {0,1}, with x_ur=0 for all arcs into root'],
    'max sum_i p_i*y_i',
    ['x_uv<=y_u for every directed arc',
     'h_v-h_u-(H+1)*x_uv>=-H for every directed arc',
     'sum_(u,i) x_ui=y_i for i!=r; sum_(u,r) x_ur=0',
     'sum_(u,v) c_uv*x_uv<=B'],
    r'(x_\d+_\d+_(tail|depth)|parent_\d+|budget)',['toolchains/inputs.py']),
'cut':definition(
    '按原始开放式切割模型选择模式、重复次数及模式内件数组成，最小化模式设置与重复成本。',
    ['i=indices(data.products); j=0..data.num_patterns-1; L=data.machine_length; M=max_i products[i].demand',
     'N_i=floor(L/products[i].length) using exact decimal fractions; b_i=max(1,ceil(log2(N_i+1))); a_ij=sum_(b=1..b_i) 2^(b-1)*w_ijb'],
    ['s_j,w_ijb in {0,1}; z_j integer in [0,M]; x_i>=0 continuous (source demand-LHS auxiliary)',
     'Reference linearization u_ijb in [0,M] continuous represents w_ijb*z_j'],
    'min data.cost_setup_pattern*sum_j s_j + data.cost_repetition*sum_j z_j',
    ['z_j<=M*s_j; z_(j-1)>=z_j for j>=1',
     'sum_i products[i].length*a_ij<=L*s_j for every j',
     'x_i+sum_j a_ij*z_j>=products[i].demand for every i; sum_i x_i<=sum_j z_j',
     'Reference exact envelopes: u_ijb<=M*w_ijb; u_ijb<=z_j; u_ijb>=z_j+M*w_ijb-M; demand products use sum_b 2^(b-1)*u_ijb'],
    r'(active_\d+|sort_\d+|width_\d+|demand_\d+|open_ended_extra|u_\d+_\d+_\d+_(w|z|exact))',
    ['toolchains/inputs.py','toolchains/representations.py']),
'clrp':definition(
    '联合选择仓点和容量受限车辆路线，每个客户恰好服务一次，路线回到出发仓点，车队数量不限。',
    ['D={0,...,m-1}, m=data.depots; V={m,...,m+data.customers-1}',
     'A={(i,j):i!=j and at least one endpoint is in V}; Q=data.vehicle_capacity; K=m-1; d_i=data.demand[i-m]',
     'c_ij=floor(100*Euclidean(data.coordinates[i],data.coordinates[j])) via exact integer square root',
     'F_k=data.opening_cost[k]; C_k=data.depot_capacity[k]; R=data.route_cost, all costs in supplied JSON units'],
    ['x_ij,open_k,a_ik in {0,1}; f_ij integer in [0,Q]; h_i integer in [1,m]'],
    'min sum_(i,j in A) (c_ij + (R if i in D else 0))*x_ij + sum_k F_k*open_k',
    ['f_ij <= (Q-d_i if i in V else Q)*x_ij; f_ij>=d_j*x_ij for j in V',
     'sum_in(i) x=1; sum_out(i) x=1; sum_in(i) f-sum_out(i) f=d_i for every customer',
     'sum_k a_ik=1; h_i=sum_k (k+1)*a_ik; a_ik<=open_k',
     'For each customer i and depot k, for z in {x_ki,x_ik}: z<=a_ik; h_i+K*z<=k+1+K; -h_i+K*z<=K-k-1',
     'sum_out(k) x-sum_in(k) x=0; sum_i d_i*a_ik<=C_k*open_k for every depot',
     'For distinct customers i,j: h_i-h_j+K*x_ij<=K and -h_i+h_j+K*x_ij<=K'],
    r'(load_(link|lower)_\d+_\d+|(in|out|load_balance|assign|label)_\d+|open_link_\d+_\d+|boundary_(assign|hi|lo)_\d+_\d+|depot_(balance|capacity)_\d+|label_(hi|lo)_\d+_\d+)',
    ['toolchains/inputs.py','toolchains/input_models/clrp.py']),
'batch':definition(
    '将同族作业组成容量受限批次，在相同并行机器上安排批次，最小化作业加权拖期。',
    ['i,j,k index data.jobs in zero-based list order; machine m=0..data.machines-1; B=data.max_batch_size',
     'p_i,r_i,d_i,w_i bind processing,release,due,weight; w_i is exact decimal text; H=max_i r_i+sum_i p_i',
     'A={(i,j):i<=j and jobs[i].family=jobs[j].family}; same-family jobs have equal processing times'],
    ['x_ij in {0,1} for (i,j) in A; a_im,o_ik in {0,1} for all i,m and i<k',
     's_i integer in [0,H-p_i]; t_j integer in [0,max(0,H-d_j)]; a_00=1 and a_0m=0 for m>0'],
    'min sum_j w_j*t_j in business units; reference IR uses exact integer coefficients 100*w_j',
    ['sum_(i:(i,j) in A) x_ij=1 for every j; sum_(j:(i,j) in A) x_ij<=B*x_ii for every i',
     's_i-H*x_ij>=r_j-H; t_j-s_i-H*x_ij>=p_i-d_j-H for all (i,j) in A',
     's_i<=(H-p_i)*x_ii; sum_m a_im=x_ii',
     'o_ik<=x_ii and o_ik<=x_kk for all i<k',
     's_i-s_k+H*o_ik+H*a_im+H*a_km<=3H-p_i for all i<k,m',
     's_k-s_i-H*o_ik+H*a_im+H*a_km<=2H-p_k for all i<k,m'],
    r'((release|tardy)_\d+_\d+|(cap|active_time|machine|assign)_\d+|order_active_(i|k)_\d+_\d+|nonoverlap_(f|b)_\d+_\d+_\d+)',
    ['toolchains/inputs.py','datasets/batch_v1.py']),
'control':definition(
    '为全部场景选择同一模式序列，满足最短驻留、切换次数、模式时长及状态安全约束，优化终端收益。',
    ['s=indices(data.scenarios); common T=scenarios[0].horizon and mode alphabet k=indices(scenarios[0].matrices)',
     'Each scene has its own state dimension, initial vector, matrices A_sk, reward r_s, dwell L_s, max_switches and mode_time_caps'],
    ['u_tk,a_tk in {0,1}; x_stj continuous in [0,1], x_s0j=initial_sj',
     'Reference v_stkj continuous in [0,1] equals u_tk*x_stj; g in [0,1] continuous only when objective=worst'],
    'expected: max (1/number_of_scenarios)*sum_s,j reward_sj*x_s,T,j; worst: max g',
    ['sum_k u_tk=1; a_0k=u_0k; for t>=1: a_tk>=u_tk-u_(t-1),k; a_tk<=u_tk; a_tk<=1-u_(t-1),k',
     'For every scene,t,k: sum_(h=t..t+L_s-1) u_hk>=L_s*a_tk when t+L_s<=T; otherwise a_tk=0',
     'For every scene: sum_(t>=1,k) a_tk<=max_switches_s; sum_t u_tk<=mode_time_caps_sk for every k',
     'For every scene,t,k,j: v_stkj<=u_tk; v_stkj<=x_stj; v_stkj>=x_stj+u_tk-1',
     'sum_k v_stkj=x_stj; x_s,t+1,j=sum_k,i A_sk[j,i]*v_stki for every scene,t,j',
     'If state_bounds is supplied, lo_stj<=x_stj<=hi_stj for all listed t,j, including t=0',
     'For worst objective: g<=sum_j reward_sj*x_s,T,j for every scene; g retains the source bounds [0,1]'],
    r'(one_mode_\d+|start_\d+_\d+_(initial|lower|current|previous)|scenario\d+_(prod_(mode|state|exact)_\d+_\d+_\d+|dwell_\d+_\d+|disaggregate_state_\d+_\d+|original_state_transition_\d+_\d+|switch_budget|occupation_\d+|state_\d+_\d+_safety_(lower|upper))|worst_scenario_\d+)',
    ['toolchains/inputs.py']),
'kpcg':definition(
    '从有互斥关系的物品中选择总收益最大的集合，并满足背包容量。',
    ['i indexes data.profits and data.weights; E=data.edges; C=data.capacity'],
    ['x_i in {0,1}'],'max sum_i data.profits[i]*x_i',
    ['sum_i data.weights[i]*x_i<=C; x_u+x_v<=1 for every (u,v) in E'],
    r'(capacity|conflict_\d+)',['toolchains/input_models/packing_scheduling.py']),
'rkp':definition(
    '在最多 Gamma 件已选物品的重量同时达到上限时，背包仍须满足容量约束。',
    ['a_i=data.nominal_weights[i]; delta_i=data.maximum_weights[i]-a_i; Gamma=data.gamma'],
    ['x_i in {0,1}; rho integer in [0,max delta]; q_i integer in [0,delta_i]'],
    'max sum_i data.profits[i]*x_i',
    ['q_i+rho>=delta_i*x_i; sum_i(a_i*x_i+q_i)+Gamma*rho<=data.capacity',
     'Original replay adds the Gamma largest deviations among selected items.'],
    r'(deviation_\d+|robust_capacity)',['toolchains/input_models/packing_scheduling.py']),
'mmkp':definition(
    '在每组中恰选一个配置，在所有资源预算内最大化总收益。',
    ['i indexes data.groups; j indexes options in each group; k indexes data.capacities'],
    ['x_ij in {0,1}'],'max sum_ij data.groups[i][j].profit*x_ij',
    ['sum_j x_ij=1; sum_ij data.groups[i][j].resources[k]*x_ij<=data.capacities[k]'],
    r'(one_configuration_\d+|resource_\d+)',['toolchains/input_models/packing_scheduling.py']),
'mrip':definition(
    '在硬截止日期前按优先关系安排多模式活动，选择使资源购置费用最低的容量。',
    ['i indexes data.modes; a mode supplies its own duration d_im and resource vector',
     'H=data.due; k<data.renewable are renewable; remaining k are nonrenewable',
     'data.tardiness_cost_retained is source metadata under the hard-deadline contract'],
    ['x_imt in {0,1} for mode m starting at integer t; y_k is purchased integer capacity'],
    'min sum_k data.costs[k]*y_k',
    ['Exactly one mode and start per job in [0,H-d_im]; successor starts after predecessor finishes',
     'Each slot’s renewable load is <= y_k; total nonrenewable use is <= y_k',
     'Upper bound for y_k is the sum of per-job maximum mode requirements'],
    r'(one_mode_start_\d+|precedence_\d+_\d+|peak_resource_\d+_\d+|total_resource_\d+)',
    ['toolchains/input_models/packing_scheduling.py']),
'rcpsp':definition(
    '按优先关系和固定可再生资源容量安排不可中断的活动，使项目完工时间最小。',
    ['i indexes data.jobs; duration and resource demand are supplied for each job',
     'The final zero-duration dummy job is the unique project sink; H=sum_i duration_i'],
    ['x_i,0,t in {0,1} for a job starting at integer t in its feasible time window'],
    'min start time of the project sink',
    ['Exactly one start per job; successor starts after predecessor finishes',
     'For each resource and integer slot, simultaneous use does not exceed its original capacity'],
    r'(one_mode_start_\d+|precedence_\d+_\d+|peak_resource_\d+_\d+)',
    ['toolchains/input_models/packing_scheduling.py']),
'cpmp':definition(
    '在原始贝位内重新排放集装箱，以最少的移动使每列自底向顶的优先级非递增。',
    ['data.stacks contains the initial stacks bottom to top; data.capacity is their common height limit'],
    ['The decision is a finite sequence of pairs (source stack, destination stack).'],
    'min number of top-container moves',
    ['Each move removes the top container from a nonempty source and places it on a distinct, non-full stack.',
     'Replay every move from the original bay; final stacks must have nonincreasing priorities from bottom to top.'],
    r'(?!)',['toolchains/procedures.py','datasets/public_cpmp.py']),
'tsp':definition(
    '在原始 TSPLIB 坐标上访问每个城市恰好一次并回到起点，最小化完整环路距离。',
    ['i indexes data.coords in original node order; the metric is data.edge_weight_type'],
    ['The tour is a permutation of 0..n-1 starting at 0.'],
    'min sum of integer TSPLIB edge weights over consecutive cities and the closing edge',
    ['Visit every original city exactly once. Costs use the specified TSPLIB rounding for EUC_2D, CEIL_2D, or ATT.'],
    r'(?!)',['toolchains/procedures.py','datasets/public_tsp.py']),
'linear_model':definition(
    '仅提供数学模型的线性或混合整数优化实例；没有额外业务叙述可恢复。',
    ['j indexes data.model.variables; i indexes data.model.constraints; names,domains,lb,ub bind those exact records',
     'A_ij=row[i].expression.linear.get(variable[j].name,0); a_i0=row[i].expression.constant; b_i=row[i].rhs; sense_i=row[i].sense',
     'c_j=objective.expression.linear.get(variable[j].name,0); c0=objective.expression.constant'],
    ['x_j has exactly the original binary/integer/continuous domain and bounds; None bounds are unbounded'],
    'min or max (c0+sum_j c_j*x_j) as specified by data.model.objective.sense',
    ['a_i0+sum_j A_ij*x_j sense_i b_i for every original row; this input schema rejects nonlinear and general constraints'],
    r'.*',['toolchains/inputs.py']),
}


def mathematical_definition(family,ir):
    if family not in DEFINITIONS:raise ValueError('No registered parametric definition')
    root=Path(__file__).resolve().parents[2]
    reviewed=json.loads((Path(__file__).with_name('parametric_sources.json')).read_bytes())
    spec=deepcopy(DEFINITIONS[family]);sources=spec.pop('frontend_sources')
    sources+=['toolchains/core.py','toolchains/input_schema.py']
    bound=[]
    for relative in sorted(set(sources)):
        name='orpick/'+relative;p=root/name
        actual=hashlib.sha256(p.read_bytes()).hexdigest()
        expected=reviewed.get(name)
        allowed=[expected] if isinstance(expected,str) else expected or []
        if actual not in allowed:raise ValueError('Frontend changed; review parametric definition: '+name)
        bound.append({'code_path':name,'sha256':actual})
    pattern=spec.pop('reference_row_pattern')
    uncovered=[r['name'] for r in ir['constraints'] if re.fullmatch(pattern,r['name']) is None]
    if uncovered:raise ValueError('Unrepresented reference constraint family: '+str(uncovered[:3]))
    spec.update(schema_version='orpick-parametric-definition-v1',index_convention='Zero-based unless explicitly stated otherwise',
        definition_sources=bound,reference_coverage={'rows':len(ir['constraints']),'uncovered_rows':0,
            'check':'source-version binding and named constraint-family coverage; not a new semantic-equivalence proof'})
    return spec
