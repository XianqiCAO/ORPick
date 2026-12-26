"""Source-backed session interfaces for the frozen 33-recipe menu.

Pure descriptions: no runtime probes, solver calls, scores, or route advice.
The caller may attach these to a copied session menu card; legacy catalog
records and frozen assets remain unchanged. Runtime acceptance is not asserted.
"""
from copy import deepcopy

from .pool import NATIVE_RECIPES


SCHEMA_VERSION = 'orpick-session-recipe-capability-v1'
POOL_ID = 'orpick-benchmark-v1'


def _entry(routes, export, initial, bound, source, *restrictions):
    return {
        'observation_route': list(routes),
        'live_verified_solution_export': export,
        'initial_incumbent_mode': list(initial),
        'legal_global_bound_route': bound,
        'restrictions': list(restrictions),
        'source_files': ['orpick/toolchains/' + source + '.py'],
    }


_NATIVE_CAPABILITIES = {
    recipe: _entry(('recipe_phase', 'native_verified_checkpoint'), 'available', ('best',),
                   'none', 'procedures', '完整原题解可保留作已验收候选；不迁移搜索状态。')
    for recipe in NATIVE_RECIPES
}


_CAPABILITIES = {
    'U01': _entry(('recipe_phase', 'scip_events'), 'available', ('mapping',),
        'independent_full_original_events', 'general',
        '原变量完整初值经SCIP.addSol接收；不迁移搜索树。'),
    'U02': _entry(('recipe_phase', 'highs_progress_events', 'highs_solution_events'),
        'conditional', ('hint',), 'independent_full_original_mip_events', 'general',
        '在线完整向量依赖当前HiGHS运行库方案回调；纯LP不能假定有MIP方案事件。',
        'setSolution依赖原生API可用和接受结果；API接受不保证搜索采用。'),
    'U03': _entry(('recipe_phase', 'cbc_stdout_log'), 'terminal_only', ('cold',),
        'terminal_full_original', 'general',
        'CBC当前桥仅终态导出完整解；日志目标值不能重建可交付方案。',
        '实时日志界不是登记的C证据；F零目标界不作原目标证据；未接初值接口。'),
    'U05': _entry(('recipe_phase', 'cp_sat_solution_callback', 'cp_sat_bound_callback'),
        'available', ('hint',), 'independent_full_original_events', 'general',
        '须先通过无损整数转换及范围检查；不得离散化真实连续决策。',
        'AddHint不保证搜索采用；目标和界按精确倍率恢复原单位。'),
    'U08': _entry(('initialization_phase', 'neighborhood_iterations', 'scip_events'),
        'available', ('current',), 'initial_full_model_only', 'general',
        '原解作为Hamming邻域中心，不迁移旧邻域状态。',
        '受限邻域界不是原题全局界；导入后跳过初始化可能没有本链新全局界。'),
    'U10': _entry(('scip_events', 'original_space_projection'), 'available', ('mapping',),
        'independent_exact_equivalent_events', 'representations',
        '仅注册QSAP、切割、控制表示；恢复全部原乘积辅助量后才可验解。',
        '初值须完整映射并经目标模型检查及SCIP.addSol接受。'),
    'U11': _entry(('partition_phase', 'master_phase', 'recourse_lp_phase', 'benders_iterations'),
        'available', ('best',), 'master_candidate_iteration_boundary', 'general',
        '只保留原解为primal incumbent；不导入旧割池或将其当主问题当前解。',
        '完整补救LP完成后才有原题方案；界在有主候选的迭代边界登记，内部显示界不直接作原题证据。'),
    'U12': _entry(('compile_phase', 'minizinc_stdout_solution_vectors'), 'conditional', ('cold',),
        'terminal_exact_conversion_only', 'external',
        '流式向量须与完整原变量集合一致才可直接验解；否则原空间恢复在终态。',
        '未接初值接口；C仅使用精确转换的合格最优终态及原题验解。'),
    'U14': _entry(('export_phase', 'detection_phase', 'gcg_stdout_log'), 'terminal_only', ('cold',),
        'terminal_full_original_outward_rounded', 'external',
        'GCG当前桥仅在终态write solution后导入完整解；未接初值文件。',
        '实时显示界不是C证据；终态界须检查退出状态并向外舍入；检测结构不等于采用分解。'),
    'LOT_EXT': _entry(('scip_events', 'original_space_projection'), 'available', ('mapping',),
        'independent_exact_equivalent_events', 'representations',
        '对同一原生产计划作确定性物料流分解；映射失败则冷启动，不新增生产搜索。'),
    'LOT_FO': _entry(('initialization_phase', 'block_iterations', 'scip_events'),
        'available', ('current',), 'initial_full_model_only', 'general',
        '原解初始化固定—优化中心；受限分块界不登记。',
        '导入后跳过初始化可能没有本链新全局界。'),
    'MWCS_CUT': _entry(('connectivity_separation_iterations', 'scip_events', 'connected_set_encoding'),
        'available', ('best', 'mapping'), 'independent_valid_connectivity_master_events', 'network',
        '保留原连通集并映射y/r主变量；仅连通候选能编码完整原整数流。',
        '断连主问题候选不能交付，须继续已有连通分离。'),
    'MWCS_LNS': _entry(('growth_iterations', 'pruning_iterations', 'connected_set_encoding'),
        'available', ('best',), 'none', 'network',
        '原连通集只作为best保留；原多起点增长规则照旧，无已登记原题全局界。'),
    'BATCH_CP': _entry(('cp_sat_solution_callback', 'cp_sat_bound_callback', 'schedule_encoding'),
        'available', ('hint',), 'independent_exact_equivalent_events', 'batching',
        '完整原排程映射为CP提示；AddHint不保证搜索采用。',
        '原模型百分单位的目标和界须除以100。'),
    'BATCH_SLOT': _entry(('scip_events', 'slot_schedule_projection'), 'available', ('mapping',),
        'independent_exact_equivalent_events', 'batching',
        '原排程须完整映射为槽位、机器和顺序赋值并由SCIP接受；原单位倍率保留。'),
    'BATCH_ILS': _entry(('dispatch_phase', 'order_perturbation_iterations', 'schedule_encoding'),
        'available', ('cold',), 'none', 'batching',
        '任意排程不能可靠反推固定dispatch作业顺序；不为接力新增逆向搜索。',
        '可回传自己的完整排程，但无已登记全局界。'),
    'QSAP_CP': _entry(('cp_sat_solution_callback', 'cp_sat_bound_callback', 'assignment_encoding'),
        'available', ('hint',), 'independent_exact_equivalent_events', 'selection',
        '原指派提交AddHint，不保证搜索采用；全部乘积量纯编码后原题验解。',
        '成本及界按精确倍率恢复原单位。'),
    'QSAP_TS': _entry(('tabu_iterations', 'assignment_encoding'), 'available', ('current', 'best'),
        'none', 'selection', '原指派初始化当前解及best；不迁移旧Tabu表，无已登记全局界。'),
    'CUT_LBBD': _entry(('master_phase', 'recourse_lp_phase', 'logic_cut_iterations'),
        'available', ('best',), 'master_candidate_iteration_boundary', 'general',
        '保留原完整方案；新有限主问题和no-good割照旧建立。',
        '完整可行补救后才有成果；当前仅在有主候选的迭代边界登记合法界。'),
    'CUT_PATTERN_LNS': _entry(('initialization_phase', 'pattern_block_iterations', 'scip_events'),
        'available', ('current',), 'initial_full_model_only', 'general',
        '原解初始化图样固定—优化中心；受限图样界不登记。',
        '导入后跳过初始化可能没有本链新全局界。'),
    'CLRP_TWOLEVEL': _entry(('location_assignment_phase', 'route_construction_phase', 'route_encoding'),
        'available', ('current', 'conditional'), 'none', 'location_routing',
        '只导入客户所属仓库，路线仍按原最近邻/2-opt构造；不能把外层分配当完整成果。',
        '原路线须能可靠解码且目标一致，否则冷启动；无已登记全局界。'),
    'CLRP_ALNS': _entry(('destroy_repair_iterations', 'current_and_best_metrics', 'route_encoding'),
        'available', ('current', 'best', 'conditional'), 'none', 'location_routing',
        '原完整路线及仓库分配初始化当前解和best。',
        '路线覆盖、分配、容量和目标一致性解码失败则冷启动；无已登记全局界。'),
    'GUB_CP': _entry(('cp_sat_solution_callback', 'cp_sat_bound_callback', 'cover_encoding'),
        'available', ('hint',), 'independent_exact_equivalent_events', 'selection',
        '原覆盖选择提交AddHint，不保证搜索采用；完整原覆盖向量须验解。'),
    'GUB_LR': _entry(('lagrangian_iterations', 'repair_iterations', 'cover_encoding'),
        'available', ('best',), 'none', 'selection',
        '原覆盖集作为best；乘子和修复流程照旧。',
        '已有拉格朗日值仅显示，未登记为C证据。'),
    'GUB_CORE': _entry(('lp_phase', 'core_expansion_iterations', 'scip_events'),
        'available', ('best',), 'full_lp_and_unrestricted_core_events', 'selection',
        '只保留原完整解；LP和核心扩张规则照旧。',
        '部分核心界不是原题全局界；仅完整LP松弛及完全扩张模型界可登记。'),
    'HUB_SWAP': _entry(('initialization_phase', 'hub_swap_iterations', 'scip_events'),
        'available', ('current', 'best'), 'initial_full_model_only', 'network',
        '原完整OD流、枢纽和分配初始化交换邻域；受限交换/分配界不登记。',
        '导入后跳过初始化可能没有本链新全局界。'),
    'STPRBH_LAYER': _entry(('scip_events', 'layered_tree_projection'), 'available', ('mapping',),
        'independent_exact_equivalent_events', 'representations',
        '原树按实际深度映射至层/弧；保持预算和跳数，映射须经目标模型及SCIP接受。'),
    'STPRBH_LNS': _entry(('tree_growth_iterations', 'restart_iterations', 'tree_encoding'),
        'available', ('best',), 'none', 'network',
        '原树只保留为best；原根树重启生长规则照旧，无已登记全局界。'),
    'SUKP_CP': _entry(('cp_sat_solution_callback', 'cp_sat_bound_callback', 'union_encoding'),
        'available', ('hint',), 'independent_exact_equivalent_events', 'selection',
        '提示导入原物品选择，并重建同一选择的精确并集；不照抄冗余激活元素。',
        'AddHint不保证搜索采用。'),
    'SUKP_TS': _entry(('greedy_iterations', 'tabu_iterations', 'union_encoding'),
        'available', ('current', 'best'), 'none', 'selection',
        '原物品选择初始化并集计数及搜索；不迁移Tabu状态，无已登记全局界。'),
    'SUKP_LNS': _entry(('initialization_phase', 'shared_element_block_iterations', 'scip_events'),
        'available', ('current',), 'initial_full_model_only', 'general',
        '原解初始化固定—优化中心；受限物品块界不登记。',
        '导入后跳过初始化可能没有本链新全局界。'),
    'CTRL_AUTOMATON': _entry(('scip_events', 'original_space_projection'), 'available', ('mapping',),
        'independent_exact_equivalent_events', 'planning',
        '原模式序列映射为自动机弧并保留原连续状态；不量化状态。'),
    'CTRL_BLOCK': _entry(('block_trials', 'boundary_trials', 'scenario_replay_encoding'),
        'available', ('current', 'best'), 'initial_full_model_only', 'planning',
        '原模式序列初始化分块搜索；回传编码全部原场景，不另启恢复求解。',
        '重放不新增全局界；导入后跳过初始化可能没有本链新全局界。'),
}


def capability(recipe_id):
    """Return detached, JSON-safe descriptions for one actual pool recipe.

    ``available`` means an implemented export path, not that an event/candidate
    will occur within the budget. Every exported witness still requires the
    original checker. Unknown, alias, and excluded legacy IDs fail closed.
    """
    if not isinstance(recipe_id, str):
        raise ValueError('recipe_not_in_session_capabilities:' + str(recipe_id))
    entry = _CAPABILITIES.get(recipe_id) or _NATIVE_CAPABILITIES.get(recipe_id)
    if entry is None:
        raise ValueError('recipe_not_in_session_capabilities:' + recipe_id)
    return {
        'schema_version': SCHEMA_VERSION,
        'pool_id': POOL_ID,
        'recipe_id': recipe_id,
        'evidence_level': 'source_interfaces_only',
        'runtime_acceptance': 'not_asserted',
        'search_state_transfer': False,
        **deepcopy(entry),
    }
