"""Author-confirmed benchmark membership; legacy execution stays explicit."""
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

from .parameters import resolve_parameters


POOL_ID = 'orpick-benchmark-v1'
AUTONOMOUS_CONTRACT = 'orpick-autonomous-v1'
NATIVE_RECIPES = {
    'CPMP_ASTAR': ('cpmp', '倒箱 A* 搜索', 'A_STAR', '优先扩展移动次数下界最小的状态，保留状态上限。'),
    'CPMP_GREEDY': ('cpmp', '倒箱贪心最佳优先搜索', 'GREEDY_BEST_FIRST', '优先扩展错放箱较少的状态，触及状态上限时用剩余预算做束搜索。'),
    'TSP_NN2OPT': ('tsp', '最近邻加 2-opt', 'NN_2OPT', '用最近邻构造完整路线，按原始距离做 2-opt。'),
    'TSP_SWEEP2OPT': ('tsp', '极角扫描加 2-opt', 'SWEEP_2OPT', '按坐标极角构造完整路线，按原始距离做 2-opt。'),
}


def is_autonomous_session(session):
    return (session or {}).get('mode_contract_version') == AUTONOMOUS_CONTRACT


@lru_cache(maxsize=1)
def _definition():
    value = json.loads(Path(__file__).with_name('benchmark_pool.json').read_text())
    ids = [r['id'] for r in value['recipes']]
    partition = ids + list(value['aliases']) + list(value['excluded'])
    if (value['pool_id'] != POOL_ID or len(ids) != 33
            or len(partition) != len(set(partition)) or len(partition) != 45
            or any(target not in ids for target in value['aliases'].values())):
        raise ValueError('Invalid benchmark pool membership')
    return value


def definition():
    return deepcopy(_definition())


def recipe_ids(*, include_native=False):
    base = tuple(r['id'] for r in _definition()['recipes'])
    return base + tuple(NATIVE_RECIPES) if include_native else base


def native_cards():
    return [dict(id=uid, name=name, families=[family], layer='domain', priority='P2',
                 independent_method=True, description=description,
                 identity={'formulation': family.upper(), 'solver': 'Python', 'procedure': procedure},
                 limitations=['F/Q 原题可行解回放；无 C 题全局界认证。'])
            for uid, (family, name, procedure, description) in NATIVE_RECIPES.items()]


def require_recipe(tool):
    if tool not in recipe_ids(include_native=True):
        raise ValueError('recipe_not_in_benchmark_pool:' + tool)


def fixed_parameters(tool, problem=None, task=None):
    """Resolve controller-owned defaults, including the fixed C task overlay."""
    require_recipe(tool)
    values = resolve_parameters(tool, {}, problem)
    if task is not None and task.kind == 'C' and 'relative_gap' in values:
        values['relative_gap'] = task.relative_gap
    return values
