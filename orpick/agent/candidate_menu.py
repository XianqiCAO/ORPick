"""Cheap candidate screening over one existing reference; no backend preflight."""
from collections import Counter

from ..toolchains.pool import POOL_ID,fixed_parameters,recipe_ids,require_recipe
from ..toolchains.tasks import autonomous_stage_task, capability
from ..toolchains.method_ids import method_recipe_id


def candidate_menu(cards,problem,task,runtime_inventory,*,recipe=None,autonomous=False):
    """Reject only declared hard incompatibilities, without converting models.

    Environment facts come from the version-bound release inventory. Numeric
    range checks, alternative conversions and live runtime checks remain inside
    the one selected worker's existing strict preflight.
    """
    domains=Counter(v['type'] for v in problem.ir['variables'])
    integers=domains['binary']+domains['integer'];continuous=domains['continuous']
    menu=[];checks=[];parameters={}
    selected=set(recipe_ids(include_native=True))
    if recipe is not None:require_recipe(recipe)
    for card in cards:
        uid=card['recipe_id']
        if recipe is not None and uid!=recipe:continue
        if uid not in selected:
            checks.append({'recipe_id':uid,'candidate':False,
                'exclusion_reasons':['recipe_not_in_benchmark_pool'],
                'strict_preflight':'deferred_to_selected_guarded_worker'})
            continue
        published=runtime_inventory['tools'][uid]
        if type(published['available']) is not bool:raise ValueError('Invalid published runtime availability')
        reasons=[]
        stage_task = autonomous_stage_task(uid, task) if autonomous else task
        if not capability(uid).get(stage_task.kind,False):reasons.append('task_path_not_registered')
        if (problem.family not in published['input_families']
                or problem.family not in card.get('input_families',published['input_families'])):
            reasons.append('frontend_family_not_registered')
        if not published['available']:reasons.append('runtime_unavailable_at_release')
        alternate_integer=uid in {'U12','U13'} and problem.family=='qsap'
        if uid in {'U05','U12','U13'} and continuous and not alternate_integer:
            reasons.append('continuous_variables_not_supported_by_registered_integer_frontend')
        if uid=='U08' and not domains['binary']:reasons.append('binary_decisions_required')
        if uid=='U09' and not integers:reasons.append('integer_decisions_required')
        if uid=='U11' and not (integers and continuous):reasons.append('discrete_and_continuous_decisions_required')
        checks.append({'recipe_id':uid,'candidate':not reasons,'exclusion_reasons':reasons,
                       'strict_preflight':'deferred_to_selected_guarded_worker'})
        if reasons:continue
        # Registered defaults and a small count-based auto default, not a
        # mathematical applicability or environment check.
        defaults=fixed_parameters(uid,problem,stage_task)
        parameters[uid]=defaults
        visible={k:card[k] for k in ['recipe_id','display_name_zh','identity','description',
            'task_evidence','soft_preference','registered_default_parameters','limitations']}
        visible['method_id']=method_recipe_id(uid)
        visible['task_capability']=capability(uid)
        visible['pool_id']=POOL_ID
        visible['effective_default_parameters']=defaults
        menu.append(visible)
    return menu,checks,parameters
