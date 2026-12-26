"""Readable method IDs at public/model boundaries; frozen execution IDs stay stable.

Unknown and historical-only IDs pass through the resolver so the existing
membership and applicability gates remain responsible for rejecting them.
Projection never edits the canonical record or rewrites free-form data/text.
"""
from copy import deepcopy


METHOD_ID_SCHEME = 'orpick-method-ids-v1'

INTERNAL_TO_METHOD = {
    'U01': 'MILP_SCIP',
    'U02': 'MILP_HIGHS',
    'U03': 'MILP_CBC',
    'U05': 'CP_SAT',
    'U08': 'LB_SCIP',
    'U10': 'QB_SCIP',
    'U11': 'BD_SCIP_HIGHS',
    'U12': 'CP_CHUFFED',
    'U14': 'SD_GCG',
    'LOT_EXT': 'LOT_EXT',
    'LOT_FO': 'LOT_FO',
    'MWCS_CUT': 'MWCS_CUT',
    'MWCS_LNS': 'MWCS_MGP',
    'BATCH_CP': 'BATCH_CP_SAT',
    'BATCH_SLOT': 'BATCH_SLOT',
    'BATCH_ILS': 'BATCH_ROP',
    'QSAP_CP': 'QSAP_CP_SAT',
    'QSAP_TS': 'QSAP_TS',
    'CUT_LBBD': 'CUT_LBBD',
    'CUT_PATTERN_LNS': 'CUT_FO',
    'CLRP_TWOLEVEL': 'CLRP_TWOLEVEL',
    'CLRP_ALNS': 'CLRP_ALNS',
    'GUB_CP': 'GUB_CP_SAT',
    'GUB_LR': 'GUB_LR',
    'GUB_CORE': 'GUB_CORE',
    'HUB_SWAP': 'HUB_SWAP',
    'STPRBH_LAYER': 'STPRBH_LAYER',
    'STPRBH_LNS': 'STPRBH_RTG',
    'SUKP_CP': 'SUKP_CP_SAT',
    'SUKP_TS': 'SUKP_TS',
    'SUKP_LNS': 'SUKP_FO',
    'CTRL_AUTOMATON': 'CTRL_AUTOMATON',
    'CTRL_BLOCK': 'CTRL_BLOCK',
}
_METHOD_TO_INTERNAL = {method: internal for internal, method in INTERNAL_TO_METHOD.items()}
if len(INTERNAL_TO_METHOD) != 33 or len(_METHOD_TO_INTERNAL) != 33:
    raise ValueError('Method IDs must be a 33-recipe bijection')
if any(method in INTERNAL_TO_METHOD and method != internal
       for internal, method in INTERNAL_TO_METHOD.items()):
    raise ValueError('A method ID cannot name another execution recipe')


def resolve_recipe_id(value):
    """Resolve a known public spelling without admitting an otherwise illegal ID."""
    return _METHOD_TO_INTERNAL.get(value, value) if isinstance(value, str) else value


def method_recipe_id(value):
    """Return the method spelling for a known execution/public ID."""
    canonical = resolve_recipe_id(value)
    return INTERNAL_TO_METHOD.get(canonical, value) if isinstance(canonical, str) else value


def recipe_id_choices():
    """CLI spellings; internal-only historical/excluded recipes are not added."""
    return tuple(dict.fromkeys((*INTERNAL_TO_METHOD, *INTERNAL_TO_METHOD.values())))


_ID_FIELDS = frozenset({'recipe_id', 'tool_id', 'tool', 'recipe', 'selected_recipe',
    'current_recipe', 'current_recipe_id', 'previous_recipe_id', 'target_recipe_id'})
_ID_LIST_FIELDS = frozenset({'eligible_target_ids', 'eligible_ids', 'candidate_ids',
    'candidate_recipe_ids', 'recipe_ids', 'candidates'})


def model_recipe_view(value):
    """Copy cards/review facts, projecting only their structured identifier fields.

    Apply to tool cards, canonical review snapshots or delivery metadata, not
    arbitrary instance data. Hashes, snapshot IDs, timestamps, free text, paths
    and the underlying canonical evidence remain unchanged.
    """
    if isinstance(value, dict):
        projected = {}
        for key, item in value.items():
            if key in _ID_FIELDS and isinstance(item, str):
                projected[key] = method_recipe_id(item)
            elif key in _ID_LIST_FIELDS and isinstance(item, (list, tuple)):
                projected[key] = [method_recipe_id(x) if isinstance(x, str)
                                  else model_recipe_view(x) for x in item]
            else:
                projected[key] = model_recipe_view(item)
        return projected
    if isinstance(value, (list, tuple)):
        return [model_recipe_view(item) for item in value]
    return deepcopy(value)


def normalize_recipe_request(request):
    """Copy a fresh public request before its execution identity is frozen."""
    value = deepcopy(request)
    if isinstance(value, dict) and 'tool_id' in value:
        value['tool_id'] = resolve_recipe_id(value['tool_id'])
    return value
