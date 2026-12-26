"""Expose executable component combinations from the prepared question menu.

Discovery and selection use only public metadata and resolved question defaults.
The selected worker checks mathematical applicability and instance-specific limits.
"""
from collections.abc import Sequence
from copy import deepcopy
from functools import lru_cache

from pydantic import Field, model_validator

from ..toolchains.input_schema import DataModel
from ..toolchains.method_ids import method_recipe_id
from ..toolchains.parameters import parameter_schema, resolve_parameters
from ..toolchains.pool import definition, native_cards
from ..toolchains.tasks import TaskContract, autonomous_stage_task, capability


class ComponentChoice(DataModel):
    formulation: str | None = None
    solver: str | None = None
    procedure: str | None = None
    method_id: str | None = None
    configuration: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def complete_selector(self):
        if self.method_id is None:
            if not self.formulation or not self.solver:
                raise ValueError("component selection requires formulation and solver")
        elif any(field is not None for field in (self.formulation, self.solver, self.procedure)):
            raise ValueError("use either method_id or component fields")
        return self


# Explicitly list the controls consumed by these implementations. New entries in
# a legacy or future worker schema should not accidentally become model actions.
_DIRECT = "seed relative_gap"
_NEIGHBORHOOD = _DIRECT + " initial_fraction initial_time_cap_s subproblem_time_s max_iterations stall_cycles"
_MASTER = _DIRECT + " master_time_s master_fraction max_iterations"
_ROUTES = _DIRECT + " outer_fraction outer_time_cap_s two_opt"
_TABU = "seed max_iterations tabu_tenure search_fraction"
_CONTROLS = {
    "U01": _DIRECT, "U02": _DIRECT, "U03": "relative_gap", "U05": _DIRECT,
    "U08": _NEIGHBORHOOD + " initial_radius", "U10": _DIRECT + " solve_fraction",
    "U11": _MASTER + " optimality_tolerance phase_one_tolerance",
    "U12": "seed solve_fraction", "U14": _DIRECT,
    "LOT_EXT": _DIRECT, "LOT_FO": _NEIGHBORHOOD + " window_periods",
    "MWCS_CUT": _DIRECT + " max_iterations subproblem_time_s search_fraction",
    "MWCS_LNS": "seed max_restarts search_fraction", "BATCH_CP": _DIRECT,
    "BATCH_SLOT": _DIRECT, "BATCH_ILS": "seed max_iterations perturb_every",
    "QSAP_CP": _DIRECT + " solve_fraction",
    "QSAP_TS": _TABU + " pair_move_interval pair_samples",
    "CUT_LBBD": _MASTER, "CUT_PATTERN_LNS": _NEIGHBORHOOD,
    "CLRP_TWOLEVEL": _ROUTES,
    "CLRP_ALNS": _ROUTES + " max_iterations destroy_size search_fraction temperature_fraction cooling_steps adaptation_rate repair_noise",
    "GUB_CP": _DIRECT + " solve_fraction",
    "GUB_LR": "max_iterations step_size step_decay search_fraction",
    "GUB_CORE": _DIRECT + " relaxation_fraction initial_core_fraction expansion_factor subproblem_time_s max_iterations",
    "HUB_SWAP": _DIRECT + " initial_fraction subproblem_time_s max_iterations stall_limit",
    "STPRBH_LAYER": _DIRECT + " solve_fraction",
    "STPRBH_LNS": "seed max_restarts rcl_size search_fraction",
    "SUKP_CP": _DIRECT + " solve_fraction", "SUKP_TS": _TABU,
    "SUKP_LNS": _NEIGHBORHOOD, "CTRL_AUTOMATON": _DIRECT,
    "CTRL_BLOCK": _DIRECT + " initial_fraction search_fraction max_sweeps",
    "CPMP_ASTAR": "", "CPMP_GREEDY": "seed", "TSP_NN2OPT": "seed", "TSP_SWEEP2OPT": "seed",
}


@lru_cache(maxsize=1)
def _identities():
    recipes = definition()["recipes"] + native_cards()
    result = {
        card["id"]: {k: card["identity"][k] for k in ("formulation", "solver", "procedure")}
        for card in recipes
    }
    # These two adapters construct a full original witness in Python.
    for uid in ("BATCH_ILS", "GUB_LR"):
        result[uid]["solver"] = "Python"
    return result


@lru_cache(maxsize=len(_CONTROLS))
def _schema_properties(uid):
    return parameter_schema(uid)["properties"]


def _controls(uid, family, kind):
    keys = set(_CONTROLS[uid].split())
    if uid == "U12" and family != "qsap":
        keys.discard("solve_fraction")
    if kind == "F":
        if uid in {"BATCH_ILS", "STPRBH_LNS"}:
            return set()  # Deterministic dispatch / root-only witness delivered before search.
        if uid == "U03":
            keys.discard("relative_gap")  # The worker uses a zero feasibility objective.
        if uid in {"CLRP_TWOLEVEL", "CLRP_ALNS"}:
            keys &= {"seed", "relative_gap", "outer_fraction", "outer_time_cap_s"}
    return keys


def _entries(menu):
    """The prepared menu already limits family, installed engines and task paths."""
    seen = set()
    for card in menu:
        uid = card["recipe_id"]
        if uid in seen or uid not in _CONTROLS:
            raise ValueError(f"unknown or duplicate eligible executor: {uid}")
        seen.add(uid)
        yield card, _identities()[uid]


def _stage_task(card, task):
    if task is None:
        return None
    if isinstance(task, str):
        # Prepared C menus already contain the episode's target for bound-capable tools.
        target = card["effective_default_parameters"].get("relative_gap", .0001)
        task = TaskContract(kind=task, relative_gap=target)
    elif not isinstance(task, TaskContract):
        task = TaskContract.model_validate(task)
    return autonomous_stage_task(card["recipe_id"], task)


def component_catalog(menu: Sequence[dict], *, family=None, task=None) -> list[dict]:
    """Return a JSON-serializable catalog with shortcut IDs and typed controls."""
    catalog = []
    for card, identity in _entries(menu):
        uid = card["recipe_id"]
        stage_task = _stage_task(card, task)
        kind = stage_task.kind if stage_task else None
        defaults = card["effective_default_parameters"]
        properties = {}
        for key in sorted(_controls(uid, family, kind)):
            field = deepcopy(_schema_properties(uid)[key])
            field.pop("title", None)
            field["default"] = defaults[key]
            if key == "relative_gap" and kind == "C":
                field["default"] = stage_task.relative_gap
            properties[key] = field
        support = card.get("task_capability") or capability(uid)
        capabilities = {
            "can_deliver_original_witness": support["F"],
            "can_report_original_global_bound": support["C"],
        }
        interfaces = card.get("session_interfaces", {})
        for channel in ("live_verified_solution_export", "initial_incumbent_mode", "legal_global_bound_route"):
            if channel in interfaces:
                capabilities[channel] = deepcopy(interfaces[channel])
        catalog.append({
            **identity, "method_id": method_recipe_id(uid), "stage_task": kind,
            "capabilities": capabilities,
            "configuration_schema": {"type": "object", "additionalProperties": False,
                                     "properties": properties},
        })
    return catalog


def resolve_choice(choice: dict, menu: Sequence[dict], *, family=None, task=None) -> tuple[str, dict]:
    """Bind a model choice to one eligible executor and validated effective parameters."""
    selected = ComponentChoice.model_validate(choice)
    matches = []
    for card, identity in _entries(menu):
        if selected.method_id is not None:
            match = selected.method_id == method_recipe_id(card["recipe_id"])
        else:
            match = (selected.formulation == identity["formulation"] and selected.solver == identity["solver"]
                     and selected.procedure in (None, identity["procedure"]))
        if match:
            matches.append(card)
    if not matches:
        raise ValueError("no eligible executor implements this selection")
    if len(matches) != 1:
        raise ValueError("ambiguous component selection: specify the procedure")
    card = matches[0]
    uid = card["recipe_id"]
    stage_task = _stage_task(card, task)
    kind = stage_task.kind if stage_task else None
    unexpected = set(selected.configuration) - _controls(uid, family, kind)
    if unexpected:
        raise ValueError("unsupported configuration: " + ", ".join(sorted(unexpected)))
    defaults = card["effective_default_parameters"]
    values = dict(defaults)
    if kind == "C" and "relative_gap" in values:
        values["relative_gap"] = stage_task.relative_gap
    values.update(selected.configuration)
    values = resolve_parameters(uid, values)
    for key, value in values.items():
        if value is None:  # A nullable worker setting means use the instance-resolved default.
            values[key] = defaults[key]
    for first, second in (("initial_fraction", "search_fraction"), ("outer_fraction", "search_fraction")):
        if first in values and second in values and values[first] >= values[second]:
            raise ValueError(f"{first} must be smaller than {second}")
    return uid, values
