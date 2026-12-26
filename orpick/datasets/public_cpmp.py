"""Native CPMP inputs, replay checking and budgeted state-space toolchains.

The recovered CPMP-2015 training data use bottom-to-top stacks. BF priorities
are shifted by one, and CV capacity is ``containers // stacks + 2`` following
the pinned author's Instance.cpp. No containers are retrieved in pre-marshalling:
one move transfers one top container to another stack, and every final stack must
have non-increasing priority from bottom to top. Equal priorities are allowed.

These Python search chains are new engineering baselines, not reproductions of
the historical CPMP portfolio. Use ``solve_cpmp`` through the public runtime:
the legacy procedure runner cannot express an unfinished search correctly.
"""
from __future__ import annotations

import hashlib
import heapq
import itertools
import math
import random
import re
import time
from typing import Any

from ..core.types import ErrorType, ExitStatus, Instance, Sense, TraceEvent
from ..families.base import EvalResult, FAMILIES, ProblemFamily
from ..formulations.base import FORMULATIONS, Formulation
from ..recipes.recipe import Recipe


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_cpmp(text: str, *, source_format: str = "auto", instance_id: str = "",
               provenance: dict | None = None,
               input_semantics: dict | None = None) -> Instance:
    """Read a BF bay or CV file, rejecting incomplete or ambiguous payloads.

    ``input_semantics`` can bind the reader to the versioned catalog's source
    interpretation. It is checked, never used to override file-derived values.
    """
    text = text.lstrip("\ufeff")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty CPMP input")
    detected = "cpmp_bf" if lines[0].startswith("Label") else "cpmp_cv"
    aliases = {"bf": "cpmp_bf", "cv": "cpmp_cv"}
    source_format = aliases.get(source_format, source_format)
    if source_format != "auto" and source_format != detected:
        raise ValueError("CPMP format does not match its catalog representation")
    if detected == "cpmp_bf":
        if not re.fullmatch(r"Label\s*:.*", lines[0]):
            raise ValueError("malformed BF label")
        if len(lines) < 4:
            raise ValueError("incomplete BF header")
        values = []
        for line, name in zip(lines[1:4], ("Width", "Height", "Containers")):
            match = re.fullmatch(name + r"\s*:\s*(\d+)", line)
            if not match:
                raise ValueError(f"malformed BF {name} header")
            values.append(int(match.group(1)))
        width, capacity, count = values
        stacks = []
        for index, line in enumerate(lines[4:], 1):
            match = re.fullmatch(r"Stack\s+(\d+)\s*:\s*(.*)", line)
            if not match or int(match.group(1)) != index:
                raise ValueError("BF stack indices must be consecutive from one")
            try:
                stack = [int(word) for word in match.group(2).split()]
            except ValueError as error:
                raise ValueError("BF priorities must be integers") from error
            if any(priority < 0 for priority in stack):
                raise ValueError("BF priorities must be nonnegative before normalization")
            stacks.append([priority + 1 for priority in stack])
        offset = 1
    else:
        try:
            rows = [[int(word) for word in line.split()] for line in lines]
        except ValueError as error:
            raise ValueError("CV input must contain integers only") from error
        if len(rows[0]) != 2:
            raise ValueError("CV header requires stacks and container count")
        width, count = rows[0]
        if width <= 0:
            raise ValueError("CV stack count must be positive")
        capacity = count // width + 2
        stacks = []
        for row in rows[1:]:
            if row[0] < 0 or len(row) != row[0] + 1:
                raise ValueError("CV declared stack height does not match its payload")
            if any(priority <= 0 for priority in row[1:]):
                raise ValueError("CV priorities must be positive")
            stacks.append(row[1:])
        offset = 0
    if width <= 0 or capacity <= 0 or count < 0:
        raise ValueError("invalid CPMP dimensions")
    if len(stacks) != width or sum(map(len, stacks)) != count:
        raise ValueError("CPMP stack or container count differs from its header")
    if any(len(stack) > capacity for stack in stacks):
        raise ValueError("CPMP stack exceeds the historical capacity")
    semantics = {
        "stacks": width, "tiers": capacity, "containers": count,
        "stack_order": "bottom_to_top", "historical_priority_offset": offset,
    }
    if input_semantics is not None:
        for key, expected in semantics.items():
            if key in input_semantics and input_semantics[key] != expected:
                raise ValueError(f"CPMP catalog semantics mismatch: {key}")
    raw_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    identity = instance_id or raw_hash
    return Instance(
        family="public_cpmp", template="public_cpmp", size=count,
        seed=int(hashlib.sha256(identity.encode()).hexdigest()[:15], 16),
        sense=Sense.MIN,
        data={"stacks": stacks, "capacity": capacity, "n_stacks": width,
              "n_containers": count},
        gold={"objective": "number_of_top_container_moves",
              "constraints": ["top_container_only", "distinct_source_destination",
                              "stack_capacity", "nonincreasing_bottom_to_top"]},
        meta={**(provenance or {}), "source_instance_id": identity,
              "source_format": detected, "input_semantics": semantics,
              "layer": "L1", "new_toolchains_not_historical_reproduction": True},
    )


def _validate_instance(inst: Instance) -> tuple[tuple[tuple[int, ...], ...], int]:
    if inst.family != "public_cpmp" or inst.template != "public_cpmp":
        raise ValueError("CPMP toolchain requires a public_cpmp instance")
    stacks = inst.data.get("stacks")
    capacity = inst.data.get("capacity")
    if not _integer(capacity) or capacity <= 0:
        raise ValueError("CPMP capacity must be a positive integer")
    if not isinstance(stacks, (list, tuple)) or not stacks:
        raise ValueError("CPMP requires at least one stack")
    if any(not isinstance(stack, (list, tuple)) for stack in stacks):
        raise ValueError("CPMP stacks must be sequences")
    if any(len(stack) > capacity for stack in stacks):
        raise ValueError("CPMP initial stack exceeds capacity")
    if any(not _integer(value) or value <= 0 for stack in stacks for value in stack):
        raise ValueError("CPMP normalized priorities must be positive integers")
    if inst.data.get("n_stacks", len(stacks)) != len(stacks):
        raise ValueError("CPMP stack count mismatch")
    if inst.data.get("n_containers", sum(map(len, stacks))) != sum(map(len, stacks)):
        raise ValueError("CPMP container count mismatch")
    return tuple(tuple(stack) for stack in stacks), capacity


class CPMPFamily(ProblemFamily):
    name = "public_cpmp"
    domain = "container_premarshalling"
    default_sense = Sense.MIN

    def generate(self, size: int, seed: int, **params: Any) -> Instance:
        raise NotImplementedError("public CPMP instances must be loaded from pinned inputs")

    def canonical_keys(self) -> list[str]:
        return ["moves"]

    def evaluate(self, inst: Instance, assignment: dict[str, Any]) -> EvalResult:
        """Replay a certificate in physical stack space; do not trust final-state claims."""
        try:
            initial, capacity = _validate_instance(inst)
        except (ValueError, TypeError) as error:
            return EvalResult(False, None, [f"invalid_instance: {error}"])
        if not isinstance(assignment, dict):
            return EvalResult(False, None, ["assignment must be a dictionary"])
        moves = assignment.get("moves")
        if not isinstance(moves, (list, tuple)):
            return EvalResult(False, None, ["moves must be an explicit sequence"])
        stacks = [list(stack) for stack in initial]
        for step, move in enumerate(moves):
            if (not isinstance(move, (list, tuple)) or len(move) != 2
                    or any(not _integer(index) for index in move)):
                return EvalResult(False, None, [f"move {step}: expected two integer stack IDs"])
            source, destination = move
            if not (0 <= source < len(stacks) and 0 <= destination < len(stacks)):
                return EvalResult(False, None, [f"move {step}: stack index out of range"])
            if source == destination:
                return EvalResult(False, None, [f"move {step}: source equals destination"])
            if not stacks[source]:
                return EvalResult(False, None, [f"move {step}: source stack is empty"])
            if len(stacks[destination]) >= capacity:
                return EvalResult(False, None, [f"move {step}: destination stack is full"])
            stacks[destination].append(stacks[source].pop())
        violations = []
        for index, stack in enumerate(stacks):
            if any(stack[tier] < stack[tier + 1] for tier in range(len(stack) - 1)):
                violations.append(f"stack {index}: final priority order is not nonincreasing")
        return EvalResult(not violations, float(len(moves)) if not violations else None, violations)


def _ordered_prefix(stack):
    return next((i for i in range(1, len(stack)) if stack[i] > stack[i - 1]), len(stack))


def _misplaced(state: tuple[tuple[int, ...], ...]) -> int:
    """Admissible move lower bound: all containers above the first inversion must move."""
    count = 0
    for stack in state:
        for index in range(1, len(stack)):
            if stack[index] > stack[index - 1]:
                count += len(stack) - index
                break
    return count


def search_cpmp(inst: Instance, time_limit: float, *, strategy: str = "astar",
                max_states: int = 100_000, on_incumbent=None) -> dict[str, Any]:
    """Unrestricted legal-move search with a wall deadline and explicit state cap.

    A* returns optimal only on popping a goal from its complete frontier. No beam,
    depth or horizon pruning is used. A state cap yields FEASIBLE if a candidate
    was already found, otherwise UNKNOWN; neither result asserts optimality.
    Greedy best-first returns feasible on the first goal, with no optimality claim.
    """
    start = time.perf_counter()
    if not math.isfinite(time_limit) or time_limit < 0:
        raise ValueError("CPMP time limit must be finite and nonnegative")
    if strategy not in ("astar", "greedy"):
        raise ValueError("unknown CPMP search strategy")
    if not _integer(max_states) or max_states < 1:
        raise ValueError("max_states must be a positive integer")
    deadline = start + time_limit
    state, capacity = _validate_instance(inst)
    initial_lb = _misplaced(state)
    discovered, expanded = 1, 0

    def result(status: str, reason: str, moves: list | None = None) -> dict:
        answer = {"_procedure_status": status,
                  "_procedure_search": {"strategy": strategy, "reason": reason,
                      "discovered_states": discovered, "expanded_states": expanded,
                      "max_states": max_states, "initial_lower_bound": initial_lb,
                      "proof_kind": "complete_astar_frontier" if status == "optimal"
                                    else "state_space_exhaustion" if status == "infeasible"
                                    else None}}
        if moves is not None:
            answer["moves"] = moves
        return answer

    if time.perf_counter() >= deadline:
        return result("timeout", "wall_deadline")
    serial = itertools.count()
    frontier = [(initial_lb, initial_lb, next(serial), 0, state)]
    best = {state: 0}
    # Nodes use immutable parent IDs. A shorter rediscovery cannot invalidate a
    # descendant's certificate by overwriting a predecessor in a state map.
    nodes = [(state, None, None)]
    node_for_entry = {0: 0}
    incumbent = None

    def path(node_id):
        moves = []
        while nodes[node_id][1] is not None:
            _, parent, move = nodes[node_id]
            moves.append(list(move))
            node_id = parent
        moves.reverse()
        return moves

    def unfinished(status, reason):
        if incumbent is not None:
            return result("feasible", reason, path(incumbent[0]))
        return result(status, reason)

    while frontier:
        if time.perf_counter() >= deadline:
            return unfinished("timeout", "wall_deadline")
        _, heuristic, entry_id, cost, current = heapq.heappop(frontier)
        node_id = node_for_entry.pop(entry_id)
        if best.get(current) != cost:
            continue
        if heuristic == 0:
            if on_incumbent is not None and node_id == 0:
                on_incumbent([])
            return result("optimal" if strategy == "astar" else "feasible", "goal", path(node_id))
        expanded += 1
        for source, stack in enumerate(current):
            if not stack:
                continue
            for destination, target in enumerate(current):
                if time.perf_counter() >= deadline:
                    return unfinished("timeout", "wall_deadline")
                if source == destination or len(target) >= capacity:
                    continue
                successor = list(current)
                successor[source] = stack[:-1]
                successor[destination] = target + (stack[-1],)
                successor = tuple(successor)
                new_cost = cost + 1
                if new_cost >= best.get(successor, math.inf):
                    continue
                if discovered >= max_states:
                    return unfinished("unknown", "state_limit")
                best[successor] = new_cost
                lower_bound = _misplaced(successor)
                priority = new_cost + lower_bound if strategy == "astar" else lower_bound
                new_entry = next(serial)
                nodes.append((successor, node_id, (source, destination)))
                node_for_entry[new_entry] = len(nodes) - 1
                heapq.heappush(frontier, (priority, lower_bound, new_entry, new_cost, successor))
                discovered += 1
                if lower_bound == 0 and (incumbent is None or new_cost < incumbent[1]):
                    incumbent = (len(nodes) - 1, new_cost)
                    if on_incumbent is not None:
                        on_incumbent(path(incumbent[0]))
    return result("infeasible", "complete_state_space_exhausted")


def beam_cpmp(inst, time_limit, *, seed=0):
    """Bounded restarts for a legal incumbent after the greedy state cap."""
    initial, capacity = _validate_instance(inst)
    if not _misplaced(initial):
        return []
    end = time.perf_counter() + time_limit
    rng = random.Random(seed)
    while time.perf_counter() < end:
        frontier = [(initial, ())]
        seen = {tuple(sorted(initial))}
        for _ in range(250):
            successors = {}
            for state, path in frontier:
                if time.perf_counter() >= end:
                    return None
                misplaced = [len(stack)-_ordered_prefix(stack) for stack in state]
                total = sum(misplaced)
                dirty = sum(bool(count) for count in misplaced)
                sources = set()
                for i, stack in enumerate(state):
                    if not stack or stack in sources:
                        continue
                    sources.add(stack)
                    targets = set()
                    removed_bad = bool(misplaced[i])
                    clean_source = misplaced[i] == 1
                    for j, target in enumerate(state):
                        if i == j or len(target) == capacity or target in targets:
                            continue
                        targets.add(target)
                        added_bad = bool(misplaced[j] or target and target[-1] < stack[-1])
                        remaining = total - removed_bad + added_bad
                        if not remaining:
                            return path + ((i, j),)
                        after = list(state)
                        after[i], after[j] = stack[:-1], target + (stack[-1],)
                        # Interchanging stacks leaves the problem unchanged.
                        # Preserve physical indices in the retained path.
                        key = tuple(sorted(after))
                        if key in seen or key in successors:
                            continue
                        new_dirty = dirty - clean_source + (added_bad and not misplaced[j])
                        successors[key] = ((remaining, new_dirty, rng.random()), tuple(after), path, (i, j))
            if not successors:
                break
            retained = heapq.nsmallest(30, successors, key=lambda key: successors[key][0])
            seen.update(retained)
            frontier = [(state, path + (move,)) for _, state, path, move in
                        (successors[key] for key in retained)]
    return None


class CPMPAStar(Formulation):
    name = "public_cpmp_astar"
    template = "public_cpmp"
    paradigm = "heuristic"
    exact = False  # Per-run search status, not this static flag, carries proof.

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0) -> dict:
        return search_cpmp(inst, time_limit, strategy="astar")


class CPMPGreedyBestFirst(Formulation):
    name = "public_cpmp_greedy"
    template = "public_cpmp"
    paradigm = "heuristic"
    exact = False

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0) -> dict:
        return search_cpmp(inst, time_limit, strategy="greedy")


def register_all() -> None:
    if "public_cpmp" not in FAMILIES.names():
        CPMPFamily().register()
    for formulation in (CPMPAStar(), CPMPGreedyBestFirst()):
        if formulation.name not in FORMULATIONS.names():
            formulation.register()


def recipes_for(inst: Instance | None = None) -> list[Recipe]:
    register_all()
    if inst is not None:
        _validate_instance(inst)
    return [Recipe("public-cpmp-astar", "public_cpmp_astar", "NONE",
                   config={"max_states": 100_000}),
            Recipe("public-cpmp-greedy", "public_cpmp_greedy", "NONE",
                   config={"max_states": 100_000})]


def applicability(recipe: Recipe, inst: Instance) -> dict[str, Any]:
    try:
        _validate_instance(inst)
    except (ValueError, TypeError) as error:
        return {"applicable": False, "reason": str(error)}
    if recipe.formulation not in ("public_cpmp_astar", "public_cpmp_greedy"):
        return {"applicable": False, "reason": "unsupported CPMP formulation"}
    states = recipe.config.get("max_states", 100_000)
    if not _integer(states) or not 1 <= states <= 1_000_000:
        return {"applicable": False, "reason": "max_states must be between 1 and 1000000"}
    return {"applicable": True, "reason": None, "max_states": states,
            "runtime_entrypoint": "orpick.datasets.public_cpmp.solve_cpmp",
            "state_limit_status": "feasible_if_incumbent_else_unknown",
            "budget_is_soft_wall_clock": True}


def solve_cpmp(recipe: Recipe, inst: Instance, time_limit: float, seed: int = 0):
    """Public runtime entry: preserve timeout/resource/proof status in Observation."""
    from ..runners import events as E
    from ..runners.execute import _budget_record, _finish

    register_all()
    start = time.perf_counter()
    if not math.isfinite(time_limit) or time_limit < 0:
        raise ValueError("CPMP time limit must be finite and nonnegative")
    applicable = applicability(recipe, inst)
    if not applicable["applicable"]:
        raise ValueError(applicable["reason"])
    events = [TraceEvent(E.RUN_STARTED, 0.0, {"recipe": recipe.name, "solver": "procedure"})]
    setup = time.perf_counter() - start
    remaining = max(0.0, time_limit - setup)
    backend = time.perf_counter()
    strategy = "astar" if recipe.formulation == "public_cpmp_astar" else "greedy"
    answer = search_cpmp(inst, remaining, strategy=strategy,
                         max_states=applicable["max_states"])
    elapsed = time.perf_counter() - start
    backend_elapsed = time.perf_counter() - backend
    status = ExitStatus(answer["_procedure_status"])
    assignment = {"moves": answer["moves"]} if "moves" in answer else None
    objective = float(len(answer["moves"])) if assignment is not None else None
    bound = objective if status is ExitStatus.OPTIMAL else None
    if objective is not None:
        events.append(TraceEvent(E.INCUMBENT_FOUND, elapsed, {"objective": objective}))
    events.append(TraceEvent(E.RUN_TERMINATED, elapsed, {"status": status.value}))
    observation = _finish(inst, assignment, status, objective, bound, elapsed, events,
                          err=ErrorType.TIMEOUT if status is ExitStatus.TIMEOUT else ErrorType.NONE)
    observation.raw["execution_budget"] = _budget_record(
        time_limit, setup, remaining, backend_elapsed, skipped=remaining <= 0)
    observation.raw["cpmp_search"] = answer["_procedure_search"]
    # Replay independently proves feasibility and objective only; A*'s optimality
    # is solver-reported and is not promoted to independently verified proof.
    observation.certificate["independent_proof_verified"] = False
    return observation
