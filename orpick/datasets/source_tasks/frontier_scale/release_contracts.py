"""Reviewed, source-bound mathematical contracts for FrontierOR releases.

The Potthoff capability is a handwritten translation of one pinned release
contract.  It never imports, evaluates or executes the downloaded program.
The original checker still runs through the bounded AST interpreter; only its
four imported mathematical helpers (and the same release's finite completion
builder) are supplied by this module.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import hashlib
import json
import re

from .ast_runtime import ASTUnsupportedError, SafeCallable, SafeObject


POTTHOFF_RELEASE_CONTRACT_SHA256 = "40f74941a0a10eddf77cf281e810fe7b93fe0585c8953c67360d501a4917f40c"
RELEASED_VARIANT = "relief_point_completion_v1"
MAX_CONTRACT_ITEMS = 2_000_000


class SourceReleaseContractError(ValueError):
    """The supplied source bytes do not match the reviewed release contract."""


class SourceReleaseResourceError(SourceReleaseContractError):
    """Explicit preparation capability cap, not a mathematical rejection."""

    __frontier_fatal__ = True


def _bound_items(values, label):
    if len(values) > MAX_CONTRACT_ITEMS:
        raise SourceReleaseResourceError(f"{label} exceeds explicit release capability item limit")


def _parse_time(value):
    hours, minutes = value.split(":")
    return int(hours) * 60 + int(minutes)


class _PotthoffReleasedInstance:
    """Only explicitly listed JSON fields/methods cross the AST boundary."""

    def __init__(self, data):
        if not isinstance(data, dict):
            raise ValueError("released instance must be a JSON object")
        # A fresh JSON tree prevents either the source or a caller from changing
        # the state used later by the trusted mathematical helper functions.
        data = json.loads(json.dumps(data, allow_nan=False))
        if data.get("released_problem_variant") != RELEASED_VARIANT:
            raise ValueError("instance must declare released_problem_variant=" + RELEASED_VARIANT)
        _bound_items(data["tasks"], "tasks")
        _bound_items(data.get("active_duties", []) + data.get("reserve_duties", []), "duties")
        _bound_items(data["network"].get("taxi_connections", []), "taxi connections")
        self._data = data
        self._params = data["parameters"]
        self._rescheduling_time = data["disruption"]["rescheduling_time_minutes"]
        disruption_canceled = set(data["disruption"].get("canceled_tasks", []))
        self._tasks = {
            task["task_id"]: task for task in data["tasks"]
            if task["departure_time_minutes"] >= self._rescheduling_time
            and task["task_id"] not in disruption_canceled
        }
        self._duties = {duty["duty_id"]: duty
                        for duty in data.get("active_duties", []) + data.get("reserve_duties", [])}
        self._stations = {station["id"] for station in data["network"]["stations"]}
        self._taxis = {}
        for connection in data["network"].get("taxi_connections", []):
            pair = connection["from_station"], connection["to_station"]
            self._taxis[pair] = connection["travel_time_minutes"]
            if connection.get("bidirectional", False):
                self._taxis[pair[1], pair[0]] = connection["travel_time_minutes"]
        self._tasks_by_departure = defaultdict(list)
        for task in self._tasks.values():
            self._tasks_by_departure[task["departure_station"]].append(task)

    def __safe_getattr__(self, name):
        fields = {"data": self._data, "params": self._params,
                  "rescheduling_time": self._rescheduling_time, "tasks": self._tasks,
                  "duties": self._duties, "stations": self._stations,
                  "taxis": self._taxis, "tasks_by_departure": dict(self._tasks_by_departure)}
        if name in fields:
            return copy.deepcopy(fields[name])
        if name == "duty_state":
            return SafeCallable(self._duty_state, name="PotthoffReleasedInstance.duty_state")
        if name == "can_drive":
            return SafeCallable(self._can_drive, name="PotthoffReleasedInstance.can_drive")
        raise ASTUnsupportedError("released instance attribute unavailable: " + str(name))

    def __safe_setattr__(self, name, value):
        raise ASTUnsupportedError("released instance fields are not writable")

    def _duty_state(self, duty):
        if duty["duty_type"] == "reserve":
            return (duty.get("standby_station", duty["crew_base"]),
                    max(self._rescheduling_time, duty["start_time_minutes"]))
        station, available = duty["crew_base"], duty["start_time_minutes"]
        for task in duty.get("task_details", []):
            departure = _parse_time(task["departure_time"])
            if departure >= self._rescheduling_time:
                break
            station = task["arrival_station"]
            available = max(available, _parse_time(task["arrival_time"]))
        return station, available

    @staticmethod
    def _can_drive(duty, task):
        route = set(duty.get("route_knowledge", []))
        licenses = set(duty.get("rolling_stock_licenses", []))
        stock = task.get("rolling_stock_type", "")
        return (task["departure_station"] in route and task["arrival_station"] in route
                and (not stock or stock in licenses))


def _instance(value):
    if not isinstance(value, _PotthoffReleasedInstance):
        raise ValueError("expected the source-bound Potthoff released instance")
    return value


def _validate_completion(inst, duty, covered_tasks, declared_taxi, declared_release):
    inst = _instance(inst)
    if not isinstance(covered_tasks, list) or any(not isinstance(task_id, str) for task_id in covered_tasks):
        return None, "covered_tasks must be a list of task identifiers"
    _bound_items(covered_tasks, "covered tasks")
    if len(covered_tasks) != len(set(covered_tasks)):
        return None, "covered_tasks contains duplicate task identifiers"
    if not isinstance(declared_taxi, bool) or not isinstance(declared_release, bool):
        return None, "uses_taxi and release_at_relief_point must be booleans"
    station, clock = inst._duty_state(duty)
    max_end = duty["end_time_minutes"] + inst._params["max_overtime_minutes"]
    min_connection = inst._params["min_connection_time_minutes"]
    taxi_used = False
    for position, task_id in enumerate(covered_tasks):
        task = inst._tasks.get(task_id)
        if task is None:
            return None, f"task {task_id} is not in the reschedulable set N"
        if not inst._can_drive(duty, task):
            return None, f"duty is not licensed to operate task {task_id}"
        required_gap = 0 if position == 0 else min_connection
        if task["departure_station"] == station:
            if task["departure_time_minutes"] < clock + required_gap:
                return None, f"task {task_id} starts before the duty can reach it"
        else:
            travel = inst._taxis.get((station, task["departure_station"]))
            if travel is None or clock + travel > task["departure_time_minutes"]:
                return None, f"no timely connection to task {task_id}"
            taxi_used = True
        if task["arrival_time_minutes"] > max_end:
            return None, f"task {task_id} ends after the duty horizon"
        station, clock = task["arrival_station"], task["arrival_time_minutes"]
    base = duty["crew_base"]
    release_used = False
    if station != base:
        travel = inst._taxis.get((station, base))
        if travel is not None and clock + travel <= max_end:
            taxi_used, clock, station = True, clock + travel, base
        elif declared_release and station in inst._stations:
            release_used = True
        else:
            return None, "completion cannot return to base inside the duty horizon"
    if taxi_used != declared_taxi:
        return None, f"uses_taxi must be {taxi_used} for the submitted route"
    if release_used != declared_release:
        return None, "release_at_relief_point must be " + str(release_used) + " for the submitted route"
    return {"uses_taxi": taxi_used, "release_at_relief_point": release_used,
            "return_station": station, "return_time_minutes": clock}, None


def _completion_cost(inst, duty, covered_tasks, uses_taxi, release_at_relief_point):
    inst = _instance(inst)
    original = [task for task in duty.get("tasks", []) if task in inst._tasks]
    if covered_tasks == original and not uses_taxi and not release_at_relief_point:
        return 0
    if not covered_tasks and not original and not uses_taxi and not release_at_relief_point:
        return 0
    cost = int(inst._params["cost_duty_changed"])
    original_set = set(original)
    cost += int(inst._params["cost_task_reassigned"]) * sum(task not in original_set for task in covered_tasks)
    original_pairs = set(zip(original, original[1:]))
    cost += int(inst._params["cost_new_transfer"]) * sum(
        pair not in original_pairs for pair in zip(covered_tasks, covered_tasks[1:]))
    if uses_taxi:
        cost += int(inst._params["cost_taxi"])
    return cost


def _make_completion(inst, duty, covered_tasks):
    for uses_taxi in (False, True):
        for released in (False, True):
            derived, error = _validate_completion(inst, duty, list(covered_tasks), uses_taxi, released)
            if error is None:
                return {"covered_tasks": list(covered_tasks), "uses_taxi": derived["uses_taxi"],
                        "release_at_relief_point": derived["release_at_relief_point"],
                        "return_station": derived["return_station"], "return_time_minutes": derived["return_time_minutes"],
                        "cost": _completion_cost(inst, duty, list(covered_tasks), derived["uses_taxi"],
                                                 derived["release_at_relief_point"])}
    return None


def _completion_options(inst, duty):
    inst = _instance(inst)
    routes = [[]]
    original = [task for task in duty.get("tasks", []) if task in inst._tasks]
    if original:
        routes.append(original)
    routes.extend([[task_id] for task_id in sorted(inst._tasks)])
    options, seen = [], set()
    for route in routes:
        completion = _make_completion(inst, duty, route)
        if completion is None:
            continue
        key = (tuple(completion["covered_tasks"]), completion["uses_taxi"], completion["release_at_relief_point"])
        if key in seen:
            continue
        seen.add(key)
        options.append(completion)
    if not options:
        raise ValueError(f"no released completion exists for duty {duty['duty_id']}")
    return options


def make_potthoff_capability(source_bytes, expected_source_sha256):
    """Bind a local handwritten capability to the exact reviewed source bytes."""
    if not isinstance(source_bytes, bytes):
        raise SourceReleaseContractError("source contract must be supplied as original bytes")
    if not isinstance(expected_source_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_source_sha256) is None:
        raise SourceReleaseContractError("an external pinned source SHA-256 is required")
    digest = hashlib.sha256(source_bytes).hexdigest()
    if digest != expected_source_sha256:
        raise SourceReleaseContractError("release contract source SHA-256 mismatch")
    if digest != POTTHOFF_RELEASE_CONTRACT_SHA256:
        raise SourceReleaseContractError("release contract version is not the reviewed Potthoff translation")
    return SafeObject({
        "RELEASED_VARIANT": RELEASED_VARIANT,
        "ReleasedInstance": SafeCallable(_PotthoffReleasedInstance, name="PotthoffReleasedInstance",
                                          python_type=_PotthoffReleasedInstance),
        "parse_time": SafeCallable(_parse_time, name="Potthoff.parse_time"),
        "completion_cost": SafeCallable(_completion_cost, name="Potthoff.completion_cost"),
        "validate_completion": SafeCallable(_validate_completion, name="Potthoff.validate_completion"),
        "make_completion": SafeCallable(_make_completion, name="Potthoff.make_completion"),
        "completion_options": SafeCallable(_completion_options, name="Potthoff.completion_options"),
    })
