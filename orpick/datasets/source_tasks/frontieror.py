"""Source-bound FrontierOR knapsack and generalized-assignment preparation.

No upstream program is imported.  The pinned source inputs alone define the
models, and verification recomputes feasibility and profit in source space.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path

from ...families.base import EvalResult
from .common import (LinearModel, PreparedTask, SourceTaskError,
                     SourceResourceError, UnsupportedSourceTask,
                     MAX_INPUT_FILE_BYTES, MAX_MODEL_VARIABLES)
from .comparison_numeric import integer_tolerance, objective_tolerance

SOURCE_REVISION = "609a71b64f33942ba2392a4835f05d56503961c2"
BINARY_TOLERANCE = 1e-6
MAX_EXACT_INTEGER = 2**53 - 1
SOURCE_FILE_HASHES = {
    "martello1999": {
        "instance/large_instance_1.json": "e09cc29b5c2514960d9746f8e6d7afb4d1949a0fba08b10c7f00507bf60c3c87",
        "instance/large_instance_2.json": "981732aed63a47c23ebba870b384c19774dc5a3d1875a29d1e7ecdff0f12666e",
        "instance/large_instance_3.json": "6ef33692340bf5cee1738fa430f31eb245406ee186a0d74ba5aa93072b01841c",
        "instance/large_instance_4.json": "7420944679be146bb68b2f97915b0f0820e3ae7e13eca523d1475a696f930eee",
        "instance/large_instance_5.json": "f175dc52790c08c3f85787d477aba3808666a73ab7456152a898d4a96caf92de",
        "instance/tiny_instance.json": "54b2a681e007323fea0074de6018a48a7262e97289e4cafedd1f51194900e148",
        "instance_schema.json": "19958045d8a2308e3c15de374687428142a99931ce8f89839383f6232f3e6e2b",
        "problem_description.txt": "914307e7210702d2b6c76990f10a7478d9571963a7e0f704f1af2ddcd4fbbbd6",
        "solution_schema.json": "53816a8236728eee36005d0cf01620c4aa12edf18cc7c5eced1e0c85a7e3da8d",
    },
    "savelsbergh1997": {
        "instance/large_instance_1.json": "a2366ca8e07fe30320b4757e2b78578ecc844bba3129bff32b87eb90036c8ee6",
        "instance/large_instance_2.json": "daddb11eefd68a9d9fc5794205f1810b0bfab722a594ec8b84dcfd3f0839d4b4",
        "instance/large_instance_3.json": "4af7ff602ad8199c0299c4355f6826720fa99e56ee6ac4599d3970dba6e5bb8a",
        "instance/large_instance_4.json": "86a0a1220c1e940014c88c420d5f42f2c9a91963e1ec1e0d43087de2c9d31335",
        "instance/large_instance_5.json": "6604e7625914aa5199c0adebc3a2c4c319603b9d163a97b4f4a604f8560f3c22",
        "instance/tiny_instance.json": "f56fe42e19fa696eecbff7038a13fb4b6ed8bce5534d0f012fa2d01afb2ac229",
        "instance_schema.json": "8336bef28e22ab1277f465ed1b1de06565e67fd836be449ccbddd5c7613a6da2",
        "problem_description.txt": "a883deb1ef11b176b57e8121e9e0dfc48b4800c584c5a97e903507b9efc34e19",
        "solution_schema.json": "234f694e9a8f9a8a8fa20e1a964e654798ebd6b847623f309e54a9ecee9d2d8a",
    },
}
_ORIGINS = {
    "martello1999": ("10.1287/mnsc.45.3.414", ["knapsack"]),
    "savelsbergh1997": ("10.1287/opre.45.6.831", ["generalized_assignment"]),
}


def _integer(value, label, minimum=0):
    if (isinstance(value, bool) or not isinstance(value, int)
            or value < minimum or value > MAX_EXACT_INTEGER):
        raise SourceTaskError(f"{label} must be an exact integer in [{minimum}, {MAX_EXACT_INTEGER}]")
    return value


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except (ValueError, OverflowError):
        return False


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SourceTaskError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_asset(root, task_id, relative_path):
    path = (root / "tasks" / task_id / relative_path).resolve()
    if root not in path.parents:
        raise SourceTaskError("source asset escapes source root")
    try:
        size = path.stat().st_size
        if size > MAX_INPUT_FILE_BYTES:
            raise SourceResourceError(
                f"{task_id}/{relative_path}: {size} source bytes exceed "
                f"the {MAX_INPUT_FILE_BYTES}-byte preparation limit; input is retained, not truncated")
        payload = path.read_bytes()
    except OSError as exc:
        raise SourceTaskError(f"cannot read source asset {relative_path}: {exc}") from exc
    if len(payload) > MAX_INPUT_FILE_BYTES:
        raise SourceResourceError(f"source asset exceeds {MAX_INPUT_FILE_BYTES} bytes")
    expected = SOURCE_FILE_HASHES[task_id][relative_path]
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected:
        raise SourceTaskError(f"source SHA256 mismatch: {task_id}/{relative_path}")
    return payload, digest


def _knapsack(data):
    n = _integer(data.get("n"), "n", 1)
    if n > MAX_MODEL_VARIABLES:
        raise SourceResourceError(f"{n} knapsack variables exceed {MAX_MODEL_VARIABLES}")
    capacity = _integer(data.get("capacity"), "capacity", 1)
    items = data.get("items")
    if not isinstance(items, list) or len(items) != n:
        raise SourceTaskError("items must contain exactly n records")
    clean, ids = [], set()
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise SourceTaskError(f"items[{index}] must be an object")
        item_id = item.get("id")
        if isinstance(item_id, bool) or not isinstance(item_id, int):
            raise SourceTaskError("item IDs must be integers")
        if item_id in ids:
            raise SourceTaskError("item IDs must be unique")
        ids.add(item_id)
        profit = _integer(item.get("profit"), "profit", 1)
        weight = _integer(item.get("weight"), "weight", 1)
        if weight > capacity:
            raise SourceTaskError("each item weight must not exceed capacity")
        clean.append({"id": item_id, "profit": profit, "weight": weight})
    total_weight = sum(item["weight"] for item in clean)
    if total_weight <= capacity:
        raise SourceTaskError("source task requires total item weight greater than capacity")
    if max(total_weight, sum(item["profit"] for item in clean)) > MAX_EXACT_INTEGER:
        raise SourceTaskError("aggregate knapsack values exceed exact numeric range")
    model = LinearModel(sense="max")
    objective, weights, mapping = {}, {}, {}
    for index, item in enumerate(clean):
        name = model.add_variable(f"x_{index}", kind="binary", lb=0, ub=1)
        objective[name], weights[name] = item["profit"], item["weight"]
        mapping[name] = item["id"]
    model.add_constraint("capacity", weights, "<=", capacity)
    model.set_objective(objective, sense="max")
    return {"n": n, "capacity": capacity, "items": clean}, model, mapping


def _gap(data):
    m = _integer(data.get("num_agents"), "num_agents", 1)
    n = _integer(data.get("num_jobs"), "num_jobs", 1)
    if m * n > MAX_MODEL_VARIABLES:
        raise SourceResourceError(f"{m*n} GAP variables exceed {MAX_MODEL_VARIABLES}")
    matrices = {}
    for field in ("profits", "weights"):
        value = data.get(field)
        if (not isinstance(value, list) or len(value) != m
                or any(not isinstance(row, list) or len(row) != n for row in value)):
            raise SourceTaskError(f"{field} must have shape [num_agents][num_jobs]")
        matrices[field] = [[_integer(v, field) for v in row] for row in value]
    capacities = data.get("capacities")
    if not isinstance(capacities, list) or len(capacities) != m:
        raise SourceTaskError("capacities must contain num_agents values")
    capacities = [_integer(v, "capacity", 1) for v in capacities]
    max_profit = sum(max(matrices["profits"][i][j] for i in range(m)) for j in range(n))
    if (max_profit > MAX_EXACT_INTEGER
            or any(sum(row) > MAX_EXACT_INTEGER for row in matrices["weights"])):
        raise SourceTaskError("aggregate GAP values exceed exact numeric range")
    model = LinearModel(sense="max")
    objective, mapping = {}, {}
    for i in range(m):
        for j in range(n):
            name = model.add_variable(f"x_{i}_{j}", kind="binary", lb=0, ub=1)
            objective[name] = matrices["profits"][i][j]
            mapping[name] = [i, j]
    for j in range(n):
        model.add_constraint(f"assign_{j}", {f"x_{i}_{j}": 1 for i in range(m)}, "==", 1)
    for i in range(m):
        model.add_constraint(f"capacity_{i}",
                             {f"x_{i}_{j}": matrices["weights"][i][j] for j in range(n)},
                             "<=", capacities[i])
    model.set_objective(objective, sense="max")
    clean = {"num_agents": m, "num_jobs": n, **matrices, "capacities": capacities}
    return clean, model, mapping


def prepare(source_root: Path, task_id: str, instance_id: str | None = None) -> PreparedTask:
    """Prepare only the pinned task/instance; large unsupported inputs are retained."""
    if task_id not in SOURCE_FILE_HASHES:
        raise UnsupportedSourceTask(f"unsupported FrontierOR task: {task_id}")
    instance_id = "tiny" if instance_id is None else instance_id
    filenames = {"tiny": "tiny_instance.json", **{f"large_{i}": f"large_instance_{i}.json" for i in range(1, 6)}}
    if instance_id not in filenames:
        raise UnsupportedSourceTask(f"unsupported FrontierOR instance: {instance_id}")
    root = Path(source_root).resolve()
    instance_path = "instance/" + filenames[instance_id]
    source_files, hashes = {}, {}
    for relative in (instance_path, "problem_description.txt", "instance_schema.json", "solution_schema.json"):
        source_files[relative], digest = _read_asset(root, task_id, relative)
        hashes[f"tasks/{task_id}/{relative}"] = digest
    try:
        data = json.loads(source_files[instance_path], object_pairs_hook=_unique_object)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise SourceTaskError("invalid source JSON") from exc
    if not isinstance(data, dict):
        raise SourceTaskError("source instance must be a JSON object")
    clean, model, mapping = (_knapsack if task_id == "martello1999" else _gap)(data)
    # Only schema-defined inputs enter source_data and the agent payload.
    # Generator metadata and any undeclared fields are not mathematical inputs.
    agent_files = {relative: source_files[relative] for relative in
                   ("problem_description.txt", "instance_schema.json", "solution_schema.json")}
    agent_files[instance_path] = json.dumps(clean, ensure_ascii=False, allow_nan=False).encode("utf-8")
    doi, families = _ORIGINS[task_id]
    provenance = {"source_dataset": "FrontierOR", "source_revision": SOURCE_REVISION,
                  "source_task_id": task_id, "source_instance_id": instance_id,
                  "source_root": str(root), "source_hashes": hashes,
                  "origin_group": f"FrontierOR:metadata_origin:doi:{doi}",
                  "origin_paper": f"https://doi.org/{doi}", "family_tags": families,
                  "agent_payload_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in agent_files.items()},
                  "scope": "source preparation; no solver or checker executed"}
    return PreparedTask(adapter_id=f"frontieror:{task_id}:v1", provenance=provenance,
                        model=model, source_data=clean, agent_files=agent_files, mapping=mapping)


def _binary_values(task, values):
    if not isinstance(values, Mapping) or set(values) != set(task.mapping):
        raise SourceTaskError("assignment must contain every model variable and no extra keys")
    result = {}
    for name, value in values.items():
        if not _finite_number(value):
            raise SourceTaskError(f"{name} must be a finite binary number")
        nearest = round(value)
        if nearest not in (0, 1) or abs(value - nearest) > integer_tolerance(BINARY_TOLERANCE):
            raise SourceTaskError(f"{name} is outside the binary domain")
        result[name] = nearest
    return result


def decode(task: PreparedTask, values) -> dict:
    """Decode complete binary assignments.  Source feasibility is a separate gate."""
    binary = _binary_values(task, values)
    data = task.source_data
    if task.provenance["source_task_id"] == "martello1999":
        selected = [item["id"] for k, item in enumerate(data["items"]) if binary[f"x_{k}"]]
        profit = sum(item["profit"] for k, item in enumerate(data["items"]) if binary[f"x_{k}"])
        return {"selected_items": selected, "objective_value": profit}
    assignment = {}
    for j in range(data["num_jobs"]):
        selected = [i for i in range(data["num_agents"]) if binary[f"x_{i}_{j}"]]
        if len(selected) != 1:
            raise SourceTaskError(f"job {j} must have exactly one agent")
        assignment[str(j)] = selected[0]
    profit = sum(data["profits"][i][int(j)] for j, i in assignment.items())
    return {"assignment": assignment, "objective_value": profit}


def verify_source_solution(task: PreparedTask, source_solution) -> EvalResult:
    """Independently check original decisions and recompute integer profit."""
    data = task.source_data
    violations, profit = [], 0
    if not isinstance(source_solution, Mapping):
        return EvalResult(False, None, ["source solution must be an object"])
    if task.provenance["source_task_id"] == "martello1999":
        selected = source_solution.get("selected_items")
        if not isinstance(selected, list) or any(isinstance(i, bool) or not isinstance(i, int) for i in selected):
            return EvalResult(False, None, ["selected_items must be integer item IDs"])
        ids = {item["id"]: item for item in data["items"]}
        if len(set(selected)) != len(selected) or not set(selected) <= set(ids):
            return EvalResult(False, None, ["selected_items contains duplicates or unknown IDs"])
        total_weight = sum(ids[i]["weight"] for i in selected)
        profit = sum(ids[i]["profit"] for i in selected)
        if total_weight > data["capacity"]:
            violations.append("knapsack capacity exceeded")
    else:
        assignment = source_solution.get("assignment")
        expected = {str(j) for j in range(data["num_jobs"])}
        if not isinstance(assignment, Mapping) or set(assignment) != expected:
            return EvalResult(False, None, ["assignment must contain exactly every source job key"])
        loads = [0] * data["num_agents"]
        for key, agent in assignment.items():
            if isinstance(agent, bool) or not isinstance(agent, int) or not 0 <= agent < data["num_agents"]:
                return EvalResult(False, None, ["assigned agent is outside the integer source domain"])
            job = int(key)
            loads[agent] += data["weights"][agent][job]
            profit += data["profits"][agent][job]
        if any(load > cap for load, cap in zip(loads, data["capacities"])):
            violations.append("agent capacity exceeded")
    claimed = source_solution.get("objective_value")
    if not _finite_number(claimed) or abs(claimed - profit) > objective_tolerance(
            claimed, profit, abs_tol=BINARY_TOLERANCE, rel_tol=0):
        violations.append("declared objective does not equal source-recomputed profit")
    return EvalResult(not violations, profit if not violations else None, violations)


def verify(task: PreparedTask, values) -> EvalResult:
    """Verify a strict solver-variable mapping, never a declared solver objective."""
    try:
        source_solution = decode(task, values)
    except (SourceTaskError, TypeError, ValueError, OverflowError) as exc:
        return EvalResult(False, None, [str(exc)])
    return verify_source_solution(task, source_solution)
