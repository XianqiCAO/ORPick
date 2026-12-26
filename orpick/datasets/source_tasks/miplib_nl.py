"""Source-specific binary set partitioning; never executes reference solver code.

Only air03, air04 and eil33-2 are supported. The last task selects pre-enumerated
route columns; it is deliberately not treated as a native CVRP instance.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections.abc import Mapping
from pathlib import Path

from ...families.base import EvalResult
from .common import (LinearModel, PreparedTask, SourceResourceError, SourceTaskError,
                     UnsupportedSourceTask, safe_read_json)


SUPPORTED_TASKS = ("air03", "air04", "eil33-2")
SOURCE_REVISION = "900d6e839310f2f986199f41f5de029108106cb2"
ADAPTER_ID = "miplib_nl_binary_set_partitioning_v1"
from .comparison_numeric import feasibility, integer_tolerance

TOLERANCE = 1e-6
MAX_INPUT_BYTES = 64 * 1024 * 1024


def _source_id(value: str, where: str) -> str:
    value = value.strip()
    if not value.isascii() or not value.isdigit() or int(value) < 1 or str(int(value)) != value:
        raise SourceTaskError(f"{where}: expected a canonical positive integer source ID")
    return value


def _number(value, where: str) -> float:
    try:
        numeric = not isinstance(value, bool) and isinstance(value, (int, float, str))
        result = float(value) if numeric else math.nan
    except (ValueError, OverflowError):
        result = math.nan
    if not math.isfinite(result):
        raise SourceTaskError(f"{where}: expected a finite number")
    return result


def _positive_count(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SourceTaskError(f"{where}: expected a positive integer")
    return value


def _read(root: Path, relative: str) -> bytes:
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        raise SourceTaskError(f"input path escapes source directory: {relative}") from None
    if path.stat().st_size > MAX_INPUT_BYTES:
        raise SourceResourceError(f"source input exceeds {MAX_INPUT_BYTES} bytes: {relative}")
    return path.read_bytes()


def _csv(content: bytes, header: list[str], where: str) -> list[list[str]]:
    rows = list(csv.reader(io.StringIO(content.decode("utf-8-sig")), strict=True))
    if not rows or rows[0] != header:
        raise SourceTaskError(f"{where}: unexpected CSV header")
    if not rows[1:] or any(not row for row in rows[1:]):
        raise SourceTaskError(f"{where}: empty CSV data row or table")
    return rows[1:]


def prepare(source_root: Path, task_id: str, instance_id: str | None = None) -> PreparedTask:
    """Prepare a whitelisted source task, keeping raw hashes and excluding gold.

    source_root is either the dataset directory or the named task directory.
    instance_id cannot rename the upstream task identity.
    """
    if task_id not in SUPPORTED_TASKS:
        raise UnsupportedSourceTask(f"unsupported MIPLIB-NL task: {task_id!r}")
    if instance_id is not None and instance_id != task_id:
        raise SourceTaskError("instance_id must equal the original source task_id")
    root = Path(source_root)
    if root.name != task_id or not (root / "instance.json").is_file():
        root = root / task_id
    root = root.resolve()
    raw_metadata = _read(root, "instance.json")
    metadata = safe_read_json(root / "instance.json")
    if not isinstance(metadata, dict):
        raise SourceTaskError("source instance.json must contain an object")
    route_task = task_id == "eil33-2"
    expected = ({"files_1": "data/C1.csv", "files_2": "data/C2.csv"} if route_task else
                {"pairing_costs": "data/pairing_costs.csv", "pairing_flights": "data/pairing_flights.csv"})
    if not isinstance(metadata.get("files"), dict) or set(metadata["files"]) != set(expected):
        raise SourceTaskError("source file declarations do not match the supported task")
    for key, relative in expected.items():
        descriptor = metadata["files"][key]
        if (not isinstance(descriptor, dict) or not isinstance(descriptor.get("path"), str)
                or descriptor["path"].removeprefix("./") != relative):
            raise SourceTaskError(f"unexpected declared path for {key}")
    parameters = metadata.get("parameters")
    parameter_keys = {"N1", "N2", "W", "R"} if route_task else {"n", "m"}
    if not isinstance(parameters, dict) or set(parameters) != parameter_keys:
        raise SourceTaskError("source parameters do not match the supported task")
    n = _positive_count(parameters["N2" if route_task else "n"], "coverage count")
    m = _positive_count(parameters["N1" if route_task else "m"], "candidate count")
    if m > 100_000 or n > 250_000:
        raise SourceResourceError("source model exceeds variable/constraint preparation limits")
    if route_task:
        _number(parameters["W"], "W")
        _number(parameters["R"], "R")
    if not isinstance(metadata.get("abstract_problem"), str) or not metadata["abstract_problem"].strip():
        raise SourceTaskError("source task statement is missing")

    raw_files = {relative: _read(root, relative) for relative in expected.values()}
    if len(raw_metadata) + sum(len(content) for content in raw_files.values()) > MAX_INPUT_BYTES:
        raise SourceResourceError("combined source inputs exceed preparation byte limit")
    cost_path, membership_path = list(expected.values())
    cost_header = ["route_id", "transportation_cost"] if route_task else ["pairing_id", "cost"]
    costs = {}
    for row in _csv(raw_files[cost_path], cost_header, cost_path):
        if len(row) != 2:
            raise SourceTaskError(f"{cost_path}: expected exactly two columns")
        candidate = _source_id(row[0], cost_path)
        if candidate in costs:
            raise SourceTaskError(f"{cost_path}: duplicate candidate ID {candidate}")
        costs[candidate] = _number(row[1], f"cost of {candidate}")
    if len(costs) != m:
        raise SourceTaskError("candidate count disagrees with source parameters")
    members = {candidate: [] for candidate in costs}
    if route_task:
        rows = list(csv.reader(io.StringIO(raw_files[membership_path].decode("utf-8-sig")), strict=True))
        if not rows or len(rows[0]) < 2 or rows[0] != ["route_id"] + [f"customer_id_{i}" for i in range(1, len(rows[0]))]:
            raise SourceTaskError("C2.csv: unexpected route/customer header")
        seen = set()
        for row in rows[1:]:
            if len(row) < 2 or len(row) > len(rows[0]):
                raise SourceTaskError("C2.csv: invalid route/customer row width")
            candidate = _source_id(row[0], membership_path)
            if candidate not in costs or candidate in seen:
                raise SourceTaskError("C2.csv: unknown or duplicate route ID")
            seen.add(candidate)
            members[candidate] = [_source_id(value, membership_path) for value in row[1:]]
    else:
        for row in _csv(raw_files[membership_path], ["pairing_id", "flight_id"], membership_path):
            if len(row) != 2:
                raise SourceTaskError(f"{membership_path}: expected exactly two columns")
            candidate = _source_id(row[0], membership_path)
            if candidate not in costs:
                raise SourceTaskError(f"{membership_path}: unknown pairing ID {candidate}")
            members[candidate].append(_source_id(row[1], membership_path))
    requirements = [str(i) for i in range(1, n + 1)]
    if sum(map(len, members.values())) > 2_000_000:
        raise SourceResourceError("source coverage exceeds coefficient preparation limit")
    observed = set()
    for candidate, covered in members.items():
        if not covered or len(covered) != len(set(covered)):
            raise SourceTaskError(f"candidate {candidate}: empty or duplicate coverage")
        observed.update(covered)
    if observed != set(requirements):
        raise SourceTaskError("coverage IDs disagree with the declared 1..n source universe")

    model = LinearModel(sense="min", constant=0)
    candidates = []
    rows = {requirement: {} for requirement in requirements}
    objective = {}
    for index, (candidate, cost) in enumerate(costs.items()):
        variable = model.add_variable(f"x{index:07d}", kind="binary", lb=0, ub=1)
        objective[variable] = cost
        candidates.append({"source_id": candidate, "variable": variable, "cost": cost,
                           "members": members[candidate]})
        for requirement in members[candidate]:
            rows[requirement][variable] = 1
    model.set_objective(objective, sense="min", constant=0)
    for index, requirement in enumerate(requirements):
        model.add_constraint(f"cover{index:07d}", rows[requirement], "==", 1)

    # Keep only original public input fields; never inspect optimal_value or reference code.
    safe_metadata = {"abstract_problem": metadata["abstract_problem"], "parameters": parameters,
                     "files": {key: {"path": relative, "description": metadata["files"][key].get("description", "")}
                               for key, relative in expected.items()}}
    agent_files = {"instance.json": json.dumps(safe_metadata, ensure_ascii=False, indent=2) + "\n", **raw_files}
    review_basis = ("Source NL and C1/C2 specify binary route-column selection with each customer covered exactly once; "
                    "reference model.md describes a different node/MTZ CVRP and is not used." if route_task else
                    "Source NL, pairing CSV schemas and audited model.md agree on binary pairing selection, exact-one coverage and sum-of-costs minimization.")
    all_raw = {"instance.json": raw_metadata, **raw_files}
    provenance = {"source_dataset": "MIPLIB-NL SDRL corrected", "source_revision": SOURCE_REVISION,
                  "source_task_id": task_id, "source_instance_id": task_id,
                  "instance_id": task_id, "origin_group": task_id,
                  "family_tags": (["route_column", "set_partitioning"] if route_task else
                                  ["crew_pairing", "set_partitioning"]),
                  "source_root": str(root), "input_whitelist": list(all_raw),
                  "source_hashes": {path: hashlib.sha256(content).hexdigest() for path, content in all_raw.items()},
                  "semantic_review_basis": review_basis, "reference_code_executed": False,
                  "binary_normalization_tolerance": TOLERANCE,
                  "gold_used": False, "independent_optimality_verified": False}
    mapping = {"problem_kind": "route_column_set_partitioning" if route_task else "crew_pairing_set_partitioning",
               "source_id_key": "route_id" if route_task else "pairing_id",
               "variable_to_source_id": {row["variable"]: row["source_id"] for row in candidates},
               "semantic_review_basis": review_basis}
    source_data = {"source_task_id": task_id, "requirements": requirements, "candidates": candidates,
                   "problem_kind": mapping["problem_kind"]}
    return PreparedTask(adapter_id=ADAPTER_ID, provenance=provenance, model=model,
                        source_data=source_data, agent_files=agent_files, mapping=mapping)


def _candidate_values(task: PreparedTask, values: Mapping) -> dict[str, float]:
    expected = {row["variable"] for row in task.source_data["candidates"]}
    if not isinstance(values, Mapping) or set(values) != expected:
        raise SourceTaskError("candidate values must contain every model variable exactly once")
    result = {}
    for name in expected:
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SourceTaskError(f"non-numeric candidate value for {name}")
        value = _number(value, name)
        if min(abs(value), abs(value - 1)) > integer_tolerance(TOLERANCE):
            raise SourceTaskError(f"binary domain violated for {name}")
        # Once the integrality check passes, evaluate the actual binary source
        # decision so decode and source objective refer to the same assignment.
        result[name] = 0.0 if abs(value) <= integer_tolerance(TOLERANCE) else 1.0
    return result


def decode(task: PreparedTask, values: Mapping) -> dict:
    numeric = _candidate_values(task, values)
    rows = task.source_data["candidates"]
    key = "selected_route_ids" if task.source_data["problem_kind"] == "route_column_set_partitioning" else "selected_pairing_ids"
    return {"source_task_id": task.source_data["source_task_id"],
            key: [row["source_id"] for row in rows if numeric[row["variable"]] > 0.5],
            "candidate_values": {row["source_id"]: numeric[row["variable"]] for row in rows}}


def verify(task: PreparedTask, values: Mapping) -> EvalResult:
    """Recheck original coverage and source costs, independently of model rows."""
    try:
        numeric = _candidate_values(task, values)
    except ValueError as exc:
        return EvalResult(False, None, [str(exc)])
    coverage = {requirement: [] for requirement in task.source_data["requirements"]}
    costs = []
    for row in task.source_data["candidates"]:
        value = numeric[row["variable"]]
        costs.append(row["cost"] * value)
        for requirement in row["members"]:
            coverage[requirement].append(value)
    violations = [f"source exact-one coverage violated for {requirement}"
                  for requirement, parts in coverage.items()
                  if abs(math.fsum(parts) - 1) > feasibility(math.fsum(parts), 1, abs_tol=TOLERANCE, rel_tol=0)]
    try:
        objective = math.fsum(costs)
    except (OverflowError, ValueError):
        objective = math.nan
    if not math.isfinite(objective):
        violations.append("non-finite source objective")
        objective = None
    return EvalResult(not violations, objective, violations)
