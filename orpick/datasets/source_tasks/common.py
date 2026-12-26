"""Small linear task contract; no downloaded program or solver is executed here.

Prepared MPS files use the existing public_mip runner and matrix checker. A
source-specific verifier is additionally required: matrix feasibility alone
does not establish fidelity to the source business task.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from typing import Any, Mapping

from ...families.base import EvalResult
from .comparison_numeric import feasibility, integer_tolerance

MAX_INPUT_FILE_BYTES = 64 * 1024 * 1024
MAX_MODEL_VARIABLES = 100_000
MAX_MODEL_CONSTRAINTS = 250_000
MAX_MODEL_COEFFICIENTS = 2_000_000
ADAPTER_VERSION = "source-linear-v1"
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}\Z")


class SourceTaskError(ValueError):
    pass


class SourceResourceError(SourceTaskError):
    pass


class UnsupportedSourceTask(SourceTaskError):
    pass


def finite_number(value, where="number") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SourceTaskError(f"{where} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError):
        raise SourceTaskError(f"{where} must be finite") from None
    if not math.isfinite(result):
        raise SourceTaskError(f"{where} must be finite")
    return result


def _name(value, where):
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise SourceTaskError(f"{where} must be an ASCII identifier of at most 128 characters")
    return value


def pin_file(path: str | Path) -> dict:
    path = Path(path)
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return {"sha256": digest.hexdigest(), "bytes": size}


def safe_read_json(path: str | Path, *, max_bytes=MAX_INPUT_FILE_BYTES):
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise SourceResourceError(f"input exceeds explicit {max_bytes}-byte preparation limit: {path.name}")

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise SourceTaskError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def nonfinite(value):
        raise SourceTaskError(f"non-finite JSON value: {value}")

    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=pairs,
                      parse_constant=nonfinite)


@dataclass
class LinearModel:
    sense: str = "min"
    constant: float = 0.0
    variables: dict[str, dict] = field(default_factory=dict)
    objective: dict[str, float] = field(default_factory=dict)
    constraints: list[dict] = field(default_factory=list)
    _row_names: set[str] = field(default_factory=set, repr=False)
    _terms: int = field(default=0, repr=False)

    def __post_init__(self):
        if self.sense not in ("min", "max"):
            raise SourceTaskError("objective sense must be min or max")
        self.constant = finite_number(self.constant, "objective constant")

    def add_variable(self, name, *, kind="continuous", lb=0, ub=None):
        name = _name(name, "variable name")
        if name in self.variables:
            raise SourceTaskError(f"duplicate variable: {name}")
        if len(self.variables) >= MAX_MODEL_VARIABLES:
            raise SourceResourceError("model exceeds adapter variable limit")
        if kind not in ("continuous", "integer", "binary"):
            raise SourceTaskError(f"unsupported variable type: {kind}")
        lb = None if lb is None else finite_number(lb, "lower bound")
        ub = 1.0 if kind == "binary" and ub is None else ub
        ub = None if ub is None else finite_number(ub, "upper bound")
        if lb is not None and ub is not None and lb > ub:
            raise SourceTaskError(f"inconsistent variable bounds: {name}")
        if kind == "binary" and (lb is None or ub is None or lb < 0 or ub > 1):
            raise SourceTaskError("binary bounds must lie within [0,1]")
        self.variables[name] = {"name": name, "type": kind, "lb": lb, "ub": ub}
        return name

    def _coefficients(self, values):
        if not isinstance(values, Mapping):
            raise SourceTaskError("coefficients must be a variable-to-number mapping")
        out = {}
        for name, value in values.items():
            if name not in self.variables:
                raise SourceTaskError(f"unknown variable: {name}")
            coefficient = finite_number(value, f"coefficient of {name}")
            if coefficient != 0:
                out[name] = coefficient
        return out

    def add_constraint(self, name, coefficients, sense, rhs):
        name = _name(name, "constraint name")
        if name == "OBJ" or name in self._row_names:
            raise SourceTaskError(f"duplicate/reserved constraint name: {name}")
        if sense not in ("<=", ">=", "=="):
            raise SourceTaskError("constraint sense must be <=, >= or ==")
        if len(self.constraints) >= MAX_MODEL_CONSTRAINTS:
            raise SourceResourceError("model exceeds adapter constraint limit")
        coefficients = self._coefficients(coefficients)
        if self._terms + len(coefficients) + len(self.objective) > MAX_MODEL_COEFFICIENTS:
            raise SourceResourceError("model exceeds adapter coefficient limit")
        self.constraints.append({"name": name, "coefficients": coefficients,
                                 "sense": sense, "rhs": finite_number(rhs, "constraint RHS")})
        self._row_names.add(name)
        self._terms += len(coefficients)

    def set_objective(self, coefficients, *, sense=None, constant=0):
        if sense is not None:
            if sense not in ("min", "max"):
                raise SourceTaskError("objective sense must be min or max")
            self.sense = sense
        coefficients = self._coefficients(coefficients)
        if self._terms + len(coefficients) > MAX_MODEL_COEFFICIENTS:
            raise SourceResourceError("model exceeds adapter coefficient limit")
        self.objective = coefficients
        self.constant = finite_number(constant, "objective constant")

    def to_dict(self):
        return {"variables": list(self.variables.values()),
                "objective": {"sense": self.sense, "constant": self.constant,
                              "coefficients": self.objective},
                "constraints": self.constraints}


@dataclass
class PreparedTask:
    adapter_id: str
    provenance: dict
    model: LinearModel
    source_data: dict
    agent_files: dict[str, str | bytes]
    mapping: dict


def checked_values(model: LinearModel, values: Mapping) -> dict[str, float]:
    if not isinstance(values, Mapping) or set(values) != set(model.variables):
        raise SourceTaskError("candidate must provide exactly the model variable names")
    out = {}
    for name, variable in model.variables.items():
        value = finite_number(values[name], f"candidate {name}")
        for bound, lower in ((variable["lb"], True), (variable["ub"], False)):
            if bound is None:
                continue
            tolerance = feasibility(value, bound)
            if (lower and value < bound - tolerance) or (not lower and value > bound + tolerance):
                raise SourceTaskError(f"candidate bound violated: {name}")
        if variable["type"] != "continuous" and abs(value - round(value)) > integer_tolerance():
            raise SourceTaskError(f"candidate integrality violated: {name}")
        out[name] = value
    return out


def evaluate_model(model: LinearModel, values: Mapping) -> EvalResult:
    try:
        values = checked_values(model, values)
        violations = []
        for row in model.constraints:
            lhs = math.fsum(c * values[v] for v, c in row["coefficients"].items())
            rhs = row["rhs"]
            tolerance = feasibility(lhs, rhs)
            valid = ((row["sense"] == "==" and abs(lhs - rhs) <= tolerance) or
                     (row["sense"] == "<=" and lhs <= rhs + tolerance) or
                     (row["sense"] == ">=" and lhs >= rhs - tolerance))
            if not math.isfinite(lhs) or not valid:
                violations.append(f"constraint violated: {row['name']}")
        objective = math.fsum([model.constant] + [c * values[v] for v, c in model.objective.items()])
        if not math.isfinite(objective):
            raise SourceTaskError("non-finite objective")
        return EvalResult(not violations, objective, violations[:100])
    except (SourceTaskError, ValueError, OverflowError) as exc:
        return EvalResult(False, None, [str(exc)])


def mps_text(model: LinearModel) -> str:
    if not model.variables:
        raise SourceTaskError("prepared models require at least one variable")
    columns = {name: [] for name in model.variables}
    for row in model.constraints:
        for name, coefficient in row["coefficients"].items():
            columns[name].append((row["name"], coefficient))
    text = ["NAME SOURCE_TASK", "OBJSENSE", " " + model.sense.upper(), "ROWS", " N OBJ"]
    text.extend(f" { {'<=': 'L', '>=': 'G', '==': 'E'}[r['sense']]} {r['name']}" for r in model.constraints)
    text.append("COLUMNS")
    integer_mode = False
    marker = 0
    for name, variable in model.variables.items():
        integer = variable["type"] != "continuous"
        if integer != integer_mode:
            text.append(f" MARK{marker} 'MARKER' 'INT{'ORG' if integer else 'END'}'")
            marker += 1
            integer_mode = integer
        text.append(f" {name} OBJ {model.objective.get(name, 0.0):.17g}")
        text.extend(f" {name} {row} {coefficient:.17g}" for row, coefficient in columns[name])
    if integer_mode:
        text.append(f" MARK{marker} 'MARKER' 'INTEND'")
    text.extend(["RHS", f" RHS1 OBJ {-model.constant:.17g}"])
    text.extend(f" RHS1 {row['name']} {row['rhs']:.17g}" for row in model.constraints)
    text.append("BOUNDS")
    for name, variable in model.variables.items():
        lb, ub = variable["lb"], variable["ub"]
        text.append(f" MI BND {name}" if lb is None else f" LO BND {name} {lb:.17g}")
        if ub is not None:
            text.append(f" UP BND {name} {ub:.17g}")
    return "\n".join(text + ["ENDATA", ""])


def write_prepared(task: PreparedTask, destination: str | Path) -> dict:
    """Write a new explicit fixed-model input package, never a raw source mount."""
    destination = Path(destination)
    if destination.is_symlink():
        raise SourceTaskError("prepared destination must not be a symlink")
    if destination.exists() and any(destination.iterdir()):
        raise SourceTaskError("prepared destination must be empty; preserve existing packages")
    files = {}
    for name, content in task.agent_files.items():
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or not path.parts:
            raise SourceTaskError("unsafe prepared input path")
        if path.parts[0] in ("model.mps", "task.json", "evaluation"):
            raise SourceTaskError("reserved prepared input path")
        files["agent_input/" + path.as_posix()] = content.encode() if isinstance(content, str) else content
    files["agent_input/model.mps"] = mps_text(task.model).encode()
    for name, value in (("source_data", task.source_data), ("mapping", task.mapping),
                        ("model", task.model.to_dict())):
        files[f"evaluation/{name}.json"] = json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    manifest = {"adapter_version": ADAPTER_VERSION, "adapter_id": task.adapter_id,
                "task_mode": "fixed_model_toolchain_routing", "provenance": task.provenance,
                "model_provided_as_input": True, "formal_experiment_admission": False,
                "construction_limits": {"variables": MAX_MODEL_VARIABLES,
                                        "constraints": MAX_MODEL_CONSTRAINTS,
                                        "coefficients": MAX_MODEL_COEFFICIENTS},
                "verification_scope": "matrix_primal_and_independent_source_semantics",
                "files": [{"path": name, "role": name.split("/")[0], "bytes": len(content),
                           "sha256": hashlib.sha256(content).hexdigest()} for name, content in sorted(files.items())]}
    files["task.json"] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode()
    destination.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise SourceTaskError("prepared destination must not be a symlink")
    for name, content in files.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    from ..public_mip import load_mip
    instance = load_mip(destination / "agent_input/model.mps", instance_id=task.provenance.get("source_instance_id"))
    return {"manifest": manifest, "manifest_sha256": pin_file(destination / "task.json")["sha256"],
            "model_summary": instance.data["summary"],
            "instance": instance}


def checked_manifest(destination: str | Path, *, expected_manifest_sha256: str | None = None):
    """Bind both solver input and private verification data to a frozen manifest."""
    destination = Path(destination)
    manifest_digest = pin_file(destination / "task.json")["sha256"]
    if expected_manifest_sha256 is not None and manifest_digest != expected_manifest_sha256:
        raise SourceTaskError("prepared manifest differs from frozen plan")
    manifest = safe_read_json(destination / "task.json")
    if (manifest.get("adapter_version") != ADAPTER_VERSION or
            manifest.get("task_mode") != "fixed_model_toolchain_routing"):
        raise SourceTaskError("incompatible prepared task")
    names = set()
    for item in manifest["files"]:
        path = PurePosixPath(item["path"])
        if (path.is_absolute() or ".." in path.parts or "\\" in str(path) or
                len(path.parts) < 2 or path.parts[0] not in ("agent_input", "evaluation") or
                item.get("role") != path.parts[0] or path.as_posix() in names):
            raise SourceTaskError("unsafe manifest asset path")
        names.add(path.as_posix())
        resolved = (destination / path).resolve(strict=True)
        if not resolved.is_relative_to(destination.resolve()) or pin_file(resolved) != {"sha256": item["sha256"], "bytes": item["bytes"]}:
            raise SourceTaskError("prepared input changed or escaped its root")
    if not {"agent_input/model.mps", "evaluation/model.json", "evaluation/source_data.json",
            "evaluation/mapping.json"}.issubset(names):
        raise SourceTaskError("prepared package is missing required verification data")
    return manifest, manifest_digest


def load_prepared_instance(destination: str | Path, *, expected_manifest_sha256: str | None = None):
    """Low-level matrix descriptor; use runtime.load_instance for source verification."""
    from ..public_mip import load_mip
    destination = Path(destination)
    manifest, manifest_digest = checked_manifest(
        destination, expected_manifest_sha256=expected_manifest_sha256)
    model = next(x for x in manifest["files"] if x["path"] == "agent_input/model.mps")
    instance = load_mip(destination / model["path"], expected_sha256=model["sha256"],
                        instance_id=manifest["provenance"].get("source_instance_id"))
    instance.meta.update({"source_task": manifest["provenance"],
                          "task_mode": manifest["task_mode"], "adapter_id": manifest["adapter_id"],
                          "prepared_manifest_sha256": manifest_digest})
    return instance


def load_prepared_task(destination: str | Path, *, expected_manifest_sha256: str | None = None):
    """Rehydrate only the declarative IR, never a downloaded Python program."""
    destination = Path(destination)
    manifest, _ = checked_manifest(destination, expected_manifest_sha256=expected_manifest_sha256)
    spec = safe_read_json(destination / "evaluation/model.json")
    objective = spec["objective"]
    model = LinearModel(sense=objective["sense"], constant=objective["constant"])
    for var in spec["variables"]:
        model.add_variable(var["name"], kind=var["type"], lb=var["lb"], ub=var["ub"])
    model.set_objective(objective["coefficients"], sense=objective["sense"], constant=objective["constant"])
    for row in spec["constraints"]:
        model.add_constraint(row["name"], row["coefficients"], row["sense"], row["rhs"])
    if hashlib.sha256(mps_text(model).encode()).hexdigest() != pin_file(destination / "agent_input/model.mps")["sha256"]:
        raise SourceTaskError("verification model differs from solver input")
    return PreparedTask(manifest["adapter_id"], manifest["provenance"], model,
                        safe_read_json(destination / "evaluation/source_data.json"), {},
                        safe_read_json(destination / "evaluation/mapping.json"))
