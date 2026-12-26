"""Source-bound adapter for the reviewed ordinary static-linear first slice.

This is not a comparison driver or an admission receipt.  Production execution
uses owned backend entries only; fixture normalization is a separate, explicitly
non-native path.  No candidate menu, numerical budget or score is defaulted.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction
import gzip
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path, PurePosixPath
from types import MappingProxyType
import re
import os
import sys
import time
from typing import Any, Callable, Mapping

VERSION = "frontier-ordinary-linear-comparison-adapter-v1"
SOURCE_REVISION = "609a71b64f33942ba2392a4835f05d56503961c2"
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_FIRST_SLICE = {
    "zhang2025": ("e18cba0faf7dd762e89f6934c22c079fe01fb34c0b89bfe7aa033ad1abe8e876", "33e7a39dd08a84103ea33d2504f8d36ab569239f8b063c1c9521ee58b978d4c5"),
    "belvaux2000": ("be34efea8a38abdf2a2bcd938aed2fae21c8f6d65ae04f6eef6d3bb2dc7c2d20", "f47c0732f33d1fc19dbd582b2eb825f4833c922189f7cab50a10658d957016e5"),
}
_ENTRIES = {"scip": ("scip_backend", "solve"), "highs": ("highs_sparse", "solve_ir"),
            "cbc": ("cbc_backend", "solve"), "cp_sat": ("cp_sat_backend", "solve")}
_MATH_KEYS = {"schema", "name", "sense", "variables", "constraints", "objective",
              "required_capabilities", "general_constraints", "nonlinear_constraints", "sos_constraints"}
_PREFIX = "orpick/datasets/source_tasks/frontier_scale/"
_CODE_REQUIRED = tuple(_PREFIX + n for n in ("comparison_adapter.py", "capture.py", "ast_runtime.py", "symbolic.py", "verification.py", "scip_backend.py", "workflow.py"))


class BindingError(ValueError):
    """Frozen source/package/profile/code evidence changed; never a tool failure."""


def _require(test, message):
    if not test:
        raise BindingError(message)


def digest(value):
    h = hashlib.sha256()
    for fragment in json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).iterencode(value):
        h.update(fragment.encode())
    return h.hexdigest()


def _evidence_json(value):
    if isinstance(value, dict):
        return {k:_evidence_json(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_evidence_json(v) for v in value]
    if type(value) is float and not math.isfinite(value):
        return {"nonfinite_diagnostic": repr(value)}
    return value


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "duplicate JSON key")
            result[key] = value
        return result
    def invalid(value):
        raise BindingError("nonfinite JSON: " + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)


def _relative(name):
    _require(isinstance(name, str), "relative asset path must be a string")
    p = PurePosixPath(name)
    _require(isinstance(name, str) and not p.is_absolute() and p.parts and ".." not in p.parts and "\\" not in name,
             "unsafe relative asset path")
    return p.as_posix()


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class PinnedJSON:
    path: Path
    sha256: str

    def read(self):
        _require(bool(_SHA.fullmatch(self.sha256)) and file_sha(self.path) == self.sha256, "pinned JSON bytes changed")
        return _json(Path(self.path).read_bytes())


@dataclass(frozen=True)
class Eligibility:
    status: str                       # applicable / not_applicable / pending
    reason_code: str | None
    evidence: dict = field(default_factory=dict)


@dataclass(frozen=True, repr=False)
class BoundCase:
    """Private worker state. Only routing_view is an agent serialization API."""
    _root: Path
    _package_pin: PinnedJSON
    _profile_pin: PinnedJSON
    _resolver: Callable[[str], bytes]
    _prep: dict
    _profile: dict
    _contract: dict
    _source: bytes
    _checker: bytes
    _raw_instance: bytes
    _instance: dict
    _captured: Any
    _ir: dict
    _ir_sha: str
    _public_sha: str
    _code_pins: dict
    _source_rebuild_s: float

    def __getstate__(self):
        raise TypeError("private BoundCase cannot be pickled or mounted to an agent")


@dataclass(frozen=True)
class CaseLoadResult:
    status: str                       # bound / pending
    reason_code: str | None
    case: BoundCase | None = field(default=None, repr=False)


@dataclass(frozen=True)
class FrozenCall:
    call_id: str
    chain_id: str
    backend_id: str
    budget_s: float
    memory_mb: float
    threads: int
    seed: int
    relative_gap: float
    code_pins: Mapping[str, str]       # source-root-relative Python closure
    native_pins: Mapping[str, str]     # expected actual Linux native files
    runtime_contract_sha256: str

    def __post_init__(self):
        object.__setattr__(self, "code_pins", MappingProxyType(dict(self.code_pins)))
        object.__setattr__(self, "native_pins", MappingProxyType(dict(self.native_pins)))

    def validate(self):
        _require(isinstance(self.call_id, str) and bool(re.fullmatch(r"[A-Za-z0-9_-]{1,128}", self.call_id))
                 and isinstance(self.chain_id, str) and bool(self.chain_id), "invalid frozen call identity")
        _require(self.backend_id in _ENTRIES, "unregistered backend")
        _require(_number(self.budget_s) and self.budget_s > 0 and _number(self.memory_mb) and self.memory_mb > 0, "budget must be explicitly positive")
        _require(type(self.threads) is int and self.threads == 1 and type(self.seed) is int and self.seed >= 0, "first slice requires one requested thread and explicit seed")
        _require(_number(self.relative_gap) and 0 <= self.relative_gap < 1, "explicit gap request required")
        _require(bool(_SHA.fullmatch(self.runtime_contract_sha256)), "frozen external runtime/guard contract required")


@dataclass(frozen=True)
class NumericContract:
    spec: dict
    sha256: str

    def validate(self):
        from ..comparison_numeric import get_policy_spec
        _require(digest(self.spec) == self.sha256 and self.spec == get_policy_spec(),
                 "first slice requires the explicit reviewed industrial numeric specification and its canonical SHA")

    def tol(self, a, b, *, objective=False):
        if objective:
            p = self.spec["matrix_source_objective"]
            return p["abs_tol"] + p["rel_tol"] * max(abs(a), abs(b))
        p = self.spec["matrix_and_source_arithmetic"]
        return p["feasibility_abs_tol"] + p["feasibility_rel_tol"] * max(abs(a), abs(b))


class FileArtifacts:
    """One new directory per call; no overwrite, no implicit evidence reuse."""
    def __init__(self, root):
        self.root = Path(root)

    def reserve(self, call_id):
        (self.root / _relative(call_id)).mkdir(parents=True, exist_ok=False)

    def put(self, call_id, name, value):
        p = self.root / _relative(call_id) / _relative(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("x", encoding="utf8") as stream:
            json.dump(_evidence_json(value), stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        return {"path": str(p.resolve()), "sha256": file_sha(p), "bytes": p.stat().st_size}


def _code_check(pins, required):
    folder = Path(__file__).resolve().parents[4]
    _require(set(required) <= set(pins), "required source code closure pins missing")
    for relative, expected in pins.items():
        p = folder / _relative(relative)
        _require(p.resolve().is_relative_to(folder) and bool(_SHA.fullmatch(expected)) and file_sha(p) == expected, "adapter/runtime source bytes changed: " + relative)


def _loaded_code_check(pins):
    root = Path(__file__).resolve().parents[4]
    for name, module in tuple(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if (name == "orpick" or name.startswith("orpick.")) and path:
            p = Path(path).resolve()
            _require(p.is_relative_to(root), "loaded project dependency escaped owned source root")
            relative = p.relative_to(root).as_posix()
            _require(pins.get(relative) == file_sha(p), "loaded project dependency is not in frozen closure: " + relative)


def _package(root, pin):
    manifest = pin.read()
    _require(manifest.get("schema") == "frontier-comparison-package-pin-v1", "unsupported package pin schema")
    files = manifest["files"]
    actual = list(root.rglob("*"))
    _require(not any(p.is_symlink() for p in actual), "package symlink")
    _require({p.relative_to(root).as_posix() for p in actual if p.is_file()} == set(files), "prepared package file closure changed")
    _require("PREPARATION.json" in files, "preparation pin missing")
    for name, entry in files.items():
        p = root / _relative(name)
        _require(p.stat().st_size == entry["bytes"] and file_sha(p) == entry["sha256"], "prepared package asset changed: " + name)
    return _json((root / "PREPARATION.json").read_bytes())


def _plain_linear(ir):
    from .scip_backend import validate_ir
    validate_ir(ir)
    _require(ir.get("construction_complete") is True and not ir.get("general_constraints"), "complete ordinary linear IR required")
    _require(not set(ir.get("required_capabilities", [])) - {"linear"}, "specialized capability outside first slice")
    expressions = [ir["objective"]["expression"]] + [r["expression"] for r in ir["constraints"]]
    _require(all(not e.get("quadratic") and "nonlinear" not in e for e in expressions), "nonlinear expression outside first slice")


def load_bound_case(prepared_root, *, package_manifest: PinnedJSON, source_profile: PinnedJSON | None,
                    asset_resolver: Callable[[str], bytes], code_pins: Mapping[str, str],
                    evaluation_mode="source-aware-v1", numeric_contract=None, private_source_root=None) -> CaseLoadResult:
    if evaluation_mode == "given-complete-math-v1":
        from .comparison_math import load
        return load(prepared_root, package_manifest=package_manifest, source_profile=source_profile,
                    asset_resolver=asset_resolver, code_pins=code_pins, numeric_contract=numeric_contract,
                    private_source_root=private_source_root)
    _require(evaluation_mode == "source-aware-v1", "unknown explicit comparison evaluation mode")
    root = Path(prepared_root).resolve(strict=True)
    prep = _package(root, package_manifest)
    if source_profile is None:
        return CaseLoadResult("pending", "reviewed_source_profile_required")
    profile = source_profile.read()
    _require(profile.get("schema") == "frontier-static-linear-source-profile-v1", "unknown source profile schema")
    task = prep["source_task_id"]
    if task not in _FIRST_SLICE or profile.get("review_status") != "approved":
        return CaseLoadResult("pending", "source_semantic_profile_not_approved_for_first_slice")
    entry = profile.get("tasks", {}).get(task)
    if entry is None:
        return CaseLoadResult("pending", "task_not_in_reviewed_profile_allowlist")
    contract = entry["semantic_contract"]
    _require(digest(contract) == entry["semantic_contract_sha256"], "semantic contract SHA does not match its actual bytes")
    flags = {"model_kind": "ordinary_static_linear", "single_model": True, "bilevel": False,
             "workflow": False, "numerical_source_checker": False, "representation": "identity",
             "comparison_scope": "released_fixed_mathematical_model", "paper_semantics_claimed": False}
    if any(type(contract.get(k)) is not type(v) or contract.get(k) != v for k, v in flags.items()):
        return CaseLoadResult("pending", "semantic_contract_outside_first_slice")
    _require(all(isinstance(contract.get(k), dict) and contract[k] for k in
                 ("question_contract", "source_model_contract", "producer_contract", "checker_contract", "comparison_measure")),
             "five explicit semantic contracts required")
    _require(contract["producer_contract"].get("objective_field") == "objective_value" and
             contract["producer_contract"].get("objective_required") is True, "first slice requires the reviewed producer objective field")
    from .ast_runtime import Limits
    Limits(**contract["checker_limits"])
    _require(prep["source_dataset"] == "FrontierOR" and prep["source_revision"] == profile["source_revision"] == SOURCE_REVISION, "source profile revision differs")
    code_pins = dict(code_pins)
    _code_check(code_pins, _CODE_REQUIRED)
    for name, expected in prep.get("implementation_sha256", {}).items():
        _require(file_sha(Path(__file__).parent / _relative(name)) == expected, "preparation implementation differs from source reconstruction")
    if prep.get("construction_complete") is not True or prep.get("capture", {}).get("complete_static_model") is not True:
        return CaseLoadResult("pending", "complete_static_preparation_required")
    review = prep["capture"].get("post_capture_review", {})
    if type(review.get("required")) is not bool:
        return CaseLoadResult("pending", "post_capture_review_requirement_not_declared")
    if review.get("required") is True:
        return CaseLoadResult("pending", "required_post_review_not_replayed_by_first_slice")
    options = prep.get("reviewed_source_options", {})
    provenance = prep["capture"].get("provenance", {})
    if (options.get("enable_reviewed_preprocessing_optimizers") or options.get("post_capture_review_required")
            or provenance.get("preprocessing_optimizer_calls") or provenance.get("preprocessing_optimizer_results")):
        return CaseLoadResult("pending", "numerical_or_specialized_preprocessing_not_supported")
    names = prep["source_asset_sha256"]
    source_name, checker_name = f"tasks/{task}/gurobi_code.py", f"tasks/{task}/feasibility_check.py"
    inputs = [name for name in names if name.startswith(f"tasks/{task}/instance/") and name.endswith(".json")]
    _require(len(inputs) == 1 and set(names) == {source_name, checker_name, inputs[0]}, "first slice requires exactly raw input/source/checker assets")
    pins = _FIRST_SLICE[task]
    _require((names[source_name], names[checker_name]) == pins and
             (entry["source_sha256"], entry["checker_sha256"]) == pins, "reviewed source/checker byte identity differs")
    assets = {}
    for name, expected in names.items():
        raw = asset_resolver(_relative(name))
        _require(type(raw) is bytes and hashlib.sha256(raw).hexdigest() == expected, "resolved source asset bytes changed: " + name)
        assets[name] = raw
    raw = assets[inputs[0]]
    instance = _json(raw)
    limits = prep["requested_capture_limits"]
    _require(limits["bound_instance_path"] == inputs[0] and
             limits["bound_output_path"] == f"tasks/{task}/gurobi_solution/" +
             ("tiny_solution.json" if prep["source_instance_id"] == "tiny" else f"large_solution_{prep['source_instance_id'].split('_')[1]}.json"),
             "native producer path binding changed")
    from .capture import capture_model
    started = time.perf_counter()
    captured = capture_model(assets[source_name], instance, names[source_name], limits=deepcopy(limits))
    elapsed = time.perf_counter() - started
    if not captured.complete or captured.provenance.get("preprocessing_optimizer_calls"):
        return CaseLoadResult("pending", "source_rebuild_incomplete_or_optimized")
    ir = captured.model_ir
    _plain_linear(ir)
    projected = {k:v for k,v in ir.items() if k in _MATH_KEYS}
    model_path = root / "agent_input/model_ir.json.gz"
    with gzip.open(model_path, "rb") as stream:
        stored = _json(stream.read())
    _require(digest(projected) == digest(stored), "rebuilt full IR differs from prepared mathematical projection")
    original = provenance
    for key in ("instance_semantic_payload_sha256", "instance_ordered_payload_sha256"):
        _require(captured.provenance[key] == original[key], "raw/ordered input reconstruction differs")
    case = BoundCase(root, package_manifest, source_profile, asset_resolver, deepcopy(prep), deepcopy(profile), deepcopy(contract),
                     assets[source_name], assets[checker_name], raw, instance, captured, ir, digest(ir), digest(stored), MappingProxyType(code_pins), elapsed)
    return CaseLoadResult("bound", None, case)


def _assert_case(case):
    _require(_package(case._root, case._package_pin) == case._prep, "private preparation memory changed")
    profile = case._profile_pin.read()
    _require(profile == case._profile, "source profile mutated")
    if case._contract.get("comparison_scope") == "given-complete-math-v1":
        from .comparison_math import assert_profile
        assert_profile(case, profile)
    else:
        _require(profile["tasks"][case._prep["source_task_id"]]["semantic_contract"] == case._contract, "private semantic contract memory changed")
    ordered = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    _require(ordered(_json(case._raw_instance)) == ordered(case._instance), "private raw instance memory/order changed")
    task = case._prep["source_task_id"]
    _require(hashlib.sha256(case._source).hexdigest() == case._prep["source_asset_sha256"][f"tasks/{task}/gurobi_code.py"]
             and hashlib.sha256(case._checker).hexdigest() == case._prep["source_asset_sha256"][f"tasks/{task}/feasibility_check.py"],
             "private source/checker memory changed")
    _code_check(case._code_pins, _CODE_REQUIRED)
    _require(digest(case._ir) == case._ir_sha and digest(case._captured.model_ir) == case._ir_sha, "private runtime IR mutated")
    for relative, expected in case._prep["source_asset_sha256"].items():
        _require(hashlib.sha256(case._resolver(relative)).hexdigest() == expected, "source archive mutated")


def routing_view(case):
    _assert_case(case)
    ir = case._ir
    # Canonical vN/cN identities retain all mathematics without source labels,
    # source filenames, case IDs, source code, helper truth or private paths.
    model = {"schema": ir["schema"],
             "variables": [{k:v[k] for k in ("name", "type", "lb", "ub")} for v in ir["variables"]],
             "constraints": [{k:r[k] for k in ("name", "sense", "rhs", "expression")} for r in ir["constraints"]],
             "objective": deepcopy(ir["objective"])}
    return {"schema": "frontier-anonymous-mathematical-routing-view-v1", "model_ir": deepcopy(model), "mathematical_sha256": digest(model)}


def preflight(case, backend_id):
    _assert_case(case)
    if backend_id not in _ENTRIES:
        return Eligibility("pending", "backend_not_registered")
    try:
        _plain_linear(case._ir)
        if backend_id == "cp_sat":
            from .cp_sat_backend import preflight as cp_preflight
            report = cp_preflight(case._ir)
            return Eligibility("applicable" if report["applicable"] else "not_applicable", report.get("reason_code"), report)
        if backend_id == "cbc":
            from .cbc_backend import _linear_ir, _shift_rhs
            normalized = _linear_ir(case._ir)
            for row in normalized["constraints"]:
                _shift_rhs(row["rhs"], row["expression"]["constant"], row["name"])
        if backend_id == "highs":
            from .highs_sparse import arrays_from_ir
            arrays_from_ir(case._ir)
        return Eligibility("applicable", None, {"model_ir_sha256": case._ir_sha})
    except ValueError as exc:
        reason = getattr(exc, "reason_code", None)
        return Eligibility("not_applicable" if reason else "pending", reason or "backend_preflight_requires_review", {"exception_type": type(exc).__name__, "detail": str(exc)})
    except (ImportError, OSError) as exc:
        return Eligibility("pending", "backend_runtime_unavailable", {"exception_type": type(exc).__name__, "detail": str(exc)})


def _check_primal(ir, values, policy):
    errors = []
    names = [v["name"] for v in ir["variables"]]
    if not isinstance(values, dict) or set(values) != set(names) or not all(_number(x) for x in values.values()):
        return {"feasible": False, "objective": None, "violations": ["exact finite complete canonical vector required"]}
    integer_tol = policy.spec["matrix_and_source_arithmetic"]["integrality_abs_tol"]
    for v in ir["variables"]:
        x = values[v["name"]]
        for key, sign in (("lb", -1), ("ub", 1)):
            bound = v[key]
            if bound is not None and sign*(x-bound) > policy.tol(x, bound):
                errors.append("bound:" + v["name"])
        if v["type"] != "continuous" and abs(x-round(x)) > integer_tol:
            errors.append("integrality:" + v["name"])
    def evaluate(e):
        terms = [e.get("constant", 0)] + [c*values[n] for n,c in e.get("linear", {}).items()]
        if not all(_number(x) for x in terms):
            raise ValueError("nonfinite source activity")
        return math.fsum(terms)
    for row in ir["constraints"]:
        lhs, rhs = evaluate(row["expression"]), row["rhs"]
        delta = lhs-rhs
        bad = abs(delta) if row["sense"] == "==" else delta if row["sense"] == "<=" else -delta
        if bad > policy.tol(lhs, rhs):
            errors.append("row:" + row["name"])
    z = evaluate(ir["objective"]["expression"])
    return {"feasible": not errors, "objective": z, "violations": errors, "numeric_policy_sha256": policy.sha256}


def _normalize(case, backend, raw, status_codes=None, *, _owned_vector=None, _preserve_ownership=False):
    """Pure normalization: preserve all native fields, never infer a solve call."""
    if backend == "highs":
        ir_names = [v["name"] for v in case._ir["variables"]]
        _require(raw.metadata.get("canonical_variable_order") == ir_names, "HiGHS result column identity differs")
        _require(raw.metadata.get("canonical_constraint_order") == [r["name"] for r in case._ir["constraints"]], "HiGHS result row identity differs")
        values = (_owned_vector if _preserve_ownership else {n:float(v) for n,v in zip(ir_names, raw.assignment)}) if raw.assignment is not None else None
        _require(raw.assignment is None or len(raw.assignment) == len(ir_names), "HiGHS full vector length differs")
        receipt = raw.summary()
        valid_info = raw.metadata.get("native_info_valid") is True
        status = (status_codes or {}).get(raw.native_model_status_code)
        if status is None:
            status = "build_time_limit" if getattr(raw, "status", None) in {"budget_exhausted_before_build", "budget_exhausted_before_solve"} else "unknown"
        bound = raw.reported_bound if valid_info and values is not None else None
        return {"receipt": receipt, "values": values, "native_status": raw.native_model_status,
                "normalized_status": status, "native_status_code": raw.native_model_status_code,
                "z": raw.matrix_objective, "bound": bound, "bound_validity": "native_reported" if bound is not None else "unknown",
                "raw_gap": raw.reported_gap, "t": raw.observation_t_s,
                "candidate_available": values is not None and valid_info and status in
                {"optimal", "feasible", "timelimit", "iterationlimit", "solutionlimit", "userobjlimit", "interrupted", "memlimit"}}
    _require(isinstance(raw, dict), "backend result needs an owned dictionary")
    _require(raw.get("ir_sha256") == case._ir_sha, "backend receipt belongs to a different model")
    if backend in ("cp_sat", "cbc"):
        codes = ({"UNKNOWN":0,"MODEL_INVALID":1,"FEASIBLE":2,"INFEASIBLE":3,"OPTIMAL":4} if backend == "cp_sat" else
                 {"OPTIMAL":0,"FEASIBLE":1,"INFEASIBLE":2,"UNBOUNDED":3,"ABNORMAL":4,"MODEL_INVALID":5,"NOT_SOLVED":6})
        name, code = raw.get("raw_status_name"), raw.get("raw_status")
        backend_error = raw.get("termination") == "backend_error" and name is None and code is None
        if backend_error:
            _require(raw.get("candidate_available") is not True, "backend error cannot advertise a candidate")
        elif name == "build_time_limit":
            _require(code is None, "unrun backend has native status")
        else:
            _require(name in codes and type(code) is int and code == codes[name], "backend-specific native code/name disagree")
        status = {"OPTIMAL":"optimal","FEASIBLE":"feasible","INFEASIBLE":"infeasible","UNBOUNDED":"unbounded",
                  "ABNORMAL":"error","MODEL_INVALID":"error","UNKNOWN":"unknown","NOT_SOLVED":"unknown","build_time_limit":"timeout"}.get(name)
        if backend_error:
            status = "error"
    else:
        status = "error" if raw.get("termination") == "backend_error" and raw.get("raw_status") is None else raw.get("raw_status")
    values = raw.get("assignments") if raw.get("candidate_available") is True else None
    candidate = values is not None and raw.get("termination") == "native_return"
    if candidate:
        _require(raw.get("solver_solution_present") is True and status not in
                 {"infeasible", "unbounded", "error", "numeric", "build_time_limit", "loaded", "unknown"},
                 "native status/solution/candidate receipt is contradictory")
    bound = raw.get("reported_bound") if candidate else None
    receipt = {k:v for k,v in raw.items() if k != "assignments"} if _preserve_ownership else deepcopy(raw)
    return {"receipt": receipt, "values": values if _preserve_ownership else deepcopy(values), "native_status": raw.get("raw_status"),
            "normalized_status": status, "native_status_code": raw.get("raw_status"), "z": raw.get("original_objective"),
            "bound": bound, "bound_validity": "native_reported" if bound is not None else "unknown",
            "raw_gap": raw.get("reported_gap"), "t": raw["observation_t_s"], "candidate_available": candidate}


def _snapshot(outcome, backend):
    from .workflow import SolveSnapshot
    status = outcome["normalized_status"]
    status = {"timeout":"timelimit", "no_candidate":"unknown", "native_memory_limit":"memlimit"}.get(status, status)
    if status == "unknown":
        status = "loaded"
    raw = outcome["receipt"]
    runtime = None
    if backend != "highs":
        key = {"scip":"scip_solve_clock_s", "cp_sat":"solver_wall_time_s", "cbc":"wall_time_ms"}[backend]
        runtime = raw.get("native_queries", {}).get(key, {}).get("value")
        if runtime is not None and backend == "cbc":
            runtime /= 1000
    else:
        runtime = raw["metadata"].get("native_run_time_s")
    gap = outcome.get("source_gap")
    return SolveSnapshot(status=status, raw_status=outcome["native_status"], values=outcome["values"], objective=outcome["z"],
                         reported_objective=raw.get("reported_objective"), bound=outcome["bound"], gap=gap,
                         runtime_s=runtime, node_count=raw.get("node_count")).as_symbolic_mapping()


def _delivery(case, call, policy, outcome, *, fixture, _preserve_ownership=False, _run_source_diagnostics=True, _diagnostic_reason=None):
    from .capture import decode_source_solution
    from .verification import verify_source_solution
    from .ast_runtime import Limits
    from ....core.types import Observation, Solution, ExitStatus, ErrorType
    _require(_number(outcome["t"]) and outcome["t"] >= 0, "actual numerical time missing")
    started = time.perf_counter()
    values = outcome["values"]
    given_math = case._contract.get("comparison_scope") == "given-complete-math-v1"
    if given_math:
        from .comparison_math import check_primal
        primal = check_primal(case._ir, values, policy)
    else:
        primal = _check_primal(case._ir, values, policy)
    phases = {"independent_ir_check_s": time.perf_counter()-started}
    z = primal["objective"]
    native_z = outcome["z"]
    matches = (abs(z-native_z) <= policy.tol(z, native_z, objective=True)
               if z is not None and _number(native_z) else None)
    bound = outcome["bound"]
    if bound is not None and (_number(bound) is False or (z is not None and
            (bound-z if case._ir["objective"]["sense"] == "min" else z-bound) > policy.tol(z, bound, objective=True))):
        outcome["bound_validity"], bound = "inconsistent_with_candidate", None
    outcome["bound"] = bound
    gap_z = z if given_math else native_z
    gap = (float(abs(Fraction(str(gap_z))-Fraction(str(bound))) / max(1, abs(Fraction(str(gap_z)))))
           if _number(gap_z) and bound is not None else None)
    outcome["source_gap"] = gap
    decoded = {"complete": False, "unsupported": [{"capability": "candidate_not_verified"}]}
    source = {"status": "not_run", "feasible": None}
    snapshot_allowed = outcome["normalized_status"] not in {"unknown", "infeasible", "unbounded", "error", "loaded", "numeric"}
    if given_math:
        snapshot_allowed = outcome["normalized_status"] in {"optimal", "feasible", "timelimit", "iterationlimit", "solutionlimit",
            "userobjlimit", "interrupted", "memlimit", "memorylimit", "native_memory_limit", "gaplimit", "nodelimit",
            "totalnodelimit", "stallnodelimit", "bestsollimit", "restartlimit", "userinterrupt", "sollimit", "primallimit", "duallimit"}
    if given_math and not _run_source_diagnostics:
        _require(isinstance(_diagnostic_reason,str) and bool(_diagnostic_reason), "explicit source diagnostic omission reason required")
        decoded = {"complete": False, "unsupported": [{"capability": "explicit_protocol_not_run", "reason": _diagnostic_reason}]}
        source = {"status": "not_run", "feasible": None, "reason": _diagnostic_reason}
    if _run_source_diagnostics and outcome["candidate_available"] and primal["feasible"] and matches and snapshot_allowed:
        started = time.perf_counter()
        try:
            decoded = decode_source_solution(case._captured, values, _snapshot(outcome, call.backend_id)).to_dict()
        except BindingError:
            raise
        except Exception as exc:
            if not given_math:
                raise
            decoded = {"complete": False, "unsupported": [{"capability": "diagnostic_decode_exception", "exception_type": type(exc).__name__, "detail": str(exc)}]}
        phases["source_decode_s"] = time.perf_counter()-started
        if decoded["complete"]:
            started = time.perf_counter()
            try:
                source = verify_source_solution(case._checker, case._instance, decoded["solution"],
                    expected_source_sha256=hashlib.sha256(case._checker).hexdigest(), task_id=case._prep["source_task_id"],
                    raw_instance_bytes=case._raw_instance, limits=Limits(**case._contract["checker_limits"])).to_dict()
            except BindingError:
                raise
            except Exception as exc:
                if not given_math:
                    raise
                source = {"status": "diagnostic_exception", "feasible": None, "exception_type": type(exc).__name__, "detail": str(exc)}
            phases["original_source_checker_s"] = time.perf_counter()-started
    delivered = source.get("status") == "verified" and source.get("feasible") is True
    reported = (decoded.get("solution") or {}).get("objective_value")
    output_agrees = (_number(reported) and z is not None and abs(z-reported) <= policy.tol(z, reported, objective=True)
                     if decoded.get("complete") is True else None)
    source_z = source.get("objective")
    checker_agrees = (source_z is None or (_number(source_z) and z is not None and abs(z-source_z) <= policy.tol(z, source_z, objective=True))
                      if source.get("status") in {"verified", "rejected"} else None)
    if given_math:
        if reported is None:
            output_agrees = None
        if source_z is None:
            checker_agrees = None
    closure = case._contract.get("numeric_closure", {})
    numeric_closed = (closure.get("review_status") == "approved" and closure.get("numeric_spec_sha256") == policy.sha256
                      and closure.get("source_rule") == "original_checker_strict_unchanged")
    if given_math:
        from .comparison_math import numeric_closed as math_numeric_closed
        numeric_closed = math_numeric_closed(case, policy)
        if not numeric_closed:
            delivery_status = "pending"
        elif outcome["candidate_available"] and snapshot_allowed and primal["feasible"] and matches is True:
            delivery_status = "verified"
        else:
            delivery_status = "rejected" if outcome["candidate_available"] and (primal["feasible"] is False or matches is False) else "pending"
    elif not numeric_closed:
        delivery_status = "pending"
    elif not delivered or output_agrees is not True or checker_agrees is not True:
        confirmed_bad = (source.get("status") == "rejected" or
                         (outcome["candidate_available"] and primal["feasible"] is False) or
                         matches is False or output_agrees is False or checker_agrees is False)
        delivery_status = "rejected" if confirmed_bad else "pending"
    else:
        delivery_status = "verified" if numeric_closed else "pending"
    native_status = outcome["normalized_status"]
    normalized = {"timelimit":"timeout", "build_time_limit":"timeout", "gaplimit":"optimal", "memlimit":"memout",
                  "memorylimit":"memout", "native_memory_limit":"memout", "inforunbd":"unknown"}.get(native_status, native_status)
    try:
        status = ExitStatus(normalized)
    except ValueError:
        status = ExitStatus.FEASIBLE if outcome["candidate_available"] else ExitStatus.UNKNOWN
    if given_math and not snapshot_allowed and status is ExitStatus.FEASIBLE:
        status = ExitStatus.UNKNOWN
    visible_candidate = outcome["candidate_available"] and status in {ExitStatus.OPTIMAL, ExitStatus.FEASIBLE, ExitStatus.TIMEOUT, ExitStatus.MEMOUT}
    if given_math:
        visible_candidate = visible_candidate and snapshot_allowed
    if visible_candidate and status in {ExitStatus.TIMEOUT, ExitStatus.MEMOUT}:
        status = ExitStatus.FEASIBLE  # complete incumbent, raw interruption remains in native receipt
    delivered_z = z if given_math and visible_candidate else outcome["z"]
    solution = Solution(assignment={"values": values if _preserve_ownership else deepcopy(values)}, objective=delivered_z, status=status,
                        bound=bound, gap=gap) if visible_candidate else None
    observation = Observation(z=delivered_z if visible_candidate else None, g=gap if visible_candidate else None, t=outcome["t"],
        m=None, c=0., e=ErrorType.RUNTIME if status is ExitStatus.ERROR else ErrorType.TIMEOUT if status is ExitStatus.TIMEOUT else ErrorType.NONE,
        status=status, solution=solution,
        raw={"adapter_version": VERSION, "native_status": outcome["native_status"], "raw_native_gap": outcome["raw_gap"],
             "bound_validity": outcome["bound_validity"], "independent_optimality_verified": False,
             "memory_measurement": "pending_external_worker_peak_rss", "cost_measurement": "no model API called by adapter"})
    return {"scope": "fixture_only" if fixture else "owned_backend_result_unattested",
            "actual_native_execution_attested": False, "actual_native_call_count": None,
            "comparison_ready": False, "formal_ready_reason": "fixture_scope" if fixture else "driver_guard_nativeproof_acceptance_not_integrated",
            "delivery_status": delivery_status, "observation": observation,
            **({"evaluation_mode": "given-complete-math-v1", "primary_target": "published_complete_mathematical_model",
                "primary_model_contract_sha256": case._profile["primary_model_contract_sha256"],
                "diagnostics": {"source_original_verdict": source if _preserve_ownership else deepcopy(source), "source_decode": decoded if _preserve_ownership else deepcopy(decoded),
                    "source_question_agreement": deepcopy(case._contract["source_question_diagnostics"]),
                    "decoded_objective_matches": output_agrees, "checker_objective_matches": checker_agrees,
                    "paper_semantics_claimed": False}} if given_math else {}),
            "verification": {"ir_policy_verdict": primal, "source_decode": decoded, "source_original_verdict": source,
                "source_protocol_verdict": "diagnostic_only_original_rules_unchanged" if given_math else "closed_original_strict" if numeric_closed else "pending_numeric_profile",
                "native_source_objective_matches": matches, "decoded_objective_matches": output_agrees,
                "checker_objective_matches": checker_agrees, "numeric_policy_sha256": policy.sha256,
                "source_profile_sha256": case._profile_pin.sha256},
            "native_outcome": outcome, "source_rebuild_s": case._source_rebuild_s,
            "verification_phase_times_s": phases}


def normalize_fixture_result(case, call, numeric_contract, fixture_result, *, fixture_highs_status_codes=None):
    """Pure test-only path. Injected dictionaries never attest native execution."""
    _assert_case(case)
    call.validate(); numeric_contract.validate()
    result = _delivery(case, call, numeric_contract, _normalize(case, call.backend_id, fixture_result, fixture_highs_status_codes), fixture=True)
    result["binding"] = _binding(case, call)
    result["native_outcome_sha256"] = digest(_evidence_json(result["native_outcome"]))
    return result


def _binding(case, call):
    call_payload = {**vars(call), "code_pins": dict(call.code_pins), "native_pins": dict(call.native_pins)}
    return {**({"evaluation_mode": "given-complete-math-v1", "primary_model_contract_sha256": case._profile["primary_model_contract_sha256"]}
               if case._contract.get("comparison_scope") == "given-complete-math-v1" else {}),
            "call_id": call.call_id, "chain_id": call.chain_id, "call_spec_sha256": digest(call_payload),
            "case_identity": {k:case._prep[k] for k in ("source_dataset", "source_revision", "source_task_id", "source_instance_id")},
            "package_pin_sha256": case._package_pin.sha256, "source_profile_sha256": case._profile_pin.sha256,
            "semantic_contract_sha256": digest(case._contract), "execution_ir_sha256": case._ir_sha,
            "prepared_math_sha256": case._public_sha, "routing_view_sha256": digest(routing_view(case)),
            "raw_instance_sha256": hashlib.sha256(case._raw_instance).hexdigest(),
            "ordered_instance_sha256": case._captured.provenance["instance_ordered_payload_sha256"]}


def replay_delivery(case, call, numeric_contract, result):
    """Replay the exact returned vector; no numerical entry and no new claim."""
    _assert_case(case); call.validate(); numeric_contract.validate()
    _require(result["binding"] == _binding(case, call), "call/case replay binding changed")
    _require(result["native_outcome_sha256"] == digest(_evidence_json(result["native_outcome"])), "native outcome bytes changed")
    outcome = deepcopy(result["native_outcome"])
    replayed = _delivery(case, call, numeric_contract, outcome, fixture=result["scope"] == "fixture_only")
    if case._contract.get("comparison_scope") == "given-complete-math-v1":
        keys = ("ir_policy_verdict", "native_source_objective_matches", "numeric_policy_sha256", "source_profile_sha256")
        _require(digest({k:replayed["verification"][k] for k in keys}) == digest({k:result["verification"][k] for k in keys})
                 and replayed["delivery_status"] == result["delivery_status"], "primary complete-math replay differs")
        # Diagnostic instability remains evidence; it cannot invalidate the
        # independently replayed mathematical verdict or rewrite old evidence.
        return {**replayed["verification"], "diagnostic_replay": {
            "same": digest(_evidence_json(replayed["diagnostics"])) == digest(_evidence_json(result["diagnostics"])),
            "original": deepcopy(result["diagnostics"]), "replayed": deepcopy(replayed["diagnostics"])}}
    _require(digest(replayed["verification"]) == digest(result["verification"]), "source delivery replay differs")
    return replayed["verification"]


def execute_call(case, call, numeric_contract, *, artifacts: FileArtifacts):
    """One owned numerical entry; future worker must independently attest it."""
    _assert_case(case)
    call.validate(); numeric_contract.validate()
    _require(sys.platform == "linux" and os.environ.get("ORPICK_NATIVE_BUDGET") == "1", "production execution requires the external company v5 worker; use fixture normalization in local tests")
    closure = case._contract.get("numeric_closure", {})
    if case._contract.get("comparison_scope") == "given-complete-math-v1":
        from .comparison_math import numeric_closed as math_numeric_closed
        closed = math_numeric_closed(case, numeric_contract)
    else:
        closed = (closure.get("review_status") == "approved" and closure.get("numeric_spec_sha256") == numeric_contract.sha256
                  and closure.get("source_rule") == "original_checker_strict_unchanged")
    if not closed:
        return {"scope": "not_executed", "eligibility": Eligibility("pending", "source_numeric_profile_not_closed"),
                "observation": None, "comparison_ready": False}
    eligibility = preflight(case, call.backend_id)
    if eligibility.status != "applicable":
        return {"scope": "not_executed", "eligibility": eligibility, "observation": None, "comparison_ready": False}
    required = {"scip":"scip_backend.py", "highs":"highs_sparse.py", "cbc":"cbc_backend.py", "cp_sat":"cp_sat_backend.py"}[call.backend_id]
    _code_check(dict(call.code_pins), (*_CODE_REQUIRED, _PREFIX + required))
    _require(bool(call.native_pins), "frozen actual native file inventory required")
    for path, expected in call.native_pins.items():
        _require(Path(path).is_absolute() and file_sha(path) == expected, "frozen native binary differs")
    module_name, entry = _ENTRIES[call.backend_id]
    module = importlib.import_module("." + module_name, __package__)
    function = getattr(module, entry)
    _require(inspect.getmodule(function) is module and Path(function.__code__.co_filename).resolve() == Path(module.__file__).resolve(), "unowned numerical entry replacement")
    kwargs = {"time_limit_s": call.budget_s, "seed": call.seed, "relative_gap": call.relative_gap}
    status_codes = None
    if call.backend_id == "highs":
        from .native_runtime import import_highspy_isolated
        hs = import_highspy_isolated()
        native_module = importlib.import_module("highspy._core")
        names = {"kOptimal":"optimal", "kInfeasible":"infeasible", "kUnbounded":"unbounded", "kUnboundedOrInfeasible":"unknown",
                 "kTimeLimit":"timelimit", "kIterationLimit":"iterationlimit", "kSolutionLimit":"solutionlimit", "kObjectiveBound":"userobjlimit",
                 "kObjectiveTarget":"userobjlimit", "kInterrupt":"interrupted", "kMemoryLimit":"memlimit"}
        status_codes = {int(getattr(hs.HighsModelStatus, name)):value for name,value in names.items() if hasattr(hs.HighsModelStatus, name)}
        log = artifacts.root / call.call_id / "highs.log"
        kwargs["log_path"] = log
    else:
        native_module = importlib.import_module({"scip":"pyscipopt.scip", "cbc":"ortools.linear_solver._pywraplp", "cp_sat":"ortools.sat.python.cp_model_helper"}[call.backend_id])
        kwargs.update(memory_limit_mb=call.memory_mb, threads=call.threads)
    native_path = str(Path(native_module.__file__).resolve())
    _require(call.native_pins.get(native_path) == file_sha(native_path), "actual backend native module is not in frozen binary inventory")
    _loaded_code_check(call.code_pins)
    artifacts.reserve(call.call_id)
    # This wrapper boundary is not an Optimize/Solve-start attestation.
    raw = function(deepcopy(case._ir), **kwargs)
    receipt = raw.summary() if call.backend_id == "highs" else deepcopy(raw)
    raw_vector = None if call.backend_id != "highs" or raw.assignment is None else raw.assignment.tolist()
    native_artifact = artifacts.put(call.call_id, "native.json", {"receipt": receipt, "dense_values": raw_vector,
        "variable_order": [v["name"] for v in case._ir["variables"]], "binding": _binding(case, call)})
    outcome = _normalize(case, call.backend_id, raw, status_codes)
    result = _delivery(case, call, numeric_contract, outcome, fixture=False)
    result["native_artifact"], result["binding"] = native_artifact, _binding(case, call)
    result["native_outcome_sha256"] = digest(_evidence_json(result["native_outcome"]))
    _assert_case(case)
    return result
