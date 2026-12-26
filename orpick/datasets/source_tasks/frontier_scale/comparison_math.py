"""Explicit given-complete-math scope for the comparison adapter.

Only pure source reconstruction and full ordinary-linear validation live here.
An approved, byte-pinned completeness review is required separately.  Drafting a
profile, reconstructing a model or normalizing a fixture never attests a solve.
"""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
import gzip
import hashlib
import math
from pathlib import Path
import re
from types import MappingProxyType
import time

from . import comparison_adapter as A

MODE = "given-complete-math-v1"
PROFILE_SCHEMA = "frontier-given-complete-math-profile-v1"
ROW_POLICY = {
    "schema": "frontier-affine-row-normalization-v1",
    "activity": "sum(nonzero linear coefficient * raw candidate value)",
    "effective_rhs": "raw rhs - expression constant",
    "residual": "activity - effective_rhs; raw expression residual retained separately",
    "tolerance": "industrial feasibility_abs_tol + feasibility_rel_tol * max(abs(activity), abs(effective_rhs))",
    "arithmetic": "finite native numbers with streaming math.fsum; no candidate repair; overflow rejects",
    "invariance": "moving a constant between expression and rhs preserves activity and effective_rhs algebraically; equal finite normalized operands yield identical residual, tolerance and verdict",
    "diagnostics": "all variables/nonzeros/rows checked; fixed first 64 row/violation samples only; full vector and IR retained for any residual replay",
}
_REQUIRED = (*A._CODE_REQUIRED, *(A._PREFIX + n for n in ("comparison_math.py", "source_options.py", "reviewed_preprocessing.py", "release_contracts.py")))
_ASSERTIONS = ("published_complete_model", "single_static_model", "no_partial_master",
               "no_omitted_callback", "no_omitted_workflow", "no_external_constraints",
               "no_dimension_conflict", "no_input_dimension_cropping", "no_data_repair", "reconstruction_code_delta_reviewed")
_DIAGNOSTIC_RULES = {
    "source_original_verdict": "diagnostic_only_original_rules_unchanged",
    "source_decode": "diagnostic_only",
    "source_question_agreement": "diagnostic_only",
    "source_objective_agreement": "diagnostic_only",
    "paper_semantics_claimed": False,
}


def enabled(case):
    return case._contract.get("comparison_scope") == MODE


def numeric_closed(case, policy):
    return enabled(case) and case._contract.get("numeric_spec_sha256") == policy.sha256


def _pending(reason):
    return A.CaseLoadResult("pending", reason)


def _rebuild(prepared_root, package_manifest, asset_resolver, code_pins, private_source_root):
    started = time.perf_counter()
    root = Path(prepared_root).resolve(strict=True)
    prep = A._package(root, package_manifest)
    A._require(prep.get("source_dataset") == "FrontierOR" and prep.get("source_revision") == A.SOURCE_REVISION,
               "given-math release identity differs")
    task = prep["source_task_id"]
    A._require(isinstance(task, str) and task and A._relative("tasks/" + task).split("/") == ["tasks", task], "invalid task identity")
    pins = dict(code_pins)
    A._code_check(pins, _REQUIRED)
    code_delta = {}
    for name, expected in prep.get("implementation_sha256", {}).items():
        path = Path(__file__).parent / A._relative(name)
        relative = A._PREFIX + A._relative(name)
        current = A.file_sha(path) if path.is_file() else None
        if current is not None:
            A._require(pins.get(relative) == current, "reconstruction code is not in frozen closure: " + relative)
        if current != expected:
            code_delta[name] = {"preparation_sha256": expected, "reconstruction_sha256": current}
    if prep.get("construction_complete") is not True or prep.get("capture", {}).get("complete_static_model") is not True:
        return _pending("complete_static_preparation_required")
    original_review = prep["capture"].get("post_capture_review", {})
    if type(original_review.get("required")) is not bool:
        return _pending("post_capture_review_requirement_not_declared")
    original_options = prep.get("reviewed_source_options", {})
    provenance = prep["capture"].get("provenance", {})
    if (original_options.get("enable_reviewed_preprocessing_optimizers") or
            provenance.get("preprocessing_optimizer_calls") or provenance.get("preprocessing_optimizer_results")):
        return _pending("preprocessing_optimization_replay_and_cost_not_supported")
    names = prep["source_asset_sha256"]
    source_name, checker_name = f"tasks/{task}/gurobi_code.py", f"tasks/{task}/feasibility_check.py"
    inputs = [n for n in names if n.startswith(f"tasks/{task}/instance/") and n.endswith(".json")]
    A._require(source_name in names and checker_name in names and len(inputs) == 1, "exact source/checker/raw input pins required")
    assets = {}
    for name, expected in names.items():
        A._require(bool(A._SHA.fullmatch(expected)), "invalid source asset SHA")
        raw = asset_resolver(A._relative(name))
        A._require(type(raw) is bytes and hashlib.sha256(raw).hexdigest() == expected, "resolved source asset changed: " + name)
        assets[name] = raw
    instance = A._json(assets[inputs[0]])
    A._require(isinstance(instance, dict), "raw instance must be a JSON object")
    limits = deepcopy(prep["requested_capture_limits"])
    instance_id = prep["source_instance_id"]
    A._require(isinstance(instance_id, str) and (instance_id == "tiny" or re.fullmatch(r"large_[0-9]+", instance_id)), "unknown native instance identity")
    output_name = ("tiny_solution.json" if instance_id == "tiny" else
                   f"large_solution_{instance_id.split('_')[1]}.json")
    A._require(limits.get("bound_instance_path") == inputs[0] and limits.get("bound_output_path") == f"tasks/{task}/gurobi_solution/{output_name}",
               "original native producer paths required")
    from .source_options import source_capture_options, REVIEWED_SOURCE_SHA256
    if task in REVIEWED_SOURCE_SHA256 and private_source_root is None:
        return _pending("private_source_root_required_for_owned_source_options")
    if private_source_root is not None:
        private_source_root = Path(private_source_root).resolve(strict=True)
        for name, expected in names.items():
            path = private_source_root / A._relative(name)
            A._require(path.resolve().is_relative_to(private_source_root) and A.file_sha(path) == expected,
                       "private source root differs from frozen resolver")
    # The only capability factory is the owned registry, with optimizers disabled.
    row = {"source_task_id": task, "reference_ast": {"sha256": names[source_name]}}
    options = source_capture_options(row, private_source_root or root, limits=limits,
        context=original_options.get("declared_execution_context", "local"), enable_reviewed_preprocessing_optimizers=False)
    A._require(not options.capture_kwargs.get("preprocessing_optimizers"), "preprocessing optimizer not allowed")
    for name, expected in options.private_bindings.get("source_asset_sha256", {}).items():
        A._require(names.get(name) == expected, "source helper must be in exact preparation asset closure")
    A._require(set(names) == {source_name, checker_name, inputs[0]} | set(options.private_bindings.get("source_asset_sha256", {})),
               "undeclared or unsupported source helper assets")
    if original_options:
        A._require(original_options == options.private_bindings, "owned source options differ from preparation")
    from .capture import capture_model
    captured = capture_model(assets[source_name], instance, names[source_name], limits=deepcopy(options.limits), **options.capture_kwargs)
    if (not captured.complete or captured.unsupported or captured.capabilities.get("static_single_model") is not True or
            captured.capabilities.get("first_optimize_boundary") is not True or captured.provenance.get("preprocessing_optimizer_calls")):
        return _pending("complete_single_static_source_rebuild_required")
    ir = captured.model_ir
    try:
        A._plain_linear(ir)
    except ValueError:
        return _pending("ordinary_static_linear_full_ir_required")
    # Required formulation proofs are owned pure validators, never an injected
    # ready flag. Specialized nonlinear/max models were rejected before this.
    review = options.validate_capture(instance, captured)
    if original_review["required"] and review.get("required") is not True:
        return _pending("required_post_capture_proof_provider_missing")
    if review.get("required") is True and (review.get("status") != "passed" or review.get("validated") is not True):
        return _pending("required_post_capture_proof_not_passed")
    A._require(type(review.get("required")) is bool, "owned proof requirement must be explicit")
    elapsed = time.perf_counter() - started
    slots = [name for name in ("agent_input/model_ir.json.gz", "diagnostics/model_ir.json.gz") if (root/name).is_file()]
    A._require(len(slots) == 1, "exactly one fixed prepared math slot required")
    with gzip.open(root/slots[0], "rb") as stream:
        stored = A._json(stream.read())
    A._require(A.digest({k:v for k,v in ir.items() if k in A._MATH_KEYS}) == A.digest(stored), "rebuilt complete IR differs from prepared mathematical projection")
    for key in ("instance_semantic_payload_sha256", "instance_ordered_payload_sha256"):
        A._require(captured.provenance[key] == provenance[key], "raw/ordered reconstruction differs")
    source_bindings = {"source_revision": prep["source_revision"], "source_task_id": task,
        "source_instance_id": instance_id, "source_asset_sha256": deepcopy(names),
        "raw_instance_sha256": hashlib.sha256(assets[inputs[0]]).hexdigest(),
        "ordered_instance_sha256": captured.provenance["instance_ordered_payload_sha256"],
        "semantic_instance_sha256": captured.provenance["instance_semantic_payload_sha256"],
        "producer_paths": {k:limits[k] for k in ("bound_instance_path", "bound_output_path")},
        "capture_limits_sha256": A.digest(limits), "owned_source_options": deepcopy(options.private_bindings),
        "original_post_capture_review": deepcopy(original_review), "current_post_capture_review": deepcopy(review)}
    return dict(root=root, prep=prep, assets=assets, source_name=source_name, checker_name=checker_name,
                input_name=inputs[0], instance=instance, captured=captured, ir=ir, stored=stored,
                slots=slots, pins=pins, elapsed=elapsed, source_bindings=source_bindings, code_delta=code_delta)


def _contract(state, package_manifest, policy):
    return {"schema": "frontier-primary-complete-math-contract-v1", "comparison_scope": MODE,
        "primary_target": "published_complete_mathematical_model", "representation": "identity",
        "model_kind": "ordinary_static_linear", "paper_semantics_claimed": False,
        "package_pin_sha256": package_manifest.sha256,
        "preparation_sha256": A.file_sha(state["root"] / "PREPARATION.json"),
        "preparation_implementation_sha256": deepcopy(state["prep"].get("implementation_sha256", {})),
        "preparation_to_reconstruction_code_delta": deepcopy(state["code_delta"]),
        "source_bindings": state["source_bindings"], "code_pins": deepcopy(state["pins"]),
        "execution_ir_sha256": A.digest(state["ir"]), "public_math_sha256": A.digest(state["stored"]),
        "prepared_math_slot": state["slots"][0], "numeric_spec_sha256": policy.sha256,
        "row_policy": deepcopy(ROW_POLICY), "diagnostic_semantics": deepcopy(_DIAGNOSTIC_RULES)}


def draft_profile(prepared_root, *, package_manifest, asset_resolver, code_pins, numeric_contract, checker_limits, private_source_root=None):
    """Pure rebuild -> review-pending proposal; never an approved admission."""
    numeric_contract.validate()
    from .ast_runtime import Limits
    A._require(isinstance(checker_limits, dict) and bool(checker_limits), "explicit diagnostic checker limits required")
    Limits(**checker_limits)
    state = _rebuild(prepared_root, package_manifest, asset_resolver, code_pins, private_source_root)
    if isinstance(state, A.CaseLoadResult):
        return {"status": "pending", "reason_code": state.reason_code, "comparison_ready": False}
    contract = _contract(state, package_manifest, numeric_contract)
    return {"schema": PROFILE_SCHEMA, "evaluation_mode": MODE, "review_status": "pending",
        "primary_model_contract": contract, "primary_model_contract_sha256": A.digest(contract),
        "source_question_diagnostics": {"agreement": "unknown", "note": "Review required; the paper question is not certified by mathematical capture", "known_paper_semantics": [], "not_certified": []},
        "checker_limits": deepcopy(checker_limits), "completeness_review": None, "comparison_ready": False}


def _review(profile_pin, profile):
    item = profile.get("completeness_review")
    if not isinstance(item, dict) or not {"path", "sha256"} <= set(item):
        return False
    path = Path(profile_pin.path).parent / A._relative(item["path"])
    A._require(path.resolve().is_relative_to(Path(profile_pin.path).parent.resolve()), "completeness review escaped profile folder")
    review = A.PinnedJSON(path, item["sha256"]).read()
    A._require(review.get("schema") == "frontier-given-math-completeness-review-v1" and
        review.get("primary_model_contract_sha256") == profile["primary_model_contract_sha256"], "completeness review binding differs")
    return (review.get("review_status") == "approved" and isinstance(review.get("reviewer"), str) and bool(review["reviewer"].strip()) and
            all(review.get("assertions", {}).get(k) is True for k in _ASSERTIONS))


def load(prepared_root, *, package_manifest, source_profile, asset_resolver, code_pins, numeric_contract, private_source_root=None):
    if source_profile is None:
        return _pending("given_complete_math_profile_required")
    if numeric_contract is None:
        return _pending("explicit_industrial_numeric_contract_required")
    numeric_contract.validate()
    profile = source_profile.read()
    A._require(profile.get("schema") == PROFILE_SCHEMA and profile.get("evaluation_mode") == MODE, "given-complete-math opt-in/profile mismatch")
    if profile.get("review_status") != "approved" or not _review(source_profile, profile):
        return _pending("complete_math_profile_or_independent_review_not_approved")
    diagnostics = profile.get("source_question_diagnostics", {})
    A._require(diagnostics.get("agreement") in ("unknown", "different", "reviewed_equivalent") and
               isinstance(diagnostics.get("note"), str) and bool(diagnostics["note"].strip()), "explicit question diagnostics required")
    from .ast_runtime import Limits
    A._require(isinstance(profile.get("checker_limits"), dict) and bool(profile["checker_limits"]), "explicit diagnostic checker limits required")
    Limits(**profile["checker_limits"])
    state = _rebuild(prepared_root, package_manifest, asset_resolver, code_pins, private_source_root)
    if isinstance(state, A.CaseLoadResult):
        return state
    if state["prep"]["source_task_id"] in ("byeon2022", "li2020"):
        A._require(diagnostics["agreement"] == "different" and "bilevel" in diagnostics.get("known_paper_semantics", []) and
                   "lower_level_optimality" in diagnostics.get("not_certified", []), "released single-level math does not certify original bilevel semantics")
    contract = _contract(state, package_manifest, numeric_contract)
    A._require(profile.get("primary_model_contract") == contract and profile.get("primary_model_contract_sha256") == A.digest(contract), "primary published-complete-math contract differs from reconstruction")
    private_contract = {**contract, "checker_limits": deepcopy(profile["checker_limits"]),
                        "source_question_diagnostics": deepcopy(diagnostics)}
    case = A.BoundCase(state["root"], package_manifest, source_profile, asset_resolver, deepcopy(state["prep"]), deepcopy(profile), private_contract,
        state["assets"][state["source_name"]], state["assets"][state["checker_name"]], state["assets"][state["input_name"]],
        state["instance"], state["captured"], state["ir"], A.digest(state["ir"]), A.digest(state["stored"]), MappingProxyType(state["pins"]), state["elapsed"])
    return A.CaseLoadResult("bound", None, case)


def assert_profile(case, profile):
    A._code_check(case._code_pins, _REQUIRED)
    A._require(_review(case._profile_pin, profile), "independent completeness review changed")
    expected = {**profile["primary_model_contract"], "checker_limits": profile["checker_limits"],
                "source_question_diagnostics": profile["source_question_diagnostics"]}
    A._require(expected == case._contract and A.digest(profile["primary_model_contract"]) == profile["primary_model_contract_sha256"], "private given-math contract changed")


def check_primal(ir, values, policy):
    """Full raw vector check; only this opt-in scope uses affine row scaling."""
    if not isinstance(values, Mapping) or len(values) != len(ir["variables"]) or any(v["name"] not in values for v in ir["variables"]) or not all(A._number(x) for x in values.values()):
        return {"feasible": False, "objective": None, "violations": ["exact finite complete canonical vector required"], "row_policy": deepcopy(ROW_POLICY)}
    errors, rows, violation_count = [], [], 0
    p = policy.spec["matrix_and_source_arithmetic"]
    def bad(message):
        nonlocal violation_count
        violation_count += 1
        if len(errors) < 64: errors.append(message)
    def finite(value):
        if not A._number(value): raise ValueError("nonfinite affine activity")
        return value
    def sum_finite(terms):
        return finite(math.fsum(finite(value) for value in terms))
    for v in ir["variables"]:
        x = values[v["name"]]
        for key, sign in (("lb", -1), ("ub", 1)):
            if v[key] is not None:
                bound = v[key]
                if sign*(x-bound) > policy.tol(x, bound): bad("bound:" + v["name"])
        if v["type"] != "continuous" and abs(x-round(x)) > p["integrality_abs_tol"]:
            bad("integrality:" + v["name"])
    def activity(expression):
        return sum_finite(c*values[n] for n,c in expression.get("linear", {}).items() if c != 0)
    for row in ir["constraints"]:
        e = row["expression"]
        try:
            linear, constant, rhs = activity(e), e.get("constant", 0), row["rhs"]
            effective_rhs = sum_finite((rhs,-constant))
            residual = sum_finite((linear,-effective_rhs))
            raw_lhs = sum_finite((linear,constant))
            raw_residual = sum_finite((linear,constant,-rhs))
            violation = abs(residual) if row["sense"] == "==" else residual if row["sense"] == "<=" else -residual
            threshold = finite(policy.tol(linear, effective_rhs))
            if violation > threshold: bad("row:" + row["name"])
            if len(rows) < 64:
                rows.append({"name": row["name"], "linear_activity": linear, "effective_rhs": effective_rhs,
                    "raw_lhs": raw_lhs, "raw_rhs": rhs, "raw_residual": raw_residual,
                    "normalized_residual": residual, "tolerance": threshold, "satisfied": violation <= threshold})
        except (ValueError, OverflowError):
            bad("nonfinite_row:" + row["name"])
            if len(rows) < 64:
                rows.append({"name": row["name"], "satisfied": False, "numeric_error": "nonfinite affine activity or residual"})
    try:
        expression = ir["objective"]["expression"]
        z = sum_finite((activity(expression),expression.get("constant",0)))
    except (ValueError, OverflowError):
        z = None
        bad("nonfinite_objective")
    return {"feasible": violation_count == 0, "objective": z, "violations": errors, "violation_count": violation_count,
            "numeric_policy_sha256": policy.sha256, "row_policy": deepcopy(ROW_POLICY), "rows": rows,
            "row_checks": {"checked_count": len(ir["constraints"]), "sample_limit": 64,
                "sample_selection": "fixed IR order; first 64 row diagnostics", "inline_complete": len(ir["constraints"]) <= len(rows),
                "all_rows_checked": True, "residual_replay_inputs": "immutable full raw vector and execution IR"}}
