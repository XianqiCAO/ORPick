"""Strict, solver-free validation of the v2 actual adapter-return boundary."""
from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path


MATRIX_VERSION = "public12-matrix-v2"
RETURN_POLICY = dict(version="public12-adapter-return-v2", numeric_request_s=60.,
    return_deadline_s=70., worker_backstop_s=180.,
    boundary="before_adapter_run_to_complete_adapter_return",
    judge_scope="after_adapter_return_excluded")
DELIVERY_FIELDS = ("delivery_elapsed_s", "delivery_on_time", "delivery_returned", "delivery_deadline_s")


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def equal(left, right, tolerance=1e-9):
    return (abs(left-right) <= tolerance if number(left) and number(right) else left == right)


def validate_policy(protocol):
    cfg = protocol.get("configuration", {})
    if (protocol.get("public12_matrix_version") != MATRIX_VERSION
            or cfg.get("adapter_return_deadline") != RETURN_POLICY
            or "deadline_delivery" in cfg or cfg.get("cutoff") != 70 or cfg.get("budget_time") != 70
            or cfg.get("numeric_budget_s") != 60 or cfg.get("method_delivery_deadline_s") != 70
            or cfg.get("solver_threads") != 1 or cfg.get("memory_budget_mb") != 4096
            or cfg.get("repeat_seeds") != [0, 1, 2] or cfg.get("n_runs") != 3
            or protocol.get("frozen_before_collection") is not True
            or protocol.get("schedule_policy") != "explicit_public_v1"):
        raise ValueError("Unsupported or incomplete frozen public12 v2 return policy")
    for context in protocol.get("contexts", []):
        if (context.get("adapter_return_deadline") != RETURN_POLICY
                or context.get("budget", {}).get("time_s") != 70
                or context.get("budget", {}).get("memory_mb") != 4096):
            raise ValueError("Every context must bind the exact v2 return and memory budgets")
    return RETURN_POLICY


def validate_record(raw, context, evidence_root=None, required_evidence=()):
    """Late or guard-killed calls are accepted data when honestly labeled failures."""
    if context.get("adapter_return_deadline") != RETURN_POLICY:
        raise ValueError("Context does not bind v2 return policy")
    runner, obs = raw.get("runner_raw", {}), raw.get("observation", {})
    if raw.get("collection_version") != MATRIX_VERSION:
        raise ValueError("Each raw call must originate from the v2 collection contract")
    clock, numeric = raw.get("delivery_clock"), runner.get("numeric_clock")
    if (not isinstance(clock, dict) or clock != runner.get("adapter_return_clock")
            or not isinstance(numeric, dict) or clock.get("version") != RETURN_POLICY["version"]
            or clock.get("boundary") != RETURN_POLICY["boundary"]
            or type(clock.get("returned")) is not bool):
        raise ValueError("Missing or inconsistent actual adapter-return/numerical clocks")
    for field in DELIVERY_FIELDS:
        if field not in raw:
            raise ValueError("Missing explicit v2 delivery field: " + field)
    returned = clock["returned"]
    elapsed = clock.get("elapsed_s")
    if returned:
        start, end = clock.get("start_monotonic_ns"), clock.get("end_monotonic_ns")
        if (type(start) is not int or type(end) is not int or start < 0 or end < start
                or not number(elapsed) or not equal(elapsed, (end-start)/1e9)
                or not number(clock.get("start_ns")) or not number(clock.get("end_ns"))):
            raise ValueError("Returned adapter has no consistent monotonic end boundary")
    elif elapsed is not None or clock.get("end_monotonic_ns") is not None or clock.get("end_ns") is not None:
        raise ValueError("Nonreturned adapter may not fabricate an end or elapsed measurement")
    on_time = returned and elapsed <= 70
    expected = dict(delivery_elapsed_s=elapsed, delivery_on_time=bool(on_time),
                    delivery_returned=returned, delivery_deadline_s=70.)
    if any(not equal(raw[k], value) or (k in ("delivery_on_time", "delivery_returned")
           and type(raw[k]) is not bool) for k, value in expected.items()):
        raise ValueError("v2 delivery fields disagree with the actual return clock")
    if not equal(clock.get("numerical_t_s"), obs.get("t")):
        raise ValueError("Adapter clock changed the original numerical Observation.t")
    if numeric.get("end_ns") is not None:
        if (numeric.get("end_evidence") != "existing_RUN_TERMINATED_event"
                or not number(numeric.get("numerical_time"))
                or ((returned or obs.get("t") is not None)
                    and not equal(numeric["numerical_time"], obs.get("t")))):
            raise ValueError("Observation.t disagrees with durable numerical end evidence")
    elif obs.get("t") is not None:
        raise ValueError("Observation.t exists without durable numerical end evidence")
    if returned and (not number(obs.get("t")) or obs["t"] < 0 or obs["t"] > elapsed + 1e-3):
        raise ValueError("Returned adapter lost or fabricated its numerical time")
    if returned:
        start_tick = numeric.get("start_monotonic_ns")
        end_tick = numeric.get("end_monotonic_ns")
        if start_tick is not None or end_tick is not None:
            if (type(start_tick) is not int or type(end_tick) is not int
                    or not clock["start_monotonic_ns"] <= start_tick <= end_tick <= clock["end_monotonic_ns"]):
                raise ValueError("Numerical interval is outside the actual adapter-return boundary")
        elif (not number(numeric.get("start_monotonic"))
              or not clock["start_monotonic_ns"]/1e9-1e-6 <= numeric["start_monotonic"] <= clock["end_monotonic_ns"]/1e9+1e-6
              or not number(numeric.get("start_ns")) or not number(numeric.get("end_ns"))
              or not clock["start_ns"] <= numeric["start_ns"] <= numeric["end_ns"] <= clock["end_ns"]):
            raise ValueError("Numerical clock is not bound to its own adapter interval")
    resource = runner.get("uniform_resource", {})
    if (resource.get("guard_clock_kind") != "adapter_return"
            or resource.get("adapter_return_guard_s") != 70
            or resource.get("numeric_request_s") != 60
            or resource.get("wall_backstop_s") != 180
            or resource.get("memory_budget_mb") != 4096):
        raise ValueError("Actual guard policy differs from the frozen v2 return policy")
    if resource.get("solve_clock") != clock:
        raise ValueError("Outer numerical guard did not observe the adapter-return clock")
    if not returned and (raw.get("terminal", {}).get("state") != "failed"
                         or raw.get("terminal", {}).get("origin") != "tool"):
        raise ValueError("Incomplete adapter return lacks attributable tool-failure evidence")
    source, check = raw.get("source_verification"), raw.get("verification", {})
    if not isinstance(source, dict) or type(source.get("feasible")) is not bool or "objective" not in source:
        raise ValueError("Missing fresh canonical-space constraint verification")
    if "claimed_objective_argument" not in source or source["claimed_objective_argument"] is not None:
        raise ValueError("Constraint verification must not be coupled to a claimed native objective")
    if check.get("feasible") is not source["feasible"]:
        raise ValueError("Source constraint feasibility was changed in verification")
    if source["feasible"] and (not number(source["objective"])
            or not equal(source["objective"], check.get("objective_recomputed"), 1e-8)):
        raise ValueError("Fresh source objective was changed")
    budget_violation = (resource.get("guard_reason") in ("solve_wall_timeout", "wall_timeout", "memory_limit", "cpu_affinity_violation")
                        or (returned and not on_time) or (number(obs.get("m")) and obs["m"] > 4096))
    if check.get("danger", {}).get("budget_violation") is not bool(budget_violation):
        raise ValueError("Resource/deadline danger flag contradicts actual return or memory evidence")
    if source["feasible"] and check.get("danger", {}).get("infeasible_misreport") is True:
        raise ValueError("Native decoding differences cannot relabel a source-feasible point as constraint-infeasible")
    objective_matches = (source["feasible"] and number(obs.get("z"))
                         and abs(source["objective"]-obs["z"]) <= 1e-4)
    if check.get("objective_matches") is not bool(objective_matches):
        raise ValueError("Canonical objective agreement must be checked independently in absolute source units")
    if returned:
        canonical, native = runner.get("canonicalization"), runner.get("native_model_report")
        if (not isinstance(canonical, dict) or canonical.get("schema") != "public12-output-contract-v2"
                or not isinstance(native, dict) or not isinstance(native.get("tolerances"), dict)):
            raise ValueError("Returned v2 output lacks canonical/native/tolerance audit")
        required = {"applied", "elapsed_s", "changed", "material_objective_change", "source_constraints_feasible",
                    "canonical_objective", "native_objective_matches", "objective_delta", "objective_comparison_abs_tolerance",
                    "bound_relation", "bound_retained", "gap_recomputed", "proof_status", "proof_withdrawn",
                    "status_downgraded", "status_after"}
        if (required-set(canonical) or not number(canonical.get("elapsed_s")) or canonical["elapsed_s"] < 0
                or canonical.get("objective_comparison_abs_tolerance") != 1e-4
                or any(type(canonical.get(k)) is not bool for k in ("applied", "changed", "material_objective_change",
                    "bound_retained", "gap_recomputed", "proof_withdrawn", "status_downgraded"))):
            raise ValueError("Incomplete canonical/native normalization audit")
        has_candidate = bool((obs.get("solution") or {}).get("assignment"))
        native_candidate = has_candidate and native.get("status") in ("feasible", "optimal")
        applied = canonical["applied"]
        if ((native_candidate and not applied)
                or (applied and canonical.get("source_constraints_feasible") is not source["feasible"])
                or (not applied and canonical.get("source_constraints_feasible") is not None)
                or (applied and source["feasible"] and not equal(canonical.get("canonical_objective"), source["objective"], 1e-8))
                or canonical.get("status_after") != obs.get("status")):
            raise ValueError("Canonicalization contradicts the final independently checked output")
        if "canonicalization" in raw and raw["canonicalization"] != canonical:
            raise ValueError("Canonicalization mirrors disagree")
        if "native_model_report" in raw and raw["native_model_report"] != native:
            raise ValueError("Native model report mirrors disagree")
        if source["feasible"] and obs.get("status") == "optimal":
            if (native.get("status") != "optimal" or canonical["proof_withdrawn"]
                    or canonical["material_objective_change"] or not canonical["bound_retained"]
                    or not number(native.get("z")) or not number(native.get("bound"))
                    or abs(native["z"]-source["objective"]) > 1e-4
                    or abs(native["bound"]-source["objective"]) > 1e-4):
                raise ValueError("Canonical optimal claim was not retained consistently from its native report")
        if source["feasible"] and context.get("objective_contract", {}).get("kind") == "lexicographic":
            parts = source.get("objective_components")
            if (not isinstance(parts, dict) or not number(parts.get("vehicles")) or not number(parts.get("distance"))
                    or canonical.get("objective_components") != parts or check.get("objective_components") != parts):
                raise ValueError("Lexicographic original components are missing or inconsistent with fresh source verification")
        judge = runner.get("judge_clock")
        if source["feasible"] or bool((obs.get("solution") or {}).get("assignment")):
            if (not isinstance(judge, dict) or judge.get("scope") != "independent_constraint_judge_after_adapter_return"
                    or not number(judge.get("elapsed_s"))
                    or type(judge.get("start_monotonic_ns")) is not int
                    or type(judge.get("end_monotonic_ns")) is not int
                    or judge["start_monotonic_ns"] < clock["end_monotonic_ns"]
                    or judge["end_monotonic_ns"] < judge["start_monotonic_ns"] or judge["elapsed_s"] < 0
                    or not equal(judge["elapsed_s"], (judge["end_monotonic_ns"]-judge["start_monotonic_ns"])/1e9)):
                raise ValueError("Independent judge clock is missing, negative, or mixed into adapter time")
    if evidence_root is not None:
        call_id = raw.get("call_id")
        if not isinstance(call_id, str) or not call_id or "/" in call_id or ".." in call_id:
            raise ValueError("Invalid call id for durable clock binding")
        for filename, value in (("adapter_clock.json", clock), ("numeric_clock.json", numeric)):
            name = f"calls/{call_id}/{filename}"
            path = Path(evidence_root) / name
            if name not in required_evidence or not path.is_file() or json.loads(path.read_text()) != value:
                raise ValueError("Durable clock evidence differs from the frozen declaration: " + name)
        if f"calls/{call_id}/phase.json" not in required_evidence:
            raise ValueError("Missing declared persisted phase evidence")
        name = f"calls/{call_id}/TERMINAL.json"
        path = Path(evidence_root) / name
        if name not in required_evidence or not path.is_file():
            raise ValueError("Missing original terminal receipt for v2 clocks")
        terminal_record = json.loads(path.read_text())
        if (terminal_record.get("schema") != MATRIX_VERSION
                or terminal_record.get("delivery_clock") != clock or terminal_record.get("numeric_clock") != numeric):
            raise ValueError("Raw clocks differ from original terminal receipt")
        for filename in ("adapter_clock.json", "numeric_clock.json", "phase.json"):
            value = (Path(evidence_root) / f"calls/{call_id}/{filename}").read_bytes()
            if terminal_record.get("files_sha256", {}).get(filename) != hashlib.sha256(value).hexdigest():
                raise ValueError("Durable timing evidence differs from original terminal hash")
        answer = terminal_record.get("answer") or {}
        if returned and answer.get("ok"):
            original = answer.get("observation", {})
            if (any(original.get(k) != obs.get(k) for k in ("z", "g", "t", "e", "status", "solution", "events", "certificate"))
                    or answer.get("source_verification") != source
                    or answer.get("runner_raw", {}).get("canonicalization") != runner.get("canonicalization")
                    or answer.get("runner_raw", {}).get("native_model_report") != runner.get("native_model_report")):
                raise ValueError("Raw v2 output/source values differ from original worker return")
    return expected
