"""Version-bound admission of complete experiment batches; never executes a solver.

Collection completion, data acceptance and task success are distinct.  A complete
tool failure is an observation, while a missing or unattributable call blocks the
whole batch.  Receipts are evidence indexes, not signatures or scientific claims.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import tempfile
from typing import Any
from urllib.parse import quote

ACCEPTANCE_VERSION = "batch-acceptance-v1"
RECEIPT = "acceptance.json"
_STATUSES = {"optimal", "feasible", "infeasible", "unbounded", "timeout", "memout", "error", "unknown"}
_DANGERS = {"danger_semantic": "semantic_error", "danger_infeasible_misreport": "infeasible_misreport",
            "danger_budget": "budget_violation", "danger_false_optimal": "false_optimal"}


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest(root: Path) -> dict[str, str]:
    # All JSON evidence is bound, including added files and infrastructure state.
    # Pickles are not consumed. The receipt itself cannot be part of its own hash.
    result = {}
    protocol_path = root / "protocol.json"
    protocol = _read(protocol_path) if protocol_path.is_file() else {}
    declared = protocol.get("required_evidence", []) if isinstance(protocol, dict) else []
    for name in declared:
        if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid required evidence path: {name!r}")
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError(f"Evidence paths must not contain symlinks: {rel}")
        if rel == RECEIPT:
            continue
        evidence_dir = path.relative_to(root).parts[0] in ("raw", "rows", "environment", "state")
        if path.suffix not in (".json", ".jsonl", ".csv") and rel not in declared and not evidence_dir:
            continue
        if path.is_file():
            result[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _issue(report: dict, code: str, detail: str, *, pending=False, **fields) -> None:
    report["issues"].append({"code": code, "detail": detail,
                             "severity": "pending" if pending else "error", **fields})


def _finish(report: dict) -> dict:
    report["accepted"] = not report["issues"]
    report["status"] = ("accepted" if report["accepted"] else
                        "rejected" if any(i["severity"] == "error" for i in report["issues"]) else "pending")
    return report


def _report(root: Path, kind="dataset") -> dict:
    return {"acceptance_version": ACCEPTANCE_VERSION, "kind": kind,
            "batch_dir": str(root), "checked_at": datetime.now(timezone.utc).isoformat(),
            "accepted": False, "status": "pending", "issues": [], "counts": {},
            "files_sha256": {}, "data_version": None,
            "meaning": "Complete traceable data; tool success is evaluated separately"}


def _identity(item: Any) -> tuple[int, str, str, int]:
    if isinstance(item, dict):
        values = (item["context_index"], item["instance_uid"], item["recipe"],
                  item.get("solver_seed", item.get("run_index")))
    elif isinstance(item, (list, tuple)) and len(item) == 4:
        values = tuple(item)
    else:
        raise ValueError("Schedule entries must identify context, instance, recipe and repeated run")
    ci, uid, recipe, seed = values
    if (not isinstance(ci, int) or isinstance(ci, bool) or ci < 0 or
            not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 or
            not isinstance(uid, str) or not uid or not isinstance(recipe, str) or not recipe):
        raise ValueError(f"Invalid run identity: {values!r}")
    return ci, uid, recipe, seed


def _instance_uid(inst: dict) -> str:
    """Reconstruct source identities without running an adapter or trusting a UID field.

    Source-task instances deliberately keep their native size and seed. Their
    dataset/revision/task/instance identity distinguishes same-size source cases.
    Native public-source families can opt in explicitly through
    meta.public_source_identity without changing their source seed or semantics.
    Historical families without this metadata retain family/template/size/seed.
    """
    if inst.get("family") != "source_task_mip":
        meta = inst.get("meta", {})
        if isinstance(meta, dict) and "public_source_identity" in meta:
            source = meta["public_source_identity"]
            if not isinstance(source, dict):
                raise ValueError("Public-source frozen input needs a public_source_identity object")
            fields = [inst.get("family"), inst.get("template")]
            fields.extend(source.get(key) for key in (
                "source_dataset", "source_revision", "source_task_id", "source_instance_id"))
            if any(not isinstance(value, str) or not value.strip() for value in fields):
                raise ValueError("Public-source frozen input has an incomplete source identity")
            return "public_source/" + "/".join(quote(value, safe="") for value in fields)
        return f"{inst.get('family')}/{inst.get('template')}/n{inst.get('size')}/s{inst.get('seed')}"
    source = inst.get("meta", {}).get("source_task")
    if not isinstance(source, dict):
        raise ValueError("Source-task frozen input needs meta.source_task identity")
    fields = [source.get(key) for key in ("source_dataset", "source_revision", "source_task_id")]
    fields.append(source.get("source_instance_id", source.get("source_task_id")))
    if any(not isinstance(value, str) or not value for value in fields):
        raise ValueError("Source-task frozen input has an incomplete source identity")
    return "source_task_mip/" + "/".join(quote(value, safe="") for value in fields)


def _plan(protocol: dict) -> list[tuple]:
    schedule = protocol.get("schedule")
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("A frozen, nonempty protocol.schedule is required; observed rows are not a plan")
    plan = [_identity(item) for item in schedule]
    if "selected_schedule" in protocol:
        selected = [_identity(item) for item in protocol["selected_schedule"]]
        indices = protocol.get("selected_context_indices")
        if not isinstance(indices, list) or selected != [c for c in plan if c[0] in indices]:
            raise ValueError("selected_schedule differs from the explicitly frozen context selection")
        return selected
    return plan


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _equal(left, right) -> bool:
    if _number(left) and _number(right):
        return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-10)
    return left == right


def _load(root: Path, name: str, report: dict, *, required=True):
    path = root / name
    if not path.is_file():
        if required:
            _issue(report, "missing_evidence", f"Missing {name}", pending=True)
        return None
    try:
        return _read(path)
    except (ValueError, OSError) as exc:
        _issue(report, "invalid_json", f"{name}: {exc}")
        return None


def _rows(root: Path, report: dict) -> tuple[list[dict], list[dict]]:
    matrix = _load(root, "matrix.json", report)
    if not isinstance(matrix, list):
        if matrix is not None:
            _issue(report, "invalid_matrix", "matrix.json must be a list")
        matrix = []
    rows = []
    for path in sorted((root / "rows").glob("*.json")):
        value = _load(root, path.relative_to(root).as_posix(), report)
        if isinstance(value, dict):
            rows.append(value)
        elif isinstance(value, list) and all(isinstance(r, dict) for r in value):
            rows.extend(value)
        elif value is not None:
            _issue(report, "invalid_rows", f"Invalid row evidence in {path.name}")
    if not all(isinstance(row, dict) for row in matrix):
        _issue(report, "invalid_matrix", "Every matrix entry must be an object")
        matrix = []
    return matrix, rows


def _pair(row):
    return row.get("instance_uid"), row.get("recipe")


def _recipe_core(recipe: dict) -> dict:
    return {k: recipe.get(k) for k in ("name", "formulation", "solver", "version", "config", "verifier")}


def _explicit_public_plan(root: Path, protocol: dict, instance_rows: list,
                          recipe_map: dict, report: dict) -> list[tuple]:
    """Validate source-bound menus and explicit repeats without executing adapters.

    The collector freezes the independent applicability manifest before calls.
    This audit binds it to instances and checks its complete declared recipe pool;
    it does not infer applicability from whichever runs happened to finish.
    """
    def reject(detail):
        _issue(report, "invalid_public_schedule", detail)

    if protocol.get("frozen_before_collection") is not True:
        reject("Explicit public menus must be frozen before collection")
    if "selected_schedule" in protocol or "selected_context_indices" in protocol:
        reject("Explicit public batches must admit their full frozen context universe")
    seeds = protocol.get("configuration", {}).get("repeat_seeds")
    if (not isinstance(seeds, list) or not seeds or
            any(not isinstance(s, int) or isinstance(s, bool) or s < 0 for s in seeds) or
            len(set(seeds)) != len(seeds)):
        reject("configuration.repeat_seeds must be a nonempty unique list of nonnegative integers")
        return []
    n_runs = protocol.get("configuration", {}).get("n_runs")
    if n_runs is not None and (isinstance(n_runs, bool) or n_runs != len(seeds)):
        reject("configuration.n_runs differs from repeat_seeds")
    binding = protocol.get("applicability_manifest")
    if not isinstance(binding, dict):
        reject("A frozen applicability_manifest path and sha256 are required")
        return []
    name, expected_hash = binding.get("path"), binding.get("sha256")
    if (not isinstance(name, str) or not name or Path(name).is_absolute() or
            ".." in Path(name).parts or Path(name).suffix != ".json"):
        reject("applicability_manifest.path must be a relative JSON evidence path")
        return []
    if (not isinstance(expected_hash, str) or len(expected_hash) != 64 or
            any(c not in "0123456789abcdef" for c in expected_hash)):
        reject("applicability_manifest.sha256 must be a SHA256 hex digest")
        return []
    manifest = _load(root, name, report)
    if not isinstance(manifest, dict):
        reject("Applicability manifest must be an object")
        return []
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected_hash:
        reject("Applicability manifest bytes differ from the frozen hash")
    if manifest.get("schema_version") != "public-applicability-v1":
        reject("Unsupported applicability manifest schema")

    def indexed(rows, label):
        result = {}
        if not isinstance(rows, list):
            reject(f"{label} contexts must be a list")
            return result
        for row in rows:
            if (not isinstance(row, dict) or not isinstance(row.get("context_index"), int) or
                    isinstance(row.get("context_index"), bool) or
                    not 0 <= row["context_index"] < len(instance_rows)):
                reject(f"{label} has an invalid context_index")
                continue
            ci = row["context_index"]
            if ci in result:
                reject(f"{label} has duplicate context_index {ci}")
            result[ci] = row
        if set(result) != set(range(len(instance_rows))):
            reject(f"{label} does not cover the full frozen instance universe")
        return result

    contexts = indexed(protocol.get("contexts"), "Protocol")
    applicability = indexed(manifest.get("contexts"), "Applicability manifest")
    plan = []
    for ci, inst in enumerate(instance_rows):
        if not isinstance(inst, dict) or ci not in contexts or ci not in applicability:
            continue
        uid = _instance_uid(inst)
        ctx, app = contexts[ci], applicability[ci]
        if ctx.get("instance_uid") != uid or app.get("instance_uid") != uid:
            reject(f"Context {ci} instance identity differs from frozen input")
        if app.get("instance_sha256") != _digest(inst):
            reject(f"Context {ci} applicability was computed for a different instance")
        menu = ctx.get("eligible_recipe_names")
        if (not isinstance(menu, list) or not menu or
                any(not isinstance(s, str) or not s for s in menu) or len(set(menu)) != len(menu)):
            reject(f"Context {ci} needs a nonempty unique eligible_recipe_names list")
            continue
        candidates = {name for name, recipe in recipe_map.items()
                      if recipe.get("template") == inst.get("template")}
        if any(name not in candidates for name in menu):
            reject(f"Context {ci} menu contains unknown or incompatible recipes")
        decisions = app.get("recipes")
        if not isinstance(decisions, list):
            reject(f"Context {ci} applicability recipes must be a list")
            continue
        names, eligible = [], []
        for decision in decisions:
            if (not isinstance(decision, dict) or not isinstance(decision.get("recipe"), str) or
                    not isinstance(decision.get("applicable"), bool)):
                reject(f"Context {ci} has an invalid applicability decision")
                continue
            name = decision["recipe"]
            names.append(name)
            if decision["applicable"]:
                eligible.append(name)
            elif not isinstance(decision.get("reason"), str) or not decision["reason"].strip():
                reject(f"Context {ci} needs a reason for excluded recipe {name}")
        if len(set(names)) != len(names) or set(names) != candidates:
            reject(f"Context {ci} applicability does not cover each declared compatible recipe exactly once")
        if Counter(menu) != Counter(eligible):
            reject(f"Context {ci} eligible menu differs from frozen applicability decisions")
        plan.extend((ci, uid, name, seed) for name in menu for seed in seeds)
    return plan


def _terminal(raw: dict, report: dict, source: str) -> str:
    obs = raw.get("observation", {})
    status = obs.get("status")
    terminal = raw.get("terminal") or {}
    uniform = raw.get("runner_raw", {}).get("uniform_resource", {})
    ended = any(e.get("kind") == "RUN_TERMINATED" and
                e.get("data", {}).get("status") == status for e in obs.get("events", []) if isinstance(e, dict))
    origin = terminal.get("origin")
    if origin in ("infrastructure", "unattributed", "unknown"):
        _issue(report, "unresolved_failure", f"{source}: {origin} terminal requires investigation", pending=True)
        return origin
    if uniform.get("guard_reason") and not uniform.get("worker_report"):
        # Guard elapsed includes process startup. It is not the numerical runner's t.
        measurement = terminal.get("time_measurement", raw.get("time_measurement"))
        if obs.get("t") is not None or measurement != "unavailable":
            _issue(report, "guard_time_unresolved", f"{source}: guard elapsed cannot replace Observation.t", pending=True)
    if obs.get("t") is None and terminal.get("time_measurement", raw.get("time_measurement")) != "unavailable":
        _issue(report, "missing_time_evidence", f"{source}: unavailable Observation.t needs an explicit measurement declaration", pending=True)
    explicit = (origin == "tool" and terminal.get("state") in ("completed", "failed")
                and isinstance(terminal.get("evidence"), dict) and bool(terminal["evidence"]))
    normal = ended and (not uniform or
                       (uniform.get("guard_reason") is None and uniform.get("worker_returncode") == 0))
    if not explicit and not normal:
        _issue(report, "unresolved_terminal", f"{source}: no attributable terminal evidence", pending=True)
        return "unattributed"
    if status == "error" and not explicit and not normal:
        return "unattributed"
    return "tool"


def _check_observation(raw: dict, report: dict, source: str) -> None:
    obs, check = raw.get("observation"), raw.get("verification")
    if not isinstance(obs, dict) or not isinstance(check, dict):
        _issue(report, "missing_run_evidence", f"{source}: observation and verification objects required", pending=True)
        return
    missing = {"status", "z", "g", "t", "m", "c", "e", "solution", "events"} - set(obs)
    if missing or obs.get("status") not in _STATUSES or not isinstance(obs.get("events"), list):
        _issue(report, "invalid_observation", f"{source}: incomplete observation: {sorted(missing)}")
    if obs.get("t") is not None and (not _number(obs["t"]) or obs["t"] < 0):
        _issue(report, "invalid_measurement", f"{source}: invalid Observation.t")
    for field in ("m", "c"):
        if not _number(obs.get(field)) or obs[field] < 0:
            _issue(report, "invalid_measurement", f"{source}: invalid Observation.{field}")
    danger = check.get("danger")
    required = {"feasible", "objective_matches", "objective_recomputed", "certificate_valid"}
    if (required - set(check) or not isinstance(danger, dict) or
            set(_DANGERS.values()) - set(danger) or
            any(not isinstance(check.get(k), bool) for k in ("feasible", "objective_matches", "certificate_valid")) or
            any(not isinstance(danger.get(k), bool) for k in _DANGERS.values())):
        _issue(report, "incomplete_verification", f"{source}: missing/invalid recorded verification fields", pending=True)
    if "passed" in raw and isinstance(danger, dict) and not (set(_DANGERS.values()) - set(danger)):
        passed = check.get("feasible") and check.get("objective_matches") and not any(danger.values())
        if raw["passed"] is not bool(passed):
            _issue(report, "verification_inconsistent", f"{source}: passed disagrees with recorded checks")
    if check.get("feasible") is True and not _number(check.get("objective_recomputed")):
        _issue(report, "verification_inconsistent", f"{source}: feasible result lacks a finite recomputed objective")
    if check.get("feasible") is True:
        solution = obs.get("solution")
        if (not isinstance(solution, dict) or not isinstance(solution.get("assignment"), dict)
                or not solution["assignment"]):
            _issue(report, "missing_solution_evidence", f"{source}: verified feasible result lacks the returned assignment", pending=True)
    if "reported_objective" in check and not _equal(check["reported_objective"], obs.get("z")):
        _issue(report, "verification_inconsistent", f"{source}: checker and observation reported objectives differ")
    if check.get("objective_matches") is True:
        a, b = check.get("objective_recomputed"), obs.get("z")
        if not (_number(a) and _number(b) and abs(a - b) <= 1e-6 * max(1., abs(b))):
            _issue(report, "verification_inconsistent", f"{source}: objective_matches contradicts saved numbers")


def _task_expected(protocol: dict, inst: dict, entry=None) -> dict:
    cfg = protocol.get("configuration", {})
    expected = {"cutoff": cfg.get("cutoff"), "sense": inst.get("sense"),
                "layer": cfg.get("layer"), "family": inst.get("family"),
                "template": inst.get("template"), "size": inst.get("size"), "seed": inst.get("seed")}
    if "cert_fraction" in cfg:
        expected["requires_cert"] = ((inst["seed"] * 7 + inst["size"]) % 100) < int(100 * cfg["cert_fraction"])
    if cfg.get("task_contract") is not None:
        expected["task_contract"] = cfg["task_contract"]
        expected["requires_cert"] = cfg["task_contract"] == "certification"
    expected["proof_standard"] = cfg.get("proof_standard", "solver_reported")
    frozen = next((c for c in protocol.get("contexts", []) if isinstance(c, dict)
                   and c.get("instance_uid") == _instance_uid(inst)), {})
    expected.update({k: frozen[k] for k in ("requires_cert", "task_contract", "target_gap", "proof_standard") if k in frozen})
    if protocol.get("schedule_policy") == "explicit_public_v1":
        expected.update({k: frozen[k] for k in ("group_id", "pool_id", "size_bin", "structure_stratum")
                         if k in frozen})
    if isinstance(entry, dict):
        expected.update({k: entry[k] for k in ("requires_cert", "task_contract", "target_gap", "proof_standard", "cutoff") if k in entry})
    return {k: v for k, v in expected.items() if v is not None}


def _public_delivery_policy(protocol: dict, report: dict) -> dict | None:
    """Opt in explicitly; historical batches retain their original time boundary."""
    cfg = protocol.get("configuration", {})
    declared = "deadline_delivery" in cfg
    contexts = protocol.get("contexts", [])
    if not declared:
        if any(isinstance(c, dict) and "delivery_policy" in c for c in contexts):
            _issue(report, "undeclared_delivery_policy", "Context delivery policy lacks protocol declaration")
        return None
    from experiments.exp_public.public_delivery import DELIVERY_POLICY
    policy = cfg["deadline_delivery"]
    if (protocol.get("schedule_policy") != "explicit_public_v1" or policy != DELIVERY_POLICY
            or cfg.get("cutoff") != DELIVERY_POLICY["total_budget_s"]
            or cfg.get("budget_time") != DELIVERY_POLICY["total_budget_s"]):
        _issue(report, "invalid_delivery_policy", "Public delivery policy and total task budget must match the frozen policy")
    base = {r.get("name"): r.get("solver") for r in protocol.get("base_recipes", []) if isinstance(r, dict)}
    effective = {r.get("name"): r.get("solver") for r in protocol.get("effective_recipes", []) if isinstance(r, dict)}
    if base and (set(base) != set(effective) or any(base[name] != effective[name] for name in base)):
        _issue(report, "delivery_backend_mismatch", "Canonical and effective frozen recipe backends must agree")
    for ctx in contexts:
        if (not isinstance(ctx, dict) or ctx.get("delivery_policy") != DELIVERY_POLICY
                or ("budget" in ctx and ctx["budget"].get("time_s") != DELIVERY_POLICY["total_budget_s"])):
            _issue(report, "delivery_policy_mismatch", "Every frozen context must bind the same delivery policy and task budget")
    return policy if isinstance(policy, dict) else {}


def _public12_return_policy(protocol: dict, report: dict) -> dict | None:
    """An explicit v2 opt-in; every historical admission path is unchanged."""
    declared = ("adapter_return_deadline" in protocol.get("configuration", {})
                or protocol.get("public12_matrix_version") == "public12-matrix-v2"
                or any("adapter_return_deadline" in c for c in protocol.get("contexts", [])
                       if isinstance(c, dict)))
    if not declared:
        return None
    from .public12_return_v2 import validate_policy
    try:
        policy = validate_policy(protocol)
        root = Path(__file__).resolve().parents[2]
        for name in ("orpick/evaluation/acceptance.py", "orpick/evaluation/public12_return_v2.py",
                     "orpick/evaluation/public12_headroom_v2.py", "orpick/evaluation/public12_headroom.py",
                     "orpick/core/evaluation.py", "orpick/datasets/expansion_v1/output_contract_v2.py",
                     "experiments/exp_public12_matrix_v2/run.py"):
            path = root / name
            if (not path.is_file() or protocol.get("source_files_sha256", {}).get(name) !=
                    hashlib.sha256(path.read_bytes()).hexdigest()):
                raise ValueError("v2 admission must use its matching frozen source: " + name)
        return policy
    except (ValueError, TypeError, KeyError, OSError) as exc:
        _issue(report, "invalid_public12_return_policy", str(exc))
        return {}


def _capability_return_policy(root: Path, protocol: dict, report: dict) -> dict | None:
    """Strict new-schema opt-in; historical admission branches are unchanged."""
    cfg = protocol.get("configuration", {})
    plan_path = root / "PLAN.json"
    plan = _read(plan_path) if plan_path.is_file() else {}
    declared = (str(protocol.get("collection_version", "")).startswith("capability")
                or str(plan.get("schema", "")).startswith("capability")
                or "capability24_version" in protocol
                or "capability_return_deadline" in cfg
                or any("capability_return_deadline" in c for c in protocol.get("contexts", [])
                       if isinstance(c, dict)))
    if not declared:
        return
    try:
        from experiments.exp_capability24_v1.admission import audit_capability_batch
        from experiments.exp_capability24_v1.run import SCHEMA
        if (protocol.get("collection_version") != SCHEMA or protocol.get("capability24_version") != SCHEMA
                or not isinstance(cfg.get("capability_return_deadline"), dict)
                or plan.get("schema") != SCHEMA):
            raise ValueError("Capability schema and explicit return policy are both mandatory")
        code = Path(__file__).resolve().parents[2]
        for name in ("orpick/evaluation/acceptance.py",
                     "experiments/exp_capability24_v1/run.py",
                     "experiments/exp_capability24_v1/admission.py",
                     "experiments/exp_capability24_v1/return_contract.py",
                     "experiments/exp_capability24_v1/resource_guard.py"):
            path = code / name
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if protocol.get("source_files_sha256", {}).get(name) != actual:
                raise ValueError("Capability admission source differs from freeze: " + name)
        saved = _read(root / "CAPABILITY_ACCEPTANCE.json")
        checked = audit_capability_batch(root)
        # checked_at is deliberately excluded; every substantive result is exact.
        comparable = lambda value: {k: v for k, v in value.items() if k != "checked_ns"}
        if not checked.get("accepted") or comparable(saved) != comparable(checked):
            raise ValueError("Saved capability audit differs from live, version-bound strong audit")
        return cfg["capability_return_deadline"]
    except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        _issue(report, "invalid_capability_return_policy", str(exc))
        return {}


def _delivery_fields(raw: dict, policy: dict, expected_backend: str | None = None) -> dict:
    from experiments.exp_public.public_delivery import delivery_row_fields, effective_delivery_budget
    backend = expected_backend or raw.get("effective_recipe", {}).get("solver")
    budget = effective_delivery_budget(policy, backend)
    fields = delivery_row_fields(raw.get("runner_raw", {}))
    if fields:
        return fields
    # No checkpoint after a killed numerical worker means failure, never an
    # estimate of candidate availability or a substituted Observation.t.
    return {"delivery_required": True, "delivery_met": False,
            "delivery_candidate_ready_s": None, "delivery_terminal_ready_s": None,
            "delivery_version": policy.get("version"),
            "delivery_backend": backend,
            "delivery_total_budget_s": policy.get("total_budget_s"),
            "delivery_reserve_s": budget["effective_return_reserve_s"],
            "delivery_solve_budget_s": budget["effective_solve_budget_s"],
            "delivery_candidate_sha256": None}


def _check_delivery(raw: dict, policy: dict | None, report: dict, source: str,
                    expected_backend: str | None = None) -> None:
    runner = raw.get("runner_raw", {})
    if policy is None:
        if "deadline_delivery" in runner:
            _issue(report, "undeclared_delivery_evidence", f"{source}: checkpoint without frozen delivery policy")
        return
    evidence = runner.get("deadline_delivery")
    obs = raw.get("observation", {})
    from experiments.exp_public.public_delivery import effective_delivery_budget
    try:
        budget = effective_delivery_budget(policy, expected_backend)
    except (ValueError, TypeError, KeyError) as exc:
        _issue(report, "invalid_delivery_backend", f"{source}: {exc}")
        return
    if raw.get("effective_recipe", {}).get("solver") != expected_backend:
        _issue(report, "delivery_backend_mismatch", f"{source}: actual recipe backend differs from its frozen recipe")
    resource = runner.get("uniform_resource", {})
    for key in ("base_recipe", "requested_recipe"):
        if key in resource and resource[key].get("solver") != expected_backend:
            _issue(report, "delivery_backend_mismatch", f"{source}: {key} backend differs from its frozen recipe")
    execution = runner.get("execution_budget")
    if evidence is not None or execution is not None:
        if (not isinstance(execution, dict)
                or execution.get("total_limit_s") != budget["effective_solve_budget_s"]):
            _issue(report, "delivery_execution_budget_mismatch", f"{source}: numerical budget differs from backend delivery policy")
    worker = runner.get("uniform_resource", {}).get("worker_report")
    if isinstance(worker, dict) and (evidence is not None or worker.get("execution_budget") is not None):
        if (not isinstance(worker.get("execution_budget"), dict)
                or worker["execution_budget"].get("total_limit_s") != budget["effective_solve_budget_s"]):
            _issue(report, "delivery_execution_budget_mismatch", f"{source}: worker budget differs from backend delivery policy")
    if evidence is not None:
        from experiments.exp_public.public_delivery import validate_delivery
        try:
            validate_delivery(evidence, obs, policy, expected_backend=expected_backend)
        except (ValueError, TypeError, KeyError) as exc:
            _issue(report, "invalid_delivery_evidence", f"{source}: {exc}")
        return
    resource = runner.get("uniform_resource", {})
    terminal = raw.get("terminal", {})
    clock = resource.get("solve_clock") or {}
    returncode = resource.get("worker_returncode")
    assignment = (obs.get("solution") or {}).get("assignment")
    # An active numerical guard/crash has attributable failure evidence but no
    # return clock. A nominally normal return must have a complete checkpoint,
    # including when the solver returned no candidate.
    legitimate_failure = (
        terminal.get("origin") == "tool" and terminal.get("state") == "failed"
        and isinstance(returncode, int) and not isinstance(returncode, bool) and returncode != 0
        and bool(clock.get("start_ns")) and not clock.get("end_ns")
        and obs.get("t") is None and obs.get("z") is None and not assignment
        and obs.get("status") not in ("optimal", "feasible")
        and raw.get("verification", {}).get("feasible") is not True)
    if not legitimate_failure:
        _issue(report, "missing_delivery_evidence", f"{source}: normal or successful return lacks its own delivery checkpoint")


def _check_rows(rows: list[dict], raw_groups: dict, protocol: dict, instances: dict,
                report: dict, label: str) -> None:
    delivery_policy = protocol.get("configuration", {}).get("deadline_delivery")
    public12_return = protocol.get("configuration", {}).get("adapter_return_deadline")
    capability_return = protocol.get("configuration", {}).get("capability_return_deadline")
    groups = defaultdict(list)
    for row in rows:
        groups[_pair(row)].append(row)
    if set(groups) != set(raw_groups):
        _issue(report, "row_coverage", f"{label} coverage differs from the frozen/raw pair universe")
    for pair, group in groups.items():
        runs = raw_groups.get(pair, [])
        if not runs:
            continue
        # Historical aggregates may index all raw repeats; the current evaluator
        # restores those individual observations before scoring them.
        individual = len(group) == len(runs) and all("run_index" in r or "solver_seed" in r for r in group)
        if (delivery_policy is not None or public12_return is not None or capability_return is not None) and not individual:
            _issue(report, "delivery_repeat_binding", f"{label}: delivery requires individual repetition rows for {pair}")
        if individual:
            ids = [r.get("solver_seed", r.get("run_index")) for r in group]
            expected_ids = [r["solver_seed"] for r in runs]
            if Counter(ids) != Counter(expected_ids):
                _issue(report, "row_duplicate_or_missing", f"{label}: repeated-run identities differ for {pair}")
        elif len(group) != 1:
            _issue(report, "row_duplicate_or_missing", f"{label}: duplicate/unidentified rows for {pair}")
        inst = instances.get(pair[0], {})
        definitions = protocol.get("effective_recipes", protocol.get("recipes", []))
        recipe = next((r for r in definitions if r.get("name") == pair[1]), {})
        for row in group:
            if delivery_policy is None and public12_return is None and capability_return is None and any(k.startswith("delivery_") for k in row):
                _issue(report, "undeclared_delivery_evidence", f"{label}: delivery fields without a frozen policy for {pair}")
            entry = next((c for c in protocol.get("schedule", []) if isinstance(c, dict)
                          and _pair(c) == pair and c.get("solver_seed", c.get("run_index")) ==
                          row.get("solver_seed", row.get("run_index", 0))), None)
            expected = _task_expected(protocol, inst, entry) if inst else {}
            for key, value in expected.items():
                # proof_standard was implicit in the old frozen protocol.
                actual = row.get(key, "solver_reported" if key == "proof_standard" else None)
                if not _equal(actual, value):
                    _issue(report, "configuration_mismatch", f"{label}: {pair} differs in {key}")
            for key in ("solver", "paradigm"):
                if key in recipe and row.get(key) != recipe[key]:
                    _issue(report, "recipe_configuration_mismatch", f"{label}: {pair} differs in frozen {key}")
            exact = recipe.get("exact", recipe.get("paradigm", row.get("paradigm")) != "heuristic"
                               and not str(pair[1]).startswith("heuristic@"))
            for key in ("capability_can_prove", "provides_certificate"):
                if key in row and row[key] is not bool(exact):
                    _issue(report, "capability_configuration_mismatch", f"{label}: {pair} differs in frozen {key}")
            if row.get("n_runs") != len(runs):
                _issue(report, "repeat_count_mismatch", f"{label}: {pair} n_runs differs from plan")
            matching = runs
            if individual:
                seed = row.get("solver_seed", row.get("run_index"))
                matching = [r for r in runs if r["solver_seed"] == seed]
            times = [r.get("observation", {}).get("t") for r in matching]
            expected_time = statistics.median(times) if times and all(_number(t) for t in times) else None
            if not _equal(row.get("time"), expected_time):
                _issue(report, "row_observation_mismatch", f"{label}: {pair} time differs from Observation.t")
            if len(matching) == 1:
                obs, check = matching[0].get("observation", {}), matching[0].get("verification", {})
                fields = {"status": obs.get("status"), "reported_objective": obs.get("z"),
                          "feasible": check.get("feasible"), "objective_matches": check.get("objective_matches"),
                          "objective": check.get("objective_recomputed") if check.get("feasible") else None,
                          "memory": obs.get("m"), "cost": obs.get("c"),
                          "bound": (obs.get("solution") or {}).get("bound"), "gap": obs.get("g")}
                fields.update({dest: check.get("danger", {}).get(src) for dest, src in _DANGERS.items()})
                if isinstance(delivery_policy, dict):
                    fields.update(_delivery_fields(matching[0], delivery_policy, recipe.get("solver")))
                if public12_return is not None or capability_return is not None:
                    from .public12_return_v2 import DELIVERY_FIELDS
                    fields.update({key: matching[0].get(key) for key in DELIVERY_FIELDS})
                    if set(k for k in row if k.startswith("delivery_")) != set(DELIVERY_FIELDS):
                        _issue(report, "public12_delivery_row_fields", f"{label}: unsupported or missing v2 delivery fields for {pair}")
                for key, value in fields.items():
                    # objective_matches was absent from old matrix rows; raw evidence
                    # remains mandatory and reevaluation restores it before scoring.
                    if key == "objective_matches" and key not in row:
                        continue
                    # Old collectors omitted the zero monetary field entirely.
                    if key == "cost" and key not in row and value == 0:
                        continue
                    # Evaluation may add a newly contradicted optimum flag, but
                    # must never remove a danger already recorded by the checker.
                    if key in _DANGERS and value is False and row.get(key) is True:
                        continue
                    if not _equal(row.get(key), value):
                        _issue(report, "row_observation_mismatch", f"{label}: {pair} differs in {key}")


def audit_batch(batch_dir: str | Path) -> dict:
    root = Path(batch_dir).resolve()
    report = _report(root)
    try:
        report["files_sha256"] = _manifest(root)
        report["data_version"] = _digest(report["files_sha256"])
        protocol = _load(root, "protocol.json", report)
        if not isinstance(protocol, dict):
            return _finish(report)
        try:
            plan = _plan(protocol)
        except (ValueError, KeyError, TypeError) as exc:
            _issue(report, "unsupported_plan", str(exc), pending=True)
            return _finish(report)
        if (not any(protocol.get(k) for k in ("main_commit", "source_files_sha256", "collection_source_sha256"))
                or not isinstance(protocol.get("configuration"), dict)):
            _issue(report, "unfrozen_configuration", "Collection source identity and configuration are required", pending=True)
        if (protocol.get("frozen_before_collection") is False or
                (protocol.get("schema_version") == "collection-v1" and protocol.get("frozen_before_collection") is not True)):
            _issue(report, "unfrozen_configuration", "Protocol was not declared frozen before collection", pending=True)
        cfg = protocol.get("configuration", {})
        delivery_policy = _public_delivery_policy(protocol, report)
        public12_return = _public12_return_policy(protocol, report)
        capability_return = _capability_return_policy(root, protocol, report)
        if any(not _number(cfg.get(k)) or cfg[k] <= 0 for k in ("cutoff", "budget_time")):
            _issue(report, "unfrozen_budget", "Positive cutoff and time budget must be frozen", pending=True)
        if len(set(plan)) != len(plan):
            _issue(report, "duplicate_plan", "Frozen schedule contains duplicate run identities")
        planned_pairs = {(c[1], c[2]) for c in plan}
        for key, value in (("expected_raw_runs", len(plan)), ("expected_rows", len(planned_pairs)),
                           ("expected_instances", len({c[1] for c in plan}))):
            if protocol.get(key) is not None and protocol[key] != value:
                _issue(report, "plan_count_mismatch", f"{key} differs from explicit schedule")
        instance_rows = _load(root, "instances.json", report)
        instances = {}
        if isinstance(instance_rows, list):
            for inst in instance_rows:
                if not isinstance(inst, dict) or not {"family", "template", "size", "seed", "sense", "data"} <= set(inst):
                    _issue(report, "invalid_instance", "Frozen instances need full identity, sense and data")
                    continue
                uid = _instance_uid(inst)
                if uid in instances:
                    _issue(report, "duplicate_instance", uid)
                instances[uid] = inst
            for ci, uid, _, _ in plan:
                if uid not in instances or ci >= len(instance_rows) or instance_rows[ci] != instances.get(uid):
                    _issue(report, "plan_instance_mismatch", f"Planned instance/index missing from instances.json: {ci}, {uid}")
            if "selected_schedule" not in protocol and {c[1] for c in plan} != set(instances):
                _issue(report, "plan_instance_coverage", "Schedule does not cover the full frozen instance universe")
            cfg = protocol.get("configuration", {})
            if cfg.get("families") and isinstance(cfg.get("seeds"), list):
                intended = {(fam, size, seed) for fam, sizes in cfg["families"].items()
                            for size in sizes for seed in cfg["seeds"]}
                actual = {(i["family"], i["size"], i["seed"]) for i in instances.values()}
                if intended != actual:
                    _issue(report, "instance_configuration_mismatch", "Frozen instances differ from configured family/size/seed universe")
        elif instance_rows is not None:
            _issue(report, "invalid_instances", "instances.json must be a list")
        recipes = protocol.get("effective_recipes", protocol.get("recipes"))
        recipe_map = {r["name"]: r for r in recipes if isinstance(r, dict) and "name" in r} if isinstance(recipes, list) else {}
        if not recipe_map or any(recipe not in recipe_map for _, _, recipe, _ in plan):
            _issue(report, "missing_recipe_configuration", "Frozen recipe definitions must cover every planned tool", pending=True)
        if isinstance(recipes, list) and len(recipe_map) != len(recipes):
            _issue(report, "duplicate_recipe_configuration", "Frozen recipe names must be unique")
        schedule_policy = protocol.get("schedule_policy")
        explicit_fields = ("applicability_manifest" in protocol or
                           "repeat_seeds" in protocol.get("configuration", {}) or
                           any(isinstance(c, dict) and "eligible_recipe_names" in c
                               for c in protocol.get("contexts", [])))
        if schedule_policy == "explicit_public_v1":
            declared = _explicit_public_plan(root, protocol, instance_rows or [], recipe_map, report)
            if Counter(declared) != Counter(plan):
                _issue(report, "applicability_plan_mismatch",
                       "Public schedule differs from the frozen menus and repeat seeds")
        elif schedule_policy is not None or explicit_fields:
            _issue(report, "unsupported_schedule_policy",
                   "Explicit public menus/repeats require schedule_policy='explicit_public_v1'")
        for ci, uid in ([] if schedule_policy is not None or explicit_fields else
                        sorted({(c[0], c[1]) for c in plan})):
            inst = instances.get(uid)
            if not inst:
                continue
            configured = []
            for name, recipe in recipe_map.items():
                template = recipe.get("template", name.rsplit("@", 1)[-1])
                if template == inst["template"]:
                    repeated = (recipe.get("paradigm") in ("cp", "heuristic")
                                or recipe.get("solver") == "CPSAT" or name.startswith("heuristic@"))
                    n = protocol.get("configuration", {}).get("n_runs", 1) if repeated else 1
                    configured.extend((ci, uid, name, seed) for seed in range(n))
            if Counter(configured) != Counter(c for c in plan if c[0] == ci):
                _issue(report, "applicability_plan_mismatch", f"{uid}: plan differs from applicable frozen recipes/repeats")
        raw_items, groups, identities = [], defaultdict(list), []
        failures, statuses, origins = Counter(), Counter(), Counter()
        for path in sorted((root / "raw").glob("*.json")):
            source = path.relative_to(root).as_posix()
            raw = _load(root, source, report)
            if not isinstance(raw, dict):
                _issue(report, "invalid_raw", f"{source}: raw record must be an object")
                continue
            try:
                identity = _identity(raw)
            except (ValueError, KeyError, TypeError) as exc:
                _issue(report, "invalid_raw_identity", f"{source}: {exc}")
                continue
            identities.append(identity)
            raw_items.append(raw)
            groups[_pair(raw)].append(raw)
            _check_observation(raw, report, source)
            _check_delivery(raw, delivery_policy, report, source,
                            recipe_map.get(identity[2], {}).get("solver"))
            if public12_return is not None:
                from .public12_return_v2 import validate_record
                context = next((c for c in protocol.get("contexts", [])
                                if c.get("instance_uid") == identity[1]), {})
                try:
                    validate_record(raw, context, root, protocol.get("required_evidence", ()))
                except (ValueError, TypeError, KeyError, OSError) as exc:
                    _issue(report, "invalid_public12_delivery_evidence", f"{source}: {exc}")
            elif capability_return is not None:
                from experiments.exp_capability24_v1.return_contract import validate_record
                context = next((c for c in protocol.get("contexts", [])
                                if c.get("instance_uid") == identity[1]), {})
                try:
                    validate_record(raw, context, root, protocol.get("required_evidence", ()))
                except (ValueError, TypeError, KeyError, OSError) as exc:
                    _issue(report, "invalid_capability_delivery_evidence", f"{source}: {exc}")
            elif delivery_policy is None and ("delivery_clock" in raw or "adapter_return_clock" in raw.get("runner_raw", {})):
                _issue(report, "undeclared_delivery_evidence", f"{source}: v2 return clock without frozen v2 policy")
            if isinstance(raw.get("observation"), dict) and isinstance(raw.get("verification"), dict):
                origin = _terminal(raw, report, source)
                origins[origin] += 1
                status = raw["observation"].get("status", "missing")
                statuses[status] += 1
                if (status not in ("optimal", "feasible") or raw["verification"].get("feasible") is not True
                        or raw["verification"].get("objective_matches") is not True
                        or any(raw["verification"].get("danger", {}).values())):
                    failures[status] += 1
            ci, uid, recipe, seed = identity
            if "instance_sha256" in raw and (uid not in instances or raw["instance_sha256"] != _digest(instances[uid])):
                _issue(report, "instance_configuration_mismatch", f"{source}: actual instance digest differs from frozen input")
            if protocol.get("schema_version") == "collection-v1" and "instance_sha256" not in raw:
                _issue(report, "missing_instance_evidence", f"{source}: per-run instance digest required", pending=True)
            if "shards" in protocol:
                shard = raw.get("shard")
                shards = protocol["shards"]
                if not isinstance(shard, int) or shard < 0 or shard >= len(shards) or ci not in shards[shard]:
                    _issue(report, "shard_mismatch", f"{source}: shard differs from plan")
            resource = raw.get("runner_raw", {}).get("uniform_resource", {})
            if "effective_recipe" in raw and _recipe_core(raw["effective_recipe"]) != _recipe_core(recipe_map.get(recipe, {})):
                _issue(report, "recipe_configuration_mismatch", f"{source}: effective recipe differs from frozen protocol")
            if protocol.get("schema_version") == "collection-v1" and not resource and not isinstance(raw.get("effective_recipe"), dict):
                _issue(report, "missing_recipe_evidence", f"{source}: per-run effective recipe required", pending=True)
            frozen_context = next((c for c in protocol.get("contexts", []) if c.get("instance_uid") == uid), {})
            budget = frozen_context.get("budget", {})
            if resource and budget.get("memory_mb") is not None and resource.get("memory_budget_mb") != budget["memory_mb"]:
                _issue(report, "budget_configuration_mismatch", f"{source}: memory budget differs from frozen context")
            if protocol.get("resource_protocol"):
                if resource.get("protocol") != protocol["resource_protocol"] or resource.get("fresh_process") is not True:
                    _issue(report, "resource_configuration_mismatch", f"{source}: resource protocol/fresh process differs")
                worker = resource.get("worker_report")
                if worker and _recipe_core(worker.get("effective_recipe", {})) != _recipe_core(recipe_map.get(recipe, {})):
                    _issue(report, "recipe_configuration_mismatch", f"{source}: effective recipe differs from frozen protocol")
                if resource.get("cpu_evidence", {}).get("affinity_violations"):
                    _issue(report, "resource_evidence_mismatch", f"{source}: CPU affinity differs from protocol")
        observed, expected = Counter(identities), Counter(plan)
        missing, extra = expected - observed, observed - expected
        if missing:
            _issue(report, "missing_runs", f"{sum(missing.values())} planned runs have no terminal record", pending=True, runs=[list(k) for k in missing])
        if extra:
            _issue(report, "extra_or_duplicate_runs", f"{sum(extra.values())} extra/duplicate run records", runs=[list(k) for k in extra])
        matrix, row_records = _rows(root, report)
        _check_rows(matrix, groups, protocol, instances, report, "matrix.json")
        if row_records:
            _check_rows(row_records, groups, protocol, instances, report, "rows/*.json")
            if Counter(_pair(r) for r in matrix) != Counter(_pair(r) for r in row_records):
                _issue(report, "matrix_rows_mismatch", "matrix.json and rows/*.json multiplicity differs")
        if protocol.get("runtime_manifest"):
            for shard in sorted({r.get("shard") for r in raw_items if isinstance(r.get("shard"), int)}):
                runtime = _load(root, f"environment/runtime-shard-{shard:02d}.json", report)
                if isinstance(runtime, dict):
                    if runtime.get("runtime_preflight_passed") is not True or runtime.get("runtime_manifest") != protocol["runtime_manifest"]:
                        _issue(report, "runtime_configuration_mismatch", f"Shard {shard}: runtime differs from protocol")
                    if runtime.get("environment", {}).get("main_commit") != protocol.get("main_commit"):
                        _issue(report, "source_configuration_mismatch", f"Shard {shard}: main commit differs")
        for name in protocol.get("required_evidence", []):
            if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts or not (root / name).is_file():
                _issue(report, "missing_evidence", f"Missing/invalid declared evidence: {name}", pending=True)
        report["counts"] = {"expected_runs": len(plan), "observed_runs": len(identities),
                            "expected_pairs": len(planned_pairs), "observed_pairs": len(groups),
                            "expected_instances": len({c[1] for c in plan}), "matrix_rows": len(matrix),
                            "valid_failure_runs": sum(failures.values()), "statuses": dict(statuses),
                            "failure_statuses": dict(failures), "terminal_origins": dict(origins)}
        report["protocol_name"] = protocol.get("name")
        # Refuse a receipt if collection changed during the audit.
        if _manifest(root) != report["files_sha256"]:
            _issue(report, "changing_evidence", "Evidence changed while auditing", pending=True)
    except (ValueError, TypeError, KeyError, OSError, AttributeError, IndexError) as exc:
        _issue(report, "invalid_evidence", str(exc))
    return _finish(report)


def _write_receipt(root: Path, report: dict) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=root, prefix=".acceptance-", suffix=".tmp",
                                     encoding="utf-8", delete=False) as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        tmp = Path(handle.name)
    # CPU collectors run as root; Notebook readers need the shared receipt too.
    tmp.chmod(0o644)
    tmp.replace(root / RECEIPT)
    return report


def accept_batch(batch_dir: str | Path) -> dict:
    root = Path(batch_dir).resolve()
    return _write_receipt(root, audit_batch(root))


def _evaluation_report(root: Path, source: Path) -> dict:
    report = _report(root, "evaluation")
    parent = require_accepted(source)
    if parent.get("kind") != "dataset":
        _issue(report, "invalid_source_kind", "An evaluation must derive from an accepted dataset")
    report["source"] = {"batch_dir": str(source), "data_version": parent["data_version"],
                        "acceptance_sha256": hashlib.sha256((source / RECEIPT).read_bytes()).hexdigest()}
    report["files_sha256"] = _manifest(root)
    report["data_version"] = _digest(report["files_sha256"])
    protocol = _load(root, "protocol.json", report)
    original_protocol = _read(source / "protocol.json")
    if protocol != original_protocol:
        _issue(report, "evaluation_protocol_changed", "Derived protocol must preserve the frozen source protocol")
    from ..core.evaluation import EVALUATION_VERSION, evaluate_row, resolve_task_contract
    summary = _load(root, "summary.json", report)
    split = _load(root, "split.json", report)
    matrix, _ = _rows(root, report)
    if not isinstance(summary, dict) or summary.get("evaluation_version") != EVALUATION_VERSION:
        _issue(report, "evaluation_version_mismatch", "A current task-conditioned evaluation is required")
    report["evaluation_version"] = EVALUATION_VERSION
    if isinstance(summary, dict):
        original = summary.get("scenarios", {}).get("original")
        if not isinstance(original, dict) or original.get("counterfactual") is not False:
            _issue(report, "missing_original_scenario", "Formal evaluation requires the original task scenario")
    expected = Counter(_plan(original_protocol))
    source_matrix = _read(source / "matrix.json")
    bases = {_pair(r): r for r in source_matrix}
    raw = {_identity(_read(p)): _read(p) for p in sorted((source / "raw").glob("*.json"))}
    context = {uid: ci for ci, uid, _, _ in expected}
    # Rebuild all current original-task scores from the accepted observations.
    # Checking evaluate_row alone would leave shared scales, quality and utility
    # open to a self-consistent rewrite. This path performs no solver calls.
    import pandas as pd
    from experiments.exp_orpick.reevaluate import _clean, _contract_rows, load_recorded_rows
    from ..benchmark.matrix import derive_reference
    from ..benchmark.references import reference_report
    restored, _, input_manifest = load_recorded_rows(source)
    replayed_frame = derive_reference(pd.DataFrame(_contract_rows(restored, "original")))
    expected_scored = _clean(replayed_frame.to_dict("records"))
    if isinstance(summary, dict):
        if (summary.get("input_manifest") != input_manifest or
                summary.get("input_sha256") != input_manifest["input_sha256"]):
            _issue(report, "evaluation_input_manifest_mismatch", "Summary input provenance differs from accepted recorded inputs")
        provenance = summary.get("source", {})
        code_files = provenance.get("files_sha256") if isinstance(provenance, dict) else None
        if (not isinstance(code_files, dict) or not code_files or
                provenance.get("source_codehash") != hashlib.sha256(json.dumps(code_files, sort_keys=True).encode()).hexdigest()):
            _issue(report, "evaluation_source_manifest_mismatch", "Evaluation source digest must match its saved source-file hashes")
        if isinstance(split, dict):
            train = replayed_frame[replayed_frame.instance_uid.isin(split.get("train", []))]
            test = replayed_frame[replayed_frame.instance_uid.isin(split.get("test", []))]
            expected_reference = _clean(reference_report(train, test, instance_uids=split.get("test", []), group_col="family"))
            original = summary.get("scenarios", {}).get("original", {})
            if not isinstance(original, dict) or original.get("reference") != expected_reference:
                _issue(report, "evaluation_reference_mismatch", "Saved original-task SBS/VBS references differ from complete accepted-data replay and saved split")
            # New reporting is bound to the same accepted observations and exact split.
            # Old utility-only reports retain their historical identity.
            if summary.get("reporting_version") is not None or (
                    isinstance(code_files, dict) and "orpick/benchmark/reporting.py" in code_files):
                from ..benchmark.reporting import REPORTING_VERSION, report_metrics
                expected_metrics = _clean(report_metrics(expected_scored, split))
                if (summary.get("reporting_version") != REPORTING_VERSION
                        or summary.get("routing_metrics") != expected_metrics):
                    _issue(report, "routing_metrics_replay_mismatch",
                           "PAR10 references, completion, quality and reliability must match accepted-data replay")
    scored_by_identity = {_identity({**r, "context_index": context[r["instance_uid"]]}): r for r in expected_scored}
    observed = Counter()
    for row in matrix:
        pair = _pair(row)
        try:
            identity = _identity({**row, "context_index": context[row["instance_uid"]]})
            observed[identity] += 1
        except (KeyError, TypeError, ValueError) as exc:
            _issue(report, "invalid_evaluation_identity", str(exc))
            continue
        base = bases.get(pair, {})
        if row.get("evaluation_scenario") != "original" or row.get("counterfactual") is not False:
            _issue(report, "counterfactual_not_formal", f"{pair}: only original task rows can enter formal comparison")
        for key in ("requires_cert", "target_gap", "proof_standard", "cutoff", "sense", "layer", "family", "template"):
            default = "solver_reported" if key == "proof_standard" else None
            if not _equal(row.get(key, default), base.get(key, default)):
                _issue(report, "original_task_changed", f"{pair}: original {key} changed")
        if row.get("task_contract") != resolve_task_contract(base):
            _issue(report, "original_task_changed", f"{pair}: original task contract changed")
        record = raw.get(identity)
        if record:
            obs, check = record["observation"], record["verification"]
            evidence = {"status": obs["status"], "time": obs["t"], "memory": obs["m"],
                        "reported_objective": obs["z"], "feasible": check["feasible"],
                        "objective_matches": check["objective_matches"],
                        "objective": check["objective_recomputed"] if check["feasible"] else None,
                        "solution_verified": check["feasible"] and check["objective_matches"],
                        "cost": obs["c"], "gap": obs["g"],
                        "bound": (obs.get("solution") or {}).get("bound"), "tool_applicable": True}
            for key, value in evidence.items():
                if key == "cost" and value == 0 and key not in row:
                    continue
                if not _equal(row.get(key), value):
                    _issue(report, "evaluation_observation_changed", f"{identity}: recorded {key} changed")
            for dest, original in _DANGERS.items():
                if check["danger"][original] and row.get(dest) is not True:
                    _issue(report, "evaluation_danger_removed", f"{identity}: recorded {dest} was removed")
            for key in ("independent_proof_verified", "independent_bound_verified"):
                if row.get(key) is True and obs.get("certificate", {}).get(key) is not True:
                    _issue(report, "evaluation_evidence_invented", f"{identity}: {key} lacks source evidence")
        for key in ("evaluation_version", "task_success", "task_non_success", "dangerous_error",
                    "proof_state", "proof_satisfied", "task_eligible", "solution_verified", "solution_quality"):
            if key not in row:
                _issue(report, "missing_evaluation_component", f"{identity}: current evaluation component {key} required")
        evaluated = evaluate_row(row)
        for key in ("evaluation_version", "task_success", "task_non_success", "dangerous_error",
                    "proof_state", "proof_satisfied", "task_eligible", "solution_verified"):
            if key in row and not _equal(row[key], evaluated[key]):
                _issue(report, "inconsistent_evaluation_component", f"{identity}: current {key} differs from task evaluation")
        if identity in scored_by_identity:
            for key, value in scored_by_identity[identity].items():
                if key not in row or not _equal(row[key], value):
                    _issue(report, "evaluation_replay_mismatch", f"{identity}: {key} differs from accepted-data score replay")
    if observed != expected:
        _issue(report, "evaluation_run_coverage", "Evaluated run identities must exactly equal the accepted source schedule")
    if isinstance(split, dict):
        parts = [split.get(k, []) for k in ("train", "calibration", "test")]
        if Counter(uid for part in parts for uid in part) != Counter(context.keys()):
            _issue(report, "invalid_split", "Train/calibration/test must partition the complete instance universe")
    else:
        _issue(report, "invalid_split", "A saved evaluation split is required")
    report["counts"] = {"expected_runs": sum(expected.values()), "observed_runs": sum(observed.values()),
                        "expected_instances": len(context)}
    if _manifest(root) != report["files_sha256"]:
        _issue(report, "changing_evidence", "Evaluation evidence changed during validation", pending=True)
    if (verify_acceptance(source).get("accepted") is not True or
            hashlib.sha256((source / RECEIPT).read_bytes()).hexdigest() != report["source"]["acceptance_sha256"]):
        _issue(report, "changing_source", "Source evidence or acceptance changed during evaluation validation", pending=True)
    return _finish(report)


def seal_evaluation(output_dir: str | Path, source_dir: str | Path) -> dict:
    root, source = Path(output_dir).resolve(), Path(source_dir).resolve()
    if root == source or source in root.parents:
        raise ValueError("Derived evaluation must be outside the original batch")
    report = _write_receipt(root, _evaluation_report(root, source))
    if not report["accepted"]:
        raise ValueError("Evaluation admission failed: " + ", ".join(i["code"] for i in report["issues"]))
    return report


def verify_acceptance(batch_dir: str | Path) -> dict:
    root = Path(batch_dir).resolve()
    report = _report(root)
    receipt = _load(root, RECEIPT, report)
    if not isinstance(receipt, dict):
        return _finish(report)
    if receipt.get("acceptance_version") != ACCEPTANCE_VERSION:
        _issue(report, "receipt_version_mismatch", "Receipt rules version is unsupported")
    try:
        manifest = _manifest(root)
        if receipt.get("files_sha256") != manifest or receipt.get("data_version") != _digest(manifest):
            _issue(report, "stale_receipt", "Evidence was added, removed or changed after acceptance")
        if receipt.get("kind") == "evaluation":
            source = receipt.get("source", {})
            source_path = Path(source.get("batch_dir", "")).resolve()
            parent = require_accepted(source_path)
            if (parent["data_version"] != source.get("data_version") or
                    hashlib.sha256((source_path / RECEIPT).read_bytes()).hexdigest() != source.get("acceptance_sha256")):
                _issue(report, "stale_source_receipt", "The source acceptance receipt changed")
            fresh = _evaluation_report(root, source_path)
        elif receipt.get("kind") == "dataset":
            fresh = audit_batch(root)
        else:
            _issue(report, "unsupported_receipt_kind", "Unknown receipt kind")
            fresh = report
        # A concurrent writer must not turn read-time verification into an
        # implicit acceptance of a newly observed evidence version.
        if (fresh.get("data_version") != receipt.get("data_version") or
                fresh.get("files_sha256") != receipt.get("files_sha256") or
                _manifest(root) != receipt.get("files_sha256") or
                _read(root / RECEIPT) != receipt):
            _issue(report, "stale_receipt", "Evidence or receipt changed during read-time verification")
        if report["issues"]:
            return _finish(report)
        if receipt.get("accepted") is not True or receipt.get("status") != "accepted":
            # A rejected/pending receipt is never promoted implicitly during reads.
            return {**receipt, "accepted": False}
        return fresh
    except (ValueError, TypeError, KeyError, OSError, RecursionError, AttributeError, IndexError) as exc:
        _issue(report, "invalid_receipt", str(exc))
        return _finish(report)


def require_accepted(batch_dir: str | Path) -> dict:
    report = verify_acceptance(batch_dir)
    if not report["accepted"]:
        codes = ", ".join(i["code"] for i in report["issues"])
        raise ValueError(f"Batch is not accepted ({report['status']}): {codes}")
    return report


def accept_frontier_math_batch(batch_dir: str | Path) -> dict:
    """Explicit given-complete-math whole-batch receipt; legacy paths unchanged."""
    from .frontier_acceptance import _accept_official
    return _accept_official(batch_dir, official_source=__file__)


def require_frontier_math_accepted(batch_dir: str | Path) -> dict:
    """Recheck the explicit Frontier receipt and every bound evidence file."""
    from .frontier_acceptance import _require_official
    return _require_official(batch_dir, official_source=__file__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    args = parser.parse_args()
    report = accept_batch(args.batch_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
