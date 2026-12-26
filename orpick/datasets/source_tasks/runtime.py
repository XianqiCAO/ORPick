"""Opt-in source-task integration with the existing native MIP execution path.

Acceptance requires both the frozen MPS matrix and independently implemented
source semantics. This is fixed-model routing, not the upstream end-to-end task.
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from urllib.parse import quote

from ...core.types import Instance, Sense
from ...families.base import EvalResult, FAMILIES, ProblemFamily
from ...formulations.base import FORMULATIONS, Formulation
from ...recipes.recipe import RECIPES, Recipe
from .. import public_mip
from . import (frontieror, frontieror_linear, industrial_linear, miplib_nl,
               miplib_nl_extended, oragentbench, paper_benchmarks)
from .common import (SourceTaskError, UnsupportedSourceTask, load_prepared_instance,
                     load_prepared_task, evaluate_model)
from .comparison_numeric import POLICY_NAME, objective_tolerance, policy_context

FAMILY = "source_task_mip"
FORMULATION = "source_task_native"
STRATEGIES = ("arcmip_scip", "arcmip_cbc", "arcmip_highs", "mip_scip_nopresolve")
ADAPTERS = {"frontieror": frontieror, "miplib_nl": miplib_nl, "oragentbench": oragentbench,
            "frontieror_linear": frontieror_linear, "miplib_nl_extended": miplib_nl_extended,
            "industrial_linear": industrial_linear, "paper_benchmarks": paper_benchmarks}


class SourceTaskInstance(Instance):
    @property
    def uid(self):
        source = self.meta["source_task"]
        fields = (source["source_dataset"], source["source_revision"],
                  source["source_task_id"], source.get("source_instance_id", source["source_task_id"]))
        return FAMILY + "/" + "/".join(quote(str(x), safe="") for x in fields)


def prepare_task(adapter, source_root: Path, task_id: str, instance_id=None):
    if adapter not in ADAPTERS:
        raise UnsupportedSourceTask(f"unsupported source adapter: {adapter}")
    return ADAPTERS[adapter].prepare(Path(source_root), task_id, instance_id)


def source_adapter(adapter_id):
    for module in (miplib_nl, oragentbench, miplib_nl_extended, industrial_linear, paper_benchmarks):
        if adapter_id == module.ADAPTER_ID:
            return module
    if adapter_id in ("frontieror:martello1999:v1", "frontieror:savelsbergh1997:v1"):
        return frontieror
    if adapter_id in {f"frontieror-linear:{task_id}:v1" for task_id in frontieror_linear.SUPPORTED_TASKS}:
        return frontieror_linear
    raise UnsupportedSourceTask(f"unsupported prepared adapter: {adapter_id}")


def load_instance(destination, *, expected_manifest_sha256=None, numeric_policy=None):
    register()
    matrix = load_prepared_instance(destination, expected_manifest_sha256=expected_manifest_sha256)
    source_adapter(matrix.meta["adapter_id"])
    # Keep the native source path/reader/hash descriptor. Family changes solely
    # to force source verification in the standard runner and verifier.
    data = {**matrix.data, "prepared_path": str(Path(destination).resolve()),
            "prepared_manifest_sha256": matrix.meta["prepared_manifest_sha256"]}
    meta = {**matrix.meta, "verification_scope": "matrix_primal_and_independent_source_semantics",
            "formal_experiment_admission": False}
    if numeric_policy is not None:
        from .numeric_policy import get_policy, policy_sha256
        get_policy(numeric_policy)
        meta.update(source_numeric_policy=numeric_policy,
                    source_numeric_policy_sha256=policy_sha256(numeric_policy))
    return SourceTaskInstance(family=FAMILY, template=FAMILY, size=matrix.size, seed=matrix.seed,
                              sense=matrix.sense, data=data, gold=matrix.gold, meta=meta)


def _reload(inst):
    if inst.family != FAMILY:
        raise SourceTaskError("wrong source-task family")
    numeric_policy = inst.meta.get("source_numeric_policy")
    if numeric_policy is not None:
        from .numeric_policy import get_policy, policy_sha256
        get_policy(numeric_policy)
        if inst.meta.get("source_numeric_policy_sha256") != policy_sha256(numeric_policy):
            raise SourceTaskError("source numeric policy differs from its declared version")
    elif "source_numeric_policy_sha256" in inst.meta:
        raise SourceTaskError("source numeric policy name is missing")
    destination = Path(inst.data["prepared_path"])
    digest = inst.data["prepared_manifest_sha256"]
    matrix = load_prepared_instance(destination, expected_manifest_sha256=digest)
    # Reject a modified descriptor as well as modified on-disk data.
    if (inst.sense != matrix.sense or inst.size != matrix.size or inst.template != FAMILY or
            inst.seed != matrix.seed or any(inst.data.get(k) != v for k, v in matrix.data.items()) or
            inst.meta.get("source_task") != matrix.meta["source_task"] or
            inst.meta.get("adapter_id") != matrix.meta["adapter_id"]):
        raise SourceTaskError("source-task descriptor differs from pinned package")
    return matrix, destination, digest


class SourceTaskFamily(ProblemFamily):
    name = FAMILY
    domain = "public_source_tasks"
    default_sense = Sense.MIN

    def generate(self, size, seed, **params):
        raise SourceTaskError("source tasks must be loaded from pinned prepared packages")

    def canonical_keys(self):
        return ["values"]

    def evaluate(self, inst, assignment):
        started = time.perf_counter()
        if inst.meta.get("source_numeric_policy") == POLICY_NAME:
            inst.meta["last_source_original_verification"] = {
                "status": "not_run", "reason": "comparison_descriptor_or_matrix_not_yet_validated"}
        try:
            matrix, destination, digest = _reload(inst)
            numeric_policy = inst.meta.get("source_numeric_policy")
            with policy_context(numeric_policy):
                matrix_result = public_mip.evaluate(matrix, assignment)
                if not matrix_result.feasible:
                    if numeric_policy == POLICY_NAME:
                        inst.meta["last_source_original_verification"] = {
                            "status": "not_run", "reason": "comparison_matrix_failure"}
                    return matrix_result
                task = load_prepared_task(destination, expected_manifest_sha256=digest)
                adapter = source_adapter(task.adapter_id)
                if adapter is oragentbench and numeric_policy == "source-aligned-v1":
                    source_result = adapter.verify(task, assignment["values"], numeric_policy=numeric_policy)
                else:
                    source_result = adapter.verify(task, assignment["values"])
                left, right = matrix_result.objective, source_result.objective
                matches = (right is not None and math.isfinite(right) and
                           abs(left - right) <= objective_tolerance(left, right))
            if numeric_policy == POLICY_NAME:
                with policy_context(None):
                    old_matrix = evaluate_model(task.model, assignment["values"])
                    old_source = adapter.verify(task, assignment["values"])
                inst.meta["last_source_original_verification"] = {
                    "status": "complete",
                    "policy": "original_adapter_defaults", "matrix": {
                        "feasible": old_matrix.feasible, "objective": old_matrix.objective,
                        "violations": old_matrix.violations}, "source": {
                        "feasible": old_source.feasible, "objective": old_source.objective,
                        "violations": old_source.violations},
                    "comparison_matrix_objective": left, "comparison_source_objective": right,
                    "comparison_objective_agrees": matches,
                    "raw_values_modified": False}
            if not source_result.feasible:
                return source_result
            if not matches:
                return EvalResult(False, None, ["matrix and source objective disagree"])
            return source_result
        except (SourceTaskError, OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            return EvalResult(False, None, [f"source verification failed: {exc}"])
        finally:
            # Standard Observation.t ends before independent verification.
            # Expose its separate cost rather than changing historical timing.
            inst.meta["last_source_verification_s"] = time.perf_counter() - started


class SourceTaskFormulation(Formulation):
    name = FORMULATION
    template = FAMILY
    paradigm = "mip"

    def build_mip(self, inst, backend):
        matrix, _, _ = _reload(inst)
        return public_mip.PublicMIPFormulation().build_mip(matrix, backend)


def register():
    if FAMILY not in FAMILIES:
        SourceTaskFamily().register()
    if FORMULATION not in FORMULATIONS:
        SourceTaskFormulation().register()
    for strategy, backend, config in (
            (STRATEGIES[0], "SCIP", {}), (STRATEGIES[1], "CBC", {}),
            (STRATEGIES[2], "HIGHS", {}), (STRATEGIES[3], "SCIP", {"presolve": False})):
        name = f"{strategy}@{FAMILY}"
        if name not in RECIPES:
            Recipe(name, FORMULATION, backend, version="source-linear-v1", config=config).register()


def recipes_for():
    register()
    return [RECIPES.get(f"{strategy}@{FAMILY}") for strategy in STRATEGIES]
