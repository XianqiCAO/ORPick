"""Pinned, hand-translated FrontierOR linear source tasks.

This expansion deliberately does not import or run downloaded Python.  The
registry records the exact public revision and input hashes; each handwritten
builder whitelists mathematical fields and has a separate business verifier.
Prepared packages are fixed-model routing inputs, not end-to-end Agent scores.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
from collections.abc import Mapping
from pathlib import Path

from ...families.base import EvalResult
from .common import (LinearModel, PreparedTask, SourceTaskError,
                     SourceResourceError, UnsupportedSourceTask,
                     MAX_INPUT_FILE_BYTES, MAX_MODEL_VARIABLES,
                     checked_values, finite_number)
from .comparison_numeric import feasibility, objective_tolerance

SOURCE_REVISION = "609a71b64f33942ba2392a4835f05d56503961c2"
_GROUPS = {
    "selection": ("bettinelli2017", "chebil2015", "chebil2019", "furini2019", "hoffman1993"),
    "network": ("garcia2011", "klose2005", "roberti2015", "barnhart2000"),
    "planning": ("araujo2015", "pinnoi1997", "brandao2016"),
    "lp_network": ("levin2017",),
}
SUPPORTED_TASKS = tuple(t for ids in _GROUPS.values() for t in ids) + ("gangammanavar2020",)
_INSTANCE_FILES = {"tiny": "tiny_instance.json", **{
    f"large_{i}": f"large_instance_{i}.json" for i in range(1, 6)}}


def _module(task_id):
    for group, ids in _GROUPS.items():
        if task_id in ids:
            return importlib.import_module(f"{__package__}.frontieror_linear_{group}")
    if task_id == "gangammanavar2020":
        return None
    raise UnsupportedSourceTask(f"unsupported FrontierOR linear task: {task_id}")


def _asset(root, task_id, relative):
    task_root = (root / "tasks" / task_id).resolve()
    path = (task_root / relative).resolve()
    if root not in path.parents or task_root not in path.parents:
        raise SourceTaskError("source asset escapes task root")
    expected = SOURCE_INDEX[task_id]["assets"][relative]
    if path.stat().st_size > MAX_INPUT_FILE_BYTES:
        raise SourceResourceError(f"{task_id}/{relative} exceeds {MAX_INPUT_FILE_BYTES} source bytes; retained unmodified")
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if len(payload) != expected["bytes"] or digest != expected["sha256"]:
        raise SourceTaskError(f"source SHA256/size mismatch: {task_id}/{relative}")
    return payload


def prepare(source_root: Path, task_id: str, instance_id: str | None = None) -> PreparedTask:
    if task_id not in SUPPORTED_TASKS or task_id not in SOURCE_INDEX:
        raise UnsupportedSourceTask(f"unsupported FrontierOR linear task: {task_id}")
    instance_id = instance_id or "tiny"
    if instance_id not in _INSTANCE_FILES:
        raise UnsupportedSourceTask(f"unsupported FrontierOR instance: {instance_id}")
    root = Path(source_root).resolve()
    instance_path = "instance/" + _INSTANCE_FILES[instance_id]
    relatives = (instance_path, "problem_description.txt", "instance_schema.json",
                 "solution_schema.json", "mathematical_formulation.md",
                 "gurobi_code.py", "feasibility_check.py")
    payloads = {relative: _asset(root, task_id, relative) for relative in relatives}
    # Parse the exact bytes that were hashed (rather than reopening the path).
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise SourceTaskError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    def reject_constant(value):
        raise SourceTaskError(f"non-finite JSON value: {value}")
    data = json.loads(payloads[instance_path], object_pairs_hook=unique_pairs,
                      parse_constant=reject_constant)
    if not isinstance(data, dict):
        raise SourceTaskError("source instance must be an object")
    module = _module(task_id)
    clean, model, mapping = (_gang_build(data) if module is None else module.build(task_id, data))
    index = SOURCE_INDEX[task_id]
    provenance = {
        "source_dataset": "FrontierOR", "source_revision": SOURCE_REVISION,
        "source_task_id": task_id, "source_instance_id": instance_id,
        "mother_problem_id": f"FrontierOR::{task_id}", "origin_group": index["origin_group"],
        "origin_paper": index["origin_paper"], "family_tags": index["family_tags"],
        "structure_tags": index["structure_tags"], "source_root": str(root),
        "source_hashes": {f"tasks/{task_id}/{relative}": index["assets"][relative]["sha256"] for relative in relatives},
        "representation": mapping.get("representation", mapping.get("formulation", "hand_translated_source_linear_model")),
        "scope": "fixed-model preparation and independent algebraic checks; no upstream code, solver, or LLM executed",
        "formal_experiment_admission": False,
    }
    # The agent receives only a generated matrix, original task prose and a
    # whitelist of math data.  No gold solution, checker, source program, logs,
    # generation hints or incumbent objective enter the agent input tree.
    agent_files = {
        "problem_description.txt": payloads["problem_description.txt"],
        "instance.json": json.dumps(clean, ensure_ascii=False, allow_nan=False).encode(),
        "input_contract.txt": (
            "Task mode: fixed-model toolchain routing. model.mps defines the supplied formulation.\n"
            "instance.json contains only the mathematical inputs used by this handwritten adapter.\n"
            f"Source task: {task_id}; representation: {provenance['representation']}.\n"
            "Source metadata may describe a different equivalent representation; consult the supplied matrix.\n"
        ).encode(),
    }
    provenance["agent_payload_sha256"] = {k: hashlib.sha256(v).hexdigest() for k, v in agent_files.items()}
    return PreparedTask(adapter_id=f"frontieror-linear:{task_id}:v1", provenance=provenance,
                        model=model, source_data=clean, mapping=mapping, agent_files=agent_files)


def decode(task: PreparedTask, values):
    values = checked_values(task.model, values)
    task_id = task.provenance["source_task_id"]
    module = _module(task_id)
    return (_gang_decode(task.source_data, values) if module is None else
            module.decode(task_id, task.source_data, task.mapping, values))


def verify(task: PreparedTask, values) -> EvalResult:
    try:
        values = checked_values(task.model, values)
        task_id = task.provenance["source_task_id"]
        module = _module(task_id)
        return (_gang_verify(task.source_data, values) if module is None else
                module.verify(task_id, task.source_data, task.mapping, values))
    except (SourceTaskError, KeyError, TypeError, ValueError, OverflowError, IndexError) as exc:
        return EvalResult(False, None, [str(exc)])


def reference_values(task: PreparedTask, solution):
    """Offline witness conversion.  Gold input is never read during prepare."""
    task_id = task.provenance["source_task_id"]
    module = _module(task_id)
    return (_gang_reference(task.source_data, solution) if module is None else
            module.reference_values(task_id, task.source_data, task.mapping, solution))


def verify_source_solution(task: PreparedTask, solution) -> EvalResult:
    try:
        values = reference_values(task, solution)
        result = verify(task, values)
        # Some original schemas encode objective as z_max or num_bins; those
        # variables are already checked/recomputed by the business verifier.
        if "objective_value" in solution:
            claimed = finite_number(solution["objective_value"], "declared source objective")
            if result.feasible and abs(claimed - result.objective) > objective_tolerance(
                    claimed, result.objective, abs_tol=1e-5, rel_tol=1e-8):
                return EvalResult(False, result.objective, ["declared source objective mismatch"])
        return result
    except (SourceTaskError, KeyError, TypeError, ValueError, OverflowError, IndexError) as exc:
        return EvalResult(False, None, [str(exc)])


def _integer(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= 2**32 - 1:
        raise SourceTaskError(f"{label} must be an integer in [{minimum}, 2**32-1]")
    return value


def _vector(value, n, label, *, nonnegative=True):
    if not isinstance(value, list) or len(value) != n:
        raise SourceTaskError(f"{label} must contain {n} values")
    out = [finite_number(v, label) for v in value]
    if nonnegative and any(v < 0 for v in out):
        raise SourceTaskError(f"{label} must be nonnegative")
    return out


def _gang_build(data):
    n = _integer(data.get("N"), "N", 1)
    second = data.get("second_stage")
    if not isinstance(second, dict) or not isinstance(second.get("demand_distribution"), dict):
        raise SourceTaskError("second_stage.demand_distribution must be an object")
    demand = second["demand_distribution"]
    count = _integer(demand.get("num_scenarios"), "num_scenarios", 1)
    variable_count = n + count * (n * n + 3 * n)
    if variable_count > MAX_MODEL_VARIABLES:
        raise SourceResourceError(f"{variable_count} extensive-form LP variables exceed {MAX_MODEL_VARIABLES}; all scenarios retained")
    seed = _integer(data.get("seed", 42), "seed")
    h = _vector(second.get("holding_costs"), n, "holding_costs")
    p = _vector(second.get("penalty_costs"), n, "penalty_costs")
    matrices = {}
    for key in ("transshipment_costs_mean", "transshipment_costs_std"):
        value = second.get(key)
        if not isinstance(value, list) or len(value) != n:
            raise SourceTaskError(f"{key} must have N rows")
        matrices[key] = [_vector(row, n, key) for row in value]
    scenarios = demand.get("scenarios")
    if not isinstance(scenarios, list) or len(scenarios) != count:
        raise SourceTaskError("scenarios must contain num_scenarios rows")
    scenarios = [_vector(row, n, "demand scenario") for row in scenarios]
    probabilities = _vector(demand.get("probabilities"), count, "probabilities")
    if abs(math.fsum(probabilities) - 1) > 1e-4:
        raise SourceTaskError("scenario probabilities must sum to one within source decimal rounding")
    links, seen = [], set()
    for pair in second.get("random_cost_links", []):
        if not isinstance(pair, list) or len(pair) != 2:
            raise SourceTaskError("random_cost_links must contain ordered pairs")
        i, j = (_integer(v, "random link endpoint") for v in pair)
        if i >= n or j >= n or i == j or (i, j) in seen:
            raise SourceTaskError("random cost links must be unique nonself valid endpoints")
        links.append([i, j]); seen.add((i, j))
    # Source reference explicitly infers independent random costs from the seed:
    # NumPy RandomState/MT19937 normal draws in scenario then listed-link order,
    # clipping at zero.  This is recorded, not presented as a paper guarantee.
    import numpy as np
    rng = np.random.RandomState(seed)
    costs = []
    for sc in range(count):
        row = [r[:] for r in matrices["transshipment_costs_mean"]]
        for i, j in links:
            std = matrices["transshipment_costs_std"][i][j]
            if std > 0:
                row[i][j] = max(float(rng.normal(row[i][j], std)), 0.0)
        costs.append(row)
    clean = {"N": n, "seed": seed, "holding_costs": h, "penalty_costs": p,
             **matrices, "random_cost_links": links, "scenarios": scenarios,
             "probabilities": probabilities, "scenario_costs": costs,
             "cost_realization_convention": "upstream inferred RandomState(seed) normal draws, scenario-major/link-list order, clipped at zero"}
    model = LinearModel()
    for i in range(n):
        model.add_variable(f"s_{i}")
    objective = {}
    for sc in range(count):
        for i in range(n):
            for prefix in ("e", "f", "q", "r"):
                model.add_variable(f"{prefix}_{sc}_{i}")
            objective[f"e_{sc}_{i}"] = probabilities[sc] * h[i]
            objective[f"r_{sc}_{i}"] = probabilities[sc] * p[i]
            for j in range(n):
                if i != j:
                    name = model.add_variable(f"t_{sc}_{i}_{j}")
                    objective[name] = probabilities[sc] * costs[sc][i][j]
        for i in range(n):
            model.add_constraint(f"stock_{sc}_{i}", {f"s_{i}": -1, f"f_{sc}_{i}": 1, f"e_{sc}_{i}": 1,
                **{f"t_{sc}_{i}_{j}": 1 for j in range(n) if i != j}}, "==", 0)
            model.add_constraint(f"demand_{sc}_{i}", {f"f_{sc}_{i}": 1, f"r_{sc}_{i}": 1,
                **{f"t_{sc}_{j}_{i}": 1 for j in range(n) if i != j}}, "==", scenarios[sc][i])
            model.add_constraint(f"replenish_{sc}_{i}", {f"e_{sc}_{i}": 1, f"q_{sc}_{i}": 1, f"s_{i}": -1}, "==", 0)
        model.add_constraint(f"system_{sc}", {f"{prefix}_{sc}_{i}": 1 for prefix in ("r", "q") for i in range(n)}, "==", math.fsum(scenarios[sc]))
    model.set_objective(objective)
    return clean, model, {"representation": "full_two_stage_saa_extensive_LP_with_source_seeded_cost_realizations"}


def _gang_verify(data, values):
    n = data["N"]
    expected = {f"s_{i}" for i in range(n)}
    for sc in range(len(data["scenarios"])):
        expected.update(f"{prefix}_{sc}_{i}" for prefix in ("e", "f", "q", "r") for i in range(n))
        expected.update(f"t_{sc}_{i}_{j}" for i in range(n) for j in range(n) if i != j)
    if not isinstance(values, Mapping) or set(values) != expected:
        return EvalResult(False, None, ["source witness must contain exactly all physical recourse variables"])
    values = {name: finite_number(value, name) for name, value in values.items()}
    if any(value < -feasibility(value, 0, abs_tol=1e-6, rel_tol=0) for value in values.values()):
        return EvalResult(False, None, ["source nonnegative stock/recourse domain violated"])
    violations, objective_terms = [], []
    def equal(lhs, rhs, label):
        if not math.isfinite(lhs) or abs(lhs-rhs) > feasibility(lhs, rhs, abs_tol=1e-6, rel_tol=1e-9):
            violations.append(label)
    for sc, demand in enumerate(data["scenarios"]):
        for i in range(n):
            outgoing = math.fsum(values[f"t_{sc}_{i}_{j}"] for j in range(n) if i != j)
            incoming = math.fsum(values[f"t_{sc}_{j}_{i}"] for j in range(n) if i != j)
            equal(values[f"f_{sc}_{i}"] + outgoing + values[f"e_{sc}_{i}"], values[f"s_{i}"], f"stock allocation {sc},{i}")
            equal(values[f"f_{sc}_{i}"] + incoming + values[f"r_{sc}_{i}"], demand[i], f"demand satisfaction {sc},{i}")
            equal(values[f"e_{sc}_{i}"] + values[f"q_{sc}_{i}"], values[f"s_{i}"], f"replenishment balance {sc},{i}")
            objective_terms += [data["probabilities"][sc] * data["holding_costs"][i] * values[f"e_{sc}_{i}"],
                                data["probabilities"][sc] * data["penalty_costs"][i] * values[f"r_{sc}_{i}"]]
            objective_terms += [data["probabilities"][sc] * data["scenario_costs"][sc][i][j] * values[f"t_{sc}_{i}_{j}"] for j in range(n) if i != j]
        equal(math.fsum(values[f"r_{sc}_{i}"] + values[f"q_{sc}_{i}"] for i in range(n)), math.fsum(demand), f"system balance {sc}")
    objective = math.fsum(objective_terms)
    return EvalResult(not violations, objective, violations[:100])


def _gang_decode(data, values):
    n = data["N"]
    return {"s": [values[f"s_{i}"] for i in range(n)],
            "objective_value": _gang_verify(data, values).objective,
            "scenarios": [{**{prefix: [values[f"{prefix}_{sc}_{i}"] for i in range(n)] for prefix in ("e", "f", "q", "r")},
                           "t": [[values[f"t_{sc}_{i}_{j}"] if i != j else 0 for j in range(n)] for i in range(n)]}
                          for sc in range(len(data["scenarios"]))]}


def _gang_reference(data, solution):
    n = data["N"]
    values = {f"s_{i}": finite_number(v, "s") for i, v in enumerate(_vector(solution.get("s"), n, "s", nonnegative=False))}
    scenarios = solution.get("scenarios")
    if not isinstance(scenarios, list) or len(scenarios) != len(data["scenarios"]):
        raise SourceTaskError("source witness requires every scenario")
    for sc, detail in enumerate(scenarios):
        for prefix in ("e", "f", "q", "r"):
            for i, value in enumerate(_vector(detail.get(prefix), n, prefix, nonnegative=False)):
                values[f"{prefix}_{sc}_{i}"] = value
        trans = detail.get("t")
        if not isinstance(trans, list) or len(trans) != n:
            raise SourceTaskError("source transship matrix requires N rows")
        for i, row in enumerate(trans):
            for j, value in enumerate(_vector(row, n, "transshipment", nonnegative=False)):
                if i != j:
                    values[f"t_{sc}_{i}_{j}"] = value
                elif abs(value) > feasibility(value, 0, abs_tol=1e-6, rel_tol=0):
                    raise SourceTaskError("source self-transship must be zero")
    return values


# Frozen metadata/hashes are appended from the already audited acquisition
# catalogue.  This index contains no reference solutions or target objectives.
SOURCE_INDEX = {'araujo2015': {'assets': {'feasibility_check.py': {'bytes': 19503,
                                                    'sha256': 'b4db205ccb501d1a422e2c05fd7317e6f57ce6e6d820172f533391913e0514f8'},
                           'gurobi_code.py': {'bytes': 7482,
                                              'sha256': '9b0b3c10a1bdfb7a2b648a48f0e09dfd52c7309e4043b8f439bd47b712ef7080'},
                           'instance/large_instance_1.json': {'bytes': 9148,
                                                              'sha256': 'bca6f7ae80e6f37031149fe96bcbb3710134b9e0dd9c099b80fdeb620c33fb14'},
                           'instance/large_instance_2.json': {'bytes': 9460,
                                                              'sha256': '0d77f8e44b98d66148ee451d97e8f3ca12a6da2bbb5b722eff0888ec5bee0a81'},
                           'instance/large_instance_3.json': {'bytes': 9447,
                                                              'sha256': 'cb2b562a9bc9552ddaeed2447355a5c188b7d32d948dd5e9314d17acca0cbaeb'},
                           'instance/large_instance_4.json': {'bytes': 8828,
                                                              'sha256': '689f9b2222c649201614e7dac1dce0385a853d8f845dc9cbac91bc555405756b'},
                           'instance/large_instance_5.json': {'bytes': 9337,
                                                              'sha256': 'bec7e85bb2abada395e4a30f1fb8c5f3282f8ab5fb48fae7e7b1196e827387c3'},
                           'instance/tiny_instance.json': {'bytes': 1394,
                                                           'sha256': 'd37b1c9133d1a8969c8fc4c9e80fcfc75791e1bcbcc4a6874ab79f91afd2b61b'},
                           'instance_schema.json': {'bytes': 1160,
                                                    'sha256': 'e4b56017dd768dfed6602c550f24f8cc2c5fd70d240395b877243f0d09fd3888'},
                           'mathematical_formulation.md': {'bytes': 2738,
                                                           'sha256': '3a17b33e16a6b39ad5a51820ccb63c79f0032539fc21e99be880d77573510036'},
                           'problem_description.txt': {'bytes': 2707,
                                                       'sha256': '43826363982104c056b5a0f0d4ec5339664c71e3c23285af3539113572ba67d5'},
                           'solution_schema.json': {'bytes': 683,
                                                    'sha256': '4f8c66c2913b8b85905e5243e451b9eaabca8e7dafcff90d3c48440db30e66db'}},
                'family_tags': ['lotsizing'],
                'origin_group': 'FrontierOR:metadata_origin:doi:10.1287/ijoc.2014.0636',
                'origin_paper': {'source_link': 'https://pubsonline.informs.org/doi/10.1287/ijoc.2014.0636',
                                 'title': 'Period Decompositions for the Capacitated Lot Sizing Problem with '
                                          'Setup Times',
                                 'year': 2015},
                'structure_tags': ['capacitated_lot_sizing', 'setup_time', 'purchased_initial_inventory']},
 'barnhart2000': {'assets': {'feasibility_check.py': {'bytes': 22398,
                                                      'sha256': '43de7c6d2520e9dd1257b7b1b79e4bf47dfee6a1fae22546adfbd933b113b1a7'},
                             'gurobi_code.py': {'bytes': 7518,
                                                'sha256': 'f267681be6bc5311fd365f4f7a0b0f0bc5721c26067f4de8be5ade95dd9c7285'},
                             'instance/large_instance_1.json': {'bytes': 117848,
                                                                'sha256': 'c8956f449a47a159bed55b94635f62c734b9c2be0496d7455a68a23e68fc1c52'},
                             'instance/large_instance_2.json': {'bytes': 117871,
                                                                'sha256': 'f82d1f2fec0b72b980d1499dfa5bea04efd81833831be4d07ebc443d0b3ef98d'},
                             'instance/large_instance_3.json': {'bytes': 117789,
                                                                'sha256': '809b0f291161f27cf36da2f37ec275487ebf3761bd5cc978a8732858d80d5d96'},
                             'instance/large_instance_4.json': {'bytes': 117833,
                                                                'sha256': '192cabc44d8af2c14f37f65fc3db8e1d178efdd6ce31b02b4d7398371cccd6ef'},
                             'instance/large_instance_5.json': {'bytes': 117828,
                                                                'sha256': '8edd9796644c92ff067fe439db6d9a0aa59ab5a59e3acb0869fc9e0343713414'},
                             'instance/tiny_instance.json': {'bytes': 6957,
                                                             'sha256': '483f7ac69127be4feb8faad5ffa5f63d3687d3480c392a33f36b6f11e0600835'},
                             'instance_schema.json': {'bytes': 1449,
                                                      'sha256': '2668a2c7db5af882e7b6d685cba40793cc4bd188a19695bd62c84335ccea9308'},
                             'mathematical_formulation.md': {'bytes': 1269,
                                                             'sha256': '43b3f27097fefa31b266d98c8c1cd454cb4e476ec639cf26d6eef802ec37d206'},
                             'problem_description.txt': {'bytes': 2366,
                                                         'sha256': '0f37f68ec5d024a327bd17c151b9275b977bbdb68b31f225b170ed723377055f'},
                             'solution_schema.json': {'bytes': 702,
                                                      'sha256': '9dd1ec182b14afa5e26747c0de1d304d5f53804eb34dd68bfcb0c23948ec4ffd'}},
                  'family_tags': ['mincostflow'],
                  'origin_group': 'FrontierOR:metadata_origin:doi:10.1287/opre.48.2.318.12378',
                  'origin_paper': {'source_link': 'https://doi.org/10.1287/opre.48.2.318.12378',
                                   'title': 'Using Branch-and-Price-and-Cut to Solve Origin-Destination '
                                            'Integer Multicommodity Flow Problems',
                                   'year': 2000},
                  'structure_tags': ['unsplittable_multicommodity_flow', 'rejection_option']},
 'bettinelli2017': {'assets': {'feasibility_check.py': {'bytes': 14657,
                                                        'sha256': '0e00138208de1da161f7de81de9d9ad55cd795160c2aec5daf439b137f0b9bcb'},
                               'gurobi_code.py': {'bytes': 6857,
                                                  'sha256': '05a89332450ee779a1946648f9c55924fd5c288bfb514c3a2d498f0ae283dc6b'},
                               'instance/large_instance_1.json': {'bytes': 2606338,
                                                                  'sha256': 'a2ea5915eb436dde5d50870ab4c094124cc0e6984436877b138c83e06a541078'},
                               'instance/large_instance_2.json': {'bytes': 531681,
                                                                  'sha256': '20e753e02f83538d6be6754c46a0db2cc08cae8dc9f377ce3ca956cfb6bff90f'},
                               'instance/large_instance_3.json': {'bytes': 1568360,
                                                                  'sha256': 'a01161e6b99ad1a1bcb521d53298d303559202ef9f5685963d8b850652a69dc3'},
                               'instance/large_instance_4.json': {'bytes': 3638284,
                                                                  'sha256': 'c4dbef26975249e939e5a9bca78e450bef632bc0dcdce97540bdaf58d1d2119f'},
                               'instance/large_instance_5.json': {'bytes': 4672212,
                                                                  'sha256': '14ea1188d97c1ee5763f0ce1e957480deb75a699e5433dcd08019987608344fb'},
                               'instance/tiny_instance.json': {'bytes': 22569,
                                                               'sha256': 'b8c3058542fab249cf370594be88a08a871058a961b3b18bc15430c9e61b209a'},
                               'instance_schema.json': {'bytes': 691,
                                                        'sha256': '3cc7e8500d710534a5e267ed93e2f5e3a3abcc79e39d8fdae3202eae0684fbaf'},
                               'mathematical_formulation.md': {'bytes': 1887,
                                                               'sha256': '9398e1cdc99c5cee933b25bb05b5671aa663e45a308cd898f04ef7418ca32d3a'},
                               'problem_description.txt': {'bytes': 1347,
                                                           'sha256': '65fa9810a5fe346ab81d92406a77f06133d9bd0e80d8399d5b99a7efbe2838f5'},
                               'solution_schema.json': {'bytes': 191,
                                                        'sha256': 'b8397cd7334b43deb277dbdc20a0dbf7e5e929d1219bf78133c1baa71b4c6c0d'}},
                    'family_tags': ['knapsack'],
                    'origin_group': 'FrontierOR:metadata_origin:doi:10.1287/ijoc.2016.0742',
                    'origin_paper': {'source_link': 'https://pubsonline.informs.org/doi/10.1287/ijoc.2016.0742',
                                     'title': 'A Branch-and-Bound Algorithm for the Knapsack Problem with '
                                              'Conflict Graph',
                                     'year': 2017},
                    'structure_tags': ['conflict_knapsack', 'packing_with_graph_conflicts']},
 'brandao2016': {'assets': {'feasibility_check.py': {'bytes': 15600,
                                                     'sha256': '45a578173c3d63a46ece4fe0045a746b78ea270adc3c29aadce46dfc97fc749a'},
                            'gurobi_code.py': {'bytes': 15015,
                                               'sha256': 'b7d8edb1f6e5e6b0e9c210f0a35ff358287fbb9ea93fa6a1945c3f80c9432ef2'},
                            'instance/large_instance_1.json': {'bytes': 6720,
                                                               'sha256': '249ca7f50c8500454940cfb411f82d72ee8f1db9582967ecf04c7f7fe5a7dca8'},
                            'instance/large_instance_2.json': {'bytes': 6685,
                                                               'sha256': '0369a1b3234c8d2aa21390f223cbd4b5ea24e1e5eef99596c697527de2ff9171'},
                            'instance/large_instance_3.json': {'bytes': 6780,
                                                               'sha256': '8a384ae9eee2fe3be8916b15942885b5c86c7c7c03df2c1ce10213177bf2d7c5'},
                            'instance/large_instance_4.json': {'bytes': 6990,
                                                               'sha256': 'dff6d1ec11e7083a6a7f4e8eeec72d535bcff77f4e284fc864d0f290ddb46887'},
                            'instance/large_instance_5.json': {'bytes': 5115,
                                                               'sha256': '130151699dd3e6376b5ea61d6d02fa4e0b16526edde5f3fdd5439ff0200d36f6'},
                            'instance/tiny_instance.json': {'bytes': 3223,
                                                            'sha256': '709511fd5c03a481962ef364d81505b82df6c1a7272d142026a9e79dfa0eaff6'},
                            'instance_schema.json': {'bytes': 455,
                                                     'sha256': '99c9d719d7fae9d2aefd928be115224036434de677e5c3ddc92e806d22edfba2'},
                            'mathematical_formulation.md': {'bytes': 2219,
                                                            'sha256': '4fdcf370cc2ec413978a00b4dbae80a6e50e5409d1faa311cf1fd8dcb2a15b17'},
                            'problem_description.txt': {'bytes': 744,
                                                        'sha256': 'baa2b3b193df5d7b4d79915fd7fe7384595a305f5a58ae55bd0a6c6ed3b8f4c5'},
                            'solution_schema.json': {'bytes': 315,
                                                     'sha256': 'e5c84bb3512ca098a3b279075b3f9c9d853708aad5f6631fdad82bd5d1d699a9'}},
                 'family_tags': ['binpacking'],
                 'origin_group': 'FrontierOR:metadata_origin:url:https://www.sciencedirect.com/science/article/abs/pii/s0305054815002762',
                 'origin_paper': {'source_link': 'https://www.sciencedirect.com/science/article/abs/pii/S0305054815002762',
                                  'title': 'Bin Packing and Related Problems: General Arc-flow Formulation '
                                           'with Graph Compression',
                                  'year': 2016},
                 'structure_tags': ['one_dimensional_bin_packing', 'integer_item_count_assignment']},
 'chebil2015': {'assets': {'feasibility_check.py': {'bytes': 13560,
                                                    'sha256': 'e4a36e144386ab2d28368ce20659020b9900b09c93608a259013d49193644249'},
                           'gurobi_code.py': {'bytes': 4322,
                                              'sha256': '235a8e5affc79eaa6c980bb477082c773c12cb5c041fdbc751761eb8c96ef232'},
                           'instance/large_instance_1.json': {'bytes': 901743,
                                                              'sha256': '25b79acff2bf14f11078baafe4523b7910199c9e6f542bf5467bed56ac2a8b01'},
                           'instance/large_instance_2.json': {'bytes': 902620,
                                                              'sha256': '24d23f933b97f2156e898fb94eac4abc05c2740d6da62b6b961483f226a28470'},
                           'instance/large_instance_3.json': {'bytes': 900645,
                                                              'sha256': '910b1719e833357fe83dc8b7dfd202918ec33474a4ae88b2a42595623cc9e264'},
                           'instance/large_instance_4.json': {'bytes': 901726,
                                                              'sha256': '9a11bee4898bc266e20ca928112fb7fa511051c0bd46afc6c411cf11e2eaa735'},
                           'instance/large_instance_5.json': {'bytes': 900669,
                                                              'sha256': '3ac816695ccc39894652ea333a843b13c68b1d17302baada75f8e2f322ebc205'},
                           'instance/tiny_instance.json': {'bytes': 45309,
                                                           'sha256': '3e4648b9f58fafa9d03488fac31150eafdc264564b728c568e72b301e78e69e5'},
                           'instance_schema.json': {'bytes': 832,
                                                    'sha256': 'ff908c54b599f61094e090339fd549c09a8f71033f9b7f72f281d702ffe0c172'},
                           'mathematical_formulation.md': {'bytes': 1523,
                                                           'sha256': 'e77ae32eeedccfda7fcec4485add79238f8f91caa000a05676846262709698dc'},
                           'problem_description.txt': {'bytes': 1422,
                                                       'sha256': '12fdd892bb899cc13f54074203047b3b95ca55f48378c9a45831b35a3b1f21be'},
                           'solution_schema.json': {'bytes': 618,
                                                    'sha256': '250d1a46a868b1000f2c101460d07004fe74f95f021036f89003ea660b240c4d'}},
                'family_tags': ['knapsack'],
                'origin_group': 'FrontierOR:metadata_origin:url:https://www.sciencedirect.com/science/article/abs/pii/s0305054815001215',
                'origin_paper': {'source_link': 'https://www.sciencedirect.com/science/article/abs/pii/S0305054815001215',
                                 'title': 'A dynamic programming algorithm for the Knapsack Problem with '
                                          'Setup',
                                 'year': 2015},
                'structure_tags': ['setup_knapsack', 'family_activation']},
 'chebil2019': {'assets': {'feasibility_check.py': {'bytes': 15738,
                                                    'sha256': 'e82b140a95ebdccdf48e4cfca5bb57c57033601d4b80382d45b1f8ac545f0d82'},
                           'gurobi_code.py': {'bytes': 4842,
                                              'sha256': 'ae526f11887804054f8e340e66d178dabfee85a7aa42a56f71cc3c61f8802aec'},
                           'instance/large_instance_1.json': {'bytes': 4709520,
                                                              'sha256': 'a04d0b58db2bd818ee55572c8b633baaa5d62367d9ddd5513e117207eacb1091'},
                           'instance/large_instance_2.json': {'bytes': 4892480,
                                                              'sha256': 'e5627cc620d886665f3b119c50c3dd27fb2cde597ae5c1141716551b8606d6b6'},
                           'instance/large_instance_3.json': {'bytes': 4893963,
                                                              'sha256': '2175f6b357b9e6cdc00e6147a768ba832a1bb6c3412f5c423b432a63d2db705e'},
                           'instance/large_instance_4.json': {'bytes': 4703404,
                                                              'sha256': 'a4af1bd926495e9118caf62a0a7b73f7c458c26224140275f994358975f587fb'},
                           'instance/large_instance_5.json': {'bytes': 4703923,
                                                              'sha256': 'f5bdc631d020061c39e1e1c744c71c53123337085f2a83c4a04a845385eb2ccd'},
                           'instance/tiny_instance.json': {'bytes': 47415,
                                                           'sha256': '8efaa0b85592b30e80318c664a81784eed9e620c4c9c809b52b23257b8509d23'},
                           'instance_schema.json': {'bytes': 865,
                                                    'sha256': '48c1bc7b153af5544a01417d0e3ccddaa28bb2747d682191956905e4c2554681'},
                           'mathematical_formulation.md': {'bytes': 1566,
                                                           'sha256': 'af63348fb866ba9b244683adc8b0ad8bf65d0e59a26d6307555fc5b70ac2b77b'},
                           'problem_description.txt': {'bytes': 1250,
                                                       'sha256': '2877794e6f0d581f8cbf3f4cb172f5aa5eb184bc07e333839871fba560174bcb'},
                           'solution_schema.json': {'bytes': 479,
                                                    'sha256': 'eb8300003e6e35a25c5b51e34c284b2816fae6380b92128d05ac373466620c07'}},
                'family_tags': ['knapsack'],
                'origin_group': 'FrontierOR:metadata_origin:doi:10.1016/j.cor.2016.11.015',
                'origin_paper': {'source_link': 'https://doi.org/10.1016/j.cor.2016.11.015',
                                 'title': 'An exact approach for the 0–1 Knapsack Problem with Setups',
                                 'year': 2017},
                'structure_tags': ['setup_knapsack', 'family_activation']},
 'furini2019': {'assets': {'feasibility_check.py': {'bytes': 15709,
                                                    'sha256': '45bc3c96e612dca28404f96c7b54f4a8dd5df541802bd5d353bd2aa07fa599ba'},
                           'gurobi_code.py': {'bytes': 4317,
                                              'sha256': '1b11c7ed626464db09330a3aaf7a343a66baf9fdf81d0b29bf2644bc8985e83b'},
                           'instance/large_instance_1.json': {'bytes': 8346666,
                                                              'sha256': 'd3b518a65253d1f4ac349ad7728ca535a2188ebf3f801b6dc4f02c4aed300efc'},
                           'instance/large_instance_2.json': {'bytes': 5568403,
                                                              'sha256': '9062a9b5d9b40c905e4b6674f35b8b9b088cebacaea04b8d056e6fa50c79243c'},
                           'instance/large_instance_3.json': {'bytes': 2790430,
                                                              'sha256': '1c6b2b4738d07c0e62569bce420c8f1d946ce9460e981fc84b9dd7dae9c565a2'},
                           'instance/large_instance_4.json': {'bytes': 7100475,
                                                              'sha256': '1bda2388629ea33118ca274710a1bef55ce7fc58ee1f88cd089a94d2c1dbb9c8'},
                           'instance/large_instance_5.json': {'bytes': 8346555,
                                                              'sha256': '0b965309f912b48c8561c944f743c26bb9677a15c839db727d47429af4fec8f9'},
                           'instance/tiny_instance.json': {'bytes': 7606,
                                                           'sha256': '3a732ee9526a96a13d2b243fdf957587df778eded5d14a7f069bf4c21b52b2c9'},
                           'instance_schema.json': {'bytes': 476,
                                                    'sha256': '560f63e312daa02483954acf7635acdc818b67bcfe37b44d98ca3884725ab87a'},
                           'mathematical_formulation.md': {'bytes': 930,
                                                           'sha256': '0056aa9c8a0f68938f3412f9c24d74b2ecd66c6bb4054c43af754f4cb2578ff4'},
                           'problem_description.txt': {'bytes': 721,
                                                       'sha256': '22615e2900dc37594bbc783e24c5b5ae70ac5db4714534caecb4222d95ff3732'},
                           'solution_schema.json': {'bytes': 166,
                                                    'sha256': '34894a21c489a740d6043d8e200aa6c76f3020fcabd536847c17dd761ef3aa7f'}},
                'family_tags': [],
                'origin_group': 'FrontierOR:metadata_origin:doi:10.1016/0305-0548(92)90067-f',
                'origin_paper': {'source_link': 'https://doi.org/10.1016/0305-0548(92)90067-f',
                                 'title': 'A Branch and Bound Algorithm for the Maximum Clique Problem',
                                 'year': 1992},
                'structure_tags': ['maximum_clique', 'complement_graph_set_packing']},
 'gangammanavar2020': {'assets': {'feasibility_check.py': {'bytes': 20693,
                                                           'sha256': '93817b4afc97cfeb945feee4cb71024fa9b79602d34e83d9b6ce8d2ef03768d8'},
                                  'gurobi_code.py': {'bytes': 9240,
                                                     'sha256': 'd8156dc9f3137e22b13b19d51bf2dfcb2dc189a5583e451d4205dd171f8924ee'},
                                  'instance/large_instance_1.json': {'bytes': 987346,
                                                                     'sha256': '311b2f57f5d1bf59d2f4814446023bfd0a9b97acb93ecc53815c623c761c618e'},
                                  'instance/large_instance_2.json': {'bytes': 965197,
                                                                     'sha256': 'ce87226c6879641275eecd46e9d333513bc2820f1b262880d8f06186dd2b673e'},
                                  'instance/large_instance_3.json': {'bytes': 964244,
                                                                     'sha256': 'a150dac009128ed2376e33c253081993eb247eec050742e574415e40988df878'},
                                  'instance/large_instance_4.json': {'bytes': 965078,
                                                                     'sha256': '1989292547b08146ff36736338e710a50c30ce1f41ac81807d9270eb8efc28d7'},
                                  'instance/large_instance_5.json': {'bytes': 965062,
                                                                     'sha256': 'd420169bfe99c9f562f4ae079210a657e33ae680d0d607a22a4e7f5aba6f9a54'},
                                  'instance/tiny_instance.json': {'bytes': 3202,
                                                                  'sha256': '9b87b49757acbfbccab28fcdee2d30be7f4c3c67c27096d6bf02cadb656f309e'},
                                  'instance_schema.json': {'bytes': 1791,
                                                           'sha256': '15bf4a652f700f27015e8cd595795b268d6ad83c0ae536da83a2d480f2316e19'},
                                  'mathematical_formulation.md': {'bytes': 3290,
                                                                  'sha256': '170984ff7648192f7b2e2992feb068ca8bcd63667866eff3e837752da53ec771'},
                                  'problem_description.txt': {'bytes': 3846,
                                                              'sha256': 'cb86d895b9467432586c999286f2ebd2efc441c4da8bdc06e5c807733e633aef'},
                                  'solution_schema.json': {'bytes': 1061,
                                                           'sha256': '190dc6c696da7d2c292613120c05d0e4edf475aaf48a461076f5383217236b00'}},
                       'family_tags': [],
                       'origin_group': 'FrontierOR:metadata_origin:doi:10.1287/ijoc.2019.0929',
                       'origin_paper': {'source_link': 'https://doi.org/10.1287/ijoc.2019.0929',
                                        'title': 'Stochastic Decomposition for Two-Stage Stochastic Linear '
                                                 'Programs with Random Cost Coefficients',
                                        'year': 2020},
                       'structure_tags': ['two_stage_stochastic_LP',
                                          'transshipment',
                                          'nonanticipative_inventory']},
 'garcia2011': {'assets': {'feasibility_check.py': {'bytes': 17640,
                                                    'sha256': '330c751f9cbb34649c68ad973586b21c844ccd8b36e5a0f776c2a969cc08a840'},
                           'gurobi_code.py': {'bytes': 6392,
                                              'sha256': '9107f7480c344edd225510eb0d194cc67f271bade5bd9222de082c50a3b3c5a5'},
                           'instance/large_instance_1.json': {'bytes': 11371,
                                                              'sha256': '4b4494367bdb763b9497d8dc06e632f8c4b8b22678cee99f5dee807c97558842'},
                           'instance/large_instance_2.json': {'bytes': 11578,
                                                              'sha256': '57122f2ad1c8b38a7699154cf31ce97c7ba71a131e6fe3c5a4c32210645c7a36'},
                           'instance/large_instance_3.json': {'bytes': 11185,
                                                              'sha256': '5c7beece75f9daf6cbf0e0ae883cbdc6f78ffb7f3123b1720c4253bda29e39d2'},
                           'instance/large_instance_4.json': {'bytes': 11576,
                                                              'sha256': 'c09536a2828aaf2d1fed5975574cd06a701654a1d7bd85fe2c7e0c69e68ec9c4'},
                           'instance/large_instance_5.json': {'bytes': 11516,
                                                              'sha256': '79f915a00330178d66a41d8156c97d2157dcf2283b4db75bd43f99d04b15d612'},
                           'instance/tiny_instance.json': {'bytes': 125145,
                                                           'sha256': '33a38f2fad8481fdb428c1c2897336d9f58d52c1636e67d25357bd4a8d413241'},
                           'instance_schema.json': {'bytes': 401,
                                                    'sha256': '47a80b9319060b601f8a1fe25104399e4f7a002cd9ea8118b829ae71f7e57563'},
                           'mathematical_formulation.md': {'bytes': 1242,
                                                           'sha256': '3d92c0497ca0f2a4015103e2f16bf903e8348cfb87e0146c9f5840a604100891'},
                           'problem_description.txt': {'bytes': 1252,
                                                       'sha256': 'eb37ecc2c76571d515bbf60476c0ef1e83f9cb7e65e21296b8768ce36f312633'},
                           'solution_schema.json': {'bytes': 434,
                                                    'sha256': '6cbaef0f30a71937569dd032f511ac84e407cdfb8ce9bf75568a65d5f8ea9c9d'}},
                'family_tags': ['facility'],
                'origin_group': 'FrontierOR:metadata_origin:doi:10.1287/ijoc.1100.0418',
                'origin_paper': {'source_link': 'https://pubsonline.informs.org/doi/10.1287/ijoc.1100.0418',
                                 'title': 'Solving Large p-Median Problems with a Radius Formulation',
                                 'year': 2011},
                'structure_tags': ['p_median', 'assignment_opening']},
 'hoffman1993': {'assets': {'feasibility_check.py': {'bytes': 19244,
                                                     'sha256': '321bff76bf51fcf30ff66d2847ac376a568dda5861d2a8a4e63605c6063039dd'},
                            'gurobi_code.py': {'bytes': 7013,
                                               'sha256': 'cb4fb894d7e6f83c6f239488c351ba5c80313a979879a9504b15c5e04f6750b1'},
                            'instance/large_instance_1.json': {'bytes': 2602564,
                                                               'sha256': '75d8c9bb2eee959abf1cf0d6c4eb993346916d4f3b0fa1b8c85b747d35852ceb'},
                            'instance/large_instance_2.json': {'bytes': 579763,
                                                               'sha256': '32cd2a199670ca0bf38c540f0f6b9d0453b942147e7edda2dcb58fb06aa6b0ab'},
                            'instance/large_instance_3.json': {'bytes': 1171365,
                                                               'sha256': 'a742ddd66d78d7a3412237f51398c29a3eb5e28eb6d2d1b1724cfac78ff1c762'},
                            'instance/large_instance_4.json': {'bytes': 4219379,
                                                               'sha256': '851a40e1bf3ee8f8ca49dbef89ce7326a65fa98ff2609eb4a0847f084e3b1c1a'},
                            'instance/large_instance_5.json': {'bytes': 6514338,
                                                               'sha256': 'f97145a9dd23e29efa2bdbde32694e0af137a4e86e20ef6ead7333daea63c29b'},
                            'instance/tiny_instance.json': {'bytes': 3078,
                                                            'sha256': '5bf883165945600510cba1b218ba49b3ffe2e7bd432cf9706cd4940e73b01c35'},
                            'instance_schema.json': {'bytes': 1306,
                                                     'sha256': '5196b8080c04bb820b6a0908a4e9405a07279c98e8153aa9996a1b827caf81de'},
                            'mathematical_formulation.md': {'bytes': 1091,
                                                            'sha256': '24ccf93e80a84d1101087e19290109f9bafb2ac57e06160535a55536092ae235'},
                            'problem_description.txt': {'bytes': 2401,
                                                        'sha256': 'a3bf9eba7f7bd577396cebddecf03d599bbd25604f9379c0dc6e7e14d1ea6fd0'},
                            'solution_schema.json': {'bytes': 301,
                                                     'sha256': 'f9092efb4aa948ad5970ceb2b9a926b6efe00fd4473ffdbc0e0d6bfc91ec2a92'}},
                 'family_tags': [],
                 'origin_group': 'FrontierOR:metadata_origin:doi:10.1287/mnsc.39.6.657',
                 'origin_paper': {'source_link': 'https://doi.org/10.1287/mnsc.39.6.657',
                                  'title': 'Solving Airline Crew Scheduling Problems by Branch-and-Cut',
                                  'year': 1993},
                 'structure_tags': ['crew_set_partitioning', 'base_quota']},
 'klose2005': {'assets': {'feasibility_check.py': {'bytes': 18608,
                                                   'sha256': '085dc2a492afef7923f7577505a7e089101df0bb958c035aff7f7a58b7108f09'},
                          'gurobi_code.py': {'bytes': 5957,
                                             'sha256': '32389d1995d6af536d215d613f6f6c469a2027b7d618c78b4fd1acfcd36d30c8'},
                          'instance/large_instance_1.json': {'bytes': 17350517,
                                                             'sha256': 'ffe1dac206046cc68e2f307cce2631655e49b695b72328cde2ae02aea7381020'},
                          'instance/large_instance_2.json': {'bytes': 17570617,
                                                             'sha256': 'f4657041dac5b37033fe5651bec41f56a69610f1d102d288a0687de980f099c9'},
                          'instance/large_instance_3.json': {'bytes': 16571343,
                                                             'sha256': '70db76284dee72895ddc3fff307db6ec772b862775c2ca598a601db06ce96ef0'},
                          'instance/large_instance_4.json': {'bytes': 17612283,
                                                             'sha256': '2b632eef0938468716382ca6e54ecb4b8ade4e57999ff49b6a51209844165e33'},
                          'instance/large_instance_5.json': {'bytes': 17355457,
                                                             'sha256': '534dea190879d91ac429e0b36d69aa9934754af021bf8b632692a1e7837ee93b'},
                          'instance/tiny_instance.json': {'bytes': 175678,
                                                          'sha256': '2002dc3c96c39b21bf80e2db91c1de641f259c7a7653fa3d5efa6b664495c12a'},
                          'instance_schema.json': {'bytes': 1387,
                                                   'sha256': 'c950ba34eb5fc877c0b38cda665f83e0a0f3f93f3c093f02f32ad00ee1f8f5fe'},
                          'mathematical_formulation.md': {'bytes': 1239,
                                                          'sha256': 'c250633a46351cff14cf54ed2ff3c3b4f22045a1ff542b3f528506ae10664e44'},
                          'problem_description.txt': {'bytes': 1974,
                                                      'sha256': 'd1644d7c476e5b5c447927bd3c6bea4e5e14a80fc364bc7dd530b2691fe69717'},
                          'solution_schema.json': {'bytes': 396,
                                                   'sha256': '6410f53ab5b84afa5b7017dd25962a5821d52b48fa953df39582f5c692967011'}},
               'family_tags': ['facility'],
               'origin_group': 'FrontierOR:metadata_origin:doi:10.1287/mnsc.1050.0410',
               'origin_paper': {'source_link': 'https://doi.org/10.1287/mnsc.1050.0410',
                                'title': 'Lower Bounds for the Capacitated Facility Location Problem Based '
                                         'on Column Generation',
                                'year': 2005},
               'structure_tags': ['capacitated_facility_location', 'continuous_demand_fractions']},
 'levin2017': {'assets': {'feasibility_check.py': {'bytes': 37293,
                                                   'sha256': '38ec6cfda32609df7c68c5a16058ed5496d5efa327186350a3d3514e34afdce0'},
                          'gurobi_code.py': {'bytes': 24299,
                                             'sha256': '11a576ab217a791bcb8f608b38df92507e836a841e8745da1057a1942c6e197e'},
                          'instance/large_instance_1.json': {'bytes': 304804,
                                                             'sha256': 'd2cbf57eaca9cf8e900c808f1e26f2463ebf2d21a30f390564ae8b17b6392805'},
                          'instance/large_instance_2.json': {'bytes': 297757,
                                                             'sha256': 'ae25601e2096ae7fb1bf3e47f7bd01c1834a4bdc6bccd81491e91485f70b69bb'},
                          'instance/large_instance_3.json': {'bytes': 186808,
                                                             'sha256': '3c0249270791f5da2f2b87b006a1fc6b1dc9ca4dd6c401eae0abc9537239278e'},
                          'instance/large_instance_4.json': {'bytes': 179762,
                                                             'sha256': '2e95b462bee0e7ab9e67c368dc1a5a4192ba88787eab691f2d9cdba0785fd4c0'},
                          'instance/large_instance_5.json': {'bytes': 120760,
                                                             'sha256': '3144de1370ff464c230387b6c3f015a1947384e71dcea927a62a12bb8677b801'},
                          'instance/tiny_instance.json': {'bytes': 11583,
                                                          'sha256': 'ca70b191c4c8ef121c6a74d0fff1618bf7480624e84098d6d95ffcee2089c37e'},
                          'instance_schema.json': {'bytes': 3606,
                                                   'sha256': 'aa5b0bd7ad5d0483270cc40cedbb55382cd8e248bd72b4786cdae1032ed5f71e'},
                          'mathematical_formulation.md': {'bytes': 6883,
                                                          'sha256': '496b6d83e4191da146746a18afca401e7a5e6c529bcf8d4feb949c35579decd0'},
                          'problem_description.txt': {'bytes': 7397,
                                                      'sha256': 'ba0d299492e979101e44d4e22ee4aca48bb9694706f90437ba38cbcbdd13addf'},
                          'solution_schema.json': {'bytes': 1478,
                                                   'sha256': '8893134ebf52b4d55c5c4f858de6b050e82ec4867a893dbbe89e6b8873083fe0'}},
               'family_tags': ['mincostflow'],
               'origin_group': 'FrontierOR:metadata_origin:doi:10.1016/j.trc.2017.06.020',
               'origin_paper': {'source_link': 'https://doi.org/10.1016/j.trc.2017.06.020',
                                'title': 'Congestion-aware system optimal route choice for shared autonomous '
                                         'vehicles',
                                'year': 2017},
               'structure_tags': ['time_expanded_transportation_LP',
                                  'cumulative_flow',
                                  'parking_and_wave_capacity']},
 'pinnoi1997': {'assets': {'feasibility_check.py': {'bytes': 18335,
                                                    'sha256': 'c108fe5d2c3acee4162a6bc724e458dcab74612fab1434e47be2aa4c1b764415'},
                           'gurobi_code.py': {'bytes': 8948,
                                              'sha256': '82c54c78a42770a65607b39e2c070b52d3a027aadf3124ff4b6ec644d2fb1e3f'},
                           'instance/large_instance_1.json': {'bytes': 6425,
                                                              'sha256': '9e4d466ec2cebf45f9a2b8a11419dda8370ebefeb15b90c233d5d38ce813c711'},
                           'instance/large_instance_2.json': {'bytes': 5960,
                                                              'sha256': 'd28092bbef23007ac9e1ebc47f8f0ea2062fba9c5ee3a10350345ad3e49917e9'},
                           'instance/large_instance_3.json': {'bytes': 5936,
                                                              'sha256': '644f8fc43d49301ca212d1bc277b4fe7b848c60d13c72f1c94eccd1289c5e5b4'},
                           'instance/large_instance_4.json': {'bytes': 5938,
                                                              'sha256': 'bef118b8a512ac0b4f40d4ca24afbd62f413a4c9c8112bfc83c8af964f1fc4f1'},
                           'instance/large_instance_5.json': {'bytes': 5958,
                                                              'sha256': 'ce1ab645e206787078a41cdd3a7fe1ca4ad63a2300dcd7b671db56847b25d4d7'},
                           'instance/tiny_instance.json': {'bytes': 855,
                                                           'sha256': 'a8ece039eabdd2f0ee4cd5c5f97a21f71b50e79d15bf3f36e59ab1a4e7b170a9'},
                           'instance_schema.json': {'bytes': 1147,
                                                    'sha256': '554e8ce74ef7d2c7e108a2bee5fffcffa0eef5b0b68d23cbb35ef97f9d5454f7'},
                           'mathematical_formulation.md': {'bytes': 2556,
                                                           'sha256': '397c2172685fd93201bf0bdac19732853ded2e3b9e233f9d7453d7a41dc34614'},
                           'problem_description.txt': {'bytes': 2846,
                                                       'sha256': 'cbe2560b0d6bc51b478feba3e8f159472ed4d132ebcd1b72798a56e5458c88bc'},
                           'solution_schema.json': {'bytes': 182,
                                                    'sha256': '5a255a496fa1149d34e3818ff17dbf0664db49a527b724083b18990aa7879e28'}},
                'family_tags': [],
                'origin_group': 'FrontierOR:metadata_origin:doi:10.1287/ijoc.9.4.335',
                'origin_paper': {'source_link': 'https://doi.org/10.1287/ijoc.9.4.335',
                                 'title': 'A Branch and Cut Approach for Workload Smoothing on Assembly '
                                          'Lines',
                                 'year': 1997},
                'structure_tags': ['assembly_line_balancing', 'precedence', 'maximum_idle_minimization']},
 'roberti2015': {'assets': {'feasibility_check.py': {'bytes': 18864,
                                                     'sha256': '3a4bd5b5863695d613cc85b8439af5b1cc1066c6c5e06abfdf0dea0233937f35'},
                            'gurobi_code.py': {'bytes': 5319,
                                               'sha256': 'c8dee6a963f36ac95dc0b801cf09034b3d49798c0f81363616afc1286ee2d334'},
                            'instance/large_instance_1.json': {'bytes': 172880,
                                                               'sha256': '6e4ed1a5ee7ae25df617b949d68550d5bb8d119d7b93f3a58b55fcc2dc09b319'},
                            'instance/large_instance_2.json': {'bytes': 226843,
                                                               'sha256': 'bb71da0e01e60df70aeec5ff9ee19f818a12ddf15c4501b85797dae3afcbc33c'},
                            'instance/large_instance_3.json': {'bytes': 226777,
                                                               'sha256': 'cd15af43070b40a9ce431f82f0605334a64735681e4785194a109dc51f976ae4'},
                            'instance/large_instance_4.json': {'bytes': 159535,
                                                               'sha256': '03263e8d298abe69991d7a15d9f4b48e3d032e5529f965a0d44830051979fea7'},
                            'instance/large_instance_5.json': {'bytes': 230824,
                                                               'sha256': 'cd8f4547f0bd963e80ed9a8d079a7b3531400c94b48083855768d3b19963ec54'},
                            'instance/tiny_instance.json': {'bytes': 4384,
                                                            'sha256': 'f432708a3d9dcbc5e2ebc578cd48384d6876f0b05e8c30524fbfed911df05295'},
                            'instance_schema.json': {'bytes': 1190,
                                                     'sha256': '3199405222368611397dab7191d727407d3cdc967edadd43b1bdcf31e048849e'},
                            'mathematical_formulation.md': {'bytes': 2330,
                                                            'sha256': 'a41e773054c00a1d7fa03cfdd1e10ae9fc0843d7e6fd54bab0c868f4a635cc99'},
                            'problem_description.txt': {'bytes': 1653,
                                                        'sha256': 'e0081635abe584b7929c5815784cf0153a65f439c5cfbaa0dfea7805421f7059'},
                            'solution_schema.json': {'bytes': 438,
                                                     'sha256': 'b91871338f6f4b6f20203d032e805f73c39d1329ec49413c6aff38619e2dd467'}},
                 'family_tags': ['mincostflow'],
                 'origin_group': 'FrontierOR:metadata_origin:doi:10.1287/mnsc.2014.1947',
                 'origin_paper': {'source_link': 'https://doi.org/10.1287/mnsc.2014.1947',
                                  'title': 'The Fixed Charge Transportation Problem: An Exact Algorithm '
                                           'Based on a New Integer Programming Formulation',
                                  'year': 2015},
                 'structure_tags': ['fixed_charge_transportation', 'on_off_flow']}}
