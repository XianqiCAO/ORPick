"""Two fixed public Opti-Agent-Bench instances, reconstructed without upstream imports.

The public adapter admits task_02; task_04 remains a review candidate only. The
original Markdown embeds reference answers after a documented boundary. Only
the pinned pre-answer excerpt is admitted as agent input. Constants were
manually transcribed from those public excerpts; an excerpt hash change fails
closed instead of silently applying stale constants.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from orpick.datasets.source_tasks.common import (
    LinearModel, PreparedTask, SourceTaskError, pin_file,
)
from orpick.families.base import EvalResult
from . import comparison_numeric as numeric

OPTI_REVISION = "6e030101b488226c3b05cb5347b90c0155ca1cf0"
OPTI_IDS = ("task_02_two_stage_stochastic", "task_04_robust_production")
_BOUNDARIES = {
    OPTI_IDS[0]: ("# 二、解决方法", "910d361a4cd7e6f3ac3e6891052b126e78f31272e499d0738f978a348d1c5a17"),
    OPTI_IDS[1]: ("## 标准解答（不提供给测试模型）", "ef52c0dbe0aaede632752b57e324b37fc28b0cdea1a54bf60f380bf47ac506f7"),
}


def _opti_input(root: Path, task_id: str):
    root = Path(root).resolve()
    source = root / "tasks" / task_id / "problem.md"
    if not source.is_file():
        raise SourceTaskError(f"Opti task statement missing: {task_id}")
    if source.stat().st_size > 1024 * 1024:
        raise SourceTaskError("Opti fixed statement exceeds reviewed input size")
    body = source.read_text(encoding="utf-8")
    boundary, digest = _BOUNDARIES[task_id]
    if body.count(boundary) != 1:
        raise SourceTaskError("Opti input/answer boundary missing or ambiguous")
    excerpt = body.split(boundary, 1)[0].rstrip() + "\n"
    if hashlib.sha256(excerpt.encode()).hexdigest() != digest:
        raise SourceTaskError("Opti statement differs from manually reviewed fixed input")
    return source, excerpt, digest


def _opti_data(task_id):
    if task_id == OPTI_IDS[0]:
        return {
            "task_id": task_id, "cities": ["杭州", "南京", "苏州", "合肥"],
            "grades": ["小型", "中型", "大型"], "scenarios": ["市场火爆", "市场正常", "市场低迷"],
            "build_cost": [[80, 150, 240], [70, 140, 220], [75, 145, 230], [60, 120, 200]],
            "capacity": [5, 10, 18], "probability": [0.3, 0.5, 0.2],
            "demand": [[12, 10, 11, 8], [8, 7, 7.5, 5], [5, 4, 4.5, 3]],
            "transfer_cost": [[0, 8, 6, 12], [8, 0, 7, 9], [6, 7, 0, 10], [12, 9, 10, 0]],
            "stock_cost": 50, "revenue": 200, "base_delivery_cost": 15,
            "emergency_cost": 120, "shortage_cost": 80, "salvage": 30,
            "min_open": 2, "max_open": 3, "construction_budget": 500, "emergency_fraction": 0.2,
            "operation_link_M": 50,
            "units": {"flow": "万件", "objective": "万元", "unit_cost": "元/件"},
        }
    return {
        "task_id": task_id, "products": ["甲", "乙", "丙", "丁"],
        "resources": ["原料", "工时", "设备"],
        "production_cost": [120, 200, 160, 300],
        "price_low": [140, 250, 180, 400], "price_high": [200, 350, 260, 400],
        "resource_capacity": [800, 900, 500],
        "resource_use": [[2, 5, 3, 7], [3, 4, 5, 6], [1, 3, 2, 4]],
        "lower": [20, 10, 15, 5], "upper": [150, 100, 120, 60], "gamma": 2,
        "uncertain_products": [0, 1, 2], "units": {"production": "件", "objective": "元"},
    }


def prepare_opti(root: Path, task_id: str, instance_id=None) -> PreparedTask:
    if task_id not in OPTI_IDS or instance_id not in (None, task_id, "fixed"):
        raise SourceTaskError("Unsupported fixed Opti task/instance")
    statement, excerpt, excerpt_sha = _opti_input(root, task_id)
    source = _opti_data(task_id)
    model = LinearModel(sense="max")
    mapping = {"variables": {}, "constraints": {}}
    lookup, objective = {}, {}

    def var(group, dimensions, *, kind="continuous", lb=0, ub=None):
        name = f"v{len(mapping['variables']) + 1:06d}"
        mapping["variables"][name] = {"variable": group, **dimensions}
        lookup[(group, *dimensions.values())] = model.add_variable(name, kind=kind, lb=lb, ub=ub)
        return name

    def row(label, coeffs, sense, rhs):
        name = f"c{len(mapping['constraints']) + 1:06d}"
        mapping["constraints"][name] = label
        model.add_constraint(name, coeffs, sense, rhs)

    if task_id == OPTI_IDS[0]:
        d = source
        cities, grades, scenarios = d["cities"], d["grades"], d["scenarios"]
        for i, city in enumerate(cities):
            for k, grade in enumerate(grades):
                name = var("open", {"city": city, "grade": grade}, kind="binary")
                objective[name] = -d["build_cost"][i][k]
            objective[var("initial_inventory", {"city": city})] = -d["stock_cost"]
        for s, scenario in enumerate(scenarios):
            p = d["probability"][s]
            for i, city in enumerate(cities):
                for j, dest in enumerate(cities):
                    if i != j:
                        objective[var("transfer", {"scenario": scenario, "city": city, "destination": dest})] = -p * d["transfer_cost"][i][j]
                    objective[var("delivery", {"scenario": scenario, "city": city, "destination": dest})] = -p * (d["base_delivery_cost"] + d["transfer_cost"][i][j])
                objective[var("emergency", {"scenario": scenario, "city": city})] = -p * d["emergency_cost"]
                objective[var("shortage", {"scenario": scenario, "city": city})] = -p * (d["revenue"] + d["shortage_cost"])
                objective[var("terminal_inventory", {"scenario": scenario, "city": city})] = p * d["salvage"]
        opened = {lookup["open", city, grade]: 1 for city in cities for grade in grades}
        row("minimum_centers", opened, ">=", d["min_open"])
        row("maximum_centers", opened, "<=", d["max_open"])
        row("construction_budget", {lookup["open", city, grade]: d["build_cost"][i][k] for i, city in enumerate(cities) for k, grade in enumerate(grades)}, "<=", d["construction_budget"])
        for i, city in enumerate(cities):
            row(f"one_grade:{city}", {lookup["open", city, grade]: 1 for grade in grades}, "<=", 1)
            row(f"initial_capacity:{city}", {lookup["initial_inventory", city]: 1, **{lookup["open", city, grade]: -d["capacity"][k] for k, grade in enumerate(grades)}}, "<=", 0)
        for s, scenario in enumerate(scenarios):
            row(f"emergency_total:{scenario}", {lookup["emergency", scenario, city]: 1 for city in cities}, "<=", d["emergency_fraction"] * sum(d["demand"][s]))
            for i, city in enumerate(cities):
                terms = {lookup["initial_inventory", city]: 1, lookup["emergency", scenario, city]: 1, lookup["terminal_inventory", scenario, city]: -1}
                for j, dest in enumerate(cities):
                    terms[lookup["delivery", scenario, city, dest]] = -1
                    if i != j:
                        terms[lookup["transfer", scenario, dest, city]] = 1
                        terms[lookup["transfer", scenario, city, dest]] = -1
                row(f"inventory_balance:{scenario}:{city}", terms, "==", 0)
                row(f"demand:{scenario}:{city}", {lookup["shortage", scenario, city]: 1, **{lookup["delivery", scenario, origin, city]: 1 for origin in cities}}, "==", d["demand"][s][i])
                linked = [lookup["emergency", scenario, city]] + [lookup["delivery", scenario, city, dest] for dest in cities]
                linked += [lookup["transfer", scenario, city, dest] for dest in cities if dest != city]
                linked += [lookup["transfer", scenario, dest, city] for dest in cities if dest != city]
                for name in linked:
                    row(f"operating_center:{scenario}:{city}:{name}", {name: 1, **{lookup["open", city, grade]: -d["operation_link_M"] for grade in grades}}, "<=", 0)
        constant = sum(d["probability"][s] * d["revenue"] * sum(d["demand"][s]) for s in range(len(scenarios)))
        tags = ["network_design", "facility_location", "capacity_selection", "two_stage_stochastic", "inventory", "mixed"]
    else:
        d = source
        for j, product in enumerate(d["products"]):
            name = var("production", {"product": product}, lb=d["lower"][j], ub=d["upper"][j])
            objective[name] = (d["price_low"][j] + d["price_high"][j]) / 2 - d["production_cost"][j]
        q = var("robust_q", {})
        objective[q] = -d["gamma"]
        for j in d["uncertain_products"]:
            product = d["products"][j]
            r = var("robust_r", {"product": product})
            objective[r] = -1
            row(f"price_protection:{product}", {q: 1, r: 1, lookup["production", product]: -(d["price_high"][j] - d["price_low"][j]) / 2}, ">=", 0)
        for i, resource in enumerate(d["resources"]):
            row(f"resource:{resource}", {lookup["production", product]: d["resource_use"][i][j] for j, product in enumerate(d["products"])}, "<=", d["resource_capacity"][i])
        constant = 0
        tags = ["production_planning", "robust_optimization", "budget_uncertainty", "continuous"]
    model.set_objective(objective, sense="max", constant=constant)
    public_inputs = {key: value for key, value in source.items() if key != "operation_link_M"}
    encoded = json.dumps(public_inputs, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    files = {"PROBLEM_STATEMENT.md": excerpt, "inputs/instance.json": encoded}
    hashes = {name: hashlib.sha256(content.encode()).hexdigest() for name, content in files.items()}
    provenance = {
        "source_dataset": "Opti-Agent-Bench", "source_revision": OPTI_REVISION,
        "source_task_id": task_id, "source_instance_id": task_id, "source_root": str(Path(root).resolve()),
        "origin_group": f"Opti-Agent-Bench:{task_id}", "family_tags": tags,
        "task_scope": "fixed-model optimization extracted from public end-to-end reasoning task",
        "source_statement_pin": pin_file(statement), "statement_input_excerpt_sha256": excerpt_sha,
        "input_sha256": hashes,
        "payload_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "input_extraction": "manually reviewed fixed constants; fail closed on input excerpt hash change",
        "answer_boundary": _BOUNDARIES[task_id][0], "upstream_execution": False,
        "formulation_conventions": ({
            "operation_link_M": 50,
            "M_role": "representation constant, not a business limit in source input",
            "equivalence_scope": "optimum-equivalent cycle-free flow representation; positive-cost transfer cycles can be removed",
            "M_bound_derivation": "enumerating public construction/capacity choices gives initial stock<=41; max emergency<=8.2; a cycle-free flow is bounded by49.2<50",
        } if task_id == OPTI_IDS[0] else {
            "uncertainty_set_assumption": "midpoint-centered Bertsimas-Sim budget normalized deviations<=2; one audited interpretation of the verbal input",
            "admission": "candidate_only_due_to_uncertainty_interpretation_and_certificate_objective",
        }),
        "source_dimensions": {"variables": len(model.variables), "constraints": len(model.constraints)},
    }
    return PreparedTask("industrial_linear", provenance, model, source, files, mapping)


def _opti_decisions(task, values):
    # Domain validation comes entirely from the source contract and semantic
    # mapping, not from the generated matrix or its bounds.
    if not isinstance(values, dict) or set(values) != set(task.mapping["variables"]):
        raise SourceTaskError("candidate must provide exactly the mapped variable IDs")
    result = {}
    fields = {"open": ("city", "grade"), "initial_inventory": ("city",),
              "transfer": ("scenario", "city", "destination"),
              "delivery": ("scenario", "city", "destination"),
              "emergency": ("scenario", "city"), "shortage": ("scenario", "city"),
              "terminal_inventory": ("scenario", "city"), "production": ("product",),
              "robust_q": (), "robust_r": ("product",)}
    d = task.source_data
    if d["task_id"] == OPTI_IDS[0]:
        expected = {("open", city, grade) for city in d["cities"] for grade in d["grades"]}
        expected |= {("initial_inventory", city) for city in d["cities"]}
        for scenario in d["scenarios"]:
            for city in d["cities"]:
                expected |= {(group, scenario, city) for group in ("emergency", "shortage", "terminal_inventory")}
                for dest in d["cities"]:
                    expected.add(("delivery", scenario, city, dest))
                    if city != dest:
                        expected.add(("transfer", scenario, city, dest))
    elif d["task_id"] == OPTI_IDS[1]:
        expected = {("production", product) for product in d["products"]} | {("robust_q",)}
        expected |= {("robust_r", d["products"][j]) for j in d["uncertain_products"]}
    else:
        raise SourceTaskError("unknown Opti task")
    for name, desc in task.mapping["variables"].items():
        group = desc["variable"]
        key = tuple(desc[field] for field in fields[group])
        semantic = (group, *key)
        if semantic in result or semantic not in expected:
            raise SourceTaskError("duplicate/unknown semantic variable mapping")
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise SourceTaskError(f"candidate {name} must be finite numeric")
        value = float(value)
        if value < -numeric.feasibility(value, 0, abs_tol=1e-6, rel_tol=0):
            raise SourceTaskError(f"negative source decision: {semantic}")
        if group == "open" and (value > 1 + numeric.feasibility(value, 1, abs_tol=1e-6, rel_tol=0) or abs(value - round(value)) > numeric.integer_tolerance(1e-6)):
            raise SourceTaskError(f"nonbinary opening decision: {semantic}")
        if group == "production":
            j = d["products"].index(key[0])
            if not d["lower"][j] - numeric.feasibility(value, d["lower"][j], abs_tol=1e-6, rel_tol=0) <= value <= d["upper"][j] + numeric.feasibility(value, d["upper"][j], abs_tol=1e-6, rel_tol=0):
                raise SourceTaskError(f"source production domain violated: {key[0]}")
        result[semantic] = value
    if set(result) != expected:
        raise SourceTaskError("missing source variable mapping")
    return result


def verify_opti(task: PreparedTask, values) -> EvalResult:
    """Independent business recomputation; never reads IR rows or objective."""
    try:
        d, q = task.source_data, _opti_decisions(task, values)
        errors = []
        def require(ok, label):
            if not ok:
                errors.append(label)
        def le(a, b):
            return a <= b + numeric.feasibility(a, b, abs_tol=1e-6, rel_tol=0)
        def eq(a, b):
            return abs(a-b) <= numeric.feasibility(a, b, abs_tol=1e-6, rel_tol=0)
        if d["task_id"] == OPTI_IDS[0]:
            cities, grades, scenarios = d["cities"], d["grades"], d["scenarios"]
            opened = {city: sum(q["open", city, grade] for grade in grades) for city in cities}
            require(le(d["min_open"], sum(opened.values())) and le(sum(opened.values()), d["max_open"]), "number of centers")
            construction = sum(d["build_cost"][i][k] * q["open", city, grade] for i, city in enumerate(cities) for k, grade in enumerate(grades))
            require(le(construction, d["construction_budget"]), "construction budget")
            for i, city in enumerate(cities):
                require(le(opened[city], 1), f"one grade:{city}")
                require(le(q["initial_inventory", city], sum(d["capacity"][k] * q["open", city, grade] for k, grade in enumerate(grades))), f"initial capacity:{city}")
            objective = -construction - d["stock_cost"] * sum(q["initial_inventory", city] for city in cities)
            for s, scenario in enumerate(scenarios):
                require(le(sum(q["emergency", scenario, city] for city in cities), d["emergency_fraction"] * sum(d["demand"][s])), f"emergency budget:{scenario}")
                operating = 0.0
                for i, city in enumerate(cities):
                    emergency = q["emergency", scenario, city]
                    shortage = q["shortage", scenario, city]
                    terminal = q["terminal_inventory", scenario, city]
                    deliveries = sum(q["delivery", scenario, city, dest] for dest in cities)
                    inbound = sum(q["transfer", scenario, origin, city] for origin in cities if origin != city)
                    outbound = sum(q["transfer", scenario, city, dest] for dest in cities if dest != city)
                    require(eq(q["initial_inventory", city] + emergency + inbound - outbound, deliveries + terminal), f"inventory balance:{scenario}:{city}")
                    require(eq(sum(q["delivery", scenario, origin, city] for origin in cities) + shortage, d["demand"][s][i]), f"demand:{scenario}:{city}")
                    activities = [emergency] + [q["delivery", scenario, city, dest] for dest in cities]
                    activities += [q["transfer", scenario, city, dest] for dest in cities if dest != city]
                    activities += [q["transfer", scenario, origin, city] for origin in cities if origin != city]
                    # M is a formulation device, not a source business cap.
                    require(opened[city] > 0.5 or all(le(v, 0) for v in activities), f"closed-center operation:{scenario}:{city}")
                    operating += d["revenue"] * (d["demand"][s][i] - shortage) - d["shortage_cost"] * shortage - d["emergency_cost"] * emergency + d["salvage"] * terminal
                    for j, dest in enumerate(cities):
                        operating -= (d["base_delivery_cost"] + d["transfer_cost"][i][j]) * q["delivery", scenario, city, dest]
                        if i != j:
                            operating -= d["transfer_cost"][i][j] * q["transfer", scenario, city, dest]
                objective += d["probability"][s] * operating
        elif d["task_id"] == OPTI_IDS[1]:
            x = [q["production", p] for p in d["products"]]
            for j, product in enumerate(d["products"]):
                require(le(d["lower"][j], x[j]) and le(x[j], d["upper"][j]), f"contract/market bounds:{product}")
            for i, resource in enumerate(d["resources"]):
                require(le(sum(a * b for a, b in zip(d["resource_use"][i], x)), d["resource_capacity"][i]), f"resource:{resource}")
            protection = d["gamma"] * q["robust_q",]
            deviations = []
            for j in d["uncertain_products"]:
                product = d["products"][j]
                dev = (d["price_high"][j] - d["price_low"][j]) / 2 * x[j]
                deviations.append(dev)
                require(le(dev, q["robust_q",] + q["robust_r", product]), f"price protection:{product}")
                protection += q["robust_r", product]
            # Independent direct uncertainty-set support check (Gamma=2).
            require(le(sum(sorted(deviations, reverse=True)[:int(d["gamma"])]), protection), "robust certificate weaker than exact worst case")
            nominal = sum(((lo + hi) / 2 - cost) * quantity for lo, hi, cost, quantity in zip(d["price_low"], d["price_high"], d["production_cost"], x))
            # Business scoring uses the exact uncertainty-set support value.
            # A non-tight q/r certificate can have a lower matrix objective;
            # this candidate task is deliberately not runtime-admitted yet.
            objective = nominal - sum(sorted(deviations, reverse=True)[:int(d["gamma"])])
        else:
            raise SourceTaskError("Unknown Opti task")
        return EvalResult(not errors, objective if not errors else None, errors)
    except (SourceTaskError, KeyError, ValueError, TypeError, OverflowError) as exc:
        return EvalResult(False, None, [str(exc)])


def decode_opti(task: PreparedTask, values) -> dict:
    d, q = task.source_data, _opti_decisions(task, values)
    if d["task_id"] == OPTI_IDS[0]:
        return {
            "first_stage": [{"city": city, "capacity_grade": {grade: q["open", city, grade] for grade in d["grades"]}, "initial_inventory": q["initial_inventory", city]} for city in d["cities"]],
            "second_stage": [{"scenario": scenario,
                "delivery": [{"origin": city, "destination": dest, "quantity": q["delivery", scenario, city, dest]} for city in d["cities"] for dest in d["cities"]],
                "transfer": [{"origin": city, "destination": dest, "quantity": q["transfer", scenario, city, dest]} for city in d["cities"] for dest in d["cities"] if city != dest],
                "emergency": {city: q["emergency", scenario, city] for city in d["cities"]},
                "shortage": {city: q["shortage", scenario, city] for city in d["cities"]},
                "terminal_inventory": {city: q["terminal_inventory", scenario, city] for city in d["cities"]}}
                for scenario in d["scenarios"]],
            "expected_profit": verify_opti(task, values).objective, "units": d["units"],
        }
    x = {p: q["production", p] for p in d["products"]}
    nominal = sum(((d["price_low"][j] + d["price_high"][j]) / 2 - d["production_cost"][j]) * x[p] for j, p in enumerate(d["products"]))
    losses = [(d["price_high"][j] - d["price_low"][j]) / 2 * x[d["products"][j]] for j in d["uncertain_products"]]
    return {"production": x, "nominal_profit": nominal,
            "worst_case_profit": nominal - sum(sorted(losses, reverse=True)[:d["gamma"]]),
            "certified_guaranteed_profit": nominal - d["gamma"] * q["robust_q",] - sum(q["robust_r", d["products"][j]] for j in d["uncertain_products"]),
            "robust_certificate": {"q": q["robust_q",], "r": {p: q.get(("robust_r", p), 0) for p in d["products"]}},
            "units": d["units"]}
