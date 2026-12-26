"""IndustryOR_12 input adapter and business checker, implemented without upstream imports.

The supported contract is the fixed, public ORAgentBench packet. Production,
fulfillment and inventory are continuous; monthly SKU setup is global across
plants. Auxiliary resin indicators are formulation variables, not submissions.
"""
from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import math
import numbers
from collections import defaultdict
from pathlib import Path
from typing import Mapping

from orpick.families.base import EvalResult

from .common import (MAX_MODEL_VARIABLES, LinearModel, PreparedTask, SourceResourceError,
                     SourceTaskError, UnsupportedSourceTask)
from .numeric_policy import get_policy
from . import comparison_numeric as numeric

ADAPTER_ID = "oragentbench"
TASK_ID = "IndustryOR_12"
SOURCE_REVISION = "c9eb952435a4352f33daa2a35efe0f8c76d31b28"
RESIN_LINK_BIG_M = 1_000_000.0
TABLES = (
    "months", "products", "plants", "channels", "plant_product_parameters",
    "product_setup_rules", "plant_month_availability", "resin_capacity", "demand",
    "substitution_rules", "service_rules", "initial_inventory", "warehouse_capacity",
    "contract_commitments", "mold_family_capacity", "resin_purge_rules", "hygiene_campaign_windows",
)
COLUMNS = ("variable", "month", "plant", "product", "channel", "demand_product", "supply_product", "quantity")


def _number(row, field, *, positive=False):
    try:
        if isinstance(row[field], bool):
            raise ValueError("boolean is not a numeric parameter")
        value = float(row[field])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise SourceTaskError(f"Invalid numeric input {field}") from exc
    if not math.isfinite(value) or value < 0 or (positive and value <= 0):
        raise SourceTaskError(f"Invalid nonnegative input {field}: {value}")
    return value


def _config_from_bytes(payload):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise SourceTaskError(f"Duplicate config key: {key}")
            result[key] = value
        return result

    def nonfinite(value):
        raise SourceTaskError(f"Non-finite config value: {value}")

    result = json.loads(payload.decode("utf-8-sig"), object_pairs_hook=pairs, parse_constant=nonfinite)
    if not isinstance(result, dict):
        raise SourceTaskError("Config must be a JSON object")
    return result


def _indexed(source):
    tables = source["tables"]

    def index(table, *fields):
        result = {}
        for row in tables[table]:
            key = tuple(row[f] for f in fields)
            if len(key) == 1:
                key = key[0]
            if key in result:
                raise SourceTaskError(f"Duplicate {table} key: {key}")
            result[key] = row
        return result

    month_rows = index("months", "month")
    months = sorted(month_rows, key=lambda m: _number(month_rows[m], "period_index", positive=True))
    periods = [_number(month_rows[m], "period_index", positive=True) for m in months]
    if not months or len(set(periods)) != len(periods) or any(v != int(v) for v in periods):
        raise SourceTaskError("Months require distinct positive integer period indices")
    d = {
        "months": months, "pos": {m: i for i, m in enumerate(months)},
        "products": index("products", "product_id"), "plants": index("plants", "plant_id"),
        "channels": index("channels", "channel_id"),
        "pp": index("plant_product_parameters", "plant_id", "product_id"),
        "setup": index("product_setup_rules", "product_id"),
        "availability": index("plant_month_availability", "month", "plant_id"),
        "resin": index("resin_capacity", "month", "plant_id", "resin_family"),
        "demand": index("demand", "month", "channel_id", "product_id"),
        "sub": index("substitution_rules", "demand_product_id", "supply_product_id"),
        "service": index("service_rules", "channel_id", "product_id"),
        "initial": index("initial_inventory", "product_id"),
        "warehouse": index("warehouse_capacity", "month"),
        "contracts": tables["contract_commitments"], "mold": tables["mold_family_capacity"],
        "purge": tables["resin_purge_rules"], "hygiene": tables["hygiene_campaign_windows"],
        "config": source["config"],
    }
    p, a, c = d["products"], d["plants"], d["channels"]
    if not p or not a or not c:
        raise SourceTaskError("Empty product, plant or channel table")
    expected = {
        "setup": (p,), "initial": (p,), "warehouse": (months,),
        "availability": (months, a), "demand": (months, c, p), "sub": (p, p),
        "service": (c, p), "resin": (months, a, {r["resin_family"] for r in p.values()}),
    }
    for name, dimensions in expected.items():
        count = math.prod(len(v) for v in dimensions)
        if len(d[name]) != count or any((key[0] if len(dimensions) == 1 else key) not in d[name]
                                       for key in itertools.product(*dimensions)):
            raise SourceTaskError(f"Incomplete or unknown keys in {name}")
    for product, row in p.items():
        for f in ("volume_cm3", "base_variable_cost", "labor_hours_per_unit", "resin_kg_per_unit",
                  "holding_cost_per_unit_month", "warehouse_space_units", "terminal_min_inventory_units"):
            _number(row, f)
        _number(d["setup"][product], "fixed_activation_cost")
        _number(d["setup"][product], "min_total_units_if_activated")
        _number(d["initial"][product], "initial_inventory_units")
    for (plant, product), row in d["pp"].items():
        if plant not in a or product not in p or row["qualified_from_month"] not in d["pos"]:
            raise SourceTaskError("Unknown capability or qualification month")
        _number(row, "max_monthly_units")
        _number(row, "variable_cost_multiplier")
        _number(row, "labor_efficiency_multiplier", positive=True)
    for row in d["availability"].values():
        _number(row, "regular_labor_hours"); _number(row, "overtime_labor_hours")
    for row in d["resin"].values():
        _number(row, "resin_kg_capacity")
    for row in d["demand"].values():
        _number(row, "demand_units")
    for (requested, supplied), row in d["sub"].items():
        allowed = _number(row, "allowed")
        if allowed not in (0, 1) or (requested == supplied and allowed != 1):
            raise SourceTaskError("Substitution flags must be binary and allow direct fulfillment")
        if allowed and _number(p[supplied], "volume_cm3") < _number(p[requested], "volume_cm3"):
            raise SourceTaskError("Allowed substitute has smaller volume")
        _number(row, "unit_substitution_cost")
    for row in d["service"].values():
        if any(_number(row, f) > 1 for f in ("min_direct_fraction", "max_substitution_fraction")):
            raise SourceTaskError("Service fractions must lie in [0,1]")
    for row in d["warehouse"].values():
        _number(row, "space_capacity_units")
    for row in d["contracts"]:
        if (row["start_month"] not in d["pos"] or row["end_month"] not in d["pos"]
                or d["pos"][row["start_month"]] > d["pos"][row["end_month"]]
                or row["channel_id"] not in c or row["product_id"] not in p):
            raise SourceTaskError("Invalid contract key or time window")
        _number(row, "min_exact_fulfillment_units")
    seen_purge = set()
    for table in ("mold", "purge", "hygiene"):
        for row in d[table]:
            if row["month"] not in d["pos"] or row["plant_id"] not in a:
                raise SourceTaskError(f"Unknown manufacturing month/plant in {table}")
            if table in ("mold", "hygiene"):
                ids = _items(row, "product_ids")
                if not ids or any(i not in p for i in ids):
                    raise SourceTaskError(f"Invalid manufacturing product list in {table}")
            if table == "mold":
                _number(row, "max_active_products"); _number(row, "max_total_units")
            elif table == "hygiene":
                if row["channel_id"] not in c or any((row["plant_id"], i) not in d["pp"] for i in ids):
                    raise SourceTaskError("Hygiene rule needs listed plant-product capabilities")
                if _number(row, "min_direct_fraction_from_plant") > 1:
                    raise SourceTaskError("Invalid hygiene fraction")
            else:
                key = (row["month"], row["plant_id"])
                if key in seen_purge:
                    raise SourceTaskError("Duplicate purge month/plant rule")
                seen_purge.add(key)
                families = _items(row, "resin_families")
                if not families or any(f not in {v["resin_family"] for v in p.values()} for f in families):
                    raise SourceTaskError("Unknown purge resin family")
                cap = _number(row, "max_active_resin_families")
                pairs = _number(row, "max_purge_pairs")
                possible = min(len(families), math.floor(cap))
                if possible * (possible - 1) / 2 > pairs:
                    raise UnsupportedSourceTask("Nonredundant max_purge_pairs needs source semantic review")
                for resin in families:
                    upper = sum(_number(v, "max_monthly_units") for (pl, pr), v in d["pp"].items()
                                if pl == row["plant_id"] and p[pr]["resin_family"] == resin)
                    if upper > RESIN_LINK_BIG_M:
                        raise UnsupportedSourceTask("Source resin big-M requires review for enlarged capacities")
    for f in ("feasibility_tolerance", "binary_tolerance"):
        _number(d["config"], f, positive=True)
    _number(d["config"], "overtime_premium_per_labor_hour")
    if (d["config"].get("environment_name") != TASK_ID or tuple(d["config"]["solution_columns"]) != COLUMNS
            or d["config"]["objective_sense"] != "minimize_total_cost"):
        raise UnsupportedSourceTask("Unsupported IndustryOR_12 submission or objective contract")
    count = (len(months) * (2 * len(d["pp"]) + 2 * len(p) + len(c) * sum(_number(r, "allowed") == 1 for r in d["sub"].values()))
             + sum(len(_items(r, "resin_families")) for r in d["purge"]))
    if count > MAX_MODEL_VARIABLES:
        raise SourceResourceError("IndustryOR_12 packet exceeds adapter variable limit")
    return d


def _items(row, name):
    values = [v.strip() for v in row[name].split("|") if v.strip()]
    if len(values) != len(set(values)):
        raise SourceTaskError(f"Repeated item in {name}")
    return values


def prepare(source_root: Path, task_id: str, instance_id: str | None = None) -> PreparedTask:
    if task_id != TASK_ID or instance_id not in (None, TASK_ID):
        raise UnsupportedSourceTask("Only the fixed IndustryOR_12 packet is supported")
    root = Path(source_root).resolve()
    candidates = (root / "harbor_tasks" / TASK_ID / "environment" / "app", root / "environment" / "app", root)
    app = next((p for p in candidates if (p / "PROBLEM_STATEMENT.md").is_file() and (p / "data").is_dir()), None)
    if app is None:
        raise SourceTaskError("IndustryOR_12 public packet not found")
    names = ["PROBLEM_STATEMENT.md", "data/config.json"] + [f"data/{n}.csv" for n in TABLES]
    files = {}
    for name in names:
        path = (app / name).resolve()
        if not path.is_relative_to(app.resolve()):
            raise SourceTaskError("Public input escapes packet directory")
        if not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
            raise SourceResourceError(f"Missing or oversized source input: {name}")
        files[name] = path.read_bytes()
    try:
        tables = {}
        for name in TABLES:
            reader = csv.DictReader(io.StringIO(files[f"data/{name}.csv"].decode("utf-8-sig")))
            if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise SourceTaskError(f"Missing or duplicate CSV headers in {name}")
            tables[name] = list(reader)
            if any(None in row or None in row.values() for row in tables[name]):
                raise SourceTaskError(f"Ragged CSV input in {name}")
        source = {"config": _config_from_bytes(files["data/config.json"]), "tables": tables}
        d = _indexed(source)
    except (KeyError, ValueError, UnicodeError, TypeError) as exc:
        if isinstance(exc, SourceTaskError):
            raise
        raise SourceTaskError(f"Invalid IndustryOR_12 packet: {exc}") from exc
    model = LinearModel(sense="min", constant=0)
    mapping = {"variables": {}, "domains": {}, "constraints": {}, "purge_groups": [], "source_columns": list(COLUMNS),
               "metadata": {"setup_scope": "global_month_sku", "quantity_units": "one_supplied_unit_per_requested_unit",
                            "resin_link_big_m": RESIN_LINK_BIG_M,
                            "max_purge_pairs": "checked redundant under max_active_resin_families; never silently ignored"}}
    objective = {}
    lookup = {}

    def variable(kind, dimensions, cost=0.0, binary=False):
        name = f"v{len(mapping['variables']):06d}"
        model.add_variable(name, kind="binary" if binary else "continuous", lb=0, ub=1 if binary else None)
        lookup[(kind, *dimensions)] = name
        fields = {"regular_production": ("month", "plant", "product"),
                  "overtime_production": ("month", "plant", "product"), "setup": ("month", "product"),
                  "inventory": ("month", "product"),
                  "fulfillment": ("month", "channel", "demand_product", "supply_product"),
                  "resin_active": ("month", "plant", "resin_family")}[kind]
        mapping["variables"][name] = {"variable": kind, **dict(zip(fields, dimensions))}
        mapping["domains"][name] = {"kind": "binary" if binary else "continuous", "lb": 0, "ub": 1 if binary else None}
        if cost:
            objective[name] = cost
        return name

    for month in d["months"]:
        for (plant, product), row in d["pp"].items():
            unit = _number(d["products"][product], "base_variable_cost") * _number(row, "variable_cost_multiplier")
            labor = _number(d["products"][product], "labor_hours_per_unit") / _number(row, "labor_efficiency_multiplier")
            variable("regular_production", (month, plant, product), unit)
            variable("overtime_production", (month, plant, product), unit + labor * _number(d["config"], "overtime_premium_per_labor_hour"))
        for product in d["products"]:
            variable("setup", (month, product), _number(d["setup"][product], "fixed_activation_cost"), binary=True)
            variable("inventory", (month, product), _number(d["products"][product], "holding_cost_per_unit_month"))
        for channel in d["channels"]:
            for (requested, supplied), row in d["sub"].items():
                if _number(row, "allowed") == 1:
                    variable("fulfillment", (month, channel, requested, supplied), _number(row, "unit_substitution_cost"))

    def terms(items):
        result = defaultdict(float)
        for key, value in items:
            result[lookup[key]] += value
        return dict(result)

    def add_coefficients(label, coefficients, sense, rhs):
        name = f"c{len(mapping['constraints']):06d}"
        mapping["constraints"][name] = label
        model.add_constraint(name, coefficients, sense, rhs)

    def add(label, items, sense, rhs):
        add_coefficients(label, terms(items), sense, rhs)

    def made(month, plant, product, factor=1):
        return [(('regular_production', month, plant, product), factor), (('overtime_production', month, plant, product), factor)]

    for month in d["months"]:
        for plant in d["plants"]:
            for production, capacity in (("regular_production", "regular_labor_hours"), ("overtime_production", "overtime_labor_hours")):
                add(f"{production}_labor[{month},{plant}]", [((production, month, plant, product),
                    _number(d["products"][product], "labor_hours_per_unit") / _number(row, "labor_efficiency_multiplier"))
                    for (pl, product), row in d["pp"].items() if pl == plant], "<=", _number(d["availability"][month, plant], capacity))
            for (pl, product), row in d["pp"].items():
                if pl != plant:
                    continue
                add(f"campaign[{month},{plant},{product}]", made(month, plant, product) +
                    [(('setup', month, product), -_number(row, "max_monthly_units"))], "<=", 0)
                if d["pos"][month] < d["pos"][row["qualified_from_month"]]:
                    add(f"qualification[{month},{plant},{product}]", made(month, plant, product), "==", 0)
            for resin in sorted({v["resin_family"] for v in d["products"].values()}):
                add(f"resin[{month},{plant},{resin}]", [term for (pl, product) in d["pp"]
                    if pl == plant and d["products"][product]["resin_family"] == resin
                    for term in made(month, plant, product, _number(d["products"][product], "resin_kg_per_unit"))],
                    "<=", _number(d["resin"][month, plant, resin], "resin_kg_capacity"))
        for channel in d["channels"]:
            for product in d["products"]:
                supplies = [sp for dp, sp in d["sub"] if dp == product and _number(d["sub"][dp, sp], "allowed") == 1]
                total = [(('fulfillment', month, channel, product, sp), 1) for sp in supplies]
                demand = _number(d["demand"][month, channel, product], "demand_units")
                rule = d["service"][channel, product]
                add(f"demand[{month},{channel},{product}]", total, "==", demand)
                add(f"direct_fill[{month},{channel},{product}]", [(('fulfillment', month, channel, product, product), 1)],
                    ">=", _number(rule, "min_direct_fraction") * demand)
                add(f"substitution_share[{month},{channel},{product}]", [item for item in total if item[0][-1] != product],
                    "<=", _number(rule, "max_substitution_fraction") * demand)
        for product in d["products"]:
            total = [term for plant in d["plants"] if (plant, product) in d["pp"] for term in made(month, plant, product)]
            balance = [(('inventory', month, product), 1)] + [(k, -v) for k, v in total]
            balance += [(('fulfillment', month, channel, requested, product), 1) for channel in d["channels"]
                        for requested in d["products"] if _number(d["sub"][requested, product], "allowed") == 1]
            initial = _number(d["initial"][product], "initial_inventory_units") if d["pos"][month] == 0 else 0
            if d["pos"][month] > 0:
                balance.append((('inventory', d["months"][d["pos"][month] - 1], product), -1))
            add(f"inventory_balance[{month},{product}]", balance, "==", initial)
            add(f"setup_minimum[{month},{product}]", total + [(('setup', month, product),
                -_number(d["setup"][product], "min_total_units_if_activated"))], ">=", 0)
        add(f"warehouse[{month}]", [(('inventory', month, product), _number(row, "warehouse_space_units"))
            for product, row in d["products"].items()], "<=", _number(d["warehouse"][month], "space_capacity_units"))
    for i, row in enumerate(d["mold"]):
        month, plant = row["month"], row["plant_id"]
        products = _items(row, "product_ids")
        add(f"mold_active[{i}]", [(('setup', month, p), 1) for p in products], "<=", _number(row, "max_active_products"))
        add(f"mold_units[{i}]", [t for p in products if (plant, p) in d["pp"] for t in made(month, plant, p)],
            "<=", _number(row, "max_total_units"))
    for i, row in enumerate(d["purge"]):
        month, plant = row["month"], row["plant_id"]
        aux = []
        for resin in _items(row, "resin_families"):
            name = variable("resin_active", (month, plant, resin), binary=True)
            products = [p for pl, p in d["pp"] if pl == plant and d["products"][p]["resin_family"] == resin]
            add(f"resin_link[{i},{resin}]", [t for p in products for t in made(month, plant, p)] +
                [(('resin_active', month, plant, resin), -RESIN_LINK_BIG_M)], "<=", 0)
            aux.append(name)
        add_coefficients(f"purge_count[{i}]", {name: 1 for name in aux}, "<=", _number(row, "max_active_resin_families"))
        mapping["purge_groups"].append({"month": month, "plant": plant, "auxiliary_variables": aux})
    for i, row in enumerate(d["hygiene"]):
        for product in _items(row, "product_ids"):
            add(f"hygiene[{i},{product}]", made(row["month"], row["plant_id"], product), ">=",
                _number(row, "min_direct_fraction_from_plant") * _number(d["demand"][row["month"], row["channel_id"], product], "demand_units"))
    for product, row in d["products"].items():
        add(f"terminal[{product}]", [(('inventory', d["months"][-1], product), 1)], ">=", _number(row, "terminal_min_inventory_units"))
    for i, row in enumerate(d["contracts"]):
        window = d["months"][d["pos"][row["start_month"]]:d["pos"][row["end_month"]] + 1]
        add(f"contract[{i}]", [(('fulfillment', m, row["channel_id"], row["product_id"], row["product_id"]), 1)
            for m in window], ">=", _number(row, "min_exact_fulfillment_units"))
    model.set_objective(objective, sense="min", constant=0)
    hashes = {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}
    provenance = {"source_dataset": "ORAgentBench", "source_revision": SOURCE_REVISION, "source_task_id": TASK_ID,
                  "source_instance_id": TASK_ID,
                  "family_tags": ["production_planning", "inventory", "substitution", "setup", "mixed"],
                  "task_scope": "one frozen public packet; source publishes no separate instance identifier",
                  "origin_group": "IndustryOR:12", "source_root": str(root), "input_sha256": hashes,
                  "payload_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                  "revision_basis": "adapter audited against source revision; actual public input hashes recorded",
                  "source_dimensions": {"months": len(d["months"]), "plants": len(d["plants"]), "products": len(d["products"]), "channels": len(d["channels"])}}
    return PreparedTask(adapter_id=ADAPTER_ID, provenance=provenance, model=model, source_data=source,
                        agent_files=files, mapping=mapping)


def _solver_values(task, values, *, numeric_policy=None):
    if numeric_policy == numeric.POLICY_NAME:
        with numeric.policy_context(numeric_policy):
            return _solver_values(task, values)
    policy = get_policy(numeric_policy) if numeric_policy is not None else None
    continuous_lower_tol = (policy["source"]["oragentbench"]["continuous_lower_bound_abs_tol"]
                            if policy is not None else 0.0)
    if task.adapter_id != ADAPTER_ID or task.provenance.get("source_task_id") != TASK_ID:
        return {}, ["Prepared task does not have the IndustryOR_12 contract"]
    domains = task.mapping["domains"]
    errors = []
    if not isinstance(values, Mapping):
        return {}, ["Solver values must be a mapping"]
    if set(values) != set(domains):
        errors.append(f"Unknown or missing variables: missing={sorted(set(domains)-set(values))}, unknown={sorted(str(k) for k in set(values)-set(domains))}")
    binary_tol = numeric.integer_tolerance(float(task.source_data["config"]["binary_tolerance"]))
    clean = {}
    for name, domain in domains.items():
        value = values.get(name)
        try:
            number = float(value) if not isinstance(value, bool) and isinstance(value, numbers.Real) else math.nan
        except (OverflowError, ValueError, TypeError):
            number = math.nan
        if not math.isfinite(number):
            errors.append(f"Non-finite or non-numeric value for {name}")
            continue
        value = number
        clean[name] = value
        lower_tol = numeric.feasibility(value, domain["lb"], abs_tol=(continuous_lower_tol if domain["kind"] == "continuous" else 0.0), rel_tol=0)
        upper_tol = numeric.feasibility(value, domain["ub"] if domain["ub"] is not None else 0, abs_tol=0, rel_tol=0)
        if value < domain["lb"] - lower_tol or (domain["ub"] is not None and value > domain["ub"] + upper_tol):
            errors.append(f"Variable bound violated for {name}")
        if domain["kind"] in ("integer", "binary") and abs(value - round(value)) > binary_tol:
            errors.append(f"Integrality violated for {name}")
    return clean, errors


def decode(task: PreparedTask, values, *, numeric_policy=None) -> dict:
    if numeric_policy == numeric.POLICY_NAME:
        with numeric.policy_context(numeric_policy):
            return decode(task, values)
    clean, errors = _solver_values(task, values, numeric_policy=numeric_policy)
    if errors:
        raise SourceTaskError("; ".join(errors))
    rows = []
    for name, descriptor in task.mapping["variables"].items():
        if descriptor["variable"] == "resin_active" or clean[name] == 0:
            continue
        rows.append({**{field: "" for field in COLUMNS}, **descriptor, "quantity": clean[name]})
    return {"filename": "solution.csv", "columns": list(COLUMNS), "rows": rows}


def verify(task: PreparedTask, values, *, numeric_policy=None) -> EvalResult:
    """Recompute business feasibility/cost from raw input and decisions, never IR rows."""
    if numeric_policy == numeric.POLICY_NAME:
        with numeric.policy_context(numeric_policy):
            return verify(task, values)
    clean, errors = _solver_values(task, values, numeric_policy=numeric_policy)
    if errors:
        return EvalResult(False, None, errors)
    d = _indexed(task.source_data)
    tol = _number(d["config"], "feasibility_tolerance", positive=True)
    binary_tol = numeric.integer_tolerance(_number(d["config"], "binary_tolerance", positive=True))
    buckets = defaultdict(dict)
    fields = {"regular_production": ("month", "plant", "product"), "overtime_production": ("month", "plant", "product"),
              "setup": ("month", "product"), "inventory": ("month", "product"),
              "fulfillment": ("month", "channel", "demand_product", "supply_product"), "resin_active": ("month", "plant", "resin_family")}
    for name, desc in task.mapping["variables"].items():
        buckets[desc["variable"]][tuple(desc[f] for f in fields[desc["variable"]])] = clean[name]

    def q(kind, *index):
        return buckets[kind].get(tuple(index), 0.0)

    def made(month, plant, product):
        return q("regular_production", month, plant, product) + q("overtime_production", month, plant, product)

    def require(condition, label):
        if not condition:
            errors.append(label)

    def le(a, b, label):
        require(a <= b + numeric.feasibility(a, b, abs_tol=tol, rel_tol=0), label)

    def ge(a, b, label):
        require(a >= b - numeric.feasibility(a, b, abs_tol=tol, rel_tol=0), label)

    def eq(a, b, label):
        require(abs(a-b) <= numeric.feasibility(a, b, abs_tol=tol, rel_tol=0), label)

    components = defaultdict(float)
    for month in d["months"]:
        for plant in d["plants"]:
            regular_labor = overtime_labor = 0.0
            resin_used = defaultdict(float)
            for (pl, product), row in d["pp"].items():
                if pl != plant:
                    continue
                regular, overtime = q("regular_production", month, plant, product), q("overtime_production", month, plant, product)
                total = regular + overtime
                sku = d["products"][product]
                labor = _number(sku, "labor_hours_per_unit") / _number(row, "labor_efficiency_multiplier")
                regular_labor += labor * regular; overtime_labor += labor * overtime
                resin_used[sku["resin_family"]] += _number(sku, "resin_kg_per_unit") * total
                le(total, _number(row, "max_monthly_units") * q("setup", month, product),
                        f"campaign[{month},{plant},{product}]")
                if d["pos"][month] < d["pos"][row["qualified_from_month"]]:
                    le(total, 0, f"qualification[{month},{plant},{product}]")
                components["production_cost"] += _number(sku, "base_variable_cost") * _number(row, "variable_cost_multiplier") * total
                components["overtime_premium"] += _number(d["config"], "overtime_premium_per_labor_hour") * labor * overtime
            le(regular_labor, _number(d["availability"][month, plant], "regular_labor_hours"), f"regular_labor[{month},{plant}]")
            le(overtime_labor, _number(d["availability"][month, plant], "overtime_labor_hours"), f"overtime_labor[{month},{plant}]")
            for resin, amount in resin_used.items():
                le(amount, _number(d["resin"][month, plant, resin], "resin_kg_capacity"), f"resin_capacity[{month},{plant},{resin}]")
        used_space = 0.0
        for product, sku in d["products"].items():
            total = sum(made(month, plant, product) for plant in d["plants"] if (plant, product) in d["pp"])
            setup_value = q("setup", month, product)
            require(abs(setup_value) <= binary_tol or abs(setup_value - 1) <= binary_tol,
                    f"setup_binary[{month},{product}]")
            ge(total, _number(d["setup"][product], "min_total_units_if_activated") * q("setup", month, product), f"setup_minimum[{month},{product}]")
            components["setup_cost"] += _number(d["setup"][product], "fixed_activation_cost") * q("setup", month, product)
            inventory = q("inventory", month, product)
            previous = (_number(d["initial"][product], "initial_inventory_units") if d["pos"][month] == 0
                        else q("inventory", d["months"][d["pos"][month] - 1], product))
            shipped = sum(q("fulfillment", month, channel, requested, product) for channel in d["channels"] for requested in d["products"])
            eq(inventory, previous + total - shipped, f"inventory_balance[{month},{product}]")
            used_space += _number(sku, "warehouse_space_units") * inventory
            components["inventory_holding_cost"] += _number(sku, "holding_cost_per_unit_month") * inventory
            if month == d["months"][-1]:
                ge(inventory, _number(sku, "terminal_min_inventory_units"), f"terminal_inventory[{product}]")
        le(used_space, _number(d["warehouse"][month], "space_capacity_units"), f"warehouse[{month}]")
        for channel in d["channels"]:
            for product in d["products"]:
                demand = _number(d["demand"][month, channel, product], "demand_units")
                total = sum(q("fulfillment", month, channel, product, supply) for supply in d["products"])
                direct = q("fulfillment", month, channel, product, product)
                rule = d["service"][channel, product]
                eq(total, demand, f"demand[{month},{channel},{product}]")
                ge(direct, _number(rule, "min_direct_fraction") * demand, f"direct_fill[{month},{channel},{product}]")
                le(total - direct, _number(rule, "max_substitution_fraction") * demand, f"substitution_share[{month},{channel},{product}]")
                for supply in d["products"]:
                    amount = q("fulfillment", month, channel, product, supply)
                    if _number(d["sub"][product, supply], "allowed") != 1:
                        le(amount, 0, f"forbidden_substitution[{month},{channel},{product},{supply}]")
                    components["substitution_cost"] += _number(d["sub"][product, supply], "unit_substitution_cost") * amount
    for i, row in enumerate(d["mold"]):
        products = _items(row, "product_ids"); month, plant = row["month"], row["plant_id"]
        le(sum(q("setup", month, p) for p in products), _number(row, "max_active_products"), f"mold_active[{i}]")
        le(sum(made(month, plant, p) for p in products), _number(row, "max_total_units"), f"mold_units[{i}]")
    for i, row in enumerate(d["purge"]):
        month, plant = row["month"], row["plant_id"]
        observed = indicated = 0.0
        for resin in _items(row, "resin_families"):
            products = [p for pl, p in d["pp"] if pl == plant and d["products"][p]["resin_family"] == resin]
            total = sum(made(month, plant, p) for p in products)
            observed += int(total > numeric.feasibility(total, 0, abs_tol=tol, rel_tol=0))
            active = q("resin_active", month, plant, resin); indicated += active
            require(abs(active) <= binary_tol or abs(active - 1) <= binary_tol,
                    f"resin_binary[{i},{resin}]")
            le(total, RESIN_LINK_BIG_M * active, f"resin_activity_link[{i},{resin}]")
        le(observed, _number(row, "max_active_resin_families"), f"resin_purge[{i}]")
        le(indicated, _number(row, "max_active_resin_families"), f"auxiliary_resin_count[{i}]")
    for i, row in enumerate(d["hygiene"]):
        for product in _items(row, "product_ids"):
            required = _number(row, "min_direct_fraction_from_plant") * _number(d["demand"][row["month"], row["channel_id"], product], "demand_units")
            ge(made(row["month"], row["plant_id"], product), required, f"hygiene[{i},{product}]")
    for i, row in enumerate(d["contracts"]):
        window = d["months"][d["pos"][row["start_month"]]:d["pos"][row["end_month"]] + 1]
        exact = sum(q("fulfillment", m, row["channel_id"], row["product_id"], row["product_id"]) for m in window)
        ge(exact, _number(row, "min_exact_fulfillment_units"), f"contract[{i}]")
    objective = sum(components.values())
    if not math.isfinite(objective):
        errors.append("Non-finite recomputed business objective")
        objective = None
    return EvalResult(not errors, objective, errors)
