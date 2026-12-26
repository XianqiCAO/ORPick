"""Public industrial packets, reconstructed from inputs without upstream execution.

The business verifier recomputes source rules and costs without consulting the
matrix. Source tolerances are recorded, not a newly frozen experiment policy.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import io
import math
from pathlib import Path

from orpick.families.base import EvalResult
from .common import (MAX_INPUT_FILE_BYTES, LinearModel, PreparedTask, SourceTaskError,
                     SourceResourceError, UnsupportedSourceTask, pin_file, safe_read_json)
from . import _industrial_opti
from . import comparison_numeric as numeric

ADAPTER_ID = "industrial_linear"
ORAGENT_REVISION = "c9eb952435a4352f33daa2a35efe0f8c76d31b28"
ORAGENT_TASKS = {
    "industrial_water_reuse_blending": ("reuse_sources", "water_users", "source_user_lanes"),
    "platelet_inventory_rotation": ("hospitals", "days", "demand", "initial_inventory"),
    "mass_timber_panel_cutting_plan": ("components", "stock_lots", "cut_patterns"),
    "cold_chain_locker_capacity_planning": ("lockers", "demand_zones", "locker_modules", "zone_locker_arcs"),
    "smart_building_demand_response_dispatch": ("zones", "periods", "zone_period_load"),
}
OPTI_TASKS = ("task_02_two_stage_stochastic",)
TASK_IDS = tuple(ORAGENT_TASKS) + OPTI_TASKS
QUALS = (("tds_mg_l", "max_tds_mg_l"), ("nitrogen_mg_l", "max_nitrogen_mg_l"),
         ("hardness_mg_l", "max_hardness_mg_l"))
TEMPS = ("ambient", "chilled", "frozen")


def _num(row, key, *, negative=False):
    try:
        if isinstance(row[key], bool):
            raise ValueError()
        value = float(row[key])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise SourceTaskError(f"invalid numeric field {key}") from exc
    if not math.isfinite(value) or (value < 0 and not negative):
        raise SourceTaskError(f"invalid numeric field {key}")
    return value


def _index(rows, *keys):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if any(not k for k in key):
            raise SourceTaskError(f"empty entity identifier: {keys}")
        if len(key) == 1:
            key = key[0]
        if key in result:
            raise SourceTaskError(f"duplicate source key: {key}")
        result[key] = row
    if not result:
        raise SourceTaskError("empty input table")
    return result


def _indexed(task_id, source):
    t = source["tables"]
    if task_id == "industrial_water_reuse_blending":
        d = {"s": _index(t["reuse_sources"], "source_id"), "u": _index(t["water_users"], "user_id"),
             "lane": _index(t["source_user_lanes"], "source_id", "user_id")}
        if any(s not in d["s"] or u not in d["u"] for s, u in d["lane"]):
            raise SourceTaskError("unknown water lane endpoint")
    elif task_id == "platelet_inventory_rotation":
        d = {"h": _index(t["hospitals"], "hospital_id"), "days": _index(t["days"], "day"),
             "dem": _index(t["demand"], "hospital_id", "day"),
             "init": _index(t["initial_inventory"], "hospital_id", "age")}
        # The published checker uses CSV row order, and so does this adapter.
        if set(d["dem"]) != {(h, day) for h in d["h"] for day in d["days"]} or set(d["init"]) != {(h, str(a)) for h in d["h"] for a in range(1, 6)}:
            raise SourceTaskError("incomplete platelet demand or age inventory")
        if _num(source["config"], "shelf_life_days") != 5:
            raise UnsupportedSourceTask("only the published five-day platelet shelf life is supported")
    elif task_id == "mass_timber_panel_cutting_plan":
        d = {"c": _index(t["components"], "component_id"), "lot": _index(t["stock_lots"], "lot_id"),
             "p": _index(t["cut_patterns"], "pattern_id")}
        if any(p["lot_id"] not in d["lot"] or p["primary_component_id"] not in d["c"] or
               (p["secondary_component_id"] and p["secondary_component_id"] not in d["c"]) for p in d["p"].values()):
            raise SourceTaskError("unknown cutting pattern endpoint")
    elif task_id == "cold_chain_locker_capacity_planning":
        d = {"l": _index(t["lockers"], "locker_id"), "z": _index(t["demand_zones"], "zone_id"),
             "mod": _index(t["locker_modules"], "locker_id", "temperature_zone"),
             "arc": _index(t["zone_locker_arcs"], "zone_id", "locker_id")}
        if set(d["mod"]) != {(l, temp) for l in d["l"] for temp in TEMPS} or any(z not in d["z"] or l not in d["l"] for z, l in d["arc"]):
            raise SourceTaskError("incomplete locker modules or unknown assignment arc")
        if any(r["temperature_zone"] not in TEMPS for r in d["z"].values()):
            raise SourceTaskError("unknown temperature zone")
    else:
        d = {"z": _index(t["zones"], "zone_id"), "p": _index(t["periods"], "period"),
             "load": _index(t["zone_period_load"], "zone_id", "period")}
        if set(d["load"]) != {(z, p) for z in d["z"] for p in d["p"]}:
            raise SourceTaskError("incomplete building load table")
        indices = [_num(r, "period_index") for r in d["p"].values()]
        if len(indices) != len(set(indices)) or any(i != int(i) for i in indices):
            raise SourceTaskError("period indices must be unique integers")
        d["period_order"] = sorted(d["p"], key=lambda p: _num(d["p"][p], "period_index"))
    d["config"] = source["config"]
    return d


class _Builder:
    def __init__(self):
        self.model = LinearModel()
        self.variables = {}
        self.refs = {}
        self.obj = {}

    def var(self, group, *key, kind="continuous", cost=0, ub=None):
        name = f"v{len(self.variables):06d}"
        self.model.add_variable(name, kind=kind, ub=ub)
        self.variables[name] = {"variable": group, "key": list(key), "type": kind}
        self.refs[(group, *key)] = name
        if cost:
            self.obj[name] = cost
        return name

    def row(self, terms, sense, rhs):
        coefficients = defaultdict(float)
        for key, coefficient in terms:
            coefficients[self.refs[key]] += coefficient
        self.model.add_constraint(f"c{len(self.model.constraints):06d}", dict(coefficients), sense, rhs)


def _build(task_id, d):
    b = _Builder()
    n = _num
    cfg = d["config"]
    constant = 0
    if task_id == "industrial_water_reuse_blending":
        for (s, u), lane in d["lane"].items():
            b.var("flow", s, u, cost=n(d["s"][s], "base_cost_per_m3") + n(lane, "transfer_cost_per_m3"), ub=n(lane, "lane_capacity_m3"))
        for u in d["u"]:
            b.var("shortfall", u, cost=n(cfg, "shortfall_penalty_per_m3"))
        for s, row in d["s"].items():
            b.row([(("flow", ss, u), 1) for ss, u in d["lane"] if ss == s], "<=", n(row, "available_m3"))
        for u, row in d["u"].items():
            lanes = [(s, uu) for s, uu in d["lane"] if uu == u]
            demand = n(row, "demand_m3")
            rate = n(row, "minimum_service_rate")
            if rate > 1:
                raise SourceTaskError("service rate exceeds one")
            b.row([(("flow", s, u), 1) for s, u in lanes] + [(("shortfall", u), 1)], "==", demand)
            b.row([(("shortfall", u), 1)], "<=", (1-rate)*demand)
            for quality, limit in QUALS:
                b.row([(("flow", s, u), n(d["s"][s], quality)-n(row, limit)) for s, u in lanes], "<=", 0)
    elif task_id == "platelet_inventory_rotation":
        for h, row in d["h"].items():
            for day, dayrow in d["days"].items():
                b.var("order", h, day, cost=n(row, "order_cost_per_unit"))
                b.var("shortage", h, day, cost=n(row, "shortage_penalty_per_unit"))
                b.var("waste", h, day, "5", cost=n(dayrow, "waste_penalty_per_unit"))
                for age in map(str, range(1, 6)):
                    b.var("transfuse", h, day, age)
                    if age != "5":
                        b.var("ending", h, day, age, cost=n(row, "holding_cost_per_unit_day"))
        for day, row in d["days"].items():
            b.row([(("order", h, day), 1) for h in d["h"]], "<=", n(row, "supplier_capacity_units"))
        for h, row in d["h"].items():
            previous = None
            for day in d["days"]:
                dem = d["dem"][h, day]
                demand = n(dem, "forecast_demand_units")
                rate = n(dem, "minimum_service_rate")
                if rate > 1:
                    raise SourceTaskError("service rate exceeds one")
                b.row([(("transfuse", h, day, str(a)), 1) for a in range(1, 6)] + [(("shortage", h, day), 1)], "==", demand)
                b.row([(("shortage", h, day), 1)], "<=", (1-rate)*demand)
                for a in range(1, 6):
                    age = str(a)
                    terms = [(("transfuse", h, day, age), 1), (("waste" if a == 5 else "ending", h, day, age), 1)]
                    if a == 1:
                        terms.append((("order", h, day), -1))
                    if previous is not None and a > 1:
                        terms.append((("ending", h, previous, str(a-1)), -1))
                    rhs = n(d["init"][h, age], "initial_units") if previous is None else 0
                    b.row(terms, "==", rhs)
                end = [(("ending", h, day, str(a)), 1) for a in range(1, 5)]
                b.row(end, "<=", n(row, "storage_capacity_units"))
                b.row(end, ">=", n(row, "minimum_reserve_units"))
                previous = day
    elif task_id == "mass_timber_panel_cutting_plan":
        # Demand constraints imply nonnegative overage, so its exact linear
        # expression avoids an objective-only auxiliary that could inflate cost.
        for pid, pattern in d["p"].items():
            lot = d["lot"][pattern["lot_id"]]
            cost = n(lot, "panel_cost") + n(pattern, "cut_time_min")*n(lot, "labor_cost_per_min") + n(pattern, "trim_area_m2")*n(cfg, "trim_disposal_cost_per_m2") + n(pattern, "pattern_cost_adjustment", negative=True)
            for prefix in ("primary", "secondary"):
                cid = pattern[f"{prefix}_component_id"]
                pieces = n(pattern, f"{prefix}_pieces")
                if pieces != int(pieces):
                    raise SourceTaskError("cutting pieces must be integral parameters")
                if cid:
                    cost += pieces*n(d["c"][cid], "overage_holding_cost")
            b.var("pattern", pid, cost=cost)
        for lot, row in d["lot"].items():
            b.row([(("pattern", pid), 1) for pid, p in d["p"].items() if p["lot_id"] == lot], "<=", n(row, "available_panels"))
        for cid, row in d["c"].items():
            terms = []
            for pid, p in d["p"].items():
                pieces = sum(n(p, f"{prefix}_pieces") for prefix in ("primary", "secondary") if p[f"{prefix}_component_id"] == cid)
                terms.append((("pattern", pid), pieces))
            b.row(terms, ">=", n(row, "demand_pieces"))
            constant -= n(row, "demand_pieces")*n(row, "overage_holding_cost")
    elif task_id == "cold_chain_locker_capacity_planning":
        for l, row in d["l"].items():
            b.var("open", l, kind="binary", cost=n(row, "open_cost"))
        for (l, temp), row in d["mod"].items():
            b.var("module", l, temp, kind="integer", cost=n(row, "module_cost"))
        for (z, l), row in d["arc"].items():
            b.var("assignment", z, l, cost=n(row, "delivery_cost_per_order"))
        for z in d["z"]:
            b.var("unmet", z, cost=n(cfg, "unserved_penalty_per_order"))
        for l, row in d["l"].items():
            for temp in TEMPS:
                mod = d["mod"][l, temp]
                b.row([(("module", l, temp), 1), (("open", l), -n(mod, "max_modules"))], "<=", 0)
                b.row([(("assignment", z, ll), 1) for z, ll in d["arc"] if ll == l and d["z"][z]["temperature_zone"] == temp] + [(("module", l, temp), -n(mod, "capacity_per_module"))], "<=", 0)
            b.row([(("module", l, temp), n(d["mod"][l, temp], "energy_kwh_per_module")) for temp in TEMPS], "<=", n(row, "energy_kwh_limit"))
            b.row([(("module", l, temp), 1.4 if temp == "ambient" else 2) for temp in TEMPS], "<=", n(row, "staff_hours"))
            # Source checker gates each arc, rather than the oracle's tighter
            # aggregate gate. Capacity coupling still forbids closed service.
            for z, ll in d["arc"]:
                if ll == l:
                    b.row([(("assignment", z, l), 1), (("open", l), -100000)], "<=", 0)
        for z, row in d["z"].items():
            demand, rate = n(row, "orders"), n(row, "minimum_service_rate")
            if rate > 1:
                raise SourceTaskError("service rate exceeds one")
            b.row([(("assignment", zz, l), 1) for zz, l in d["arc"] if zz == z] + [(("unmet", z), 1)], "==", demand)
            b.row([(("unmet", z), 1)], "<=", (1-rate)*demand)
    else:
        for (z, p), row in d["load"].items():
            b.var("shed", z, p, cost=n(d["z"][z], "shed_penalty_per_kw"), ub=min(n(row, "max_shed_kw"), n(row, "baseline_kw")-n(row, "critical_min_kw")))
            b.var("rebound", z, p, cost=n(d["p"][p], "energy_price_per_kwh"), ub=n(row, "max_rebound_kw"))
        for p, row in d["p"].items():
            b.var("unmet_request", p, cost=n(cfg, "unmet_request_penalty_per_kw"))
            b.row([(("shed", z, p), 1) for z in d["z"]] + [(("unmet_request", p), 1)], ">=", n(row, "event_request_kw"))
        for z, row in d["z"].items():
            mass = n(row, "thermal_mass_score")
            if mass <= 0:
                raise SourceTaskError("thermal mass must be positive")
            factor = n(row, "rebound_factor")
            b.row([(("shed", z, p), n(d["load"][z, p], "occupied")/mass) for p in d["p"]], "<=", n(row, "comfort_budget_degree_hr"))
            b.row([(("rebound", z, p), 1) for p in d["p"]] + [(("shed", z, p), -factor) for p in d["p"]], "==", 0)
            for i, p in enumerate(d["period_order"]):
                b.row([(("rebound", z, pp), 1) for pp in d["period_order"][:i+1]] + [(("shed", z, pp), -factor) for pp in d["period_order"][:i]], "<=", 0)
    b.model.set_objective(b.obj, constant=constant)
    return b


def prepare(source_root: Path, task_id: str, instance_id=None):
    if task_id in OPTI_TASKS:
        return _industrial_opti.prepare_opti(source_root, task_id, instance_id)
    if task_id not in ORAGENT_TASKS:
        raise UnsupportedSourceTask(f"unsupported industrial source task: {task_id}")
    if instance_id not in (None, task_id):
        raise UnsupportedSourceTask("industrial packets each have one fixed public instance")
    root = Path(source_root)
    app = root / "harbor_tasks" / task_id / "environment/app"
    files = ["PROBLEM_STATEMENT.md", "data/config.json"] + [f"data/{table}.csv" for table in ORAGENT_TASKS[task_id]]
    agent_files, hashes, tables = {}, {}, {}
    for filename in files:
        path = app / filename
        if path.is_symlink() or path.stat().st_size > MAX_INPUT_FILE_BYTES:
            raise SourceResourceError(f"unsupported input file: {filename}")
        agent_files[filename] = path.read_bytes()
        hashes[filename] = pin_file(path)
    for table in ORAGENT_TASKS[task_id]:
        reader = csv.DictReader(io.StringIO(agent_files[f"data/{table}.csv"].decode("utf-8-sig")))
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise SourceTaskError("invalid or duplicate CSV headers")
        tables[table] = list(reader)
        if any(None in row or any(v is None for v in row.values()) for row in tables[table]):
            raise SourceTaskError("malformed CSV row")
    source = {"task_id": task_id, "tables": tables, "config": safe_read_json(app / "data/config.json")}
    d = _indexed(task_id, source)
    tolerance = _num(d["config"], "feasibility_tolerance")
    b = _build(task_id, d)
    evidence = {}
    for rel in ("tests/evaluate_solution.py", "solution/solve_reference.py"):
        p = root / "harbor_tasks" / task_id / rel
        if p.exists():
            evidence[rel] = pin_file(p)
    origin_path = root / "source/agent_envs" / task_id / "data/source/provenance.json"
    origin = safe_read_json(origin_path) if origin_path.exists() else {}
    if origin_path.exists():
        evidence["source/agent_envs/provenance.json"] = pin_file(origin_path)
    return PreparedTask(ADAPTER_ID, {
        "source_dataset": "ORAgentBench", "source_revision": ORAGENT_REVISION,
        "source_task_id": task_id, "source_instance_id": task_id,
        "origin_group": f"ORAgentBench:{task_id}", "source_files": hashes,
        "source_data_policy": origin,
        "source_evidence_files": evidence, "source_feasibility_tolerance": tolerance,
        "model_scope": "complete public numeric decision task; ancillary model/script/log artifacts excluded from numeric score",
        "preparation_method": "manual faithful reconstruction; no upstream execution or solver",
    }, b.model, source, agent_files, {"variables": b.variables})


def _candidate(task, values):
    """Source-domain validation deliberately does not inspect model domains."""
    mapping = task.mapping["variables"]
    if set(values) != set(mapping):
        raise SourceTaskError("candidate must provide exactly the declared decision variables")
    tol = _num(task.source_data["config"], "feasibility_tolerance")
    task_id = task.source_data["task_id"]
    d = _indexed(task_id, task.source_data)
    if task_id == "industrial_water_reuse_blending":
        expected = {("flow", s, u) for s, u in d["lane"]} | {("shortfall", u) for u in d["u"]}
    elif task_id == "platelet_inventory_rotation":
        expected = {(group, h, day) for group in ("order", "shortage") for h in d["h"] for day in d["days"]}
        expected |= {("waste", h, day, "5") for h in d["h"] for day in d["days"]}
        expected |= {("transfuse", h, day, str(a)) for h in d["h"] for day in d["days"] for a in range(1, 6)}
        expected |= {("ending", h, day, str(a)) for h in d["h"] for day in d["days"] for a in range(1, 5)}
    elif task_id == "mass_timber_panel_cutting_plan":
        expected = {("pattern", pid) for pid in d["p"]}
    elif task_id == "cold_chain_locker_capacity_planning":
        expected = {("open", l) for l in d["l"]} | {("module", l, t) for l, t in d["mod"]}
        expected |= {("assignment", z, l) for z, l in d["arc"]} | {("unmet", z) for z in d["z"]}
    else:
        expected = {(group, z, p) for group in ("shed", "rebound") for z, p in d["load"]}
        expected |= {("unmet_request", p) for p in d["p"]}
    x = {}
    for name, meta in mapping.items():
        if isinstance(values[name], bool):
            raise SourceTaskError("boolean candidate value")
        value = float(values[name])
        if not math.isfinite(value) or value < -numeric.feasibility(value, 0, abs_tol=tol, rel_tol=0):
            raise SourceTaskError("non-finite or negative candidate value")
        if not numeric.active() and task.source_data["task_id"] == "mass_timber_panel_cutting_plan" and value != 0 and value <= tol:
            raise SourceTaskError("source panels_used rows must be positive above source tolerance; no automatic clipping")
        # Source domains are inferred from the source task, not copied from
        # model/mapping domain metadata (which is itself under verification).
        source_kind = ("binary" if meta["variable"] == "open" else "integer") if task_id == "cold_chain_locker_capacity_planning" and meta["variable"] in ("open", "module") else "continuous"
        if source_kind != "continuous" and abs(value-round(value)) > numeric.integer_tolerance(tol):
            raise SourceTaskError("source integrality violated")
        if source_kind == "binary" and value > 1+numeric.feasibility(value, 1, abs_tol=tol, rel_tol=0):
            raise SourceTaskError("source binary bound violated")
        x[(meta["variable"], *meta["key"])] = value
    if len(x) != len(mapping) or set(x) != expected:
        raise SourceTaskError("source decisions differ from complete source key schema")
    return defaultdict(float, x), tol


def verify(task, values):
    if task.source_data.get("task_id") in OPTI_TASKS:
        return _industrial_opti.verify_opti(task, values)
    try:
        task_id = task.source_data["task_id"]
        x, tol = _candidate(task, values)
        d, n = _indexed(task_id, task.source_data), _num
        cfg, errors, objective = d["config"], [], 0.0
        def le(a, b, label, tolerance=tol):
            if a > b+numeric.feasibility(a, b, abs_tol=tolerance, rel_tol=0):
                errors.append(label)
        def eq(a, b, label, tolerance=tol):
            if abs(a-b) > numeric.feasibility(a, b, abs_tol=tolerance, rel_tol=0):
                errors.append(label)
        if task_id == "industrial_water_reuse_blending":
            for s, row in d["s"].items():
                used = sum(x["flow", ss, u] for ss, u in d["lane"] if ss == s)
                le(used, n(row, "available_m3"), f"source availability {s}")
                objective += used*n(row, "base_cost_per_m3")
            for (s, u), lane in d["lane"].items():
                le(x["flow", s, u], n(lane, "lane_capacity_m3"), f"lane capacity {s},{u}")
                objective += x["flow", s, u]*n(lane, "transfer_cost_per_m3")
            for u, row in d["u"].items():
                delivered = sum(x["flow", s, uu] for s, uu in d["lane"] if uu == u)
                demand, short = n(row, "demand_m3"), x["shortfall", u]
                eq(delivered+short, demand, f"water demand {u}", 1e-4*max(1, demand))
                le(short, (1-n(row, "minimum_service_rate"))*demand, f"water service {u}")
                for quality, limit in QUALS:
                    load = sum(n(d["s"][s], quality)*x["flow", s, uu] for s, uu in d["lane"] if uu == u)
                    le(load, n(row, limit)*delivered, f"water quality {quality},{u}", 1e-4*max(1, delivered))
                objective += short*n(cfg, "shortfall_penalty_per_m3")
        elif task_id == "platelet_inventory_rotation":
            for day, row in d["days"].items():
                le(sum(x["order", h, day] for h in d["h"]), n(row, "supplier_capacity_units"), f"supplier capacity {day}")
            for h, row in d["h"].items():
                previous = {str(a): n(d["init"][h, str(a)], "initial_units") for a in range(1, 6)}
                for day in d["days"]:
                    dem = d["dem"][h, day]
                    demand, short = n(dem, "forecast_demand_units"), x["shortage", h, day]
                    eq(sum(x["transfuse", h, day, str(a)] for a in range(1, 6))+short, demand, f"platelet demand {h},{day}", 1e-4)
                    le(short, (1-n(dem, "minimum_service_rate"))*demand, f"platelet service {h},{day}")
                    previous["1"] += x["order", h, day]
                    for age in map(str, range(1, 6)):
                        outgoing = x["waste" if age == "5" else "ending", h, day, age]
                        eq(x["transfuse", h, day, age]+outgoing, previous[age], f"platelet age balance {h},{day},{age}", 1e-4)
                    held = sum(x["ending", h, day, str(a)] for a in range(1, 5))
                    le(held, n(row, "storage_capacity_units"), f"platelet storage {h},{day}")
                    le(n(row, "minimum_reserve_units"), held, f"platelet reserve {h},{day}")
                    objective += x["order", h, day]*n(row, "order_cost_per_unit") + short*n(row, "shortage_penalty_per_unit") + held*n(row, "holding_cost_per_unit_day") + x["waste", h, day, "5"]*n(d["days"][day], "waste_penalty_per_unit")
                    previous = {"1": 0, **{str(a+1): x["ending", h, day, str(a)] for a in range(1, 5)}}
        elif task_id == "mass_timber_panel_cutting_plan":
            lot_use, produced = defaultdict(float), defaultdict(float)
            for pid, pattern in d["p"].items():
                qty = x["pattern", pid]
                lot = d["lot"][pattern["lot_id"]]
                lot_use[pattern["lot_id"]] += qty
                objective += qty*(n(lot, "panel_cost") + n(pattern, "cut_time_min")*n(lot, "labor_cost_per_min") + n(pattern, "trim_area_m2")*n(cfg, "trim_disposal_cost_per_m2") + n(pattern, "pattern_cost_adjustment", negative=True))
                for prefix in ("primary", "secondary"):
                    if pattern[f"{prefix}_component_id"]:
                        produced[pattern[f"{prefix}_component_id"]] += qty*n(pattern, f"{prefix}_pieces")
            for lot, row in d["lot"].items():
                le(lot_use[lot], n(row, "available_panels"), f"panel availability {lot}")
            for cid, row in d["c"].items():
                le(n(row, "demand_pieces"), produced[cid], f"component demand {cid}")
                objective += max(0, produced[cid]-n(row, "demand_pieces"))*n(row, "overage_holding_cost")
        elif task_id == "cold_chain_locker_capacity_planning":
            for l, row in d["l"].items():
                energy = staff = 0
                objective += x["open", l]*n(row, "open_cost")
                for temp in TEMPS:
                    mod, count = d["mod"][l, temp], x["module", l, temp]
                    le(count, n(mod, "max_modules")*x["open", l], f"module open limit {l},{temp}")
                    served = sum(x["assignment", z, ll] for z, ll in d["arc"] if ll == l and d["z"][z]["temperature_zone"] == temp)
                    le(served, count*n(mod, "capacity_per_module"), f"temperature capacity {l},{temp}")
                    energy += count*n(mod, "energy_kwh_per_module")
                    staff += count*(1.4 if temp == "ambient" else 2)
                    objective += count*n(mod, "module_cost")
                le(energy, n(row, "energy_kwh_limit"), f"locker energy {l}")
                le(staff, n(row, "staff_hours"), f"locker staff {l}")
            for z, row in d["z"].items():
                served = sum(x["assignment", zz, l] for zz, l in d["arc"] if zz == z)
                demand = n(row, "orders")
                eq(served+x["unmet", z], demand, f"locker demand {z}", 1e-4*max(1, demand))
                le(x["unmet", z], (1-n(row, "minimum_service_rate"))*demand, f"locker service {z}")
                objective += x["unmet", z]*n(cfg, "unserved_penalty_per_order")
            for (z, l), arc in d["arc"].items():
                le(x["assignment", z, l], 100000*x["open", l], f"closed locker assignment {z},{l}")
                objective += x["assignment", z, l]*n(arc, "delivery_cost_per_order")
        else:
            for p, row in d["p"].items():
                le(n(row, "event_request_kw"), sum(x["shed", z, p] for z in d["z"])+x["unmet_request", p], f"grid request {p}")
                objective += x["unmet_request", p]*n(cfg, "unmet_request_penalty_per_kw")
            for z, row in d["z"].items():
                shed_so_far = rebound_so_far = comfort = 0
                for p in d["period_order"]:
                    load = d["load"][z, p]
                    shed, rebound = x["shed", z, p], x["rebound", z, p]
                    le(shed, n(load, "max_shed_kw"), f"shed bound {z},{p}")
                    le(rebound, n(load, "max_rebound_kw"), f"rebound bound {z},{p}")
                    le(n(load, "critical_min_kw"), n(load, "baseline_kw")-shed, f"critical load {z},{p}")
                    rebound_so_far += rebound
                    le(rebound_so_far, n(row, "rebound_factor")*shed_so_far, f"rebound causality {z},{p}")
                    shed_so_far += shed
                    comfort += shed*n(load, "occupied")/n(row, "thermal_mass_score")
                    objective += shed*n(row, "shed_penalty_per_kw") + rebound*n(d["p"][p], "energy_price_per_kwh")
                le(comfort, n(row, "comfort_budget_degree_hr"), f"comfort {z}")
                eq(rebound_so_far, n(row, "rebound_factor")*shed_so_far, f"rebound balance {z}")
        if not math.isfinite(objective):
            raise SourceTaskError("non-finite business objective")
        return EvalResult(not errors, objective, errors[:200])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        return EvalResult(False, None, [str(exc)])


def decode(task, values):
    if task.source_data.get("task_id") in OPTI_TASKS:
        return _industrial_opti.decode_opti(task, values)
    x, _ = _candidate(task, values)
    task_id, rows = task.source_data["task_id"], []
    for key, value in x.items():
        if value == 0:
            continue
        kind, *dims = key
        if task_id == "industrial_water_reuse_blending":
            row = {"row_type": kind, "source_id": dims[0] if kind == "flow" else "", "user_id": dims[-1], "value": value}
            columns = ["row_type", "source_id", "user_id", "value"]
        elif task_id == "platelet_inventory_rotation":
            row = {"row_type": kind, "day": dims[1], "hospital_id": dims[0], "age": dims[2] if len(dims) > 2 else "", "value": value}
            columns = ["row_type", "day", "hospital_id", "age", "value"]
        elif task_id == "mass_timber_panel_cutting_plan":
            row = {"pattern_id": dims[0], "panels_used": value}
            columns = ["pattern_id", "panels_used"]
        elif task_id == "cold_chain_locker_capacity_planning":
            row = {"row_type": kind, "locker_id": dims[-1] if kind == "assignment" else ("" if kind == "unmet" else dims[0]), "zone_id": dims[0] if kind in ("assignment", "unmet") else "", "temperature_zone": dims[1] if kind == "module" else "", "value": value}
            columns = ["row_type", "locker_id", "zone_id", "temperature_zone", "value"]
        else:
            row = {"row_type": kind, "zone_id": dims[0] if kind != "unmet_request" else "", "period": dims[-1], "value": value}
            columns = ["row_type", "zone_id", "period", "value"]
        rows.append(row)
    if not rows:
        columns = {"industrial_water_reuse_blending": ["row_type", "source_id", "user_id", "value"], "platelet_inventory_rotation": ["row_type", "day", "hospital_id", "age", "value"], "mass_timber_panel_cutting_plan": ["pattern_id", "panels_used"], "cold_chain_locker_capacity_planning": ["row_type", "locker_id", "zone_id", "temperature_zone", "value"], "smart_building_demand_response_dispatch": ["row_type", "zone_id", "period", "value"]}[task_id]
    return {"filename": "solution.csv", "columns": columns, "rows": rows}
