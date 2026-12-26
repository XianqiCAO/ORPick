"""Audited MIPLIB-NL tasks beyond exact set partitioning.

This module builds models from a closed CSV/parameter whitelist. It never
imports or executes an upstream program, reads reference solutions, or uses
the source optimal_value field. Source checks operate on the retained business
records, independently of the generated linear constraint rows.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections.abc import Mapping
from pathlib import Path

from ...families.base import EvalResult
from .common import (LinearModel, PreparedTask, SourceResourceError, SourceTaskError,
                     UnsupportedSourceTask, safe_read_json)
from .comparison_numeric import feasibility, integer_tolerance, objective_tolerance

ADAPTER_ID = "miplib_nl_extended_declarative_v1"
SOURCE_REVISION = "900d6e839310f2f986199f41f5de029108106cb2"
SUPPORTED_TASKS = ("f2gap401600", "f2gap40400", "f2gap801600", "pigeon-08",
                   "pigeon-10", "pigeon-13", "pigeon-16", "neos-911970",
                   "gt2", "mas74", "mas76", "b-ball", "bienst1")
BLOCKED_TASKS = {
    "f2gap201600": "NL requires a yield increase but no yield function or data define this condition; reference omits it.",
    "gr4x6": "NL mentions communicating with at least N decision makers; data/model do not define that condition.",
    "bab2": "147912 source variables exceed the current explicit 100000-variable preparation limit.",
    "bab6": "114240 source variables exceed the current explicit 100000-variable preparation limit.",
    "square23": "NL permits a single full-courtyard slab while the reference apparently intends nontrivial tiling; semantics require review.",
}
TOL = 1e-6
MAX_BYTES = 64 * 1024 * 1024


def _num(value, where="number"):
    try:
        out = float(value) if not isinstance(value, bool) and isinstance(value, (int, float, str)) else math.nan
    except (ValueError, OverflowError):
        out = math.nan
    if not math.isfinite(out):
        raise SourceTaskError(f"{where}: expected a finite number")
    return out


def _count(value, where, *, zero=False):
    out = _num(value, where)
    if out != int(out) or out < (0 if zero else 1):
        raise SourceTaskError(f"{where}: invalid integer count")
    return int(out)


def _id(value, where):
    if not isinstance(value, str) or not value or value.strip() != value or len(value) > 128:
        raise SourceTaskError(f"{where}: invalid source ID")
    return value


class _Input:
    def __init__(self, root, task_id):
        self.root = Path(root)
        if self.root.name != task_id or not (self.root / "instance.json").is_file():
            self.root = self.root / task_id
        self.root = self.root.resolve()
        self.raw = {"instance.json": self.read("instance.json")}
        self.meta = safe_read_json(self.root / "instance.json")
        if not isinstance(self.meta, dict) or not isinstance(self.meta.get("parameters"), dict):
            raise SourceTaskError("source metadata/parameters must be objects")
        if not isinstance(self.meta.get("abstract_problem"), str) or not self.meta["abstract_problem"].strip():
            raise SourceTaskError("source abstract_problem is required")
        self.params = self.meta["parameters"]

    def read(self, relative):
        path = (self.root / relative).resolve()
        try:
            path.relative_to(self.root)
        except ValueError:
            raise SourceTaskError("input path escapes source directory") from None
        if path.stat().st_size > MAX_BYTES:
            raise SourceResourceError("source file exceeds explicit preparation byte limit")
        return path.read_bytes()

    def files(self, expected):
        actual = self.meta.get("files") or {}
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise SourceTaskError("source file declarations disagree with audited schema")
        for key, path in expected.items():
            if not isinstance(actual[key], dict) or actual[key].get("path", "").removeprefix("./") != path:
                raise SourceTaskError(f"unexpected declared path: {key}")
            self.raw[path] = self.read(path)
        if sum(map(len, self.raw.values())) > MAX_BYTES:
            raise SourceResourceError("combined source inputs exceed preparation byte limit")
        self.expected = expected

    def table(self, name, header):
        rows = list(csv.reader(io.StringIO(self.raw[f"data/{name}.csv"].decode("utf-8-sig")), strict=True))
        if not rows or rows[0] != header or not rows[1:]:
            raise SourceTaskError(f"{name}: unexpected header or empty table")
        if any(len(row) != len(header) for row in rows[1:]):
            raise SourceTaskError(f"{name}: incorrect row width")
        return rows[1:]

    def keyed(self, name, header):
        out = {}
        for row in self.table(name, header):
            key = _id(row[0], name)
            if key in out:
                raise SourceTaskError(f"{name}: duplicate source ID {key}")
            out[key] = row[1:]
        return out


class _Build:
    def __init__(self, sense="min"):
        self.model = LinearModel(sense=sense)
        self.keys = {}

    def var(self, key, kind="continuous", lb=0, ub=None):
        if key in self.keys:
            raise SourceTaskError(f"duplicate source variable: {key}")
        name = self.model.add_variable(f"v{len(self.keys):07d}", kind=kind, lb=lb, ub=ub)
        self.keys[key] = name
        return name

    def row(self, coefficients, sense, rhs):
        self.model.add_constraint(f"r{len(self.model.constraints):07d}", coefficients, sense, rhs)


def _exact_ids(rows, count, start=0, where="table"):
    expected = [str(i) for i in range(start, start + count)]
    if set(rows) != set(expected):
        raise SourceTaskError(f"{where}: source ID universe disagrees with counts")
    return expected


def _selection(src):
    n = _count(src.params["N2"], "N2")
    m = _count(src.params["N1"], "N1")
    src.files({f"files_{i}": f"data/C{i}.csv" for i in range(1, 4)})
    material = src.root.name == "f2gap401600"
    item_header, cost_header, req_header, prefix = (("Material ID", "cost", "Indicator ID", "Indicator_")
                                                  if material else ("Employee_ID", "Salary", "Task_ID", "Task_"))
    costs = src.keyed("C1", [item_header, cost_header])
    effects = src.keyed("C2", [item_header] + [f"{prefix}{i}" for i in range(m)])
    thresholds = src.keyed("C3", [req_header, "Threshold"])
    ids = _exact_ids(costs, n, where="C1")
    _exact_ids(effects, n, where="C2")
    reqs = _exact_ids(thresholds, m, where="C3")
    b = _Build()
    items = [{"id": i, "variable": b.var(f"select/{i}", "binary"),
              "cost": _num(costs[i][0]), "effects": [_num(x) for x in effects[i]]} for i in ids]
    rhs = [_num(thresholds[i][0]) for i in reqs]
    b.model.set_objective({r["variable"]: r["cost"] for r in items})
    for j, target in enumerate(rhs):
        b.row({r["variable"]: r["effects"][j] for r in items}, ">=", target)
    return b, {"kind": "signed_binary_covering", "items": items, "requirements": reqs, "thresholds": rhs}, ["signed_binary_covering", "negative_costs", "negative_coefficients"], "f2gap_signed_covering"


def _packing(src):
    n = _count(src.params["N"], "N")
    if _count(src.params["A"], "A") != 3:
        raise SourceTaskError("only audited three-axis packing is supported")
    src.files({k: f"data/{k}.csv" for k in ("container", "items", "orientations")})
    container = src.table("container", ["container_id", "length", "width", "height"])
    if len(container) != 1:
        raise SourceTaskError("exactly one container is required")
    dims = [_num(x) for x in container[0][1:]]
    if min(dims) <= 0:
        raise SourceTaskError("container dimensions must be positive")
    items = src.keyed("items", ["item_id", "item_name", "profit"])
    if len(items) != n:
        raise SourceTaskError("item count disagrees with N")
    options = {i: {} for i in items}
    for row in src.table("orientations", ["item_id", "orientation_id", "length", "width", "height"]):
        i, o = row[:2]
        if i not in items or o in options[i] or not o:
            raise SourceTaskError("unknown item or duplicate orientation ID")
        size = [_num(v) for v in row[2:]]
        if min(size) <= 0:
            raise SourceTaskError("orientation dimensions must be positive")
        options[i][o] = size
    if any(not x for x in options.values()):
        raise SourceTaskError("every item needs an allowed orientation")
    b = _Build("max")
    records = []
    for i, row in items.items():
        profit = _num(row[1])
        if profit < 0:
            raise SourceTaskError("source profit must be nonnegative")
        r = {"id": i, "profit": profit, "selected": b.var(f"loaded/{i}", "binary"),
             "position": [b.var(f"position/{i}/{a}", ub=dims[a]) for a in range(3)],
             "options": [{"id": o, "size": size, "variable": b.var(f"orientation/{i}/{o}", "binary")}
                         for o, size in options[i].items()]}
        records.append(r)
        b.row({r["selected"]: -1, **{o["variable"]: 1 for o in r["options"]}}, "==", 0)
        for a in range(3):
            # x + oriented extent <= container; unused items have zero extent.
            b.row({r["position"][a]: 1, **{o["variable"]: o["size"][a] for o in r["options"]}}, "<=", dims[a])
    pairs = []
    for index, left in enumerate(records):
        for right in records[index + 1:]:
            ordering = []
            for a in range(3):
                for first, second in ((left, right), (right, left)):
                    v = b.var(f"before/{first['id']}/{second['id']}/{a}", "binary")
                    ordering.append(v)
                    # Position bounds make M=container dimension sufficient.
                    b.row({first["position"][a]: 1, second["position"][a]: -1, v: dims[a],
                           **{o["variable"]: o["size"][a] for o in first["options"]}}, "<=", dims[a])
                    b.row({v: 1, first["selected"]: -1}, "<=", 0)
                    b.row({v: 1, second["selected"]: -1}, "<=", 0)
            b.row({**{v: 1 for v in ordering}, left["selected"]: -1, right["selected"]: -1}, ">=", -1)
            pairs.append({"left": left["id"], "right": right["id"], "separation_variables": ordering})
    b.model.set_objective({r["selected"]: r["profit"] for r in records}, sense="max")
    return b, {"kind": "orthogonal_3d_packing", "container_id": container[0][0], "dimensions": dims,
               "items": records, "pairs": pairs}, ["orthogonal_3d_packing", "disjunctive_nonoverlap", "mixed_binary_continuous"], "pigeon_3d_packing"


def _soft_assignment(src):
    n, m = _count(src.params["N1"], "N1"), _count(src.params["N2"], "N2")
    src.files({f"files_{i}": f"data/C{i}.csv" for i in range(1, 4)})
    header = ["ShiftID"] + [f"Emp{i}" for i in range(1, n + 1)]
    work, cost = src.keyed("C1", header), src.keyed("C2", header)
    limits = src.keyed("C3", ["ShiftID", "MaxWorkload", "MaxCost"])
    shifts = _exact_ids(work, m, 1, "C1")
    _exact_ids(cost, m, 1, "C2")
    _exact_ids(limits, m, 1, "C3")
    b = _Build()
    employees = [str(i) for i in range(1, n + 1)]
    records = []
    for j in shifts:
        r = {"id": j, "work": [_num(v) for v in work[j]], "cost": [_num(v) for v in cost[j]],
             "limits": [_num(v) for v in limits[j]],
             "variables": [b.var(f"assignment/{i}/{j}", "binary") for i in employees],
             "slacks": [b.var(f"excess/{j}/{kind}") for kind in ("workload", "cost")]}
        records.append(r)
        b.row(dict.fromkeys(r["variables"], 1), ">=", 1)
        for k, kind in enumerate(("work", "cost")):
            b.row({**dict(zip(r["variables"], r[kind])), r["slacks"][k]: -1}, "<=", r["limits"][k])
    for i in range(n):
        b.row({r["variables"][i]: 1 for r in records}, "==", 1)
    b.model.set_objective({v: 1 for r in records for v in r["slacks"]})
    return b, {"kind": "soft_limit_assignment", "employees": employees, "shifts": records,
               "objective_semantics": "independent sum of actual excess; auxiliary penalty objective must be tight"}, ["soft_limit_assignment", "epigraph_penalties", "mixed_binary_continuous"], "neos_911970_soft_assignment"


def _transport(src):
    n, m = _count(src.params["N2"], "N2"), _count(src.params["N1"], "N1")
    src.files({f"files_{i}": f"data/C{i}.csv" for i in range(1, 5)})
    supply = src.keyed("C1", ["VehicleID", "Quantity"])
    ids = _exact_ids(supply, n, 1, "C1")
    destinations = [str(j) for j in range(1, m + 1)]
    costs = src.keyed("C2", ["VehicleID"] + destinations)
    capacities = src.keyed("C3", ["VehicleID"] + destinations)
    demand = src.keyed("C4", ["LocationID", "RequiredQuantity"])
    _exact_ids(costs, n, 1, "C2"); _exact_ids(capacities, n, 1, "C3")
    _exact_ids(demand, m, 1, "C4")
    b = _Build()
    records = []
    for i in ids:
        q = _count(supply[i][0], "vehicle quantity", zero=True)
        r = {"id": i, "quantity": q, "costs": [_num(v) for v in costs[i]],
             "capacities": [_num(v) for v in capacities[i]],
             "variables": [b.var(f"vehicles/{i}/{j}", "integer", ub=q) for j in destinations]}
        if min(r["capacities"]) < 0 or min(r["costs"]) < 0:
            raise SourceTaskError("vehicle costs/capacities must be nonnegative")
        records.append(r)
        b.row(dict.fromkeys(r["variables"], 1), "<=", q)
    rhs = [_num(demand[j][0]) for j in destinations]
    for j, target in enumerate(rhs):
        b.row({r["variables"][j]: r["capacities"][j] for r in records}, ">=", target)
    b.model.set_objective({v: c for r in records for v, c in zip(r["variables"], r["costs"])})
    return b, {"kind": "integer_transportation", "vehicles": records, "destinations": destinations, "demand": rhs}, ["integer_transportation", "capacitated_covering"], "gt2_vehicle_dispatch"


def _patterns(src):
    n, m, limit = (_count(src.params[k], k) for k in ("N", "M", "R"))
    src.files({k: f"data/{k}.csv" for k in ("items", "patterns", "parameters")})
    params = src.keyed("parameters", ["parameter", "value"])
    if set(params) != {"N", "M", "R", "regular_plan_cost", "penalty_pattern_cost"}:
        raise SourceTaskError("parameters CSV keys disagree with audited schema")
    for key, row in params.items():
        if _num(row[0]) != _num(src.params[key]):
            raise SourceTaskError("parameter CSV and source metadata disagree")
    items = src.keyed("items", ["item_id", "demand"])
    ids = _exact_ids(items, m, where="items")
    patterns = src.keyed("patterns", ["pattern_id"] + [f"item_{i}" for i in range(m)])
    pids = _exact_ids(patterns, n, where="patterns")
    regular, emergency = (_num(src.params[k]) for k in ("regular_plan_cost", "penalty_pattern_cost"))
    if regular < 0 or emergency <= 0:
        raise SourceTaskError("invalid pattern/emergency costs")
    b = _Build()
    records = [{"id": i, "outputs": [_num(v) for v in patterns[i]],
                "variable": b.var(f"pattern/{i}", "binary")} for i in pids]
    y = b.var("shared_emergency")
    demand = [_num(items[i][0]) for i in ids]
    if any(v < 0 for r in records for v in r["outputs"]) or min(demand) < 0:
        raise SourceTaskError("negative pattern output or demand")
    b.row({r["variable"]: 1 for r in records}, "<=", limit)
    for j, rhs in enumerate(demand):
        b.row({**{r["variable"]: r["outputs"][j] for r in records}, y: 1}, ">=", rhs)
    b.model.set_objective({**{r["variable"]: regular for r in records}, y: emergency})
    return b, {"kind": "pattern_selection_shared_emergency", "items": ids, "demand": demand,
               "patterns": records, "limit": limit, "regular_cost": regular, "emergency_cost": emergency,
               "emergency_variable": y}, ["pattern_selection", "shared_continuous_recourse", "dense_covering"], "mas_pattern_shared_emergency"


def _basketball(src):
    n, quarters, on_court = (_count(src.params[k], k) for k in ("N1", "N2", "P"))
    _count(src.params["L"], "L", zero=True)
    src.files({})
    if on_court > n:
        raise SourceTaskError("on-court player count exceeds team size")
    slots = 2 * quarters
    b = _Build("max")
    records = [{"id": str(i), "variables": [b.var(f"playing/{i}/{t}", "binary") for t in range(slots)]} for i in range(n)]
    z = b.var("minimum_half_quarter_slots", "integer", ub=slots)
    for t in range(slots):
        b.row({r["variables"][t]: 1 for r in records}, "==", on_court)
    for r in records:
        b.row({**dict.fromkeys(r["variables"], 1), z: -1}, ">=", 0)
    b.model.set_objective({z: 1}, sense="max")
    return b, {"kind": "maxmin_basketball_roster", "players": records, "slots": slots,
               "on_court": on_court, "minimum_variable": z,
               "objective_unit": "half-quarter slots (no physical quarter duration is supplied)"}, ["maxmin_roster", "all_integer", "fairness"], "basketball_halfquarter_roster"


def _network(src):
    src.files({k: f"data/{k}.csv" for k in ("nodes", "commodities", "arcs", "degree_requirements", "demands", "capacity_multipliers")})
    nodes = src.keyed("nodes", ["node_id", "node_name"])
    commodities = src.keyed("commodities", ["commodity_id", "source_node", "commodity_name"])
    arcs = src.keyed("arcs", ["arc_id", "from_node", "to_node", "x_decision_type", "x_lb", "x_ub"])
    degree = src.keyed("degree_requirements", ["node_id", "required_outgoing", "required_incoming"])
    if (len(nodes) != _count(src.params["N_nodes"], "N_nodes") or
            len(arcs) != _count(src.params["N_arcs"], "N_arcs") or
            len(commodities) != _count(src.params["N_commodities"], "N_commodities") or set(degree) != set(nodes)):
        raise SourceTaskError("network counts/universe disagree")
    if any(r[0] not in nodes for r in commodities.values()):
        raise SourceTaskError("unknown commodity origin")
    b = _Build()
    edges = []
    for i, row in arcs.items():
        start, end, kind, lb, ub = row
        if start not in nodes or end not in nodes or start == end or kind not in {"integer", "continuous"}:
            raise SourceTaskError("invalid source arc/endpoints/type")
        low, high = _num(lb), _num(ub)
        if low < 0 or high < low:
            raise SourceTaskError("invalid activation bounds")
        edges.append({"id": i, "from": start, "to": end,
                      "activation": b.var(f"activation/{i}", kind, low, high),
                      "total": b.var(f"total_flow/{i}")})
    by_arc = {r["id"]: r for r in edges}
    flows, pairs = [], set()
    for k, a, cap in src.table("capacity_multipliers", ["commodity_id", "arc_id", "capacity_multiplier"]):
        if k not in commodities or a not in arcs or (k, a) in pairs:
            raise SourceTaskError("unknown or duplicate commodity/arc capacity")
        capacity = _num(cap)
        if capacity < 0:
            raise SourceTaskError("negative flow capacity")
        pairs.add((k, a))
        flows.append({"commodity": k, "arc": a, "capacity": capacity, "variable": b.var(f"flow/{k}/{a}")})
    demands, seen = [], set()
    for k, node, net in src.table("demands", ["commodity_id", "node_id", "net_inflow"]):
        if k not in commodities or node not in nodes or node == commodities[k][0] or (k, node) in seen:
            raise SourceTaskError("unknown/duplicate/origin demand row")
        seen.add((k, node))
        demands.append({"commodity": k, "node": node, "net_inflow": _num(net)})
    if seen != {(k, node) for k, row in commodities.items() for node in nodes if node != row[0]}:
        raise SourceTaskError("network demands must cover all nonorigin sites")
    z = b.var("congestion_bound")
    degrees = []
    for node, row in degree.items():
        outgoing, incoming = _num(row[0]), _num(row[1])
        if outgoing != _num(src.params["required_outgoing"]) or incoming != _num(src.params["required_incoming"]):
            raise SourceTaskError("degree metadata and CSV disagree")
        degrees.append({"id": node, "outgoing": outgoing, "incoming": incoming})
        b.row({a["activation"]: 1 for a in edges if a["from"] == node}, "==", outgoing)
        b.row({a["activation"]: 1 for a in edges if a["to"] == node}, "==", incoming)
    for arc in edges:
        b.row({**{f["variable"]: 1 for f in flows if f["arc"] == arc["id"]}, arc["total"]: -1}, "==", 0)
        b.row({arc["total"]: 1, z: -1}, "<=", 0)
    for f in flows:
        b.row({f["variable"]: 1, by_arc[f["arc"]]["activation"]: -f["capacity"]}, "<=", 0)
    for d in demands:
        coeffs = {}
        for f in flows:
            if f["commodity"] == d["commodity"]:
                a = by_arc[f["arc"]]
                c = int(a["to"] == d["node"]) - int(a["from"] == d["node"])
                if c:
                    coeffs[f["variable"]] = c
        b.row(coeffs, "==", d["net_inflow"])
    b.model.set_objective({z: 1})
    return b, {"kind": "mixed_multicommodity_network", "nodes": list(nodes),
               "commodities": [{"id": k, "origin": row[0]} for k, row in commodities.items()],
               "arcs": edges, "flows": flows, "demands": demands, "degrees": degrees,
               "congestion_variable": z, "objective_semantics": "independent largest total lane flow; auxiliary congestion objective must be tight"}, ["multicommodity_network_design", "mixed_activation_types", "minimax_congestion", "low_integer_ratio"], "bienst_mixed_network"


def prepare(source_root: Path, task_id: str, instance_id: str | None = None) -> PreparedTask:
    if task_id not in SUPPORTED_TASKS:
        raise UnsupportedSourceTask(f"unsupported MIPLIB-NL task {task_id!r}: {BLOCKED_TASKS.get(task_id, 'not audited')}")
    if instance_id is not None and instance_id != task_id:
        raise SourceTaskError("instance_id must preserve the original source task_id")
    src = _Input(source_root, task_id)
    build = (_selection if task_id.startswith("f2gap") else _packing if task_id.startswith("pigeon-")
             else _soft_assignment if task_id == "neos-911970" else _transport if task_id == "gt2"
             else _patterns if task_id.startswith("mas") else _basketball if task_id == "b-ball" else _network)
    b, data, tags, template = build(src)
    data.update(source_task_id=task_id,
                domains={k: {"type": v["type"], "lb": v["lb"], "ub": v["ub"]} for k, v in b.model.variables.items()})
    safe = {"abstract_problem": src.meta["abstract_problem"], "parameters": src.params,
            "files": {key: {"path": path} for key, path in src.expected.items()}}
    agent = {"instance.json": json.dumps(safe, ensure_ascii=False, indent=2) + "\n",
             **{p: value for p, value in src.raw.items() if p != "instance.json"}}
    review = "Declared source NL and whitelisted parameter/CSV records; own linear formulation and independent source-space verifier. Reference code is never executed."
    if task_id == "f2gap401600":
        review += " Material/Indicator headers differ from upstream employee-based reference reader; own loader follows actual source CSV."
    if task_id.startswith("mas"):
        review += " Objective is exact CSV regular_plan_cost*selected_count + penalty_pattern_cost*shared_emergency, not roll count alone."
    provenance = {"source_dataset": "MIPLIB-NL SDRL corrected", "source_revision": SOURCE_REVISION,
                  "source_task_id": task_id, "source_instance_id": task_id, "instance_id": task_id,
                  "origin_group": task_id, "source_template_group": template, "family_tags": tags,
                  "source_root": str(src.root), "input_whitelist": list(src.raw),
                  "source_hashes": {p: hashlib.sha256(raw).hexdigest() for p, raw in src.raw.items()},
                  "reference_code_executed": False, "gold_used": False,
                  "independent_optimality_verified": False, "semantic_review_basis": review,
                  "auxiliary_objective_policy": "recompute business objective independently and require auxiliary objective agreement; no silent value rewriting",
                  "preparation_limits_are_not_evaluation_budgets": True}
    provenance["preparation_verifier_numeric_policy"] = {"absolute_tolerance": TOL,
        "relative_tolerance": 1e-9, "evaluation_policy_frozen": False}
    mapping = {"problem_kind": data["kind"], "source_template_group": template,
               "variable_to_source_id": {v: k for k, v in b.keys.items()}, "semantic_review_basis": review}
    return PreparedTask(ADAPTER_ID, provenance, b.model, data, agent, mapping)


def _values(task, values):
    domains = task.source_data["domains"]
    if not isinstance(values, Mapping) or set(values) != set(domains):
        raise SourceTaskError("candidate must provide every source-mapped model variable exactly once")
    out = {}
    for name, domain in domains.items():
        raw = values[name]
        if isinstance(raw, bool) or not isinstance(raw, (float, int)):
            raise SourceTaskError(f"candidate {name}: expected numeric value")
        value = _num(raw)
        if domain["type"] != "continuous":
            if abs(value - round(value)) > integer_tolerance(TOL):
                raise SourceTaskError(f"source integrality violated: {name}")
            value = float(round(value))
        for key, lower in (("lb", True), ("ub", False)):
            bound = domain[key]
            if bound is not None and ((lower and value < bound - _tol(value, bound)) or
                                      (not lower and value > bound + _tol(value, bound))):
                raise SourceTaskError(f"source bound violated: {name}")
        out[name] = value
    return out


def _tol(left, right=0):
    return feasibility(left, right, abs_tol=TOL, rel_tol=1e-9)


def decode(task: PreparedTask, values: Mapping) -> dict:
    numeric = _values(task, values)
    return {"source_task_id": task.source_data["source_task_id"], "problem_kind": task.source_data["kind"],
            "source_variables": {source: numeric[name] for name, source in task.mapping["variable_to_source_id"].items()},
            "raw_model_values": dict(values)}


def verify(task: PreparedTask, values: Mapping) -> EvalResult:
    """Check original records and physical semantics, not generated model rows."""
    try:
        x = _values(task, values)
        d = task.source_data
        bad = []

        def check(lhs, sense, rhs, label, *, objective=False):
            tol = objective_tolerance(lhs, rhs, abs_tol=TOL, rel_tol=1e-9) if objective else _tol(lhs, rhs)
            ok = abs(lhs - rhs) <= tol if sense == "==" else lhs <= rhs + tol if sense == "<=" else lhs >= rhs - tol
            if not math.isfinite(lhs) or not ok:
                bad.append(f"source {label} violated")

        kind = d["kind"]
        if kind == "signed_binary_covering":
            for j, rhs in enumerate(d["thresholds"]):
                check(math.fsum(r["effects"][j] * x[r["variable"]] for r in d["items"]), ">=", rhs, f"requirement {d['requirements'][j]}")
            objective = math.fsum(r["cost"] * x[r["variable"]] for r in d["items"])
        elif kind == "orthogonal_3d_packing":
            loaded = []
            for r in d["items"]:
                selected = x[r["selected"]]
                options = [o for o in r["options"] if x[o["variable"]] > .5]
                check(len(options), "==", selected, f"one orientation {r['id']}")
                if selected and len(options) == 1:
                    pos, size = [x[v] for v in r["position"]], options[0]["size"]
                    for a in range(3):
                        check(pos[a] + size[a], "<=", d["dimensions"][a], f"container axis {a} item {r['id']}")
                    loaded.append((r["id"], pos, size))
            for i, left in enumerate(loaded):
                for right in loaded[i + 1:]:
                    separate = any(left[1][a] + left[2][a] <= right[1][a] + _tol(left[1][a] + left[2][a], right[1][a]) or
                                   right[1][a] + right[2][a] <= left[1][a] + _tol(right[1][a] + right[2][a], left[1][a]) for a in range(3))
                    if not separate:
                        bad.append(f"source overlapping items {left[0]}/{right[0]}")
            objective = math.fsum(r["profit"] * x[r["selected"]] for r in d["items"])
        elif kind == "soft_limit_assignment":
            excesses = []
            for i, employee in enumerate(d["employees"]):
                check(math.fsum(x[r["variables"][i]] for r in d["shifts"]), "==", 1, f"employee assignment {employee}")
            for r in d["shifts"]:
                check(math.fsum(x[v] for v in r["variables"]), ">=", 1, f"shift coverage {r['id']}")
                for k, label in enumerate(("work", "cost")):
                    total = math.fsum(c * x[v] for c, v in zip(r[label], r["variables"]))
                    check(total - x[r["slacks"][k]], "<=", r["limits"][k], f"{label} penalty bound {r['id']}")
                    excesses.append(max(0.0, total - r["limits"][k]))
            objective = math.fsum(excesses)
            check(math.fsum(x[v] for r in d["shifts"] for v in r["slacks"]), "==", objective, "penalty objective auxiliary tightness", objective=True)
        elif kind == "integer_transportation":
            for r in d["vehicles"]:
                check(math.fsum(x[v] for v in r["variables"]), "<=", r["quantity"], f"vehicle supply {r['id']}")
            for j, rhs in enumerate(d["demand"]):
                check(math.fsum(r["capacities"][j] * x[r["variables"][j]] for r in d["vehicles"]), ">=", rhs, f"destination {d['destinations'][j]}")
            objective = math.fsum(c * x[v] for r in d["vehicles"] for c, v in zip(r["costs"], r["variables"]))
        elif kind == "pattern_selection_shared_emergency":
            selected = math.fsum(x[r["variable"]] for r in d["patterns"])
            emergency = x[d["emergency_variable"]]
            check(selected, "<=", d["limit"], "regular pattern limit")
            for j, rhs in enumerate(d["demand"]):
                check(math.fsum(r["outputs"][j] * x[r["variable"]] for r in d["patterns"]) + emergency, ">=", rhs, f"item supply {d['items'][j]}")
            objective = selected * d["regular_cost"] + emergency * d["emergency_cost"]
        elif kind == "maxmin_basketball_roster":
            for t in range(d["slots"]):
                check(math.fsum(x[r["variables"][t]] for r in d["players"]), "==", d["on_court"], f"on-court count slot {t}")
            for r in d["players"]:
                check(math.fsum(x[v] for v in r["variables"]), ">=", x[d["minimum_variable"]], f"minimum playing guarantee {r['id']}")
            objective = min(math.fsum(x[v] for v in r["variables"]) for r in d["players"])
            check(x[d["minimum_variable"]], "==", objective, "minimum playing objective auxiliary tightness", objective=True)
        elif kind == "mixed_multicommodity_network":
            by_arc = {a["id"]: a for a in d["arcs"]}
            lane_totals = []
            for node in d["degrees"]:
                for label, endpoint in (("outgoing", "from"), ("incoming", "to")):
                    check(math.fsum(x[a["activation"]] for a in d["arcs"] if a[endpoint] == node["id"]), "==", node[label], f"{label} degree {node['id']}")
            for a in d["arcs"]:
                actual = math.fsum(x[f["variable"]] for f in d["flows"] if f["arc"] == a["id"])
                lane_totals.append(actual)
                check(actual, "==", x[a["total"]], f"total flow {a['id']}")
                check(actual, "<=", x[d["congestion_variable"]], f"congestion bound {a['id']}")
            for f in d["flows"]:
                check(x[f["variable"]], "<=", f["capacity"] * x[by_arc[f["arc"]]["activation"]], f"commodity capacity {f['commodity']}/{f['arc']}")
            for demand in d["demands"]:
                balance = math.fsum((int(by_arc[f["arc"]]["to"] == demand["node"]) - int(by_arc[f["arc"]]["from"] == demand["node"])) * x[f["variable"]]
                                    for f in d["flows"] if f["commodity"] == demand["commodity"])
                check(balance, "==", demand["net_inflow"], f"net inflow {demand['commodity']}/{demand['node']}")
            objective = max(lane_totals)
            check(x[d["congestion_variable"]], "==", objective, "congestion objective auxiliary tightness", objective=True)
        else:
            raise SourceTaskError("unknown independent source verifier kind")
        if not math.isfinite(objective):
            raise SourceTaskError("nonfinite source objective")
        return EvalResult(not bad, objective, bad[:100])
    except (SourceTaskError, KeyError, TypeError, OverflowError, ValueError) as exc:
        return EvalResult(False, None, [str(exc)])
