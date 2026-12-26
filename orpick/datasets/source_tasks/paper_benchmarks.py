"""Curated, source-pinned OPT-Engine and LogiOR numerical tasks.

Downloaded programs are never imported or executed.  Text is parsed only for a
small audited row whitelist; LogiOR data are manually transcribed and bound to
the original question hash.  Reference objectives never enter prepared inputs.
Different OPT-Engine rows remain members of the same template mother group.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
import re

from ...families.base import EvalResult
from .comparison_numeric import feasibility, integer_tolerance
from .common import (LinearModel, PreparedTask, SourceTaskError,
                     UnsupportedSourceTask, checked_values, pin_file,
                     MAX_INPUT_FILE_BYTES)

ADAPTER_ID = "paper_benchmarks_linear_v1"
OPT_REVISION = "d84a4b49187071debf16f50ba03a193776213edd"
LOGIOR_REVISION = "5293e24861a65d1e4a2f61f4fad0a81de901ee38"
OPT_FILE = "data/optengine/github/test_data/canonical/canonical.jsonl"
OPT_SHA256 = "fdc7021278c22b6ffce068a95f0ad7d705cfe50674647b73e6af34f9c97840f5"
OPT_ROWS = {
    "opte_production": ("Production", (1650, 1719)),
    "opte_transportation": ("Transportation", (1730, 1800)),
    "opte_portfolio": ("Portfolio", (1250, 1400)),
    "opte_network_flow": ("NetworkFlow", (1200, 1240)),
    "opte_bin_packing": ("BinPacking", (0, 300)),
    "opte_job_shop": ("JobShop", (780, 850)),
}
LOGIOR_SPECS = {'prob_023': {'family': 'chemical_blending',
              'input': {'chemical_ids': ['1', '2', '3', '4'],
                        'ingredient_ids': ['A', 'B', 'C'],
                        'cost': [8, 10, 11, 14],
                        'content': [[0.03, 0.02, 0.01],
                                    [0.06, 0.04, 0.01],
                                    [0.1, 0.03, 0.04],
                                    [0.12, 0.09, 0.04]],
                        'min_fraction': [0.08, 0.04, 0.02],
                        'chemical_min': [0, 100, 0, 0],
                        'target': 1000},
              'source_files': {'question.txt': {'sha256': '75a4fbae1ed6dd52f5b5b9268617be7458a8aee6c906b9734744a240c049f043',
                                                'bytes': 867},
                               'model.txt': {'sha256': 'a15dc54f6d66316dadd6f4f5fc82a9889d66a4d64abe1a0b5bbe4e761b2a20b9',
                                             'bytes': 1231},
                               'code.py': {'sha256': 'ce09f1c3a2e8b13fc4530be9e92fc479267633606983c1ec5d884219d5f48f1f',
                                           'bytes': 1931}},
              'semantic_risks': []},
 'prob_029': {'family': 'fixed_charge_size_substitution',
              'input': {'container_ids': ['1', '2', '3', '4', '5', '6', '7'],
                        'volume': [17, 19, 21, 23, 25, 29, 33],
                        'demand': [500, 400, 300, 250, 200, 150, 100],
                        'fixed_cost': 1000},
              'source_files': {'question.txt': {'sha256': '30db7252340f7513a1307670995f033ee7d643d9df868785b4be839c635ebca6',
                                                'bytes': 1045},
                               'model.txt': {'sha256': 'af78d5d54c0bd331383204b607c7c861460fc0758a3979f6e16fcc4478bafd51',
                                             'bytes': 1331},
                               'code.py': {'sha256': '9b05817e61a547b14b1e5568a3647b8b550aeb1570345851f9fd58e3d6b41e53',
                                           'bytes': 2246}},
              'semantic_risks': ['Question asks for a shortest-path formulation, while the reference '
                                 'model and code provide a fixed-charge integer formulation. The '
                                 'numerical optimization task is equivalent; preserve requested '
                                 'formulation as source metadata rather than claim exact formulation '
                                 'reproduction.',
                                 'All decision variables are integer or binary, despite source type '
                                 'label MIP; classify as all-integer for coverage.']},
 'prob_058': {'family': 'two_dimensional_strip_packing',
              'input': {'parcel_ids': ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12'],
                        'width': [30, 25, 40, 15, 35, 20, 25, 30, 15, 20, 10, 25],
                        'height': [40, 35, 20, 25, 30, 15, 20, 25, 10, 30, 15, 10],
                        'container_width': 100,
                        'rotations_allowed': False,
                        'source_big_m': 1000},
              'source_files': {'question.txt': {'sha256': '46f242037493efbac05f7e2bc1467160b60d67ddfa9f452c844ce9fd0aeaa8e7',
                                                'bytes': 704},
                               'model.txt': {'sha256': 'ac1162391abef00c32b576535fa49b0fb43c27514680aa6df1eca8a7a54ae67a',
                                             'bytes': 1811},
                               'code.py': {'sha256': '84549419cfdaad5bbf04d9b9ed2c82b8761438284def169f5b091c42850bb011',
                                           'bytes': 1835}},
              'semantic_risks': ['Source model prose declares pair variables only for i<j but uses '
                                 'their reversed indices. Code clarifies directed pair variables. Own '
                                 'trusted model should instantiate all four relative directions per '
                                 'unordered pair and omit unused diagonals.',
                                 'Source big-M=1000 is formulation metadata, not task data or an '
                                 'evaluation budget. An independently derived height cap=sum(height) '
                                 'and M=max(container_width,sum(height)) is optimization-equivalent; '
                                 'document if used.']},
 'prob_064': {'family': 'capacitated_multicommodity_network_flow',
              'input': {'nodes': ['P1', 'P2', 'N1', 'N2', 'N3', 'N4', 'N5', 'S1', 'S2', 'S3'],
                        'commodities': ['Cola', 'Juice', 'Water'],
                        'arcs': [{'tail': 'P1', 'head': 'N1', 'capacity': 80, 'cost': 2},
                                 {'tail': 'P1', 'head': 'N2', 'capacity': 60, 'cost': 3},
                                 {'tail': 'P2', 'head': 'N3', 'capacity': 90, 'cost': 2},
                                 {'tail': 'N1', 'head': 'N3', 'capacity': 50, 'cost': 1},
                                 {'tail': 'N2', 'head': 'N4', 'capacity': 70, 'cost': 2},
                                 {'tail': 'N3', 'head': 'N5', 'capacity': 100, 'cost': 3},
                                 {'tail': 'N4', 'head': 'S1', 'capacity': None, 'cost': 1},
                                 {'tail': 'N4', 'head': 'S2', 'capacity': None, 'cost': 2},
                                 {'tail': 'N5', 'head': 'S2', 'capacity': None, 'cost': 1},
                                 {'tail': 'N5', 'head': 'S3', 'capacity': None, 'cost': 2}],
                        'demand': {'S1': [30, 15, 10], 'S2': [20, 25, 15], 'S3': [10, 5, 20]},
                        'supply': {'P1': [40, 30, 20], 'P2': [30, 25, 40]}},
              'source_files': {'question.txt': {'sha256': 'b9f3b520ee28f40db5d5e6a4746809184991abb2f331d85b4ae8eda613c046b4',
                                                'bytes': 1074},
                               'model.txt': {'sha256': 'a218bc8e2d79a87e62cc3cb35b37490243b36dbdbeed0772f5bacc1c2468f4bc',
                                             'bytes': 1503},
                               'code.py': {'sha256': '6bdc5dccff050f2a22abdfdc4a7fc2dee627e27c04e0836258f3e429ffc99e26',
                                           'bytes': 2212}},
              'semantic_risks': ['Reference model says N3->N5 capacity corrected to 100; downloaded '
                                 'question and code both already use 100, so no alteration needed.',
                                 'Use JSON null for infinite arc capacity; do not emit non-finite JSON '
                                 'numbers.']},
 'prob_070': {'family': 'open_shop_scheduling',
              'input': {'job_ids': ['C1', 'C2', 'C3', 'C4'],
                        'machine_ids': ['T1', 'T2', 'T3'],
                        'duration': [[2, 3, 1], [4, 2, 3], [1, 5, 2], [3, 2, 4]]},
              'source_files': {'question.txt': {'sha256': '36b335390e7eb94157e32d68e132f21906d8468c2d7fba0b5d7ff9933da57ed4',
                                                'bytes': 1242},
                               'model.txt': {'sha256': 'e9268f18c1b8aabaeea1b4a5ce8a6254b4357544660b1abac38c993db1f5e388',
                                             'bytes': 2091},
                               'code.py': {'sha256': 'dc9a44d1a23691f53ae66b23f862d9280a72727bf76bb8547e06eb02ec03d1a8',
                                           'bytes': 2421}},
              'semantic_risks': ['This is open-shop scheduling, not job-shop scheduling: operation '
                                 'order within each customer is free, but any two customer operations '
                                 'cannot overlap.',
                                 'Code creates unused order variables for diagonal/reversed indices; '
                                 'omit those in own model and record the simplification.']}}


def _nums(text):
    return [float(x) for x in re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?", text)]


def _parse_opt(cls, question, n):
    """Parse only the exact hash-pinned rows declared in OPT_ROWS."""
    lines = question.splitlines()
    if cls == "Production":
        revenue = [float(x) for x in re.findall(r"revenue is ([\d.]+)", question)]
        times = [[float(x) for x in re.findall(r"Stage \d+ (?:consumes|requires) ([\d.]+)", s)]
                 for s in lines if re.search(r"Stage \d+ (?:consumes|requires)", s)]
        capacity = [float(x) for x in re.findall(
            r"Stage \d+ (?:must remain within|cannot surpass) ([\d.]+)", question)]
        if len(revenue) != n or len(times) != n or any(len(r) != n for r in times) or len(capacity) != n:
            raise SourceTaskError("audited production row no longer matches its numeric schema")
        return {"family": "production", "revenue": revenue, "time": times, "capacity": capacity}
    if cls == "Transportation":
        supply = [float(x) for x in re.findall(r"inventory is ([\d.]+)", question)]
        demand = [float(x) for x in re.findall(r"(?:requires|requirement is) ([\d.]+)", question)]
        table = [[float(x.strip()) for x in s.strip().strip("|").split("|")[1:]]
                 for s in lines if s.strip().startswith("|") and
                 re.fullmatch(r"[\d.]+", s.strip().strip("|").split("|")[1].strip())]
        if len(supply) != n or len(demand) != n or len(table) != n or any(len(r) != n for r in table):
            raise SourceTaskError("audited transportation row no longer matches its numeric schema")
        return {"family": "transportation", "supply": supply, "demand": demand, "cost": table}
    if cls == "Portfolio":
        rows = [s for s in lines if "allocation bounds [" in s]
        profiles = [_nums(s.split(":", 1)[1]) for s in rows]
        if len(profiles) != n or any(len(r) != 4 for r in profiles):
            raise SourceTaskError("audited portfolio row no longer matches its numeric schema")
        labels = [s.split(":", 1)[0].split()[-1] for s in rows]
        subset = re.search(r"[QH] = \{([^}]+)\}", question)
        minimum = re.search(r"collectively receive at least ([\d.]+)", question)
        risk = re.search(r"(?:must not exceed) ([\d.]+)", question)
        ret = re.search(r"(?:must be at least|must be no less than) (\d+(?:\.\d+)?)", question)
        if not all((subset, minimum, risk, ret)):
            raise SourceTaskError("audited portfolio global constraints missing")
        return {"family": "portfolio", "labels": labels, "profiles": profiles,
                "subset": [labels.index(s.strip()) for s in subset[1].split(",")],
                "subset_min": float(minimum[1]), "risk_max": float(risk[1]), "return_min": float(ret[1])}
    if cls == "NetworkFlow":
        supply = [float(x) for x in re.findall(r"Generation capacity = ([\d.]+)", question)]
        demand = [float(x) for x in re.findall(r"Demand = ([\d.]+)", question)]
        pairs = [(float(a), float(b)) for a, b in re.findall(r"capacity = ([\d.]+), cost = ([\d.]+)", question)]
        if len(supply) != n or len(demand) != n or len(pairs) != n*n or sum(supply) != sum(demand):
            raise SourceTaskError("audited balanced network-flow schema changed")
        return {"family": "network_flow", "supply": supply, "demand": demand,
                "capacity": [[pairs[i*n+j][0] for j in range(n)] for i in range(n)],
                "cost": [[pairs[i*n+j][1] for j in range(n)] for i in range(n)]}
    if cls == "BinPacking":
        weights = [float(re.search(r"(?:size )?([\d.]+)", s.split(":", 1)[1])[1])
                   for s in lines if s.lstrip().startswith("*") and ":" in s]
        cap = re.search(r"(?:maximum load of|carry up to) ([\d.]+)", question)
        if len(weights) != n or cap is None:
            raise SourceTaskError("audited bin-packing numeric schema changed")
        return {"family": "bin_packing", "weight": weights, "capacity": float(cap[1])}
    if cls == "JobShop":
        jobs = []
        labels = []
        for s in lines:
            if not s.lstrip().startswith("*"):
                continue
            pairs = re.findall(r"\(([^,()]+),\s*(\d+)\)", s)
            if pairs:
                labels.append(s.split(" requires", 1)[0].lstrip("* "))
                jobs.append([[m.strip(), int(d)] for m, d in pairs])
        if len(jobs) != n or any(len(r) != n for r in jobs):
            raise SourceTaskError("audited job-shop numeric schema changed")
        return {"family": "job_shop", "labels": labels, "jobs": jobs}
    raise UnsupportedSourceTask(cls)


def _var(model, name, kind="continuous", lb=0, ub=None):
    return model.add_variable(name, kind=kind, lb=lb, ub=ub)


def _build(d):
    f = d["family"]
    m = LinearModel()
    if f == "production":
        n = len(d["revenue"])
        for i in range(n): _var(m, f"amount_{i}")
        for j, cap in enumerate(d["capacity"]):
            m.add_constraint(f"stage_{j}", {f"amount_{i}": d["time"][i][j] for i in range(n)}, "<=", cap)
        m.set_objective({f"amount_{i}": v for i, v in enumerate(d["revenue"])}, sense="max")
    elif f in ("transportation", "network_flow"):
        n, k = len(d["supply"]), len(d["demand"])
        for i in range(n):
            for j in range(k): _var(m, f"flow_{i}_{j}", "integer" if f == "network_flow" else "continuous",
                                    ub=d["capacity"][i][j] if f == "network_flow" else None)
        for i in range(n):
            m.add_constraint(f"supply_{i}", {f"flow_{i}_{j}": 1 for j in range(k)},
                             "==" if f == "network_flow" else "<=", d["supply"][i])
        for j in range(k):
            m.add_constraint(f"demand_{j}", {f"flow_{i}_{j}": 1 for i in range(n)}, "==", d["demand"][j])
        m.set_objective({f"flow_{i}_{j}": d["cost"][i][j] for i in range(n) for j in range(k)})
    elif f == "portfolio":
        for i, p in enumerate(d["profiles"]): _var(m, f"share_{i}", lb=p[2], ub=p[3])
        m.add_constraint("budget", {f"share_{i}": 1 for i in range(len(d["profiles"]))}, "==", 1)
        m.add_constraint("subset_min", {f"share_{i}": 1 for i in d["subset"]}, ">=", d["subset_min"])
        m.add_constraint("risk_max", {f"share_{i}": p[1] for i, p in enumerate(d["profiles"])}, "<=", d["risk_max"])
        returns = {f"share_{i}": p[0] for i, p in enumerate(d["profiles"])}
        m.add_constraint("return_min", returns, ">=", d["return_min"])
        m.set_objective(returns, sense="max")
    elif f == "bin_packing":
        n = len(d["weight"])
        for j in range(n):
            _var(m, f"used_{j}", "binary")
            for i in range(n): _var(m, f"assign_{i}_{j}", "binary")
        for i in range(n):
            m.add_constraint(f"one_bin_{i}", {f"assign_{i}_{j}": 1 for j in range(n)}, "==", 1)
        for j in range(n):
            m.add_constraint(f"load_{j}", {**{f"assign_{i}_{j}": w for i, w in enumerate(d["weight"])},
                                            f"used_{j}": -d["capacity"]}, "<=", 0)
            # Exclude empty opened bins, so model objective equals decoded bin count even before optimality.
            m.add_constraint(f"nonempty_{j}", {**{f"assign_{i}_{j}": -1 for i in range(n)}, f"used_{j}": 1}, "<=", 0)
        m.set_objective({f"used_{j}": 1 for j in range(n)})
    elif f in ("job_shop", "open_shop_scheduling"):
        jobs = d["jobs"] if f == "job_shop" else [
            [[machine, p] for machine, p in zip(d["machine_ids"], row)] for row in d["duration"]]
        ops = [(i, j, machine, dur) for i, row in enumerate(jobs) for j, (machine, dur) in enumerate(row)]
        horizon = sum(op[3] for op in ops)
        _var(m, "makespan", ub=horizon)
        for i, j, _, dur in ops:
            _var(m, f"start_{i}_{j}", ub=horizon-dur)
            m.add_constraint(f"finish_{i}_{j}", {f"start_{i}_{j}": 1, "makespan": -1}, "<=", -dur)
            if f == "job_shop" and j:
                m.add_constraint(f"precedence_{i}_{j}", {f"start_{i}_{j-1}": 1, f"start_{i}_{j}": -1}, "<=", -jobs[i][j-1][1])
        index = 0
        for a, b in itertools.combinations(ops, 2):
            if a[2] != b[2] and not (f == "open_shop_scheduling" and a[0] == b[0]): continue
            if f == "job_shop" and a[0] == b[0]: continue
            z = _var(m, f"order_{index}", "binary")
            sa, sb = f"start_{a[0]}_{a[1]}", f"start_{b[0]}_{b[1]}"
            m.add_constraint(f"before_{index}", {sa: 1, sb: -1, z: horizon}, "<=", horizon-a[3])
            m.add_constraint(f"after_{index}", {sb: 1, sa: -1, z: -horizon}, "<=", -b[3])
            index += 1
        m.set_objective({"makespan": 1})
    elif f == "chemical_blending":
        n = len(d["cost"])
        for i in range(n): _var(m, f"amount_{i}", lb=d["chemical_min"][i])
        m.add_constraint("quantity", {f"amount_{i}": 1 for i in range(n)}, "==", d["target"])
        for k, req in enumerate(d["min_fraction"]):
            m.add_constraint(f"ingredient_{k}", {f"amount_{i}": d["content"][i][k] for i in range(n)}, ">=", req*d["target"])
        m.set_objective({f"amount_{i}": c for i, c in enumerate(d["cost"])})
    elif f == "fixed_charge_size_substitution":
        n = len(d["volume"])
        for j in range(n):
            _var(m, f"open_{j}", "binary")
            for i in range(j+1): _var(m, f"assign_{i}_{j}", "integer")
        for i in range(n):
            m.add_constraint(f"demand_{i}", {f"assign_{i}_{j}": 1 for j in range(i, n)}, "==", d["demand"][i])
        for j in range(n):
            m.add_constraint(f"opening_{j}", {**{f"assign_{i}_{j}": 1 for i in range(j+1)}, f"open_{j}": -sum(d["demand"])}, "<=", 0)
        m.set_objective({**{f"open_{j}": d["fixed_cost"] for j in range(n)},
                         **{f"assign_{i}_{j}": d["volume"][j] for j in range(n) for i in range(j+1)}})
    elif f == "capacitated_multicommodity_network_flow":
        arcs, commodities = d["arcs"], d["commodities"]
        for a in range(len(arcs)):
            for k in range(len(commodities)): _var(m, f"flow_{a}_{k}")
        for v, node in enumerate(d["nodes"]):
            for k in range(len(commodities)):
                row = {f"flow_{a}_{k}": (arc["tail"] == node)-(arc["head"] == node)
                       for a, arc in enumerate(arcs) if node in (arc["tail"], arc["head"])}
                rhs = d["supply"][node][k] if node in d["supply"] else -d["demand"][node][k] if node in d["demand"] else 0
                m.add_constraint(f"node_{v}_{k}", row, "<=" if node in d["supply"] else "==", rhs)
        for a, arc in enumerate(arcs):
            if arc["capacity"] is not None:
                m.add_constraint(f"capacity_{a}", {f"flow_{a}_{k}": 1 for k in range(len(commodities))}, "<=", arc["capacity"])
        m.set_objective({f"flow_{a}_{k}": arc["cost"] for a, arc in enumerate(arcs) for k in range(len(commodities))})
    elif f == "two_dimensional_strip_packing":
        horizon = sum(d["height"])
        big_m = max(horizon, d["container_width"])
        _var(m, "height", ub=horizon)
        n = len(d["width"])
        for i in range(n):
            _var(m, f"x_{i}", ub=d["container_width"]-d["width"][i])
            _var(m, f"y_{i}", ub=horizon-d["height"][i])
            m.add_constraint(f"height_{i}", {f"y_{i}": 1, "height": -1}, "<=", -d["height"][i])
        for i, j in itertools.combinations(range(n), 2):
            choices = []
            for axis, lengths in (("x", d["width"]), ("y", d["height"])):
                for a, b in ((i,j),(j,i)):
                    z = _var(m, f"{axis}_before_{a}_{b}", "binary"); choices.append(z)
                    m.add_constraint(f"{axis}_disj_{a}_{b}", {f"{axis}_{a}": 1, f"{axis}_{b}": -1, z: big_m}, "<=", big_m-lengths[a])
            m.add_constraint(f"separate_{i}_{j}", {z: 1 for z in choices}, ">=", 1)
        m.set_objective({"height": 1})
    else:
        raise UnsupportedSourceTask(f)
    return m


def supported_instances():
    result = {t: [f"row_{i}" for i in indices] for t, (_, indices) in OPT_ROWS.items()}
    result.update({f"logior_{t}": ["original"] for t in LOGIOR_SPECS})
    return result


def _asset(root, relative):
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root): raise SourceTaskError("source asset escapes source root")
    if path.stat().st_size > MAX_INPUT_FILE_BYTES: raise SourceTaskError("source asset is too large")
    return path


def prepare(source_root: Path, task_id: str, instance_id: str | None = None) -> PreparedTask:
    root = Path(source_root).resolve()
    if task_id in OPT_ROWS:
        cls, indices = OPT_ROWS[task_id]
        instance_id = instance_id or f"row_{indices[0]}"
        if instance_id not in [f"row_{i}" for i in indices]:
            raise UnsupportedSourceTask(f"unreviewed OPT-Engine row: {instance_id}")
        path = _asset(root, OPT_FILE)
        if pin_file(path)["sha256"] != OPT_SHA256: raise SourceTaskError("OPT-Engine canonical file SHA256 mismatch")
        index = int(instance_id.removeprefix("row_"))
        raw = path.read_text().splitlines()[index]
        row = json.loads(raw)
        if row["problem_class"] != cls or row["experimental_type"] != "canonical":
            raise SourceTaskError("source class or split changed")
        question = row["question"]
        data = _parse_opt(cls, question, row["size"])
        source, revision = "OPT-Engine", OPT_REVISION
        pins = {OPT_FILE: pin_file(path)}
        origin = f"OPT-Engine:template:{cls}"
        notes = ["Different numeric rows and complexity sizes share one template mother group."]
        if cls == "NetworkFlow": notes += ["Integer arc flow follows paper Appendix B.2.4, even though the incidence matrix is integral."]
        split = "canonical"
        source_id = f"canonical.jsonl:zero_based_row:{index}"
    elif task_id.startswith("logior_") and task_id.removeprefix("logior_") in LOGIOR_SPECS:
        key = task_id.removeprefix("logior_")
        if instance_id not in (None, "original"): raise UnsupportedSourceTask(instance_id)
        instance_id = "original"
        spec = LOGIOR_SPECS[key]
        rel = f"data/additional/orthought/datasets/processed/LogiOR/{key}"
        pins = {}
        for name, expected in spec["source_files"].items():
            actual = pin_file(_asset(root, f"{rel}/{name}"))
            if actual != expected: raise SourceTaskError(f"LogiOR source pin mismatch: {key}/{name}")
            pins[f"{rel}/{name}"] = actual
        question = _asset(root, f"{rel}/question.txt").read_text()
        data = {"family": spec["family"], **json.loads(json.dumps(spec["input"]))}
        source, revision, split = "LogiOR", LOGIOR_REVISION, "public_problem_set"
        origin, source_id = f"LogiOR:{key}", key
        notes = spec["semantic_risks"] + ["LogiOR authors describe a new curated dataset adapted from classical solver sets, textbooks, papers and applications; exact earlier mother attribution is not always provided."]
    else:
        raise UnsupportedSourceTask(task_id)
    m = _build(data)
    return PreparedTask(
        adapter_id=ADAPTER_ID,
        provenance={"source_dataset": source, "source_revision": revision, "task_id": task_id,
                    "instance_id": instance_id, "source_split": split, "original_source_id": source_id,
                    "source_task_id": task_id, "source_instance_id": instance_id,
                    "origin_group": origin, "source_files": pins,
                    "source_question_sha256": hashlib.sha256(question.encode()).hexdigest(),
                    "source_semantics": notes, "upstream_code_executed": False,
                    "reference_solution_used": False, "training_role": "public_evaluation_instance",
                    "numerical_policy_frozen": False, "resource_budget_frozen": False,
                    "origin_attribution_status": "template_grouped" if source == "OPT-Engine" else "dataset_item_known_earlier_origin_not_exhaustively_proven"},
        model=m, source_data=data,
        agent_files={"question.txt": question, "instance.json": json.dumps(data, ensure_ascii=False, indent=2),
                     "solution_schema.json": json.dumps({"format": "flat_variable_mapping", "required_variables": list(m.variables),
                                                          "source_family": data["family"]}, indent=2)},
        mapping={"family": data["family"], "format": "semantic_decode_v1"})


def decode(task: PreparedTask, values) -> dict:
    v = checked_values(task.model, values)
    d, f = task.source_data, task.source_data["family"]
    if f in ("production", "chemical_blending"):
        return {"amount": [v[f"amount_{i}"] for i in range(len(d.get("revenue", d.get("cost"))))]}
    if f == "portfolio": return {"share": [v[f"share_{i}"] for i in range(len(d["profiles"]))]}
    if f in ("transportation", "network_flow"):
        return {"flow": [[v[f"flow_{i}_{j}"] for j in range(len(d["demand"]))] for i in range(len(d["supply"]))]}
    if f == "bin_packing":
        n = len(d["weight"])
        return {"assignment": [[v[f"assign_{i}_{j}"] for j in range(n)] for i in range(n)],
                "used": [v[f"used_{j}"] for j in range(n)]}
    if f in ("job_shop", "open_shop_scheduling"):
        sizes = [len(j) for j in d["jobs"]] if f == "job_shop" else [len(r) for r in d["duration"]]
        return {"start": [[v[f"start_{i}_{j}"] for j in range(n)] for i, n in enumerate(sizes)], "makespan": v["makespan"]}
    if f == "fixed_charge_size_substitution":
        n = len(d["volume"])
        return {"open": [v[f"open_{j}"] for j in range(n)],
                "assignment": [[v[f"assign_{i}_{j}"] if j >= i else 0 for j in range(n)] for i in range(n)]}
    if f == "capacitated_multicommodity_network_flow":
        return {"flow": [[v[f"flow_{a}_{k}"] for k in range(len(d["commodities"]))] for a in range(len(d["arcs"]))]}
    if f == "two_dimensional_strip_packing":
        return {"x": [v[f"x_{i}"] for i in range(len(d["width"]))],
                "y": [v[f"y_{i}"] for i in range(len(d["width"]))], "height": v["height"]}
    raise UnsupportedSourceTask(f)


def verify(task: PreparedTask, values) -> EvalResult:
    """Check original business quantities, not the constructed matrix rows.

    This preparation check uses the common adapter's provisional arithmetic
    tolerance. It does not freeze a future experiment's gap or resource policy.
    """
    try:
        s = decode(task, values)
        d, f = task.source_data, task.source_data["family"]
        violations = _source_domains(d, s)
        def check(lhs, sense, rhs, label):
            tol = feasibility(lhs, rhs)
            valid = abs(lhs-rhs) <= tol if sense == "==" else lhs <= rhs+tol if sense == "<=" else lhs >= rhs-tol
            if not valid or not math.isfinite(lhs): violations.append(label)
        if f == "production":
            for j, cap in enumerate(d["capacity"]): check(math.fsum(a*t[j] for a,t in zip(s["amount"],d["time"])), "<=", cap, f"stage_capacity_{j}")
            objective = math.fsum(a*p for a,p in zip(s["amount"],d["revenue"]))
        elif f in ("transportation", "network_flow"):
            for i, cap in enumerate(d["supply"]): check(sum(s["flow"][i]), "==" if f == "network_flow" else "<=", cap, f"source_supply_{i}")
            for j, dem in enumerate(d["demand"]): check(sum(r[j] for r in s["flow"]), "==", dem, f"source_demand_{j}")
            if f == "network_flow":
                for i,r in enumerate(s["flow"]):
                    for j,x in enumerate(r): check(x, "<=", d["capacity"][i][j], f"arc_capacity_{i}_{j}")
            objective = math.fsum(x*c for row, costs in zip(s["flow"],d["cost"]) for x,c in zip(row,costs))
        elif f == "portfolio":
            check(sum(s["share"]), "==", 1, "full_budget")
            check(sum(s["share"][i] for i in d["subset"]), ">=", d["subset_min"], "subset_allocation")
            check(sum(x*p[1] for x,p in zip(s["share"],d["profiles"])), "<=", d["risk_max"], "risk_limit")
            objective = math.fsum(x*p[0] for x,p in zip(s["share"],d["profiles"]))
            check(objective, ">=", d["return_min"], "return_requirement")
        elif f == "bin_packing":
            for i,row in enumerate(s["assignment"]): check(sum(row), "==", 1, f"one_bin_{i}")
            for j,used in enumerate(s["used"]):
                load = sum(w*row[j] for w,row in zip(d["weight"],s["assignment"]))
                check(load, "<=", d["capacity"]*used, f"physical_bin_capacity_{j}")
                check(used, "<=", sum(row[j] for row in s["assignment"]), f"opened_bin_nonempty_{j}")
            objective = sum(s["used"])
        elif f in ("job_shop", "open_shop_scheduling"):
            jobs = d["jobs"] if f == "job_shop" else [[[machine,p] for machine,p in zip(d["machine_ids"],row)] for row in d["duration"]]
            intervals = []
            for i,row in enumerate(jobs):
                for j,(machine,p) in enumerate(row):
                    start = s["start"][i][j]
                    check(start+p, "<=", s["makespan"], f"completion_{i}_{j}")
                    if f == "job_shop" and j: check(s["start"][i][j-1]+row[j-1][1], "<=", start, f"job_sequence_{i}_{j}")
                    intervals.append((i,machine,start,start+p))
            for a,b in itertools.combinations(intervals,2):
                if a[1] == b[1] or (f == "open_shop_scheduling" and a[0] == b[0]):
                    overlap = min(a[3],b[3])-max(a[2],b[2])
                    if overlap > feasibility(overlap, 0, abs_tol=1e-6, rel_tol=0):
                        violations.append("physical_operation_overlap")
            objective = s["makespan"]
        elif f == "chemical_blending":
            check(sum(s["amount"]), "==", d["target"], "blend_quantity")
            for k,req in enumerate(d["min_fraction"]):
                check(sum(a*c[k] for a,c in zip(s["amount"],d["content"])), ">=", req*d["target"], f"ingredient_min_{k}")
            objective = math.fsum(a*c for a,c in zip(s["amount"],d["cost"]))
        elif f == "fixed_charge_size_substitution":
            for i,row in enumerate(s["assignment"]): check(sum(row), "==", d["demand"][i], f"size_demand_{i}")
            for j,opened in enumerate(s["open"]):
                check(sum(row[j] for row in s["assignment"]), "<=", sum(d["demand"])*opened, f"size_requires_opening_{j}")
            objective = d["fixed_cost"]*sum(s["open"])+math.fsum(x*d["volume"][j] for row in s["assignment"] for j,x in enumerate(row))
        elif f == "capacitated_multicommodity_network_flow":
            for node in d["nodes"]:
                for k in range(len(d["commodities"])):
                    incoming = sum(s["flow"][a][k] for a,arc in enumerate(d["arcs"]) if arc["head"] == node)
                    outgoing = sum(s["flow"][a][k] for a,arc in enumerate(d["arcs"]) if arc["tail"] == node)
                    if node in d["supply"]: check(outgoing-incoming, "<=", d["supply"][node][k], f"plant_supply_{node}_{k}")
                    elif node in d["demand"]: check(incoming-outgoing, "==", d["demand"][node][k], f"store_demand_{node}_{k}")
                    else: check(incoming, "==", outgoing, f"transshipment_balance_{node}_{k}")
            for a,arc in enumerate(d["arcs"]):
                if arc["capacity"] is not None: check(sum(s["flow"][a]), "<=", arc["capacity"], f"shared_arc_capacity_{a}")
            objective = math.fsum(sum(flow)*arc["cost"] for flow,arc in zip(s["flow"],d["arcs"]))
        elif f == "two_dimensional_strip_packing":
            n = len(d["width"])
            for i in range(n):
                check(s["x"][i]+d["width"][i], "<=", d["container_width"], f"strip_width_{i}")
                check(s["y"][i]+d["height"][i], "<=", s["height"], f"strip_height_{i}")
            for i,j in itertools.combinations(range(n),2):
                x_overlap = min(s["x"][i]+d["width"][i],s["x"][j]+d["width"][j])-max(s["x"][i],s["x"][j])
                y_overlap = min(s["y"][i]+d["height"][i],s["y"][j]+d["height"][j])-max(s["y"][i],s["y"][j])
                overlap = min(x_overlap, y_overlap)
                if overlap > feasibility(overlap, 0, abs_tol=1e-6, rel_tol=0):
                    violations.append(f"rectangle_overlap_{i}_{j}")
            objective = s["height"]
        else: raise UnsupportedSourceTask(f)
        if not math.isfinite(objective): raise SourceTaskError("non-finite source objective")
        return EvalResult(not violations, objective, violations[:100])
    except (SourceTaskError, ValueError, OverflowError, KeyError) as exc:
        return EvalResult(False, None, [str(exc)])


def _source_domains(d, s):
    """Recheck physical variable domains using source data, independently of IR bounds/types."""
    problems = []
    def domain(x, label, lb=0, ub=None, integer=False):
        if (not math.isfinite(x) or x < lb-feasibility(x, lb, abs_tol=1e-6, rel_tol=0) or
                (ub is not None and x > ub+feasibility(x, ub, abs_tol=1e-6, rel_tol=0))):
            problems.append(f"source_domain_{label}")
        if integer and abs(x-round(x)) > integer_tolerance(): problems.append(f"source_integrality_{label}")
    f = d["family"]
    if f in ("production", "chemical_blending"):
        for i,x in enumerate(s["amount"]): domain(x, f"amount_{i}", lb=d["chemical_min"][i] if f == "chemical_blending" else 0)
    elif f == "portfolio":
        for i,x in enumerate(s["share"]): domain(x, f"share_{i}", lb=d["profiles"][i][2], ub=d["profiles"][i][3])
    elif f in ("transportation", "network_flow", "capacitated_multicommodity_network_flow"):
        for i,row in enumerate(s["flow"]):
            for j,x in enumerate(row): domain(x, f"flow_{i}_{j}", integer=f == "network_flow")
    elif f in ("bin_packing", "fixed_charge_size_substitution"):
        binary = f == "bin_packing"
        for i,row in enumerate(s["assignment"]):
            for j,x in enumerate(row): domain(x, f"assignment_{i}_{j}", ub=1 if binary else None, integer=True)
        for j,x in enumerate(s["used"] if binary else s["open"]): domain(x, f"opening_{j}", ub=1, integer=True)
    elif f in ("job_shop", "open_shop_scheduling"):
        for i,row in enumerate(s["start"]):
            for j,x in enumerate(row): domain(x, f"start_{i}_{j}")
        domain(s["makespan"], "makespan")
    elif f == "two_dimensional_strip_packing":
        for axis in ("x", "y"):
            for i,x in enumerate(s[axis]): domain(x, f"{axis}_{i}")
        domain(s["height"], "height")
    return problems
