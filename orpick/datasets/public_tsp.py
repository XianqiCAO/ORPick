"""Native TSPLIB coordinates, source-space checking, and bounded TSP adapters.

``load_tsp`` keeps an O(n), JSON-safe payload.  ``prepare_for_recipe`` adds a
transient lazy distance view for existing formulations; never serialize that
prepared copy.  The checker reads its separate source geometry, not the solver's
distance view.  EUC_2D uses TSPLIB half-up rounding, not Python's round().

The public procedures below are new engineering baselines, not reproductions of
the historical TSP-LION2015 algorithm portfolio.  Their deadline checks are
cooperative; the external runtime still owns hard resource enforcement.

Distance specification: https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/
and its tsp/TSPFAQ.html.  Display coordinates are never used as edge weights.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import operator
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ..core.types import Instance, Sense
from ..families.base import EvalResult
from ..formulations.base import FORMULATIONS, Formulation


ADAPTER = "tsplib-v1"
SUPPORTED_METRICS = frozenset({"EUC_2D", "ATT", "CEIL_2D"})
# The complete-graph formulations build O(n²) native variables/constraints.
# This explicit engineering ceiling is not a performance measurement or a claim
# that larger instances are mathematically unsupported.
QUADRATIC_MAX_NODES = 500
PUBLIC_PROCEDURE_MAX_NODES = 20_000
_SOURCE_METADATA = (
    "instance_id", "dataset_id", "source_instance_id", "input_sha256",
    "input_ref", "instance_content_sha256", "problem_family", "structure",
    "leakage_keys",
)


def _geometry_hash(source: Mapping[str, Any]) -> str:
    payload = {key: source[key] for key in ("coords", "node_ids", "edge_weight_type")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def load_tsp(text: str | bytes, metadata: Mapping[str, Any] | None = None) -> Instance:
    """Read exactly one symmetric coordinate TSPLIB instance without a matrix.

    Coordinate IDs must be exactly 1..DIMENSION (row ordering may differ).
    Unsupported formats, partial inputs, conflicting headers, and a supplied
    source hash/structure mismatch fail explicitly.  No generated replacement is
    available on a parse failure.
    """
    raw = text if isinstance(text, bytes) else text.encode("utf-8")
    text = raw.decode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    metadata = dict(metadata or {})
    if metadata.get("input_sha256") not in (None, digest):
        raise ValueError("TSPLIB input SHA-256 does not match its source record")
    headers: dict[str, str] = {}
    comments: list[str] = []
    points: dict[int, list[float]] = {}
    in_coords = False
    ended = False
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        if ended:
            raise ValueError(f"TSPLIB content after EOF on line {lineno}")
        if line == "EOF":
            ended = True
            continue
        if line == "NODE_COORD_SECTION":
            if in_coords:
                raise ValueError("Duplicate NODE_COORD_SECTION")
            in_coords = True
            continue
        if in_coords:
            values = line.split()
            if len(values) != 3:
                raise ValueError(f"Invalid TSPLIB coordinate on line {lineno}")
            try:
                node = int(values[0])
                xy = [float(values[1]), float(values[2])]
            except ValueError as exc:
                raise ValueError(f"Invalid TSPLIB coordinate on line {lineno}") from exc
            if node in points:
                raise ValueError(f"Duplicate TSPLIB node ID {node}")
            if not all(math.isfinite(x) for x in xy):
                raise ValueError(f"Non-finite TSPLIB coordinate on line {lineno}")
            # The runner represents objectives as float, so refuse values that
            # could overflow geometry arithmetic or lose integer tour totals.
            if any(abs(x) > 1e12 for x in xy):
                raise ValueError("TSPLIB coordinate exceeds supported numeric range")
            points[node] = xy
        else:
            if ":" in line:
                key, value = line.split(":", 1)
            else:
                fields = line.split(None, 1)
                if len(fields) != 2:
                    raise ValueError(f"Invalid TSPLIB header on line {lineno}")
                key, value = fields
            key, value = key.strip().upper(), value.strip()
            if key == "COMMENT":
                comments.append(value)
            elif key in headers:
                raise ValueError(f"Duplicate TSPLIB header {key}")
            else:
                headers[key] = value
    required = {"NAME", "TYPE", "DIMENSION", "EDGE_WEIGHT_TYPE"}
    if not required.issubset(headers) or not in_coords:
        raise ValueError("Missing TSPLIB required header or coordinate section")
    if headers["TYPE"] != "TSP":
        raise ValueError(f"Unsupported TSPLIB TYPE {headers['TYPE']!r}")
    metric = headers["EDGE_WEIGHT_TYPE"]
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"Unsupported TSPLIB EDGE_WEIGHT_TYPE {metric!r}")
    try:
        n = int(headers["DIMENSION"])
    except ValueError as exc:
        raise ValueError("Invalid TSPLIB DIMENSION") from exc
    if n < 2 or len(points) != n or set(points) != set(range(1, n + 1)):
        raise ValueError("TSPLIB node IDs must be exactly 1..DIMENSION")
    coords = [points[i] for i in range(1, n + 1)]
    xspan = max(x for x, _ in coords) - min(x for x, _ in coords)
    yspan = max(y for _, y in coords) - min(y for _, y in coords)
    if n * (math.hypot(xspan, yspan) + 1) >= 2 ** 53:
        raise ValueError("TSPLIB integer tour costs exceed exact float objective range")
    expected = metadata.get("structure", {})
    for key, actual in (("dimension", n), ("source_name", headers["NAME"]),
                        ("edge_weight_type", metric)):
        if key in expected and expected[key] != actual:
            raise ValueError(f"TSPLIB source structure mismatch: {key}")
    source = {"coords": copy.deepcopy(coords), "node_ids": list(range(1, n + 1)),
              "edge_weight_type": metric}
    provenance = {key: copy.deepcopy(metadata[key]) for key in _SOURCE_METADATA
                  if key in metadata}
    provenance["input_sha256"] = digest
    identity = str(metadata.get("instance_id", headers["NAME"])) + ":" + digest
    return Instance(
        family="tsp", template="tsp", size=n,
        seed=int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big"),
        sense=Sense.MIN,
        data={"n": n, "coords": coords, "depot": 0,
              "source_node_ids": list(range(1, n + 1)), "edge_weight_type": metric},
        gold={"constraints": ["visit every original node exactly once in a cycle"],
              "objective": "minimize TSPLIB integer tour length", "sense": "min",
              "tsplib_source": source},
        meta={"domain": "routing", "layer": "L1", "public_adapter": ADAPTER,
              "source": provenance, "source_name": headers["NAME"],
              "source_comments": comments, "source_geometry_sha256": _geometry_hash(source)},
    )


class _DistanceRow(Sequence):
    def __init__(self, parent: "LazyTSPLIBDistances", index: int):
        self.parent, self.index = parent, index

    def __len__(self):
        return len(self.parent)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.parent.edge(self.index, index)


class LazyTSPLIBDistances(Sequence):
    """Indexable complete distances with O(n) coordinate storage and no cache."""

    def __init__(self, coords: Sequence, edge_weight_type: str):
        if edge_weight_type not in SUPPORTED_METRICS:
            raise ValueError(f"Unsupported TSPLIB metric {edge_weight_type!r}")
        self.coords = tuple(tuple(xy) for xy in coords)
        self.edge_weight_type = edge_weight_type

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return _DistanceRow(self, index)

    def edge(self, i: int, j: int) -> int:
        a, b = self.coords[i], self.coords[j]
        dx, dy = a[0] - b[0], a[1] - b[1]
        squared = dx * dx + dy * dy
        radius = math.sqrt(squared)
        if self.edge_weight_type == "EUC_2D":
            return int(radius + 0.5)
        if self.edge_weight_type == "CEIL_2D":
            return math.ceil(radius)
        # Preserve TSPLIB's arithmetic order.  hypot(dx,dy)/sqrt(10) can round
        # an exact integer upward (e.g. dx=31,dy=27), changing an ATT edge.
        radius = math.sqrt(squared / 10.0)
        nearest = int(radius + 0.5)
        return nearest + 1 if nearest < radius else nearest


def evaluate(inst: Instance, assignment: Mapping[str, Any]) -> EvalResult:
    """Check a canonical zero-based tour against preserved original coordinates.

    Neither a distance matrix nor an objective supplied by a solver is trusted.
    This verifies feasibility and integer cost, not an optimality proof.
    """
    if not isinstance(assignment, Mapping):
        return EvalResult(False, None, ["TSP assignment must be a mapping"])
    source = inst.gold.get("tsplib_source")
    if not isinstance(source, dict):
        return EvalResult(False, None, ["Missing original TSPLIB geometry"])
    try:
        if _geometry_hash(source) != inst.meta.get("source_geometry_sha256"):
            return EvalResult(False, None, ["Original TSPLIB geometry hash mismatch"])
        coords, metric = source["coords"], source["edge_weight_type"]
        n = len(coords)
        if metric not in SUPPORTED_METRICS or n < 2:
            return EvalResult(False, None, ["Invalid original TSPLIB geometry"])
    except (KeyError, TypeError, ValueError):
        return EvalResult(False, None, ["Invalid original TSPLIB geometry"])
    tour = assignment.get("tour")
    if not isinstance(tour, (list, tuple)) or len(tour) != n:
        return EvalResult(False, None, ["Tour must contain every original node exactly once"])
    if any(isinstance(i, bool) or not isinstance(i, int) for i in tour):
        return EvalResult(False, None, ["Tour indices must be integers"])
    if set(tour) != set(range(n)):
        return EvalResult(False, None, ["Tour is not a permutation of the original nodes"])
    if tour[0] != 0:
        return EvalResult(False, None, ["Canonical tour must start at node index 0"])
    objective = 0
    # Intentionally independent of LazyTSPLIBDistances.edge: source geometry and
    # the TSPLIB formulas are reapplied rather than querying solver coefficients.
    for k, i in enumerate(tour):
        j = tour[(k + 1) % n]
        dx, dy = coords[i][0] - coords[j][0], coords[i][1] - coords[j][1]
        if metric == "ATT":
            real = math.sqrt((dx * dx + dy * dy) / 10.0)
            rounded = math.floor(real + 0.5)
            cost = rounded + (1 if rounded < real else 0)
        else:
            real = math.sqrt(dx * dx + dy * dy)
            cost = math.ceil(real) if metric == "CEIL_2D" else math.floor(real + 0.5)
        objective += cost
    return EvalResult(True, float(objective), [])


def applicability(inst: Instance, recipe: Any, *,
                  quadratic_max_nodes: int = QUADRATIC_MAX_NODES) -> dict[str, Any]:
    """Return support without solvers; a guarded caller can set its own ceiling.

    The default remains 500 for existing callers. An explicit larger ceiling
    admits complete native instances without changing the module's global policy.
    """
    if isinstance(quadratic_max_nodes, bool):
        raise ValueError("quadratic_max_nodes must be an integer of at least two")
    try:
        quadratic_max_nodes = operator.index(quadratic_max_nodes)
    except TypeError as exc:
        raise ValueError("quadratic_max_nodes must be an integer of at least two") from exc
    if quadratic_max_nodes < 2:
        raise ValueError("quadratic_max_nodes must be an integer of at least two")
    formulation = recipe if isinstance(recipe, str) else recipe.formulation
    limit = None
    if formulation in {"tsp_mtz", "tsp_flow", "tsp_cp", "tsp_nn2opt"}:
        limit = quadratic_max_nodes
    elif formulation in {"public_tsp_nn2opt", "public_tsp_sweep2opt"}:
        limit = PUBLIC_PROCEDURE_MAX_NODES
    n = inst.data.get("n", 0)
    reason = None
    if inst.meta.get("public_adapter") != ADAPTER or inst.template != "tsp":
        reason = "not a source-bound TSPLIB instance"
    elif limit is None:
        reason = f"no public TSPLIB adapter for formulation {formulation!r}"
    elif n > limit:
        reason = f"engineering resource ceiling: {n} nodes exceeds {limit}"
    elif n < 2:
        reason = "TSP requires at least two nodes"
    return {"applicable": reason is None, "reason": reason, "formulation": formulation,
            "nodes": n, "max_nodes": limit,
            "directed_arcs": n * (n - 1), "distance_storage": "lazy O(n)",
            "limit_basis": "engineering resource policy, not measured performance"}


def prepare_for_recipe(inst: Instance, recipe: Any, *,
                       quadratic_max_nodes: int = QUADRATIC_MAX_NODES) -> Instance:
    """Build a transient solver view after serialization and resource screening."""
    decision = applicability(inst, recipe, quadratic_max_nodes=quadratic_max_nodes)
    if not decision["applicable"]:
        raise ValueError(decision["reason"])
    source = inst.gold.get("tsplib_source", {})
    if (_geometry_hash(source) != inst.meta.get("source_geometry_sha256")
            or inst.data["coords"] != source["coords"]
            or inst.data["edge_weight_type"] != source["edge_weight_type"]
            or inst.data["source_node_ids"] != source["node_ids"]
            or inst.data["n"] != len(source["coords"]) or inst.data["depot"] != 0):
        raise ValueError("TSPLIB solver view no longer matches original source geometry")
    data = dict(inst.data)
    data["dist"] = LazyTSPLIBDistances(data["coords"], data["edge_weight_type"])
    return replace(inst, data=data)


def canonical_tour(inst: Instance, source_node_ids: Sequence[int]) -> dict[str, list[int]]:
    """Explicitly convert a source-ID tour, rotate to 0, and validate it.

    A repeated closing node is deliberately rejected: the canonical convention
    uses an implicit closing edge and should not silently repair malformed input.
    """
    original = inst.gold["tsplib_source"]["node_ids"]
    lookup = {node: index for index, node in enumerate(original)}
    if any(isinstance(x, bool) or not isinstance(x, int) for x in source_node_ids):
        raise ValueError("Source tour node IDs must be integers")
    try:
        tour = [lookup[node] for node in source_node_ids]
        start = tour.index(0)
    except (KeyError, ValueError) as exc:
        raise ValueError("Source tour contains unknown nodes or lacks node 1") from exc
    tour = tour[start:] + tour[:start]
    candidate = {"tour": tour}
    if not evaluate(inst, candidate).feasible:
        raise ValueError("Source tour is not a permutation of every original node")
    return candidate


def _sampled_two_opt(tour: list[int], distance: LazyTSPLIBDistances,
                     deadline: float, seed: int, on_incumbent=None) -> list[int]:
    if on_incumbent is not None:
        on_incumbent(tour)
    next_observation = time.perf_counter() + 1
    """Delta evaluation uses four edges; only accepted changes reverse a slice."""
    if len(tour) < 4:
        return tour
    rng = random.Random(seed)
    while time.perf_counter() < deadline:
        i, k = sorted(rng.sample(range(1, len(tour)), 2))
        a, b, c, d = tour[i - 1], tour[i], tour[k], tour[(k + 1) % len(tour)]
        delta = (distance.edge(a, c) + distance.edge(b, d)
                 - distance.edge(a, b) - distance.edge(c, d))
        if delta < 0:
            tour[i:k + 1] = reversed(tour[i:k + 1])
            if on_incumbent is not None and time.perf_counter() >= next_observation:
                on_incumbent(tour)
                next_observation = time.perf_counter() + 1
    return tour


class PublicTSPNearestNeighbor2Opt(Formulation):
    name = "public_tsp_nn2opt"
    template = "tsp"
    paradigm = "heuristic"

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0, *, on_incumbent=None):
        deadline = time.perf_counter() + max(0.0, float(time_limit))
        inst = prepare_for_recipe(inst, self.name)
        n, distance = inst.data["n"], inst.data["dist"]
        # A complete feasible fallback exists before optimization.  If the
        # deadline interrupts NN construction, append every untouched node.
        unvisited = set(range(1, n))
        tour = [0]
        while unvisited and time.perf_counter() < deadline:
            best, best_cost = None, None
            for count, node in enumerate(unvisited):
                if count % 64 == 0 and time.perf_counter() >= deadline:
                    break
                cost = distance.edge(tour[-1], node)
                if best_cost is None or (cost, node) < (best_cost, best):
                    best, best_cost = node, cost
            if best is None:
                break
            tour.append(best)
            unvisited.remove(best)
        tour.extend(node for node in range(1, n) if node in unvisited)
        return {"tour": _sampled_two_opt(tour, distance, deadline, seed, on_incumbent)}


class PublicTSPSweep2Opt(Formulation):
    name = "public_tsp_sweep2opt"
    template = "tsp"
    paradigm = "heuristic"

    def run_procedure(self, inst: Instance, time_limit: float, seed: int = 0, *, on_incumbent=None):
        deadline = time.perf_counter() + max(0.0, float(time_limit))
        inst = prepare_for_recipe(inst, self.name)
        n, coords, distance = inst.data["n"], inst.data["coords"], inst.data["dist"]
        tour = list(range(n))
        if time.perf_counter() < deadline:
            # Sorting is O(n log n), does not construct the complete graph, and
            # preserves all original nodes.  Hard enforcement remains external.
            cx = sum(p[0] for p in coords) / n
            cy = sum(p[1] for p in coords) / n
            order = sorted(range(n), key=lambda i: (math.atan2(coords[i][1] - cy,
                                                               coords[i][0] - cx), i))
            start = order.index(0)
            tour = order[start:] + order[:start]
        return {"tour": _sampled_two_opt(tour, distance, deadline, seed, on_incumbent)}


def register_formulations() -> None:
    """Explicit, idempotent registration; no change to the existing recipe pool."""
    for formulation in (PublicTSPNearestNeighbor2Opt(), PublicTSPSweep2Opt()):
        if formulation.name not in FORMULATIONS:
            formulation.register()


def recipes_for_tsp(inst: Instance, *, include_inapplicable: bool = False):
    """Existing compatible chains plus two public, source-native procedures.

    Set ``include_inapplicable`` when writing an eligibility manifest so that
    every resource exclusion can be retained with ``applicability``'s reason.
    This helper does not alter the original Mini/Quick/Full strategy list.
    """
    from ..recipes import RECIPES, Recipe, recipes_for
    register_formulations()
    additions = [Recipe(name="public_nn2opt@tsp", formulation="public_tsp_nn2opt",
                        solver="NONE", version=ADAPTER),
                 Recipe(name="public_sweep2opt@tsp", formulation="public_tsp_sweep2opt",
                        solver="NONE", version=ADAPTER)]
    for recipe in additions:
        if recipe.name not in RECIPES:
            recipe.register()
    candidates = recipes_for("tsp") + [RECIPES.get(recipe.name) for recipe in additions]
    return [recipe for recipe in candidates
            if include_inapplicable or applicability(inst, recipe)["applicable"]]
