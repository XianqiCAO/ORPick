"""Pinned Gualandi graph-coloring review and canonical-candidate decoding.

Only the supplied graph, captured IR and candidate are used. No optimizer,
source execution, global RNG, reference result or host file is available here. Colors
keep their original labels: the released checker accepts gaps and defines its
objective as the number of distinct colors, whereas the model minimizes their
maximum label. The two objective values must remain separate.
"""
from __future__ import annotations

from collections import defaultdict
import itertools
import math
import random
import re
import time


VERSION = "frontier-gualandi-preserve-labels-v1"
BOUND_WITNESS_VERSION = "frontier-gualandi-bound-witnesses-v1"
GUALANDI_SOURCE_SHA256 = "90ba3587e2946bbb5bfd107d21a168933b145321e6b53da0a0399a308b600e78"
GUALANDI_CHECKER_SHA256 = "8237b7cc1cab866465f2dbb7350842bc267b4121120daa9fd8868e3287e9efd2"
DEFAULT_LIMITS = {"max_vertices": 10_000, "max_edges": 1_000_000,
                  "max_variables": 1_000_000, "max_rows": 2_000_000,
                  "max_terms": 20_000_000, "max_clique_pairs": 5_000_000}


class ColoringDecodeError(ValueError):
    """A supplied graph/model/candidate violates the reviewed contract."""


class ColoringDecodePending(ColoringDecodeError):
    """A missing certificate or explicit resource boundary is not a rejection."""
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ColoringDecodeError("finite real number required")
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise ColoringDecodeError("finite real number required") from None
    if not math.isfinite(result) or isinstance(value, int) and int(result) != value:
        raise ColoringDecodeError("finite exactly representable real number required")
    return result


def _integer(value):
    result = _number(value)
    if not result.is_integer():
        raise ColoringDecodeError("exact integer required")
    return int(result)


def _limits(limits):
    result = dict(DEFAULT_LIMITS)
    if limits is not None:
        if not isinstance(limits, dict) or set(limits) - set(result):
            raise ColoringDecodeError("unknown coloring review limit")
        result.update(limits)
    if any(type(value) is not int or value < 0 for value in result.values()):
        raise ColoringDecodeError("review limits must be nonnegative integers")
    return result


def _cap(count, limit, budgets):
    if count > budgets[limit]:
        raise ColoringDecodePending("coloring review resource limit: " + limit)


def _graph(instance, budgets):
    if not isinstance(instance, dict) or not isinstance(instance.get("graph"), dict):
        raise ColoringDecodeError("original graph instance required")
    graph = instance["graph"]
    n = graph.get("num_vertices")
    if type(n) is not int or n < 1:
        raise ColoringDecodeError("nonempty declared vertex domain required")
    _cap(n, "max_vertices", budgets)
    raw = graph.get("edges")
    if not isinstance(raw, list):
        raise ColoringDecodeError("explicit original graph edges required")
    _cap(len(raw), "max_edges", budgets)
    edges, orientations = set(), []
    for edge in raw:
        if (not isinstance(edge, (list, tuple)) or len(edge) != 2
                or any(type(v) is not int or not 0 <= v < n for v in edge) or edge[0] == edge[1]):
            raise ColoringDecodeError("valid simple graph endpoints required")
        pair = tuple(sorted(edge))
        if pair in edges:
            raise ColoringDecodeError("duplicate undirected graph edge")
        edges.add(pair)
        orientations.append(tuple(edge))
    if "num_edges" in graph and (type(graph["num_edges"]) is not int or graph["num_edges"] != len(edges)):
        raise ColoringDecodeError("declared graph edge count differs from original edges")
    return n, edges, orientations


def gualandi_seed0_permission(source_sha256, *, seed=0):
    """Permission scope only; this does not generate or certify an instance."""
    if source_sha256 != GUALANDI_SOURCE_SHA256 or type(seed) is not int or seed != 0:
        raise ColoringDecodeError("no reviewed Gualandi source/seed permission")
    return {"task_id": "gualandi2012", "source_sha256": source_sha256, "seed": 0,
            "seed_scope": "isolated source-AST preprocessing RNG only",
            "native_instance_data_changed": False, "may_seed_global_rng": False,
            "scope": "valid-bound representation preserves chromatic optimum; source feasible set may differ",
            "requires_bound_certificates": True, "equivalence_validated": False,
            "solver_called": False, "ready_for_comparison": False}


def derive_gualandi_bound_witnesses(instance, *, seed=0, max_operations=5_000_000,
                                   limits=None, clock=time.monotonic):
    """Translate only pinned-source clique/greedy preprocessing into evidence.

    Uses a private Random(0), never changes the input graph or the global RNG.
    The source's top-50 clique search and initial plus 20 shuffled greedy passes
    are retained. The evidence need not reproduce capture RNG bytes: the caller
    independently checks its actual clique/coloring against the captured L/U.
    Logical vertex/edge/pair/color visits are bounded and counted; sorting and
    shuffle input lengths are charged, not elapsed CPU instructions. All work,
    including graph validation and final certificate checks, is timed as
    preparation. Missing strength or exhausted resources is typed pending.
    """
    started, operations = clock(), 0
    try:
        if type(seed) is not int or seed != 0:
            raise ColoringDecodeError("bound witness preprocessing pins private seed 0")
        if type(max_operations) is not int or max_operations < 0:
            raise ColoringDecodeError("max_operations must be a nonnegative integer")
        def charge(count=1):
            nonlocal operations
            operations += count
            if operations > max_operations:
                raise ColoringDecodePending("bound witness max_operations exhausted")

        budgets = _limits(limits)
        graph = instance.get("graph") if isinstance(instance, dict) else None
        if (not isinstance(graph, dict) or type(graph.get("num_vertices")) is not int
                or not isinstance(graph.get("edges"), list)):
            raise ColoringDecodeError("original explicit graph required for bound witnesses")
        # Charge input validation before traversing the finite graph.
        charge(max(0, graph["num_vertices"]) + len(graph["edges"]) + 1)
        n, edges, orientations = _graph(instance, budgets)
        adjacency = [set() for _ in range(n)]
        for u, v in orientations:
            charge(2)
            adjacency[u].add(v)
            adjacency[v].add(u)
        rng = random.Random(seed)
        charge(n)
        starts = sorted(range(n), key=lambda vertex: len(adjacency[vertex]), reverse=True)
        best_clique = []
        for start in starts[:min(n, 50)]:
            charge()
            clique = [start]
            candidates = list(adjacency[start])
            charge(len(candidates))
            rng.shuffle(candidates)
            for vertex in candidates:
                charge()
                adjacent_to_all = True
                for member in clique:
                    charge()
                    if vertex not in adjacency[member]:
                        adjacent_to_all = False
                        break
                if adjacent_to_all:
                    clique.append(vertex)
            if len(clique) > len(best_clique):
                best_clique = clique
        charge(len(best_clique))
        best_clique = sorted(best_clique)

        def greedy(order):
            coloring = {}
            maximum = 0
            for vertex in order:
                charge()
                used = set()
                for neighbor in adjacency[vertex]:
                    charge()
                    if neighbor in coloring:
                        used.add(coloring[neighbor])
                color = 1
                while color in used:
                    charge()
                    color += 1
                coloring[vertex] = color
                maximum = max(maximum, color)
            return coloring, maximum

        best_coloring, upper = greedy(range(n))
        for _ in range(20):
            charge(n)
            order = list(range(n))
            rng.shuffle(order)
            coloring, count = greedy(order)
            if count < upper:
                best_coloring, upper = coloring, count
        # Verify actual evidence, independently of trusting the construction.
        charge(len(best_clique) * (len(best_clique) - 1) // 2)
        if any(tuple(sorted(pair)) not in edges for pair in itertools.combinations(best_clique, 2)):
            raise ColoringDecodeError("constructed lower-bound evidence is not a true clique")
        charge(n + len(edges))
        if (set(best_coloring) != set(range(n)) or set(best_coloring.values()) != set(range(1, upper + 1))
                or any(best_coloring[u] == best_coloring[v] for u, v in edges)):
            raise ColoringDecodeError("constructed upper-bound evidence is not a complete proper coloring")
        return {"schema": BOUND_WITNESS_VERSION, "source_sha256": GUALANDI_SOURCE_SHA256,
                "preprocessing_seed": 0, "lower_bound_clique": best_clique,
                "upper_bound_coloring": {str(vertex): best_coloring[vertex] for vertex in range(n)},
                "clique_size": len(best_clique), "color_count": upper,
                "max_color_label": max(best_coloring.values()),
                "operations": operations, "max_operations": max_operations,
                "elapsed_s": max(0.0, clock() - started), "cost_scope": "private bound-certificate preparation",
                "greedy_passes": 21, "native_graph_changed": False,
                "global_rng_changed": False, "reference_result_used": False,
                "source_preprocessing_byte_identity_claimed": False,
                "captured_bounds_certified": False, "solver_called": False,
                "ready_for_comparison": False}
    except ColoringDecodeError as error:
        error.elapsed_s = max(0.0, clock() - started)
        error.operations = operations
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError) as error:
        failure = ColoringDecodeError("malformed bound witness input: " + str(error))
        failure.elapsed_s = max(0.0, clock() - started)
        failure.operations = operations
        raise failure from error


def _row_matches(row, coefficients, constant, sense):
    expression = row["expression"]
    return (row["sense"] == sense and row["rhs"] == 0 and row.get("lazy", 0) == 0
            and expression == {"constant": float(constant), "linear": coefficients, "quadratic": []})


def bind_gualandi_ir(instance, ir, *, limits=None):
    """Check every model component against the released bounded coloring model.

    A binding certifies model structure, not validity of the randomized L/U
    certificates. It locates x0 by max.result and x by ordered max.operands, so
    the two source variables named x_0 can never overwrite one another.
    """
    try:
        return _bind_gualandi_ir(instance, ir, limits)
    except ColoringDecodeError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError) as error:
        raise ColoringDecodeError("malformed coloring model: " + str(error)) from error


def _bind_gualandi_ir(instance, ir, limits):
    from .scip_backend import SCIPImportError, validate_ir
    budgets = _limits(limits)
    n, edges, orientations = _graph(instance, budgets)
    if not isinstance(ir, dict):
        raise ColoringDecodeError("complete coloring IR required")
    for key, cap in (("variables", "max_variables"), ("constraints", "max_rows")):
        if not isinstance(ir.get(key), list):
            raise ColoringDecodeError("explicit complete coloring IR lists required")
        _cap(len(ir[key]), cap, budgets)
    if ir.get("construction_complete") is not True:
        raise ColoringDecodePending("complete static coloring capture required")
    if set(ir.get("required_capabilities", [])) - {"linear", "general_max"}:
        raise ColoringDecodePending("unreviewed coloring model capability")
    terms = sum(len(row.get("expression", {}).get("linear", {})) for row in ir["constraints"] if isinstance(row, dict))
    _cap(terms, "max_terms", budgets)
    try:
        normalized = validate_ir(ir)
    except SCIPImportError as error:
        raise ColoringDecodeError("invalid complete coloring IR: " + str(error)) from error
    general = normalized["general_constraints"]
    if len(general) != 1 or general[0]["kind"] != "max" or general[0]["constant"] is not None:
        raise ColoringDecodePending("exactly the released max equality is required")
    maximum, variables = general[0], normalized["variables"]
    colors, result = maximum["operands"], maximum["result"]
    if len(colors) != n or len(set(colors)) != n or result in colors:
        raise ColoringDecodeError("max must bind every distinct vertex variable and separate x0")
    r = variables[result]
    lower, upper = _integer(r["lb"]), _integer(r["ub"])
    if r["type"] != "integer" or r["source_name"] != "x_0" or not 1 <= lower <= upper <= n:
        raise ColoringDecodeError("released x0 domain or identity changed")
    for vertex, name in enumerate(colors):
        variable = variables[name]
        if (variable["type"] != "integer" or variable["source_name"] != f"x_{vertex}"
                or variable["lb"] != 1 or variable["ub"] != upper):
            raise ColoringDecodeError("released vertex variable domain or identity changed")
    _cap(n * upper + n + 1, "max_variables", budgets)
    z, vertex_names = {}, set(colors) | {result}
    for name, variable in variables.items():
        if name in vertex_names: continue
        match = re.fullmatch(r"z_(\d+)_(\d+)", variable["source_name"])
        if match is None:
            raise ColoringDecodePending("unreviewed coloring variable family")
        index = tuple(map(int, match.groups()))
        if (not 0 <= index[0] < n or not 1 <= index[1] <= upper or index in z
                or variable["source_name"] != f"z_{index[0]}_{index[1]}"
                or variable["type"] != "binary" or variable["lb"] != 0 or variable["ub"] != 1):
            raise ColoringDecodeError("released complete binary assignment domain changed")
        z[index] = name
    if len(z) != n * upper:
        raise ColoringDecodeError("incomplete original z assignment family")
    if normalized["objective"] != {"sense": "min", "expression": {"constant": 0.0, "linear": {result: 1.0}, "quadratic": []}}:
        raise ColoringDecodeError("released max-label minimization objective changed")
    rows = {}
    for original, row in zip(ir["constraints"], normalized["constraints"]):
        label = original.get("source_name")
        if not isinstance(label, str) or label in rows:
            raise ColoringDecodeError("unique source row labels required")
        rows[label] = row
    def consume(label, coefficients, constant, sense):
        row = rows.pop(label, None)
        if row is None or not _row_matches(row, coefficients, constant, sense):
            raise ColoringDecodeError("released coloring row missing or changed: " + label)
    for i in range(n):
        consume(f"assign_{i}", {z[i, k]: 1.0 for k in range(1, upper + 1)}, -1, "==")
        consume(f"link_{i}", {colors[i]: 1.0, **{z[i, k]: -float(k) for k in range(1, upper + 1)}}, 0, "==")
    for u, v in orientations:
        for k in range(1, upper + 1):
            consume(f"edge_{u}_{v}_k{k}", {z[u, k]: 1.0, z[v, k]: 1.0}, -1, "<=")
    reverse_z = {name: index for index, name in z.items()}
    cliques, pairs_checked = {}, 0
    for label, row in rows.items():
        match = re.fullmatch(r"clique_(\d+)_k(\d+)", label)
        if match is None:
            raise ColoringDecodePending("additional unreviewed coloring row: " + label)
        ci, k = map(int, match.groups())
        if label != f"clique_{ci}_k{k}" or not 1 <= k <= upper:
            raise ColoringDecodeError("ambiguous source clique/color indices")
        coefficients = row["expression"]["linear"]
        if not _row_matches(row, coefficients, -1, "<=") or any(value != 1 for value in coefficients.values()):
            raise ColoringDecodeError("released unit clique row changed")
        indices = [reverse_z.get(name) for name in coefficients]
        if any(index is None or index[1] != k for index in indices):
            raise ColoringDecodeError("clique row must use a single original color")
        members = frozenset(index[0] for index in indices)
        if len(members) < 3:
            raise ColoringDecodeError("released redundant cliques must contain at least three vertices")
        family = cliques.setdefault(ci, {})
        family[k] = members
    if set(cliques) != set(range(len(cliques))):
        raise ColoringDecodeError("incomplete clique family numbering")
    for family in cliques.values():
        if set(family) != set(range(1, upper + 1)) or len(set(family.values())) != 1:
            raise ColoringDecodeError("same clique must be imposed for every original color")
        members = next(iter(family.values()))
        pairs_checked += len(members) * (len(members) - 1) // 2
        _cap(pairs_checked, "max_clique_pairs", budgets)
        if any(tuple(sorted(pair)) not in edges for pair in itertools.combinations(members, 2)):
            raise ColoringDecodeError("posted redundant clique contains a nonedge")
    return {"n": n, "edges": edges, "variables": variables, "rows": normalized["constraints"],
            "max_record": maximum, "x": list(colors), "x0": result, "z": z,
            "lower_bound": lower, "upper_bound": upper, "clique_count": len(cliques),
            "structure_validated": True, "bound_validated": False}


def _coloring(values, n):
    if not isinstance(values, dict):
        raise ColoringDecodeError("complete vertex coloring mapping required")
    result = {}
    for key, value in values.items():
        if isinstance(key, bool) or not isinstance(key, (str, int)):
            raise ColoringDecodeError("canonical vertex indices required")
        try: index = int(key)
        except ValueError: raise ColoringDecodeError("canonical vertex indices required") from None
        if str(index) != str(key) or not 0 <= index < n or index in result:
            raise ColoringDecodeError("unknown or duplicate vertex in coloring")
        result[index] = _integer(value)
    if set(result) != set(range(n)):
        raise ColoringDecodeError("coloring must cover exactly the original vertices")
    return result


def review_gualandi_capture(instance, captured, *, lower_bound_clique=None, upper_bound_coloring=None, limits=None):
    """Return a bound-certified optimal-value review, or typed pending.

    Certificates must come from private source preprocessing, never a reference
    solution or routing input. A native instance's known clique may certify L.
    Missing upper/lower certificates keep this review pending. This function
    neither regenerates the graph nor guesses that a published bound is valid.
    """
    try:
        return _review_gualandi_capture(instance, captured, lower_bound_clique, upper_bound_coloring, limits)
    except ColoringDecodeError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError) as error:
        raise ColoringDecodeError("malformed coloring bound certificate: " + str(error)) from error


def _review_gualandi_capture(instance, captured, lower_bound_clique, upper_bound_coloring, limits):
    if (not getattr(captured, "complete", False)
            or captured.provenance.get("source_code_sha256") != GUALANDI_SOURCE_SHA256
            or captured.provenance.get("preprocessing_seed_chosen") != 0):
        raise ColoringDecodePending("complete pinned Gualandi seed0 capture required")
    binding = bind_gualandi_ir(instance, captured.model_ir, limits=limits)
    n, edges, lower, upper = binding["n"], binding["edges"], binding["lower_bound"], binding["upper_bound"]
    if lower_bound_clique is None:
        lower_bound_clique = instance.get("properties", {}).get("max_clique_vertices")
    if lower_bound_clique is None:
        raise ColoringDecodePending("valid lower-bound clique certificate required")
    if (not isinstance(lower_bound_clique, list) or len(set(lower_bound_clique)) != len(lower_bound_clique)
            or any(type(v) is not int or not 0 <= v < n for v in lower_bound_clique)):
        raise ColoringDecodeError("valid explicit lower-bound clique certificate required")
    _cap(len(lower_bound_clique) * (len(lower_bound_clique) - 1) // 2, "max_clique_pairs", _limits(limits))
    if any(tuple(sorted(pair)) not in edges for pair in itertools.combinations(lower_bound_clique, 2)):
        raise ColoringDecodeError("lower-bound certificate is not a graph clique")
    if len(lower_bound_clique) < lower:
        raise ColoringDecodePending("lower-bound clique certificate is too small for captured L")
    if upper_bound_coloring is None:
        raise ColoringDecodePending("proper upper-bound coloring certificate required")
    coloring = _coloring(upper_bound_coloring, n)
    if any(coloring[u] == coloring[v] for u, v in edges):
        raise ColoringDecodeError("upper-bound certificate is not a proper coloring")
    if len(set(coloring.values())) > upper:
        raise ColoringDecodePending("upper-bound coloring certificate is too weak for captured U")
    return {"required": True, "status": "passed", "validated": True, "task_id": "gualandi2012",
            "structure_validated": True, "bound_validated": True, "lower_bound": lower, "upper_bound": upper,
            "chromatic_optimum_preserved": True, "full_source_feasible_set_identical": False,
            "source_objective_equals_model_objective_for_every_candidate": False,
            "source_verified": False, "numerical_ready": False, "ready_for_comparison": False}


def _check_assignment(binding, assignments, tolerance):
    if assignments is None:
        raise ColoringDecodePending("complete native incumbent required; fallback is a separate algorithm")
    if not isinstance(assignments, dict) or set(assignments) != set(binding["variables"]):
        raise ColoringDecodeError("exact complete original canonical assignment required")
    values = {name: _number(value) for name, value in assignments.items()}
    integers = {}
    for name, variable in binding["variables"].items():
        value = values[name]
        if abs(value - round(value)) > tolerance:
            raise ColoringDecodeError("nonintegral original variable: " + name)
        if value < variable["lb"] - tolerance or value > variable["ub"] + tolerance:
            raise ColoringDecodeError("original variable domain violated: " + name)
        integers[name] = int(round(value))
    for row in binding["rows"]:
        expression = row["expression"]
        lhs = math.fsum([expression["constant"]] + [coefficient * values[name] for name, coefficient in expression["linear"].items()])
        rhs, sense = row["rhs"], row["sense"]
        if (sense == "==" and abs(lhs - rhs) > tolerance or sense == "<=" and lhs > rhs + tolerance
                or sense == ">=" and lhs < rhs - tolerance):
            raise ColoringDecodeError("original IR row violated: " + row["name"])
    if abs(values[binding["x0"]] - max(values[name] for name in binding["x"])) > tolerance:
        raise ColoringDecodeError("original exact max equality violated")
    # Rounding may not conceal a different exact one-hot/link/max assignment.
    for i, name in enumerate(binding["x"]):
        color = integers[name]
        if not 1 <= color <= binding["upper_bound"]:
            raise ColoringDecodeError("rounded source color outside captured domain")
        if any(integers[binding["z"][i, k]] != int(color == k) for k in range(1, binding["upper_bound"] + 1)):
            raise ColoringDecodeError("rounded x/z assignment inconsistent")
    if integers[binding["x0"]] != max(integers[name] for name in binding["x"]):
        raise ColoringDecodeError("rounded x0 max-label inconsistent")
    return values, integers


def decode_gualandi_candidate(instance, ir, assignments, *, reported_model_objective=None,
                             tolerance=1e-5, limits=None, clock=time.monotonic):
    """Decode a native candidate without changing its label or model vector.

    Includes complete IR/domain/row/max checks and business-output construction
    in the measured decode cost. No fallback or coloring repair is attempted.
    The caller still runs the pinned source checker and accounts this elapsed
    time in the chain budget. Any failure retains its elapsed_s on the exception.
    """
    started = clock()
    try:
        tolerance = _number(tolerance)
        if not 0 <= tolerance < 0.5:
            raise ColoringDecodeError("explicit tolerance in [0,0.5) required")
        binding = bind_gualandi_ir(instance, ir, limits=limits)
        values, integers = _check_assignment(binding, assignments, tolerance)
        model_objective = values[binding["x0"]]
        if reported_model_objective is not None and abs(_number(reported_model_objective) - model_objective) > tolerance:
            raise ColoringDecodeError("reported model objective disagrees with original x0")
        colors = {i: integers[name] for i, name in enumerate(binding["x"])}
        if any(colors[u] == colors[v] for u, v in binding["edges"]):
            raise ColoringDecodeError("source graph has a monochromatic edge")
        classes = defaultdict(list)
        for vertex, color in colors.items(): classes[color].append(vertex)
        source_objective = len(classes)
        solution = {"objective_value": source_objective,
                    "coloring": {str(vertex): color for vertex, color in colors.items()},
                    "color_classes": {str(color): members for color, members in sorted(classes.items())},
                    "num_vertices": binding["n"], "num_edges": len(binding["edges"]),
                    "chromatic_number_lower_bound": binding["lower_bound"],
                    "heuristic_upper_bound": binding["upper_bound"], "valid": True}
        return {"schema": "frontier-gualandi-candidate-decode-v1", "version": VERSION,
                "complete": True, "source_solution": solution, "raw_assignments": dict(assignments),
                "original_ir_assignment_checked": True, "assignment_repair_applied": False,
                "labels_preserved": True, "complete_source_name_map_available": False,
                "source_name_map_reason": "x[0] and x0 both carry source label x_0; canonical vector is retained",
                "raw_model_objective": model_objective, "reported_model_objective": reported_model_objective,
                "integer_model_objective": integers[binding["x0"]], "source_objective": source_objective,
                "source_objective_matches_model_objective": source_objective == model_objective,
                "elapsed_s": max(0.0, clock() - started),
                "timing_scope": "complete model binding + raw IR and integrality checks + source output construction",
                "source_checker_verified": False, "optimal_value_equivalence_certified": False,
                "solver_called": False, "fallback_used": False, "ready_for_comparison": False}
    except ColoringDecodeError as error:
        error.elapsed_s = max(0.0, clock() - started)
        raise
