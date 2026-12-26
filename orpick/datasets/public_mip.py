"""Pinned, source-backed linear MPS inputs and solver-independent checks.

The source is read line by line (including gzip), never converted to a giant
string. Instances contain a JSON-safe path/hash descriptor; each use rechecks
the *uncompressed* source digest. ``parse_mps`` can retain compact CSC arrays
for model construction or discard coefficients for inventory/verification.

Supported: fixed/free linear MPS, integer markers, objective sense/name/offset,
RANGES, and LO/UP/FX/FR/MI/PL/BV/LI/UI bounds. Multiple RHS/range/bound vectors,
quadratic, SOS, indicator and semicontinuous extensions are rejected explicitly.
The integer-marker default [0,1] applies only when no bound record is present.
Semantics follow the MPS references from IBM CPLEX and Gurobi, including the
negative RHS objective offset; no solver's model or solution checker is used
to verify a candidate assignment.
"""
from __future__ import annotations

from array import array
from contextlib import contextmanager
from dataclasses import dataclass, field
import gzip
import hashlib
import io
import math
from pathlib import Path
from typing import Callable, Mapping, TextIO

from ..core.types import Instance, Sense
from ..families.base import EvalResult, FAMILIES, ProblemFamily
from ..formulations.base import BuiltMIP, FORMULATIONS, Formulation, new_mip_solver
from ..recipes.recipe import RECIPES, Recipe

READER_VERSION = "mps-linear-v1"
FEASIBILITY_ABS_TOL = 1e-6
FEASIBILITY_REL_TOL = 1e-9
INTEGRALITY_TOL = 1e-6
# Construction has additional solver memory costs. Larger inputs remain readable
# and independently checkable; a future frozen run may explicitly raise this cap.
DEFAULT_MAX_BUILD_NONZEROS = 20_000_000
DEFAULT_MAX_BUILD_VARIABLES = 1_000_000
DEFAULT_MAX_BUILD_CONSTRAINTS = 1_000_000


class MPSError(ValueError):
    """Invalid or unsupported source semantics; no relaxed substitute is built."""


@dataclass
class MPSModel:
    name: str = ""
    sense: Sense = Sense.MIN
    objective_name: str = ""
    objective_offset: float = 0.0
    row_names: list[str] = field(default_factory=list)
    row_types: list[str] = field(default_factory=list)
    row_lower: array = field(default_factory=lambda: array("d"))
    row_upper: array = field(default_factory=lambda: array("d"))
    variable_names: list[str] = field(default_factory=list)
    lower: array = field(default_factory=lambda: array("d"))
    upper: array = field(default_factory=lambda: array("d"))
    integer: bytearray = field(default_factory=bytearray)
    objective: array = field(default_factory=lambda: array("d"))
    column_starts: array = field(default_factory=lambda: array("Q"))
    row_indices: array = field(default_factory=lambda: array("I"))
    coefficients: array = field(default_factory=lambda: array("d"))
    nonzeros: int = 0
    source_sha256: str = ""
    source_bytes: int = 0

    def summary(self) -> dict:
        return {"name": self.name, "n_variables": len(self.variable_names),
                "n_integer": sum(self.integer),
                "n_constraints": sum(t != "N" for t in self.row_types),
                "n_free_rows": sum(t == "N" for t in self.row_types),
                "n_nonzeros": self.nonzeros, "sense": self.sense.value,
                "objective_name": self.objective_name,
                "objective_offset": self.objective_offset,
                "source_bytes": self.source_bytes}


@contextmanager
def _lines(source):
    if isinstance(source, (str, Path)):
        path = Path(source)
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        with opener(path, "rb") as stream:
            yield stream
    else:
        yield source


def _number(text: str) -> float:
    try:
        value = float(text.replace("D", "E").replace("d", "e"))
    except (ValueError, TypeError) as exc:
        raise MPSError(f"invalid MPS number {text!r}") from exc
    if not math.isfinite(value):
        raise MPSError(f"non-finite MPS number {text!r}")
    return value


def _pairs(line: str, section: str):
    """Return vector/column name and one/two row-value pairs.

    Fixed fields additionally support a blank column/vector name. Free format
    accepts a missing vector name only for RHS/RANGES. A fixed name can contain
    embedded spaces; field boundaries, not whitespace, define its identity.
    """
    fixed = ("\t" not in line and len(line) >= 25 and line[:4].isspace()
             and not line[12:14].strip() and not line[22:24].strip()
             and not line[36:39].strip() and not line[47:49].strip()
             and not line[61:].strip())
    if fixed:
        name = line[4:12].strip()
        fields = [line[14:22].strip(), line[24:36].strip()]
        if line[39:61].strip():
            fields.extend([line[39:47].strip(), line[49:61].strip()])
        if all(fields):
            return name, list(zip(fields[::2], fields[1::2]))
    fields = line.split()
    if len(fields) in (3, 5):
        return fields[0], list(zip(fields[1::2], fields[2::2]))
    if section in ("RHS", "RANGES") and len(fields) in (2, 4):
        return "", list(zip(fields[::2], fields[1::2]))
    raise MPSError(f"malformed {section} record")


def _bounds(line: str):
    fixed = ("\t" not in line and len(line) >= 15 and not line[3:4].strip()
             and not line[12:14].strip() and not line[22:24].strip()
             and not line[36:].strip())
    if fixed:
        code, vector, variable = line[1:3].strip(), line[4:12].strip(), line[14:22].strip()
        if code and variable:
            return code, vector, variable, line[24:36].strip()
    fields = line.split()
    if len(fields) not in (3, 4):
        raise MPSError("malformed BOUNDS record")
    return fields[0], fields[1], fields[2], fields[3] if len(fields) == 4 else ""


def parse_mps(source: str | Path | TextIO, *, keep_coefficients: bool = True,
              max_nonzeros: int | None = None,
              on_coefficient: Callable[[str, str, float], None] | None = None) -> MPSModel:
    """Parse linear MPS, failing closed on unsupported/ambiguous semantics.

    ``keep_coefficients=False`` still parses every number and validates every
    reference; only matrix storage is omitted. A callback can stream activities.
    The hash is of exact uncompressed bytes (UTF-8 bytes for text streams).
    """
    model = MPSModel()
    row_lookup, variable_lookup = {}, {}
    rhs, ranges = {}, {}
    vectors = {}
    bounded = set()
    lower_explicit = set()
    bound_types = {}
    section = None
    seen = set()
    active_integer = False
    sense_seen = False
    objective_requested = None
    last_column = None
    column_rows = set()
    digest = hashlib.sha256()
    ended = False
    order = {"NAME": 0, "OBJSENSE": 1, "OBJNAME": 1, "ROWS": 2,
             "COLUMNS": 3, "RHS": 4, "RANGES": 5, "BOUNDS": 6, "ENDATA": 7}

    def vector(name, kind):
        # A blank fixed-field vector name continues the current vector. It is
        # the unnamed default only when the section has no preceding vector.
        name = name or vectors.get(kind, "")
        if kind in vectors and vectors[kind] != name:
            raise MPSError(f"multiple {kind} vectors are unsupported")
        vectors[kind] = name

    with _lines(source) as stream:
        for lineno, raw in enumerate(stream, 1):
            if isinstance(raw, str):
                encoded = raw.encode("utf-8")
                line = raw.rstrip("\r\n")
            else:
                encoded = raw
                try:
                    line = raw.decode("utf-8").rstrip("\r\n")
                except UnicodeDecodeError as exc:
                    raise MPSError(f"line {lineno}: MPS must be UTF-8/ASCII") from exc
            digest.update(encoded)
            model.source_bytes += len(encoded)
            if not line.strip() or line.startswith("*"):
                continue
            # '$' in free/fixed MPS begins an inline comment only after whitespace.
            comment = line.find("$")
            if comment > 0 and line[comment - 1].isspace():
                line = line[:comment].rstrip()
            if not line:
                continue
            try:
                if ended:
                    raise MPSError("non-comment data after ENDATA")
                if not line[0].isspace():
                    fields = line.split()
                    header = fields[0]
                    if ((section == "OBJSENSE" and not sense_seen) or
                            (section == "OBJNAME" and objective_requested is None)):
                        raise MPSError(f"missing value in {section}")
                    if header not in order:
                        raise MPSError(f"unsupported MPS section {header!r}")
                    if header in seen or (section and order[header] < order[section]):
                        raise MPSError(f"duplicate or out-of-order section {header}")
                    if active_integer and header != "COLUMNS":
                        raise MPSError("unclosed INTORG marker")
                    seen.add(header)
                    section = header
                    if header == "NAME":
                        model.name = fields[1] if len(fields) > 1 else ""
                    elif header in ("OBJSENSE", "OBJNAME") and len(fields) > 1:
                        if len(fields) != 2:
                            raise MPSError(f"malformed {header}")
                        if header == "OBJSENSE":
                            if fields[1].upper() not in ("MIN", "MAX", "MINIMIZE", "MAXIMIZE"):
                                raise MPSError("invalid objective sense")
                            model.sense = Sense.MIN if fields[1].upper().startswith("MIN") else Sense.MAX
                            sense_seen = True
                        else:
                            objective_requested = fields[1]
                    elif header == "COLUMNS":
                        objectives = [n for n, t in zip(model.row_names, model.row_types) if t == "N"]
                        if not objectives:
                            raise MPSError("missing objective N row")
                        model.objective_name = objective_requested or objectives[0]
                        if model.objective_name not in objectives:
                            raise MPSError("OBJNAME does not name an N row")
                    elif header == "ENDATA":
                        ended = True
                    continue
                if section == "OBJSENSE":
                    value = line.strip().upper()
                    if sense_seen or value not in ("MIN", "MAX", "MINIMIZE", "MAXIMIZE"):
                        raise MPSError("invalid objective sense")
                    model.sense = Sense.MIN if value.startswith("MIN") else Sense.MAX
                    sense_seen = True
                elif section == "OBJNAME":
                    if objective_requested is not None:
                        raise MPSError("multiple objective names")
                    objective_requested = line.strip()
                elif section == "ROWS":
                    fields = line.split()
                    if "\t" not in line and len(line) >= 5 and line[3].isspace() and not line[12:].strip():
                        kind, name = line[1:3].strip(), line[4:12].strip()
                        if kind not in ("N", "L", "G", "E"):
                            kind, name = fields if len(fields) == 2 else (None, None)
                    else:
                        kind, name = fields if len(fields) == 2 else (None, None)
                    if kind not in ("N", "L", "G", "E") or not name or name in row_lookup:
                        raise MPSError("invalid or duplicate ROWS entry")
                    row_lookup[name] = len(model.row_names)
                    model.row_names.append(name)
                    model.row_types.append(kind)
                elif section == "COLUMNS":
                    fields = line.split()
                    if "'MARKER'" in fields:
                        if len(fields) != 3 or fields[1] != "'MARKER'":
                            raise MPSError("malformed integer marker")
                        marker = fields[2]
                        if marker == "'INTORG'" and not active_integer:
                            active_integer = True
                        elif marker == "'INTEND'" and active_integer:
                            active_integer = False
                        else:
                            raise MPSError("unknown or unbalanced integer marker")
                        continue
                    name, entries = _pairs(line, section)
                    name = name or last_column
                    if not name:
                        raise MPSError("column continuation has no preceding column")
                    if name != last_column:
                        if name in variable_lookup:
                            raise MPSError("non-contiguous repeated column")
                        index = len(model.variable_names)
                        variable_lookup[name] = index
                        model.variable_names.append(name)
                        model.lower.append(0.0)
                        model.upper.append(math.inf)
                        model.integer.append(int(active_integer))
                        model.objective.append(0.0)
                        if keep_coefficients:
                            model.column_starts.append(len(model.coefficients))
                        last_column = name
                        column_rows = set()
                    elif bool(model.integer[variable_lookup[name]]) != active_integer:
                        raise MPSError("integer marker splits a column")
                    index = variable_lookup[name]
                    for row, numeric in entries:
                        if row not in row_lookup:
                            raise MPSError(f"unknown row {row!r}")
                        if row in column_rows:
                            raise MPSError(f"duplicate coefficient for {name!r}, {row!r}")
                        column_rows.add(row)
                        value = _number(numeric)
                        if row == model.objective_name:
                            model.objective[index] = value
                        if value:
                            model.nonzeros += 1
                            if max_nonzeros is not None and model.nonzeros > max_nonzeros:
                                raise MPSError(f"matrix exceeds explicit nonzero construction limit {max_nonzeros}")
                            if keep_coefficients:
                                model.row_indices.append(row_lookup[row])
                                model.coefficients.append(value)
                            if on_coefficient is not None:
                                on_coefficient(name, row, value)
                elif section in ("RHS", "RANGES"):
                    name, entries = _pairs(line, section)
                    vector(name, section)
                    target = rhs if section == "RHS" else ranges
                    for row, numeric in entries:
                        if row not in row_lookup or row in target:
                            raise MPSError(f"unknown/duplicate {section} row {row!r}")
                        if section == "RANGES" and model.row_types[row_lookup[row]] == "N":
                            raise MPSError("RANGES on a free/objective row")
                        target[row] = _number(numeric)
                elif section == "BOUNDS":
                    code, name, variable, numeric = _bounds(line)
                    vector(name, section)
                    if variable not in variable_lookup:
                        raise MPSError(f"bound on unknown variable {variable!r}")
                    if code not in ("LO", "UP", "FX", "FR", "MI", "PL", "BV", "LI", "UI"):
                        raise MPSError(f"unsupported bound type {code!r}")
                    required = code in ("LO", "UP", "FX", "LI", "UI")
                    if required and not numeric:
                        raise MPSError(f"{code} requires a value")
                    value = _number(numeric) if numeric else None
                    # The value field is unused by FR/MI/PL/BV. Some MIPLIB
                    # writers emit an explicit 0 (FR) or 1 (BV) placeholder.
                    if code in ("LI", "UI") and value != round(value):
                        raise MPSError("integer bound is not integral")
                    index = variable_lookup[variable]
                    touched = ({"lo"} if code in ("LO", "LI", "MI") else
                               {"up"} if code in ("UP", "UI", "PL") else {"lo", "up"})
                    prior = bound_types.setdefault(index, set())
                    if prior & touched:
                        raise MPSError(f"multiple bounds on the same side for {variable!r}")
                    prior.update(touched)
                    bounded.add(index)
                    if code in ("LO", "LI", "FX"):
                        model.lower[index] = value
                        lower_explicit.add(index)
                    if code in ("UP", "UI", "FX"):
                        model.upper[index] = value
                    if code in ("FR", "MI"):
                        model.lower[index] = -math.inf
                        lower_explicit.add(index)
                    if code in ("FR", "PL"):
                        model.upper[index] = math.inf
                    if code == "BV":
                        model.lower[index], model.upper[index] = 0.0, 1.0
                        lower_explicit.add(index)
                    if code in ("BV", "LI", "UI"):
                        model.integer[index] = 1
                else:
                    raise MPSError(f"unexpected data in section {section!r}")
            except (MPSError, IndexError) as exc:
                raise MPSError(f"line {lineno}: {exc}") from exc
    if not ended or not {"NAME", "ROWS", "COLUMNS"}.issubset(seen):
        raise MPSError("incomplete MPS; NAME, ROWS, COLUMNS and ENDATA required")
    if not model.variable_names:
        raise MPSError("MPS has no variables")
    if keep_coefficients:
        model.column_starts.append(len(model.coefficients))
    for i in range(len(model.variable_names)):
        if model.integer[i] and i not in bounded:
            model.upper[i] = 1.0
        if model.upper[i] < 0 and i not in lower_explicit:
            model.lower[i] = -math.inf
        # Contradictory bounds are a legitimate infeasible mathematical model.
    for name, kind in zip(model.row_names, model.row_types):
        value = rhs.get(name, 0.0)
        lo = value if kind in ("G", "E") else -math.inf
        hi = value if kind in ("L", "E") else math.inf
        if name in ranges:
            width = ranges[name]
            if kind == "L" or (kind == "E" and width < 0):
                lo = value - abs(width)
            else:
                hi = value + abs(width)
        model.row_lower.append(lo)
        model.row_upper.append(hi)
    model.objective_offset = -rhs.get(model.objective_name, 0.0)
    model.source_sha256 = digest.hexdigest()
    return model


def load_mip(source: str | Path | TextIO, *, instance_id: str | None = None,
             seed: int = 0, expected_sha256: str | None = None) -> Instance:
    """Validate a native source and return a small, source-backed L1 instance.

    Text streams are intended for tiny fixtures and are embedded for portability;
    real public inputs should always use an absolute .mps or .mps.gz path.
    """
    if isinstance(source, (str, Path)):
        path = Path(source).resolve(strict=True)
        model = parse_mps(path, keep_coefficients=False)
        descriptor = {"source_path": str(path)}
    else:
        raw = source.read(1_000_001)
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        if len(text) > 1_000_000:
            raise MPSError("use a file path for MPS inputs exceeding 1 MB")
        model = parse_mps(io.StringIO(text), keep_coefficients=False)
        descriptor = {"source_text": text}
    if expected_sha256 is not None and model.source_sha256 != expected_sha256:
        raise MPSError("MPS source hash differs from pinned input")
    register()
    return Instance(family="public_mip", template="public_mip",
                    size=len(model.variable_names), seed=seed, sense=model.sense,
                    data={**descriptor, "source_sha256": model.source_sha256,
                          "reader_version": READER_VERSION, "summary": model.summary()},
                    gold={}, meta={"layer": "L1", "representation": "mps",
                                   "source_instance_id": instance_id or model.name,
                                   "verification_scope": "linear MPS primal feasibility and objective; no independent optimality proof"})


def _read_instance(inst: Instance, **kwargs) -> MPSModel:
    if inst.family != "public_mip" or inst.data.get("reader_version") != READER_VERSION:
        raise MPSError("wrong family or incompatible MPS reader version")
    source = (inst.data["source_path"] if "source_path" in inst.data else
              io.StringIO(inst.data["source_text"]))
    model = parse_mps(source, **kwargs)
    if model.source_sha256 != inst.data["source_sha256"]:
        raise MPSError("MPS source changed after instance loading")
    if model.sense is not inst.sense or model.summary() != inst.data["summary"]:
        raise MPSError("MPS instance summary or objective sense changed")
    return model


def evaluate(inst: Instance, assignment: Mapping) -> EvalResult:
    """Check all declared variables, bounds, integrality and rows, independently.

    Candidate format is ``{'values': {'MPS_variable_name': number, ...}}``.
    Every variable must be supplied; no implicit zeros, rounding, repairs, or
    self-reported objective are accepted. Tolerances are explicit above.
    """
    from .source_tasks.comparison_numeric import feasibility, integer_tolerance
    values = assignment.get("values") if isinstance(assignment, Mapping) else None
    if not isinstance(values, Mapping):
        return EvalResult(False, None, ["assignment requires a values mapping"])
    numeric = {}
    for name, value in values.items():
        try:
            finite = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            return EvalResult(False, None, [f"non-finite/non-numeric value for {name!r}"])
        numeric[name] = float(value)
    sums, compensation = {}, {}

    def accumulate(variable, row, coefficient):
        # Compensated streaming row sum, without retaining the matrix.
        product = coefficient * numeric.get(variable, 0.0)
        previous = sums.get(row, 0.0)
        delta = product - compensation.get(row, 0.0)
        total = previous + delta
        compensation[row] = (total - previous) - delta
        sums[row] = total

    try:
        model = _read_instance(inst, keep_coefficients=False, on_coefficient=accumulate)
    except (ValueError, OSError, EOFError) as exc:
        return EvalResult(False, None, [f"source validation failed: {exc}"])
    if set(numeric) != set(model.variable_names):
        missing = set(model.variable_names) - set(numeric)
        extra = set(numeric) - set(model.variable_names)
        return EvalResult(False, None, [f"variable set mismatch: {len(missing)} missing, {len(extra)} extra"])
    violations = []

    def within(value, bound):
        return feasibility(value, bound, abs_tol=FEASIBILITY_ABS_TOL, rel_tol=FEASIBILITY_REL_TOL)

    for i, name in enumerate(model.variable_names):
        value = numeric[name]
        lo, hi = model.lower[i], model.upper[i]
        if ((math.isfinite(lo) and value < lo - within(value, lo)) or
                (math.isfinite(hi) and value > hi + within(value, hi))):
            violations.append(f"variable bound violated: {name}")
        if model.integer[i] and abs(value - round(value)) > integer_tolerance(INTEGRALITY_TOL):
            violations.append(f"integrality violated: {name}")
    for i, row in enumerate(model.row_names):
        if model.row_types[i] == "N":
            continue
        value = sums.get(row, 0.0)
        lo, hi = model.row_lower[i], model.row_upper[i]
        if (not math.isfinite(value) or
                (math.isfinite(lo) and value < lo - within(value, lo)) or
                (math.isfinite(hi) and value > hi + within(value, hi))):
            violations.append(f"constraint violated: {row}")
    try:
        objective = math.fsum([model.objective_offset] +
                              [c * numeric[n] for n, c in zip(model.variable_names, model.objective)])
    except (ValueError, OverflowError):
        objective = math.nan
    if not math.isfinite(objective):
        violations.append("non-finite recomputed objective")
        objective = None
    return EvalResult(not violations, objective, violations[:100])


class PublicMIPFamily(ProblemFamily):
    name = "public_mip"
    domain = "mixed_integer_programming"
    default_sense = Sense.MIN

    def generate(self, size, seed, **params):
        raise ValueError("public MIP instances must be loaded from pinned native sources")

    def evaluate(self, inst, assignment):
        return evaluate(inst, assignment)

    def canonical_keys(self):
        return ["values"]


class PublicMIPFormulation(Formulation):
    name = "public_mip_native"
    template = "public_mip"
    paradigm = "mip"

    def build_mip(self, inst, backend):
        if backend not in ("SCIP", "CBC", "HIGHS"):
            raise ValueError("public MIP requires an integer-capable backend")
        guard = applicability(inst)
        if not guard["applicable"]:
            raise MPSError(guard["reason"])
        model = _read_instance(inst, max_nonzeros=DEFAULT_MAX_BUILD_NONZEROS)
        solver = new_mip_solver(backend)
        variables = [solver.IntVar(lo, hi, name) if integer else solver.NumVar(lo, hi, name)
                     for name, lo, hi, integer in zip(model.variable_names, model.lower,
                                                      model.upper, model.integer)]
        constraints = [None if kind == "N" else solver.RowConstraint(lo, hi, name)
                       for name, kind, lo, hi in zip(model.row_names, model.row_types,
                                                     model.row_lower, model.row_upper)]
        objective = solver.Objective()
        objective.SetOffset(model.objective_offset)
        objective.SetMinimization() if model.sense is Sense.MIN else objective.SetMaximization()
        for col, variable in enumerate(variables):
            objective.SetCoefficient(variable, model.objective[col])
            for pos in range(model.column_starts[col], model.column_starts[col + 1]):
                row = constraints[model.row_indices[pos]]
                if row is not None:
                    row.SetCoefficient(variable, model.coefficients[pos])

        names = model.variable_names

        def extract():
            return {"values": {name: variable.solution_value()
                               for name, variable in zip(names, variables)}}

        return BuiltMIP(solver, extract, model.sense, n_vars=len(variables),
                        n_int=sum(model.integer),
                        n_constraints=sum(c is not None for c in constraints),
                        meta={"reader_version": READER_VERSION,
                              "source_sha256": model.source_sha256})


def register():
    """Idempotent opt-in registration, preserving the original 12-family panel."""
    if "public_mip" not in FAMILIES:
        PublicMIPFamily().register()
    if "public_mip_native" not in FORMULATIONS:
        PublicMIPFormulation().register()
    for strategy, backend, config in (
            ("arcmip_scip", "SCIP", {}), ("arcmip_cbc", "CBC", {}),
            ("arcmip_highs", "HIGHS", {}),
            ("mip_scip_nopresolve", "SCIP", {"presolve": False})):
        name = strategy + "@public_mip"
        if name not in RECIPES:
            Recipe(name, "public_mip_native", backend, config=config).register()


def recipes_for():
    register()
    return [RECIPES.get(name + "@public_mip") for name in
            ("arcmip_scip", "arcmip_cbc", "arcmip_highs", "mip_scip_nopresolve")]


def applicability(inst: Instance, recipe: Recipe | None = None) -> dict:
    """Predictable construction exclusions, distinct from solve failures.

    This checks the frozen descriptor only. Building/checking an actual solution
    also rereads the pinned source, so altered files cannot pass via the summary.
    Backend installation is an environment check, not instance applicability.
    """
    limits = {"n_nonzeros": DEFAULT_MAX_BUILD_NONZEROS,
              "n_variables": DEFAULT_MAX_BUILD_VARIABLES,
              "n_constraints": DEFAULT_MAX_BUILD_CONSTRAINTS}
    result = {"applicable": False, "reason": "", "construction_limits": limits}
    if inst.family != "public_mip" or inst.data.get("reader_version") != READER_VERSION:
        result["reason"] = "wrong family or incompatible MPS reader version"
        return result
    if recipe is not None and (recipe.formulation != "public_mip_native" or
                               recipe.solver not in ("SCIP", "CBC", "HIGHS")):
        result["reason"] = "recipe is not a supported native MIP chain"
        return result
    for field_name, limit in limits.items():
        count = inst.data.get("summary", {}).get(field_name)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            result["reason"] = f"missing or invalid {field_name} in MPS summary"
            return result
        if count > limit:
            result["reason"] = f"{field_name}={count} exceeds explicit construction limit {limit}"
            return result
    result["applicable"] = True
    result["reason"] = "Native linear MPS is within explicit construction limits"
    return result
