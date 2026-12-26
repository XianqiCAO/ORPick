"""Read and validate source-bound sparse models without executing source code.

This is a numerical-input adapter, not a claim that an exported source model
contains all lazy, decomposition, or lower-level semantics of its task.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping
from zipfile import ZipFile

import numpy as np


FIELDS = frozenset({
    "instance_sha256", "var_names", "lower_bounds", "upper_bounds", "integer_mask",
    "constraint_count", "constraint_names", "row_indices", "column_indices", "coefficients",
    "senses", "rhs", "linear_objective", "objective_constant", "quadratic_rows",
    "quadratic_columns", "quadratic_coefficients", "model_sense",
})
_SHA = re.compile(r"[0-9a-f]{64}\Z")


class SparseModelError(ValueError):
    pass


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require(condition, message):
    if not condition:
        raise SparseModelError(message)


def _scalar(array, name, *, integer=False):
    _require(array.ndim == 0, f"{name} must be a scalar")
    _require(array.dtype.kind in ("iu" if integer else "iuf"), f"{name} has invalid dtype")
    return int(array.item()) if integer else float(array.item())


def _vector(array, name, length=None, *, kind="numeric", finite=True):
    _require(array.ndim == 1, f"{name} must be one-dimensional")
    if length is not None:
        _require(len(array) == length, f"{name} length differs from its declared dimension")
    allowed = {"numeric": "iuf", "integer": "iu", "string": "U"}[kind]
    _require(array.dtype.kind in allowed, f"{name} has invalid dtype")
    if kind != "string" and finite:
        _require(bool(np.isfinite(array).all()), f"{name} has nonfinite values")


@dataclass(frozen=True)
class SparseModel:
    path: Path
    instance_path: Path
    instance_sha256: str
    npz_sha256: str
    arrays: Mapping[str, np.ndarray]
    uncompressed_bytes: int
    augmentation: Mapping | None = None

    @property
    def n_variables(self):
        return len(self.arrays["var_names"])

    @property
    def n_constraints(self):
        return int(self.arrays["constraint_count"].item())

    @property
    def sense(self):
        return "min" if int(self.arrays["model_sense"].item()) == 1 else "max"

    @property
    def source_variable_count(self):
        return self.n_variables if self.augmentation is None else int(self.augmentation["source_variable_count"])

    @property
    def name_to_index(self):
        # Construct only when a sparse named candidate needs this mapping.
        return {str(name): index for index, name in enumerate(self.arrays["var_names"])}

    def descriptor(self):
        a = self.arrays
        n_integer = int(np.count_nonzero(a["integer_mask"]))
        n_quadratic = len(a["quadratic_coefficients"])
        return {
            "format": "frontier-sparse-npz-v1" if self.augmentation is None else "frontier-augmented-sparse-v1", "npz_path": str(self.path),
            "npz_sha256": self.npz_sha256, "instance_path": str(self.instance_path),
            "instance_sha256": self.instance_sha256, "variables": self.n_variables,
            "constraints": self.n_constraints, "linear_nonzeros": len(a["coefficients"]),
            "integer_variables": n_integer, "quadratic_objective_terms": n_quadratic,
            "sense": self.sense, "uncompressed_array_bytes": self.uncompressed_bytes,
            "numerical_class": ("MIQP" if n_integer else "QP") if n_quadratic else ("MILP" if n_integer else "LP"),
            "coo_rows_sorted": bool(len(a["row_indices"]) < 2 or np.all(a["row_indices"][1:] >= a["row_indices"][:-1])),
            "constraint_name_duplicates": self.n_constraints - len(set(a["constraint_names"].tolist())),
            "source_semantics_certified": False,
            "source_variable_count": self.source_variable_count,
            "augmentation": dict(self.augmentation) if self.augmentation is not None else None,
            "scope": "Source-bound sparse numerical model only; independent task/output semantics remain required",
        }

    def iter_linear_rows(self):
        """Yield row id, column indices, coefficients, sense, RHS; no dict IR."""
        a = self.arrays
        rows = a["row_indices"]
        sorted_rows = len(rows) < 2 or bool(np.all(rows[1:] >= rows[:-1]))
        order = None if sorted_rows else np.argsort(rows, kind="stable")
        ordered_rows = rows if order is None else rows[order]
        boundaries = np.searchsorted(ordered_rows, np.arange(self.n_constraints + 1))
        for row in range(self.n_constraints):
            positions = slice(int(boundaries[row]), int(boundaries[row + 1]))
            selected = positions if order is None else order[positions]
            yield (row, a["column_indices"][selected], a["coefficients"][selected],
                   int(a["senses"][row]), float(a["rhs"][row]))


def load_sparse_model(path, instance_path, *, expected_npz_sha256, expected_instance_sha256,
                      max_uncompressed_bytes=1024 * 1024 * 1024,
                      require_digest_filename=True) -> SparseModel:
    """Load arrays only after exact external and internal source hash checks.

    No pickle/object arrays, arbitrary code, solver calls, or reference solution
    reads occur. The size limit is an explicit preparation guard, not a future
    numerical scoring budget.
    """
    path, instance_path = Path(path).resolve(strict=True), Path(instance_path).resolve(strict=True)
    _require(isinstance(expected_npz_sha256, str) and bool(_SHA.fullmatch(expected_npz_sha256)), "missing external NPZ hash")
    _require(isinstance(expected_instance_sha256, str) and bool(_SHA.fullmatch(expected_instance_sha256)), "missing external instance hash")
    _require(type(require_digest_filename) is bool, "invalid filename binding option")
    _require(path.suffix == ".npz" and (not require_digest_filename or path.stem == expected_instance_sha256), "NPZ name does not bind the input SHA")
    _require(sha256(path) == expected_npz_sha256, "NPZ byte hash changed")
    _require(sha256(instance_path) == expected_instance_sha256, "instance byte hash changed")
    _require(type(max_uncompressed_bytes) is int and max_uncompressed_bytes > 0, "invalid preparation size guard")
    with ZipFile(path) as archive:
        members = archive.infolist()
        names = [item.filename for item in members]
        _require(len(names) == len(set(names)), "duplicate archive members")
        _require(set(names) == {name + ".npy" for name in FIELDS}, "unknown/missing NPZ array fields")
        uncompressed = sum(item.file_size for item in members)
        _require(uncompressed <= max_uncompressed_bytes, "NPZ arrays exceed preparation size guard")
    try:
        with np.load(path, allow_pickle=False) as package:
            arrays = {key: package[key] for key in FIELDS}
    except (ValueError, OSError, TypeError) as exc:
        raise SparseModelError(f"unsafe or malformed NPZ: {exc}") from exc
    for value in arrays.values():
        _require(not value.dtype.hasobject, "object arrays are forbidden")
    digest = arrays["instance_sha256"]
    _require(digest.ndim == 0 and digest.dtype.kind == "U" and str(digest.item()) == expected_instance_sha256,
             "internal instance SHA differs")
    _vector(arrays["var_names"], "var_names", kind="string")
    n = len(arrays["var_names"])
    _require(n > 0 and len(set(arrays["var_names"].tolist())) == n, "variable names must be unique")
    _require(all(str(name) for name in arrays["var_names"]), "empty variable name")
    m = _scalar(arrays["constraint_count"], "constraint_count", integer=True)
    _require(m >= 0, "negative constraint count")
    _vector(arrays["constraint_names"], "constraint_names", m, kind="string")
    for name in ("lower_bounds", "upper_bounds"):
        _vector(arrays[name], name, n, finite=False)
        _require(not np.isnan(arrays[name]).any(), f"{name} has NaN")
    _require(bool(np.all(arrays["lower_bounds"] <= arrays["upper_bounds"])), "inconsistent variable bounds")
    _require(not np.isposinf(arrays["lower_bounds"]).any() and not np.isneginf(arrays["upper_bounds"]).any(), "no finite value in variable domain")
    _vector(arrays["integer_mask"], "integer_mask", n, kind="integer")
    _require(bool(np.isin(arrays["integer_mask"], [0, 1]).all()), "integer mask must be binary")
    _vector(arrays["linear_objective"], "linear_objective", n)
    for name in ("row_indices", "column_indices", "quadratic_rows", "quadratic_columns"):
        _vector(arrays[name], name, kind="integer")
    for name in ("coefficients", "quadratic_coefficients"):
        _vector(arrays[name], name)
    nnz = len(arrays["coefficients"])
    _require(len(arrays["row_indices"]) == len(arrays["column_indices"]) == nnz, "COO arrays have different lengths")
    _require(bool(((arrays["row_indices"] >= 0) & (arrays["row_indices"] < m)).all()), "COO row out of range")
    _require(bool(((arrays["column_indices"] >= 0) & (arrays["column_indices"] < n)).all()), "COO column out of range")
    _vector(arrays["senses"], "senses", m, kind="integer")
    _require(bool(np.isin(arrays["senses"], [-1, 0, 1]).all()), "unknown row sense")
    _vector(arrays["rhs"], "rhs", m)
    nq = len(arrays["quadratic_coefficients"])
    _require(len(arrays["quadratic_rows"]) == len(arrays["quadratic_columns"]) == nq, "quadratic arrays have different lengths")
    for name in ("quadratic_rows", "quadratic_columns"):
        _require(bool(((arrays[name] >= 0) & (arrays[name] < n)).all()), f"{name} out of range")
    sense = _scalar(arrays["model_sense"], "model_sense", integer=True)
    _require(sense in (-1, 1), "unknown objective sense")
    _require(np.isfinite(_scalar(arrays["objective_constant"], "objective_constant")), "nonfinite objective constant")
    for array in arrays.values():
        array.setflags(write=False)
    return SparseModel(path, instance_path, expected_instance_sha256, expected_npz_sha256,
                       MappingProxyType(arrays), uncompressed)


def validate_structure(model: SparseModel):
    """Recheck an in-memory model before native import; no file I/O or solver.

    This rejects hand-constructed malformed dataclasses. Source authenticity
    still depends on the loader's external asset bindings, not this shape gate.
    """
    _require(isinstance(model, SparseModel), "expected SparseModel")
    a = model.arrays
    _require(set(a) == FIELDS, "unknown/missing sparse fields")
    _require(all(isinstance(value, np.ndarray) and not value.dtype.hasobject and not value.flags.writeable
                 for value in a.values()), "sparse arrays must be readonly non-object ndarrays")
    _vector(a["var_names"], "var_names", kind="string")
    n = len(a["var_names"])
    _require(n > 0 and len(set(a["var_names"].tolist())) == n, "variable names must be unique")
    _require(all(str(name) for name in a["var_names"]), "empty variable name")
    m = _scalar(a["constraint_count"], "constraint_count", integer=True)
    _require(m >= 0, "negative constraint count")
    _vector(a["constraint_names"], "constraint_names", m, kind="string")
    for name in ("lower_bounds", "upper_bounds"):
        _vector(a[name], name, n, finite=False)
        _require(not np.isnan(a[name]).any(), f"{name} has NaN")
    _require(bool(np.all(a["lower_bounds"] <= a["upper_bounds"])), "inconsistent variable bounds")
    _require(not np.isposinf(a["lower_bounds"]).any() and not np.isneginf(a["upper_bounds"]).any(), "no finite variable domain")
    _vector(a["integer_mask"], "integer_mask", n, kind="integer")
    _require(bool(np.isin(a["integer_mask"], [0, 1]).all()), "integer mask must be binary")
    _vector(a["linear_objective"], "linear_objective", n)
    for name in ("row_indices", "column_indices", "quadratic_rows", "quadratic_columns"):
        _vector(a[name], name, kind="integer")
    _vector(a["coefficients"], "coefficients")
    _vector(a["quadratic_coefficients"], "quadratic_coefficients")
    _require(len(a["row_indices"]) == len(a["column_indices"]) == len(a["coefficients"]), "COO length mismatch")
    _require(bool(((a["row_indices"] >= 0) & (a["row_indices"] < m)).all()), "COO row out of range")
    _require(bool(((a["column_indices"] >= 0) & (a["column_indices"] < n)).all()), "COO column out of range")
    _vector(a["senses"], "senses", m, kind="integer")
    _require(bool(np.isin(a["senses"], [-1, 0, 1]).all()), "unknown row sense")
    _vector(a["rhs"], "rhs", m)
    _require(len(a["quadratic_rows"]) == len(a["quadratic_columns"]) == len(a["quadratic_coefficients"]), "quadratic length mismatch")
    for name in ("quadratic_rows", "quadratic_columns"):
        _require(bool(((a[name] >= 0) & (a[name] < n)).all()), f"{name} out of range")
    _require(_scalar(a["model_sense"], "model_sense", integer=True) in (-1, 1), "unknown objective sense")
    _require(np.isfinite(_scalar(a["objective_constant"], "objective_constant")), "nonfinite objective constant")
    _require(a["instance_sha256"].ndim == 0 and a["instance_sha256"].dtype.kind == "U"
             and str(a["instance_sha256"].item()) == model.instance_sha256, "internal source SHA mismatch")
    _require(isinstance(model.npz_sha256, str) and bool(_SHA.fullmatch(model.npz_sha256)), "invalid NPZ provenance hash")
    _require(0 < model.source_variable_count <= n, "invalid source variable projection")
    return {"structurally_valid": True, "source_authenticity_checked": False,
            "variables": n, "constraints": m, "scope": "in-memory structure gate only"}


def candidate_vector(model: SparseModel, values) -> np.ndarray:
    """A sparse named witness means omitted variables equal exactly zero."""
    if isinstance(values, Mapping):
        index = model.name_to_index
        vector = np.zeros(model.n_variables, dtype=np.float64)
        for name, value in values.items():
            _require(isinstance(name, str) and name in index, f"unknown candidate variable: {str(name)[:120]}")
            _require(not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, float, np.integer, np.floating)), "candidate value must be numeric")
            vector[index[name]] = value
    else:
        raw = np.asarray(values)
        _vector(raw, "candidate", model.n_variables)
        vector = raw.astype(np.float64, copy=False)
    _require(bool(np.isfinite(vector).all()), "candidate must be finite")
    return vector


def validate_candidate(model: SparseModel, values, *, absolute_tolerance=1e-5,
                       relative_tolerance=1e-7, integer_tolerance=1e-5, max_errors=20,
                       bound_tolerance_mode="separate"):
    """Recompute numerical primal feasibility/objective, without rounding values.

    This does not evaluate the task's public output fields or certify that the
    sparse model contains callback, workflow, or lower-level optimality rules.
    """
    for value in (absolute_tolerance, relative_tolerance, integer_tolerance):
        _require(not isinstance(value, bool) and np.isfinite(value) and value >= 0, "invalid numerical tolerance")
    _require(type(max_errors) is int and max_errors > 0, "invalid error sample limit")
    _require(bound_tolerance_mode in ("separate", "source_helper_v1"), "invalid bound tolerance mode")
    try:
        x = candidate_vector(model, values)
    except (SparseModelError, TypeError, ValueError, OverflowError) as exc:
        return {"feasible": False, "objective": None, "violations": [str(exc)], "scope": "sparse_numerical_primal_only"}
    a, errors, count = model.arrays, [], 0

    def record(indices, label, magnitude):
        nonlocal count
        count += len(indices)
        for index in indices[:max(0, max_errors - len(errors))]:
            errors.append({"kind": label, "index": int(index), "magnitude": float(magnitude[index])})

    # The independent numeric gate checks each bound separately. The exact
    # published helper's shared scale remains an explicit compatibility option
    # for source-checker replay, rather than silently altering its defaults.
    source_scale = None
    if bound_tolerance_mode == "source_helper_v1":
        source_scale = np.maximum(1., np.maximum(np.abs(a["lower_bounds"]), np.abs(a["upper_bounds"])))
        source_scale[~np.isfinite(source_scale)] = 1.
    for name, lower in (("lower_bounds", True), ("upper_bounds", False)):
        bound = a[name]
        finite = np.isfinite(bound)
        scale = source_scale if source_scale is not None else np.maximum(1, np.maximum(np.abs(x), np.where(finite, np.abs(bound), 0)))
        tolerance = absolute_tolerance + relative_tolerance * scale
        violation = bound - x if lower else x - bound
        bad = np.flatnonzero(finite & (violation > tolerance))
        record(bad, name, violation)
    integer = a["integer_mask"].astype(bool)
    fraction = np.abs(x - np.rint(x))
    record(np.flatnonzero(integer & (fraction > integer_tolerance)), "integrality", fraction)
    m = model.n_constraints
    with np.errstate(over="ignore", invalid="ignore"):
        products = a["coefficients"] * x[a["column_indices"]]
        activity = np.bincount(a["row_indices"], weights=products, minlength=m)
        abs_activity = np.bincount(a["row_indices"], weights=np.abs(products), minlength=m)
        row_tol = absolute_tolerance + relative_tolerance * np.maximum.reduce([np.ones(m), np.abs(a["rhs"]), abs_activity])
        violation = np.where(a["senses"] == 0, np.abs(activity - a["rhs"]),
                             np.where(a["senses"] == -1, np.maximum(0, activity - a["rhs"]), np.maximum(0, a["rhs"] - activity)))
        record(np.flatnonzero(np.isfinite(activity) & (violation > row_tol)), "linear_constraint", violation)
        nonfinite = np.flatnonzero(~np.isfinite(activity) | ~np.isfinite(abs_activity))
        count += len(nonfinite)
        if len(nonfinite) and len(errors) < max_errors:
            errors.append({"kind": "nonfinite_constraint_activity", "count": len(nonfinite)})
        objective = float(a["objective_constant"].item()) + float(np.dot(a["linear_objective"], x))
        objective += float(np.sum(a["quadratic_coefficients"] * x[a["quadratic_rows"]] * x[a["quadratic_columns"]]))
    if not np.isfinite(objective):
        count += 1
        if len(errors) < max_errors:
            errors.append({"kind": "nonfinite_objective"})
        objective = None
    return {"feasible": count == 0, "objective": objective, "violation_count": count,
            "violations": errors, "errors_truncated": count > len(errors),
            "scope": "sparse_numerical_primal_only", "source_output_contract_checked": False,
            "absolute_tolerance": absolute_tolerance, "relative_tolerance": relative_tolerance,
            "integer_tolerance": integer_tolerance, "bound_tolerance_mode": bound_tolerance_mode}


def source_named_witness(model: SparseModel, values):
    """Remove only declared internal auxiliary variables; omit exact zeros."""
    vector = candidate_vector(model, values)
    return {str(name): float(value) for name, value in
            zip(model.arrays["var_names"][:model.source_variable_count], vector[:model.source_variable_count])
            if value != 0}


def _adulyasak_indices(model):
    _require(sha256(model.instance_path) == model.instance_sha256, "source input changed before augmentation")
    data = json.loads(model.instance_path.read_text())
    dimensions = [data.get(key) for key in ("n", "m", "T")]
    _require(all(type(value) is int and value > 0 for value in dimensions), "invalid Adulyasak dimensions")
    n, vehicles, periods = dimensions
    expected_x = n * (n + 1) // 2 * vehicles * periods
    expected_z = (n + 1) * vehicles * periods
    _require(expected_x + expected_z <= model.source_variable_count, "Adulyasak dimensions exceed bound variable structure")
    names = model.name_to_index
    x, z = {}, {}
    for k in range(1, vehicles + 1):
        for t in range(1, periods + 1):
            for i in range(n + 1):
                name = f"z_{i}_{k}_{t}"
                _require(name in names, f"missing source visit variable {name}")
                z[i, k, t] = names[name]
            for i in range(n + 1):
                for j in range(i + 1, n + 1):
                    name = f"x_{i}_{j}_{k}_{t}"
                    _require(name in names, f"missing source route variable {name}")
                    x[i, j, k, t] = names[name]
    # These domains and exact degree rows are the hypotheses used by the
    # connectivity equivalence proof. Fail closed if a different model export
    # happens to reuse the source task's variable names.
    a = model.arrays
    for index in z.values():
        _require(a["integer_mask"][index] == 1 and a["lower_bounds"][index] == 0 and a["upper_bounds"][index] == 1,
                 "source visit variable is not binary")
    for (i, j, k, t), index in x.items():
        _require(a["integer_mask"][index] == 1 and a["lower_bounds"][index] == 0 and a["upper_bounds"][index] == (2 if i == 0 else 1),
                 "source edge domain differs from route representation")
    if model.augmentation is None:
        row_names = a["constraint_names"].tolist()
        row_index = {name: index for index, name in enumerate(row_names)}
        _require(len(row_index) == len(row_names), "ambiguous duplicate source constraint name")
        rows = a["row_indices"]
        order = None if len(rows) < 2 or np.all(rows[1:] >= rows[:-1]) else np.argsort(rows, kind="stable")
        ordered_rows = rows if order is None else rows[order]
        for (i, k, t), zi in z.items():
            name = f"degree_{i}_{k}_{t}"
            _require(name in row_index, f"missing source degree constraint {name}")
            row = row_index[name]
            _require(a["senses"][row] == 0 and a["rhs"][row] == 0, "source degree row is not a zero equality")
            lo, hi = np.searchsorted(ordered_rows, [row, row + 1])
            positions = slice(int(lo), int(hi)) if order is None else order[int(lo):int(hi)]
            actual = {}
            for col, coefficient in zip(a["column_indices"][positions], a["coefficients"][positions]):
                actual[int(col)] = actual.get(int(col), 0.) + float(coefficient)
            expected = {zi: -2.}
            expected.update({index: 1. for (u, v, kk, tt), index in x.items() if kk == k and tt == t and i in (u, v)})
            _require(actual == expected, "source degree coefficients differ from undirected 2*z contract")
    return n, vehicles, periods, x, z


def augment_adulyasak_connectivity(model: SparseModel, *, max_auxiliary_variables=5_000_000,
                                   max_array_bytes=2 * 1024 * 1024 * 1024):
    """Complete Adulyasak lazy subtours by a depot-rooted single-commodity flow.

    Existing integer degree constraints plus flow capacity and balances are
    equivalent, in the source integer projection, to depot connectivity.
    Internal directed flows are continuous and have zero objective coefficient.
    This changes the representation, not the source instance or its objective.
    """
    _require(model.augmentation is None, "refuse to augment an already transformed sparse model")
    n, vehicles, periods, x, z = _adulyasak_indices(model)
    added_variables = 2 * len(x)
    _require(type(max_auxiliary_variables) is int and 0 < added_variables <= max_auxiliary_variables,
             "connectivity variables exceed explicit preparation guard")
    a, base_n, base_m = model.arrays, model.n_variables, model.n_constraints
    flow, new_names = {}, []
    existing_names = model.name_to_index
    for (i, j, k, t) in x:
        for u, v in ((i, j), (j, i)):
            name = f"orpick_scf_{u}_{v}_{k}_{t}"
            _require(name not in existing_names, "auxiliary variable name collision")
            flow[u, v, k, t] = base_n + len(new_names)
            new_names.append(name)
    new_rows, new_cols, new_coeffs, row_names, senses, rhs = [], [], [], [], [], []

    def add_row(name, terms, sense, bound):
        index = base_m + len(row_names)
        row_names.append(name); senses.append(sense); rhs.append(bound)
        for column, coefficient in terms:
            new_rows.append(index); new_cols.append(column); new_coeffs.append(coefficient)

    for (u, v, k, t), fi in flow.items():
        xi = x[min(u, v), max(u, v), k, t]
        add_row(f"orpick_scf_cap_{u}_{v}_{k}_{t}", ((fi, 1.), (xi, -float(n))), -1, 0.)
    for k in range(1, vehicles + 1):
        for t in range(1, periods + 1):
            for i in range(n + 1):
                terms = []
                for j in range(n + 1):
                    if i == j:
                        continue
                    # Customer: incoming - outgoing = visit; depot:
                    # outgoing - incoming = sum of customer visits.
                    sign = 1. if i == 0 else -1.
                    terms += [(flow[i, j, k, t], sign), (flow[j, i, k, t], -sign)]
                terms += ([(z[j, k, t], -1.) for j in range(1, n + 1)] if i == 0 else [(z[i, k, t], -1.)])
                add_row(f"orpick_scf_balance_{i}_{k}_{t}", terms, 0, 0.)
    merged = dict(a)
    merged.update({
        "var_names": np.concatenate([a["var_names"], np.array(new_names)]),
        "lower_bounds": np.concatenate([a["lower_bounds"], np.zeros(added_variables)]),
        "upper_bounds": np.concatenate([a["upper_bounds"], np.full(added_variables, float(n))]),
        "integer_mask": np.concatenate([a["integer_mask"], np.zeros(added_variables, dtype=np.uint8)]),
        "linear_objective": np.concatenate([a["linear_objective"], np.zeros(added_variables)]),
        "constraint_count": np.array(base_m + len(row_names), dtype=np.int64),
        "constraint_names": np.concatenate([a["constraint_names"], np.array(row_names)]),
        "row_indices": np.concatenate([a["row_indices"], np.array(new_rows, dtype=np.int64)]),
        "column_indices": np.concatenate([a["column_indices"], np.array(new_cols, dtype=np.int64)]),
        "coefficients": np.concatenate([a["coefficients"], np.array(new_coeffs, dtype=np.float64)]),
        "senses": np.concatenate([a["senses"], np.array(senses, dtype=np.int8)]),
        "rhs": np.concatenate([a["rhs"], np.array(rhs, dtype=np.float64)]),
    })
    total = sum(value.nbytes for value in merged.values())
    _require(type(max_array_bytes) is int and max_array_bytes > 0 and total <= max_array_bytes,
             "augmented arrays exceed explicit preparation byte guard")
    for array in merged.values():
        array.setflags(write=False)
    metadata = {"representation_id": "adulyasak_depot_rooted_scf_v1", "source_variable_count": base_n,
                "source_constraint_count": base_m, "source_npz_sha256": model.npz_sha256,
                "auxiliary_variables": added_variables, "added_constraints": len(row_names),
                "projection": "Drop declared continuous SCF variables; keep all original source variables unchanged",
                "equivalence_hypotheses_checked": "binary visits, integral bounded undirected edges, exact incident-degree=2*visit rows",
                "equivalence_scope": "integer feasible source projection and unchanged objective; not identical LP relaxation",
                "n_customers": n, "vehicles": vehicles, "periods": periods}
    return SparseModel(model.path, model.instance_path, model.instance_sha256, model.npz_sha256,
                       MappingProxyType(merged), total, MappingProxyType(metadata))


def complete_adulyasak_flow(model: SparseModel, source_values):
    """Construct auxiliary tree flows for an already depot-connected witness.

    This is an offline decoder/equivalence check, never an optimizer or a source
    of candidate answers. It rejects disconnected source support graphs.
    """
    _require(model.augmentation is not None and model.augmentation["representation_id"] == "adulyasak_depot_rooted_scf_v1",
             "expected the declared connectivity representation")
    original_n = model.source_variable_count
    if isinstance(source_values, Mapping):
        names = model.name_to_index
        _require(all(name in names and names[name] < original_n for name in source_values), "source witness includes non-source variables")
        vector = candidate_vector(model, source_values)
    else:
        raw = np.asarray(source_values)
        _vector(raw, "source witness", original_n)
        vector = np.concatenate([raw.astype(float), np.zeros(model.n_variables - original_n)])
    _require(bool(np.isfinite(vector).all()), "source witness must be finite")
    n, vehicles, periods, x, z = _adulyasak_indices(model)
    index = model.name_to_index
    for k in range(1, vehicles + 1):
        for t in range(1, periods + 1):
            adjacency = [[] for _ in range(n + 1)]
            for (i, j, kk, tt), xi in x.items():
                if kk == k and tt == t and vector[xi] > .5:
                    adjacency[i].append(j); adjacency[j].append(i)
            parent, order = {0: None}, [0]
            for i in order:
                for j in adjacency[i]:
                    if j not in parent:
                        parent[j] = i; order.append(j)
            visited = [i for i in range(1, n + 1) if vector[z[i, k, t]] > .5]
            _require(all(i in parent for i in visited), "visited customers are disconnected from depot")
            demand = {i: (float(vector[z[i, k, t]]) if i else 0.) for i in order}
            for i in reversed(order[1:]):
                p = parent[i]
                vector[index[f"orpick_scf_{p}_{i}_{k}_{t}"]] = demand[i]
                demand[p] += demand[i]
    return vector
