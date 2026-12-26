"""Fixed, serializable source-task verification policies; no candidate repair.

The opt-in revision changes only IndustryOR_12 continuous lower-bound checking.
All remaining layers are declared explicitly, including the stricter native
matrix integrality check. Legacy callers keep their existing defaults.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

from .common import SourceTaskError

SOURCE_ALIGNED_V1 = "source-aligned-v1"
_SOURCE_ALIGNED_SPEC = {
    "schema_version": "source-task-numeric-policy-v1",
    "name": SOURCE_ALIGNED_V1,
    "candidate_values": "preserve_raw_finite_values_without_clipping_or_rounding",
    "matrix": {
        "feasibility_abs_tol": 1e-6,
        "feasibility_rel_tol": 1e-9,
        "feasibility_rule": "abs_tol + rel_tol * max(abs(lhs), abs(rhs))",
        "integrality_abs_tol": 1e-6,
        "changed_from_legacy": False,
    },
    "source": {
        "oragentbench": {
            "task_id": "IndustryOR_12",
            "continuous_lower_bound_abs_tol": 1e-9,
            "continuous_upper_bound_abs_tol": 0.0,
            "integer_binary_bound_abs_tol": 0.0,
            "business_row_abs_tol": 1e-5,
            "business_row_tol_basis": "source_data.config.feasibility_tolerance",
            "business_row_rel_tol": 0.0,
            "binary_integrality_abs_tol": 1e-5,
            "binary_tol_basis": "source_data.config.binary_tolerance",
            "changed_from_legacy": "continuous lower bound only",
            "source_basis": "CSV parser rejects quantity < -1e-9; final wrapper retains negative-quantity errors",
        },
        "miplib_nl": {
            "binary_decode_abs_tol": 1e-6,
            "coverage_abs_tol": 1e-6,
            "changed_from_legacy": False,
        },
        "frontieror": {
            "binary_decode_abs_tol": 1e-6,
            "decoded_capacity_and_assignment": "exact integer arithmetic",
            "reported_reference_objective_abs_tol": 1e-6,
            "changed_from_legacy": False,
        },
    },
    "matrix_source_objective": {
        "abs_tol": 1e-6,
        "rel_tol": 1e-8,
        "rule": "abs_tol + rel_tol * max(abs(matrix), abs(source))",
        "changed_from_legacy": False,
    },
    "reported_source_objective": {
        "abs_floor_tol": 1e-6,
        "rel_tol": 1e-6,
        "rule": "max(abs_floor_tol, rel_tol * abs(reported))",
        "score_basis": "independently source-recomputed objective",
        "changed_from_legacy": False,
    },
    "effective_layering": {
        "requires_both_matrix_and_source": True,
        "industrial_integrality_note": "source 1e-5 and matrix 1e-6 both apply; effective gate is not universally 1e-5",
        "legacy_without_policy": "strict source-domain bounds remain unchanged",
    },
}


def get_policy(name: str) -> dict:
    """Return a detached JSON spec for one supported immutable policy name."""
    from .comparison_numeric import POLICY_NAME, get_policy_spec
    if name == POLICY_NAME:
        return get_policy_spec()
    if not isinstance(name, str) or name != SOURCE_ALIGNED_V1:
        raise SourceTaskError(f"unsupported source-task numeric policy: {name!r}")
    return deepcopy(_SOURCE_ALIGNED_SPEC)


def policy_sha256(name: str) -> str:
    encoded = json.dumps(get_policy(name), sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
