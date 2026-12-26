"""Opt-in numerical comparison policy, separate from original source rules.

The context changes arithmetic checks only. Candidate numbers and frozen data
are never modified. Outside the context every helper returns its legacy rule.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import math

POLICY_NAME = "industrial-compare-v2"
_CURRENT = ContextVar("source_comparison_numeric_policy", default=None)
_SPEC = {
    "schema_version": "source-task-numeric-policy-v2",
    "name": POLICY_NAME,
    "candidate_values": "preserve_raw_finite_values_without_clipping_or_repair",
    "matrix_and_source_arithmetic": {
        "feasibility_abs_tol": 1e-4, "feasibility_rel_tol": 1e-8,
        "rule": "abs_tol + rel_tol * max(abs(compared operands))",
        "integrality_abs_tol": 1e-5,
    },
    "matrix_source_objective": {"abs_tol": 1e-4, "rel_tol": 1e-6,
                                "rule": "abs_tol + rel_tol * max(abs(compared objectives))"},
    "integer_decoding": "Existing source encoders may map near-integer values to canonical integers only within the declared integrality tolerance; raw values remain separate",
    "source_output_schema": "Original schema diagnostics retained separately; numerical comparison does not interpret tiny nonzero quantities as malformed CSV rows",
    "original_source_diagnostics": "Original default matrix/source checks recorded separately, without this context",
    "scope": "Our fixed-model comparison protocol; not a change to the author's published checker, task inputs, or reference values",
}


def active_policy():
    return _CURRENT.get()


def active():
    return active_policy() == POLICY_NAME


@contextmanager
def policy_context(name):
    if name not in (None, "source-aligned-v1", POLICY_NAME):
        raise ValueError(f"unsupported comparison numeric policy: {name!r}")
    token = _CURRENT.set(POLICY_NAME if name == POLICY_NAME else None)
    try:
        yield
    finally:
        _CURRENT.reset(token)


use_policy = policy_context


def _scale(values):
    numbers = [abs(float(v)) for v in values if v is not None]
    # Nonfinite candidates must fail their caller's numeric/domain gate; they
    # must not turn a comparison tolerance into infinity.
    return max(numbers, default=0.0) if all(math.isfinite(v) for v in numbers) else 0.0


def feasibility(*values, abs_tol=1e-6, rel_tol=1e-9):
    if active():
        abs_tol, rel_tol = 1e-4, 1e-8
    return abs_tol + rel_tol * _scale(values)


def integer_tolerance(default=1e-6):
    return 1e-5 if active() else default


def objective_tolerance(*values, abs_tol=1e-6, rel_tol=1e-8):
    if active():
        abs_tol, rel_tol = 1e-4, 1e-6
    return abs_tol + rel_tol * _scale(values)


def get_policy_spec():
    return deepcopy(_SPEC)
