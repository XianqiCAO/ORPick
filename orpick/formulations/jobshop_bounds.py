"""Source-data-only bounds for integer, nonpreemptive job-shop makespan models.

The upper bound comes from a constructed schedule checked independently below.
There are no reference objectives, solver calls or externally supplied bounds.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any, Mapping, Sequence


def _integer(value: Any, label: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{label} must be an integer")
    value = int(value)
    if value < (1 if positive else 0):
        raise ValueError(f"{label} must be {'positive' if positive else 'nonnegative'}")
    return value


def _data(data: Mapping[str, Any]):
    n = _integer(data["n_jobs"], "n_jobs", positive=True)
    m = _integer(data["n_machines"], "n_machines", positive=True)
    proc, machine = data["proc"], data["machine"]
    if (not isinstance(proc, (list, tuple)) or len(proc) != n
            or not isinstance(machine, (list, tuple)) or len(machine) != n):
        raise ValueError("proc and machine must have one row per job")
    durations, routes = [], []
    for j in range(n):
        if (not isinstance(proc[j], (list, tuple)) or len(proc[j]) != m
                or not isinstance(machine[j], (list, tuple)) or len(machine[j]) != m):
            raise ValueError("proc and machine rows must have n_machines operations")
        durations.append(tuple(_integer(p, "processing duration") for p in proc[j]))
        route = tuple(_integer(mc, "machine identifier") for mc in machine[j])
        if any(mc >= m for mc in route):
            raise ValueError("machine identifier is outside the declared machine set")
        routes.append(route)
    return n, m, tuple(durations), tuple(routes)


def verify_schedule(data: Mapping[str, Any], starts: Sequence[Sequence[int]]) -> int:
    """Return makespan only after checking a full integer schedule from source data.

    Zero-duration operations have precedence but consume no machine capacity.
    This checker uses sorted intervals, independently of the dispatch construction.
    """
    n, m, proc, machine = _data(data)
    if not isinstance(starts, (list, tuple)) or len(starts) != n:
        raise ValueError("schedule must have one start row per job")
    occupancy = [[] for _ in range(m)]
    makespan = 0
    for j in range(n):
        if not isinstance(starts[j], (list, tuple)) or len(starts[j]) != m:
            raise ValueError("schedule must contain every operation")
        previous_end = 0
        for o in range(m):
            start = _integer(starts[j][o], "operation start")
            if start < previous_end:
                raise ValueError("constructed schedule violates job precedence")
            end = start + proc[j][o]
            previous_end = end
            makespan = max(makespan, end)
            if proc[j][o] > 0:
                occupancy[machine[j][o]].append((start, end, j, o))
    for intervals in occupancy:
        intervals.sort()
        if any(right[0] < left[1] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("constructed schedule overlaps positive-duration operations")
    return makespan


def _dispatch(n, m, proc, machine, *, by_finish):
    next_op, job_end, machine_end = [0] * n, [0] * n, [0] * m
    remaining = [sum(row) for row in proc]
    starts = [[0] * m for _ in range(n)]
    for _ in range(n * m):
        candidates = []
        for j in range(n):
            o = next_op[j]
            if o == m:
                continue
            p, mc = proc[j][o], machine[j][o]
            start = max(job_end[j], machine_end[mc]) if p else job_end[j]
            key = start + p if by_finish else start
            candidates.append((key, -remaining[j], start, j, o))
        _, _, start, j, o = min(candidates)
        p, mc = proc[j][o], machine[j][o]
        starts[j][o] = start
        job_end[j] = start + p
        if p:
            machine_end[mc] = start + p
        remaining[j] -= p
        next_op[j] += 1
    return tuple(tuple(row) for row in starts)


@dataclass(frozen=True)
class TimeIndexedPlan:
    serial_horizon: int
    horizon: int
    windows: tuple[tuple[tuple[int, int], ...], ...]
    witness: tuple[tuple[int, ...], ...]
    witness_policy: str
    witness_verified: bool
    durations: tuple[tuple[int, ...], ...]
    tightened: bool

    def counts(self) -> dict[str, int]:
        durations = [p for row in self.durations for p in row]
        sizes = [latest - earliest + 1 for row in self.windows for earliest, latest in row]
        return {
            "operations": len(durations), "horizon": self.horizon,
            "timeindexed_binaries": sum(sizes),
            "timeindexed_capacity_terms": sum(p * count for p, count in zip(durations, sizes)),
            "serial_horizon": self.serial_horizon,
            "serial_timeindexed_binaries": sum(self.serial_horizon - p + 1 for p in durations),
            "serial_timeindexed_capacity_terms": sum(p * (self.serial_horizon - p + 1) for p in durations),
        }


def prepare_timeindexed(data: Mapping[str, Any], *, tighten: bool = True) -> TimeIndexedPlan:
    """Build verified feasible UB and safe inclusive operation start windows.

    For each operation, ES is its job's preceding processing sum and LS is UB
    minus its job's processing sum from this operation onward. Every schedule
    of makespan <= UB lies in these windows. Because UB has a verified witness,
    restricting the minimization model to this region preserves its optimal value.
    Integer durations admit an integral optimal schedule for each machine order.
    ``tighten=False`` exposes the original serial horizon/full windows for audits.
    """
    n, m, proc, machine = _data(data)
    serial_horizon = sum(sum(row) for row in proc)
    if tighten:
        candidates = []
        for by_finish, policy in ((False, "earliest_start_longest_remaining"),
                                  (True, "earliest_finish_longest_remaining")):
            starts = _dispatch(n, m, proc, machine, by_finish=by_finish)
            candidates.append((verify_schedule(data, starts), policy, starts))
        horizon, policy, witness = min(candidates)
    else:
        cursor, rows = 0, []
        for row in proc:
            starts = []
            for p in row:
                starts.append(cursor)
                cursor += p
            rows.append(tuple(starts))
        witness, policy = tuple(rows), "all_operations_serial"
        horizon = verify_schedule(data, witness)
    if horizon > serial_horizon:
        raise ValueError("constructed makespan exceeds the safe serial bound")
    windows = []
    for row in proc:
        prefix, suffix = 0, sum(row)
        window_row = []
        for p in row:
            earliest, latest = (prefix, horizon - suffix) if tighten else (0, horizon - p)
            if earliest > latest:
                raise ValueError("verified bound produced an empty operation window")
            window_row.append((earliest, latest))
            prefix += p
            suffix -= p
        windows.append(tuple(window_row))
    return TimeIndexedPlan(serial_horizon, horizon, tuple(windows), witness, policy, True,
                           proc, bool(tighten))
