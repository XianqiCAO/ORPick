"""Subprocess worker: reads one job as JSON on stdin, solves it, writes Observation JSON.

Run as:  python -m orpick.runners.worker
Input  : {"recipe": <name>, "instance": <dict>, "time_limit": <float>, "seed": <int>,
          "rlimit_cpu": <int|null>, "rlimit_as_mb": <int|null>}
Output : {"ok": true, "observation": <dict>}  or  {"ok": false, "error": "..."}

Isolation: the child optionally sets RLIMIT_CPU (hard CPU backstop) and RLIMIT_AS
(address-space cap, Linux-reliable) so a runaway solver cannot take down the driver.
"""
from __future__ import annotations

import json
import resource
import sys


def _apply_limits(rlimit_cpu, rlimit_as_mb):
    if rlimit_cpu:
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (int(rlimit_cpu), int(rlimit_cpu) + 2))
        except (ValueError, OSError):
            pass
    if rlimit_as_mb:
        try:
            b = int(rlimit_as_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (b, b))
        except (ValueError, OSError):
            pass


def main() -> int:
    job = json.loads(sys.stdin.read())
    _apply_limits(job.get("rlimit_cpu"), job.get("rlimit_as_mb"))
    from .execute import solve
    from .serialize import instance_from_dict, observation_to_dict
    import orpick.families  # noqa: F401  (register families)
    import orpick.recipes   # noqa: F401  (build the audited recipe catalog)
    from ..recipes.recipe import get_recipe
    try:
        recipe = get_recipe(job["recipe"])
        inst = instance_from_dict(job["instance"])
        obs = solve(recipe, inst, float(job["time_limit"]), int(job.get("seed", 0)))
        sys.stdout.write(json.dumps({"ok": True, "observation": observation_to_dict(obs)}))
        return 0
    except Exception as exc:  # report, never silently swallow
        sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1


if __name__ == "__main__":
    # ensure the package is importable when run as a module from the project root
    sys.exit(main())
