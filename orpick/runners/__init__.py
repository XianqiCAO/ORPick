"""Runner API: `run_recipe` executes a recipe on an instance, in-process or isolated.

Isolated mode spawns `python -m orpick.runners.worker` with a hard wall-clock kill
(time_limit + grace) as a backstop beyond the solver's own limit, plus optional
RLIMIT_CPU / RLIMIT_AS inside the child. On a crash/timeout kill the observation is a
clean ExitStatus.ERROR/TIMEOUT with the elapsed time (never a silent success).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from ..core.types import ErrorType, ExitStatus, Instance, Observation, Solution
from ..recipes.recipe import Recipe
from .execute import solve
from .serialize import instance_to_dict, observation_from_dict

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_recipe(recipe: Recipe, inst: Instance, time_limit: float, seed: int = 0,
               isolated: bool = False, memory_mb: Optional[int] = None,
               grace: float = 10.0) -> Observation:
    if not isolated:
        return solve(recipe, inst, time_limit, seed)
    return _run_isolated(recipe, inst, time_limit, seed, memory_mb, grace)


def _run_isolated(recipe: Recipe, inst: Instance, time_limit: float, seed: int,
                  memory_mb: Optional[int], grace: float) -> Observation:
    job = {
        "recipe": recipe.name, "instance": instance_to_dict(inst),
        "time_limit": time_limit, "seed": seed,
        "rlimit_cpu": int(time_limit + grace),
        "rlimit_as_mb": int(memory_mb) if memory_mb else None,
    }
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, "-m", "orpick.runners.worker"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=env, cwd=str(_PROJECT_ROOT), start_new_session=True,
    )
    try:
        out, err = proc.communicate(input=json.dumps(job).encode(), timeout=time_limit + grace)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.communicate()
        t = time.perf_counter() - t0
        return _degraded(ExitStatus.TIMEOUT, ErrorType.TIMEOUT, t)
    t = time.perf_counter() - t0
    if proc.returncode != 0 and not out:
        return _degraded(ExitStatus.ERROR, ErrorType.RUNTIME, t,
                         detail=err.decode(errors="replace")[:300])
    try:
        payload = json.loads(out.decode())
    except Exception:
        return _degraded(ExitStatus.ERROR, ErrorType.RUNTIME, t,
                         detail=err.decode(errors="replace")[:300])
    if not payload.get("ok"):
        return _degraded(ExitStatus.ERROR, ErrorType.RUNTIME, t,
                         detail=payload.get("error", ""))
    return observation_from_dict(payload["observation"])


def _degraded(status: ExitStatus, err: ErrorType, t: float, detail: str = "") -> Observation:
    return Observation(z=None, g=None, t=t, m=0.0, c=0.0, e=err, certificate={},
                       status=status, solution=Solution(status=status),
                       events=[], raw={"detail": detail})
