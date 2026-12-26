#!/usr/bin/env python3
"""Aggregate 3-trial ORPick results and run 20,000-resample paired bootstrap significance tests.

Computes:
  - Overall 120-task mean ± across-trial std
  - Per-requirement scores (F / Q / C)
  - Seen-family (99 tasks) vs Held-out-family (21 tasks: cutting optimization + QSAP)
  - Robustness macro-averages (equal-requirement F/Q/C mean & 13-family equal-weight mean)
  - Optional paired bootstrap comparison (mean delta, 95% CI, win/loss/tie, two-sided p-value)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

UNSEEN_FAMILIES = {"cut", "qsap"}


def load_trial_scores(paths: list[Path]) -> list[dict[str, dict]]:
    trials = []
    for p in paths:
        data = json.loads(p.read_bytes())
        eps = data["episodes"] if isinstance(data, dict) and "episodes" in data else data
        by_code = {}
        for e in eps:
            if e.get("score") is not None:
                by_code[e["condition_code"]] = e
        trials.append(by_code)
    return trials


def summarize_trials(trials: list[dict[str, dict]]) -> dict:
    codes = sorted(set().union(*(t.keys() for t in trials)))
    per_cond = {}
    for c in codes:
        vals = [float(t[c]["score"]) for t in trials if c in t]
        meta = next(t[c] for t in trials if c in t)
        per_cond[c] = {
            "mean": sum(vals) / len(vals),
            "task": meta["task"],
            "family": meta["family"],
            "unseen": meta["family"] in UNSEEN_FAMILIES,
        }

    def avg(subset):
        return sum(per_cond[c]["mean"] for c in subset) / len(subset) if subset else float("nan")

    trial_means = [sum(float(t[c]["score"]) for c in codes if c in t) / max(1, sum(1 for c in codes if c in t)) for t in trials]
    overall = sum(trial_means) / len(trial_means)
    trial_std = (
        math.sqrt(sum((x - overall) ** 2 for x in trial_means) / (len(trial_means) - 1))
        if len(trial_means) > 1
        else 0.0
    )

    f_codes = [c for c in codes if per_cond[c]["task"] == "F"]
    q_codes = [c for c in codes if per_cond[c]["task"] == "Q"]
    c_codes = [c for c in codes if per_cond[c]["task"] == "C"]
    seen_codes = [c for c in codes if not per_cond[c]["unseen"]]
    unseen_codes = [c for c in codes if per_cond[c]["unseen"]]

    by_fam = defaultdict(list)
    for c in codes:
        by_fam[per_cond[c]["family"]].append(per_cond[c]["mean"])
    fam_macro = sum(sum(v) / len(v) for v in by_fam.values()) / max(1, len(by_fam))
    eq_req = (avg(f_codes) + avg(q_codes) + avg(c_codes)) / 3.0

    return {
        "n_tasks": len(codes),
        "n_trials": len(trials),
        "overall": round(overall, 2),
        "trial_std": round(trial_std, 2),
        "F": round(avg(f_codes), 2),
        "Q": round(avg(q_codes), 2),
        "C": round(avg(c_codes), 2),
        "seen": round(avg(seen_codes), 2),
        "held_out": round(avg(unseen_codes), 2),
        "equal_req_macro": round(eq_req, 2),
        "family_macro": round(fam_macro, 2),
        "per_cond": {c: per_cond[c]["mean"] for c in codes},
    }


def paired_bootstrap(a_scores: dict[str, float], b_scores: dict[str, float], n_resamples: int = 20000, seed: int = 2026) -> dict:
    codes = sorted(set(a_scores) & set(b_scores))
    diffs = [a_scores[c] - b_scores[c] for c in codes]
    n = len(diffs)
    mean_d = sum(diffs) / n
    wins = sum(1 for d in diffs if d > 1e-9)
    losses = sum(1 for d in diffs if d < -1e-9)
    ties = n - wins - losses

    rng = random.Random(seed)
    boot = []
    for _ in range(n_resamples):
        boot.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    boot.sort()
    lo = boot[int(0.025 * n_resamples)]
    hi = boot[int(0.975 * n_resamples)]
    p_le = sum(1 for x in boot if x <= 0.0) / n_resamples
    p_ge = sum(1 for x in boot if x >= 0.0) / n_resamples
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "n_paired": n,
        "delta": round(mean_d, 2),
        "ci95": [round(lo, 2), round(hi, 2)],
        "wlt": f"{wins}/{losses}/{ties}",
        "p_value": round(p_val, 5),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system-a", type=Path, nargs="+", required=True, help="One or more trial RESULTS.json for System A")
    ap.add_argument("--system-b", type=Path, nargs="*", default=None, help="Optional trial RESULTS.json for System B")
    ap.add_argument("--resamples", type=int, default=20000)
    args = ap.parse_args()

    sum_a = summarize_trials(load_trial_scores(args.system_a))
    out = {"system_a": {k: v for k, v in sum_a.items() if k != "per_cond"}}
    if args.system_b:
        sum_b = summarize_trials(load_trial_scores(args.system_b))
        out["system_b"] = {k: v for k, v in sum_b.items() if k != "per_cond"}
        out["paired_bootstrap_a_minus_b"] = paired_bootstrap(sum_a["per_cond"], sum_b["per_cond"], args.resamples)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
