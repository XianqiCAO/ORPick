#!/usr/bin/env python3
"""Stage 2 Tree GRPO: episode reward shaping (Eq. 2 / Appendix C) and exact 2-level Tree Advantage builder.

Given Stage-1 root rollouts (`root_episodes.json`) and Stage-2 exact-state mid-run branch rollouts
(`branch_episodes.json`), computes:
  1. Certification reward shaping r_C (Appendix C) alongside exact F-AUC and Q scores.
  2. Exact 2-level Tree GRPO advantages decoupling Turn-0 recipe selection from mid-run switch/wait/submit
     decisions (or trajectory-level Flat GRPO when `--flat-grpo` is passed).
  3. Training sample JSON ready for `scripts/train_tree_grpo.py`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


def quality_score(objective, target: float, sense: str) -> float:
    if type(objective) not in (int, float) or not math.isfinite(objective):
        return 0.0
    if (sense == "min" and objective <= target) or (sense == "max" and objective >= target):
        return 100.0
    if objective == 0 or target == 0 or (objective < 0) != (target < 0):
        return 0.0
    return max(0.0, 100.0 * (1.0 - abs(objective - target) / max(abs(objective), abs(target))))


def compute_episode_reward(ep: dict, q_refs: dict, dense_c_reward: bool = True) -> float:
    """Compute shaped RL episode reward r_C for C tasks and exact ORPick score for F/Q."""
    if not ep.get("accepted"):
        return -10.0
    task = ep["task"]
    if task == "C" and dense_c_reward:
        n_turns = len(ep.get("turns") or [])
        if ep.get("task_success"):
            return max(85.0, 100.0 - 2.0 * max(0, n_turns - 2))
        if ep.get("reason") == "model_delivery":
            return -15.0  # Premature uncertified submission
        gap_check = ep.get("gap_check") or {}
        rel_gap = gap_check.get("relative_gap")
        if type(rel_gap) in (int, float) and math.isfinite(rel_gap) and rel_gap >= 0.0:
            progress = 8.0 + 22.0 / (1.0 + 2.0 * float(rel_gap))
            turn_pen = min(6.0, 0.5 * max(0, n_turns - 4))
            return progress - turn_pen
        return -10.0  # No valid dual bound at deadline
    if not ep.get("task_success"):
        return 0.0
    if task == "C":
        return 100.0
    if task == "F":
        deliv = ep.get("delivered_s")
        budget = float(ep["budget_s"])
        if deliv is None or budget <= 0:
            return 0.0
        return max(0.0, min(100.0, 100.0 * (1.0 - float(deliv) / budget)))
    if task == "Q":
        ref = q_refs.get(ep["condition_code"])
        if not ref:
            return 50.0
        return quality_score(ep.get("objective"), float(ref["target"]), ref["sense"])
    return 0.0


def build_tree_dataset(
    root_eps: list[dict],
    branch_eps: list[dict],
    q_refs: dict,
    *,
    min_std: float = 5.0,
    min_range: float = 2.0,
    exact_state_only: bool = True,
    dense_c_reward: bool = True,
    balance_task_weights: bool = True,
    task_target_shares: dict[str, float] | None = None,
    flat_all_turns: bool = False,
) -> tuple[list[dict], dict]:
    """Compute exact 2-level Tree GRPO advantages (or Flat GRPO when `flat_all_turns=True`)."""
    q_refs = {k: dict(v) for k, v in q_refs.items()}
    for ep in root_eps + branch_eps:
        if ep.get("task") != "Q" or not ep.get("accepted") or not ep.get("task_success"):
            continue
        obj, sense, code = ep.get("objective"), ep.get("objective_sense"), ep["condition_code"]
        if sense in ("min", "max") and type(obj) in (int, float) and math.isfinite(obj):
            cur = q_refs.get(code)
            if cur is None:
                q_refs[code] = {"target": float(obj), "sense": sense}
            elif (sense == "min" and obj < cur["target"]) or (sense == "max" and obj > cur["target"]):
                cur["target"] = float(obj)

    root_by_id = {ep["episode_id"]: ep for ep in root_eps}
    for ep in root_eps + branch_eps:
        ep["reward"] = round(compute_episode_reward(ep, q_refs, dense_c_reward=dense_c_reward), 4)

    branch_groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for bep in branch_eps:
        branch_groups[(bep["parent_episode_id"], int(bep["branch_turn"]))].append(bep)

    train_samples: list[dict] = []
    parent_subtree_values: dict[str, float] = {}
    branch_groups_active = 0
    root_groups_active = 0

    # Level 2: Mid-run exact-state branch groups at frozen state x_t
    if not flat_all_turns:
        for (parent_id, b_turn), children in sorted(branch_groups.items()):
            parent_ep = root_by_id.get(parent_id)
            if parent_ep is None:
                continue
            parent_turn = next((t for t in parent_ep.get("turns", []) if int(t["turn_idx"]) == b_turn), None)
            if parent_turn is None or not parent_turn.get("prompt_token_ids") or not parent_turn.get("completion_token_ids"):
                continue

            r_parent = float(parent_ep["reward"])
            all_r = [r_parent] + [float(c["reward"]) for c in children]
            parent_subtree_values[parent_id] = sum(all_r) / len(all_r)

            if max(all_r) - min(all_r) < min_range:
                continue
            branch_groups_active += 1
            mean_r = sum(all_r) / len(all_r)
            std_r = max(math.sqrt(sum((x - mean_r) ** 2 for x in all_r) / len(all_r)), min_std)

            adv_p = max(-2.5, min(2.5, (r_parent - mean_r) / std_r))
            if abs(adv_p) >= 0.05:
                train_samples.append(
                    {
                        "sample_id": f"{parent_id}:b{b_turn}:parent",
                        "condition_code": parent_ep["condition_code"],
                        "task": parent_ep["task"],
                        "family": parent_ep.get("family"),
                        "node_type": "branch_t",
                        "action": parent_turn.get("raw_action") or "other",
                        "prompt_token_ids": parent_turn["prompt_token_ids"],
                        "completion_token_ids": parent_turn["completion_token_ids"],
                        "advantage": round(adv_p, 5),
                        "weight": 1.0,
                        "reward": r_parent,
                    }
                )

            for c in children:
                r_c = float(c["reward"])
                adv_c = max(-2.5, min(2.5, (r_c - mean_r) / std_r))
                if abs(adv_c) < 0.05:
                    continue
                for t in c.get("turns", []):
                    ti = int(t["turn_idx"])
                    if ti < b_turn or (exact_state_only and ti != b_turn):
                        continue
                    if not t.get("prompt_token_ids") or not t.get("completion_token_ids"):
                        continue
                    train_samples.append(
                        {
                            "sample_id": f"{c['episode_id']}:t{ti}",
                            "condition_code": c["condition_code"],
                            "task": c["task"],
                            "family": c.get("family"),
                            "node_type": "branch_t" if ti == b_turn else "branch_cont",
                            "action": t.get("raw_action") or "other",
                            "prompt_token_ids": t["prompt_token_ids"],
                            "completion_token_ids": t["completion_token_ids"],
                            "advantage": round(adv_c, 5),
                            "weight": 1.0 if ti == b_turn else 0.3,
                            "reward": r_c,
                        }
                    )

    # Level 1: Root-level Turn-0 groups (using subtree value backup when branched)
    root_by_cond: dict[str, list[dict]] = defaultdict(list)
    for ep in root_eps:
        root_by_cond[ep["condition_code"]].append(ep)

    for _code, eps in sorted(root_by_cond.items()):
        if len(eps) < 2:
            continue
        vals = [float(parent_subtree_values.get(ep["episode_id"], ep["reward"])) for ep in eps]
        if max(vals) - min(vals) < min_range:
            continue
        root_groups_active += 1
        mean_v = sum(vals) / len(vals)
        std_v = max(math.sqrt(sum((x - mean_v) ** 2 for x in vals) / len(vals)), min_std)

        for ep, v in zip(eps, vals):
            adv_0 = max(-2.5, min(2.5, (v - mean_v) / std_v))
            if abs(adv_0) < 0.05:
                continue
            turns = ep.get("turns") or []
            if flat_all_turns:
                credited = [(int(t["turn_idx"]), t, 1.0) for t in turns]
            else:
                credited = []
                if turns:
                    credited.append((0, turns[0], 1.0))
                    if (
                        turns[0].get("raw_action") == "read_data"
                        and len(turns) > 1
                        and turns[1].get("raw_action") == "start"
                    ):
                        credited.append((1, turns[1], 1.0))
            for ti, t, w in credited:
                if not t.get("prompt_token_ids") or not t.get("completion_token_ids"):
                    continue
                train_samples.append(
                    {
                        "sample_id": f"{ep['episode_id']}:root_t{ti}",
                        "condition_code": ep["condition_code"],
                        "task": ep["task"],
                        "family": ep.get("family"),
                        "node_type": "root_t0" if ti == 0 else "flat_turn",
                        "action": t.get("raw_action") or "other",
                        "prompt_token_ids": t["prompt_token_ids"],
                        "completion_token_ids": t["completion_token_ids"],
                        "advantage": round(adv_0, 5),
                        "weight": w,
                        "reward": float(ep["reward"]),
                    }
                )

    if balance_task_weights and train_samples:
        target_shares = task_target_shares or {"F": 0.45, "Q": 0.43, "C": 0.12}
        w_by_task: dict[str, float] = defaultdict(float)
        for s in train_samples:
            w_by_task[s["task"]] += float(s["weight"])
        total_w = sum(w_by_task.values())
        if total_w > 0:
            active_t = [t for t, w in w_by_task.items() if w > 0]
            t_norm = sum(target_shares.get(t, 1.0 / len(active_t)) for t in active_t)
            mult = {}
            for t in active_t:
                desired = target_shares.get(t, 1.0 / len(active_t)) / t_norm
                actual = w_by_task[t] / total_w
                mult[t] = max(0.4, min(2.5, desired / actual))
            for s in train_samples:
                s["weight"] = round(float(s["weight"]) * mult.get(s["task"], 1.0), 4)

    stats = {
        "n_root_episodes": len(root_eps),
        "n_branch_episodes": len(branch_eps),
        "root_groups_active": root_groups_active,
        "branch_groups_active": branch_groups_active,
        "n_train_samples": len(train_samples),
        "dense_c_reward": dense_c_reward,
        "balance_task_weights": balance_task_weights,
        "flat_all_turns": flat_all_turns,
    }
    return train_samples, stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root-episodes", type=Path, required=True)
    ap.add_argument("--branch-episodes", type=Path, default=None)
    ap.add_argument("--q-refs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--no-dense-c-reward", action="store_true", help="Disable certification reward shaping r_C")
    ap.add_argument(
        "--no-balance-task-weights",
        action="store_true",
        help="Disable bounded inverse-frequency task weighting (default F=0.45, Q=0.43, C=0.12)",
    )
    ap.add_argument(
        "--task-weights",
        type=str,
        default="0.45,0.43,0.12",
        help="Comma-separated F,Q,C target gradient shares (clipped to [0.4, 2.5])",
    )
    ap.add_argument("--flat-grpo", action="store_true", help="Use trajectory-level Flat GRPO instead of 2-level Tree GRPO")
    args = ap.parse_args()

    root_eps = json.loads(args.root_episodes.read_bytes())
    branch_eps = json.loads(args.branch_episodes.read_bytes()) if (args.branch_episodes and args.branch_episodes.is_file()) else []
    q_refs = json.loads(args.q_refs.read_bytes())
    if "q_refs" in q_refs:
        q_refs = q_refs["q_refs"]

    fw, qw, cw = [float(x) for x in args.task_weights.split(",")]
    samples, stats = build_tree_dataset(
        root_eps,
        branch_eps,
        q_refs,
        dense_c_reward=not args.no_dense_c_reward,
        balance_task_weights=not args.no_balance_task_weights,
        task_target_shares={"F": fw, "Q": qw, "C": cw},
        flat_all_turns=args.flat_grpo,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("TREE_DATASET_BUILT:", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
