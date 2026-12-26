#!/usr/bin/env python3
"""Stage 1 Trajectory SFT LoRA trainer (standard PyTorch / CUDA FSDP or single-GPU).

Implements the exact Stage 1 post-training pipeline from Section 4 & Appendix C:
  - Strict zero-leak check against the 120-task evaluation split (condition_code, mother_id, source_sha256).
  - First-turn loss masking: honors both pre-masked trajectories (`step[0]["supervision"] is None`,
    present on 75 recovery trajectories in the shipped 350-trajectory corpus) and optional `mask_loss` flags.
  - Exact stratified balanced selection (`best_start_margin=0.5`, `max_per_condition=8`,
    `max_family_share=0.22`, `quality_recipe_select=true`) mapping the 852 eligible supervised turns
    in `TRAJECTORIES_SFT.jsonl.gz` to the exact 639 balanced turns (160 steps at global batch size 4).
  - Full Attention+MLP LoRA (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`,
    r=16, alpha=32, dropout=0.0) with concise rationale supervision (`supervise_reason=true`, default)
    or action-only ablation (`supervise_reason=false`).
  - Length-bucketed mini-batching with gradient checkpointing and bf16 mixed precision.

Verify exact 852 -> 639 turn selection & zero-leak checks without a GPU:
  python scripts/train_sft.py configs/sft_qwen35_9b.json --dry-run-plan

Single-GPU:
  python scripts/train_sft.py configs/sft_qwen35_9b.json

Multi-GPU FSDP (e.g. 4 GPUs):
  torchrun --nproc_per_node=4 scripts/train_sft.py configs/sft_qwen35_9b.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

DEFAULT_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
DEFAULT_SEED = 35109
DEFAULT_MAX_LENGTH = 24576
ACTION_PRIORITY = {"switch": 0, "submit": 1, "wait": 2, "read_data": 3, "start": 4}


def read_json(path: Path):
    return json.loads(path.read_bytes())


def file_hash(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def open_jsonl(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def norm_family(cond: dict) -> str:
    """Normalize problem family identifier across training and evaluation metadata."""
    for f in (cond.get("family"), cond.get("mother_id", "")):
        if not f:
            continue
        p = str(f).split("/")[0]
        for k, v in (
            ("CPMP", "cpmp"), ("cpmp", "cpmp"),
            ("sukp", "sukp"), ("SUKP", "sukp"),
            ("stprbh", "stprbh"), ("STPRBH", "stprbh"),
            ("hub", "hub"),
            ("robustswitch", "control"), ("control", "control"),
            ("gub", "gub"),
            ("clrp", "clrp"),
            ("mlclsp", "mlclsp"), ("MLCLSP", "mlclsp"),
            ("batch", "batch"),
            ("MWCS", "mwcs"), ("mwcs", "mwcs"),
            ("MMKP", "mmkp"), ("mmkp", "mmkp"),
            ("RKP", "rkp"), ("rkp", "rkp"),
            ("psplib", "rcpsp"), ("rcpsp", "rcpsp"),
            ("KPCG", "kpcg"), ("kpcg", "kpcg"),
            ("MRIP", "mrip"), ("mrip", "mrip"),
            ("TSP", "tsp"), ("tsp", "tsp"),
            ("bayani2024", "qsap"), ("qsap", "qsap"),
            ("delage2022", "cut"), ("cut", "cut"),
        ):
            if k in p:
                return v
    return str(cond.get("mother_id", "unknown")).split("/")[0]


def balanced_select(eligible: list, config: dict, seed: int = DEFAULT_SEED) -> list:
    """Stratified rebalancing: best-start filter -> per-condition cap -> per-family cap -> task quota.

    Each item in `eligible` is a tuple `(sort_key, record_dict, ...)`.
    With the V3.3 config (`best_start_margin=0.5`, `max_per_condition=8`, `max_family_share=0.22`,
    `quality_recipe_select=true`, `task_ratios=null`, `max_samples=null`), deterministically
    selects 639 verified decision turns from the 852 eligible turns in `TRAJECTORIES_SFT.jsonl.gz`.
    """
    max_per_cond = config.get("max_per_condition")
    max_fam_share = config.get("max_family_share")
    task_ratios = config.get("task_ratios")
    max_samples = config.get("max_samples")
    max_upsample = int(config.get("max_upsample", 2))

    # 0a. Optional parsimony-regularized utility filter
    parsimony_margin = config.get("parsimony_margin")
    if parsimony_margin is not None:
        pmargin = float(parsimony_margin)
        best_u_by_cond: dict[str, float] = {}
        for item in eligible:
            c = item[1]["condition"]
            u = float(item[1].get("utility", item[1].get("score", 0.0)))
            if c not in best_u_by_cond or u > best_u_by_cond[c]:
                best_u_by_cond[c] = u
        eligible = [
            item
            for item in eligible
            if float(item[1].get("utility", item[1].get("score", 0.0))) >= best_u_by_cond[item[1]["condition"]] - pmargin
        ]

    # 0b. Best-start filter: per condition, keep only `start` turns within `best_start_margin`
    # points of that condition's best trajectory utility; all non-start turns stay.
    best_start_margin = config.get("best_start_margin")
    if best_start_margin is not None:
        margin = float(best_start_margin)
        best_by_cond: dict[str, float] = {}
        for item in eligible:
            if item[1]["action"] == "start":
                c = item[1]["condition"]
                sc = float(item[1].get("utility", item[1].get("score", 0.0)))
                if c not in best_by_cond or sc > best_by_cond[c]:
                    best_by_cond[c] = sc
        eligible = [
            item
            for item in eligible
            if item[1]["action"] != "start"
            or float(item[1].get("utility", item[1].get("score", 0.0))) >= best_by_cond[item[1]["condition"]] - margin
        ]

    # 1. Per-condition cap with action-diverse (and optional recipe-diverse) round-robin
    quality_recipe = bool(config.get("quality_recipe_select", False))
    if max_per_cond is not None:
        by_cond = defaultdict(list)
        for item in eligible:
            by_cond[item[1]["condition"]].append(item)
        capped = []
        for _cond, items in sorted(by_cond.items()):
            by_act = defaultdict(list)
            for it in items:
                by_act[it[1]["action"]].append(it)
            for a in by_act:
                if quality_recipe:
                    by_rec = defaultdict(list)
                    for it in by_act[a]:
                        by_rec[it[1].get("t1_recipe") or "NONE"].append(it)
                    rec_order = sorted(
                        by_rec.keys(),
                        key=lambda r: (-max(x[1].get("utility", x[1].get("score", 0.0)) for x in by_rec[r]), r),
                    )
                    for r in rec_order:
                        by_rec[r].sort(key=lambda x: (-x[1].get("utility", x[1].get("score", 0.0)), x[0]))
                    rr = []
                    while True:
                        added = False
                        for r in rec_order:
                            if by_rec[r]:
                                rr.append(by_rec[r].pop(0))
                                added = True
                        if not added:
                            break
                    by_act[a] = rr
                else:
                    by_act[a].sort(key=lambda x: x[0])
            act_order = sorted(by_act.keys(), key=lambda a: ACTION_PRIORITY.get(a, 9))
            picked = []
            while len(picked) < max_per_cond:
                added = False
                for a in act_order:
                    if by_act[a] and len(picked) < max_per_cond:
                        picked.append(by_act[a].pop(0))
                        added = True
                if not added:
                    break
            capped.extend(picked)
        pool = capped
    else:
        pool = list(eligible)

    # 2. Per-family cap (prevents dominant families from crowding out scarce families)
    if max_fam_share is not None and pool:
        by_fam = defaultdict(list)
        for it in pool:
            by_fam[it[1]["family"]].append(it)
        total_now = len(pool)
        fam_cap = max(20, int(round(max_fam_share * total_now)))
        trimmed = []
        for _fam, items in sorted(by_fam.items()):
            if len(items) <= fam_cap:
                trimmed.extend(items)
                continue
            by_bucket = defaultdict(list)
            for it in items:
                by_bucket[(it[1]["task"], it[1]["action"])].append(it)
            for b in by_bucket:
                by_bucket[b].sort(key=lambda x: x[0])
            bucket_order = sorted(
                by_bucket.keys(),
                key=lambda b: (0 if b[0] == "F" else 1 if b[0] == "C" else 2, ACTION_PRIORITY.get(b[1], 9)),
            )
            picked = []
            while len(picked) < fam_cap:
                added = False
                for b in bucket_order:
                    if by_bucket[b] and len(picked) < fam_cap:
                        picked.append(by_bucket[b].pop(0))
                        added = True
                if not added:
                    break
            trimmed.extend(picked)
        pool = trimmed

    # 3. Optional stratified task ratio sampling / upsampling
    if task_ratios:
        by_task = defaultdict(list)
        for it in pool:
            by_task[it[1]["task"]].append(it)
        for t in by_task:
            by_fam_t = defaultdict(list)
            for it in by_task[t]:
                by_fam_t[it[1]["family"]].append(it)
            for f in by_fam_t:
                if quality_recipe:
                    by_act_f = defaultdict(list)
                    for it in by_fam_t[f]:
                        by_act_f[it[1]["action"]].append(it)
                    for a in by_act_f:
                        by_rec = defaultdict(list)
                        for it in by_act_f[a]:
                            by_rec[it[1].get("t1_recipe") or "NONE"].append(it)
                        rec_order = sorted(
                            by_rec.keys(),
                            key=lambda r: (-max(x[1].get("utility", x[1].get("score", 0.0)) for x in by_rec[r]), r),
                        )
                        for r in rec_order:
                            by_rec[r].sort(key=lambda x: (-x[1].get("utility", x[1].get("score", 0.0)), x[0]))
                        rr_a = []
                        while True:
                            added_r = False
                            for r in rec_order:
                                if by_rec[r]:
                                    rr_a.append(by_rec[r].pop(0))
                                    added_r = True
                            if not added_r:
                                break
                        by_act_f[a] = rr_a
                    act_rr_order = ["start", "switch", "submit", "wait", "read_data"]
                    extra_acts = sorted(a for a in by_act_f if a not in act_rr_order)
                    rr_f = []
                    while True:
                        added_a = False
                        for a in act_rr_order + extra_acts:
                            if by_act_f[a]:
                                rr_f.append(by_act_f[a].pop(0))
                                added_a = True
                        if not added_a:
                            break
                    by_fam_t[f] = rr_f
                else:
                    by_fam_t[f].sort(key=lambda x: (ACTION_PRIORITY.get(x[1]["action"], 9), x[0]))
            interleaved = []
            fams = sorted(by_fam_t.keys())
            while True:
                added = False
                for f in fams:
                    if by_fam_t[f]:
                        interleaved.append(by_fam_t[f].pop(0))
                        added = True
                if not added:
                    break
            by_task[t] = interleaved

        target_n = max_samples if max_samples is not None else len(pool)
        rsum = sum(task_ratios.get(t, 0.0) for t in by_task if by_task[t])
        chosen = []
        for t in sorted(by_task.keys()):
            avail = by_task[t]
            if not avail or task_ratios.get(t, 0.0) <= 0:
                continue
            want = max(1, int(round(target_n * task_ratios[t] / rsum)))
            cap_want = min(want, len(avail) * max_upsample)
            for i in range(cap_want):
                base_it = avail[i % len(avail)]
                dup_idx = i // len(avail)
                k = sha256(f"{seed}:bal:{dup_idx}:{base_it[0]}".encode()).hexdigest()
                chosen.append((k, *base_it[1:]))
        if max_samples is not None and len(chosen) < max_samples:
            used_keys = {x[0] for x in chosen}
            extras = [x for x in pool if sha256(f"{seed}:bal:0:{x[0]}".encode()).hexdigest() not in used_keys]
            extras.sort(key=lambda x: x[0])
            for x in extras[: max_samples - len(chosen)]:
                k = sha256(f"{seed}:bal:extra:{x[0]}".encode()).hexdigest()
                chosen.append((k, *x[1:]))
        chosen.sort(key=lambda x: x[0])
        if max_samples is not None and len(chosen) > max_samples:
            chosen = chosen[:max_samples]
        return chosen

    pool.sort(key=lambda x: x[0])
    if max_samples is not None and len(pool) > max_samples:
        pool = pool[:max_samples]
    return pool


def format_turn(tokenizer, step: dict, supervise_reason: bool, reason_field: str):
    """Format a multi-turn trajectory step into (prompt_ids, target_ids)."""
    target = step["supervision"]
    tmpl_kwargs = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": True}
    try:
        prompt = tokenizer.apply_chat_template(step["messages"], **tmpl_kwargs)
    except TypeError:
        prompt = tokenizer.apply_chat_template(step["messages"], tokenize=False, add_generation_prompt=True)
    if not prompt.rstrip().endswith("<think>"):
        prompt = prompt + "<think>\n"
    reason_text = target.get(reason_field) or target["evidence_reason"]
    reason = reason_text + "\n</think>\n\n"
    action = json.dumps(target["action"], ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    reason_ids = tokenizer.encode(reason, add_special_tokens=False)
    action_ids = tokenizer.encode(action, add_special_tokens=False) + [tokenizer.eos_token_id]
    if supervise_reason:
        return prefix, reason_ids + action_ids
    return prefix + reason_ids, action_ids


def select_sft_records(
    dataset_path: Path,
    official_codes: set[str],
    official_mothers: set[str],
    official_sources: set[str],
    config: dict,
    *,
    tokenizer=None,
):
    """Load, leak-check, optionally tokenize/length-filter, and apply balanced selection.

    When `tokenizer is None`, performs pure-Python metadata selection (used by `--dry-run-plan`
    and unit tests without requiring GPU/transformers).
    """
    supervise_reason = bool(config.get("supervise_reason", True))
    reason_field = str(config.get("reason_field", "natural_reason"))
    respect_first_turn_mask = bool(config.get("respect_first_turn_mask", True))
    max_length = int(config.get("max_length", DEFAULT_MAX_LENGTH))
    seed = int(config.get("seed", DEFAULT_SEED))
    turn_penalty = float(config.get("turn_penalty", 0.0))

    eligible = []
    skipped_long = 0
    first_turn_masked = 0
    explicit_mask_skipped = 0
    n_trajectories = 0

    with open_jsonl(dataset_path) as stream:
        for line in stream:
            if not line.strip():
                continue
            n_trajectories += 1
            traj = json.loads(line)
            cond = traj["condition"]
            code = cond["condition_code"]
            if (
                code in official_codes
                or cond.get("mother_id") in official_mothers
                or cond.get("source_sha256") in official_sources
            ):
                raise ValueError(f"Leakage detected: training trajectory {code} overlaps evaluation split")

            steps = traj.get("steps") or []
            if steps and steps[0].get("supervision") is None:
                first_turn_masked += 1

            t1_recipe = next(
                (
                    (st.get("execution") or {}).get("recipe_id") or (st.get("execution") or {}).get("method_id")
                    for st in steps
                    if (st.get("execution") or {}).get("recipe_id") or (st.get("execution") or {}).get("method_id")
                ),
                "NONE",
            )
            traj_score = float((traj.get("terminal") or {}).get("score") or 0.0)
            n_turns = len(steps)
            traj_utility = traj_score - turn_penalty * n_turns
            fam = norm_family(cond)
            task = cond["task"]

            for step in steps:
                sup = step.get("supervision")
                if sup is None or not sup.get("action"):
                    continue
                if respect_first_turn_mask and sup.get("mask_loss", False):
                    explicit_mask_skipped += 1
                    continue
                if tokenizer is not None:
                    prompt_ids, target_ids = format_turn(tokenizer, step, supervise_reason, reason_field)
                    n_tok = len(prompt_ids) + len(target_ids)
                    if n_tok > max_length:
                        skipped_long += 1
                        continue
                else:
                    prompt_ids, target_ids, n_tok = [], [], 0

                raw_key = f"{seed}:{traj['trajectory_id']}:{step['index']}"
                sort_key = sha256(raw_key.encode()).hexdigest()
                meta = {
                    "key": f"{traj['trajectory_id']}:t{step['index']}",
                    "trajectory_id": traj["trajectory_id"],
                    "turn": step["index"],
                    "condition": code,
                    "family": fam,
                    "task": task,
                    "action": sup["action"].get("action"),
                    "t1_recipe": t1_recipe,
                    "score": traj_score,
                    "n_turns": n_turns,
                    "utility": traj_utility,
                    "tokens": n_tok,
                }
                eligible.append((sort_key, meta, prompt_ids, target_ids))

    selected = balanced_select(eligible, config, seed=seed)
    stats = {
        "trajectories": n_trajectories,
        "raw_eligible_turns": len(eligible),
        "selected_turns": len(selected),
        "unique_conditions": len({s[1]["condition"] for s in selected}),
        "first_turn_masked_trajectories": first_turn_masked,
        "explicit_mask_turns_skipped": explicit_mask_skipped,
        "too_long_skipped": skipped_long,
        "by_task": dict(Counter(s[1]["task"] for s in selected)),
        "by_action": dict(Counter(s[1]["action"] for s in selected)),
        "by_family": dict(Counter(s[1]["family"] for s in selected).most_common()),
    }
    return selected, stats


def load_base_model(model_name_or_path: str, meta_only: bool = False):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        from transformers import Qwen3_5ForConditionalGeneration
    except ImportError:
        Qwen3_5ForConditionalGeneration = None

    hf_cfg = AutoConfig.from_pretrained(model_name_or_path)
    archs = getattr(hf_cfg, "architectures", None) or []
    cls = (
        Qwen3_5ForConditionalGeneration
        if (Qwen3_5ForConditionalGeneration is not None and any("Qwen3_5" in a for a in archs))
        else AutoModelForCausalLM
    )
    if meta_only:
        if hasattr(hf_cfg, "_attn_implementation"):
            hf_cfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            return cls(hf_cfg) if cls is Qwen3_5ForConditionalGeneration else cls.from_config(hf_cfg)
    return cls.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )


def build_length_bucketed_schedule(samples: list, epochs: int, world_size: int, seed: int):
    schedule = []
    for ep in range(epochs):
        ep_items = sorted(samples, key=lambda item: (len(item[2]) + len(item[3]), item[0]))
        rem = len(ep_items) % world_size
        if rem != 0:
            ep_items.extend(ep_items[: world_size - rem])
        buckets = [ep_items[i : i + world_size] for i in range(0, len(ep_items), world_size)]
        buckets.sort(key=lambda b: sha256(f"{seed}:ep{ep}:{b[0][0]}".encode()).hexdigest())
        for b in buckets:
            schedule.extend(b)
    return schedule


def find_decoder_layer_cls(model):
    for mod in model.modules():
        if "DecoderLayer" in type(mod).__name__:
            return type(mod)
    raise RuntimeError("Could not locate DecoderLayer class for FSDP wrapping")


def main():
    parser = argparse.ArgumentParser(description="Stage 1 Trajectory SFT LoRA trainer")
    parser.add_argument("config", type=Path, help="Path to Stage 1 SFT JSON config")
    parser.add_argument(
        "--dry-run-plan",
        action="store_true",
        help="Verify zero-leak split and exact balanced turn selection without loading model weights",
    )
    args = parser.parse_args()
    config = read_json(args.config)

    official_rows = read_json(Path(config["eval_membership"]))["rows"]
    official_codes = {r["condition_code"] for r in official_rows}
    official_mothers = {r["mother_id"] for r in official_rows}
    official_sources = {r["source_sha256"] for r in official_rows}

    if args.dry_run_plan:
        _samples, stats = select_sft_records(
            dataset_path=Path(config["dataset"]),
            official_codes=official_codes,
            official_mothers=official_mothers,
            official_sources=official_sources,
            config=config,
            tokenizer=None,
        )
        world_size = int(os.environ.get("WORLD_SIZE", "4"))
        grad_accum = int(config.get("grad_accum", 1))
        epochs = int(config.get("epochs", 1))
        rem = stats["selected_turns"] % world_size
        scheduled = stats["selected_turns"] + ((world_size - rem) if rem else 0)
        plan = {
            "variant": config.get("variant", "stage1_sft"),
            "base_model": config["base_model"],
            "lora_r": int(config.get("lora_r", 16)),
            "lora_alpha": int(config.get("lora_alpha", 32)),
            "lora_targets": list(config.get("lora_targets") or DEFAULT_LORA_TARGETS),
            "scheduled_turns_per_epoch_4gpu": scheduled,
            "optimizer_steps_4gpu": math.ceil((scheduled * epochs) / (world_size * grad_accum)),
            **stats,
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return

    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import (
        FullStateDictConfig,
        FullyShardedDataParallel as FSDP,
        MixedPrecision,
        ShardingStrategy,
        StateDictType,
    )
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
        rank = dist.get_rank()
    else:
        rank = 0

    try:
        output = Path(config["output_dir"])
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()

        seed = int(config.get("seed", DEFAULT_SEED))
        torch.manual_seed(seed + rank)
        if use_cuda:
            torch.cuda.manual_seed_all(seed + rank)

        base_model_id = config["base_model"]
        tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        samples, stats = select_sft_records(
            dataset_path=Path(config["dataset"]),
            official_codes=official_codes,
            official_mothers=official_mothers,
            official_sources=official_sources,
            config=config,
            tokenizer=tokenizer,
        )
        epochs = int(config.get("epochs", 1))
        grad_accum = int(config.get("grad_accum", 1))
        lr = float(config.get("lr", 8e-5))
        lora_r = int(config.get("lora_r", 16))
        lora_alpha = int(config.get("lora_alpha", 32))
        lora_targets = list(config.get("lora_targets") or DEFAULT_LORA_TARGETS)

        schedule = build_length_bucketed_schedule(samples, epochs, world_size, seed)
        total_rounds = len(schedule) // world_size
        total_opt_steps = math.ceil(total_rounds / grad_accum)

        if rank == 0:
            plan = {
                "variant": config.get("variant", "stage1_sft"),
                "base_model": base_model_id,
                **stats,
                "scheduled_turns": len(schedule),
                "world_size": world_size,
                "global_batch_size": world_size * grad_accum,
                "total_optimizer_steps": total_opt_steps,
                "lr": lr,
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "lora_targets": lora_targets,
                "supervise_reason": bool(config.get("supervise_reason", True)),
                "respect_first_turn_mask": bool(config.get("respect_first_turn_mask", True)),
                "selection_config": {
                    k: config.get(k)
                    for k in (
                        "best_start_margin",
                        "max_per_condition",
                        "max_family_share",
                        "task_ratios",
                        "max_samples",
                        "max_upsample",
                        "quality_recipe_select",
                    )
                },
            }
            (output / "TRAIN_PLAN.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
            print("TRAIN_PLAN:", json.dumps(plan), flush=True)

        use_fsdp = world_size > 1 and use_cuda
        base = load_base_model(base_model_id, meta_only=(use_fsdp and rank != 0))
        peft_model = get_peft_model(
            base,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                target_modules=lora_targets,
                bias="none",
                init_lora_weights=(not use_fsdp or rank == 0),
            ),
        )
        for p in peft_model.parameters():
            if p.dtype != torch.bfloat16:
                p.data = p.data.to(torch.bfloat16)
        peft_model.enable_input_require_grads()
        peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        if use_fsdp:
            decoder_cls = find_decoder_layer_cls(peft_model)
            mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16)
            model = FSDP(
                peft_model,
                auto_wrap_policy=lambda m, recurse, nonwrapped_numel, **kw: recurse or isinstance(m, decoder_cls),
                mixed_precision=mp,
                sharding_strategy=ShardingStrategy.FULL_SHARD,
                device_id=device,
                use_orig_params=True,
                limit_all_gathers=True,
                sync_module_states=True,
                param_init_fn=(lambda m: m.to_empty(device=device, recurse=False)) if rank != 0 else None,
            )
        else:
            model = peft_model.to(device)

        model.train()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        warmup = max(1, int(0.05 * total_opt_steps))

        def lr_lambda(step_idx: int) -> float:
            if step_idx < warmup:
                return float(step_idx + 1) / float(warmup)
            prog = (step_idx - warmup) / max(1, total_opt_steps - warmup)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        optimizer.zero_grad(set_to_none=True)
        accum_loss, accum_count, opt_step = 0.0, 0, 0
        t_step = time.monotonic()

        for rnd in range(total_rounds):
            batch = schedule[rnd * world_size : (rnd + 1) * world_size]
            _key, _meta, prompt, target = batch[rank]
            ids = torch.tensor([prompt + target], dtype=torch.long, device=device)
            is_sync = (accum_count + 1 == grad_accum) or (rnd + 1 == total_rounds)
            sync_ctx = model.no_sync() if (use_fsdp and not is_sync) else contextlib.nullcontext()
            with sync_ctx:
                out = model(input_ids=ids, use_cache=False, logits_to_keep=len(target) + 1)
                loss = torch.nn.functional.cross_entropy(out.logits[0, :-1].float(), ids[0, -len(target) :])
                (loss / grad_accum).backward()
            accum_loss += float(loss.detach().cpu())
            accum_count += 1
            del loss, out, ids

            if is_sync:
                norm = float(model.clip_grad_norm_(1.0)) if use_fsdp else float(
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if rank == 0:
                    rec = {
                        "opt_step": opt_step,
                        "loss": round(accum_loss / accum_count, 5),
                        "grad_norm": round(norm, 5),
                        "lr": scheduler.get_last_lr()[0],
                        "time_s": round(time.monotonic() - t_step, 2),
                    }
                    print(json.dumps(rec), flush=True)
                accum_loss, accum_count = 0.0, 0
                t_step = time.monotonic()

        final_dir = output / f"step-{opt_step}"
        if use_fsdp:
            save_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_cfg):
                sd = model.state_dict()
            if rank == 0:
                final_dir.mkdir(parents=True, exist_ok=True)
                model.module.save_pretrained(final_dir, state_dict=sd, safe_serialization=True)
        elif rank == 0:
            final_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(final_dir, safe_serialization=True)
        if rank == 0:
            print(f"SFT_COMPLETE: {final_dir}", flush=True)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
