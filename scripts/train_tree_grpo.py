#!/usr/bin/env python3
"""Stage 2 Tree GRPO (DAPO-clipped) LoRA trainer (standard PyTorch / CUDA DDP, FSDP, or single-GPU).

Implements the online Stage 2 RL objective from Section 4 & Appendix C:
  - Frozen Stage-1 SFT merged model as reference policy pi_ref via `disable_adapter()` (zero extra VRAM).
  - Exact token-level log-probability computation over rollout `prompt_token_ids + completion_token_ids`
    within a 28,672-token context window (retaining 100% of V3.3R1 trajectories with zero length drops;
    set `max_length: null` to disable the length guard entirely).
  - Full Attention+MLP LoRA (`r=16`, `alpha=32`, `dropout=0.0`), DAPO asymmetric clipping
    (`eps_low=0.20`, `eps_high=0.28`), Schulman non-negative KL (`kl_beta=0.06`),
    and exact global token-weighted gradient normalization across ranks.

Single-GPU:
  python scripts/train_tree_grpo.py configs/tree_grpo_9b.json

Multi-GPU DDP (e.g. 4 GPUs):
  torchrun --nproc_per_node=4 scripts/train_tree_grpo.py configs/tree_grpo_9b.json
"""
from __future__ import annotations

import contextlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM

try:
    from transformers import Qwen3_5ForConditionalGeneration
except ImportError:
    Qwen3_5ForConditionalGeneration = None


def read_json(path: Path):
    return json.loads(path.read_bytes())


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_base_model(model_name_or_path: str):
    hf_cfg = AutoConfig.from_pretrained(model_name_or_path)
    archs = getattr(hf_cfg, "architectures", None) or []
    cls = (
        Qwen3_5ForConditionalGeneration
        if (Qwen3_5ForConditionalGeneration is not None and any("Qwen3_5" in a for a in archs))
        else AutoModelForCausalLM
    )
    return cls.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )


def compute_token_logps(model, prompt_ids: list[int], comp_ids: list[int], device: torch.device) -> torch.Tensor:
    c_len = len(comp_ids)
    input_ids = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device=device)
    out = model(input_ids=input_ids, use_cache=False, logits_to_keep=c_len + 1)
    comp_logits = out.logits[0, :-1].float()
    target = torch.tensor(comp_ids, dtype=torch.long, device=device)
    log_z = torch.logsumexp(comp_logits, dim=-1)
    chosen = comp_logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return chosen - log_z


def build_length_buckets(samples: list[dict], world_size: int) -> list[list[dict]]:
    ordered = sorted(
        samples,
        key=lambda s: (len(s["prompt_token_ids"]) + len(s["completion_token_ids"]), s["sample_id"]),
    )
    rem = len(ordered) % world_size
    if rem != 0:
        ordered.extend(ordered[: world_size - rem])
    return [ordered[i : i + world_size] for i in range(0, len(ordered), world_size)]


def train_impl(cfg: dict, rank: int, world_size: int, local_rank: int, device: torch.device):
    started = time.monotonic()
    base_model_id = cfg["sft_merged_base"]
    init_adapter = Path(cfg["init_adapter"]) if cfg.get("init_adapter") else None
    dataset_path = Path(cfg["dataset_path"])
    output_dir = Path(cfg["output_dir"])
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    max_length = None if ("max_length" in cfg and cfg["max_length"] is None) else int(cfg.get("max_length", 28672))
    ppo_epochs = int(cfg.get("ppo_epochs", 2))
    global_batch = int(cfg.get("grad_accum", 8))
    grad_accum = max(1, math.ceil(global_batch / world_size))
    lr = float(cfg.get("lr", 1.5e-5))
    kl_beta = float(cfg.get("kl_beta", 0.06))
    eps_low = float(cfg.get("eps_low", 0.20))
    eps_high = float(cfg.get("eps_high", 0.28))
    max_kl_stop = float(cfg.get("max_kl_stop", 0.30))
    lora_r = int(cfg.get("lora_r", 16))
    lora_alpha = int(cfg.get("lora_alpha", 32))
    lora_targets = list(
        cfg.get("lora_targets") or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    seed = int(cfg.get("seed", 42101))

    torch.manual_seed(seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + rank)

    raw_samples = read_json(dataset_path)
    samples = []
    skipped_long = 0
    for s in raw_samples:
        pids = s.get("prompt_token_ids") or []
        cids = s.get("completion_token_ids") or []
        adv = float(s.get("advantage", 0.0))
        w = float(s.get("weight", 1.0))
        if not pids or not cids or abs(adv) < 1e-6 or w <= 0:
            continue
        if max_length is not None and len(pids) + len(cids) > max_length:
            skipped_long += 1
            continue
        samples.append(
            {
                "sample_id": s["sample_id"],
                "node_type": s.get("node_type", "unknown"),
                "action": s.get("action", "unknown"),
                "prompt_token_ids": pids,
                "completion_token_ids": cids,
                "advantage": adv,
                "weight": w,
            }
        )
    if not samples:
        raise RuntimeError("No usable Tree GRPO samples found")

    buckets = build_length_buckets(samples, world_size)
    my_samples = [b[rank] for b in buckets]

    base_model = load_base_model(base_model_id)
    base_model.config.use_cache = False
    has_init = init_adapter is not None and (init_adapter / "adapter_config.json").is_file()
    if has_init:
        peft_model = PeftModel.from_pretrained(base_model, init_adapter, is_trainable=True)
    else:
        peft_model = get_peft_model(
            base_model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                target_modules=lora_targets,
            ),
        )
    peft_model.to(device)
    peft_model.eval()

    # Step 1: Precompute frozen pi_ref and pi_old logps on this rank's slice
    ref_logps_list, old_logps_list = [], []
    with torch.no_grad():
        with peft_model.disable_adapter():
            for s in my_samples:
                ref_logps_list.append(
                    compute_token_logps(peft_model, s["prompt_token_ids"], s["completion_token_ids"], device).cpu()
                )
        if not has_init:
            old_logps_list = [t.clone() for t in ref_logps_list]
        else:
            for s in my_samples:
                old_logps_list.append(
                    compute_token_logps(peft_model, s["prompt_token_ids"], s["completion_token_ids"], device).cpu()
                )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model.train()
    model = DDP(peft_model, device_ids=[local_rank], find_unused_parameters=False) if (world_size > 1 and device.type == "cuda") else peft_model

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    chunks_per_epoch = max(1, math.ceil(len(buckets) / grad_accum))
    total_opt_steps = chunks_per_epoch * ppo_epochs
    warmup_steps = max(1, int(round(0.1 * total_opt_steps)))

    def get_lr(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return lr * float(step_idx + 1) / float(warmup_steps)
        prog = (step_idx - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    opt_step = 0
    step_logs = []
    stopped_early_kl = False

    for ep in range(ppo_epochs):
        b_order = list(range(len(buckets)))
        random.Random(seed + ep * 1009).shuffle(b_order)

        for c_start in range(0, len(b_order), grad_accum):
            chunk_b = b_order[c_start : c_start + grad_accum]
            local_w_tok = sum(len(my_samples[bi]["completion_token_ids"]) * my_samples[bi]["weight"] for bi in chunk_b)
            w_tok_t = torch.tensor([local_w_tok], dtype=torch.float32, device=device)
            if world_size > 1:
                dist.all_reduce(w_tok_t, op=dist.ReduceOp.SUM)
            loss_scale = float(world_size) / max(float(w_tok_t.item()), 1.0)

            optimizer.zero_grad(set_to_none=True)
            win_pg = win_kl = win_clip = win_tok = 0.0

            for step_i, bi in enumerate(chunk_b):
                s = my_samples[bi]
                adv, w = s["advantage"], s["weight"]
                old_lp = old_logps_list[bi].to(device)
                ref_lp = ref_logps_list[bi].to(device)
                sync_ctx = model.no_sync() if (world_size > 1 and step_i < len(chunk_b) - 1 and isinstance(model, DDP)) else contextlib.nullcontext()
                with sync_ctx:
                    new_lp = compute_token_logps(model, s["prompt_token_ids"], s["completion_token_ids"], device)
                    ratio = torch.exp(torch.clamp(new_lp - old_lp, -10.0, 10.0))
                    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
                    pg_tok = -torch.minimum(ratio * adv, clipped * adv)
                    kl_delta = torch.clamp(ref_lp - new_lp, -10.0, 10.0)
                    kl_tok = torch.exp(kl_delta) - kl_delta - 1.0
                    loss = (w * (pg_tok + kl_beta * kl_tok)).sum() * loss_scale
                    loss.backward()
                with torch.no_grad():
                    win_pg += float(pg_tok.sum().item())
                    win_kl += float(kl_tok.sum().item())
                    is_clipped = ((adv > 0) & (ratio > 1.0 + eps_high)) | ((adv < 0) & (ratio < 1.0 - eps_low))
                    win_clip += float(is_clipped.float().sum().item())
                    win_tok += len(s["completion_token_ids"])

            cur_lr = get_lr(opt_step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            optimizer.step()
            opt_step += 1

            stats_t = torch.tensor([win_pg, win_kl, win_clip, win_tok], dtype=torch.float32, device=device)
            if world_size > 1:
                dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
            g_pg, g_kl, g_clip, g_tok = [float(x) for x in stats_t.cpu().tolist()]
            mean_kl = g_kl / max(1.0, g_tok)
            if rank == 0:
                row = {
                    "epoch": ep,
                    "opt_step": opt_step,
                    "pg_loss": round(g_pg / max(1.0, g_tok), 5),
                    "kl": round(mean_kl, 5),
                    "clip_frac": round(g_clip / max(1.0, g_tok), 4),
                    "grad_norm": round(grad_norm, 4),
                    "lr": cur_lr,
                }
                step_logs.append(row)
                print("GRPO_STEP:", json.dumps(row), flush=True)
            if mean_kl > max_kl_stop:
                stopped_early_kl = True
                break
        if stopped_early_kl:
            break

    if rank == 0:
        save_target = model.module if isinstance(model, DDP) else model
        save_target.save_pretrained(output_dir, safe_serialization=True)
        write_json(
            output_dir / "GRPO_TRAINED.json",
            {
                "status": "complete",
                "opt_steps": opt_step,
                "usable_samples": len(samples),
                "skipped_long": skipped_long,
                "max_length": max_length,
                "stopped_early_kl": stopped_early_kl,
                "elapsed_s": round(time.monotonic() - started, 1),
                "steps": step_logs,
            },
        )


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python scripts/train_tree_grpo.py <config.json>")
    cfg = read_json(Path(sys.argv[1]))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = torch.cuda.is_available()
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
        rank = dist.get_rank()
        try:
            train_impl(cfg, rank, world_size, local_rank, device)
        finally:
            dist.destroy_process_group()
    else:
        train_impl(cfg, 0, 1, local_rank, device)


if __name__ == "__main__":
    main()
