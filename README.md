# ORPick: Real-Time Solver Control Benchmark & Post-Training Suite

Anonymized artifact package for the ACL submission **"ORPick: Benchmarking LLM Agents for Real-Time Solver Control in Operations Research"**.

## Repository Layout

```text
.
├── orpick/                     # Core benchmark runtime, 35+2 solving recipes, independent verifier & bound ledger
├── assets/                     # Solving recipe catalog (TOOL_CARDS.json), pool spec, action & task contracts
├── scripts/
│   ├── evaluate_agent.py       # Evaluate any OpenAI-compatible or local vLLM agent (supports --obs-mode & --single-pick)
│   ├── evaluate_non_llm.py     # All 7 CPU-only non-LLM baselines (Default Exact .. GBDT + Budget-Aware Rule)
│   ├── train_sft.py            # Stage 1 Trajectory SFT full Attn+MLP LoRA trainer (with exact 852 -> 639 balanced selection)
│   ├── build_tree_grpo_dataset.py  # Stage 2 certification reward shaping r_C, task weighting & exact 2-level Tree Advantage builder
│   ├── train_tree_grpo.py      # Stage 2 DAPO-clipped Tree GRPO full Attn+MLP LoRA trainer (28,672-token window)
│   └── score_and_bootstrap.py  # F-AUC / Q / C aggregation + 20,000-resample paired bootstrap tests
├── configs/                    # Exact Stage 1 SFT and Stage 2 Tree GRPO hyperparameter configs (Qwen3.5-9B & Llama-8B)
├── docker/                     # Portable 8-vCPU / 8-GiB cgroup-isolated solver container
├── data/
│   ├── eval_120/               # Official 120-task evaluation split (57 F / 53 Q / 10 C across 13 families)
│   ├── train_136/              # Strictly disjoint 136-task online RL training split (zero overlap with eval_120)
│   ├── sft_trajectories/       # Sanitized Stage 1 SFT corpus (350 trajectories across 126 disjoint tasks; 852 eligible -> 639 balanced turns)
│   └── non_llm_models/         # Zero-leak Ridge & GBDT + Per-Family Best baseline model artifacts
└── tests/                      # Automated verification suite (imports, verifier, split disjointness, SFT selection, smoke solve)
```

> **Note on the lightweight ARR supplementary archive (`orpick_acl_supplementary.zip`)**: To stay compact for conference upload, the lightweight supplementary archive ships the complete codebase, all manifests/metadata (`MEMBERSHIP.json`, `Q_REFERENCE.json`, `TRAIN_POOL.json`, `TOOL_CARDS.json`), 13 representative test instances (one per problem family), and a 5-trajectory SFT sample. The full release package (`orpick_full_release.tar.gz`) includes all 120 evaluation instances, all 136 disjoint RL training tasks (90 unique inputs), and the full 350-trajectory Stage 1 SFT corpus.

> **Note on Stage 1 SFT corpus structure (`data/sft_trajectories/TRAJECTORIES_SFT.jsonl.gz`)**: The full corpus contains 350 sanitized verified trajectories spanning **126 disjoint training tasks** (124 tasks from `data/train_136/TRAIN_POOL.json` plus 2 additional disjoint hop-5 STPRBH certification tasks, `OP-0381` and `OP-0382`, all verified zero-overlap with `data/eval_120/MEMBERSHIP.json`). First-turn loss masking on 75 multi-turn recovery trajectories is materialized directly as `step[0]["supervision"] = None`, leaving 852 eligible supervised decision turns. Running `scripts/train_sft.py` with `configs/sft_qwen35_9b.json` or `configs/sft_llama8b.json` deterministically applies the exact V3.3 stratified selection (`best_start_margin=0.5`, `max_per_condition=8`, `max_family_share=0.22`, `quality_recipe_select=true`) to produce the **639 balanced decision turns** (160 optimizer steps at global batch size 4) trained with full Attention+MLP LoRA (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).

## Quickstart

### 1. Environment Setup

```bash
# Option A: Local Python environment (Python 3.10+)
pip install -e .

# Option B: Isolated 8-vCPU / 8-GiB Docker execution container (recommended for exact wall-clock timing)
docker build -t orpick-runtime:latest -f docker/Dockerfile .
```

### 2. Verify Installation, Split Disjointness, SFT Selection, and Smoke Solve

```bash
pytest -q tests/test_orpick_release.py
```

You can also audit the exact Stage 1 zero-leak check and 852 → 639 balanced turn selection on CPU without loading model weights:

```bash
python scripts/train_sft.py configs/sft_qwen35_9b.json --dry-run-plan
```

### 3. Evaluate an LLM Agent (Local vLLM or OpenAI-Compatible API)

Start a vLLM server (e.g., for `Qwen/Qwen3.5-9B` with `max-model-len 65536` and prefix caching enabled), then run:

```bash
python scripts/evaluate_agent.py \
  --membership data/eval_120/MEMBERSHIP.json \
  --q-reference data/eval_120/Q_REFERENCE.json \
  --output-dir runs/eval_qwen35_9b_trial1 \
  --model Qwen/Qwen3.5-9B \
  --provider vllm \
  --base-url http://127.0.0.1:8000/v1 \
  --thinking enabled
```

- **Language-understanding ablations (Table 3)**: add `--obs-mode anon_ids`, `--obs-mode no_docs`, `--obs-mode no_problem`, or `--obs-mode state_only`.
- **Counterfactual single-pick evaluation (Table 2)**: add `--single-pick`.

### 4. Evaluate CPU-Only Non-LLM Baselines (Table 2)

```bash
python scripts/evaluate_non_llm.py \
  --policy gbdt_budget_rule \
  --membership data/eval_120/MEMBERSHIP.json \
  --q-reference data/eval_120/Q_REFERENCE.json \
  --output-dir runs/non_llm_gbdt_budget_rule
```

Supported `--policy` values: `default_exact`, `random_compatible`, `per_family_best`, `linear_selector`, `linear_rule`, `gbdt_selector`, `gbdt_budget_rule`.

### 5. Two-Stage Post-Training (Stage 1 SFT + Stage 2 Tree GRPO)

```bash
# Stage 1: Trajectory SFT (full Attention+MLP LoRA; single-GPU or 4-GPU FSDP)
torchrun --nproc_per_node=4 scripts/train_sft.py configs/sft_qwen35_9b.json
# (or configs/sft_llama8b.json for DeepSeek-R1-Distill-Llama-8B)

# Stage 2: Build exact 2-level Tree GRPO advantages with r_C shaping & bounded task weights (0.45/0.43/0.12)
python scripts/build_tree_grpo_dataset.py \
  --root-episodes runs/tree_grpo_iter01/root_episodes.json \
  --branch-episodes runs/tree_grpo_iter01/branch_episodes.json \
  --q-refs data/train_136/TRAIN_POOL.json \
  --output runs/tree_grpo_iter01/tree_samples.json

# Stage 2: DAPO-clipped Tree GRPO update (full Attention+MLP LoRA, 28,672-token window)
torchrun --nproc_per_node=4 scripts/train_tree_grpo.py configs/tree_grpo_9b.json
# (or configs/tree_grpo_llama8b.json for DeepSeek-R1-Distill-Llama-8B)
```

### 6. Aggregation & Paired Bootstrap Significance Tests

```bash
python scripts/score_and_bootstrap.py \
  --system-a runs/tree_grpo_t1/RESULTS.json runs/tree_grpo_t2/RESULTS.json runs/tree_grpo_t3/RESULTS.json \
  --system-b runs/sft_t1/RESULTS.json runs/sft_t2/RESULTS.json runs/sft_t3/RESULTS.json
```

## Licensing

Code is licensed under **Apache-2.0**; curated benchmark manifests, instances, and recipe descriptions are licensed under **CC BY 4.0**.
