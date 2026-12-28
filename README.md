<div align="center">

<h1>ORPick: Benchmarking LLM Agents for Real-Time Solver Control in Operations Research</h1>

<p>
  <strong>Xianqi Cao</strong><sup>1</sup>, <strong>Yang Liu</strong><sup>2</sup>, <strong>Tianqi Zhou</strong><sup>2</sup>, <strong>Yi Yao</strong><sup>2</sup>, <strong>Yunhe Mei</strong><sup>2</sup>,<br/>
  <strong>Shaomin Li</strong><sup>2</sup>, <strong>Zhe Chen</strong><sup>2</sup>, <strong>Jianshen Zhang</strong><sup>2</sup>, <strong>Yongzhi Qi</strong><sup>2</sup>, <strong>Zuo-Jun Max Shen</strong><sup>1,&dagger;</sup>
</p>

<p>
  <sup>1</sup>The University of Hong Kong &nbsp;&middot;&nbsp; <sup>2</sup>JD.com &nbsp;&middot;&nbsp; <sup>&dagger;</sup>Corresponding author (<a href="mailto:maxshen@hku.hk">maxshen@hku.hk</a>)
</p>

<p>
  <a href="https://xianqicao.github.io/ORPick/"><img src="https://img.shields.io/badge/Project_Page-ORPick-C0392B?style=flat-square&logo=githubpages&logoColor=white" alt="Project Page"></a>
  <a href="#main-results"><img src="https://img.shields.io/badge/Tasks-120_Eval_%7C_136_Train-1E4E79?style=flat-square" alt="Tasks"></a>
  <a href="#repository-layout"><img src="https://img.shields.io/badge/Recipes-35_Parameterized-0F766E?style=flat-square" alt="Recipes"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0_%7C_CC_BY_4.0-475569?style=flat-square" alt="License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
</p>

<br/>

<img src="docs/assets/orpick_teaser.png" alt="ORPick real-time solver control overview and wall-clock execution timelines" width="96%"/>

</div>

<br/>

**ORPick** is an executable benchmark and two-stage post-training suite for **real-time solver control** with LLM agents in industrial operations research. Inside an isolated 8-vCPU / 8-GiB container with a **shared wall-clock budget** covering both model inference and solver execution, agents read problem descriptions and live telemetry to select, monitor, and warm-start switch among **35 parameterized solving recipes** across **13 industrial OR families** for three delivery contracts:

- **F — Early Feasibility** (57 eval tasks, 30 / 60 s): low-latency startup to the first verified feasible solution.
- **Q — Solution Quality** (53 eval tasks, 60 / 180 s): live monitoring and warm-start switching against a 300 s offline reference.
- **C — Optimality Certification** (10 eval tasks, 120 / 300 s): proving global optimality within 0.1% relative gap via eligible exact/decomposition bounds (including cross-stage composition).

---

## Key Highlights

- **Strict Zero-Leakage Split & Transfer**: 120 unseen evaluation tasks paired with 136 disjoint training tasks (zero overlap in task IDs, source instances, or input SHA-256 digests), holding out two full families (*quadratic semi-assignment* and *cutting optimization*, 21 tasks) for zero-shot transfer.
- **44-Point Commercial Spread**: Across nine commercial LLM agents (0–100 scale), scores span 42.96 to 86.94—six commercial models trail a zero-latency classical controller (*GBDT + Budget-Aware Rule*, 70.39), whereas the top three surpass it by 13–17 points.
- **Two-Stage Post-Training (Open-Weight Only)**: **Trajectory SFT** (from four open-weight teachers, with 30–60 token state-grounded rationales and first-turn loss masking across 639 balanced turns) + online **Tree GRPO** (selective mid-run branching with matched-timing replay + continuous certification reward shaping) lifts **Qwen3.5-9B** from **47.63 &rarr; 67.59** (+19.96, beating all four teachers while preserving GSM8K, MATH-500, and IFEval) and **DeepSeek-R1-Distill-Llama-8B** from **2.90 &rarr; 56.02**.

---

## Main Results

3-trial means (&plusmn; across-trial SD) across all 120 unseen evaluation tasks (`360` verified episodes per system; &dagger; marks open-weight Stage 1 SFT teachers):

| Model / Baseline | Overall | F (57) | Q (53) | C (10) | In-Family (99) | Held-Out (21) |
|---|---:|---:|---:|---:|---:|---:|
| **GPT 6.2 Sol (Medium)** | **86.94** &plusmn; 0.37 | 89.5 | 82.9 | 93.3 | 87.4 | 84.8 |
| Claude Opus 5.5 (Medium) | 86.63 &plusmn; 0.51 | 90.6 | 83.6 | 80.0 | 85.9 | 90.3 |
| GPT 6 Luna (High) | 83.59 &plusmn; 1.18 | 88.2 | 76.2 | 96.7 | 86.3 | 70.9 |
| GLM 5.3 Flash (Low)&dagger; | 63.25 &plusmn; 2.48 | 70.9 | 52.5 | 76.7 | 65.5 | 52.6 |
| Gemini 3.8 Flash (Medium) | 63.11 &plusmn; 0.73 | 62.0 | 61.8 | 76.7 | 65.1 | 53.6 |
| DeepSeek V4.1 Flash (Medium)&dagger; | 59.59 &plusmn; 1.34 | 59.0 | 57.7 | 73.3 | 63.6 | 40.8 |
| Qwen 3.6 35B-A3B (Thinking On)&dagger; | 52.47 &plusmn; 0.80 | 51.9 | 49.2 | 73.3 | 55.2 | 39.8 |
| Kimi K3 (Thinking On)&dagger; | 51.65 &plusmn; 0.62 | 46.4 | 52.0 | 80.0 | 55.1 | 35.3 |
| Doubao-Seed-2.1-Pro (Medium) | 42.96 &plusmn; 5.74 | 28.2 | 52.5 | 76.7 | 46.0 | 28.8 |
| *Non-LLM: Default Exact Solver* | 32.50 &plusmn; 0.71 | 30.5 | 33.3 | 40.0 | 27.3 | 57.0 |
| *Non-LLM: Linear + Rule* | 54.19 &plusmn; 1.18 | 46.5 | 60.7 | 63.3 | 57.3 | 39.4 |
| *Non-LLM: GBDT Selector* | 56.56 &plusmn; 0.90 | 78.4 | 38.1 | 30.0 | 61.8 | 31.9 |
| *Non-LLM: GBDT + Budget-Aware Rule* | **70.39** &plusmn; 1.15 | 78.5 | 61.7 | 70.0 | 71.0 | 67.7 |
| Qwen3.5-9B (Thinking Off) | 47.63 &plusmn; 3.35 | 47.9 | 46.9 | 50.0 | 51.4 | 30.1 |
| Qwen3.5-9B (Thinking On) | 35.16 &plusmn; 2.97 | 25.3 | 41.8 | 56.7 | 36.7 | 27.9 |
| &emsp;+ Trajectory SFT | 64.12 &plusmn; 3.28 | 69.2 | 62.0 | 46.7 | 67.4 | 48.6 |
| &emsp;**+ Tree GRPO (Ours)** | **67.59** &plusmn; 4.08 | **72.1** | **65.4** | **53.3** | **71.5** | **49.1** |
| DeepSeek-R1-Distill-Llama-8B (Base) | 2.90 &plusmn; 1.47 | 2.5 | 3.3 | 3.3 | 3.0 | 2.2 |
| &emsp;+ Trajectory SFT | 48.65 &plusmn; 2.32 | 53.6 | 45.0 | 40.0 | 51.1 | 37.0 |
| &emsp;**+ Tree GRPO (Ours)** | **56.02** &plusmn; 1.06 | 62.1 | 51.9 | 43.3 | 60.0 | 37.2 |
| *Best Observed Single-Stage (Reference)* | *93.48* | *91.7* | *94.2* | *100.0* | *—* | *—* |

---

## Repository Layout

```text
.
├── docs/                       # Interactive GitHub Pages project homepage (index.html + visual assets)
├── orpick/                     # Core benchmark runtime, 35 solving recipes, independent verifier & bound ledger
├── assets/                     # Solving recipe catalog (TOOL_CARDS.json), pool spec, action & task contracts
├── scripts/
│   ├── evaluate_agent.py       # Evaluate any OpenAI-compatible or local vLLM agent (--obs-mode & --single-pick)
│   ├── evaluate_non_llm.py     # All 7 CPU-only non-LLM baselines (Default Exact .. GBDT + Budget-Aware Rule)
│   ├── train_sft.py            # Stage 1 Trajectory SFT full Attn+MLP LoRA trainer (exact 852 -> 639 selection)
│   ├── build_tree_grpo_dataset.py  # Stage 2 certification reward shaping r_C, task weights & 2-level Tree Advantages
│   ├── train_tree_grpo.py      # Stage 2 DAPO-clipped Tree GRPO full Attn+MLP LoRA trainer (28,672-token window)
│   └── score_and_bootstrap.py  # F / Q / C aggregation + 20,000-resample paired bootstrap tests
├── configs/                    # Exact Stage 1 SFT & Stage 2 Tree GRPO configs (Qwen3.5-9B & Llama-8B)
├── docker/                     # Portable 8-vCPU / 8-GiB cgroup-isolated solver container
├── data/
│   ├── eval_120/               # Official 120-task evaluation split (57 F / 53 Q / 10 C across 13 families)
│   ├── train_136/              # Strictly disjoint 136-task online RL training split (zero overlap with eval_120)
│   ├── sft_trajectories/       # Sanitized Stage 1 SFT corpus (350 trajectories, 126 disjoint tasks, 852 -> 639 turns)
│   └── non_llm_models/         # Zero-leak Ridge & GBDT + Per-Family Best baseline model artifacts
└── tests/                      # Automated verification suite (imports, verifier, split disjointness, SFT plan, smoke solve)
```

> **Note on Stage 1 SFT corpus (`data/sft_trajectories/TRAJECTORIES_SFT.jsonl.gz`)**: Contains 350 sanitized verified trajectories spanning **126 disjoint training tasks** (124 from `TRAIN_POOL.json` plus 2 additional disjoint hop-5 STPRBH certification tasks, `OP-0381` and `OP-0382`, all verified zero-overlap with `eval_120`). First-turn loss masking on 75 multi-turn recovery trajectories is materialized directly as `step[0]["supervision"] = None` (852 eligible turns). Running `scripts/train_sft.py` deterministically applies stratified selection (`best_start_margin=0.5`, `max_per_condition=8`, `max_family_share=0.22`, `quality_recipe_select=true`) to produce the exact **639 balanced decision turns** (160 optimizer steps at global batch size 4) trained with full Attention+MLP LoRA.

---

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

# Optional: dry-run the Stage 1 zero-leak check and 852 -> 639 turn selection on CPU
python scripts/train_sft.py configs/sft_qwen35_9b.json --dry-run-plan
```

### 3. Evaluate an LLM Agent (Local vLLM or OpenAI-Compatible API)

Start a vLLM server (e.g., `Qwen/Qwen3.5-9B` with `max-model-len 65536` and prefix caching enabled), then run:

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

- **Language-understanding ablations (Table 2)**: add `--obs-mode anon_ids`, `--obs-mode no_docs`, `--obs-mode no_problem`, or `--obs-mode state_only`.
- **Counterfactual single-pick evaluation (Table 8)**: add `--single-pick`.

### 4. Evaluate CPU-Only Non-LLM Baselines

```bash
python scripts/evaluate_non_llm.py \
  --policy gbdt_budget_rule \
  --membership data/eval_120/MEMBERSHIP.json \
  --q-reference data/eval_120/Q_REFERENCE.json \
  --output-dir runs/non_llm_gbdt_budget_rule
```

Supported `--policy` values: `default_exact`, `random_compatible`, `per_family_best`, `linear_selector`, `linear_rule`, `gbdt_selector`, `gbdt_budget_rule`.

### 5. Two-Stage Post-Training (Trajectory SFT + Tree GRPO)

```bash
# Stage 1: Trajectory SFT (full Attention+MLP LoRA; single-GPU or 4-GPU FSDP)
torchrun --nproc_per_node=4 scripts/train_sft.py configs/sft_qwen35_9b.json
# (or configs/sft_llama8b.json for DeepSeek-R1-Distill-Llama-8B)

# Stage 2: Build 2-level Tree GRPO advantages with r_C shaping & bounded task weights (0.45/0.43/0.12)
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

---

## Citation

```bibtex
@article{cao2026orpick,
  title   = {{ORPick}: Benchmarking {LLM} Agents for Real-Time Solver Control in Operations Research},
  author  = {Cao, Xianqi and Liu, Yang and Zhou, Tianqi and Yao, Yi and Mei, Yunhe and Li, Shaomin and Chen, Zhe and Zhang, Jianshen and Qi, Yongzhi and Shen, Zuo-Jun Max},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/XianqiCAO/ORPick}
}
```

## Licensing

Code is licensed under **Apache-2.0**; newly authored benchmark manifests, metadata, and generated instances are licensed under **CC BY 4.0** (upstream public OR benchmark instances are redistributed or referenced under their original academic terms).
