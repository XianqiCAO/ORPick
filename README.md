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
  <a href="#main-results"><img src="https://img.shields.io/badge/Leaderboard-ORPick-C0392B?style=flat-square" alt="Leaderboard"></a>
  <a href="#inspect-benchmark--configs"><img src="https://img.shields.io/badge/Tasks-120_Eval_%7C_136_Train-1E4E79?style=flat-square" alt="Tasks"></a>
  <a href="assets/TOOL_CARDS.json"><img src="https://img.shields.io/badge/Recipes-35_Parameterized-0F766E?style=flat-square" alt="Recipes"></a>
  <a href="docker/Dockerfile"><img src="https://img.shields.io/badge/Container-8_vCPU_%7C_8_GiB-64748B?style=flat-square" alt="Container"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0_%7C_CC_BY_4.0-475569?style=flat-square" alt="License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p>
  <a href="#overview">Overview</a> &nbsp;&middot;&nbsp;
  <a href="#main-results">Main Results</a> &nbsp;&middot;&nbsp;
  <a href="#evaluate-your-model">Evaluate Your Model</a> &nbsp;&middot;&nbsp;
  <a href="#inspect-benchmark--configs">Inspect Specs &amp; Configs</a> &nbsp;&middot;&nbsp;
  <a href="#two-stage-post-training">Two-Stage Post-Training</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a>
</p>

<br/>

<img src="docs/assets/orpick_teaser.png" alt="ORPick real-time solver control overview and Trial 1 wall-clock timelines" width="96%"/>

<p><sub><em>Figure 1: Shared wall-clock control loop on optimality-certification task <code>OP-1892</code> (B = 120 s) and real Trial 1 execution timelines separating agent inference from concurrent solver execution.</em></sub></p>

</div>

---

## Overview

**ORPick** is an executable benchmark and open-source post-training suite for **real-time solver control** with LLM agents in industrial operations research (OR). Rather than writing solver code offline, agents control **35 parameterized solving recipes** (MILP via SCIP/HiGHS/CBC, CP via OR-Tools CP-SAT & MiniZinc/Chuffed, Benders/Dantzig–Wolfe decomposition, and domain-specific LNS/tabu/repair heuristics) inside an isolated **8-vCPU / 8-GiB** container where **model inference and solver execution share the same wall-clock budget $B$**.

Every delivered primal solution is independently verified against the canonical original problem, and global optimality bounds are admitted only from eligibility-checked exact or decomposition scopes.

| Contract | Eval Tasks | Budgets | Core Control Challenge | Scoring Rule |
|---|---:|---:|---|---|
| **F — Early Feasibility** | 57 | 30 s, 60 s | Low-latency startup; auto-submits first verified feasible solution at time $t$ | $S_{\text{F}} = 100(1 - t/B)$ if $t \le B$, else $0$ |
| **Q — Solution Quality** | 53 | 60 s, 180 s | Live stagnation detection &amp; warm-start switching vs. 300 s offline reference $r$ | $S_{\text{Q}} = 100(1 - \|z - r\|/\max(\|z\|, \|r\|))$ |
| **C — Optimality Certification** | 10 | 120 s, 300 s | Proving optimality via eligible global bounds (supports cross-stage $x^* + b^*$) | $100$ iff $\|z^* - b^*\|/\max(\|z^*\|, 10^{-9}) \le 0.1\%$ |

### Key Takeaways

- **Strict Zero-Leakage Split &amp; Held-Out Transfer**: 120 evaluation tasks across 13 industrial OR families paired with a strictly disjoint 136-task training split (zero overlap in task IDs, source instances, or input SHA-256 digests), holding out two full families (*quadratic semi-assignment* and *cutting optimization*, 21 tasks) for zero-shot transfer.
- **44-Point Commercial Spread**: Across nine commercial LLM agents (0–100 scale), scores span **42.96–86.94**. Six commercial models trail a zero-latency classical controller (*GBDT + Budget-Aware Rule*, **70.39**), while the top three surpass it by 13–17 points.
- **Two-Stage Open-Weight Post-Training**: **Trajectory SFT** (from 4 open-weight teachers, 30–60 token state-grounded rationales + first-turn loss masking across 639 balanced turns) + online **Tree GRPO** (selective mid-run branching with matched-timing replay + certification reward shaping $r_{\text{C}}$) lifts **Qwen3.5-9B** from **47.63 &rarr; 67.59** (+19.96, outperforming all four teachers while preserving GSM8K, MATH-500, and IFEval) and **DeepSeek-R1-Distill-Llama-8B** from **2.90 &rarr; 56.02**.

---

## Main Results

3-trial means (&plusmn; across-trial SD) across all 120 unseen evaluation tasks (`360` verified episodes per system; &dagger; marks open-weight Stage 1 SFT teachers evaluated via API):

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
| *Non-LLM: Linear Selector* | 51.85 &plusmn; 0.92 | 42.3 | 64.3 | 40.0 | 53.3 | 44.9 |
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

## Evaluate Your Model

### 1. Setup &amp; Sanity Check

```bash
git clone https://github.com/XianqiCAO/ORPick.git
cd ORPick

# Option A: Local Python environment (Python 3.10+)
pip install -e .

# Option B: Isolated 8-vCPU / 8-GiB Docker container (recommended for paper-matched wall-clock timing)
docker build -t orpick-runtime:latest -f docker/Dockerfile .

# Verify imports, independent verifier, split disjointness, 852->639 SFT plan, and live SCIP solve
pytest -q tests/test_orpick_release.py
```

### 2. Quick 3-Task Smoke Test (Paper Case-Study Tasks: F / Q / C)

Test any OpenAI-compatible API, Anthropic API, or local vLLM endpoint in ~4 minutes on the exact three episodes featured in Appendix Tables 16–18 (`OP-0025` F, `OP-0107` Q, `OP-1892` C):

```bash
# OpenAI-compatible API (also supports --provider anthropic or --provider vllm)
export OPENAI_API_KEY="your-api-key"
python scripts/evaluate_agent.py \
  --membership data/eval_120/MEMBERSHIP.json \
  --q-reference data/eval_120/Q_REFERENCE.json \
  --output-dir runs/smoke_api \
  --model your-model-name \
  --provider openai \
  --base-url https://api.openai.com/v1 \
  --reasoning-effort medium \
  --conditions OP-0025 OP-0107 OP-1892
```

### 3. Full 120-Task Fair Isolated Evaluation

For strict paper-matched **8-vCPU / 8-GiB** solver isolation, launch via [`docker/run_isolated.sh`](docker/run_isolated.sh) against your local vLLM server (`max-model-len 65536`, prefix caching enabled):

```bash
./docker/run_isolated.sh scripts/evaluate_agent.py \
  --membership /workspace/data/eval_120/MEMBERSHIP.json \
  --q-reference /workspace/data/eval_120/Q_REFERENCE.json \
  --output-dir /workspace/runs/eval_qwen35_9b_trial1 \
  --model Qwen/Qwen3.5-9B \
  --provider vllm \
  --base-url http://host.docker.internal:8000/v1 \
  --thinking enabled
```

**Built-in Diagnostic &amp; Ablation Flags:**
- **Language-grounding ablations (Table 2)**: `--obs-mode full | anon_ids | no_docs | no_problem | state_only`
- **Counterfactual no-switching control (Table 8)**: `--single-pick`
- **Subset / quick slice**: `--conditions OP-0025 ...` or `--limit 10`

### 4. CPU-Only Non-LLM Baselines &amp; Paired Bootstrap Tests

```bash
# Run any of the 7 CPU-only non-LLM baselines
./docker/run_isolated.sh scripts/evaluate_non_llm.py \
  --policy gbdt_budget_rule \
  --membership /workspace/data/eval_120/MEMBERSHIP.json \
  --q-reference /workspace/data/eval_120/Q_REFERENCE.json \
  --output-dir /workspace/runs/non_llm_gbdt_budget_rule
# Policies: default_exact | random_compatible | per_family_best |
#           linear_selector | linear_rule | gbdt_selector | gbdt_budget_rule

# Aggregate multi-trial F/Q/C scores and run 20,000-resample paired bootstrap tests
python scripts/score_and_bootstrap.py \
  --system-a runs/tree_grpo_t1/RESULTS.json runs/tree_grpo_t2/RESULTS.json runs/tree_grpo_t3/RESULTS.json \
  --system-b runs/sft_t1/RESULTS.json runs/sft_t2/RESULTS.json runs/sft_t3/RESULTS.json
```

---

## Inspect Benchmark &amp; Configs

All benchmark specifications, solving recipes, manifests, and exact training hyperparameters are directly inspectable in this repository:

| Category | File | Description |
|---|---|---|
| **Task &amp; Action Contracts** | [`assets/TASK_CONTRACT.json`](assets/TASK_CONTRACT.json) · [`assets/TOOL_CALL_SCHEMA.json`](assets/TOOL_CALL_SCHEMA.json) | Exact F/Q/C verification rules, bound-scope eligibility, and 5 JSON action primitives (`read_data`, `start`, `switch`, `wait`, `submit`) |
| **Solving Recipe Catalog** | [`assets/TOOL_CARDS.json`](assets/TOOL_CARDS.json) · [`assets/TOOL_POOL.json`](assets/TOOL_POOL.json) | All 35 parameterized recipes (9 general cross-family + 26 family-specific), capability flags, and tunable JSON parameter schemas |
| **Evaluation Split (120)** | [`data/eval_120/MEMBERSHIP.json`](data/eval_120/MEMBERSHIP.json) · [`data/eval_120/Q_REFERENCE.json`](data/eval_120/Q_REFERENCE.json) | All 120 test tasks with SHA-256 hashes, compatible recipe sets, and frozen 300 s offline Q references |
| **Disjoint Train Split (136)** | [`data/train_136/TRAIN_POOL.json`](data/train_136/TRAIN_POOL.json) · [`data/sft_trajectories/`](data/sft_trajectories) | Strictly disjoint 136 online RL tasks + full 350-trajectory sanitized Stage 1 SFT corpus (126 tasks, 852 eligible &rarr; 639 balanced turns) |
| **Stage 1 SFT Configs** | [`configs/sft_qwen35_9b.json`](configs/sft_qwen35_9b.json) · [`configs/sft_llama8b.json`](configs/sft_llama8b.json) | Full Attn+MLP LoRA (`r=16, alpha=32`), 24,576-token window, `lr=8e-5`, first-turn masking, stratified 639-turn selection |
| **Stage 2 Tree GRPO Configs** | [`configs/tree_grpo_9b.json`](configs/tree_grpo_9b.json) · [`configs/tree_grpo_llama8b.json`](configs/tree_grpo_llama8b.json) | 28,672-token window, `lr=1.5e-5`, DAPO clipping (`0.20 / 0.28`), Schulman KL (`0.06`), 2 PPO epochs |
| **Isolated Runtime Image** | [`docker/Dockerfile`](docker/Dockerfile) · [`docker/run_isolated.sh`](docker/run_isolated.sh) | Exact open-source solver stack (SCIP 10.1 + GCG 4.1, HiGHS, CBC, OR-Tools CP-SAT, MiniZinc/Chuffed) + 8-vCPU/8-GiB cgroup launcher |

<details>
<summary><strong>All 13 Industrial OR Families &amp; Eval/Train Split (120 Eval / 136 Train)</strong></summary>

<br/>

| Problem Family | F | Q | C | Eval | Train | Held-Out? |
|---|---:|---:|---:|---:|---:|:---:|
| Control optimization | 4 | 17 | 0 | 21 | 15 | |
| Parallel batch scheduling | 12 | 4 | 0 | 16 | 11 | |
| Set-union knapsack (SUKP) | 8 | 3 | 1 | 12 | 21 | |
| Quadratic semi-assignment (QSAP) | 6 | 5 | 0 | 11 | 0 | **Yes** |
| Cutting optimization | 0 | 10 | 0 | 10 | 0 | **Yes** |
| Hop-constrained spanning tree (STPRBH) | 2 | 3 | 4 | 9 | 11 | |
| Container pre-marshalling (CPMP) | 9 | 0 | 0 | 9 | 25 | |
| Generalized upper bound (GUB) | 1 | 7 | 0 | 8 | 10 | |
| Capacitated location-routing (CLRP) | 6 | 0 | 1 | 7 | 7 | |
| Hub location (HLP) | 3 | 3 | 0 | 6 | 11 | |
| Max-weight connected subgraph (MWCS) | 2 | 0 | 4 | 6 | 4 | |
| Multi-level lot sizing (MLCLSP) | 3 | 1 | 0 | 4 | 4 | |
| Multiple-choice multidimensional knapsack (MMKP) | 1 | 0 | 0 | 1 | 4 | |
| *Five auxiliary training-only families (RCPSP, RKP, KPCG, RIP, TSP)* | *—* | *—* | *—* | *0* | *13* | |
| **Total** | **57** | **53** | **10** | **120** | **136** | **21 held-out** |

</details>

<details>
<summary><strong>Exact Stage 1 SFT &amp; Stage 2 Tree GRPO Hyperparameters</strong></summary>

<br/>

| Parameter | Stage 1: Trajectory SFT | Stage 2: Tree GRPO |
|---|---|---|
| LoRA rank / alpha / targets | `r=16`, `alpha=32`, all Attn+MLP (`q/k/v/o/gate/up/down_proj`) | `r=16`, `alpha=32`, all Attn+MLP (fresh adapter on merged SFT) |
| Context window | `24,576` tokens (no truncation) | `28,672` tokens (no length filtering) |
| Learning rate &amp; schedule | `8e-5`, 5% warmup + cosine decay | `1.5e-5`, 10% warmup + cosine decay to `0.2x` |
| Training budget | 1 epoch = 160 steps (global batch 4, 639 balanced turns) | 2 online iterations × (136 root + 136 branch rollouts), 2 PPO epochs |
| Objective &amp; regularization | First-turn loss masking (75 recovery runs), 30–60 tok rationales | DAPO clipping `eps_low=0.20, eps_high=0.28`, Schulman KL `beta=0.06` |
| Certification shaping &amp; weights | Stratified selection (`best_start_margin=0.5`, `max_family_share=0.22`) | Shaped $r_{\text{C}}$ (premature `-15`, no bound `-10`), target weights `(0.45, 0.43, 0.12)` |

</details>

<details>
<summary><strong>Repository Directory Layout</strong></summary>

```text
.
├── orpick/                     # Core benchmark runtime, 35 solving recipes, independent verifier & bound ledger
├── assets/                     # Solving recipe catalog (TOOL_CARDS.json), pool spec, action & task contracts
├── scripts/
│   ├── evaluate_agent.py       # Evaluate any OpenAI / Anthropic / local vLLM agent (--obs-mode & --single-pick)
│   ├── evaluate_non_llm.py     # All 7 CPU-only non-LLM baselines (Default Exact .. GBDT + Budget-Aware Rule)
│   ├── train_sft.py            # Stage 1 Trajectory SFT full Attn+MLP LoRA trainer (exact 852 -> 639 selection)
│   ├── build_tree_grpo_dataset.py  # Stage 2 certification reward shaping r_C, task weights & 2-level Tree Advantages
│   ├── train_tree_grpo.py      # Stage 2 DAPO-clipped Tree GRPO full Attn+MLP LoRA trainer (28,672-token window)
│   └── score_and_bootstrap.py  # F / Q / C aggregation + 20,000-resample paired bootstrap tests
├── configs/                    # Exact Stage 1 SFT & Stage 2 Tree GRPO configs (Qwen3.5-9B & Llama-8B)
├── docker/                     # Portable 8-vCPU / 8-GiB cgroup-isolated solver container & launcher
├── data/
│   ├── eval_120/               # Official 120-task evaluation split (57 F / 53 Q / 10 C across 13 families)
│   ├── train_136/              # Strictly disjoint 136-task online RL training split (zero overlap with eval_120)
│   ├── sft_trajectories/       # Sanitized Stage 1 SFT corpus (350 trajectories, 126 disjoint tasks, 852 -> 639 turns)
│   └── non_llm_models/         # Zero-leak Ridge & GBDT + Per-Family Best baseline model artifacts
├── docs/                       # Teaser visual assets & standalone interactive project page HTML
└── tests/                      # Automated verification suite (imports, verifier, split disjointness, SFT plan, smoke solve)
```

</details>

---

## Two-Stage Post-Training

Audit the Stage 1 zero-leak check and exact `852 -> 639` balanced turn selection on CPU without loading model weights:

```bash
python scripts/train_sft.py configs/sft_qwen35_9b.json --dry-run-plan
```

Run the full two-stage pipeline (identical configs &amp; scripts for `Qwen3.5-9B` and `DeepSeek-R1-Distill-Llama-8B`):

```bash
# Stage 1: Trajectory SFT (4 GPUs/NPUs FSDP; <4 NPU-hours)
torchrun --nproc_per_node=4 scripts/train_sft.py configs/sft_qwen35_9b.json
# (or configs/sft_llama8b.json)

# Stage 2a: Build 2-level Tree GRPO advantages with r_C shaping & bounded task weights (0.45/0.43/0.12)
python scripts/build_tree_grpo_dataset.py \
  --root-episodes runs/tree_grpo_iter01/root_episodes.json \
  --branch-episodes runs/tree_grpo_iter01/branch_episodes.json \
  --q-refs data/train_136/TRAIN_POOL.json \
  --output runs/tree_grpo_iter01/tree_samples.json

# Stage 2b: DAPO-clipped Tree GRPO LoRA update (28,672-token window)
torchrun --nproc_per_node=4 scripts/train_tree_grpo.py configs/tree_grpo_9b.json
# (or configs/tree_grpo_llama8b.json)
```

> **Note on Stage 1 SFT corpus (`data/sft_trajectories/TRAJECTORIES_SFT.jsonl.gz`)**: Contains 350 sanitized verified trajectories spanning **126 disjoint training tasks** (124 from `TRAIN_POOL.json` plus 2 additional disjoint hop-5 STPRBH certification tasks, `OP-0381` and `OP-0382`, all verified zero-overlap with `eval_120`). First-turn loss masking on 75 recovery trajectories is materialized directly as `step[0]["supervision"] = None` (852 eligible turns), and `scripts/train_sft.py` deterministically selects the exact **639 balanced turns** (`F: 56, Q: 475, C: 108`).

---

## Citation

```bibtex
@article{cao2026orpick,
  title   = {{ORPick}: Benchmarking {LLM} Agents for Real-Time Solver Control in Operations Research},
  author  = {Cao, Xianqi and Liu, Yang and Zhou, Tianqi and Yao, Yi and Mei, Yunhe and
             Li, Shaomin and Chen, Zhe and Zhang, Jianshen and Qi, Yongzhi and Shen, Zuo-Jun Max},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/XianqiCAO/ORPick}
}
```

## Licensing

Code is licensed under **Apache-2.0**; newly authored benchmark manifests, metadata, and generated instances are licensed under **CC BY 4.0** (upstream public OR benchmark instances are redistributed or referenced under their original academic terms).
