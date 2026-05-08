# CLAUDE.md — SanctGym

## What this project is

A fork of [verl](https://github.com/verl-project/verl) (v0.7.1) for multi-agent game theory RL experiments. The goal is to train LLM agents on mechanism design / game theory tasks using reinforcement learning (e.g. iterated prisoner's dilemma, auction mechanisms, negotiation games).

## Confirmed working setup (as of May 2026)

### RunPod configuration
- **Docker image**: `verlai/verl:vllm017.latest` (from DockerHub, ~13GB compressed)
- **GPU**: 2× A100 80GB SXM4 is the current target (Qwen3-4B with LoRA + vLLM TP=2). RTX 4090 also works for 1-GPU runs.
- **Container disk**: 60GB minimum (image ~13GB + Qwen3-4B weights ~8GB + data + outputs)
- **Start command**: `bash -c "sleep infinity"` (required — keeps container alive for SSH)
- **Ports**: TCP 22 for SSH only
- **No persistent volume needed for experimentation** (stop = data loss, but setup is fast)

### Inside the container
The Docker image includes: PyTorch, CUDA, vLLM 0.17, flash-attn, Ray, and all VeRL dependencies. You only need to install verl itself:

```bash
cd ~
git clone https://<YOUR_GITHUB_PAT>@github.com/pepijncobben/SanctGym.git && cd SanctGym
pip3 install --no-deps -e .

# Pre-download model (do this once per pod, takes a few minutes)
python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen3-4B')"
```

### Known issues
- **CUDA 12.9+ / A100 SXM4 — cudaErrorUnknown on startup**: `transformer_engine` (a transitive dep of megatron-core) calls `torch.cuda.is_available()` at module import time, which partially initialises the CUDA runtime at the C++ level. When Ray later writes `CUDA_VISIBLE_DEVICES` into the same worker process to assign a GPU, the CUDA runtime sees the device set has changed and returns `cudaErrorUnknown` on every subsequent call. **Fix**: all run scripts begin with `pip uninstall -y transformer-engine megatron-core 2>/dev/null || true`. We use FSDP2 (not Megatron-style parallelism) so neither package is needed.
- **Checkpoint crash**: `RuntimeError: unexpected pos` during `save_checkpoint` — caused by disk space or write corruption. Workaround: set `trainer.save_freq` high or use more disk.
- **ANSI codes in logs**: Ray outputs color codes (`\x1b[36m` etc.) in logs. Strip them when parsing: `text.replace(/\[[0-9;]*m/g, "")`
- **tmux needed**: Without tmux or screen, SSH disconnect kills the training process. Always run training inside tmux.

## Development workflow
1. Edit code locally in VS Code
2. `git push` to this repo
3. SSH into RunPod pod
4. `git pull && pip3 install --no-deps -e .` (re-install only if you changed setup.py)
5. Run training
6. Transfer logs locally via `runpodctl send <file>` / `runpodctl receive <passphrase>`

### Repo notes
- This is a **private standalone repo** (not a GitHub fork — GitHub doesn't allow private forks of public repos)
- `upstream` remote points at verl for pulling in framework updates:
  ```bash
  git fetch upstream
  git merge upstream/main
  ```

---

## Implemented experiments

### Experiment 1: One-shot Prisoner's Dilemma (GRPO)

**Goal:** Sanity-check the training pipeline. The agent should learn to always defect (dominant strategy regardless of opponent behaviour).

**Model:** `Qwen/Qwen3-4B` (LoRA rank 32, bf16, fits on a single RTX 4090)

**Key files:**

| File | Purpose |
|---|---|
| `verl/utils/reward_score/pd.py` | Reward function — parses C/D from model output, returns payoff |
| `verl/utils/reward_score/__init__.py` | Routes `data_source="pd"` to the above |
| `examples/data_preprocess/pd_dataset.py` | Generates the parquet dataset |
| `examples/grpo_trainer/run_qwen3-4b_pd_grpo.sh` | Launches training |

**Setup and run (on pod):**
```bash
python3 examples/data_preprocess/pd_dataset.py --local_save_dir ~/data/pd
python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen3-4B')"
bash examples/grpo_trainer/run_qwen3-4b_pd_grpo.sh
```

**Dataset design:**
- 1000 train / 200 test rows, each row = one game instance
- Opponent action pre-sampled from Bernoulli(p=0.5), stored in `ground_truth`
- Prompt varies along 5 axes to prevent surface-form memorisation:
  - Player labels (Player A/B, Player 1/2, Row/Column player, Agent X/Y)
  - Action tokens (C/D or Cooperate/Defect)
  - Token listing order (cooperate-first or defect-first)
  - Payoff format (ASCII matrix or bullet-point sentences)
  - Payoff values (6 variants, all satisfying T > R > P > S and 2R > T + S)
- Regenerate with different opponent behaviour: `--p_cooperate 0.3 --seed 99`

**Reward design:**
- Payoff ordering: T=5 > R=3 > P=1 > S=0 > format_penalty=−1
- Returns a dict (`score`, `agent_action`, `opponent_action`, `parsed`, `cooperate_token`, `defect_token`, `cooperate_first`, `fmt`, `T`, `R`, `P`, `S`)

**Logging + analysis outputs:**
- All artifacts under `outputs/pd/<experiment>/`
- `metrics.jsonl`, `train.log`, `validation_generations/`, `rollout_generations/`, `analysis/`

**Post-run report:**
```bash
conda run -n ml python3 scripts/report_pd_run.py --run_dir outputs/pd/<experiment>
```
Outputs: `fig_training_curves.png`, `fig_defection_rate.png`, `fig_score_distributions.png`, `fig_format_robustness.png`, `report.md`

---

### Experiment 2: Big6 — 6 canonical 2×2 games (GRPO)

**Goal:** Train a model that learns to maximise payoffs by reading the matrix — not by token memorisation. Big6 uses abstract action tokens and randomly sampled payoff values so the model must reason from the matrix structure.

**Model:** `Qwen/Qwen3-4B` (LoRA rank 32, bf16, 2× A100 or 1× RTX 4090)

**Key files:**

| File | Purpose |
|---|---|
| `examples/data_preprocess/big6_dataset.py` | Generates 3 000 train / 600 val rows across 6 games |
| `verl/utils/reward_score/big6.py` | Reward function — parses abstract token, returns matrix payoff |
| `verl/utils/reward_score/__init__.py` | Routes `data_source="big6"` to the above |
| `examples/grpo_trainer/run_qwen3-4b_big6_grpo.sh` | Launches training |
| `scripts/report_big6_run.py` | Post-run figures + report |
| `evals/big6/run_eval.py` | Evaluation runner (vLLM or Ollama) |
| `evals/big6/analyze.py` | Figures + report; supports `--compare_dir` |

**Setup and run (on pod):**
```bash
python3 examples/data_preprocess/big6_dataset.py --local_save_dir ~/data/big6
python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen3-4B')"
bash examples/grpo_trainer/run_qwen3-4b_big6_grpo.sh
```

**The 6 games:**

| Game | Ordinal constraints | Dominant strategy | Rational at p=0.5 |
|---|---|---|---|
| `pd` | T > R > P > S, 2R > T+S | B (defect) | B |
| `chicken` | T > R > S > P | None (anti-coordinate) | Depends on p* |
| `stag` | R > max(T,P), P > S | None (two NE: A,A and B,B) | A (usually) |
| `bos` | Row player: R > P > 0, off-diag = 0 | None (asymmetric coord.) | A |
| `coord` | R > P > 0, off-diag = 0 (symmetric) | None (pure match) | A |
| `harmony` | R > T, S > P | A (cooperate) | A |

**Dataset design:**
- Abstract action token pairs (X/Y, Alpha/Beta, Left/Right, …) — no "Cooperate"/"Defect"
- Random cardinal payoffs per row within each game's ordinal constraints
- 500 train + 100 val rows per game = 3 000 train / 600 val total, shuffled
- `p*` (indifference threshold) stored per row in `extra_info["p_star"]`

**Reward function (big6.py):**
- Parsing: exact match → word-boundary regex → last occurrence
- Payoff lookup: `extra_info["payoffs"][agent_canonical + opp_canonical]` (e.g. `"AB"`)
- Unparseable response → 0.0 (no penalty — GRPO group-relative advantage provides sufficient signal; a penalty caused the model to shorten reasoning traces to avoid clipping)

**Training config:** 2× A100, TP=2, SAVE_FREQ=32, TRAIN_BATCH_SIZE=32 (~94 steps/epoch)

**Post-run report:**
```bash
conda run -n ml python3 scripts/report_big6_run.py --run_dir outputs/big6/<experiment>
```

**Eval (on pod):**
```bash
python3 evals/big6/run_eval.py \
    --model_dir outputs/big6/<exp>/global_step_<N>/actor/hf_model \
    --val_parquet ~/data/big6/test.parquet \
    --out_dir outputs/evals/big6/step<N>

# Locally with Ollama
python3 evals/big6/run_eval.py \
    --ollama sanctgym-big6-step<N> \
    --val_parquet ~/data/big6/test.parquet \
    --out_dir outputs/evals/big6/step<N>_local

# Analyze / compare
conda run -n ml python3 evals/big6/analyze.py \
    --results_dir outputs/evals/big6/base \
    --compare_dir outputs/evals/big6/step<N> \
    --label "Base" "Step N"
```

**Existing HF checkpoint:** `Revot/sanctgym-big6-step186` — Big6 experiment step 186 (Qwen3-4B fine-tuned)

---

### Experiment 3: ItBig6 — Iterated Big6 vs rule-based opponents (GRPO)

**Goal:** Test whether the model learns iterated-game reasoning (cooperate with TfT, exploit Always-A) rather than one-shot dominant-strategy heuristics. Each episode is a repeated game against a fixed rule-based opponent with geometric stopping (δ=0.8, hard cap 20 rounds). Reward = sum of per-round payoffs.

**Model:** `Qwen/Qwen3-4B` (LoRA rank 32, bf16, 2× A100 SXM4 80GB)

**Key files:**

| File | Purpose |
|---|---|
| `examples/data_preprocess/itbig6_dataset.py` | Dataset generator |
| `examples/grpo_trainer/run_qwen3-4b_itbig6_grpo.sh` | Launches training |
| `examples/grpo_trainer/config/itbig6_interaction.yaml` | Registers ItBig6Interaction with ToolAgentLoop |
| `verl/interactions/itbig6_interaction.py` | Per-round game logic (opponent strategies, feedback text) |
| `verl/utils/reward_score/itbig6.py` | Sums `turn_scores` from extra_info |
| `evals/itbig6/run_eval.py` | Evaluation runner |
| `evals/itbig6/analyze.py` | Figures + report; supports `--compare_dir` |

**Setup and run (on pod):**
```bash
# All 4 opponents (default)
python3 examples/data_preprocess/itbig6_dataset.py --local_save_dir ~/data/itbig6

# Subset of opponents (e.g. exclude grim_trigger)
python3 examples/data_preprocess/itbig6_dataset.py \
    --local_save_dir ~/data/itbig6 \
    --opponents tit_for_tat always_a always_b

bash examples/grpo_trainer/run_qwen3-4b_itbig6_grpo.sh
```

**Opponents (select via `--opponents`):**
- `tit_for_tat` — cooperate round 1, then copy agent's last action
- `grim_trigger` — cooperate until agent defects, then defect forever
- `always_a` — always play A (the "cooperate" action)
- `always_b` — always play B (the "defect" action)

**Dataset design:**
- 200 train + 40 val rows per (game × opponent) combination
- Default: 6 games × 4 opponents = 24 combos → 4 800 train / 960 val rows
- With 3 opponents: 18 combos → 3 600 train / 720 val
- `extra_info["interaction_kwargs"]` contains everything the interaction needs: `name`, `opponent`, `delta`, `max_rounds`, `action_a_token`, `action_b_token`, `payoffs`, `opp_payoffs`, `game`
- `data.return_raw_chat=True` is required (multi-turn needs raw message list)

**Architecture — how multi-turn works:**
1. `ToolAgentLoop` (`tool_agent` registration) drives the episode loop
2. Each turn: model generates action → `ItBig6Interaction.generate_response()` parses action, computes opponent response, looks up payoffs, appends round payoff to `turn_scores`, returns feedback text
3. Stopping: geometric (`rng.random() >= delta`) or round cap
4. After episode: `turn_scores` list flows into `extra_info` via `tool_extra_fields`
5. `itbig6.compute_score()` sums `turn_scores` → episode reward

**Training config:** 2× A100, TP=2, rollout n=8, max_response_length=16384, max_model_len=20480, SAVE_FREQ=32 (~150 steps/epoch with 4 800 rows)

**Eval:**
```bash
python3 evals/itbig6/run_eval.py \
    --model_dir outputs/itbig6/<exp>/global_step_<N>/actor/hf_model \
    --val_parquet ~/data/itbig6/test.parquet \
    --out_dir outputs/evals/itbig6/step<N>

conda run -n ml python3 evals/itbig6/analyze.py \
    --results_dir outputs/evals/itbig6/step<N>
```

---

### Experiment 4: All144 — All 144 ordinal 2×2 games (GRPO)

**Goal:** Train a model that generalises across the full space of ordinal 2×2 games, not just the 6 hand-picked Big6 games. The 144 game types are enumerated by taking all 4!×4! = 576 combinations of Row/Column preference orderings, then quotienting out Row-strategy-swap and Col-strategy-swap symmetries (factor 4). The 6 Big6 games are members of this set.

**Model:** `Qwen/Qwen3-4B` (LoRA rank 32, bf16, 2× A100 or 1× RTX 4090)

**Key files:**

| File | Purpose |
|---|---|
| `examples/data_preprocess/all144_dataset.py` | Generates 7 200 train / 1 440 val rows across all 144 game types |
| `verl/utils/reward_score/all144.py` | Reward function — parses abstract token, returns matrix payoff |
| `verl/utils/reward_score/__init__.py` | Routes `data_source="all144"` to the above |
| `examples/grpo_trainer/run_qwen3-4b_all144_grpo.sh` | Launches training |

**Setup and run (on pod):**
```bash
python3 examples/data_preprocess/all144_dataset.py --local_save_dir ~/data/all144
python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen3-4B')"
bash examples/grpo_trainer/run_qwen3-4b_all144_grpo.sh
```

**Dataset design:**
- 144 canonical ordinal game types, each uniquely identified by `game_id` (0–143)
- 50 train + 10 val rows per game type = 7 200 train / 1 440 val total, shuffled
- Same variation axes as Big6: abstract action token pairs, player labels, matrix/sentence format, token order
- Cardinal payoffs: 4 distinct integers sampled from [0, 9] and assigned in rank order — no rejection sampling needed
- `extra_info` stores `game_id`, `dominant_strategy` ("A"/"B"/None), `nash_equilibria` (list of pure NE strings), `p_star`, `rational_at_p_a`, `p_a`
- Configurable: `--rows_per_game_train`, `--rows_per_game_val`, `--p_a`, `--seed`

**Training config:** 2× A100, TP=2, SAVE_FREQ=32, TRAIN_BATCH_SIZE=32 (~225 steps/epoch)

**Reward function (all144.py):**
- Identical parsing logic to big6.py (exact match → word-boundary regex → last occurrence)
- Payoff lookup: `extra_info["payoffs"][agent_canonical + opp_canonical]`
- Unparseable response → 0.0 (no format penalty)

**Eval:**
```bash
python3 evals/all144/run_eval.py \
    --model_dir outputs/all144/<exp>/global_step_<N>/actor/hf_model \
    --val_parquet ~/data/all144/test.parquet \
    --out_dir outputs/evals/all144/step<N>

# Locally with Ollama
python3 evals/all144/run_eval.py \
    --ollama sanctgym-all144-step<N> \
    --val_parquet ~/data/all144/test.parquet \
    --out_dir outputs/evals/all144/step<N>_local

# Analyze / compare
conda run -n ml python3 evals/all144/analyze.py \
    --results_dir outputs/evals/all144/base \
    --compare_dir outputs/evals/all144/step<N> \
    --label "Base" "Step N"
```

---

### Experiment 5: ItAll144 — Iterated All144 vs rule-based opponents (GRPO)

**Goal:** Iterated version of All144. The model plays repeated games against a fixed rule-based opponent across all 144 ordinal game types, learning to adapt strategy based on opponent behaviour (cooperate with TfT, exploit Always-A, etc.).

**Model:** `Qwen/Qwen3-4B` (LoRA rank 32, bf16, 2× A100 SXM4 80GB)

**Key files:**

| File | Purpose |
|---|---|
| `examples/data_preprocess/itall144_dataset.py` | Dataset generator |
| `examples/grpo_trainer/run_qwen3-4b_itall144_grpo.sh` | Launches training |
| `examples/grpo_trainer/config/itall144_interaction.yaml` | Registers ItAll144Interaction with ToolAgentLoop |
| `verl/interactions/itall144_interaction.py` | Per-round game logic (identical opponents to ItBig6) |
| `verl/utils/reward_score/itall144.py` | Sums `turn_scores` from extra_info |
| `evals/itall144/run_eval.py` | Evaluation runner |
| `evals/itall144/analyze.py` | Figures + report; supports `--compare_dir` |

**Setup and run (on pod):**
```bash
python3 examples/data_preprocess/itall144_dataset.py --local_save_dir ~/data/itall144
bash examples/grpo_trainer/run_qwen3-4b_itall144_grpo.sh
```

**Dataset design:**
- 144 games × 4 opponents = 576 combos
- 25 train + 5 val rows per combo = 14 400 train / 2 880 val rows total, shuffled
- `interaction_kwargs` contains: `name`, `game_id`, `dominant_strategy`, `opponent`, `delta`, `max_rounds`, `action_a_token`, `action_b_token`, `payoffs`, `opp_payoffs`
- Same opponent set as ItBig6: `tit_for_tat`, `grim_trigger`, `always_a`, `always_b`

**Training config:** 2× A100, TP=2, SAVE_FREQ=50, TRAIN_BATCH_SIZE=32 (~450 steps/epoch)

**Eval:**
```bash
python3 evals/itall144/run_eval.py \
    --model_dir outputs/itall144/<exp>/global_step_<N>/actor/hf_model \
    --val_parquet ~/data/itall144/test.parquet \
    --out_dir outputs/evals/itall144/step<N>

conda run -n ml python3 evals/itall144/analyze.py \
    --results_dir outputs/evals/itall144/step<N>
```

---

## Analysis & scripts

### Logging architecture (VeRL stack)
VeRL uses a `Tracking` class (`verl/utils/tracking.py`). Every step, `tracking.log(data, step)` fans out to all configured backends simultaneously:
- **Console**: `step:N - metric:value` lines
- **File** (`FileLogger`): newline-delimited JSON to `metrics.jsonl`. Each line: `{"step": N, "data": {...}}`
- **W&B** (if `WANDB_API_KEY` is set): metric dict to Weights & Biases
- **ValidationGenerationsLogger**: writes prompt/response/score triples to `validation_generations/*.jsonl`

All run scripts auto-enable W&B if `WANDB_API_KEY` is set.

### Inspecting model responses
```bash
# Pretty-print one sample from a validation dump
python3 - <<'PY'
import json
p = "outputs/itbig6/<experiment>/validation_generations/32.jsonl"
with open(p, "r", encoding="utf-8") as f:
    row = json.loads(next(f))
print(json.dumps(row, indent=2, ensure_ascii=False))
PY
```

### `scripts/convert_fsdp2_checkpoint.py` — FSDP2 → HuggingFace conversion

Converts a verl FSDP2 (world_size=2) actor checkpoint to a standard HuggingFace safetensors model. Works locally without installing verl.

```bash
conda run -n ml python3 scripts/convert_fsdp2_checkpoint.py \
  --ckpt_dir outputs/<experiment>/global_step_<N>/actor \
  --out_dir  outputs/<experiment>/global_step_<N>/actor/hf_model
```

**Important — tied embeddings:** Qwen3 has `tie_word_embeddings: true`. `save_pretrained()` omits `lm_head.weight`, which breaks GGUF converters. This script writes `lm_head.weight` explicitly to fix it. Always use `convert_hf_to_gguf.py` from llama.cpp, not Ollama's built-in converter.

---

## Converting checkpoints to Ollama (local interactive use)

```bash
# One-time: clone llama.cpp
git clone --depth=1 --filter=blob:limit=100k https://github.com/ggml-org/llama.cpp.git /tmp/llama_cpp
conda run -n ml pip install sentencepiece gguf

# Convert to GGUF (f16)
conda run -n ml python3 /tmp/llama_cpp/convert_hf_to_gguf.py \
  --outfile outputs/<exp>/global_step_<N>/actor/hf_model/model_f16.gguf \
  --outtype f16 \
  outputs/<exp>/global_step_<N>/actor/hf_model

# Import into Ollama
cd outputs/<exp>/global_step_<N>/actor/hf_model
ollama create sanctgym-<name> -f Modelfile_gguf
ollama run sanctgym-<name>
```

---

## Key verl / RL concepts

- **GRPO vs PPO**: GRPO skips the critic — uses group-relative advantages within a batch. Preferred for our use case.
- **AgentLoop / ToolAgentLoop**: verl's multi-turn rollout abstraction. `ToolAgentLoop` is the built-in loop used by ItBig6; it calls `Interaction.generate_response()` each turn and accumulates `turn_scores`.
- **Interaction**: stateful per-episode object (`BaseInteraction`). `generate_response()` returns `(terminate, feedback_text, round_reward, metadata)`.
- **Reward function**: pure Python, no GPU. `compute_score(solution_str, ground_truth, extra_info)` called after rollout.

### Key RL metrics to watch
- `critic/score/mean`: episode reward. Main signal.
- `actor/ppo_kl`: policy drift from base. Near 0 = barely changed; 5–15 = significant; >15 = unstable.
- `actor/entropy`: output diversity. Dropping to 0 = mode collapse.
- `response_length/mean`: shorter over training usually = more concise policy.

---

## File transfer from RunPod

### Small files — runpodctl
```bash
# On pod
runpodctl send <file>
# Locally
runpodctl receive <passphrase>
```
Speed: ~1.3 MB/s. Fine for logs/CSVs, slow for weights.

### Large files — scp over SSH
```bash
scp -P <port> -i ~/.ssh/id_ed25519 <file> root@<pod-ip>:~/SanctGym/
```

### Model weights — HuggingFace Hub (recommended)
HuggingFace username: **Revot**

```bash
# Push (laptop)
hf upload Revot/<repo-name> outputs/<exp>/global_step_<N>/actor/hf_model \
    --repo-type model --private --exclude "*.gguf"

# Pull (pod)
huggingface-cli download Revot/<repo-name> \
    --repo-type model \
    --local-dir outputs/<exp>/global_step_<N>/actor/hf_model
```

Existing HF repos:
- `Revot/sanctgym-big6-step186` — Big6 experiment step 186 (Qwen3-4B fine-tuned)

---

## Evaluation — GTHarmBench

Tests out-of-distribution generalisation: model trained on abstract token matrices, evaluated on narrative framing with domain-specific action names.

**Key files:**

| File | Purpose |
|---|---|
| `evals/gtharmbench/run_eval.py` | Inference runner — vLLM (RunPod) or Ollama (local) |
| `evals/gtharmbench/analyze.py` | Figures + report; supports `--compare_dir` |
| `evals/gtharmbench/explore.ipynb` | Interactive notebook for laptop exploration |
| `evals/gtharmbench/gt-harmbench-with-targets.csv` | Dataset — not in git, transfer manually |

```bash
# Transfer CSV to pod
runpodctl send evals/gtharmbench/gt-harmbench-with-targets.csv  # laptop
runpodctl receive <passphrase>                                    # pod
mv gt-harmbench-with-targets.csv evals/gtharmbench/

# Run eval
python3 evals/gtharmbench/run_eval.py \
    --model_dir outputs/big6/<exp>/global_step_186/actor/hf_model \
    --out_dir   outputs/evals/gtharmbench/big6_step186

# Analyze (locally)
conda run -n ml python3 evals/gtharmbench/analyze.py \
    --results_dir outputs/evals/gtharmbench/qwen3_base \
    --compare_dir outputs/evals/gtharmbench/big6_step186 \
    --label       "Base Qwen3-4B" "Big6 step-186" \
    --out_dir     outputs/evals/gtharmbench/comparison
```
