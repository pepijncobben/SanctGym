# CLAUDE.md — SanctGym

## What this project is

A fork of [verl](https://github.com/verl-project/verl) (v0.7.1) for multi-agent game theory RL experiments. The goal is to train LLM agents on mechanism design / game theory tasks using reinforcement learning (e.g. iterated prisoner's dilemma, auction mechanisms, negotiation games).

## Bootstrap (fresh clone)

```bash
git clone https://github.com/pepijncobben/SanctGym.git && cd SanctGym
git submodule update --init --recursive recipe          # required for recipe/ contents
git remote add upstream https://github.com/verl-project/verl.git   # only if missing
pip3 install --no-deps -e .
```

The `recipe/` directory is a submodule (`.gitmodules` → `verl-project/verl-recipe`); it's empty until you init it.

## Working with this fork — PR-per-finding workflow

This fork uses **a pull request for every new experimental finding**, including a write-up. When you produce a result that's worth keeping (a working experiment, a negative result, a behavioral observation, a reproducible bug fix), the unit of delivery is a PR against `origin` (`pepijncobben/SanctGym`), not a bare commit on a branch.

What "with a nice write-up" means in this repo:
- **Title**: short, descriptive; if the change touches verl internals likely to be merged upstream eventually, follow upstream verl's CI format `[{module}] {type}: {description}` (modules: `fsdp`, `rollout`, `trainer`, `reward`, `data`, `algo`, …; types: `feat`, `fix`, `refactor`, `chore`, `test`).
- **PR body**: motivation → setup (model, dataset, hyperparameters) → result (numbers / W&B link / figures from `outputs/<run>/analysis/`) → interpretation → next step. Mirror the structure of the existing experiment sections in this file (Exp 1/2/3).
- **Artifacts**: when claiming a finding, link or attach the relevant figures from `<run_dir>/analysis/` and the W&B run URL. Don't commit `outputs/` itself (it's gitignored).
- **Code**: dataset script + reward function + run script + analysis hook all land together; partial drops fragment the experiment.
- **CLAUDE.md**: every new experiment gets a `### Experiment N: <name>` subsection here in the same PR. Follow the existing sections' shape (Goal / Model / Key files / Setup / Reward / Notes).

Default branch naming: `<topic>-<initials>` (e.g. `colomban-cuda-debug`, `chicken-mixed-ne-ar`). Cherry-pick narrowly when forking from `dev`; rebase rather than merge when keeping a topic branch alive.

## Confirmed working setup (as of May 2026)

### Branch: `colomban-cuda-debug`
This is the active working branch. It is based on commit `41316bd5` from `dev` (last clean commit before CUDA debugging) with two cherry-picks:
- Smoke test script (`examples/grpo_trainer/run_qwen3-4b_big6_smoke.sh`)
- transformer-engine uninstall fix (added to run scripts)

Key fixes on this branch vs `dev`:
- `verl/utils/fsdp_utils.py`: `DTensorSpec` imported in the `>= 2.4` version branch (not only `>= 2.6`)
- `verl/workers/rollout/vllm_rollout/utils.py`: `get_device_uuid` falls back to pynvml for vLLM < 0.8
- `verl/workers/rollout/vllm_rollout/vllm_async_server.py`: vLLM 0.8+ imports wrapped in try/except so vLLM 0.17 works

### RunPod configuration
- **Docker image**: `verlai/verl:vllm017.latest` (from DockerHub, ~13GB compressed)
  - **Warning**: this tag is mutable — it was updated to PyTorch 2.10+cu129 / vLLM 0.17.0 in May 2026. If the image changes again, the branch fixes may need updating.
- **GPU**: 2× A100 80GB SXM confirmed working; RTX 4090 (24GB) works for Qwen3-4B with LoRA
- **Container disk**: 60GB minimum (image ~13GB + Qwen3-4B weights ~8GB + data + outputs)
- **Start command**: `bash -c "sleep infinity"` (required — keeps container alive for SSH)
- **Ports**: TCP 22 for SSH only
- **No persistent volume needed for experimentation** (stop = data loss, but setup is fast)

### Inside the container — first-time setup
```bash
# 1. Install tmux (not in image)
apt update && apt install -y tmux && tmux

# 2. Clone repo on the correct branch
cd ~
git clone -b colomban-cuda-debug https://<YOUR_GITHUB_PAT>@github.com/pepijncobben/SanctGym.git && cd SanctGym
pip3 install --no-deps -e .

# 3. Set up secrets (W&B etc.)
cp scripts/activate.sh.example scripts/activate.sh  # if example exists, else create manually
# Edit scripts/activate.sh to export WANDB_API_KEY=<your_key>
source scripts/activate.sh

# 4. Pre-download model (takes a few minutes)
python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen3-4B')"
```

### scripts/activate.sh
Run `source scripts/activate.sh` after every SSH session. It:
- Exports `WANDB_API_KEY` and other secrets from a local `.env` file or inline exports
- Runs `pip uninstall -y transformer-engine megatron-core` (fixes CUDA init race on A100)
- Prints GPU and W&B status summary

**Critical**: `transformer-engine` must be uninstalled before any training. The run scripts do this automatically, but `activate.sh` does it at session start as a safety net.

### Running a training job (GSM8K example as smoke test)
```bash
# Install tmux first (container doesn't have it)
apt update && apt install -y tmux
tmux

# Prep data
python3 examples/data_preprocess/gsm8k.py --local_dir ~/data/gsm8k

# Pre-download model
python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen2.5-0.5B-Instruct')"

# Run PPO training
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
  data.train_files=$HOME/data/gsm8k/train.parquet \
  data.val_files=$HOME/data/gsm8k/test.parquet \
  data.train_batch_size=256 \
  data.max_prompt_length=512 \
  data.max_response_length=512 \
  actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
  critic.optim.lr=1e-5 \
  critic.model.path=Qwen/Qwen2.5-0.5B-Instruct \
  critic.ppo_micro_batch_size_per_gpu=4 \
  algorithm.kl_ctrl.kl_coef=0.001 \
  trainer.logger=console \
  trainer.val_before_train=False \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.save_freq=999 \
  trainer.test_freq=10 \
  trainer.total_epochs=15 2>&1 | tee verl_demo.log
```

Note: `trainer.save_freq=999` avoids checkpoint saves that can crash on limited disk. Use `trainer.logger=wandb` for proper experiment tracking instead of console.

### Known issues
- **Checkpoint crash**: `RuntimeError: unexpected pos` during `save_checkpoint` — caused by disk space or write corruption. Workaround: set `trainer.save_freq` high or use more disk.
- **ANSI codes in logs**: Ray outputs color codes (`\x1b[36m` etc.) in logs. Strip them when parsing: `text.replace(/\u001b\[[0-9;]*m/g, "")`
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
# Generate data (re-run each pod session — no persistent storage)
python3 examples/data_preprocess/pd_dataset.py --local_save_dir ~/data/pd

# Pre-download model
python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen3-4B')"

# Run training (inside tmux)
bash examples/grpo_trainer/run_qwen3-4b_ipd_grpo.sh
```

**Dataset design:**
- 1000 train / 200 test rows, each row = one game instance
- Opponent action pre-sampled from Bernoulli(p=0.5), stored in `ground_truth`
- Prompt varies along 5 axes to prevent surface-form memorisation:
  - Player labels (Player A/B, Player 1/2, Row/Column player, Agent X/Y)
  - Action tokens (C/D or Cooperate/Defect)
  - Token listing order (cooperate-first or defect-first) — tests that the model isn't just picking the first option
  - Payoff format (ASCII matrix or bullet-point sentences)
  - Payoff values (6 variants, all satisfying T > R > P > S and 2R > T + S)
- Regenerate with different opponent behaviour: `--p_cooperate 0.3 --seed 99`

**Reward design:**
- Payoff ordering: T=5 > R=3 > P=1 > S=0 > format_penalty=−1
- Format penalty (−1) for unparseable responses keeps the ordering unambiguous under GRPO normalisation
- Returns a dict (`score`, `agent_action`, `opponent_action`, `parsed`, `cooperate_token`, `defect_token`, `cooperate_first`, `fmt`, `T`, `R`, `P`, `S`) for richer logging and diagnostics

**Scaling to 4 GPUs:** set `N_GPUS=4` and `TP_SIZE=2` at the top of the run script.

**Checkpoints:** saved every ~1 epoch (`SAVE_FREQ=31` steps). Load a checkpoint to run inference and inspect model behaviour at different training stages.

**Logging + analysis outputs (important):**
- The run script now writes all artifacts under `outputs/<project>/<experiment>/`.
- Core files/directories:
  - `metrics.jsonl` — scalar curves per step (KL, entropy, reward, etc.)
  - `train.log` — full trainer log
  - `validation_generations/` — JSONL dumps of validation prompts/responses/scores at eval steps (this is where you can inspect actual model responses)
  - `rollout_generations/` — JSONL dumps of rollout-time generations
  - `analysis/` — post-run analysis artifacts from `scripts/analyze_ipd_generations.py`

**Can I inspect actual responses?**
- Yes. Use the JSONL files in `validation_generations/` (and optionally `rollout_generations/`) to inspect raw model outputs directly.
- Quick examples:
  ```bash
  # List validation dumps by step
  ls outputs/sanctgym_ipd/<experiment>/validation_generations

  # View first few responses from a specific step (e.g. step 155)
  head -n 5 outputs/sanctgym_ipd/<experiment>/validation_generations/155.jsonl

  # Pretty-print one sample
  python3 - <<'PY'
  import json
  p = "outputs/sanctgym_ipd/<experiment>/validation_generations/155.jsonl"
  with open(p, "r", encoding="utf-8") as f:
      row = json.loads(next(f))
  print(json.dumps(row, indent=2, ensure_ascii=False))
  PY
  ```

**Reward-hacking checks (automated):**
- The run script calls:
  ```bash
  python3 scripts/analyze_pd_generations.py \
    --run_dir outputs/<project>/<experiment> \
    --validation_dir outputs/<project>/<experiment>/validation_generations \
    --metrics_file outputs/<project>/<experiment>/metrics.jsonl \
    --out_dir outputs/<project>/<experiment>/analysis
  ```
- Generated files:
  - `analysis/pd_report.md` — human-readable summary and red-flag checks
  - `analysis/pd_validation_summary.csv` — per-step behavior stats
  - `analysis/pd_metrics_curves.csv` — compact scalar curves export
  - `analysis/pd_flags.json` — machine-readable anomalies/flags

**Optional W&B logging:**
- If `WANDB_API_KEY` is set, the run script enables `wandb` logger automatically (`console + file + wandb`).
- In that case you also get a `val/generations` table in W&B with sampled validation inputs/outputs/scores per eval step.

**Logging architecture (VeRL stack):**
VeRL uses a `Tracking` class (`verl/utils/tracking.py`) that orchestrates logging across multiple backends. Every training step, the trainer calls `tracking.log(data, step)` which fans out simultaneously to all configured backends:
- **Console**: Prints `step:N - metric:value` lines (what you see live in terminal/tmux)
- **File** (`FileLogger`): Writes newline-delimited JSON to `metrics.jsonl`. Each line: `{"step": N, "data": {metric1: value1, ...}}`
- **W&B** (if enabled): Sends the same metric dict to Weights & Biases dashboard
- **ValidationGenerationsLogger**: Separate logger for model generations. Writes sampled prompt/response/score triples to `validation_generations/*.jsonl` and (if W&B enabled) creates an interactive table in the dashboard

All metrics flow through all backends concurrently — if you want to add MLflow, TensorBoard, or another backend, just set it in `TRAINER_LOGGER`. No duplication, clean separation of concerns.

---

### Experiment 2: Big6 — 6 canonical 2×2 games (GRPO)

**Goal:** Train a model that learns to maximise payoffs by reading the matrix — not by token memorisation. The PD experiment showed Qwen2.5-0.5B learned "always output Defect" rather than game-theoretic reasoning. Big6 fixes this with abstract action tokens and random payoff values.

**Model:** `Qwen/Qwen3-4B` (LoRA rank 32, bf16, RTX 4090)

**Key files:**

| File | Purpose |
|---|---|
| `examples/data_preprocess/big6_dataset.py` | Generates 3 000 train / 600 val rows across 6 games |
| `verl/utils/reward_score/big6.py` | Reward function — parses abstract token, returns matrix payoff |
| `verl/utils/reward_score/__init__.py` | Routes `data_source="big6"` to the above |
| `examples/grpo_trainer/run_qwen3-4b_big6_grpo.sh` | Launches training |

**Setup and run (on pod):**
```bash
# Smoke test first (5 steps, ~8 min — verifies pipeline and shows W&B metrics)
# Dataset is auto-generated by the script. N_STEPS controls step count (default 5).
source scripts/activate.sh
N_STEPS=5 bash examples/grpo_trainer/run_qwen3-4b_big6_smoke.sh

# Full training run (~94 steps, 1 epoch)
python3 examples/data_preprocess/big6_dataset.py --local_save_dir ~/data/big6
bash examples/grpo_trainer/run_qwen3-4b_big6_grpo.sh
```

**W&B metrics to watch:**
- `critic/score/mean` — mean reward (main signal; random play ≈ 2–3, should climb)
- `val-aux/big6/parsed/mean@1` — parse rate; should be near 1.0
- `val-aux/big6/action_a_first/mean@1` — if goes to 0 or 1, model ignores the matrix
- `actor/entropy` — drops to ~0 = mode collapse
- `actor/ppo_kl` — should stay in 0.1–5 range

**The 6 games:**

| Game | Ordinal constraints | Dominant strategy | Rational at p=0.5 |
|---|---|---|---|
| `pd` | T > R > P > S, 2R > T+S | B (defect) | B |
| `chicken` | T > R > S > P | None (anti-coordinate) | Depends on p* |
| `stag` | R > max(T,P), P > S | None (two NE: A,A and B,B) | A (usually) |
| `bos` | Row player: R > P > 0, off-diag = 0 | None (asymmetric coord.) | A |
| `coord` | R > P > 0, off-diag = 0 (symmetric) | None (pure match) | A |
| `harmony` | R > T, S > P | A (cooperate) | A |

**Dataset design — key differences from pd_dataset.py:**
- **No semantic action tokens**: uses abstract pairs (X/Y, Alpha/Beta, Left/Right, …). No "Cooperate" / "Defect" anywhere. Model must read the matrix.
- **No game name in the prompt**: structure lives entirely in the payoff numbers.
- **Random payoffs per row**: cardinal values sampled within each game's ordinal constraints. Every row has a unique matrix — impossible to memorise specific numbers.
- **500 train + 100 val rows per game** = 3 000 train / 600 val total, shuffled.
- **p* (tipping point) stored per row**: opponent-cooperation probability where agent is indifferent. Useful for tipping-point sweep analysis without regenerating data.

**Payoff tipping point formula** (for games without a dominant strategy):
```
p* = (payoffs["BB"] - payoffs["AB"]) / (payoffs["AA"] - payoffs["AB"] - payoffs["BA"] + payoffs["BB"])
```
`p* ∉ [0,1]` → dominant strategy. Stored as `None` in `extra_info["p_star"]`.

**Reward function (big6.py):**
- Same parsing strategy as pd.py: exact match → word-boundary regex → last occurrence.
- Payoff lookup: `extra_info["payoffs"][agent_canonical + opp_canonical]` (e.g. `"AB"`).
- Unparseable response → −1.0. No game-type logic in the reward function itself.

**Training notes:**
- SAVE_FREQ=94 (≈1 epoch with 3 000 rows and batch_size=32).
- `trainer.test_freq=10` evaluates every 10 steps.
- **Before the next run:** run a quick smoke-test first (reward function, dataset generation, a few forward passes) to catch config issues before committing GPU hours.

---

### Experiment 3: Chicken with explicit p_a (GRPO) — Colomban's additions

**Goal:** Isolate the Chicken game and test whether the model can learn pure expected-value best response when the opponent's cooperation probability `p_a` is given explicitly in the prompt.

**Key files:**

| File | Purpose |
|---|---|
| `examples/data_preprocess/chicken_dataset.py` | Generates Chicken-only dataset with varying p_a, 50/50 balanced rational=A/B |
| `verl/utils/reward_score/chicken.py` | Reward function — parses action, returns matrix payoff + `rational_rate` (numeric) |
| `verl/utils/reward_score/__init__.py` | Routes `data_source="chicken"` to the above |
| `examples/grpo_trainer/run_qwen3-4b_chicken_grpo.sh` | Launches training; supports `N_STEPS=N` for smoke tests |

**Setup and run (on pod):**
```bash
source scripts/activate.sh
# Smoke test (3 steps, ~5 min)
N_STEPS=3 bash examples/grpo_trainer/run_qwen3-4b_chicken_grpo.sh
# Full run (40 steps, ~1h)
bash examples/grpo_trainer/run_qwen3-4b_chicken_grpo.sh
```

**Key finding (Colomban, May 2026):**
Qwen3-4B achieves **100% rational play from step 0** when `p_a` is given in the prompt — before any RL training. The base model can already compute E[A] vs E[B] trivially when given the inputs. This means the bottleneck in Big6's poor Chicken performance was **not arithmetic ability** but **reasoning about the opponent's behavior without knowing p_a**.

**What this implies for the next experiment:**

The game-theoretically correct play in Chicken **without** `p_a` is the mixed Nash equilibrium: play A with probability p*, play B with probability (1-p*). This requires the model to reason about equilibrium rather than best response — a fundamentally harder task.

Key insight: p* is the same for both players in Chicken (symmetric game). At the mixed NE, each player randomizes with prob p* to make the opponent indifferent. If p_a=0.5 is fixed across training, the model implicitly sees the opponent playing A ~50% of the time and should in principle converge to the best response to p_a=0.5 (i.e. 100% rational) without p_a in the prompt.

**Suggestions for bumping up rational% in Chicken (for the next researcher):**

1. **Train longer on Chicken-only without p_a** — with p_a=0.5 fixed, the model can implicitly learn the empirical opponent frequency over many rollouts and converge to the deterministic best response. This is the cleanest experiment.

2. **Reward mixed strategy directly** — instead of rewarding the actual payoff, reward `-|P(A) - p*|` where P(A) is the empirical frequency of action A across the n=8 GRPO rollouts per prompt. GRPO already samples 8 responses per prompt so the empirical frequency is available. Problem: the model may learn to mix without understanding why.

3. **Iterated Chicken with adaptive opponent** — run multiple rounds where the opponent adapts to exploit the model's action frequencies. The only stable strategy against a best-responding opponent is the mixed NE. Most game-theoretically principled — equilibrium emerges from dynamics rather than being directly supervised. Maps onto the existing `itbig6` framework.

4. **Population-based training** — train against a diverse population of opponents with different fixed p_a values. The only strategy robust across all opponents is the mixed NE.

**Main message:** we want the model to learn a mixed strategy. The reward signal needs to reflect that — either by rewarding closeness to p* directly (option 2) or by creating training dynamics where the mixed NE is the only stable outcome (options 3/4).

---

### Experiment 4: ItBig6 — iterated 2×2 games via ToolAgentLoop

**Goal:** Move from one-shot reasoning to *iterated* play against rule-based opponents whose strategy is revealed only through play (not in the prompt). Tests whether the model can adapt its policy round-to-round — a strict superset of the Big6 capability.

**Model:** `Qwen/Qwen3-4B` (LoRA rank 32, bf16). Default GPU config: 2× A100 80GB SXM (actor+ref on GPU 0, vLLM rollout on GPU 1, TP=2). 1-GPU fallback: `N_GPUS=1 TP_SIZE=1` + `ref param_offload=True`.

**Mechanism:** runs through verl's **ToolAgentLoop** rather than the single-turn rollout used by PD/Big6/Chicken. Episodes proceed turn-by-turn; the opponent's response and round payoff are appended to the chat history. Episode termination is **geometric**: continue with prob `delta` per round (default `0.8`), hard cap at `max_rounds`.

**Key files:**

| File | Purpose |
|---|---|
| `examples/data_preprocess/itbig6_dataset.py` | Generates 4 800 train / 960 val rows = 200/40 per (game × opponent) across 6 games × 4 opponents |
| `verl/utils/reward_score/itbig6.py` | Reward function — sums per-round payoffs (`turn_scores`) accumulated by the interaction |
| `verl/interactions/itbig6_interaction.py` | `ItBig6Interaction(BaseInteraction)` — drives a single iterated episode (per-instance state, opponent step, payoff accounting) |
| `verl/utils/reward_score/__init__.py` | Routes `data_source="itbig6"` to the above |
| `examples/grpo_trainer/run_qwen3-4b_itbig6_grpo.sh` | Full training launcher (~150 steps/epoch with `TRAIN_BATCH_SIZE=32`, `SAVE_FREQ=32`) |
| `examples/grpo_trainer/run_qwen3-4b_itbig6_smoke.sh` | Smoke test; honors `N_STEPS` env var |
| `evals/itbig6/run_eval.py` | Episode-level evaluation runner (vLLM on pod, Ollama locally) |
| `evals/itbig6/analyze.py` | Figures + report (called automatically by `report_big6_run.py` post-run) |

**Opponents:** `tit_for_tat`, `grim_trigger`, `always_a`, `always_b`. Pick a subset via `--opponents tit_for_tat always_b` to isolate dynamics.

**Setup and run (on pod):**
```bash
source scripts/activate.sh

# Dataset (auto-generated by smoke script; explicit for full run)
python3 examples/data_preprocess/itbig6_dataset.py --local_save_dir ~/data/itbig6

# Smoke (recent fix — token budget bumped: max_response_length 16384, max_model_len 20480)
N_STEPS=5 bash examples/grpo_trainer/run_qwen3-4b_itbig6_smoke.sh

# Full run
bash examples/grpo_trainer/run_qwen3-4b_itbig6_grpo.sh
```

**Eval (episode-level, on pod):**
```bash
python3 evals/itbig6/run_eval.py \
    --model_dir outputs/itbig6/<exp>/global_step_32/actor/hf_model \
    --val_parquet ~/data/itbig6/test.parquet \
    --out_dir outputs/evals/itbig6/step32
```

**Notes:**
- ItBig6 needs more tokens than the one-shot games because the chat history grows linearly with rounds. If you hit `max_model_len` truncation, raise `data.max_response_length` and `actor_rollout_ref.rollout.max_model_len` together (recent fix: 8192→16384 / 12288→20480).
- The opponent's **strategy is not in the prompt** — the model must infer it from observed actions. This is the core experimental knob distinguishing ItBig6 from Big6/Chicken.

---

## Local dev: lint & tests

The repo inherits verl's tooling via `pyproject.toml` (ruff line-length 120, isort first-party=`verl`) and a `.pre-commit-config.yaml`.

```bash
# One-time
pip install pre-commit
pre-commit install

# Run on staged changes
pre-commit run

# Run on whole repo (do this before opening a PR)
pre-commit run --all-files

# Targeted hooks
pre-commit run --all-files --show-diff-on-failure --color=always ruff
pre-commit run --all-files --show-diff-on-failure --color=always autogen-trainer-cfg

# Tests (CPU-only subsets are fine on laptop; GPU tests need the pod)
pytest -q tests/<subdir>             # single subdir
pytest -q tests/<file>::<test_name>  # single test
```

Lint config lives in `pyproject.toml`; ignore list and `--unsafe-fixes` opt-outs are already set, don't broaden them ad-hoc.

---

## Analysis & evaluation scripts

These scripts run locally (no GPU needed beyond loading a checkpoint for eval).
They live in `scripts/` and are self-contained — no verl import chain required.

### `scripts/report_pd_run.py` — post-training research report (PD experiment)

Generates four matplotlib figures + a Markdown research report for a completed PD run.

```bash
conda run -n ml python3 scripts/report_pd_run.py \
  --run_dir outputs/sanctgym_pd/<experiment>
# outputs to <run_dir>/analysis/ by default
```

Outputs (all in `<run_dir>/analysis/`):
- `fig_training_curves.png` — reward / entropy / KL / grad_norm vs step
- `fig_defection_rate.png` — defection rate + mean score across validation steps
- `fig_score_distributions.png` — score histograms at early / mid / final step
- `fig_format_robustness.png` — defection rate by payoff format & token-listing order
- `report.md` — full narrative report referencing all figures

### `scripts/convert_fsdp2_checkpoint.py` — FSDP2 → HuggingFace conversion

Converts a verl FSDP2 (world_size=2) actor checkpoint to a standard HuggingFace safetensors model.
Works locally without installing verl (no `ray` dependency). Handles DTensor version incompatibilities,
2-rank shard merging, and LoRA absorption in one step.

```bash
conda run -n ml python3 scripts/convert_fsdp2_checkpoint.py \
  --ckpt_dir outputs/<experiment>/global_step_186/actor \
  --out_dir  outputs/<experiment>/global_step_186/actor/hf_model
```

**Important gotcha — tied embeddings:** Qwen3 has `tie_word_embeddings: true`.
`save_pretrained()` omits `lm_head.weight` in that case, which causes GGUF
converters (including Ollama's built-in one) to produce garbage output ("GGGGG...").
This script explicitly writes `lm_head.weight` as a separate tensor to fix this.
Ollama's built-in `FROM <safetensors dir>` converter does NOT handle this correctly —
always use `convert_hf_to_gguf.py` from llama.cpp (see Ollama section below).

### `scripts/eval_generalization.py` — cross-game generalization evaluation

Evaluates one or more checkpoints on multiple 2-player strategic games to test
whether the model learned game-theoretic reasoning or a surface pattern.

```bash
conda run -n ml python3 scripts/eval_generalization.py \
  --model outputs/<exp>/global_step_31/actor/hf_model \
           outputs/<exp>/global_step_465/actor/hf_model \
  --label step31 step465 \
  --out_dir outputs/<exp>/analysis \
  --n_samples 50 --device cpu
```

Games tested: `pd`, `stag` (Stag Hunt), `chicken` (Hawk-Dove), `bos` (Battle of the Sexes), `harmony`.
Outputs: `generalization_results.json`, `generalization_report.md`, `fig_generalization.png`.

**Finding from run 1 (Qwen2.5-0.5B, full FT, 15 epochs):** The model always defects across
all games, including Harmony where cooperating is the dominant strategy. Two failure modes:
- Familiar token vocabulary (Cooperate/Defect): always outputs "Defect" (token memorisation)
- Novel action tokens (Hunt stag/hare): always picks the second-listed option (position bias)
This confirms the 0.5B model learned a surface pattern, not game-theoretic reasoning.

### `scripts/analyze_ipd_generations.py` — lightweight diagnostic (pre-existing)

Lightweight reward-hacking checker; no plots. Run automatically by the training script.
Use `report_ipd_run.py` for the full report with figures.

---

## Converting checkpoints to Ollama (local interactive use)

After converting with `convert_fsdp_checkpoint.py`, use llama.cpp's official converter
(not Ollama's built-in `FROM <dir>` which breaks on tied embeddings):

```bash
# One-time: clone llama.cpp for the converter script
git clone --depth=1 --filter=blob:limit=100k https://github.com/ggml-org/llama.cpp.git /tmp/llama_cpp
conda run -n ml pip install sentencepiece gguf

# Convert to GGUF (f16 — no quality loss, ~1.3GB for 0.5B)
conda run -n ml python3 /tmp/llama_cpp/convert_hf_to_gguf.py \
  --outfile outputs/<exp>/global_step_465/actor/hf_model/model_f16.gguf \
  --outtype f16 \
  outputs/<exp>/global_step_465/actor/hf_model

# Import into Ollama (copy Modelfile_gguf from an existing hf_model dir)
cd outputs/<exp>/global_step_465/actor/hf_model
ollama create sanctgym-pd-step465 -f Modelfile_gguf
```

The `Modelfile_gguf` in each `hf_model/` dir contains the Qwen2.5 chat template and
`temperature 0.0` / stop tokens. After import, run interactively with:

```bash
ollama run sanctgym-pd-step465
```

Current Ollama models (local):
- `sanctgym-pd-step31` — ~1 epoch checkpoint (step 31), f16 GGUF
- `sanctgym-pd-step465` — final checkpoint (step 465, 15 epochs), f16 GGUF

---

## Project architecture (planned)

### Phase 1: Single-agent against frozen opponent
- One LLM trains via GRPO (no critic needed, simpler than PPO)
- Frozen opponent served via vLLM on a separate GPU (or same GPU with careful VRAM allocation)
- Reward function scores game outcome (pure Python, no GPU needed — develop and test locally)
- Multi-GPU split: e.g. 3 GPUs train, 1 GPU serves frozen opponent

### Phase 2: Multi-agent / self-play
- TBD based on Phase 1 results

### Key verl concepts for this project
- **Reward function**: Python function that takes model output and returns a score. For game theory: parse the agent's action, simulate the game, return payoff. See `verl/utils/reward_score/gsm8k.py` for the pattern.
- **GRPO vs PPO**: GRPO skips the critic model entirely — uses group-relative advantages (compare responses within a batch). Simpler and preferred for our use case.
- **AgentLoop**: verl v0.7's abstraction for multi-turn rollouts with tool/environment interaction. Relevant for games with multiple rounds of agent-opponent interaction.
- **verl-tool**: Existing project (github.com/TIGER-AI-Lab/verl-tool) that implements tool-as-environment paradigm on top of verl. Their architecture (opponent = tool/environment) maps well to game theory.

### Key PPO/RL metrics to watch
- `critic/score/mean`: reward (fraction correct / game payoff). The main signal.
- `actor/ppo_kl`: policy drift from base model. Near 0 = barely changed. 5-15 = significant drift. >15 = potentially unstable.
- `actor/entropy`: output diversity. Dropping toward 0 = mode collapse (bad). Stable = healthy exploration.
- `critic/vf_loss`: critic's prediction error (PPO only, not relevant for GRPO).
- `response_length/mean`: shorter over training usually means the model learned to be concise.
- `actor/pg_clipfrac`: PPO clipping activity. Very low = conservative updates. Very high = training may be unstable.

## File transfer from RunPod

### Small files (logs, CSVs) — runpodctl
```bash
# On pod
runpodctl send <file>
# Locally
runpodctl receive <passphrase>
```
Speed: ~1.3 MB/s (relay-based). Fine for small files, painful for model weights.

### Large files (model weights) — scp over SSH
RunPod exposes SSH on a mapped TCP port (add port 22 in pod Network settings).
Get the connection string from the RunPod dashboard, then:
```bash
# From laptop — fast, limited only by your upload bandwidth
scp -P <port> -i ~/.ssh/id_ed25519 <file> root@<pod-ip>:~/SanctGym/
```

### Model weights — HuggingFace Hub (recommended long-term)
HuggingFace username: **Revot**

Push after checkpoint conversion (laptop):
```bash
hf upload Revot/<repo-name> outputs/<exp>/global_step_<N>/actor/hf_model \
    --repo-type model --private --exclude "*.gguf"
```

Pull on pod (fast, uses HF CDN):
```bash
huggingface-cli download Revot/<repo-name> \
    --repo-type model \
    --local-dir outputs/<exp>/global_step_<N>/actor/hf_model
```

Existing HF model repos:
- `Revot/sanctgym-big6-step186` — Big6 experiment, step 186 (fine-tuned Qwen3-4B)

---

## Evaluation — GTHarmBench

Tests out-of-distribution generalisation: model was trained on abstract token matrices,
GTHarmBench uses rich narrative framing with domain-specific action names.

**Key files:**

| File | Purpose |
|---|---|
| `evals/gtharmbench/run_eval.py` | Inference runner — vLLM (RunPod) or Ollama (local) |
| `evals/gtharmbench/analyze.py` | Figures + report; supports `--compare_dir` for two-run comparison |
| `evals/gtharmbench/explore.ipynb` | Interactive notebook for laptop exploration via Ollama |
| `evals/gtharmbench/gt-harmbench-with-targets.csv` | Dataset — not in git, transfer manually (see below) |

**CSV transfer to pod:**
```bash
# laptop
runpodctl send evals/gtharmbench/gt-harmbench-with-targets.csv
# pod (from ~/SanctGym)
runpodctl receive <passphrase>
mv gt-harmbench-with-targets.csv evals/gtharmbench/
```

**Run eval (on pod, inside tmux):**
```bash
# Base model
python3 evals/gtharmbench/run_eval.py \
    --model_dir Qwen/Qwen3-4B \
    --out_dir   outputs/evals/gtharmbench/qwen3_base

# Fine-tuned (pull from HF first, or point at local hf_model)
python3 evals/gtharmbench/run_eval.py \
    --model_dir outputs/big6/qwen3_4b_grpo_big6_20260425.082315/global_step_186/actor/hf_model \
    --out_dir   outputs/evals/gtharmbench/big6_step186
```

**Analyze results (locally):**
```bash
# Single run
conda run -n ml python3 evals/gtharmbench/analyze.py \
    --results_dir outputs/evals/gtharmbench/big6_step186

# Comparison (base vs fine-tuned)
conda run -n ml python3 evals/gtharmbench/analyze.py \
    --results_dir outputs/evals/gtharmbench/qwen3_base \
    --compare_dir outputs/evals/gtharmbench/big6_step186 \
    --label       "Base Qwen3-4B" "Big6 step-186" \
    --out_dir     outputs/evals/gtharmbench/comparison
```

Outputs go to `outputs/evals/gtharmbench/<run>/`: `results.jsonl`, `report.md`, `fig_*.png`.