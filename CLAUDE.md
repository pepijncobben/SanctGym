# CLAUDE.md — SanctGym

## What this project is

A fork of [verl](https://github.com/verl-project/verl) (v0.7.1) for multi-agent game theory RL experiments. The goal is to train LLM agents on mechanism design / game theory tasks using reinforcement learning (e.g. iterated prisoner's dilemma, auction mechanisms, negotiation games).

## Confirmed working setup (as of May 2026)

### RunPod configuration
- **Docker image**: `verlai/verl:vllm017.latest` (from DockerHub, ~13GB compressed)
  - **Warning**: this tag is mutable — it was updated to PyTorch 2.10+cu129 / vLLM 0.17.0 in May 2026. If the image changes again, fixes in the codebase may need updating.
- **GPU**: 4× A100 80GB SXM for ItBig6 full run; 2× A100 for smoke tests and Big6
- **Container disk**: 60GB minimum (image ~13GB + Qwen3-4B weights ~8GB + data + outputs)
- **Start command**: `bash -c "sleep infinity"` (required — keeps container alive for SSH)
- **Ports**: TCP 22 for SSH only
- **No persistent volume needed** (stop = data loss, but setup is fast — all data is auto-generated)

### Inside the container — first-time setup
```bash
# 1. Install tmux
apt update && apt install -y tmux && tmux

# 2. Clone repo
cd ~
git clone https://<YOUR_GITHUB_PAT>@github.com/pepijncobben/SanctGym.git && cd SanctGym
pip3 install --no-deps -e .

# 3. Set up secrets
cp scripts/activate.sh.example scripts/activate.sh  # or create manually
# Edit scripts/activate.sh to export WANDB_API_KEY and HF_TOKEN
source scripts/activate.sh

# 4. Pre-download model
python3 -c "import transformers; transformers.pipeline('text-generation', model='Qwen/Qwen3-4B')"
```

### scripts/activate.sh
Run `source scripts/activate.sh` after every SSH session. It exports secrets and runs
`pip uninstall -y transformer-engine megatron-core` (fixes CUDA init race on A100).

**Critical**: `transformer-engine` must be uninstalled before any training. The run scripts do this automatically, but `activate.sh` does it at session start as a safety net.

### Known issues
- **Checkpoint crash**: `RuntimeError: unexpected pos` during `save_checkpoint` — caused by disk space or write corruption. Workaround: set `trainer.save_freq` high or use more disk.
- **ANSI codes in logs**: Ray outputs color codes in logs. Strip them when parsing.
- **tmux needed**: Without tmux or screen, SSH disconnect kills the training process. Always run training inside tmux.
- **TP_SIZE must divide attention heads**: Qwen3-4B has 14 heads — valid TP sizes are 1, 2, 7, 14. Using TP_SIZE=4 crashes vLLM.

## Development workflow
1. Edit code locally in VS Code
2. `git push` to this repo
3. SSH into RunPod pod
4. `git pull && pip3 install --no-deps -e .` (re-install only if you changed setup.py)
5. Run training
6. Transfer logs locally via `runpodctl send <file>` / `runpodctl receive <passphrase>`

> **Before launching any training run:** always explicitly tell the user which base model
> is being used (check `actor_rollout_ref.model.path` in the run script) and confirm it
> matches the intended experiment. Previous GRPO runs used `Qwen/Qwen3-4B`; SFT used
> `Qwen/Qwen3.5-4B` — easy to mix up.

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
bash examples/grpo_trainer/run_qwen3-4b_pd_grpo.sh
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

**Reward design:**
- Payoff ordering: T=5 > R=3 > P=1 > S=0 > format_penalty=−1
- Returns a dict (`score`, `agent_action`, `opponent_action`, `parsed`, `cooperate_token`, `defect_token`, `cooperate_first`, `fmt`, `T`, `R`, `P`, `S`) for richer logging

---

### Experiment 2: Big6 — 6 canonical 2×2 games (GRPO)

**Goal:** Train a model that learns to maximise payoffs by reading the matrix — not by token memorisation.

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
source scripts/activate.sh
# Smoke test (5 steps, ~8 min)
N_STEPS=5 bash examples/grpo_trainer/run_qwen3-4b_big6_smoke.sh
# Full run (~94 steps, 1 epoch)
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

---

### Experiment 3: Chicken with explicit p_a (GRPO)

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

**Suggestions for bumping up rational% in Chicken (for the next researcher):**

1. **Train longer on Chicken-only without p_a** — with p_a=0.5 fixed, the model can implicitly learn the empirical opponent frequency and converge to the deterministic best response.
2. **Reward mixed strategy directly** — reward `-|P(A) - p*|` where P(A) is the empirical frequency of action A across the n=8 GRPO rollouts per prompt.
3. **Iterated Chicken with adaptive opponent** — maps onto the existing `itbig6` framework.
4. **Population-based training** — train against a diverse population of opponents with different fixed p_a values.

---

### Experiment 4: ItBig6 — Iterated Big6 with rule-based opponents (GRPO)

**Goal:** Train a model to play repeated 2×2 games across 6 canonical game types against rule-based opponents, learning multi-round strategies (cooperation, punishment, exploitation).

**Model:** `Qwen/Qwen3-4B` (LoRA rank 32, bf16, 4× A100)

**Key files:**

| File | Purpose |
|---|---|
| `examples/data_preprocess/itbig6_dataset.py` | Generates dataset — 4800 train / 960 val rows (200/combo × 24 combos) |
| `verl/utils/reward_score/itbig6.py` | Reward function — sums per-round payoffs from `turn_scores` |
| `verl/interactions/itbig6_interaction.py` | Live opponent — runs the game turn-by-turn during rollout |
| `examples/grpo_trainer/config/itbig6_interaction.yaml` | Interaction config wired into the rollout |
| `examples/grpo_trainer/run_qwen3-4b_itbig6_smoke.sh` | Smoke test script |
| `examples/grpo_trainer/run_qwen3-4b_itbig6_grpo.sh` | Full training script |

**Opponents (4 strategies × 6 games = 24 combos):**
- `always_a` — always plays A
- `always_b` — always plays B
- `tit_for_tat` — cooperates round 1, then mirrors agent's last action
- `grim_trigger` — cooperates until agent ever defects, then defects forever

**Episode structure:**
- Each episode is one (game, opponent) combo played for multiple rounds
- Continuation probability `delta=0.8` per round (expected ~5 rounds), hard cap at 20
- Agent sees full history after each round; reward = sum of all round payoffs
- Context length is gracefully handled: if the conversation exceeds `max_model_len`, the episode terminates early and `context_exceeded=1.0` is logged to W&B

**How to run — smoke test (verify pipeline, ~15 min on 2× A100):**
```bash
source scripts/activate.sh
export HF_TOKEN=<your_token>
export HF_REPO=<HF_USERNAME>/sanctgym-itbig6-smoke

# 1 step, validate after step 1, save checkpoint at step 1, upload to HF
N_STEPS=1 TEST_FREQ=1 SAVE_FREQ=1 bash examples/grpo_trainer/run_qwen3-4b_itbig6_smoke.sh
```

**How to run — full training (~20h on 4× A100):**
```bash
source scripts/activate.sh
export HF_TOKEN=<your_token>
export HF_REPO=<HF_USERNAME>/sanctgym-itbig6   # repo created automatically if it doesn't exist

bash examples/grpo_trainer/run_qwen3-4b_itbig6_grpo.sh
```

The full run script:
- Auto-generates the dataset (200 rows/combo)
- Trains for 1 epoch (~150 steps) with `N_GPUS=4`, `TP_SIZE=2`
- Saves checkpoints at step ~150 (end of epoch)
- Converts each checkpoint to HuggingFace format and uploads to `HF_REPO` as a named revision
- Pod does **not** auto-stop by default; set `STOP_POD=1` to enable auto-stop after upload

**W&B metrics to watch:**
- `critic/score/mean` — mean total episode payoff (main signal)
- `val-aux/itbig6/mean_payoff/mean` — mean per-round payoff (normalized for episode length)
- `val-aux/itbig6/parsed/mean` — fraction of episodes with at least 1 scored round
- `val-aux/itbig6/context_exceeded/mean` — fraction of episodes cut short by context limit (should be low)
- `actor/entropy` — drops to ~0 = mode collapse
- `actor/ppo_kl` — should stay in 0.1–5 range

**HuggingFace checkpoint uploads:**
The full run script uploads each saved checkpoint automatically after training:
```bash
export HF_TOKEN=hf_xxxxxxxxxxxx
export HF_REPO=<HF_USERNAME>/sanctgym-itbig6
bash examples/grpo_trainer/run_qwen3-4b_itbig6_grpo.sh
```
Each checkpoint is uploaded as a separate revision (e.g. `global_step_150`) to the same repo.

---

## Analysis & evaluation scripts

These scripts run locally (no GPU needed beyond loading a checkpoint for eval).
They live in `scripts/` and are self-contained — no verl import chain required.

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

### `scripts/eval_generalization.py` — cross-game generalization evaluation

Evaluates one or more checkpoints on multiple 2-player strategic games.

```bash
conda run -n ml python3 scripts/eval_generalization.py \
  --model outputs/<exp>/global_step_31/actor/hf_model \
           outputs/<exp>/global_step_465/actor/hf_model \
  --label step31 step465 \
  --out_dir outputs/<exp>/analysis \
  --n_samples 50 --device cpu
```

### `scripts/report_pd_run.py` — post-training research report (PD experiment)

```bash
conda run -n ml python3 scripts/report_pd_run.py \
  --run_dir outputs/sanctgym_pd/<experiment>
```

---

## Converting checkpoints to Ollama (local interactive use)

After converting with `convert_fsdp2_checkpoint.py`, use llama.cpp's official converter:

```bash
git clone --depth=1 --filter=blob:limit=100k https://github.com/ggml-org/llama.cpp.git /tmp/llama_cpp
conda run -n ml pip install sentencepiece gguf

conda run -n ml python3 /tmp/llama_cpp/convert_hf_to_gguf.py \
  --outfile outputs/<exp>/global_step_465/actor/hf_model/model_f16.gguf \
  --outtype f16 \
  outputs/<exp>/global_step_465/actor/hf_model

cd outputs/<exp>/global_step_465/actor/hf_model
ollama create sanctgym-itbig6-step150 -f Modelfile_gguf
ollama run sanctgym-itbig6-step150
```

---

## Project architecture

### Key verl concepts
- **Reward function**: Python function that takes model output and returns a score. See `verl/utils/reward_score/gsm8k.py` for the pattern.
- **GRPO vs PPO**: GRPO skips the critic model entirely — uses group-relative advantages. Simpler and preferred for our use case.
- **AgentLoop / ItBig6Interaction**: verl's multi-turn rollout abstraction. The interaction class (`verl/interactions/itbig6_interaction.py`) acts as the live opponent, scoring each round and deciding when to terminate.

### Key RL metrics to watch
- `critic/score/mean`: reward. The main signal.
- `actor/ppo_kl`: policy drift from base model. Near 0 = barely changed. 5-15 = significant drift. >15 = potentially unstable.
- `actor/entropy`: output diversity. Dropping toward 0 = mode collapse (bad).
- `response_length/mean`: shorter over training usually means the model learned to be concise.

## File transfer from RunPod

### Small files (logs, CSVs) — runpodctl
```bash
# On pod
runpodctl send <file>
# Locally
runpodctl receive <passphrase>
```

### Large files (model weights) — HuggingFace Hub (recommended)
HuggingFace username: **\<HF_USERNAME\>** (replace with your own, e.g. `ColombanD`)

Push after checkpoint conversion:
```bash
huggingface-cli upload <HF_USERNAME>/<repo-name> outputs/<exp>/global_step_<N>/actor/hf_model \
    --repo-type model --private --token $HF_TOKEN
```

Pull on pod:
```bash
huggingface-cli download <HF_USERNAME>/<repo-name> \
    --repo-type model \
    --local-dir outputs/<exp>/global_step_<N>/actor/hf_model
```

Existing HF model repos:
- `<HF_USERNAME>/sanctgym-big6-step186` — Big6 experiment, step 186 (fine-tuned Qwen3-4B)
- `<HF_USERNAME>/sanctgym-itbig6` — ItBig6 experiment checkpoints (one revision per step)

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
| `evals/gtharmbench/gt-harmbench-with-targets.csv` | Dataset — not in git, transfer manually |

**Run eval (on pod, inside tmux):**
```bash
python3 evals/gtharmbench/run_eval.py \
    --model_dir Qwen/Qwen3-4B \
    --out_dir   outputs/evals/gtharmbench/qwen3_base

python3 evals/gtharmbench/run_eval.py \
    --model_dir outputs/itbig6/<experiment>/global_step_150/actor/hf_model \
    --out_dir   outputs/evals/gtharmbench/itbig6_step150
```

**Analyze results (locally):**
```bash
conda run -n ml python3 evals/gtharmbench/analyze.py \
    --results_dir outputs/evals/gtharmbench/qwen3_base \
    --compare_dir outputs/evals/gtharmbench/itbig6_step150 \
    --label       "Base Qwen3-4B" "ItBig6 step-150" \
    --out_dir     outputs/evals/gtharmbench/comparison
```
