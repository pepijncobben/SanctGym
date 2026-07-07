# ItPdSdpo pod-testing runbook

SDPO (Self-Distillation Policy Optimization) on iterated Prisoner's Dilemma. This runbook
sequences the pod validation so GPU time is spent efficiently — each milestone isolates one
class of risk. **Everything local-testable is already verified** (feedback/mask logic, loss
math, config parsing, orchestration); the milestones below are the parts that need a GPU.

## Setup (once per pod)

```bash
apt update && apt install -y tmux && tmux
cd ~ && git clone https://<PAT>@github.com/pepijncobben/SanctGym.git && cd SanctGym
git checkout colomban-sdpo-itpd     # the SDPO branch — clone lands on default (dev), not this
pip3 install --no-deps -e .
source scripts/activate.sh          # exports WANDB_API_KEY / HF_TOKEN, uninstalls transformer-engine
```

## Milestone 0 — legacy-path multi-turn works (de-risked, but confirm)

We established that `use_legacy_worker_impl` controls only the *training worker*, not rollout
(rollout always goes through `AgentLoopManager`), so multi-turn interaction should work on the
legacy path. Confirm cheaply with the itbig6 **smoke** script (auto-sizes a tiny dataset to
N_STEPS), with the legacy flag flipped to enable:

```bash
# edit examples/grpo_trainer/run_qwen3-4b_itbig6_smoke.sh line ~118:
#   trainer.use_legacy_worker_impl=disable  ->  enable
N_STEPS=2 bash examples/grpo_trainer/run_qwen3-4b_itbig6_smoke.sh
```

Note: the *full* run_qwen3-4b_itbig6_grpo.sh does NOT read N_STEPS — use the smoke script here.

**Watch:** rounds actually play (rollout logs show multi-turn), `val-aux/itbig6/parsed` > 0.
**If it fails:** the whole legacy-path assumption is wrong — stop and reassess before SDPO.

## Precondition check — does the teacher outplay the student? (do before any full run)

SDPO only learns if conditioning on the feedback log raises payoff. Pure-distillation has no
GRPO fallback, so this gates everything.

```bash
python3 evals/itpd_sdpo/precondition_check.py \
    --backend vllm --model_dir Qwen/Qwen3-4B \
    --n_per_opponent 10 --out outputs/itpd_sdpo/precond_qwen3_4b.json
```

**PASS:** `mean delta (teacher-student) > 0`. **FAIL:** escalate feedback to Tier 2 (add a
one-line description of the opponent's realized pattern to `format_feedback_log`) and re-run.

## Milestone 1 — SDPO loss in isolation (OPTIONAL; only if Milestone 2 crashes in the loss)

Skip this by default and go straight to Milestone 2 (the real path). run_itpd_sdpo.sh hardcodes
the itpd_sdpo data paths and enables multi_turn, so pointing it at the single-turn `pd` dataset
requires script edits — not a clean one-command run. Its only purpose is to separate "does the
SDPO teacher/loss plumbing run" from "does the multi-turn feedback wiring run". Come back here
ONLY if Milestone 2 fails specifically inside `update_policy` / `compute_self_distillation_loss`,
to confirm whether the loss itself or the IPD feedback wiring is at fault. Doing so means copying
run_itpd_sdpo.sh, setting `data.train_files=~/data/pd/...`, `multi_turn.enable=False`, and
removing the interaction_config_path.

## Milestone 2 — full itpd_sdpo pipeline (multi-turn, known-good model)

The real deliverable path, still on Qwen3-4B to isolate mechanism from the new model.

```bash
MODEL_PATH=Qwen/Qwen3-4B N_STEPS=3 TRAIN_BATCH_SIZE=8 SAVE_FREQ=3 TEST_FREQ=3 \
    bash examples/sdpo_trainer/run_itpd_sdpo.sh
```

**Watch (in W&B / metrics.jsonl):**
- `critic/score/mean` — mean episode payoff (main signal).
- `self_distillation/fully_masked_episode_fraction` — fraction of episodes fully masked
  (short episodes, < 3 rounds). If high, most rollouts contribute nothing to SDPO — consider
  raising `delta` or filtering short episodes.
- `self_distillation/masked_token_fraction` — fraction of response tokens masked.
- `actor/grad_norm` — finite, not exploding.
- Inspect `rollout_generations/` — confirm the teacher context (feedback log) looks right and
  the per-round transcript is being surfaced (payoff_history/opponent_moves in the batch).

**Likely first-failure points to check first (all GPU-only, unverified until here):**
1. Transcript surfacing: are `payoff_history`/`agent_moves`/`opponent_moves` actually in
   `non_tensor_batch`? (Added wiring in `tool_agent_loop._handle_interacting_state` +
   `agent_loop.py` default_extra_keys.) If missing, feedback logs fall back to plain prompt and
   masks go all-zero.
2. Teacher/student token-length alignment: `teacher_input_ids = cat([teacher_prompt, responses])`
   must have the response tokens aligned the same as the student's — check shapes match in
   `_maybe_build_itpd_sdpo_batch`.
3. Ref/teacher colocation: SDPO forces `Role.ActorRolloutRef` (legacy path). Confirm
   `self.actor.teacher_module` is set (fsdp_workers wiring) and `_update_teacher` runs.

**Milestone 2 RESULT (2026-07-07): PASSED.** On 2xA100, Qwen3-4B, tiny smoke config, 2 steps
completed with sane SDPO metrics: `actor/grad_norm=0.19` (finite), `masked_token_fraction=0.81`,
`fully_masked_episode_fraction=0.31`, `empty_target_batch=0.0`, val `parsed=1.0`. All three
first-failure points above cleared. The mechanism is validated; efficacy (does it learn) still
needs the precondition check + a longer run.

## Real-run tuning (before scaling up)

The launch script's *defaults* are already real-run values (`DELTA=0.8`, `MAX_ROUNDS=20`,
`ROLLOUT_N=8`, `TRAIN_BATCH_SIZE=16`, 200 rows/opponent) — the tiny smoke numbers came only
from env overrides. So a real run = the script with defaults + the pod's GPU count. Do NOT
pass the smoke `MAX_ROUNDS`/`DELTA`/`ROLLOUT_N`/`ROWS_*` overrides.

**Masking tradeoff to watch:** rounds 1-2 are always masked, and with `DELTA=0.8` ~36% of
episodes are < 3 rounds (fully masked, contribute nothing to SDPO). The smoke run's
`masked_token_fraction=0.81` was inflated by `MAX_ROUNDS=6`; at defaults it should drop. If
`fully_masked_episode_fraction` is still high on a real run, raise `DELTA` (e.g. 0.85-0.9) so
episodes run longer and more rounds survive the opening mask. Watch `self_distillation/*` and
`critic/score/mean` (should climb if it's learning).

Precondition check (now batched for speed — plays all episodes in lockstep, ~1 batched call
per round instead of one call per round-per-episode):
```bash
python3 evals/itpd_sdpo/precondition_check.py --backend vllm --model_dir Qwen/Qwen3-4B --n_per_opponent 10
```

## Milestone 3 — Qwen3.5-4B swap

**First**, a standalone sanity check (Qwen3.5 is a hybrid Gated DeltaNet + Gated Attention
arch, not a plain dense transformer — FSDP2 wrapping and vLLM support could have rough edges):

```bash
python3 -c "from transformers import AutoModelForCausalLM; \
    AutoModelForCausalLM.from_pretrained('Qwen/Qwen3.5-4B', trust_remote_code=True); print('HF load OK')"
python3 -c "from vllm import LLM; LLM(model='Qwen/Qwen3.5-4B', trust_remote_code=True); print('vLLM load OK')"
```

If both load, first do a **tiny SDPO smoke run on Qwen3.5-4B** (same shrink knobs as the
Milestone-2 smoke, but the new model) to confirm the hybrid arch trains under FSDP2 + the SDPO
teacher forward, before committing to a full run:

```bash
MODEL_PATH=Qwen/Qwen3.5-4B \
N_GPUS=2 TP_SIZE=1 ROLLOUT_N=2 TRAIN_BATCH_SIZE=8 \
MAX_ROUNDS=6 DELTA=0.6 ROWS_PER_OPPONENT_TRAIN=8 ROWS_PER_OPPONENT_VAL=4 \
N_STEPS=2 SAVE_FREQ=2 TEST_FREQ=2 \
    bash examples/sdpo_trainer/run_itpd_sdpo.sh
```

**TP_SIZE caveat:** Qwen3-4B has 14 attention heads (valid TP: 1/2/7/14). Verify Qwen3.5-4B's
head count before using TP_SIZE=2 — if it differs, an incompatible TP size crashes vLLM. TP_SIZE=1
is always safe. On >2 GPUs, size N_GPUS/TP_SIZE so rollout + actor+ref fit.

If that passes, run the full training (default MODEL_PATH is already Qwen/Qwen3.5-4B, defaults
are real-run values — see "Real-run tuning" above):

```bash
export HF_REPO=<HF_USERNAME>/sanctgym-itpd-sdpo
N_GPUS=<pod gpu count> TP_SIZE=<valid for the model> \
    bash examples/sdpo_trainer/run_itpd_sdpo.sh
```

## Config knobs (in run_itpd_sdpo.sh)

- `MODEL_PATH` — default Qwen/Qwen3.5-4B; override to Qwen/Qwen3-4B for Milestones 1-2.
- `trainer.use_legacy_worker_impl=enable` — **required** for SDPO (do not set to disable).
- `actor.use_kl_loss=False` — required (SDPO can't share the ref with KL reg; guardrail enforces).
- `self_distillation.*` — alpha=0.5 (JSD), teacher_regularization=ema, is_clip=2.0 (corrects
  vLLM sampler vs training-forward log-prob mismatch), masked_opening_rounds=2.
- `TRAIN_BATCH_SIZE=16` default (smaller than itbig6's 32; SDPO adds a teacher forward pass).
