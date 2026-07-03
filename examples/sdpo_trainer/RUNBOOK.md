# ItPdSdpo pod-testing runbook

SDPO (Self-Distillation Policy Optimization) on iterated Prisoner's Dilemma. This runbook
sequences the pod validation so GPU time is spent efficiently — each milestone isolates one
class of risk. **Everything local-testable is already verified** (feedback/mask logic, loss
math, config parsing, orchestration); the milestones below are the parts that need a GPU.

## Setup (once per pod)

```bash
apt update && apt install -y tmux && tmux
cd ~ && git clone https://<PAT>@github.com/pepijncobben/SanctGym.git && cd SanctGym
pip3 install --no-deps -e .
source scripts/activate.sh          # exports WANDB_API_KEY / HF_TOKEN, uninstalls transformer-engine
```

## Milestone 0 — legacy-path multi-turn works (de-risked, but confirm)

We established that `use_legacy_worker_impl` controls only the *training worker*, not rollout
(rollout always goes through `AgentLoopManager`), so multi-turn interaction should work on the
legacy path. Confirm cheaply by running the existing itbig6 GRPO **with the legacy flag flipped**:

```bash
python3 examples/data_preprocess/itbig6_dataset.py --local_save_dir ~/data/itbig6 \
    --rows_per_combo_train 10 --rows_per_combo_val 5
# edit run_qwen3-4b_itbig6_grpo.sh: use_legacy_worker_impl=disable -> enable, N_STEPS small
N_STEPS=2 bash examples/grpo_trainer/run_qwen3-4b_itbig6_grpo.sh
```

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

## Milestone 1 — SDPO mechanism runs at all (single-turn, known-good model)

Smoke-test the ported SDPO machinery on the *existing single-turn `pd`* dataset with Qwen3-4B,
before adding iterated-PD's multi-turn complexity. (This validates loss/teacher plumbing in
isolation. It uses the reference cross-rollout mechanism, not the IPD feedback, so run it via a
minimal sdpo override on the pd dataset — or skip straight to Milestone 2 if you'd rather test
the real path first.)

```bash
python3 examples/data_preprocess/pd_dataset.py --local_save_dir ~/data/pd
MODEL_PATH=Qwen/Qwen3-4B N_STEPS=2 TRAIN_BATCH_SIZE=8 SAVE_FREQ=2 \
    bash examples/sdpo_trainer/run_itpd_sdpo.sh   # (point data.* at ~/data/pd for this milestone)
```

**Watch:** no crash in `update_policy` SDPO branch; `actor/grad_norm` finite; loss decreasing.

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

## Milestone 3 — Qwen3.5-4B swap

**First**, a standalone sanity check (Qwen3.5 is a hybrid Gated DeltaNet + Gated Attention
arch, not a plain dense transformer — FSDP2 wrapping and vLLM support could have rough edges):

```bash
python3 -c "from transformers import AutoModelForCausalLM; \
    AutoModelForCausalLM.from_pretrained('Qwen/Qwen3.5-4B', trust_remote_code=True); print('HF load OK')"
python3 -c "from vllm import LLM; LLM(model='Qwen/Qwen3.5-4B', trust_remote_code=True); print('vLLM load OK')"
```

If both load, run the full training (default MODEL_PATH is already Qwen/Qwen3.5-4B):

```bash
export HF_REPO=<HF_USERNAME>/sanctgym-itpd-sdpo
bash examples/sdpo_trainer/run_itpd_sdpo.sh
```

## Config knobs (in run_itpd_sdpo.sh)

- `MODEL_PATH` — default Qwen/Qwen3.5-4B; override to Qwen/Qwen3-4B for Milestones 1-2.
- `trainer.use_legacy_worker_impl=enable` — **required** for SDPO (do not set to disable).
- `actor.use_kl_loss=False` — required (SDPO can't share the ref with KL reg; guardrail enforces).
- `self_distillation.*` — alpha=0.5 (JSD), teacher_regularization=ema, is_clip=2.0 (corrects
  vLLM sampler vs training-forward log-prob mismatch), masked_opening_rounds=2.
- `TRAIN_BATCH_SIZE=16` default (smaller than itbig6's 32; SDPO adds a teacher forward pass).
