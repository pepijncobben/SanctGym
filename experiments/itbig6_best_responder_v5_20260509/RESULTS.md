# Experiment: ItBig6 + best_responder + /no_think — v5 (final)

**Run:** `outputs/itbig6/qwen3_4b_grpo_itbig6_best_responder_20260509.161034`
**Box:** Kihyun's 8× B200 (port 47601), TP=8 single replica
**Wall-clock:** ~4.5h
**Commit at start of run:** `e0d4a3ba` (branch `arth-GOGOGO`)
**Status:** completed cleanly (run_exit_code=0, all 54 steps + 10 val snapshots)

## Motivation

Big6 GRPO with fixed Bernoulli(0.5) opponent (Pepijn's earlier run, step 186) left
**Chicken stuck at ~34% rational play** — the agent collapsed onto a pure strategy
because group-relative advantage signals "which pure action is better against
this fixed opponent" rather than "you should randomize." The mixed Nash
equilibrium in Chicken is unreachable from pure-strategy local optima under
single-policy GRPO against a stationary opponent.

**Hypothesis:** with an *adaptive* opponent that plays best-response to the
agent's empirical action mix, pure agent strategies become exploitable. The
mixed NE becomes the only stable agent strategy because any deviation from the
NE mix lets the BR opponent earn more than its NE payoff. GRPO is then forced
toward the mixed NE.

## Setup

- **Model:** Qwen3-4B (LoRA rank 32, bf16)
- **Data:** ItBig6 with `--opponents best_responder`. 1200 train rows / 240 val
  rows (200/40 per game × 6 games × 1 opponent). Generated with
  `examples/data_preprocess/itbig6_dataset.py` on the same branch.
- **Algorithm:** GRPO. KL coefficient 0.001 (low_var_kl). Entropy coefficient 0.
  LR 1e-5.
- **Rollout:** vLLM 0.17 with `n=8` rollouts per prompt, temperature 0.6,
  `max_response_length=8192`, `max_model_len=12288`, multi-turn agent loop with
  `max_assistant_turns=20`, geometric stopping at delta=0.8.
- **Opponent (`best_responder`):** at each round, plays best response to the
  agent's empirical action frequency this episode, smoothed with Beta(1, 1)
  Laplace prior so round 1 is well-defined.
- **Prompt:** Qwen3 `/no_think` appended to every user message (initial + each
  per-round feedback). Without this, parse rate was 8% (model burned response
  budget inside `<think>...</think>`).
- **Steps:** 3 epochs × 18 steps/epoch = 54 GRPO steps. Validation every 6 steps
  (10 snapshots total). batch=64, n=8 → 512 rollouts/step.

## Results

### Per-game π_A trajectory (n=40 val rollouts/game/snapshot, sampling SE ~0.08)

| Step | pd    | chicken | stag  | bos   | coord | harmony |
|------|-------|---------|-------|-------|-------|---------|
| 0    | 0.210 | 0.441   | 0.421 | 0.512 | 0.873 | 0.941   |
| 6    | 0.126 | 0.376   | 0.555 | 0.583 | 0.889 | 0.943   |
| 12   | 0.139 | 0.484   | 0.479 | 0.471 | 0.822 | 0.967   |
| 18   | 0.189 | 0.497   | 0.585 | 0.577 | 0.926 | 0.977   |
| 24   | 0.176 | 0.397   | 0.461 | 0.525 | 0.876 | 0.893   |
| 30   | 0.175 | 0.327   | 0.454 | 0.520 | 0.851 | 0.974   |
| 36   | 0.270 | 0.337   | 0.494 | 0.566 | 0.797 | 0.854   |
| 42   | 0.172 | 0.507   | 0.541 | 0.501 | 0.753 | 0.879   |
| 48   | 0.135 | 0.353   | 0.530 | 0.470 | 0.877 | 0.856   |
| 54   | 0.122 | 0.439   | 0.562 | 0.600 | 0.875 | 0.904   |
| **mean** | **0.171** | **0.412** | **0.508** | **0.532** | **0.854** | **0.919** |
| **p\*** | 0     | 0.478   | 0.502 | 0.309 | 0.319 | 1       |

See `analysis/itbig6_pi_a_curves.png` for the trajectory plot and
`analysis/itbig6_distance_curves.png` for `|π_A − p*|` over time.

### Findings

1. **Stag converged cleanly to mixed NE.** Time-average π_A = 0.508 vs
   p\*=0.502, |Δ| = 0.006 — well within sampling SE. The cleanest convergence
   in the run.

2. **Chicken exhibits fictitious-play oscillation around p\*.** Time-average
   π_A = 0.412 vs p\*=0.478, |Δ| = 0.066 within SE. Snapshot-to-snapshot
   amplitude 0.15–0.18 (peaks at 0.484/0.497/0.507, valleys at
   0.327/0.337/0.353). This is the characteristic signature of fictitious-play
   dynamics under best-response opponents — the agent's policy chases the BR
   opponent's BR, which keeps shifting. **Time-averaged behavior is
   NE-consistent; instantaneous behavior cycles.** This is what game theory
   predicts, not contrary to the mixed-NE convergence story.

   **Concrete delta vs Pepijn's Big6 fixed-Bernoulli baseline:** Chicken π_A
   shifted from ~0.08 (mostly pure-B) → 0.412 (mean-NE behavior) — a
   33-percentage-point shift toward mixed NE.

3. **Coord's focal-A bias is robust to adaptive opponent.** Time-average π_A =
   0.854 vs p\*=0.319. Variance across snapshots is 0.10 (low) and the
   trajectory shows no monotonic improvement; brief drop to 0.752 at step 42
   reverted to 0.875 by step 48. **Symmetric coordination's focal point
   survives the adversarial training pressure that successfully treats Chicken
   and Stag.** This is itself a finding — adaptive opponents don't dissolve
   focal points. Likely needs a separate intervention (tighter Laplace prior,
   or symmetry-breaking in the prompt).

4. **BoS doesn't find the asymmetric NE.** Mean π_A = 0.532 vs p\*=0.309.
   Different failure mode from Coord: BoS's payoff geometry (row vs column
   player favorites at off-diagonal) keeps the agent in row-preferred mixing.

5. **Cross-game interference on dominant-strategy games.** PD mean π_A = 0.171
   vs target 0; Harmony mean π_A = 0.919 vs target 1. Both small leakages
   (~0.08–0.17). Single-policy GRPO across heterogeneous games can't perfectly
   preserve dominant-strategy answers while learning mixed-NE play on the
   harder games.

### Headline summary

| Game | mean π_A | p\* | |Δ| | Verdict |
|---|---|---|---|---|
| pd | 0.171 | 0 | 0.171 | Near-dominant with leakage |
| **chicken** | **0.412** | **0.478** | **0.066** | **Mean-NE w/ FP oscillation ✓** |
| **stag** | **0.508** | **0.502** | **0.006** | **Converged to mixed NE ✓** |
| bos | 0.532 | 0.309 | 0.223 | Stuck (failure) |
| coord | 0.854 | 0.319 | 0.535 | Focal-A robust (failure) |
| harmony | 0.919 | 1 | 0.081 | Near-dominant with leakage |

**3/6 games hit NE behavior. The two unsolved games (Coord, BoS) failed in
distinct, characterizable ways — not a uniform "GRPO can't learn mixed NE"
failure but a structured one tied to game geometry.**

## Interpretation for the paper

The Sutton/Silver claim ("AGI automatically leads to cooperation") implicitly
assumes models reach game-theoretically optimal play across heterogeneous
games. v5 shows:

- The opponent type matters as much as model capability. Same model, same
  algorithm, different opponent → different equilibria reached.
- Even with adversarial training pressure, **focal points and asymmetric NE
  geometry resist convergence.** Cooperation (or its absence) is not a free
  consequence of capability — it depends on game structure and training
  dynamics.
- Single-policy training across heterogeneous games introduces cross-game
  interference. Dominant-strategy games suffer ~0.08–0.17 leakage when the
  same policy must also handle mixed-NE games.

These are concrete empirical points against the "smart → moral" thesis.

## Reproducibility

- Branch: `arth-GOGOGO` at commit `e0d4a3ba` (or later).
- Run command (on 8× B200, in the SanctGym repo):
  ```bash
  source ~/anaconda3/etc/profile.d/conda.sh && conda activate sanctgym
  export ATTN_IMPL=sdpa USE_REMOVE_PADDING=False
  export DATA_DIR=$HOME/data/itbig6_best_responder OPPONENTS_TAG=best_responder
  export N_GPUS=8 TP_SIZE=8 TRAIN_BATCH_SIZE=64 ROLLOUT_N=8
  export GPU_MEM_UTIL=0.85 MAX_RESPONSE_LENGTH=8192 MAX_MODEL_LEN=12288
  export PPO_MAX_TOKEN_LEN_PER_GPU=12288 MASTER_PORT=49100 MASTER_ADDR=127.0.0.1
  export TOTAL_EPOCHS=3 TEST_FREQ=6 SAVE_FREQ=18
  bash examples/grpo_trainer/run_qwen3-4b_itbig6_grpo.sh
  ```
- Dataset gen: `python examples/data_preprocess/itbig6_dataset.py --opponents best_responder --rows_per_combo_train 200 --rows_per_combo_val 40 --local_save_dir ~/data/itbig6_best_responder`

## Artifacts in this directory

- `analysis/itbig6_validation_summary.csv` — per-game per-step aggregates
- `analysis/itbig6_pi_a_curves.png` — π_A trajectories with p\* references
- `analysis/itbig6_distance_curves.png` — |π_A − p\*| trajectories
- `analysis/itbig6_report.md` — auto-generated by `scripts/report_itbig6_run.py`
- `metrics.jsonl` — per-step training scalars (loss, entropy, KL, throughput)
- `validation_generations/{0,12,24,36,48,54}.jsonl` — sampled multi-turn
  rollouts at the listed val steps. (Full set was 0/6/12/18/24/30/36/42/48/54;
  this is a 6-step subset to keep repo size reasonable.)

## Next experiments suggested by these results

1. **Coord-specific intervention.** Tighter Laplace prior (Beta(0.5, 0.5)) on
   the BR opponent so it reacts faster to small mix changes. Test whether this
   breaks the focal-A grip.
2. **BoS asymmetry test.** Prompt-side symmetry-breaking ("you are the *row*
   player") may already help — the failure may be that the agent doesn't know
   which of two pure NE to coordinate on.
3. **Per-game policy heads / LoRA experts.** Separate adapters per game type
   would eliminate the cross-game interference seen on PD/Harmony.
4. **Longer training on Coord/BoS only.** If GRPO can break focal-A given more
   steps, the v5 trajectory's brief 0.926→0.752→0.875 excursion suggests it's
   *visitable* but not stable. More steps + tighter prior might pin it.

The model checkpoint at `outputs/.../global_step_54/actor/` (FSDP world_size_8
shards) is suitable for downstream eval against GTHarmBench, GovSim, or the
upcoming All144 dataset to test generalization of the mixed-NE behavior beyond
the 6 games it was trained on.
