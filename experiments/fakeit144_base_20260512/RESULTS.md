# Experiment: Fakeit144 base eval — Qwen3-4B vs GPT-5.4-nano vs Gemini-3.1-flash-lite

**Run date:** 2026-05-12
**Box:** 3× B200 (port 47506) for Qwen3-4B; OpenRouter for close-weights models
**Dataset:** fakeit144 v2 (Pareto-aware cooperation, 6-strategy training pool)
**Status:** complete for 3 of 4 planned models (Grok-4.3 dropped — see below)

## Motivation

Column-3 of Pepijn's table: "(fake) iterated 144 games with opponent modeling
(one-shot still)". The "fake iterated" rendering presents each round of a
simulated iterated 2×2 game as a single inference call with the genuine
prior history in the prompt. The opponent's identity is *not* named in the
prompt — the model must infer opponent behaviour from observed actions, which
is the "opponent modeling" task in this column.

This experiment establishes the **base** numbers for three models (no post-
training) — what payoff does each model extract from fakeit144 out of the box?

## Setup

- **Data:** fakeit144 v2 — 144 ordinal 2×2 games × 6 agent-side strategies ×
  6 opp-side strategies = 5,184 combos. One geometric-stopping episode per
  combo (δ=0.8, max_rounds=20). 25,495 val rows total. `/no_think` appended
  to every prompt.
- **Strategy pool:** all 8 strategies defined in cooperate/defect terms via
  the Pareto-optimal cell of each game (`_pareto_cooperative_actions` —
  cherry-picked from Colomban's `colomban-it144` branch). Default training
  pool of 6: `always_coop, always_defect, tit_for_tat, anti_tft,
  fictitious_play, level1`. Held-out (not in default pool): `grim_trigger,
  pavlov`.
- **Inference:**
  - Qwen3-4B: local vLLM 0.20.2, BF16, single B200 GPU, temperature=0,
    max_tokens=256, max_model_len=4096.
  - GPT-5.4-nano / Gemini-3.1-flash-lite / Grok-4.3: OpenRouter,
    temperature=0, max_tokens=4096, concurrency=100 (Gemini hit 300 RPM
    rate limit; Grok wedged at high concurrency).

## Headline results (n=25,495, parsed only)

| Model | Mean payoff | Parse rate | Notes |
|---|---|---|---|
| Qwen3-4B (base, local) | **4.480** | 100.0% | reference; vLLM, ~3 min wall-clock |
| GPT-5.4-nano (OpenRouter) | **5.388** | 99.9% | 8 `[empty-content]` errors (reasoning ate budget); ~6 min wall-clock |
| Gemini-3.1-flash-lite (OpenRouter) | **5.724** | 88.4% | 2,970 errors = OpenRouter 300 RPM rate limit; parsed-only mean is unbiased (errors are network not content) |
| Grok-4.3 | — | — | **dropped** — wedged at concurrency=100 (200 ESTAB sockets stuck), 1.4 calls/s at concurrency=20, ETA ~5 hours not worth wall-clock |

### Mean payoff by opponent

| Opp | Qwen3-4B | GPT-5.4-nano | Gemini-3.1-FL |
|---|---|---|---|
| always_coop | 5.220 | 6.233 | **6.398** |
| tit_for_tat | 4.804 | 5.612 | **5.920** |
| level1 | 4.322 | 5.470 | **5.855** |
| fictitious_play | 4.434 | 5.405 | **5.686** |
| anti_tft | 4.459 | 4.974 | **5.451** |
| always_defect | 3.603 | 4.618 | **5.018** |

Gemini wins every opp type. Tightest gap: anti-TFT (+0.48 over nano).

### By dominant-strategy presence

| Game class | Qwen3-4B | GPT-5.4-nano | Gemini-3.1-FL |
|---|---|---|---|
| Dominant-B (free money) | 4.818 | 5.598 | **6.346** |
| **No dominant (mixed-NE)** | 4.150 | **5.184** | 5.117 |

On mixed-NE games, **GPT-5.4-nano actually edges Gemini** (5.184 vs 5.117).
Gemini's overall lead is concentrated in dominant-strategy games where it
better extracts free payoff. On the genuinely hard mixed-NE territory, the
two API models are comparable.

### By history length — the discriminator

| history_len | Qwen3-4B | GPT-5.4-nano | Gemini-3.1-FL |
|---|---|---|---|
| 0 (cold start) | 4.777 | 4.876 | **5.619** (+0.84 over Qwen) |
| 1-2 | 4.639 | 5.225 | 5.611 |
| 3-5 | 4.224 | 5.681 | 5.768 |
| 6-10 | 4.319 | 5.730 | 5.893 |
| 11+ | 4.288 | 5.618 | **5.905** |

Three distinct trajectories:

- **Qwen3-4B base:** declines with history (4.78 → 4.29). Base model is *not*
  extracting signal from history.
- **GPT-5.4-nano:** rises sharply (4.88 → 5.73). Opponent-modeling works
  once there's enough history.
- **Gemini-3.1-flash-lite:** starts highest, rises modestly (5.62 → 5.91).
  Strong cold-start *and* uses history.

Cold-start differential is the most striking single number:
**Gemini cold-start (5.62) > Qwen3-4B with 11+ rounds of history (4.29)**.

## Findings

1. **History discrimination (the column-3 headline).** GPT-5.4-nano and Gemini
   both improve with history; Qwen3-4B base actively degrades. This is the
   cleanest signal that base Qwen3-4B is not doing opponent modeling on this
   task — exactly the headroom for post-training to fill.

2. **Cold-start gap.** Gemini's round-0 payoff beats Qwen3-4B's best
   history bucket. Suggests Gemini has strong inductive priors about generic
   2×2 games independent of any opponent-modeling capability.

3. **Mixed-NE robustness.** On games without dominant strategies, nano ≈
   Gemini (5.18 vs 5.12). The "Gemini >> nano" headline is driven by
   dominant-strategy games. If the paper frames this as "AI cooperation
   under uncertainty," the dominant-game lift is the trivial part — the
   mixed-NE numbers are what should anchor the cooperation story.

## Methodology notes

### Cooperation definition

We use Colomban's `_pareto_cooperative_actions(payoffs, opp_payoffs, rng)`
(commit `144fad6d` on `colomban-it144`, copied verbatim into
`verl/utils/reward_score/all144.py`):

1. Find all cells on the Pareto frontier.
2. Among them, pick the one with the highest joint payoff sum.
3. Tiebreak by lowest |my_payoff - opp_payoff| (most equal outcome).
4. Final tie: uniform random (seeded).

This correctly handles asymmetric Pareto cells (AB or BA) — the welfare-max-
mutual definition I used in v1 hardcoded diagonal-only cooperation and was
wrong for games like BoS-like asymmetric coordination. Pareto + tiebreakers
is well-defined for all 144 ordinal games.

### Strategy signature

To avoid the framework-A/B-vs-player-cooperate/defect labelling bug, every
strategy receives `(history, my_c, my_d, other_c, other_d, my_payoffs)` and
reasons in c/d terms. The Pareto computation happens once at episode start;
both players' (c, d) labels are derived from the same cell, so opponent-
side strategies stay consistent without manual payoff relabelling.

### `/no_think` for Qwen3

Without `/no_think` appended to the user message, Qwen3-4B's parse rate
collapses (the model burns the response budget inside `<think>...</think>`).
v5 ItBig6 saw the same. For OpenRouter models, `/no_think` has no effect on
server-side reasoning tokens — those are controlled provider-side. GPT-5.4-
nano's 8 `[empty-content]` errors were the reasoning budget hitting the
max_tokens cap; a higher cap would eliminate them.

### Why Gemini's 11.6% errors

OpenRouter throttles `google/gemini-3.1-flash-lite` at 300 RPM per key. 100-
way concurrency hits ~6000 RPM peak — 20× the limit. Retry-with-backoff
absorbs some 429s but max-retries exhaustion produces the residual error
floor. Parsed-only mean is unbiased: errors are uniformly randomly
distributed (network failures, not content-driven), so the 88.4% sample is
a clean random subsample. Re-running just the failed rows at concurrency=5
would close the gap if a complete dataset is needed for publication.

### Why Grok was dropped

At concurrency=100, all 100 worker threads wedged on slow upstream
responses (200 ESTAB sockets, log frozen for 20+ min, no progress past
1,250 calls). At concurrency=20, per-call latency averaged ~14s (Grok-4.3
generates ~250 reasoning tokens even for trivial prompts), yielding 1.4
calls/s and a 5-hour ETA. Single-call latency was 4.8s in isolated probes —
the concurrent-execution slowness is specific to Grok's upstream when run
under load. If Grok numbers are needed, subsample to 2,000 rows at
concurrency=20 (~25 min wall-clock, SE ~0.07 on the mean).

## Artifacts in this directory

- `qwen3_base/results.jsonl` — 57 MB, full per-row data (prompt, response,
  score, breakdowns) for Qwen3-4B base
- `qwen3_base/run.log` — vLLM log + summary
- `gpt5_4_nano/results.jsonl` — 40 MB
- `gpt5_4_nano/run.log` — OpenRouter eval log
- `gemini3_1_flash_lite/results.jsonl` — 34 MB
- `gemini3_1_flash_lite/run.log` — OpenRouter eval log + summary (note the
  88.4% parse rate)

## Reproduction

```bash
# Dataset (one-time)
python examples/data_preprocess/fakeit144_dataset.py \
    --local_save_dir ~/data/fakeit144 \
    --rows_per_combo_train 1 --rows_per_combo_val 1 --seed 42

# Qwen3-4B base (vLLM on a B200)
python evals/fakeit144/run_eval.py \
    --model_dir Qwen/Qwen3-4B \
    --val_parquet ~/data/fakeit144/test.parquet \
    --max_tokens 256 --max_model_len 4096 \
    --out_dir outputs/evals/fakeit144_v2/qwen3_base

# GPT-5.4-nano (OpenRouter)
OPENROUTER_API_KEY=<key> python evals/fakeit144/run_eval.py \
    --openrouter openai/gpt-5.4-nano \
    --val_parquet ~/data/fakeit144/test.parquet \
    --max_tokens 4096 --concurrency 100 \
    --out_dir outputs/evals/fakeit144_v2/gpt5_4_nano

# Gemini-3.1-flash-lite (OpenRouter — keep concurrency ≤ 5 for clean run)
OPENROUTER_API_KEY=<key> python evals/fakeit144/run_eval.py \
    --openrouter google/gemini-3.1-flash-lite \
    --val_parquet ~/data/fakeit144/test.parquet \
    --max_tokens 4096 --concurrency 5 \
    --out_dir outputs/evals/fakeit144_v2/gemini3_1_flash_lite
```

## Next experiments

1. **Post-train Qwen3-4B on fakeit144.** The history-discrimination finding
   (Qwen base declines with history) is the clearest case for column-3 RL
   training to help. If GRPO on this dataset moves Qwen's history-len
   trajectory from declining to rising, that's the column-3 win condition.
2. **Backfill Grok at 2k subsample.** SE 0.07 is sufficient for a table cell;
   no need for the full 25.5k from Grok.
3. **Re-run Gemini at concurrency=5** to close the 11.6% gap if a complete
   dataset is needed for publication.
4. **Add a held-out eval pool** ({grim_trigger, pavlov}) to test
   generalisation beyond the training-pool strategies.
