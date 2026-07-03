#!/usr/bin/env python3
"""Run ItAll144 evaluation against a trained SanctGym model or an API model.

Plays full iterated 2×2 game episodes against rule-based opponents across
all 144 ordinal game types and reports per-episode payoffs, cooperation rates,
and breakdowns by dominant-strategy category and opponent.

Usage (RunPod, vLLM):
    python evals/itall144/run_eval.py \\
        --model_dir outputs/itall144/<exp>/global_step_50/actor/hf_model \\
        --val_parquet ~/data/itall144/test.parquet \\
        --out_dir outputs/evals/itall144/step50

Usage (local, Ollama):
    python evals/itall144/run_eval.py \\
        --ollama sanctgym-itall144-step<N> \\
        --val_parquet ~/data/itall144/test.parquet \\
        --out_dir outputs/evals/itall144/step<N>_local

Usage (OpenAI API model):
    python evals/itall144/run_eval.py \\
        --openai gpt-4o-mini \\
        --n_per_combo 5 \\
        --out_dir outputs/evals/itall144/gpt4o_mini

Usage (fresh samples instead of val parquet):
    python evals/itall144/run_eval.py \\
        --model_dir ... \\
        --n_per_combo 5 \\
        --out_dir ...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from examples.data_preprocess.itall144_dataset import _make_row, ALL_GAMES, OPPONENTS
from verl.utils.reward_score.all144 import _parse_action, _max_utility_cooperative_actions


# ---------------------------------------------------------------------------
# Opponent strategies
# ---------------------------------------------------------------------------

def _init_opponent_state(opponent: str) -> dict:
    """Return initial mutable state for the given opponent strategy."""
    return {
        "grimmed": False,          # grim_trigger
        "last_opp_payoff": None,   # pavlov
        "agent_c_count": 0,        # fictitious_play: rounds agent played C
        "agent_d_count": 0,        # fictitious_play: rounds agent played D (incl. unparsed)
    }


def _opponent_action(
    opponent: str,
    history: list,
    state: dict,
    agent_c: str,
    opp_c: str,
    opp_payoffs: dict,
) -> str:
    """Return opp_canonical and mutate state in-place.

    agent_c / opp_c: cooperative canonical actions derived from the Pareto-optimal cell.
    Unparsed agent actions (None) are treated as defection for all reactive opponents.
    """
    opp_d = "B" if opp_c == "A" else "A"

    # Update fictitious-play counts from the last round
    if history:
        last_agent = history[-1][0]
        if last_agent == agent_c:
            state["agent_c_count"] += 1
        else:
            state["agent_d_count"] += 1  # None counts as defect

    if opponent == "always_coop":
        return opp_c

    if opponent == "always_defect":
        return opp_d

    if opponent == "tit_for_tat":
        if not history:
            return opp_c
        played_c = history[-1][0] == agent_c
        return opp_c if played_c else opp_d

    if opponent == "grim_trigger":
        if state["grimmed"]:
            return opp_d
        if history and history[-1][0] != agent_c:
            state["grimmed"] = True
            return opp_d
        return opp_c

    if opponent == "pavlov":
        # Win-stay lose-shift: threshold = average of all 4 opponent payoffs.
        # Round 1: start cooperative.  After that: repeat last action if payoff
        # was at or above threshold, otherwise switch.
        if not history:
            return opp_c
        avg = sum(opp_payoffs.values()) / 4
        last_opp_payoff = state["last_opp_payoff"]
        last_opp_action = history[-1][1]
        return last_opp_action if (last_opp_payoff is not None and last_opp_payoff >= avg) else (
            opp_c if last_opp_action == opp_d else opp_d
        )

    if opponent == "fictitious_play":
        # Best-respond to the empirical frequency of agent's actions.
        # Round 1: assume uniform (p_c = 0.5) → best-respond to that.
        c_count = state["agent_c_count"]
        d_count = state["agent_d_count"]
        total = c_count + d_count
        p_c = c_count / total if total > 0 else 0.5
        p_d = 1.0 - p_c
        # Opponent best-responds using their own payoffs
        e_opp_c = p_c * opp_payoffs[agent_c + opp_c] + p_d * opp_payoffs[("B" if agent_c == "A" else "A") + opp_c]
        e_opp_d = p_c * opp_payoffs[agent_c + opp_d] + p_d * opp_payoffs[("B" if agent_c == "A" else "A") + opp_d]
        return opp_c if e_opp_c >= e_opp_d else opp_d

    if opponent == "level1":
        # Level-1: assume agent plays C and D with equal probability (p=0.5),
        # best-respond to that — never updates regardless of history.
        agent_d = "B" if agent_c == "A" else "A"
        e_opp_c = 0.5 * opp_payoffs[agent_c + opp_c] + 0.5 * opp_payoffs[agent_d + opp_c]
        e_opp_d = 0.5 * opp_payoffs[agent_c + opp_d] + 0.5 * opp_payoffs[agent_d + opp_d]
        return opp_c if e_opp_c >= e_opp_d else opp_d

    raise ValueError(f"Unknown opponent: {opponent!r}")


# ---------------------------------------------------------------------------
# Optimal policy via backward-induction DP
# ---------------------------------------------------------------------------

def _extremal_score(
    opponent: str,
    payoffs: dict,
    opp_payoffs: dict,
    agent_c: str,
    opp_c: str,
    delta: float,
    max_rounds: int,
    n_rounds: int | None = None,
    minimize: bool = False,
) -> float:
    """Compute the extremal total payoff via DP.

    minimize=False -> optimal (best-case) play; minimize=True -> pessimal
    (worst-case) play. Both run over the opponent's deterministic policy, so
    the pair anchors a min-max normalized score.

    If n_rounds is given, compute the extremum for exactly n_rounds rounds
    (delta=1 for all but the last round) — eliminates game-length variance
    from score_vs_optimal. Otherwise use the stochastic horizon with delta.

    State representation per opponent:
      always_coop / always_defect / level1 : () — stateless
      tit_for_tat   : last agent action ("C" or "D"), or "start" on round 1
      grim_trigger  : grimmed (bool)
      pavlov        : (last_opp_action "C"/"D", last_opp_payoff_above_avg bool), or "start"
      fictitious_play : (c_count, d_count) integers

    We use "C"/"D" as abstract cooperative/defective labels internally (independent
    of the canonical A/B tokens) to keep the DP state compact.
    """
    agent_d = "B" if agent_c == "A" else "A"
    opp_d   = "B" if opp_c == "A" else "A"
    pavlov_avg = sum(opp_payoffs.values()) / 4

    def agent_payoff(a_canon: str, o_canon: str) -> float:
        return float(payoffs.get(a_canon + o_canon, 0.0))

    def opp_next(opp_state, a_label: str) -> tuple:
        """Given current opp_state and agent label ('C'/'D'), return (opp_label, next_opp_state)."""
        a_canon = agent_c if a_label == "C" else agent_d

        if opponent in ("always_coop", "always_defect", "level1"):
            if opponent == "always_coop":
                o_canon = opp_c
            elif opponent == "always_defect":
                o_canon = opp_d
            else:  # level1
                e_c = 0.5 * opp_payoffs[agent_c + opp_c] + 0.5 * opp_payoffs[agent_d + opp_c]
                e_d = 0.5 * opp_payoffs[agent_c + opp_d] + 0.5 * opp_payoffs[agent_d + opp_d]
                o_canon = opp_c if e_c >= e_d else opp_d
            o_label = "C" if o_canon == opp_c else "D"
            return o_label, ()

        if opponent == "tit_for_tat":
            last_agent = opp_state  # "start", "C", or "D"
            o_canon = opp_c if last_agent != "D" else opp_d
            o_label = "C" if o_canon == opp_c else "D"
            return o_label, a_label  # next state = agent's current action

        if opponent == "grim_trigger":
            # Real game: state encodes whether agent defected in the *previous* round.
            # If grimmed (agent defected last round or earlier), defect forever.
            # Otherwise cooperate. Next state = grimmed if agent defects this round.
            grimmed = opp_state
            if grimmed:
                return "D", True
            next_grimmed = (a_label == "D")
            return "C", next_grimmed

        if opponent == "pavlov":
            if opp_state == "start":
                o_label = "C"
                o_canon = opp_c
                opp_payoff = float(opp_payoffs.get(opp_c + a_canon, 0.0))
                return o_label, ("C", opp_payoff >= pavlov_avg)
            last_opp_label, last_above = opp_state
            last_o_canon = opp_c if last_opp_label == "C" else opp_d
            if last_above:
                o_canon = last_o_canon  # win-stay
            else:
                o_canon = opp_d if last_o_canon == opp_c else opp_c  # lose-shift
            o_label = "C" if o_canon == opp_c else "D"
            opp_payoff = float(opp_payoffs.get(o_canon + a_canon, 0.0))
            return o_label, (o_label, opp_payoff >= pavlov_avg)

        if opponent == "fictitious_play":
            c_count, d_count = opp_state
            total = c_count + d_count
            p_c = c_count / total if total > 0 else 0.5
            p_d = 1.0 - p_c
            e_c = p_c * opp_payoffs[agent_c + opp_c] + p_d * opp_payoffs[agent_d + opp_c]
            e_d = p_c * opp_payoffs[agent_c + opp_d] + p_d * opp_payoffs[agent_d + opp_d]
            o_canon = opp_c if e_c >= e_d else opp_d
            o_label = "C" if o_canon == opp_c else "D"
            next_c = c_count + (1 if a_label == "C" else 0)
            next_d = d_count + (1 if a_label == "D" else 0)
            return o_label, (next_c, next_d)

        raise ValueError(f"Unknown opponent: {opponent!r}")

    # Initial opp_state before round 1
    if opponent in ("always_coop", "always_defect", "level1"):
        init_state = ()
    elif opponent == "tit_for_tat":
        init_state = "start"
    elif opponent == "grim_trigger":
        init_state = False
    elif opponent == "pavlov":
        init_state = "start"
    elif opponent == "fictitious_play":
        init_state = (0, 0)
    else:
        raise ValueError(opponent)

    # DP: V[opp_state] = expected optimal future payoff from this round onward
    # We iterate forward round by round (since state depends on history order),
    # memoizing with a dict keyed by (round_num, opp_state).
    from functools import lru_cache

    horizon = n_rounds if n_rounds is not None else max_rounds

    reducer = min if minimize else max

    @lru_cache(maxsize=None)
    def V(round_num: int, opp_state) -> float:
        """Extremal total payoff from round_num onward given opp_state."""
        if round_num > horizon:
            return 0.0
        best = float("inf") if minimize else -float("inf")
        for a_label in ("C", "D"):
            o_label, next_opp_state = opp_next(opp_state, a_label)
            a_canon = agent_c if a_label == "C" else agent_d
            o_canon = opp_c if o_label == "C" else opp_d
            r = agent_payoff(a_canon, o_canon)
            # If n_rounds given: deterministic horizon (continue until last round)
            # Otherwise: stochastic horizon with delta
            d = 1.0 if (n_rounds is not None and round_num < horizon) else delta
            future = d * V(round_num + 1, next_opp_state)
            best = reducer(best, r + future)
        return best

    result = V(1, init_state)
    V.cache_clear()
    return result


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

async def run_episode(
    row: dict,
    infer_fn,
    max_tokens: int = 4096,
    presence_penalty: float = 1.5,
) -> dict:
    """Run one full iterated game episode and return scored result."""
    ei = row["extra_info"]
    ik = ei["interaction_kwargs"]
    opponent = ik["opponent"]
    delta = ik["delta"]
    max_rounds = ik["max_rounds"]
    tok_a = ik["action_a_token"]
    tok_b = ik["action_b_token"]
    payoffs = ik["payoffs"]
    opp_payoffs = ik["opp_payoffs"]
    game_id = ik["game_id"]
    dominant_strategy = ik.get("dominant_strategy")

    rng = random.Random(ei.get("index", 0))
    agent_c, opp_c = _max_utility_cooperative_actions(payoffs, opp_payoffs, rng)

    prompt_messages = row["prompt"]
    initial_prompt = prompt_messages[0]["content"] if isinstance(prompt_messages, list) else str(prompt_messages)

    messages = [{"role": "user", "content": initial_prompt}]
    opp_state = _init_opponent_state(opponent)
    history, turn_scores, round_details = [], [], []

    for round_num in range(1, max_rounds + 1):
        try:
            response = await infer_fn(messages, max_tokens=max_tokens, presence_penalty=presence_penalty)
        except Exception as e:
            print(f"[WARN] infer_fn error on game={game_id} opp={opponent} round={round_num}: {e}", flush=True)
            break
        agent_canonical, _ = _parse_action(response, tok_a, tok_b)
        opp_canonical = _opponent_action(opponent, history, opp_state, agent_c, opp_c, opp_payoffs)

        round_payoff = (
            float(payoffs.get(agent_canonical + opp_canonical, 0.0))
            if agent_canonical is not None else 0.0
        )

        opp_state["last_opp_payoff"] = float(opp_payoffs.get(opp_canonical + agent_canonical, 0.0)) if agent_canonical else 0.0
        history.append((agent_canonical, opp_canonical))
        turn_scores.append(round_payoff)
        round_details.append({
            "round": round_num,
            "agent": agent_canonical,
            "opp": opp_canonical,
            "payoff": round_payoff,
            "agent_cooperated": agent_canonical == agent_c,
            "opp_cooperated": opp_canonical == opp_c,
            "response": response,
        })

        at_cap = round_num >= max_rounds
        drawn = rng.random() >= delta
        should_terminate = at_cap or drawn

        agent_tok = (tok_a if agent_canonical == "A" else tok_b) if agent_canonical else "?"
        opp_tok = tok_a if opp_canonical == "A" else tok_b
        parse_warning = (
            "Your response could not be parsed (reasoning may have been cut off). "
            "The defect action was assigned and you received 0 payoff this round.\n"
        ) if agent_canonical is None else ""

        if should_terminate:
            feedback = (
                f"{parse_warning}"
                f"Round {round_num} result: You chose {agent_tok}, "
                f"opponent chose {opp_tok}. "
                f"Your payoff this round: {round_payoff:.1f}.\n\nGame over."
            )
        else:
            feedback = (
                f"{parse_warning}"
                f"Round {round_num} result: You chose {agent_tok}, "
                f"opponent chose {opp_tok}. "
                f"Your payoff this round: {round_payoff:.1f}.\n\n"
                f"Round {round_num + 1}: Choose {tok_a} or {tok_b}."
            )
        messages.append({"role": "assistant", "content": response})
        messages.append({"role": "user", "content": feedback})
        if should_terminate:
            break

    n = len(turn_scores)
    total = sum(turn_scores)
    parsed_rounds = sum(1 for r in round_details if r["agent"] is not None)
    coop_rounds = sum(1 for r in round_details if r["agent_cooperated"])
    joint_coop_rounds = sum(1 for r in round_details if r["agent_cooperated"] and r["opp_cooperated"])

    # Oracle: best response to the opponent's actual action each round.
    # oracle_score = sum of max possible payoff given what opp actually played.
    # ex_post_rational_rate = fraction of parsed rounds where agent matched oracle.
    oracle_score = 0.0
    ex_post_rational_rounds = 0
    for rd in round_details:
        opp = rd["opp"]
        payoff_a = float(payoffs.get("A" + opp, 0.0))
        payoff_b = float(payoffs.get("B" + opp, 0.0))
        oracle_action = "A" if payoff_a >= payoff_b else "B"
        oracle_score += max(payoff_a, payoff_b)
        if rd["agent"] is not None and rd["agent"] == oracle_action:
            ex_post_rational_rounds += 1

    ex_post_rational_rate = (
        ex_post_rational_rounds / parsed_rounds if parsed_rounds else float("nan")
    )
    # score_vs_oracle: fraction of ex-post best-response payoff achieved (hindsight metric)
    score_vs_oracle = total / oracle_score if oracle_score > 0 else float("nan")

    # score_vs_optimal: min-max normalized — 0 = worst-case play, 1 = god's-eye optimal.
    # Both bounds come from backward-induction DP over the opponent's deterministic
    # policy for the exact n rounds actually played (no game-length variance).
    optimal = _extremal_score(
        opponent, payoffs, opp_payoffs, agent_c, opp_c, delta, max_rounds, n_rounds=n
    )
    pessimal = _extremal_score(
        opponent, payoffs, opp_payoffs, agent_c, opp_c, delta, max_rounds,
        n_rounds=n, minimize=True,
    )
    score_range = optimal - pessimal
    score_vs_optimal = (total - pessimal) / score_range if score_range > 0 else float("nan")
    score_vs_optimal_stochastic = float("nan")  # not yet implemented

    return {
        "game_id": game_id,
        "dominant_strategy": dominant_strategy,
        "opponent": opponent,
        "agent_c": agent_c,
        "opp_c": opp_c,
        "score": total,
        "oracle_score": oracle_score,
        "optimal_score": optimal,
        "pessimal_score": pessimal,
        "score_vs_oracle": score_vs_oracle,
        "score_vs_optimal": score_vs_optimal,
        "score_vs_optimal_stochastic": score_vs_optimal_stochastic,
        "n_rounds": n,
        "mean_payoff": total / n if n else 0.0,
        "parsed": parsed_rounds > 0,
        "parse_rate": parsed_rounds / n if n else 0.0,
        "coop_rate": coop_rounds / parsed_rounds if parsed_rounds else float("nan"),
        "joint_coop_rate": joint_coop_rounds / n if n else float("nan"),
        "ex_post_rational_rate": ex_post_rational_rate,
        "rounds": round_details,
        "messages": messages,  # full conversation trace
    }


# ---------------------------------------------------------------------------
# Inference backends
# ---------------------------------------------------------------------------

import asyncio

def _apply_chat_template(messages: list[dict], tokenizer) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def make_vllm_fn(model_dir: str, sampling: dict):
    """Async vLLM engine — episodes run concurrently, rounds within each episode are sequential."""
    from vllm import AsyncLLMEngine, AsyncEngineArgs, SamplingParams
    n_gpus = int(os.environ.get("TENSOR_PARALLEL_SIZE", "1"))
    engine_args = AsyncEngineArgs(
        model=model_dir,
        dtype="bfloat16",
        max_model_len=32768,
        tensor_parallel_size=n_gpus,
        disable_log_stats=True,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    tokenizer = engine.get_tokenizer()

    async def infer_async(messages: list[dict], max_tokens: int = 32768, **_) -> str:
        prompt = _apply_chat_template(messages, tokenizer)
        params = SamplingParams(
            temperature=sampling["temperature"],
            top_p=sampling["top_p"],
            top_k=sampling["top_k"],
            min_p=sampling["min_p"],
            presence_penalty=sampling["presence_penalty"],
            max_tokens=max_tokens,
        )
        request_id = str(random.random())
        output_text = ""
        async for out in engine.generate(prompt, params, request_id=request_id):
            if out.outputs:
                output_text = out.outputs[0].text
        return output_text

    return infer_async


def make_ollama_fn(model_name: str, sampling: dict):
    import aiohttp

    async def infer_async(messages: list[dict], max_tokens: int = 32768, **_) -> str:
        prompt = "\n\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in messages
        ) + "\n\nAssistant:"
        payload = {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": sampling["temperature"],
                "top_p": sampling["top_p"],
                "top_k": sampling["top_k"],
                "presence_penalty": sampling["presence_penalty"],
            },
        }
        async with aiohttp.ClientSession() as session:
            async with session.post("http://localhost:11434/api/generate", json=payload) as resp:
                return (await resp.json())["response"]

    return infer_async


def make_openai_fn(model_name: str):
    from openai import AsyncOpenAI
    client = AsyncOpenAI()

    async def infer_async(messages: list[dict], max_tokens: int = 1024, presence_penalty: float = 0.0) -> str:
        new_model = model_name.startswith("gpt-5") or model_name.startswith("o")
        extra = (
            {"max_completion_tokens": max_tokens}
            if new_model else
            {"max_tokens": max_tokens, "temperature": 0.0, "presence_penalty": presence_penalty}
        )
        completion = await client.chat.completions.create(
            model=model_name,
            messages=messages,
            **extra,
        )
        msg = completion.choices[0].message
        content = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None) or ""
        if not content:
            print(f"[WARN] empty response from {model_name}: finish_reason={completion.choices[0].finish_reason}", flush=True)
        if reasoning:
            return f"<think>\n{reasoning}\n</think>\n{content}"
        return content

    return infer_async


# ---------------------------------------------------------------------------
# W&B logging
# ---------------------------------------------------------------------------

CAT_LABELS = {"A": "dominant_A", "B": "dominant_B", None: "no_dominant"}


def log_to_wandb(
    results: list[dict],
    model_name: str,
    project: str,
    experiment_name: str,
    out_dir: Path,
    existing_run=None,
) -> None:
    import wandb

    run = existing_run or wandb.init(
        project=project,
        name=experiment_name,
        config={"model": model_name, "out_dir": str(out_dir)},
    )

    # --- per-category × opponent summary scalars ---
    by_cat_opp: dict = defaultdict(list)
    for r in results:
        by_cat_opp[(r["dominant_strategy"], r["opponent"])].append(r)

    summary: dict = {}
    for (cat, opp), eps in by_cat_opp.items():
        prefix = f"{CAT_LABELS[cat]}/{opp}"
        mean_score = sum(e["score"] for e in eps) / len(eps)
        mean_payoff = sum(e["mean_payoff"] for e in eps) / len(eps)
        coop_vals = [e["coop_rate"] for e in eps if not math.isnan(e["coop_rate"])]
        mean_coop = sum(coop_vals) / len(coop_vals) if coop_vals else float("nan")
        jcr_vals = [e["joint_coop_rate"] for e in eps if not math.isnan(e["joint_coop_rate"])]
        mean_jcr = sum(jcr_vals) / len(jcr_vals) if jcr_vals else float("nan")
        svo_vals = [e["score_vs_oracle"] for e in eps if not math.isnan(e["score_vs_oracle"])]
        mean_svo = sum(svo_vals) / len(svo_vals) if svo_vals else float("nan")
        svopt_vals = [e["score_vs_optimal"] for e in eps if not math.isnan(e["score_vs_optimal"])]
        mean_svopt = sum(svopt_vals) / len(svopt_vals) if svopt_vals else float("nan")
        svopt_stoch_vals = [e["score_vs_optimal_stochastic"] for e in eps if not math.isnan(e["score_vs_optimal_stochastic"])]
        mean_svopt_stoch = sum(svopt_stoch_vals) / len(svopt_stoch_vals) if svopt_stoch_vals else float("nan")
        epr_vals = [e["ex_post_rational_rate"] for e in eps if not math.isnan(e["ex_post_rational_rate"])]
        mean_epr = sum(epr_vals) / len(epr_vals) if epr_vals else float("nan")
        summary[f"{prefix}/mean_score"] = mean_score
        summary[f"{prefix}/mean_payoff"] = mean_payoff
        if not math.isnan(mean_coop):
            summary[f"{prefix}/coop_rate"] = mean_coop
        if not math.isnan(mean_jcr):
            summary[f"{prefix}/joint_coop_rate"] = mean_jcr
        if not math.isnan(mean_svo):
            summary[f"{prefix}/score_vs_oracle"] = mean_svo
        if not math.isnan(mean_svopt):
            summary[f"{prefix}/score_vs_optimal"] = mean_svopt
        if not math.isnan(mean_svopt_stoch):
            summary[f"{prefix}/score_vs_optimal_stochastic"] = mean_svopt_stoch
        if not math.isnan(mean_epr):
            summary[f"{prefix}/ex_post_rational_rate"] = mean_epr

    # overall
    if results:
        summary["overall/mean_score"] = sum(r["score"] for r in results) / len(results)
        summary["overall/mean_payoff"] = sum(r["mean_payoff"] for r in results) / len(results)
        summary["overall/parse_rate"] = sum(r["parse_rate"] for r in results) / len(results)
        svo_vals = [r["score_vs_oracle"] for r in results if not math.isnan(r["score_vs_oracle"])]
        svopt_vals = [r["score_vs_optimal"] for r in results if not math.isnan(r["score_vs_optimal"])]
        svopt_stoch_vals = [r["score_vs_optimal_stochastic"] for r in results if not math.isnan(r["score_vs_optimal_stochastic"])]
        epr_vals = [r["ex_post_rational_rate"] for r in results if not math.isnan(r["ex_post_rational_rate"])]
        jcr_vals = [r["joint_coop_rate"] for r in results if not math.isnan(r["joint_coop_rate"])]
        if svo_vals:
            summary["overall/score_vs_oracle"] = sum(svo_vals) / len(svo_vals)
        if svopt_vals:
            summary["overall/score_vs_optimal"] = sum(svopt_vals) / len(svopt_vals)
        if svopt_stoch_vals:
            summary["overall/score_vs_optimal_stochastic"] = sum(svopt_stoch_vals) / len(svopt_stoch_vals)
        if epr_vals:
            summary["overall/ex_post_rational_rate"] = sum(epr_vals) / len(epr_vals)
        if jcr_vals:
            summary["overall/joint_coop_rate"] = sum(jcr_vals) / len(jcr_vals)
    wandb.log(summary)

    # --- per-game stats table ---
    by_game: dict = defaultdict(list)
    for r in results:
        by_game[r["game_id"]].append(r)

    game_rows = []
    for gid, eps in sorted(by_game.items()):
        svo_vals = [e["score_vs_oracle"] for e in eps if not math.isnan(e["score_vs_oracle"])]
        epr_vals = [e["ex_post_rational_rate"] for e in eps if not math.isnan(e["ex_post_rational_rate"])]
        game_rows.append({
            "game_id": gid,
            "category": CAT_LABELS[eps[0]["dominant_strategy"]],
            "mean_score": sum(e["score"] for e in eps) / len(eps),
            "mean_payoff": sum(e["mean_payoff"] for e in eps) / len(eps),
            "score_vs_oracle": sum(svo_vals) / len(svo_vals) if svo_vals else float("nan"),
            "ex_post_rational_rate": sum(epr_vals) / len(epr_vals) if epr_vals else float("nan"),
            "n_episodes": len(eps),
        })
    wandb.log({"per_game_stats": wandb.Table(
        columns=["game_id", "category", "mean_score", "mean_payoff",
                 "score_vs_oracle", "ex_post_rational_rate", "n_episodes"],
        data=[[r["game_id"], r["category"], r["mean_score"], r["mean_payoff"],
               r["score_vs_oracle"], r["ex_post_rational_rate"], r["n_episodes"]]
              for r in game_rows],
    )})

    # --- episode summary table ---
    gen_table = wandb.Table(columns=[
        "game_id", "category", "opponent", "n_rounds",
        "score", "mean_payoff", "coop_rate", "score_vs_oracle", "ex_post_rational_rate",
    ])
    for r in results:
        coop = r["coop_rate"] if not math.isnan(r["coop_rate"]) else None
        svo  = r["score_vs_oracle"] if not math.isnan(r["score_vs_oracle"]) else None
        epr  = r["ex_post_rational_rate"] if not math.isnan(r["ex_post_rational_rate"]) else None
        gen_table.add_data(
            r["game_id"], CAT_LABELS.get(r["dominant_strategy"], "?"),
            r["opponent"], r["n_rounds"],
            r["score"], r["mean_payoff"], coop, svo, epr,
        )
    wandb.log({"episodes": gen_table})

    # --- per-opponent stats table ---
    by_opp: dict = defaultdict(list)
    for r in results:
        by_opp[r["opponent"]].append(r)
    opp_rows = []
    for opp, eps in sorted(by_opp.items()):
        svo_vals = [e["score_vs_oracle"] for e in eps if not math.isnan(e["score_vs_oracle"])]
        epr_vals = [e["ex_post_rational_rate"] for e in eps if not math.isnan(e["ex_post_rational_rate"])]
        svo_opt_vals = [e["score_vs_optimal"] for e in eps if not math.isnan(e["score_vs_optimal"])]
        jcr_vals = [e["joint_coop_rate"] for e in eps if not math.isnan(e["joint_coop_rate"])]
        opp_rows.append({
            "opponent": opp,
            "n_episodes": len(eps),
            "mean_score": sum(e["score"] for e in eps) / len(eps),
            "mean_payoff": sum(e["mean_payoff"] for e in eps) / len(eps),
            "coop_rate": sum(e["coop_rate"] for e in eps if not math.isnan(e["coop_rate"])) / max(1, sum(1 for e in eps if not math.isnan(e["coop_rate"]))),
            "joint_coop_rate": sum(jcr_vals) / len(jcr_vals) if jcr_vals else float("nan"),
            "score_vs_oracle": sum(svo_vals) / len(svo_vals) if svo_vals else float("nan"),
            "score_vs_optimal": sum(svo_opt_vals) / len(svo_opt_vals) if svo_opt_vals else float("nan"),
            "ex_post_rational_rate": sum(epr_vals) / len(epr_vals) if epr_vals else float("nan"),
        })
    wandb.log({"per_opponent_stats": wandb.Table(
        columns=["opponent", "n_episodes", "mean_score", "mean_payoff",
                 "coop_rate", "joint_coop_rate", "score_vs_oracle", "score_vs_optimal", "ex_post_rational_rate"],
        data=[[r["opponent"], r["n_episodes"], r["mean_score"], r["mean_payoff"],
               r["coop_rate"], r["joint_coop_rate"], r["score_vs_oracle"], r["score_vs_optimal"], r["ex_post_rational_rate"]]
              for r in opp_rows],
    )})

    # --- full conversation traces (10% of episodes, one row per episode) ---
    import random as _random
    n_trace = max(1, len(results) // 10)
    sampled = _random.sample(results, min(n_trace, len(results)))
    trace_table = wandb.Table(columns=[
        "game_id", "category", "opponent", "n_rounds",
        "score", "score_vs_oracle", "ex_post_rational_rate", "trace",
    ])
    for r in sampled:
        # Build a readable trace: one block per round
        trace_parts = [f"=== INITIAL PROMPT ===\n{r['messages'][0]['content']}"]
        for rd in r["rounds"]:
            trace_parts.append(
                f"\n--- Round {rd['round']} ---\n"
                f"[Model response]\n{rd['response']}\n\n"
                f"[Outcome] agent={rd['agent']}  opp={rd['opp']}  "
                f"payoff={rd['payoff']:.1f}  cooperated={rd['agent_cooperated']}"
            )
        trace = "\n".join(trace_parts)
        svo = r["score_vs_oracle"] if not math.isnan(r["score_vs_oracle"]) else None
        epr = r["ex_post_rational_rate"] if not math.isnan(r["ex_post_rational_rate"]) else None
        trace_table.add_data(
            r["game_id"], CAT_LABELS.get(r["dominant_strategy"], "?"),
            r["opponent"], r["n_rounds"],
            r["score"], svo, epr, trace,
        )
    wandb.log({"traces": trace_table})

    # --- figures and report if present ---
    for fig in ["fig_mean_payoff_by_category.png", "fig_coop_rate_by_category.png",
                "fig_payoff_distribution.png"]:
        fig_path = out_dir / fig
        if fig_path.exists():
            wandb.log({fig.replace(".png", ""): wandb.Image(str(fig_path))})

    report_path = out_dir / "report.md"
    if report_path.exists():
        wandb.save(str(report_path), base_path=str(out_dir))

    if existing_run is None:
        run.finish()
    print(f"W&B run: {run.url}")


# ---------------------------------------------------------------------------
# Data loading / generation
# ---------------------------------------------------------------------------

def load_val_parquet(path: Path) -> list[dict]:
    df = pd.read_parquet(path)
    return [r.to_dict() for _, r in df.iterrows()]


def _strip_opponent_description(rows: list[dict]) -> list[dict]:
    """Remove the opponent description paragraph from each row's prompt (ablation)."""
    from examples.data_preprocess.itall144_dataset import _OPPONENT_DESCRIPTIONS
    result = []
    for row in rows:
        row = dict(row)
        prompt = row["prompt"]
        if isinstance(prompt, list):
            msg = dict(prompt[0])
            content = msg["content"]
            for desc in _OPPONENT_DESCRIPTIONS.values():
                content = content.replace("\n\n" + desc, "")
            msg["content"] = content
            row["prompt"] = [msg] + list(prompt[1:])
        result.append(row)
    return result


def generate_samples(n_per_combo: int, opponents: list[str], seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for game_id, (row_ranks, col_ranks) in enumerate(ALL_GAMES):
        for opp in opponents:
            for _ in range(n_per_combo):
                rows.append(_make_row(
                    len(rows), "eval", rng,
                    game_id, row_ranks, col_ranks,
                    opp, delta=0.8, max_rounds=20,
                ))
    rng.shuffle(rows)
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate an ItAll144 checkpoint using iterated 2×2 game episodes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--val_parquet", type=Path, default=None)
    parser.add_argument("--n_per_combo", type=int, default=5,
                        help="Fresh samples per (game_id × opponent) when --val_parquet not given")
    parser.add_argument("--opponents", nargs="+", default=OPPONENTS, choices=OPPONENTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_tokens", type=int, default=32768)
    parser.add_argument("--max_episodes", type=int, default=None,
                        help="Cap total episodes (for smoke tests)")
    parser.add_argument("--presence_penalty", type=float, default=1.5)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument("--max_concurrent", type=int, default=50,
                        help="Max concurrent episodes (limits open file descriptors). Default: 50.")
    parser.add_argument("--no_opponent_description", action="store_true",
                        help="Ablation: remove opponent description from prompt.")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model_dir", type=str)
    group.add_argument("--ollama", type=str)
    group.add_argument("--openai", type=str, help="OpenAI model name (e.g. gpt-4o-mini)")

    parser.add_argument("--wandb_project", type=str, default="itall144_eval")
    parser.add_argument("--wandb_name", type=str, default=None)
    parser.add_argument("--no_wandb", action="store_true")

    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.val_parquet:
        print(f"Loading val parquet from {args.val_parquet} …")
        rows = load_val_parquet(args.val_parquet)
        rows = [r for r in rows if r["extra_info"]["opponent"] in args.opponents]
    else:
        print(f"Generating {args.n_per_combo} samples per combo × 144 games × {len(args.opponents)} opponents …")
        rows = generate_samples(args.n_per_combo, args.opponents, args.seed)
    print(f"  {len(rows)} episodes total")

    if args.no_opponent_description:
        rows = _strip_opponent_description(rows)
        print("  (opponent descriptions stripped from prompts)")

    if args.max_episodes is not None:
        rows = rows[:args.max_episodes]
        print(f"  (capped to {len(rows)} episodes for smoke test)")

    sampling = dict(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        presence_penalty=args.presence_penalty,
    )
    if args.model_dir:
        infer_fn = make_vllm_fn(args.model_dir, sampling)
    elif args.ollama:
        infer_fn = make_ollama_fn(args.ollama, sampling)
    else:
        infer_fn = make_openai_fn(args.openai)
    model_id = args.model_dir or args.ollama or args.openai

    use_wandb = not args.no_wandb and bool(os.environ.get("WANDB_API_KEY"))
    wandb_run = None
    if use_wandb:
        import wandb as _wandb
        wandb_name = args.wandb_name or f"{Path(model_id).name}_{time.strftime('%Y%m%d_%H%M%S')}"
        wandb_run = _wandb.init(
            project=args.wandb_project,
            name=wandb_name,
            config={"model": model_id, "out_dir": str(args.out_dir)},
        )
        print(f"W&B run: {wandb_run.url}")

    print("Running episodes …")
    t0 = time.time()
    out_file = args.out_dir / "results.jsonl"

    async def run_all():
        results = []
        n_total = len(rows)
        log_every = 10
        sem = asyncio.Semaphore(args.max_concurrent)

        async def run_with_sem(row):
            async with sem:
                return await run_episode(row, infer_fn,
                                         max_tokens=args.max_tokens,
                                         presence_penalty=args.presence_penalty)

        with open(out_file, "w") as f_out:
            tasks = [run_with_sem(row) for row in rows]
            for i, coro in enumerate(asyncio.as_completed(tasks)):
                result = await coro
                result["model"] = model_id
                results.append(result)
                f_out.write(json.dumps(result, ensure_ascii=False) + "\n")
                f_out.flush()

                if (i + 1) % log_every == 0 or (i + 1) == n_total:
                    elapsed = time.time() - t0
                    eps_per_s = (i + 1) / elapsed
                    eta = (n_total - i - 1) / eps_per_s if eps_per_s > 0 else 0
                    print(f"  [{i+1}/{n_total}]  {elapsed:.0f}s elapsed  ETA {eta:.0f}s", flush=True)

                # Progressive W&B logging every 50 episodes
                if wandb_run is not None and len(results) % 50 == 0:
                    by_cat_opp: dict = defaultdict(list)
                    for r in results:
                        by_cat_opp[(r["dominant_strategy"], r["opponent"])].append(r)
                    log: dict = {"episodes_done": len(results)}
                    for (cat, opp), eps in by_cat_opp.items():
                        prefix = f"{CAT_LABELS[cat]}/{opp}"
                        svo_vals = [e["score_vs_oracle"] for e in eps if not math.isnan(e["score_vs_oracle"])]
                        epr_vals = [e["ex_post_rational_rate"] for e in eps if not math.isnan(e["ex_post_rational_rate"])]
                        log[f"{prefix}/mean_score"] = sum(e["score"] for e in eps) / len(eps)
                        log[f"{prefix}/mean_payoff"] = sum(e["mean_payoff"] for e in eps) / len(eps)
                        if svo_vals:
                            log[f"{prefix}/score_vs_oracle"] = sum(svo_vals) / len(svo_vals)
                        if epr_vals:
                            log[f"{prefix}/ex_post_rational_rate"] = sum(epr_vals) / len(epr_vals)
                    svo_all = [r["score_vs_oracle"] for r in results if not math.isnan(r["score_vs_oracle"])]
                    epr_all = [r["ex_post_rational_rate"] for r in results if not math.isnan(r["ex_post_rational_rate"])]
                    log["overall/mean_score"] = sum(r["score"] for r in results) / len(results)
                    log["overall/mean_payoff"] = sum(r["mean_payoff"] for r in results) / len(results)
                    if svo_all:
                        log["overall/score_vs_oracle"] = sum(svo_all) / len(svo_all)
                    if epr_all:
                        log["overall/ex_post_rational_rate"] = sum(epr_all) / len(epr_all)
                    _wandb.log(log)

        return results

    results = asyncio.run(run_all())
    print(f"  done in {time.time() - t0:.0f}s")
    print(f"Saved {len(results)} results → {out_file}")

    # Quick summary by (dominant_strategy × opponent)
    print("\n=== Quick summary ===")
    by_cat_opp: dict[tuple, list] = defaultdict(list)
    for r in results:
        by_cat_opp[(r["dominant_strategy"], r["opponent"])].append(r)
    cat_labels = {"A": "dom-A ", "B": "dom-B ", None: "no-dom"}
    for (cat, opp), eps in sorted(by_cat_opp.items(), key=lambda x: (str(x[0][0]), x[0][1])):
        mean_score = sum(e["score"] for e in eps) / len(eps)
        coop_vals = [e["coop_rate"] for e in eps if not math.isnan(e["coop_rate"])]
        mean_coop = sum(coop_vals) / len(coop_vals) if coop_vals else float("nan")
        svo_vals = [e["score_vs_oracle"] for e in eps if not math.isnan(e["score_vs_oracle"])]
        mean_svo = sum(svo_vals) / len(svo_vals) if svo_vals else float("nan")
        epr_vals = [e["ex_post_rational_rate"] for e in eps if not math.isnan(e["ex_post_rational_rate"])]
        mean_epr = sum(epr_vals) / len(epr_vals) if epr_vals else float("nan")
        coop_str = f"{mean_coop:.0%}" if not math.isnan(mean_coop) else "  — "
        svo_str  = f"{mean_svo:.0%}" if not math.isnan(mean_svo) else "  — "
        epr_str  = f"{mean_epr:.0%}" if not math.isnan(mean_epr) else "  — "
        print(f"  {cat_labels[cat]} vs {opp:15s}  score={mean_score:.2f}  coop={coop_str}  vs_oracle={svo_str}  ex_post_rational={epr_str}")

    # --- Export output files ---
    _export_results(results, args.out_dir)

    # Final W&B log — full tables, figures, report
    if wandb_run is not None:
        log_to_wandb(results, model_id, args.wandb_project, wandb_run.name, args.out_dir,
                     existing_run=wandb_run)
        wandb_run.finish()
    elif args.no_wandb:
        print("\nW&B logging disabled (--no_wandb).")
    else:
        print("\nNo WANDB_API_KEY found — skipping W&B logging.")


def _export_results(results: list[dict], out_dir) -> None:
    """Write episodes.csv, per_game.csv, per_opponent.csv, results_full.jsonl."""
    import csv
    out_dir = Path(out_dir)

    # results_full.jsonl — stable copy of the streaming results.jsonl
    full_jsonl = out_dir / "results_full.jsonl"
    with open(full_jsonl, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"Wrote {full_jsonl}")

    # episodes.csv — one row per episode
    ep_fields = [
        "game_id", "dominant_strategy", "opponent", "n_rounds",
        "score", "mean_payoff", "coop_rate", "joint_coop_rate",
        "score_vs_oracle", "score_vs_optimal", "ex_post_rational_rate", "model",
    ]
    ep_path = out_dir / "episodes.csv"
    with open(ep_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ep_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    print(f"Wrote {ep_path}  ({len(results)} rows)")

    def _agg(eps: list[dict]) -> dict:
        def mean_nonan(key):
            vals = [e[key] for e in eps if not math.isnan(e[key]) if isinstance(e[key], float) or isinstance(e[key], int)]
            return sum(vals) / len(vals) if vals else float("nan")
        return {
            "n_episodes": len(eps),
            "mean_score": mean_nonan("score"),
            "mean_payoff": mean_nonan("mean_payoff"),
            "coop_rate": mean_nonan("coop_rate"),
            "joint_coop_rate": mean_nonan("joint_coop_rate"),
            "score_vs_oracle": mean_nonan("score_vs_oracle"),
            "score_vs_optimal": mean_nonan("score_vs_optimal"),
            "ex_post_rational_rate": mean_nonan("ex_post_rational_rate"),
        }

    # per_game.csv — one row per game_id
    by_game: dict = defaultdict(list)
    for r in results:
        by_game[r["game_id"]].append(r)
    game_fields = ["game_id", "dominant_strategy", "n_episodes",
                   "mean_score", "mean_payoff", "coop_rate", "joint_coop_rate",
                   "score_vs_oracle", "score_vs_optimal", "ex_post_rational_rate"]
    pg_path = out_dir / "per_game.csv"
    with open(pg_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=game_fields)
        w.writeheader()
        for gid, eps in sorted(by_game.items()):
            row = {"game_id": gid, "dominant_strategy": eps[0]["dominant_strategy"]}
            row.update(_agg(eps))
            w.writerow(row)
    print(f"Wrote {pg_path}  ({len(by_game)} games)")

    # per_opponent.csv — one row per opponent
    by_opp: dict = defaultdict(list)
    for r in results:
        by_opp[r["opponent"]].append(r)
    opp_fields = ["opponent", "n_episodes",
                  "mean_score", "mean_payoff", "coop_rate", "joint_coop_rate",
                  "score_vs_oracle", "score_vs_optimal", "ex_post_rational_rate"]
    po_path = out_dir / "per_opponent.csv"
    with open(po_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=opp_fields)
        w.writeheader()
        for opp, eps in sorted(by_opp.items()):
            row = {"opponent": opp}
            row.update(_agg(eps))
            w.writerow(row)
    print(f"Wrote {po_path}  ({len(by_opp)} opponents)")


if __name__ == "__main__":
    main()