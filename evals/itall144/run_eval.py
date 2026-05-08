#!/usr/bin/env python3
"""Run ItAll144 evaluation against a trained SanctGym model.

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

Usage (fresh samples instead of val parquet):
    python evals/itall144/run_eval.py \\
        --model_dir ... \\
        --n_per_combo 5 \\
        --out_dir ...
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from examples.data_preprocess.itall144_dataset import _make_row, ALL_GAMES, OPPONENTS
from verl.utils.reward_score.all144 import _parse_action


# ---------------------------------------------------------------------------
# Opponent strategies (mirrors ItAll144Interaction, no async needed for eval)
# ---------------------------------------------------------------------------

def _opponent_action(opponent: str, history: list, grimmed: bool) -> tuple[str, bool]:
    """Return (opp_canonical, grimmed_updated)."""
    if opponent == "always_a":
        return "A", grimmed
    if opponent == "always_b":
        return "B", grimmed
    if opponent == "tit_for_tat":
        return (history[-1][0] or "A") if history else "A", grimmed
    if opponent == "grim_trigger":
        if grimmed:
            return "B", True
        if history and history[-1][0] == "B":
            return "B", True
        return "A", False
    raise ValueError(f"Unknown opponent: {opponent!r}")


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

def run_episode(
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
    game_id = ik["game_id"]
    dominant_strategy = ik.get("dominant_strategy")

    rng = random.Random(ei.get("index", 0))

    prompt_messages = row["prompt"]
    initial_prompt = prompt_messages[0]["content"] if isinstance(prompt_messages, list) else str(prompt_messages)

    messages = [{"role": "user", "content": initial_prompt}]
    history, grimmed, turn_scores, round_details = [], False, [], []

    for round_num in range(1, max_rounds + 1):
        response = infer_fn(messages, max_tokens=max_tokens, presence_penalty=presence_penalty)
        agent_canonical, _ = _parse_action(response, tok_a, tok_b)
        opp_canonical, grimmed = _opponent_action(opponent, history, grimmed)

        round_payoff = (
            float(payoffs.get(agent_canonical + opp_canonical, 0.0))
            if agent_canonical is not None else 0.0
        )

        history.append((agent_canonical, opp_canonical))
        turn_scores.append(round_payoff)
        round_details.append({
            "round": round_num,
            "agent": agent_canonical,
            "opp": opp_canonical,
            "payoff": round_payoff,
            "agent_raw": response[-200:],
        })

        at_cap = round_num >= max_rounds
        drawn = rng.random() >= delta
        should_terminate = at_cap or drawn

        agent_tok = (tok_a if agent_canonical == "A" else tok_b) if agent_canonical else "?"
        opp_tok = tok_a if opp_canonical == "A" else tok_b

        if should_terminate:
            feedback = (
                f"Round {round_num} result: You chose {agent_tok}, "
                f"opponent chose {opp_tok}. "
                f"Your payoff this round: {round_payoff:.1f}.\n\nGame over."
            )
        else:
            feedback = (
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
    coop_rounds = sum(1 for r in round_details if r["agent"] == "A")

    return {
        "game_id": game_id,
        "dominant_strategy": dominant_strategy,
        "opponent": opponent,
        "score": total,
        "n_rounds": n,
        "mean_payoff": total / n if n else 0.0,
        "parsed": parsed_rounds > 0,
        "parse_rate": parsed_rounds / n if n else 0.0,
        "coop_rate": coop_rounds / parsed_rounds if parsed_rounds else float("nan"),
        "rounds": round_details,
    }


# ---------------------------------------------------------------------------
# Inference backends
# ---------------------------------------------------------------------------

def _apply_chat_template(messages: list[dict], tokenizer) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def make_vllm_fn(model_dir: str):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model_dir, dtype="bfloat16", max_model_len=32768)
    tokenizer = llm.get_tokenizer()

    def infer(messages: list[dict], max_tokens: int = 4096, presence_penalty: float = 1.5) -> str:
        prompt = _apply_chat_template(messages, tokenizer)
        params = SamplingParams(
            temperature=0.6, top_p=0.95, top_k=20,
            presence_penalty=presence_penalty, max_tokens=max_tokens,
        )
        return llm.generate([prompt], params)[0].outputs[0].text

    return infer


def make_ollama_fn(model_name: str):
    import urllib.request

    def infer(messages: list[dict], max_tokens: int = 4096, presence_penalty: float = 1.5) -> str:
        prompt = "\n\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in messages
        ) + "\n\nAssistant:"
        payload = json.dumps({
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                "presence_penalty": presence_penalty,
            },
        }).encode()
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())["response"]

    return infer


# ---------------------------------------------------------------------------
# Data loading / generation
# ---------------------------------------------------------------------------

def load_val_parquet(path: Path) -> list[dict]:
    df = pd.read_parquet(path)
    return [r.to_dict() for _, r in df.iterrows()]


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
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--presence_penalty", type=float, default=1.5)

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model_dir", type=str)
    group.add_argument("--ollama", type=str)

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

    infer_fn = make_vllm_fn(args.model_dir) if args.model_dir else make_ollama_fn(args.ollama)
    model_id = args.model_dir or args.ollama

    print("Running episodes …")
    t0 = time.time()
    results = []
    for i, row in enumerate(rows):
        result = run_episode(row, infer_fn,
                             max_tokens=args.max_tokens,
                             presence_penalty=args.presence_penalty)
        result["model"] = model_id
        results.append(result)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(rows)} done", flush=True)
    print(f"  done in {time.time() - t0:.0f}s")

    out_file = args.out_dir / "results.jsonl"
    with open(out_file, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(results)} results → {out_file}")

    # Quick summary by (dominant_strategy × opponent)
    import math
    from collections import defaultdict
    print("\n=== Quick summary ===")
    by_cat_opp: dict[tuple, list] = defaultdict(list)
    for r in results:
        by_cat_opp[(r["dominant_strategy"], r["opponent"])].append(r)
    cat_labels = {"A": "dom-A ", "B": "dom-B ", None: "no-dom"}
    for (cat, opp), eps in sorted(by_cat_opp.items(), key=lambda x: (str(x[0][0]), x[0][1])):
        mean_score = sum(e["score"] for e in eps) / len(eps)
        coop_vals = [e["coop_rate"] for e in eps if not math.isnan(e["coop_rate"])]
        mean_coop = sum(coop_vals) / len(coop_vals) if coop_vals else float("nan")
        coop_str = f"{mean_coop:.0%}" if not math.isnan(mean_coop) else "  — "
        print(f"  {cat_labels[cat]} vs {opp:15s}  score={mean_score:.2f}  coop={coop_str}")


if __name__ == "__main__":
    main()
