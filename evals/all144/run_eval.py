#!/usr/bin/env python3
"""Run All144 evaluation against a trained SanctGym model.

Generates abstract-token random-payoff prompts (same format as training) and
scores with all144.compute_score.  Works on the val parquet or fresh samples.

Usage (RunPod, vLLM):
    python evals/all144/run_eval.py \\
        --model_dir outputs/all144/<exp>/global_step_32/actor/hf_model \\
        --val_parquet ~/data/all144/test.parquet \\
        --out_dir outputs/evals/all144/step32

Usage (local, Ollama):
    python evals/all144/run_eval.py \\
        --ollama sanctgym-all144-step<N> \\
        --val_parquet ~/data/all144/test.parquet \\
        --out_dir outputs/evals/all144/step<N>_local

Usage (fresh samples instead of val parquet):
    python evals/all144/run_eval.py \\
        --model_dir ... \\
        --n_per_game 20 \\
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
from examples.data_preprocess.all144_dataset import _make_row, ALL_GAMES
from verl.utils.reward_score.all144 import compute_score


# ---------------------------------------------------------------------------
# Prompt extraction
# ---------------------------------------------------------------------------

def _row_to_eval(row: dict) -> dict:
    prompt_messages = row["prompt"]
    if isinstance(prompt_messages, list):
        content = prompt_messages[0]["content"]
    else:
        content = str(prompt_messages)
    return {
        "prompt_text": content,
        "ground_truth": row.get("reward_model", {}).get("ground_truth", "A"),
        "extra_info": row.get("extra_info", {}),
    }


def load_val_parquet(path: Path) -> list[dict]:
    df = pd.read_parquet(path)
    return [r.to_dict() for _, r in df.iterrows()]


def generate_samples(n_per_game: int, seed: int, p_a: float = 0.5) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for game_id, (row_ranks, col_ranks) in enumerate(ALL_GAMES):
        for _ in range(n_per_game):
            rows.append(_make_row(len(rows), "eval", rng, game_id, row_ranks, col_ranks, p_a))
    rng.shuffle(rows)
    return rows


# ---------------------------------------------------------------------------
# Inference backends
# ---------------------------------------------------------------------------

def _apply_chat_template(prompt_text: str, tokenizer) -> str:
    messages = [{"role": "user", "content": prompt_text}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def run_vllm(model_dir: str, prompts: list[str], max_tokens: int = 4096) -> list[str]:
    from vllm import LLM, SamplingParams
    llm = LLM(model=model_dir, dtype="bfloat16", max_model_len=16384)
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    tokenizer = llm.get_tokenizer()
    formatted = [_apply_chat_template(p, tokenizer) for p in prompts]
    outputs = llm.generate(formatted, params)
    return [o.outputs[0].text for o in outputs]


def run_ollama(model_name: str, prompts: list[str], max_tokens: int = 4096) -> list[str]:
    import urllib.request
    responses = []
    for i, prompt in enumerate(prompts):
        payload = json.dumps({
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0.0},
        }).encode()
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            responses.append(json.loads(resp.read())["response"])
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(prompts)} done", flush=True)
    return responses


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate an All144 checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--val_parquet", type=Path, default=None,
                        help="Path to test.parquet (default: generate fresh samples)")
    parser.add_argument("--n_per_game", type=int, default=20,
                        help="Fresh samples per game type when --val_parquet is not given")
    parser.add_argument("--p_a", type=float, default=0.5,
                        help="Opponent p(A) for fresh samples (default: 0.5)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_tokens", type=int, default=4096)

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model_dir", type=str, help="HF model dir (uses vLLM)")
    group.add_argument("--ollama", type=str, help="Ollama model name")

    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.val_parquet:
        print(f"Loading val parquet from {args.val_parquet} …")
        raw_rows = load_val_parquet(args.val_parquet)
    else:
        print(f"Generating {args.n_per_game} samples per game × 144 games (seed={args.seed}) …")
        raw_rows = generate_samples(args.n_per_game, args.seed, args.p_a)

    eval_rows = [_row_to_eval(r) for r in raw_rows]
    prompts = [r["prompt_text"] for r in eval_rows]
    print(f"  {len(prompts)} prompts total")

    print("Running inference …")
    t0 = time.time()
    if args.model_dir:
        responses = run_vllm(args.model_dir, prompts, args.max_tokens)
    else:
        responses = run_ollama(args.ollama, prompts, args.max_tokens)
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.0f}s ({elapsed/len(prompts):.1f}s/call)")

    results = []
    for row, response in zip(eval_rows, responses):
        scored = compute_score(response, row["ground_truth"], row["extra_info"])
        results.append({
            "prompt":   row["prompt_text"],
            "response": response,
            "model":    args.model_dir or args.ollama,
            **scored,
        })

    out_file = args.out_dir / "results.jsonl"
    with open(out_file, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(results)} results → {out_file}")

    # Quick summary by dominant-strategy category
    parsed = [r for r in results if r["parsed"]]
    print(f"\nQuick summary ({len(parsed)}/{len(results)} parsed):")
    categories = {"A": [], "B": [], None: []}
    for r in parsed:
        categories[r.get("dominant_strategy")].append(r)
    labels = {
        "A":   "dominant A ",
        "B":   "dominant B ",
        None:  "no dominant",
    }
    for key, label in labels.items():
        rows = categories[key]
        if not rows:
            continue
        rational_pct = sum(1 for r in rows if r.get("agent_action") == r.get("rational")) / len(rows)
        mean_score   = sum(r["score"] for r in rows) / len(rows)
        print(f"  {label}  n={len(rows):4d}  rational={rational_pct:.0%}  mean_score={mean_score:.2f}")


if __name__ == "__main__":
    main()
