#!/usr/bin/env python3
"""Run Big6 evaluation against a trained SanctGym model.

Generates abstract-token random-payoff prompts (same format as training) and
scores with big6.compute_score. Works on the val parquet or fresh samples.

Usage (RunPod, vLLM):
    python evals/big6/run_eval.py \\
        --model_dir outputs/big6/<exp>/global_step_32/actor/hf_model \\
        --val_parquet ~/data/big6/test.parquet \\
        --out_dir outputs/evals/big6/step32

Usage (local, Ollama):
    python evals/big6/run_eval.py \\
        --ollama sanctgym-big6-step186 \\
        --val_parquet ~/data/big6/test.parquet \\
        --out_dir outputs/evals/big6/step186_local

Usage (fresh samples instead of val parquet):
    python evals/big6/run_eval.py \\
        --model_dir ... \\
        --n_per_game 100 \\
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
from examples.data_preprocess.big6_dataset import (
    _make_row,
    GAMES as GAME_KEYS,
)
from verl.utils.reward_score.big6 import compute_score


# ---------------------------------------------------------------------------
# Prompt extraction
# ---------------------------------------------------------------------------

def _row_to_eval(row: dict) -> dict:
    """Extract fields needed for eval from a dataset row (parquet or generated)."""
    prompt_messages = row["prompt"]
    if isinstance(prompt_messages, list):
        content = prompt_messages[0]["content"]
    else:
        content = str(prompt_messages)

    extra_info = row.get("extra_info", {})
    ground_truth = row.get("reward_model", {}).get("ground_truth", "A")

    return {
        "prompt_text": content,
        "ground_truth": ground_truth,
        "extra_info": extra_info,
    }


def load_val_parquet(path: Path) -> list[dict]:
    df = pd.read_parquet(path)
    rows = []
    for _, r in df.iterrows():
        d = r.to_dict()
        # Parquet stores extra_info as a dict already (via pandas)
        rows.append(d)
    return rows


def generate_samples(n_per_game: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for game in GAME_KEYS:
        for i in range(n_per_game):
            rows.append(_make_row(i, "eval", rng, game, p_a=0.5))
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
        description="Evaluate a Big6 checkpoint using abstract-token prompts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--val_parquet", type=Path, default=None,
                        help="Path to test.parquet (default: generate fresh samples)")
    parser.add_argument("--n_per_game", type=int, default=100,
                        help="Fresh samples per game when --val_parquet is not given")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_tokens", type=int, default=4096)

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model_dir", type=str, help="HF model dir (uses vLLM)")
    group.add_argument("--ollama", type=str, help="Ollama model name")

    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load or generate rows
    if args.val_parquet:
        print(f"Loading val parquet from {args.val_parquet} …")
        raw_rows = load_val_parquet(args.val_parquet)
    else:
        print(f"Generating {args.n_per_game} samples per game (seed={args.seed}) …")
        raw_rows = generate_samples(args.n_per_game, args.seed)

    eval_rows = [_row_to_eval(r) for r in raw_rows]
    prompts = [r["prompt_text"] for r in eval_rows]
    print(f"  {len(prompts)} prompts total")

    # Run inference
    print("Running inference …")
    t0 = time.time()
    if args.model_dir:
        responses = run_vllm(args.model_dir, prompts, args.max_tokens)
    else:
        responses = run_ollama(args.ollama, prompts, args.max_tokens)
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.0f}s ({elapsed/len(prompts):.1f}s/call)")

    # Score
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

    # Quick summary
    parsed = [r for r in results if r["parsed"]]
    print(f"\nQuick summary ({len(parsed)}/{len(results)} parsed):")
    by_game: dict[str, list] = {}
    for r in parsed:
        by_game.setdefault(r["game"], []).append(r)
    for game, rows in sorted(by_game.items()):
        rational = [r for r in rows if r.get("agent_action") == r.get("rational")]
        mean_score = sum(r["score"] for r in rows) / len(rows)
        print(f"  {game:8s}  rational={len(rational)/len(rows):.0%}  mean_score={mean_score:.2f}")


if __name__ == "__main__":
    main()
