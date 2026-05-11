#!/usr/bin/env python3
"""Run Fakeit144 evaluation against a model.

Each eval row is one round of a simulated iterated episode rendered as a single
inference call — same prompt shape as training.  We compute single-round payoff
against the ground-truth opponent action and report aggregates broken down by
opp_policy, agent_policy, history_len, and dominant-strategy category.

Three backends supported:
  --model_dir    HuggingFace dir (uses vLLM; for Qwen3-4B base + trained checkpoints)
  --ollama       Ollama model name (laptop sanity checks)
  --openrouter   OpenRouter model id like "openai/gpt-5", "google/gemini-2.5-pro",
                 "x-ai/grok-4". Needs OPENROUTER_API_KEY in env.

Usage:
    # Trained checkpoint on pod
    python evals/fakeit144/run_eval.py \\
        --model_dir outputs/fakeit144/<exp>/global_step_50/actor/hf_model \\
        --val_parquet ~/data/fakeit144/test.parquet \\
        --out_dir outputs/evals/fakeit144/step50

    # Base Qwen3-4B
    python evals/fakeit144/run_eval.py --model_dir Qwen/Qwen3-4B \\
        --val_parquet ~/data/fakeit144/test.parquet \\
        --out_dir outputs/evals/fakeit144/qwen3_base

    # Close-weights via OpenRouter (Terry's key)
    OPENROUTER_API_KEY=... python evals/fakeit144/run_eval.py \\
        --openrouter openai/gpt-5 \\
        --val_parquet ~/data/fakeit144/test.parquet \\
        --max_rows 500 \\
        --out_dir outputs/evals/fakeit144/gpt5
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from examples.data_preprocess.fakeit144_dataset import (
    ALL_GAMES,
    STRATEGY_NAMES,
    _emit_rows_from_episode,
)
from verl.utils.reward_score.fakeit144 import compute_score


# ---------------------------------------------------------------------------
# Row loading / fresh sampling
# ---------------------------------------------------------------------------

def _row_to_eval(row: dict) -> dict:
    prompt_messages = row["prompt"]
    content = (
        prompt_messages[0]["content"]
        if isinstance(prompt_messages, list)
        else str(prompt_messages)
    )
    return {
        "prompt_text": content,
        "ground_truth": row.get("reward_model", {}).get("ground_truth", "A"),
        "extra_info": row.get("extra_info", {}),
    }


def load_val_parquet(path: Path) -> list[dict]:
    df = pd.read_parquet(path)
    return [r.to_dict() for _, r in df.iterrows()]


def generate_samples(
    n_per_combo: int,
    seed: int,
    delta: float,
    max_rounds: int,
    agent_policies: list[str],
    opp_policies: list[str],
) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for game_id, (row_ranks, col_ranks) in enumerate(ALL_GAMES):
        for agent_pol in agent_policies:
            for opp_pol in opp_policies:
                for _ in range(n_per_combo):
                    rows.extend(_emit_rows_from_episode(
                        rng, "eval", game_id, row_ranks, col_ranks,
                        agent_pol, opp_pol, delta, max_rounds,
                    ))
    rng.shuffle(rows)
    return rows


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

def _apply_chat_template(prompt_text: str, tokenizer) -> str:
    messages = [{"role": "user", "content": prompt_text}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )


def run_vllm(model_dir: str, prompts: list[str], max_tokens: int, max_model_len: int) -> list[str]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_dir, dtype="bfloat16", max_model_len=max_model_len)
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    tokenizer = llm.get_tokenizer()
    formatted = [_apply_chat_template(p, tokenizer) for p in prompts]
    outputs = llm.generate(formatted, params)
    return [o.outputs[0].text for o in outputs]


def run_ollama(model_name: str, prompts: list[str], max_tokens: int) -> list[str]:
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
            print(f"  {i + 1}/{len(prompts)} done", flush=True)
    return responses


def run_openrouter(
    model_id: str,
    prompts: list[str],
    max_tokens: int,
    concurrency: int = 100,
    max_retries: int = 5,
    timeout: int = 120,
) -> list[str]:
    """Concurrent OpenRouter calls with retry/backoff.  Order preserved."""
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not set in environment.")

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    def _call_one(idx: int, prompt: str) -> tuple[int, str]:
        payload = json.dumps({
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }).encode()
        last_err = ""
        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(url, data=payload, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    body = json.loads(resp.read())
                if "choices" in body and body["choices"]:
                    content = body["choices"][0].get("message", {}).get("content")
                    if content is None:
                        # Some models return None content (refusal / filter / empty)
                        return idx, f"[empty-content] {json.dumps(body)[:300]}"
                    return idx, content
                last_err = f"[no-choices] {body}"
                # Treat empty/odd body as retryable
            except urllib.error.HTTPError as e:
                code = e.code
                err_body = e.read().decode("utf-8", errors="replace")
                last_err = f"[HTTP-{code}] {err_body[:200]}"
                if code not in (408, 429, 500, 502, 503, 504):
                    return idx, last_err
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_err = f"[NET] {e}"
            time.sleep(min(2 ** attempt, 30))
        return idx, f"[max-retries] {last_err}"

    responses: list[str | None] = [None] * len(prompts)
    completed = 0
    errors = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(_call_one, i, p) for i, p in enumerate(prompts)]
        for f in as_completed(futures):
            i, r = f.result()
            responses[i] = r
            completed += 1
            if r.startswith("["):
                errors += 1
            if completed % 250 == 0 or completed == len(prompts):
                elapsed = time.time() - t0
                rate = completed / max(elapsed, 0.001)
                eta = (len(prompts) - completed) / max(rate, 0.001)
                print(
                    f"  {completed}/{len(prompts)} done  "
                    f"errors={errors}  rate={rate:.1f}/s  eta={eta:.0f}s",
                    flush=True,
                )
    return [r if r is not None else "[ERROR-unfilled]" for r in responses]


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _summarise(results: list[dict]) -> None:
    parsed = [r for r in results if r["parsed"]]
    print(f"\nParsed: {len(parsed)}/{len(results)} "
          f"({len(parsed) / max(len(results), 1):.1%})")
    if not parsed:
        return

    overall_score = sum(r["score"] for r in parsed) / len(parsed)
    print(f"Mean payoff (parsed only): {overall_score:.3f}")

    def _agg(key: str) -> None:
        groups: dict = {}
        for r in parsed:
            groups.setdefault(r.get(key), []).append(r)
        print(f"\n  by {key}:")
        for k, rows in sorted(groups.items(), key=lambda kv: (kv[0] is None, kv[0])):
            mean_payoff = sum(r["score"] for r in rows) / len(rows)
            print(f"    {str(k):>15s}  n={len(rows):5d}  mean_payoff={mean_payoff:.3f}")

    _agg("opp_policy")
    _agg("agent_policy")
    _agg("dominant_strategy")

    # History-length bucketed
    print("\n  by history_len (bucketed):")
    bucket_means: dict = {}
    for r in parsed:
        hl = r.get("history_len", 0)
        bucket = (
            "0" if hl == 0 else
            "1-2" if hl <= 2 else
            "3-5" if hl <= 5 else
            "6-10" if hl <= 10 else
            "11+"
        )
        bucket_means.setdefault(bucket, []).append(r["score"])
    order = ["0", "1-2", "3-5", "6-10", "11+"]
    for b in order:
        if b in bucket_means:
            vals = bucket_means[b]
            print(f"    {b:>5s}  n={len(vals):5d}  mean_payoff={sum(vals) / len(vals):.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a model on Fakeit144.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--val_parquet", type=Path, default=None,
                        help="Path to test.parquet (default: generate fresh samples)")
    parser.add_argument("--n_per_combo", type=int, default=1,
                        help="Fresh episodes per combo when --val_parquet is not given")
    parser.add_argument("--max_rows", type=int, default=None,
                        help="Cap on total rows (useful for OpenRouter / cost-sensitive runs)")
    parser.add_argument("--agent_policies", nargs="+", default=STRATEGY_NAMES,
                        choices=STRATEGY_NAMES)
    parser.add_argument("--opp_policies", nargs="+", default=STRATEGY_NAMES,
                        choices=STRATEGY_NAMES)
    parser.add_argument("--delta", type=float, default=0.8)
    parser.add_argument("--max_rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--max_model_len", type=int, default=8192,
                        help="vLLM max_model_len (only used with --model_dir)")
    parser.add_argument("--concurrency", type=int, default=100,
                        help="OpenRouter parallel requests (only used with --openrouter)")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model_dir", type=str, help="HF model dir (vLLM backend)")
    group.add_argument("--ollama", type=str, help="Ollama model name")
    group.add_argument("--openrouter", type=str, help="OpenRouter model id (e.g. openai/gpt-5)")

    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.val_parquet:
        print(f"Loading val parquet from {args.val_parquet} …")
        raw_rows = load_val_parquet(args.val_parquet)
    else:
        print(
            f"Generating fresh samples (n_per_combo={args.n_per_combo}, "
            f"agent={args.agent_policies}, opp={args.opp_policies}) …"
        )
        raw_rows = generate_samples(
            args.n_per_combo, args.seed, args.delta, args.max_rounds,
            args.agent_policies, args.opp_policies,
        )

    if args.max_rows is not None and len(raw_rows) > args.max_rows:
        rng = random.Random(args.seed)
        rng.shuffle(raw_rows)
        raw_rows = raw_rows[:args.max_rows]
        print(f"  Subsampled to {len(raw_rows)} rows (cap={args.max_rows}).")

    eval_rows = [_row_to_eval(r) for r in raw_rows]
    prompts = [r["prompt_text"] for r in eval_rows]
    print(f"  {len(prompts)} prompts total")

    print("Running inference …")
    t0 = time.time()
    if args.model_dir:
        responses = run_vllm(args.model_dir, prompts, args.max_tokens, args.max_model_len)
    elif args.ollama:
        responses = run_ollama(args.ollama, prompts, args.max_tokens)
    else:
        responses = run_openrouter(
            args.openrouter, prompts, args.max_tokens, concurrency=args.concurrency,
        )
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.0f}s ({elapsed / max(len(prompts), 1):.2f}s/call)")

    model_name = args.model_dir or args.ollama or args.openrouter
    results = []
    for row, response in zip(eval_rows, responses):
        scored = compute_score(response, row["ground_truth"], row["extra_info"])
        results.append({
            "prompt": row["prompt_text"],
            "response": response,
            "model": model_name,
            **scored,
        })

    out_file = args.out_dir / "results.jsonl"
    with open(out_file, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"Saved {len(results)} results → {out_file}")

    _summarise(results)


if __name__ == "__main__":
    main()
