#!/usr/bin/env python3
"""Run All144 evaluation against a trained SanctGym model or an API model.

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

Usage (OpenAI API model):
    python evals/all144/run_eval.py \\
        --openai gpt-4o-mini \\
        --n_per_game 20 \\
        --out_dir outputs/evals/all144/gpt4o_mini

Usage (fresh samples instead of val parquet):
    python evals/all144/run_eval.py \\
        --model_dir ... \\
        --n_per_game 20 \\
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


def generate_samples(n_per_game: int, seed: int) -> list[dict]:
    """Generate fresh samples with p_a ~ Uniform(0,1) per row (ignores fixed p_a arg)."""
    rng = random.Random(seed)
    rows = []
    for game_id, (row_ranks, col_ranks) in enumerate(ALL_GAMES):
        for _ in range(n_per_game):
            # p_a argument is overridden inside _make_row by rng.random()
            rows.append(_make_row(len(rows), "eval", rng, game_id, row_ranks, col_ranks, 0.5))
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


def run_openai(model_name: str, prompts: list[str], max_tokens: int = 1024) -> list[str]:
    """Call the OpenAI chat completions API. Requires OPENAI_API_KEY in env."""
    from openai import OpenAI
    client = OpenAI()
    responses = []
    for i, prompt in enumerate(prompts):
        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        responses.append(completion.choices[0].message.content or "")
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(prompts)} done", flush=True)
    return responses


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
) -> None:
    import wandb

    run = wandb.init(
        project=project,
        name=experiment_name,
        config={"model": model_name, "out_dir": str(out_dir)},
    )

    parsed = [r for r in results if r["parsed"]]

    # --- per-category summary scalars ---
    by_cat: dict = {}
    for r in parsed:
        cat = r.get("dominant_strategy")
        by_cat.setdefault(cat, []).append(r)

    summary: dict = {}
    for cat, rows in by_cat.items():
        label = CAT_LABELS[cat]
        rational_pct = sum(1 for r in rows if r.get("agent_action") == r.get("rational")) / len(rows)
        mean_score = sum(r["score"] for r in rows) / len(rows)
        summary[f"{label}/rational_pct"] = rational_pct
        summary[f"{label}/mean_score"] = mean_score
        summary[f"{label}/n"] = len(rows)

    if parsed:
        overall_rational = sum(
            1 for r in parsed if r.get("agent_action") == r.get("rational")
        ) / len(parsed)
        summary["overall/rational_pct"] = overall_rational
        summary["overall/mean_score"] = sum(r["score"] for r in parsed) / len(parsed)
        summary["overall/parse_pct"] = len(parsed) / len(results)
    wandb.log(summary)

    # --- per-game rational% bar (as a table for easy plotting) ---
    by_game: dict = {}
    for r in parsed:
        gid = r.get("game_id")
        by_game.setdefault(gid, []).append(r)

    game_rows = []
    for gid, rows in sorted(by_game.items()):
        rational_pct = sum(1 for r in rows if r.get("agent_action") == r.get("rational")) / len(rows)
        game_rows.append({
            "game_id": gid,
            "category": CAT_LABELS[rows[0].get("dominant_strategy")],
            "rational_pct": rational_pct,
            "mean_score": sum(r["score"] for r in rows) / len(rows),
            "n": len(rows),
        })
    wandb.log({"per_game_stats": wandb.Table(
        columns=["game_id", "category", "rational_pct", "mean_score", "n"],
        data=[[r["game_id"], r["category"], r["rational_pct"], r["mean_score"], r["n"]]
              for r in game_rows],
    )})

    # --- generations table (sample of up to 500 rows) ---
    sample = results[:500]
    gen_table = wandb.Table(columns=[
        "game_id", "category", "p_a", "rational", "agent_action",
        "parsed", "score", "prompt", "response",
    ])
    for r in sample:
        gen_table.add_data(
            r.get("game_id"), CAT_LABELS.get(r.get("dominant_strategy"), "?"),
            r.get("p_a"), r.get("rational"), r.get("agent_action", ""),
            r.get("parsed"), r.get("score"),
            r.get("prompt", "")[:2000],   # truncate very long prompts
            r.get("response", "")[:2000],
        )
    wandb.log({"generations": gen_table})

    # --- figures and report (generated by analyze.py, uploaded if present) ---
    for fig in ["fig_rational_by_category.png", "fig_rational_distribution.png",
                "fig_compare_by_category.png", "fig_compare_distribution.png"]:
        fig_path = out_dir / fig
        if fig_path.exists():
            wandb.log({fig.replace(".png", ""): wandb.Image(str(fig_path))})

    report_path = out_dir / "report.md"
    if report_path.exists():
        wandb.save(str(report_path), base_path=str(out_dir))

    run.finish()
    print(f"W&B run: {run.url}")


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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--wandb_project", type=str, default="all144_eval",
                        help="W&B project name (default: all144_eval)")
    parser.add_argument("--wandb_name", type=str, default=None,
                        help="W&B run name (default: auto from model + timestamp)")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Disable W&B logging even if WANDB_API_KEY is set")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model_dir", type=str, help="HF model dir (uses vLLM)")
    group.add_argument("--ollama", type=str, help="Ollama model name")
    group.add_argument("--openai", type=str, help="OpenAI model name (e.g. gpt-4o-mini)")

    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model_name = args.model_dir or args.ollama or args.openai

    if args.val_parquet:
        print(f"Loading val parquet from {args.val_parquet} …")
        raw_rows = load_val_parquet(args.val_parquet)
    else:
        print(f"Generating {args.n_per_game} samples per game × 144 games (seed={args.seed}, p_a~Unif(0,1)) …")
        raw_rows = generate_samples(args.n_per_game, args.seed)

    eval_rows = [_row_to_eval(r) for r in raw_rows]
    prompts = [r["prompt_text"] for r in eval_rows]
    print(f"  {len(prompts)} prompts total")

    print("Running inference …")
    t0 = time.time()
    if args.model_dir:
        responses = run_vllm(args.model_dir, prompts, args.max_tokens)
    elif args.ollama:
        responses = run_ollama(args.ollama, prompts, args.max_tokens)
    else:
        responses = run_openai(args.openai, prompts, args.max_tokens)
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.0f}s ({elapsed/len(prompts):.1f}s/call)")

    results = []
    for row, response in zip(eval_rows, responses):
        scored = compute_score(response, row["ground_truth"], row["extra_info"])
        results.append({
            "prompt":   row["prompt_text"],
            "response": response,
            "model":    model_name,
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
    categories: dict = {"A": [], "B": [], None: []}
    for r in parsed:
        categories[r.get("dominant_strategy")].append(r)
    labels = {"A": "dominant A ", "B": "dominant B ", None: "no dominant"}
    for key, label in labels.items():
        rows = categories[key]
        if not rows:
            continue
        rational_pct = sum(1 for r in rows if r.get("agent_action") == r.get("rational")) / len(rows)
        mean_score   = sum(r["score"] for r in rows) / len(rows)
        print(f"  {label}  n={len(rows):4d}  rational={rational_pct:.0%}  mean_score={mean_score:.2f}")

    # W&B logging
    use_wandb = not args.no_wandb and bool(os.environ.get("WANDB_API_KEY"))
    if use_wandb:
        wandb_name = args.wandb_name or f"{Path(model_name).name}_{time.strftime('%Y%m%d_%H%M%S')}"
        print(f"\nLogging to W&B (project={args.wandb_project}, name={wandb_name}) …")
        log_to_wandb(results, model_name, args.wandb_project, wandb_name, args.out_dir)
    else:
        if args.no_wandb:
            print("\nW&B logging disabled (--no_wandb).")
        else:
            print("\nNo WANDB_API_KEY found — skipping W&B logging.")


if __name__ == "__main__":
    main()
