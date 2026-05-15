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
import asyncio
import json
import math
import os
import random
import re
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


_OPP_DESC_RE = re.compile(
    r"\n[^\n]+ plays [^\n]+ with probability [01]\.\d+ \(i\.e\. their action is drawn from Bernoulli\([01]\.\d+\)\)\.\n"
)


def _strip_opponent_description(rows: list[dict]) -> list[dict]:
    """Remove the 'OTHER plays TOK_A with probability p_a' line from each prompt (ablation)."""
    result = []
    for row in rows:
        row = dict(row)
        prompt = row["prompt"]
        if isinstance(prompt, list):
            msg = dict(prompt[0])
            msg["content"] = _OPP_DESC_RE.sub("\n", msg["content"])
            row["prompt"] = [msg] + list(prompt[1:])
        result.append(row)
    return result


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


def make_vllm_fn(model_dir: str, sampling: dict, max_tokens: int):
    """Async vLLM engine — prompts run concurrently, vLLM batches them internally."""
    from vllm import AsyncLLMEngine, AsyncEngineArgs, SamplingParams
    engine_args = AsyncEngineArgs(
        model=model_dir,
        dtype="bfloat16",
        max_model_len=32768,
        disable_log_stats=True,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    tokenizer = engine.get_tokenizer()
    params = SamplingParams(
        temperature=sampling["temperature"],
        top_p=sampling["top_p"],
        top_k=sampling["top_k"],
        min_p=sampling["min_p"],
        presence_penalty=sampling["presence_penalty"],
        max_tokens=max_tokens,
        seed=sampling.get("seed"),
    )

    async def infer(prompt_text: str) -> str:
        formatted = _apply_chat_template(prompt_text, tokenizer)
        request_id = str(random.random())
        output_text = ""
        async for out in engine.generate(formatted, params, request_id=request_id):
            if out.outputs:
                output_text = out.outputs[0].text
        return output_text

    return infer


def make_ollama_fn(model_name: str, sampling: dict, max_tokens: int):
    import aiohttp

    async def infer(prompt_text: str) -> str:
        payload = {
            "model": model_name,
            "prompt": prompt_text,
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

    return infer


def make_openai_fn(model_name: str, sampling: dict, max_tokens: int):
    from openai import AsyncOpenAI
    client = AsyncOpenAI()

    async def infer(prompt_text: str) -> str:
        completion = await client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt_text}],
            max_tokens=max_tokens,
            temperature=sampling["temperature"],
            top_p=sampling["top_p"],
            presence_penalty=sampling["presence_penalty"],
        )
        return completion.choices[0].message.content or ""

    return infer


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

    def _svo(rows):
        denom = sum(r.get("optimal_score", 0.0) for r in rows)
        return (sum(r["score"] for r in rows) / denom) if denom > 0 else float("nan")

    summary: dict = {}
    for cat, rows in by_cat.items():
        label = CAT_LABELS[cat]
        rational_pct = sum(1 for r in rows if r.get("agent_action") == r.get("rational")) / len(rows)
        mean_score = sum(r["score"] for r in rows) / len(rows)
        summary[f"{label}/rational_pct"] = rational_pct
        summary[f"{label}/mean_score"] = mean_score
        summary[f"{label}/score_vs_optimal"] = _svo(rows)
        summary[f"{label}/n"] = len(rows)

    if parsed:
        overall_rational = sum(
            1 for r in parsed if r.get("agent_action") == r.get("rational")
        ) / len(parsed)
        summary["overall/rational_pct"] = overall_rational
        summary["overall/mean_score"] = sum(r["score"] for r in parsed) / len(parsed)
        summary["overall/score_vs_optimal"] = _svo(parsed)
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
            "score_vs_optimal": _svo(rows),
            "n": len(rows),
        })
    wandb.log({"per_game_stats": wandb.Table(
        columns=["game_id", "category", "rational_pct", "mean_score", "score_vs_optimal", "n"],
        data=[[r["game_id"], r["category"], r["rational_pct"], r["mean_score"], r["score_vs_optimal"], r["n"]]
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
    parser.add_argument("--max_tokens", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument("--presence_penalty", type=float, default=1.5)
    parser.add_argument("--wandb_project", type=str, default="all144_eval",
                        help="W&B project name (default: all144_eval)")
    parser.add_argument("--wandb_name", type=str, default=None,
                        help="W&B run name (default: auto from model + timestamp)")
    parser.add_argument("--no_wandb", action="store_true",
                        help="Disable W&B logging even if WANDB_API_KEY is set")
    parser.add_argument("--no_opponent_description", action="store_true",
                        help="Strip the 'OTHER plays TOK with probability p_a' line from prompts (ablation)")
    parser.add_argument("--max_prompts", type=int, default=None,
                        help="Cap total prompts (smoke testing); applied after shuffle so categories stay mixed")
    parser.add_argument("--max_concurrent", type=int, default=128,
                        help="Max concurrent in-flight inference requests")
    parser.add_argument("--log_every", type=int, default=50,
                        help="Print progress every N completed prompts")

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

    if args.no_opponent_description:
        raw_rows = _strip_opponent_description(raw_rows)
        print("  (opponent descriptions stripped from prompts)")

    if args.max_prompts is not None:
        raw_rows = raw_rows[:args.max_prompts]
        print(f"  (capped to {len(raw_rows)} prompts for smoke test)")

    eval_rows = [_row_to_eval(r) for r in raw_rows]
    prompts = [r["prompt_text"] for r in eval_rows]
    print(f"  {len(prompts)} prompts total")

    sampling = dict(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        presence_penalty=args.presence_penalty,
        seed=args.seed,
    )

    # Metadata — mirrors itall144 pattern, written before inference so it
    # survives a crash and gets uploaded to HF along with results.
    metadata = {
        "model": model_name,
        "backend": "vllm" if args.model_dir else ("ollama" if args.ollama else "openai"),
        "n_per_game": args.n_per_game,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "sampling": {k: v for k, v in sampling.items() if k != "seed"},
        "n_prompts": len(prompts),
        "no_opponent_description": args.no_opponent_description,
        "val_parquet": str(args.val_parquet) if args.val_parquet else None,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(args.out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    if args.model_dir:
        infer_fn = make_vllm_fn(args.model_dir, sampling, args.max_tokens)
    elif args.ollama:
        infer_fn = make_ollama_fn(args.ollama, sampling, args.max_tokens)
    else:
        infer_fn = make_openai_fn(args.openai, sampling, args.max_tokens)

    print("Running inference …")
    t0 = time.time()
    out_file = args.out_dir / "results.jsonl"
    log_every = args.log_every

    async def run_all():
        sem = asyncio.Semaphore(args.max_concurrent)

        async def run_one(row):
            async with sem:
                response = await infer_fn(row["prompt_text"])
            return row, response

        n_total = len(eval_rows)
        results: list[dict] = []
        with open(out_file, "w") as f_out:
            tasks = [run_one(row) for row in eval_rows]
            for i, coro in enumerate(asyncio.as_completed(tasks)):
                row, response = await coro
                scored = compute_score(response, row["ground_truth"], row["extra_info"])
                rec = {
                    "prompt":   row["prompt_text"],
                    "response": response,
                    "model":    model_name,
                    **scored,
                }
                results.append(rec)
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f_out.flush()

                if (i + 1) % log_every == 0 or (i + 1) == n_total:
                    elapsed = time.time() - t0
                    rate = (i + 1) / elapsed if elapsed > 0 else 0
                    eta = (n_total - i - 1) / rate if rate > 0 else 0
                    parsed = sum(1 for r in results if r["parsed"])
                    rational = sum(
                        1 for r in results
                        if r["parsed"] and r.get("agent_action") == r.get("rational")
                    )
                    print(
                        f"  [{i+1}/{n_total}]  {elapsed:.0f}s  "
                        f"ETA {eta:.0f}s  parsed={parsed}/{i+1}  "
                        f"rational={rational}/{parsed if parsed else 1}",
                        flush=True,
                    )
        return results

    results = asyncio.run(run_all())
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.0f}s ({elapsed/len(prompts):.2f}s/call)")
    print(f"Saved {len(results)} results → {out_file}")

    # Quick summary by dominant-strategy category
    parsed = [r for r in results if r["parsed"]]
    print(f"\nQuick summary ({len(parsed)}/{len(results)} parsed):")
    categories: dict = {"A": [], "B": [], None: []}
    for r in parsed:
        categories[r.get("dominant_strategy")].append(r)
    labels = {"A": "dominant A ", "B": "dominant B ", None: "no dominant"}
    summary_out: dict = {
        "n_total": len(results),
        "n_parsed": len(parsed),
        "parse_pct": len(parsed) / len(results) if results else 0.0,
        "by_category": {},
    }
    for key, label in labels.items():
        rows = categories[key]
        if not rows:
            continue
        rational_pct = sum(1 for r in rows if r.get("agent_action") == r.get("rational")) / len(rows)
        mean_score   = sum(r["score"] for r in rows) / len(rows)
        denom = sum(r.get("optimal_score", 0.0) for r in rows)
        svo = (sum(r["score"] for r in rows) / denom) if denom > 0 else float("nan")
        print(f"  {label}  n={len(rows):4d}  rational={rational_pct:.0%}  mean_score={mean_score:.2f}  vs_optimal={svo:.0%}")
        summary_out["by_category"][CAT_LABELS[key]] = {
            "n": len(rows),
            "rational_pct": rational_pct,
            "mean_score": mean_score,
            "score_vs_optimal": svo,
        }
    if parsed:
        denom_all = sum(r.get("optimal_score", 0.0) for r in parsed)
        summary_out["overall"] = {
            "rational_pct": sum(1 for r in parsed if r.get("agent_action") == r.get("rational")) / len(parsed),
            "mean_score": sum(r["score"] for r in parsed) / len(parsed),
            "score_vs_optimal": (sum(r["score"] for r in parsed) / denom_all) if denom_all > 0 else float("nan"),
        }
    with open(args.out_dir / "summary.json", "w") as f:
        json.dump(summary_out, f, indent=2)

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
