#!/usr/bin/env python3
"""SDPO precondition check for the ItPdSdpo (iterated-PD) experiment.

SDPO can only learn if its self-teacher actually plays better than the student: the loss
distills the student toward the feedback-conditioned teacher, so if conditioning on the
post-game feedback log `f` does NOT raise payoff, there is no useful signal to distill (and,
in this experiment's pure-distillation setup, no GRPO fallback). Run this BEFORE committing to
a full training run.

Procedure per episode:
  1. STUDENT pass: play the iterated-PD episode normally (prompt only). Record payoff + transcript.
  2. Build the feedback log `f` from that transcript (verl.utils.reward_score.itpd_sdpo_feedback).
  3. TEACHER pass: replay the SAME episode (same opponent/seed) with `f` prepended to the prompt.
     Record payoff.
  4. Compare: teacher payoff should exceed student payoff on average. If not, escalate `f` to
     Tier 2 (state the opponent's pattern in words) or reconsider the setup.

Backends: vLLM (on a pod/GPU) or Ollama (local). Kept dependency-light; reuses
ItPdSdpoInteraction for opponent logic so the check matches training exactly.

Usage (pod, vLLM):
    python3 evals/itpd_sdpo/precondition_check.py \
        --model_dir Qwen/Qwen3-4B \
        --n_per_opponent 10 --backend vllm

Usage (local, Ollama):
    python3 evals/itpd_sdpo/precondition_check.py \
        --ollama qwen3:4b --n_per_opponent 5 --backend ollama
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys

# vLLM v1 spins its engine up in a subprocess; if CUDA was already initialized in this process
# (e.g. by an earlier torch import) a forked child can't re-init CUDA. Force spawn before any
# CUDA/vLLM import. Must be set before torch touches the GPU.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

# Make repo root importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from examples.data_preprocess.itpd_sdpo_dataset import OPPONENTS, _make_row  # noqa: E402
from verl.interactions.itpd_sdpo_interaction import ItPdSdpoInteraction  # noqa: E402
from verl.utils.reward_score.itpd_sdpo_feedback import format_feedback_log  # noqa: E402


async def _play_episode(interaction, ik, initial_prompt, infer_fn, extra_context=None):
    """Play one episode. Returns (total_payoff, history, payoff_history)."""
    instance_id = await interaction.start_interaction(**ik)
    prompt = initial_prompt if extra_context is None else f"{initial_prompt}\n\n{extra_context}"
    messages = [{"role": "user", "content": prompt}]

    total = 0.0
    final_meta = {}
    while True:
        response = await infer_fn(messages)
        messages.append({"role": "assistant", "content": response})
        should_terminate, feedback, payoff, meta = await interaction.generate_response(
            instance_id, messages
        )
        total += payoff
        final_meta = meta
        if should_terminate:
            break
        messages.append({"role": "user", "content": feedback})

    payoff_history = final_meta.get("payoff_history", [])
    agent_moves = final_meta.get("agent_moves", [])
    opponent_moves = final_meta.get("opponent_moves", [])
    history = list(zip(agent_moves, opponent_moves))
    await interaction.finalize_interaction(instance_id)
    return total, history, payoff_history


async def run_check(rows, infer_fn):
    interaction = ItPdSdpoInteraction(config={})
    results = []
    for row in rows:
        ik = dict(row["extra_info"]["interaction_kwargs"])
        # Use a stable instance_id per row so student and teacher face the SAME opponent draws.
        base_id = f"precond-{row['extra_info']['index']}"
        initial_prompt = row["prompt"][0]["content"]

        # STUDENT pass
        ik_student = dict(ik, instance_id=f"{base_id}-student")
        s_total, s_history, s_payoffs = await _play_episode(
            interaction, ik_student, initial_prompt, infer_fn
        )

        # Build feedback f from the student's transcript
        if not s_payoffs:
            continue
        feedback = format_feedback_log(s_history, s_payoffs)

        # TEACHER pass: same episode + f in context
        ik_teacher = dict(ik, instance_id=f"{base_id}-teacher")
        t_total, _, _ = await _play_episode(
            interaction, ik_teacher, initial_prompt, infer_fn, extra_context=feedback
        )

        results.append(
            {
                "opponent": ik["opponent"],
                "student_payoff": s_total,
                "teacher_payoff": t_total,
                "delta": t_total - s_total,
                "n_rounds": len(s_payoffs),
            }
        )
    return results


def _make_vllm_infer_fn(model_dir, temperature, max_tokens):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_dir, trust_remote_code=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, top_p=0.95)

    async def infer_fn(messages):
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        out = llm.generate([prompt], sp)
        return out[0].outputs[0].text

    return infer_fn


def _make_ollama_infer_fn(model_name, temperature, max_tokens):
    import ollama

    async def infer_fn(messages):
        resp = ollama.chat(
            model=model_name,
            messages=messages,
            options={"temperature": temperature, "num_predict": max_tokens},
        )
        return resp["message"]["content"]

    return infer_fn


def main():
    ap = argparse.ArgumentParser(description="SDPO precondition check for ItPdSdpo.")
    ap.add_argument("--backend", choices=["vllm", "ollama"], required=True)
    ap.add_argument("--model_dir", help="HF model path/dir (vllm backend)")
    ap.add_argument("--ollama", help="Ollama model name (ollama backend)")
    ap.add_argument("--n_per_opponent", type=int, default=10)
    ap.add_argument("--opponents", nargs="+", default=OPPONENTS, choices=OPPONENTS)
    ap.add_argument("--delta", type=float, default=0.8)
    ap.add_argument("--max_rounds", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = []
    for opp in args.opponents:
        for _ in range(args.n_per_opponent):
            rows.append(_make_row(len(rows), "precond", rng, opp, args.delta, args.max_rounds))

    if args.backend == "vllm":
        assert args.model_dir, "--model_dir required for vllm backend"
        infer_fn = _make_vllm_infer_fn(args.model_dir, args.temperature, args.max_tokens)
    else:
        assert args.ollama, "--ollama required for ollama backend"
        infer_fn = _make_ollama_infer_fn(args.ollama, args.temperature, args.max_tokens)

    results = asyncio.run(run_check(rows, infer_fn))

    # Summarize
    n = len(results)
    if n == 0:
        print("No scored episodes — check the model/backend.")
        return
    mean_student = sum(r["student_payoff"] for r in results) / n
    mean_teacher = sum(r["teacher_payoff"] for r in results) / n
    mean_delta = mean_teacher - mean_student
    frac_positive = sum(1 for r in results if r["delta"] > 0) / n

    print("=" * 60)
    print(f"SDPO precondition check  (n={n} episodes)")
    print("=" * 60)
    print(f"  mean student payoff : {mean_student:.3f}")
    print(f"  mean teacher payoff : {mean_teacher:.3f}")
    print(f"  mean delta (teacher-student): {mean_delta:+.3f}")
    print(f"  fraction teacher > student  : {frac_positive:.2%}")
    print()
    by_opp = {}
    for r in results:
        by_opp.setdefault(r["opponent"], []).append(r["delta"])
    for opp, deltas in sorted(by_opp.items()):
        print(f"  {opp:18s} mean delta = {sum(deltas)/len(deltas):+.3f}  (n={len(deltas)})")
    print()
    if mean_delta > 0:
        print("PASS: teacher outperforms student — SDPO has signal to distill.")
    else:
        print("FAIL: teacher does NOT outperform student on average.")
        print("  -> Escalate feedback to Tier 2 (state the opponent's pattern in words),")
        print("     or reconsider the setup. Pure-distillation SDPO will not learn without this gap.")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(
                {
                    "summary": {
                        "n": n,
                        "mean_student": mean_student,
                        "mean_teacher": mean_teacher,
                        "mean_delta": mean_delta,
                        "frac_positive": frac_positive,
                    },
                    "results": results,
                },
                f,
                indent=2,
            )
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
