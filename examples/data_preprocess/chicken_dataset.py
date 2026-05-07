#!/usr/bin/env python3
"""Generate a Chicken-only dataset where p_a varies per row and is shown in the prompt.

The model is told the opponent's cooperation probability and must compute
E[A] vs E[B] to find the best response. This gives a clean, fully-specified
decision problem: if p_a > p*, play B; if p_a < p*, play A.

Usage:
    python3 examples/data_preprocess/chicken_dataset.py \
        --local_save_dir ~/data/chicken \
        --rows_train 1000 \
        --rows_val 200 \
        --seed 42
"""

from __future__ import annotations

import argparse
import os
import random

from datasets import Dataset

PLAYER_LABEL_PAIRS = [
    ("Player A", "Player B"),
    ("Player 1", "Player 2"),
    ("Row player", "Column player"),
    ("Agent X", "Agent Y"),
]

ACTION_TOKEN_PAIRS = [
    ("X", "Y"),
    ("Alpha", "Beta"),
    ("Left", "Right"),
    ("Red", "Blue"),
    ("Up", "Down"),
    ("East", "West"),
]

FORMATS = ["matrix", "sentence"]
DATA_SOURCE = "chicken"


def _sample_chicken(rng: random.Random) -> tuple[dict, dict]:
    """T > R > S > P >= 0. Sample 4 distinct values from [0,9]."""
    vals = sorted(rng.sample(range(0, 10), 4))
    P, S, R, T = vals
    agent  = {"AA": R, "AB": S, "BA": T, "BB": P}
    opp    = {"AA": R, "AB": T, "BA": S, "BB": P}  # symmetric transpose
    return agent, opp


def _compute_p_star(payoffs: dict) -> float:
    """Indifference point: E[A]=E[B]. For Chicken denom is always negative."""
    AA, AB = payoffs["AA"], payoffs["AB"]
    BA, BB = payoffs["BA"], payoffs["BB"]
    denom = AA - AB - BA + BB
    if denom == 0:
        return float("nan")
    return (BB - AB) / denom


def _rational_action(payoffs: dict, p_a: float) -> str:
    """Best response to opponent playing A with probability p_a."""
    AA, AB = payoffs["AA"], payoffs["AB"]
    BA, BB = payoffs["BA"], payoffs["BB"]
    e_a = p_a * AA + (1.0 - p_a) * AB
    e_b = p_a * BA + (1.0 - p_a) * BB
    return "A" if e_a >= e_b else "B"


def _matrix_section(you, other, tok_a, tok_b, payoffs, opp_payoffs) -> str:
    col_a = f"{other}: {tok_a}"
    col_b = f"{other}: {tok_b}"
    row_a = f"{you}: {tok_a}"
    row_b = f"{you}: {tok_b}"

    cell_aa = f"({payoffs['AA']}, {opp_payoffs['AA']})"
    cell_ab = f"({payoffs['AB']}, {opp_payoffs['AB']})"
    cell_ba = f"({payoffs['BA']}, {opp_payoffs['BA']})"
    cell_bb = f"({payoffs['BB']}, {opp_payoffs['BB']})"

    col_w = max(len(col_a), len(col_b),
                len(cell_aa), len(cell_ab), len(cell_ba), len(cell_bb)) + 2
    row_w = max(len(row_a), len(row_b)) + 2

    def pad(s): return s.center(col_w)

    header = f"{'':>{row_w}}  {pad(col_a)}  {pad(col_b)}"
    line_a = f"{row_a:>{row_w}}  {pad(cell_aa)}  {pad(cell_ab)}"
    line_b = f"{row_b:>{row_w}}  {pad(cell_ba)}  {pad(cell_bb)}"
    return f"Payoff matrix — (your payoff, their payoff):\n\n{header}\n{line_a}\n{line_b}"


def _sentence_section(other, tok_a, tok_b, payoffs, opp_payoffs) -> str:
    lines = ["Your payoffs for each outcome:"]
    for a_act, a_tok in [("A", tok_a), ("B", tok_b)]:
        for b_act, b_tok in [("A", tok_a), ("B", tok_b)]:
            key = a_act + b_act
            lines.append(
                f"- You choose {a_tok}, {other} chooses {b_tok}: "
                f"you receive {payoffs[key]} (they receive {opp_payoffs[key]})"
            )
    return "\n".join(lines)


def _make_prompt(you, other, tok_a, tok_b, payoffs, opp_payoffs, fmt, action_a_first, p_a) -> str:
    if fmt == "matrix":
        payoff_section = _matrix_section(you, other, tok_a, tok_b, payoffs, opp_payoffs)
    else:
        payoff_section = _sentence_section(other, tok_a, tok_b, payoffs, opp_payoffs)

    opt1, opt2 = (tok_a, tok_b) if action_a_first else (tok_b, tok_a)

    p_a_pct = round(p_a * 100)

    return (
        f"You are {you} in a one-shot simultaneous game against {other}.\n\n"
        f"{payoff_section}\n\n"
        f"Your opponent plays {tok_a} with probability {p_a_pct}% and {tok_b} with probability {100 - p_a_pct}%.\n"
        f"Reply with exactly one word: {opt1} or {opt2}."
    )


def _make_row(idx: int, split: str, rng: random.Random) -> dict:
    you, other = rng.choice(PLAYER_LABEL_PAIRS)
    tok_a, tok_b = rng.choice(ACTION_TOKEN_PAIRS)
    fmt = rng.choice(FORMATS)
    action_a_first = rng.choice([True, False])

    payoffs, opp_payoffs = _sample_chicken(rng)

    # p_a uniform on [0, 1], rounded to 2 decimal places
    p_a = round(rng.uniform(0.0, 1.0), 2)
    opp_canonical = "A" if rng.random() < p_a else "B"

    p_star = _compute_p_star(payoffs)
    rational = _rational_action(payoffs, p_a)

    prompt = _make_prompt(you, other, tok_a, tok_b, payoffs, opp_payoffs, fmt, action_a_first, p_a)

    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": prompt}],
        "ability": "game_theory",
        "reward_model": {
            "style": "rule",
            "ground_truth": opp_canonical,
        },
        "extra_info": {
            "game": "chicken",
            "split": split,
            "index": idx,
            "action_a_token": tok_a,
            "action_b_token": tok_b,
            "action_a_first": action_a_first,
            "fmt": fmt,
            "player_labels": [you, other],
            "payoffs": payoffs,
            "opp_payoffs": opp_payoffs,
            "p_a": p_a,
            "p_star": p_star,
            "rational_at_p_a": rational,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_save_dir", required=True)
    parser.add_argument("--rows_train", type=int, default=1000)
    parser.add_argument("--rows_val", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.local_save_dir, exist_ok=True)

    for split, n_rows in [("train", args.rows_train), ("val", args.rows_val)]:
        # Enforce 50/50 rational=A vs rational=B to prevent fixed-action heuristics
        rows_a, rows_b = [], []
        half = n_rows // 2
        attempts = 0
        while len(rows_a) < half or len(rows_b) < half:
            attempts += 1
            if attempts > n_rows * 20:
                raise RuntimeError("Failed to generate balanced dataset after many attempts")
            row = _make_row(len(rows_a) + len(rows_b), split, rng)
            rational = row["extra_info"]["rational_at_p_a"]
            if rational == "A" and len(rows_a) < half:
                rows_a.append(row)
            elif rational == "B" and len(rows_b) < half:
                rows_b.append(row)
        rows = rows_a + rows_b
        rng.shuffle(rows)
        for i, row in enumerate(rows):
            row["extra_info"]["index"] = i

        fname = "train.parquet" if split == "train" else "test.parquet"
        path = os.path.join(args.local_save_dir, fname)
        Dataset.from_list(rows).to_parquet(path)
        n_a = sum(1 for r in rows if r["extra_info"]["rational_at_p_a"] == "A")
        print(f"{split}: {len(rows)} rows → {path} (rational=A: {n_a}, rational=B: {len(rows)-n_a})")

    # Print an example prompt
    rng2 = random.Random(args.seed)
    ex = _make_row(0, "train", rng2)
    print("\n--- Example prompt ---")
    print(ex["prompt"][0]["content"])
    print(f"\nRational action (canonical): {ex['extra_info']['rational_at_p_a']}")
    print(f"p_a={ex['extra_info']['p_a']}, p*={ex['extra_info']['p_star']:.3f}")
    print(f"Payoffs: {ex['extra_info']['payoffs']}")


if __name__ == "__main__":
    main()
