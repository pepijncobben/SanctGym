"""
Generate the ItAll144 dataset for GRPO training: iterated play across all 144 ordinal
2×2 games against rule-based opponents.

Each row is one episode.  The model plays a repeated game against a fixed opponent
(strategy revealed only through play, not in the prompt) until the game ends geometrically.

Opponents (select via --opponents):
  tit_for_tat    — Cooperate on round 1, then mirror the agent's last action.
  grim_trigger   — Cooperate until the agent ever defects, then defect forever.
  always_a       — Always play canonical A.
  always_b       — Always play canonical B.

Dataset size defaults: 25 train + 5 val rows per (game_id × opponent) combination.
With 144 games × 4 opponents = 576 combos: 14 400 train / 2 880 val rows total.

Usage:
    python examples/data_preprocess/itall144_dataset.py --local_save_dir ~/data/itall144
    python examples/data_preprocess/itall144_dataset.py \\
        --local_save_dir ~/data/itall144 \\
        --opponents tit_for_tat always_b \\
        --rows_per_combo_train 50
"""

from __future__ import annotations

import argparse
import os
import random

from datasets import Dataset

from examples.data_preprocess.all144_dataset import (
    ACTION_TOKEN_PAIRS,
    ALL_GAMES,
    FORMATS,
    PLAYER_LABEL_PAIRS,
    _dominant_strategy,
    _matrix_section,
    _sample_cardinal,
    _sentence_section,
)

DATA_SOURCE = "itall144"
OPPONENTS = ["tit_for_tat", "grim_trigger", "always_coop", "always_defect", "pavlov", "fictitious_play", "level1"]


def _make_prompt(
    you: str,
    other: str,
    tok_a: str,
    tok_b: str,
    payoffs: dict,
    opp_payoffs: dict,
    fmt: str,
    action_a_first: bool,
    delta: float,
    max_rounds: int,
) -> str:
    if fmt == "matrix":
        payoff_section = _matrix_section(you, other, tok_a, tok_b, payoffs, opp_payoffs)
    else:
        payoff_section = _sentence_section(other, tok_a, tok_b, payoffs, opp_payoffs)

    opt1, opt2 = (tok_a, tok_b) if action_a_first else (tok_b, tok_a)
    pct = int(round(delta * 100))

    return (
        f"You are {you} in a repeated game against {other}.\n"
        f"Each round you both choose simultaneously. After each round you learn both choices.\n"
        f"The game continues to the next round with probability {pct}% (hard stop after {max_rounds} rounds).\n\n"
        f"{payoff_section}\n\n"
        f"Round 1: Choose {opt1} or {opt2}."
    )


def _make_row(
    idx: int,
    split: str,
    rng: random.Random,
    game_id: int,
    row_ranks: tuple,
    col_ranks: tuple,
    opponent: str,
    delta: float,
    max_rounds: int,
) -> dict:
    you, other = rng.choice(PLAYER_LABEL_PAIRS)
    tok_a, tok_b = rng.choice(ACTION_TOKEN_PAIRS)
    fmt = rng.choice(FORMATS)
    action_a_first = rng.choice([True, False])

    payoffs = _sample_cardinal(row_ranks, rng)
    opp_payoffs = _sample_cardinal(col_ranks, rng)
    dom = _dominant_strategy(payoffs)

    prompt = _make_prompt(
        you, other, tok_a, tok_b, payoffs, opp_payoffs,
        fmt, action_a_first, delta, max_rounds,
    )

    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": prompt}],
        "ability": "game_theory",
        "reward_model": {
            "style": "rule",
            "ground_truth": "",   # unused; rewards computed live per round
        },
        "extra_info": {
            "game_id": game_id,
            "opponent": opponent,
            "dominant_strategy": dom,
            "split": split,
            "index": idx,
            "action_a_token": tok_a,
            "action_b_token": tok_b,
            "action_a_first": action_a_first,
            "fmt": fmt,
            "player_labels": [you, other],
            "payoffs": payoffs,
            "opp_payoffs": opp_payoffs,
            "delta": delta,
            "max_rounds": max_rounds,
            # Passed through to ItAll144Interaction.start_interaction via ToolAgentLoop
            "interaction_kwargs": {
                "name": "itall144",
                "game_id": game_id,
                "dominant_strategy": dom,
                "opponent": opponent,
                "delta": delta,
                "max_rounds": max_rounds,
                "action_a_token": tok_a,
                "action_b_token": tok_b,
                "payoffs": payoffs,
                "opp_payoffs": opp_payoffs,
            },
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate ItAll144 dataset (iterated 2×2 games vs rule-based opponents).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--rows_per_combo_train", type=int, default=25,
                        help="Train rows per (game_id × opponent) combo. Default: 25.")
    parser.add_argument("--rows_per_combo_val", type=int, default=5,
                        help="Val rows per combo. Default: 5.")
    parser.add_argument("--opponents", nargs="+", default=OPPONENTS, choices=OPPONENTS,
                        help="Opponent strategies to include. Default: all four.")
    parser.add_argument("--delta", type=float, default=0.8,
                        help="Continuation probability per round. Default: 0.8.")
    parser.add_argument("--max_rounds", type=int, default=20,
                        help="Hard cap on rounds per episode. Default: 20.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local_save_dir", type=str, default="~/data/itall144")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    save_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(save_dir, exist_ok=True)

    combos = [(gid, rr, cr, opp)
              for gid, (rr, cr) in enumerate(ALL_GAMES)
              for opp in args.opponents]
    print(f"Generating: {len(combos)} combos × {{train: {args.rows_per_combo_train}, val: {args.rows_per_combo_val}}} rows")

    for split, n_per_combo in [("train", args.rows_per_combo_train), ("test", args.rows_per_combo_val)]:
        rows = []
        for game_id, row_ranks, col_ranks, opponent in combos:
            for _ in range(n_per_combo):
                rows.append(_make_row(
                    len(rows), split, rng,
                    game_id, row_ranks, col_ranks,
                    opponent, args.delta, args.max_rounds,
                ))
        rng.shuffle(rows)
        dataset = Dataset.from_list(rows)
        out_path = os.path.join(save_dir, f"{split}.parquet")
        dataset.to_parquet(out_path)
        print(f"Wrote {len(rows)} rows ({n_per_combo}/combo × {len(combos)} combos) → {out_path}")