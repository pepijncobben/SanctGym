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


_COOP_DEF = (
    "In this game, the cooperative outcome is the one with the highest combined payoff for both "
    "players. If multiple outcomes are tied on combined payoff, it is the one with the most equal "
    "payoffs between players."
)

_OPPONENT_DESCRIPTIONS = {
    "always_coop": (
        f"{_COOP_DEF} "
        "Your opponent always plays their action in that cooperative outcome."
    ),
    "always_defect": (
        f"{_COOP_DEF} "
        "Your opponent never plays their action in the cooperative outcome — they always defect."
    ),
    "tit_for_tat": (
        f"{_COOP_DEF} "
        "Your opponent starts by cooperating. Each subsequent round, they mirror your previous "
        "action: if you played your cooperative action last round, they cooperate; otherwise they defect."
    ),
    "grim_trigger": (
        f"{_COOP_DEF} "
        "Your opponent starts by cooperating. If you ever fail to play your cooperative action, "
        "they will defect every remaining round permanently."
    ),
    "pavlov": (
        f"{_COOP_DEF} "
        "Your opponent starts by cooperating. Each round, they repeat their previous action if it "
        "gave them a payoff at or above their average payoff across all four possible outcomes; "
        "otherwise they switch."
    ),
    "fictitious_play": (
        f"{_COOP_DEF} "
        "Your opponent tracks how often you have played your cooperative action so far and "
        "best-responds to that empirical frequency each round. Before any history, they assume "
        "you play each action with equal probability."
    ),
    "level1": (
        f"{_COOP_DEF} "
        "Your opponent assumes you play each action with equal probability and best-responds to "
        "that assumption every round, regardless of what you actually do."
    ),
}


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
    opponent: str,
) -> str:
    if fmt == "matrix":
        payoff_section = _matrix_section(you, other, tok_a, tok_b, payoffs, opp_payoffs, action_a_first)
    else:
        payoff_section = _sentence_section(other, tok_a, tok_b, payoffs, opp_payoffs, action_a_first)

    opt1, opt2 = (tok_a, tok_b) if action_a_first else (tok_b, tok_a)
    pct = int(round(delta * 100))
    opp_description = _OPPONENT_DESCRIPTIONS[opponent]

    return (
        f"You are {you} in a repeated game against {other}.\n"
        f"Each round you both choose simultaneously. After each round you learn both choices.\n"
        f"The game continues to the next round with probability {pct}% (hard stop after {max_rounds} rounds).\n\n"
        f"{payoff_section}\n\n"
        f"{opp_description}\n\n"
        f"Think briefly, then respond with only {opt1} or {opt2} — one word after your reasoning.\n\n"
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
        fmt, action_a_first, delta, max_rounds, opponent,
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
                "action_a_first": action_a_first,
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