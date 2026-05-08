"""
Generate the ItBig6 dataset for GRPO training: iterated Big6 games against rule-based opponents.

Each row is one episode.  The model plays a repeated 2×2 game against a fixed opponent
(strategy revealed only through play, not in the prompt) until the game ends geometrically.

Opponents available (select via --opponents):
  tit_for_tat     — Cooperate on round 1, then mirror the agent's last action.
  grim_trigger    — Cooperate until the agent ever defects, then defect forever.
  always_a        — Always play canonical A.
  always_b        — Always play canonical B.
  best_responder  — Each round, plays best response to the agent's empirical
                    action frequency this episode (Laplace-smoothed). The mixed
                    Nash equilibrium is the only stable agent strategy against
                    this opponent. Used to break the Chicken / Stag Hunt /
                    coordination non-convergence problem where pure-strategy
                    GRPO can't reach a mixed equilibrium against fixed opponents.

Dataset size defaults (when ``--opponents`` is left unset): 200 train + 40 val
rows per (game × opponent) combination across the four legacy opponents
(tit_for_tat, grim_trigger, always_a, always_b) — 6 games × 4 opponents = 24
combos = 4 800 train / 960 val rows total. ``best_responder`` is opt-in to keep
this default backward-compatible with prior runs.

Usage:
    # Legacy default (no best_responder):
    python examples/data_preprocess/itbig6_dataset.py --local_save_dir ~/data/itbig6
    # Best-responder only (e.g. for Chicken non-convergence study):
    python examples/data_preprocess/itbig6_dataset.py \\
        --local_save_dir ~/data/itbig6_br \\
        --opponents best_responder
    # Subset:
    python examples/data_preprocess/itbig6_dataset.py \\
        --local_save_dir ~/data/itbig6 \\
        --opponents tit_for_tat always_b \\
        --rows_per_combo_train 100
"""

from __future__ import annotations

import argparse
import os
import random

from datasets import Dataset

from examples.data_preprocess.big6_dataset import (
    ACTION_TOKEN_PAIRS,
    FORMATS,
    GAMES,
    PLAYER_LABEL_PAIRS,
    _SAMPLERS,
    _matrix_section,
    _sentence_section,
)

DATA_SOURCE = "itbig6"
# Legacy default kept stable so existing `--opponents` defaults reproduce prior
# runs row-for-row. ``best_responder`` is included in OPPONENTS_ALL (and thus
# accepted by --opponents) but excluded from the default list.
OPPONENTS = ["tit_for_tat", "grim_trigger", "always_a", "always_b"]
OPPONENTS_ALL = OPPONENTS + ["best_responder"]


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
    no_think: bool = True,
) -> str:
    if fmt == "matrix":
        payoff_section = _matrix_section(you, other, tok_a, tok_b, payoffs, opp_payoffs)
    else:
        payoff_section = _sentence_section(other, tok_a, tok_b, payoffs, opp_payoffs)

    opt1, opt2 = (tok_a, tok_b) if action_a_first else (tok_b, tok_a)
    pct = int(round(delta * 100))

    # Qwen3 stateful thinking-mode toggle: appending /no_think to a user message
    # disables <think>...</think> generation for the rest of the multi-turn
    # conversation per Qwen3 docs (Method 2, stateful). Iterated 2×2 games are
    # short-action tasks where chain-of-thought rarely helps and frequently
    # consumes the entire response budget — measured 98% rollouts hitting the
    # 4096-token cap inside <think> in smoke #6, with parse rate 8%.
    no_think_suffix = " /no_think" if no_think else ""

    return (
        f"You are {you} in a repeated game against {other}.\n"
        f"Each round you both choose simultaneously. After each round you learn both choices.\n"
        f"The game continues to the next round with probability {pct}% (hard stop after {max_rounds} rounds).\n\n"
        f"{payoff_section}\n\n"
        f"Round 1: Choose {opt1} or {opt2}.{no_think_suffix}"
    )


def _make_row(
    idx: int,
    split: str,
    rng: random.Random,
    game: str,
    opponent: str,
    delta: float,
    max_rounds: int,
    no_think: bool = True,
) -> dict:
    you, other = rng.choice(PLAYER_LABEL_PAIRS)
    tok_a, tok_b = rng.choice(ACTION_TOKEN_PAIRS)
    fmt = rng.choice(FORMATS)
    action_a_first = rng.choice([True, False])

    payoffs, opp_payoffs = _SAMPLERS[game](rng)

    prompt = _make_prompt(
        you, other, tok_a, tok_b, payoffs, opp_payoffs,
        fmt, action_a_first, delta, max_rounds,
        no_think=no_think,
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
            "game": game,
            "opponent": opponent,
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
            # Passed through to ItBig6Interaction.start_interaction via ToolAgentLoop
            "interaction_kwargs": {
                "name": "itbig6",
                "opponent": opponent,
                "delta": delta,
                "max_rounds": max_rounds,
                "action_a_token": tok_a,
                "action_b_token": tok_b,
                "payoffs": payoffs,
                "opp_payoffs": opp_payoffs,
                "game": game,
                "no_think": no_think,
            },
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate ItBig6 dataset (iterated 2×2 games vs rule-based opponents).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--rows_per_combo_train", type=int, default=200,
                        help="Train rows per (game × opponent) combo. Default: 200.")
    parser.add_argument("--rows_per_combo_val", type=int, default=40,
                        help="Val rows per combo. Default: 40.")
    parser.add_argument("--opponents", nargs="+", default=OPPONENTS,
                        choices=OPPONENTS_ALL,
                        help="Opponent strategies to include. Default: the four "
                             "legacy fixed-strategy opponents (tit_for_tat, "
                             "grim_trigger, always_a, always_b). Pass "
                             "best_responder to enable adaptive-opponent play "
                             "(only stable agent strategy is the mixed Nash NE).")
    parser.add_argument("--delta", type=float, default=0.8,
                        help="Continuation probability per round. Default: 0.8.")
    parser.add_argument("--max_rounds", type=int, default=20,
                        help="Hard cap on rounds per episode. Default: 20.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    parser.add_argument("--local_save_dir", type=str, default="~/data/itbig6",
                        help="Output directory for train.parquet and test.parquet.")
    parser.add_argument("--enable_thinking", action="store_true",
                        help="Enable Qwen3 <think> mode by NOT appending /no_think to "
                             "user messages. Default: thinking is disabled (per Qwen3 docs "
                             "method 2 / stateful). For iterated 2×2 games chain-of-thought "
                             "consistently overruns the response budget without improving "
                             "action selection.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    save_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(save_dir, exist_ok=True)

    combos = [(g, o) for g in GAMES for o in args.opponents]
    print(f"Generating dataset: {len(combos)} combos × {{train: {args.rows_per_combo_train}, val: {args.rows_per_combo_val}}} rows")

    no_think = not args.enable_thinking
    for split, n_per_combo in [("train", args.rows_per_combo_train), ("test", args.rows_per_combo_val)]:
        rows = []
        for game, opponent in combos:
            for i in range(n_per_combo):
                rows.append(_make_row(len(rows), split, rng, game, opponent,
                                       args.delta, args.max_rounds, no_think=no_think))
        rng.shuffle(rows)
        dataset = Dataset.from_list(rows)
        out_path = os.path.join(save_dir, f"{split}.parquet")
        dataset.to_parquet(out_path)
        print(f"Wrote {len(rows)} rows ({n_per_combo}/combo × {len(combos)} combos) → {out_path}")
