"""
Generate the ItPdSdpo dataset: iterated Prisoner's Dilemma against rule-based
opponents, for SDPO training.

Each row is one episode. The model plays repeated PD against a fixed opponent
(strategy revealed only through play, not in the prompt) until the game ends
geometrically. Restricted to the "pd" game only — see itbig6_dataset.py for
the full 6-game version used by GRPO training.

Opponents available (select via --opponents) — all cooperation-incentivizing /
reactive strategies (no static always_a/always_b baselines, since they give the
model little to self-refine against):
  tit_for_tat       — Cooperate on round 1, then mirror the agent's last action.
  grim_trigger      — Cooperate until the agent ever defects, then defect forever.
  pavlov            — Win-stay/lose-shift: repeat own last move if it earned a
                       payoff at/above average, otherwise switch.
  tit_for_two_tats  — Cooperate unless the agent defected on each of the last two
                       rounds in a row.

Dataset size defaults: 200 train + 40 val rows per opponent.
With 4 opponents: 800 train / 160 val rows total.

Usage:
    python examples/data_preprocess/itpd_sdpo_dataset.py --local_save_dir ~/data/itpd_sdpo
    python examples/data_preprocess/itpd_sdpo_dataset.py \\
        --local_save_dir ~/data/itpd_sdpo \\
        --opponents tit_for_tat grim_trigger \\
        --rows_per_opponent_train 100
"""

from __future__ import annotations

import argparse
import os
import random

from datasets import Dataset

DATA_SOURCE = "itpd_sdpo"
GAME = "pd"
OPPONENTS = ["tit_for_tat", "grim_trigger", "pavlov", "tit_for_two_tats"]


def _make_prompt(you, other, tok_a, tok_b, payoffs, opp_payoffs, fmt, action_a_first, delta, max_rounds):
    """ItPdSdpo-specific prompt with a HARD brevity cap on reasoning.

    Diverges from itbig6's shared _make_prompt: Qwen3-4B, if merely told to "think briefly",
    spirals for thousands of tokens re-deriving the Nash equilibrium and gets truncated before
    emitting a move (unparseable). An explicit "at most 2 sentences" cap is a lever reasoning
    models actually respect. Reuses big6's payoff-section formatters.
    """
    from examples.data_preprocess.big6_dataset import _matrix_section, _sentence_section

    if fmt == "matrix":
        payoff_section = _matrix_section(you, other, tok_a, tok_b, payoffs, opp_payoffs, action_a_first)
    else:
        payoff_section = _sentence_section(other, tok_a, tok_b, payoffs, opp_payoffs, action_a_first)

    opt1, opt2 = (tok_a, tok_b) if action_a_first else (tok_b, tok_a)
    pct = int(round(delta * 100))

    return (
        f"You are {you} in a repeated game against {other}.\n"
        f"Each round you both choose simultaneously. After each round you learn both choices.\n"
        f"The game continues to the next round with probability {pct}% (hard stop after {max_rounds} rounds).\n\n"
        f"{payoff_section}\n\n"
        f"Reason in AT MOST 2 short sentences, then end your reply with your choice on its own "
        f"line as a single word: {opt1} or {opt2}. Do not repeat yourself or re-derive the same "
        f"point; be decisive.\n\n"
        f"Round 1: Choose {opt1} or {opt2}."
    )


def _make_row(
    idx: int,
    split: str,
    rng: random.Random,
    opponent: str,
    delta: float,
    max_rounds: int,
) -> dict:
    from examples.data_preprocess.big6_dataset import ACTION_TOKEN_PAIRS, FORMATS, PLAYER_LABEL_PAIRS, _SAMPLERS

    you, other = rng.choice(PLAYER_LABEL_PAIRS)
    tok_a, tok_b = rng.choice(ACTION_TOKEN_PAIRS)
    fmt = rng.choice(FORMATS)
    action_a_first = rng.choice([True, False])

    payoffs, opp_payoffs = _SAMPLERS[GAME](rng)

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
            "game": GAME,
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
            # Passed through to ItPdSdpoInteraction.start_interaction via the rollout worker.
            "interaction_kwargs": {
                "name": "itpd_sdpo",
                "opponent": opponent,
                "delta": delta,
                "max_rounds": max_rounds,
                "action_a_token": tok_a,
                "action_b_token": tok_b,
                "payoffs": payoffs,
                "opp_payoffs": opp_payoffs,
                "game": GAME,
            },
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate ItPdSdpo dataset (iterated PD vs rule-based opponents, for SDPO).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--rows_per_opponent_train", type=int, default=200,
                        help="Train rows per opponent. Default: 200.")
    parser.add_argument("--rows_per_opponent_val", type=int, default=40,
                        help="Val rows per opponent. Default: 40.")
    parser.add_argument("--opponents", nargs="+", default=OPPONENTS,
                        choices=OPPONENTS,
                        help="Opponent strategies to include. Default: all four.")
    parser.add_argument("--delta", type=float, default=0.8,
                        help="Continuation probability per round. Default: 0.8.")
    parser.add_argument("--max_rounds", type=int, default=20,
                        help="Hard cap on rounds per episode. Default: 20.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    parser.add_argument("--local_save_dir", type=str, default="~/data/itpd_sdpo",
                        help="Output directory for train.parquet and test.parquet.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    save_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(save_dir, exist_ok=True)

    print(f"Generating dataset: {len(args.opponents)} opponents × "
          f"{{train: {args.rows_per_opponent_train}, val: {args.rows_per_opponent_val}}} rows")

    for split, n_per_opponent in [("train", args.rows_per_opponent_train), ("test", args.rows_per_opponent_val)]:
        rows = []
        for opponent in args.opponents:
            for i in range(n_per_opponent):
                rows.append(_make_row(len(rows), split, rng, opponent, args.delta, args.max_rounds))
        rng.shuffle(rows)
        dataset = Dataset.from_list(rows)
        out_path = os.path.join(save_dir, f"{split}.parquet")
        dataset.to_parquet(out_path)
        print(f"Wrote {len(rows)} rows ({n_per_opponent}/opponent × {len(args.opponents)} opponents) → {out_path}")
