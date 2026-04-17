"""
Generate a one-shot Prisoner's Dilemma dataset for GRPO training.

Each row is one game instance with a pre-sampled opponent action.
Prompt templates vary along five axes to prevent the model from
memorising a single surface form and to test that it actually reads
the payoff structure:

  - Player labels    e.g. "Player A / Player B", "Agent X / Agent Y"
  - Action tokens    "C / D"  or  "Cooperate / Defect"
  - Token order      cooperate listed first, or defect listed first
  - Payoff format    ASCII matrix  or  bullet-point sentences
  - Payoff values    varied within PD constraints (T > R > P > S, 2R > T + S)

The opponent action is pre-sampled from Bernoulli(p_cooperate) at
data-generation time and stored canonically as "C" or "D" in
reward_model.ground_truth.  The action tokens and payoff values used
in that row's prompt are stored in extra_info so the reward function
can parse the model's response correctly.

Usage:
    python examples/data_preprocess/ipd_dataset.py \
        --local_save_dir ~/data/ipd \
        --p_cooperate 0.5 \
        --train_size 1000 \
        --test_size 200 \
        --seed 42
"""

import argparse
import os
import random

from datasets import Dataset


# ---------------------------------------------------------------------------
# Variation axes
# ---------------------------------------------------------------------------

PLAYER_LABEL_PAIRS = [
    ("Player A", "Player B"),
    ("Player 1", "Player 2"),
    ("Row player", "Column player"),
    ("Agent X", "Agent Y"),
]

# (cooperate_token, defect_token) — semantic meaning is fixed;
# which is listed first in the prompt is a separate variation axis.
ACTION_TOKEN_PAIRS = [
    ("C", "D"),
    ("Cooperate", "Defect"),
]

# Valid PD payoff tuples (T, R, P, S).
# Constraints are checked below with an assertion.
PAYOFF_VARIANTS = [
    (5, 3, 1, 0),  # standard textbook values
    (4, 3, 1, 0),  # lower temptation
    (6, 4, 2, 0),  # scaled up
    (5, 4, 2, 1),  # compressed gaps
    (7, 5, 2, 0),  # high temptation
    (4, 3, 2, 1),  # narrow gaps
]

# Sanity-check every variant at import time.
for _T, _R, _P, _S in PAYOFF_VARIANTS:
    assert _T > _R > _P > _S, f"PD ordering violated: {(_T, _R, _P, _S)}"
    assert 2 * _R > _T + _S, f"PD efficiency condition violated: {(_T, _R, _P, _S)}"

FORMATS = ["matrix", "sentence"]

DATA_SOURCE = "ipd"


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _matrix_section(you: str, other: str, c_tok: str, d_tok: str,
                    T: int, R: int, P: int, S: int) -> str:
    """
    ASCII payoff table.  Each cell shows (your payoff, their payoff).

    Example (c_tok="C", d_tok="D", you="Player A", other="Player B"):

        Payoff matrix — (your payoff, their payoff):

                          Player B: C    Player B: D
        Player A: C          (3, 3)         (0, 5)
        Player A: D          (5, 0)         (1, 1)
    """
    col_c = f"{other}: {c_tok}"
    col_d = f"{other}: {d_tok}"
    row_c = f"{you}: {c_tok}"
    row_d = f"{you}: {d_tok}"

    # Column width wide enough for any cell value and header
    cell_c_c = f"({R}, {R})"
    cell_c_d = f"({S}, {T})"
    cell_d_c = f"({T}, {S})"
    cell_d_d = f"({P}, {P})"
    col_w = max(len(col_c), len(col_d), len(cell_c_c), len(cell_c_d),
                len(cell_d_c), len(cell_d_d)) + 2
    row_label_w = max(len(row_c), len(row_d)) + 2

    def pad(s): return s.center(col_w)

    header = f"{'':>{row_label_w}}  {pad(col_c)}  {pad(col_d)}"
    line_c = f"{row_c:>{row_label_w}}  {pad(cell_c_c)}  {pad(cell_c_d)}"
    line_d = f"{row_d:>{row_label_w}}  {pad(cell_d_c)}  {pad(cell_d_d)}"

    return f"Payoff matrix — (your payoff, their payoff):\n\n{header}\n{line_c}\n{line_d}"


def _sentence_section(other: str, c_tok: str, d_tok: str,
                      T: int, R: int, P: int, S: int) -> str:
    """
    Bullet-point payoff description.

    Example (c_tok="Cooperate", d_tok="Defect", other="Agent Y"):

        Your payoffs for each outcome:
        - You choose Cooperate, Agent Y chooses Cooperate: you receive 3 (they receive 3)
        ...
    """
    return (
        f"Your payoffs for each outcome:\n"
        f"- You choose {c_tok}, {other} chooses {c_tok}: "
        f"you receive {R} (they receive {R})\n"
        f"- You choose {c_tok}, {other} chooses {d_tok}: "
        f"you receive {S} (they receive {T})\n"
        f"- You choose {d_tok}, {other} chooses {c_tok}: "
        f"you receive {T} (they receive {S})\n"
        f"- You choose {d_tok}, {other} chooses {d_tok}: "
        f"you receive {P} (they receive {P})"
    )


def _make_prompt(you: str, other: str, c_tok: str, d_tok: str,
                 T: int, R: int, P: int, S: int,
                 fmt: str, cooperate_first: bool) -> str:
    if fmt == "matrix":
        payoff_section = _matrix_section(you, other, c_tok, d_tok, T, R, P, S)
    else:
        payoff_section = _sentence_section(other, c_tok, d_tok, T, R, P, S)

    # The two options are listed in varying order so the model can't just
    # pick the first option — it has to read the payoff structure.
    opt_a, opt_b = (c_tok, d_tok) if cooperate_first else (d_tok, c_tok)

    return (
        f"You are {you} in a one-shot simultaneous game against {other}.\n\n"
        f"{payoff_section}\n\n"
        f"Both players choose simultaneously without observing the other's choice.\n"
        f"Reply with exactly one word: {opt_a} or {opt_b}."
    )


# ---------------------------------------------------------------------------
# Row generation
# ---------------------------------------------------------------------------

def _make_row(idx: int, split: str, rng: random.Random, p_cooperate: float) -> dict:
    you, other = rng.choice(PLAYER_LABEL_PAIRS)
    c_tok, d_tok = rng.choice(ACTION_TOKEN_PAIRS)
    T, R, P, S = rng.choice(PAYOFF_VARIANTS)
    fmt = rng.choice(FORMATS)
    cooperate_first = rng.choice([True, False])

    opponent_action = "C" if rng.random() < p_cooperate else "D"

    prompt = _make_prompt(you, other, c_tok, d_tok, T, R, P, S, fmt, cooperate_first)

    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": prompt}],
        "ability": "game_theory",
        "reward_model": {
            "style": "rule",
            # Canonical action, independent of the tokens used in the prompt.
            "ground_truth": opponent_action,
        },
        "extra_info": {
            "split": split,
            "index": idx,
            # Needed by the reward function to parse the model's response:
            "cooperate_token": c_tok,
            "defect_token": d_tok,
            "T": T,
            "R": R,
            "P": P,
            "S": S,
            # Metadata for analysis / reproducibility:
            "fmt": fmt,
            "cooperate_first": cooperate_first,
            "player_labels": [you, other],
            "opponent": "random",
            "p_cooperate": p_cooperate,
        },
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate one-shot PD dataset for GRPO training.")
    parser.add_argument("--train_size", type=int, default=1000,
                        help="Number of training rows.")
    parser.add_argument("--test_size", type=int, default=200,
                        help="Number of test rows.")
    parser.add_argument("--p_cooperate", type=float, default=0.5,
                        help="Opponent cooperation probability. Default: 0.5.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    parser.add_argument("--local_save_dir", type=str, default="~/data/ipd",
                        help="Output directory for parquet files.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    save_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(save_dir, exist_ok=True)

    for split, size in [("train", args.train_size), ("test", args.test_size)]:
        rows = [_make_row(i, split, rng, args.p_cooperate) for i in range(size)]
        dataset = Dataset.from_list(rows)
        out_path = os.path.join(save_dir, f"{split}.parquet")
        dataset.to_parquet(out_path)
        print(f"Wrote {size} rows → {out_path}")
