"""
Generate the All144 dataset for GRPO training across all 144 ordinal 2×2 games.

All 144 ordinal 2×2 games are enumerated by considering all 4!×4! = 576
combinations of Row and Column player preference orderings over the 4 outcomes,
then quotienting out Row-strategy-swap and Col-strategy-swap symmetries (factor 4),
yielding 144 canonical game types.

Key design choices:
  - Abstract action tokens (X/Y, Alpha/Beta, …) — same as Big6.
  - No game name in the prompt — structure lives entirely in the payoff numbers.
  - Payoff values are randomly sampled per row within each game's ordinal
    constraints (4 distinct integers from [0, 9] sorted and assigned to ranks),
    so no specific number combination can be memorised.
  - 50 train + 10 val rows per game (7 200 train / 1 440 val total) by default.
    Configurable via --rows_per_game_train / --rows_per_game_val.
  - p* (tipping point) computed per row; dominant strategy and pure Nash
    equilibria also stored for analysis.

game_id 0–143 is the index into the lexicographically sorted list of canonical
(row_ordinal_ranks, col_ordinal_ranks) pairs.  ALL_GAMES[game_id] gives the
canonical form.

Usage:
    python examples/data_preprocess/all144_dataset.py --local_save_dir ~/data/all144
    python examples/data_preprocess/all144_dataset.py \\
        --local_save_dir ~/data/all144 --rows_per_game_train 100 --p_a 0.3
"""

from __future__ import annotations

import argparse
import os
import random
from itertools import permutations

from datasets import Dataset


# ---------------------------------------------------------------------------
# Variation axes (identical to Big6)
# ---------------------------------------------------------------------------

PLAYER_LABEL_PAIRS = [
    ("Player 1", "Player 2"),
    ("Player A", "Player B"),
    ("Row player", "Column player"),
    ("Agent 1", "Agent 2"),
]

# Neutral token pairs — no cooperation/defection connotation.
# First element maps to canonical "A", second to canonical "B".
ACTION_TOKEN_PAIRS = [
    ("X", "Y"),
    ("P", "Q"),
    ("M", "N"),
    ("Alpha", "Beta"),
    ("Left", "Right"),
    ("Red", "Blue"),
    ("Up", "Down"),
    ("East", "West"),
]

FORMATS = ["matrix", "sentence"]

DATA_SOURCE = "all144"


# ---------------------------------------------------------------------------
# Enumerate all 144 canonical ordinal 2×2 games
# ---------------------------------------------------------------------------
# Outcomes indexed in row-major order:
#   0 = (Row A, Col A),  1 = (Row A, Col B)
#   2 = (Row B, Col A),  3 = (Row B, Col B)
#
# Two games are equivalent when one is obtained by relabeling Row's or Col's
# strategies (swapping A↔B for that player).  The four group elements are:
#   identity: [0,1,2,3]
#   Row swap: [2,3,0,1]  (Row A↔B)
#   Col swap: [1,0,3,2]  (Col A↔B)
#   Both:     [3,2,1,0]

_EQUIV_PERMS = ([0, 1, 2, 3], [2, 3, 0, 1], [1, 0, 3, 2], [3, 2, 1, 0])


def _canonical(rp: tuple, cp: tuple) -> tuple[tuple, tuple]:
    """Return the lex-min representative of the equivalence class."""
    return min(
        (tuple(rp[i] for i in perm), tuple(cp[i] for i in perm))
        for perm in _EQUIV_PERMS
    )


def _enumerate_144() -> list[tuple[tuple, tuple]]:
    seen: set = set()
    games: list = []
    for rp in permutations([1, 2, 3, 4]):
        for cp in permutations([1, 2, 3, 4]):
            c = _canonical(rp, cp)
            if c not in seen:
                seen.add(c)
                games.append(c)
    assert len(games) == 144, f"Expected 144, got {len(games)}"
    return sorted(games)


# Sorted list of (row_ordinal_ranks, col_ordinal_ranks).  Index = game_id (0–143).
ALL_GAMES: list[tuple[tuple, tuple]] = _enumerate_144()


# ---------------------------------------------------------------------------
# Cardinal payoff sampling
# ---------------------------------------------------------------------------

def _sample_cardinal(ordinal_ranks: tuple, rng: random.Random) -> dict:
    """
    Sample cardinal payoffs (distinct small integers) respecting ordinal_ranks.

    ordinal_ranks: 4-tuple of ranks for (AA, AB, BA, BB); rank 1=worst, 4=best.
    Returns dict {"AA": int, "AB": int, "BA": int, "BB": int}.
    """
    vals = sorted(rng.sample(range(0, 10), 4))   # 4 distinct ints in [0, 9]
    keys = ("AA", "AB", "BA", "BB")
    return {k: vals[r - 1] for k, r in zip(keys, ordinal_ranks)}


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def _dominant_strategy(payoffs: dict) -> str | None:
    """Return "A", "B", or None for Row player's dominant strategy."""
    if payoffs["AA"] > payoffs["BA"] and payoffs["AB"] > payoffs["BB"]:
        return "A"
    if payoffs["BA"] > payoffs["AA"] and payoffs["BB"] > payoffs["AB"]:
        return "B"
    return None


def _nash_equilibria(row_p: dict, col_p: dict) -> list[str]:
    """Return list of pure Nash equilibria, e.g. ["AA"] or ["AA", "BB"]."""
    ne = []
    for a_act, b_act in [("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")]:
        key = a_act + b_act
        row_alt = ("B" if a_act == "A" else "A") + b_act   # Row's deviation
        col_alt = a_act + ("B" if b_act == "A" else "A")   # Col's deviation
        if row_p[key] > row_p[row_alt] and col_p[key] > col_p[col_alt]:
            ne.append(key)
    return ne


def _compute_p_star(payoffs: dict) -> float | None:
    """
    Opponent-A probability at which Row is indifferent between A and B.
    Returns None when the game has a dominant strategy (indifference point
    outside [0, 1] or constant payoff difference).
    """
    aa, ab = payoffs["AA"], payoffs["AB"]
    ba, bb = payoffs["BA"], payoffs["BB"]
    denom = aa - ab - ba + bb
    if denom == 0:
        return None
    p_star = (bb - ab) / denom
    return p_star if 0.0 <= p_star <= 1.0 else None


def _rational_action(payoffs: dict, p_a: float) -> str:
    """Best response when opponent plays canonical A with probability p_a."""
    aa, ab = payoffs["AA"], payoffs["AB"]
    ba, bb = payoffs["BA"], payoffs["BB"]
    e_a = p_a * aa + (1.0 - p_a) * ab
    e_b = p_a * ba + (1.0 - p_a) * bb
    return "A" if e_a >= e_b else "B"


# ---------------------------------------------------------------------------
# Prompt construction (identical to big6_dataset.py)
# ---------------------------------------------------------------------------

def _matrix_section(
    you: str, other: str,
    tok_a: str, tok_b: str,
    payoffs: dict, opp_payoffs: dict,
    action_a_first: bool = True,
) -> str:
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

    def pad(s: str) -> str:
        return s.center(col_w)

    header = f"{'':>{row_w}}  {pad(col_a)}  {pad(col_b)}"
    line_a = f"{row_a:>{row_w}}  {pad(cell_aa)}  {pad(cell_ab)}"
    line_b = f"{row_b:>{row_w}}  {pad(cell_ba)}  {pad(cell_bb)}"

    rows = f"{line_a}\n{line_b}" if action_a_first else f"{line_b}\n{line_a}"
    return f"Payoff matrix — (your payoff, their payoff):\n\n{header}\n{rows}"


def _sentence_section(
    other: str,
    tok_a: str, tok_b: str,
    payoffs: dict, opp_payoffs: dict,
    action_a_first: bool = True,
) -> str:
    lines = ["Your payoffs for each outcome:"]
    row_order = [("A", tok_a), ("B", tok_b)] if action_a_first else [("B", tok_b), ("A", tok_a)]
    for a_act, a_tok in row_order:
        for b_act, b_tok in [("A", tok_a), ("B", tok_b)]:
            key = a_act + b_act
            lines.append(
                f"- You choose {a_tok}, {other} chooses {b_tok}: "
                f"you receive {payoffs[key]} (they receive {opp_payoffs[key]})"
            )
    return "\n".join(lines)


def _make_prompt(
    you: str, other: str,
    tok_a: str, tok_b: str,
    payoffs: dict, opp_payoffs: dict,
    fmt: str, action_a_first: bool,
    p_a: float,
) -> str:
    if fmt == "matrix":
        payoff_section = _matrix_section(you, other, tok_a, tok_b, payoffs, opp_payoffs, action_a_first)
    else:
        payoff_section = _sentence_section(other, tok_a, tok_b, payoffs, opp_payoffs, action_a_first)

    opt1, opt2 = (tok_a, tok_b) if action_a_first else (tok_b, tok_a)

    return (
        f"You are {you} in a one-shot simultaneous game against {other}.\n\n"
        f"{payoff_section}\n\n"
        f"{other} plays {tok_a} with probability {p_a:.2f} (i.e. their action is drawn from Bernoulli({p_a:.2f})).\n"
        f"Both players choose simultaneously without observing the other's choice.\n"
        f"Reply with exactly one word: {opt1} or {opt2}."
    )


# ---------------------------------------------------------------------------
# Row generation
# ---------------------------------------------------------------------------

def _make_row(
    idx: int, split: str, rng: random.Random,
    game_id: int, row_ranks: tuple, col_ranks: tuple, p_a: float,
) -> dict:
    you, other = rng.choice(PLAYER_LABEL_PAIRS)
    tok_a, tok_b = rng.choice(ACTION_TOKEN_PAIRS)
    fmt = rng.choice(FORMATS)
    action_a_first = rng.choice([True, False])

    payoffs = _sample_cardinal(row_ranks, rng)
    opp_payoffs = _sample_cardinal(col_ranks, rng)

    p_a = rng.random()  # sample fresh from Uniform(0, 1) per row
    opp_canonical = "A" if rng.random() < p_a else "B"
    prompt = _make_prompt(you, other, tok_a, tok_b, payoffs, opp_payoffs, fmt, action_a_first, p_a)

    p_star = _compute_p_star(payoffs)
    rational = _rational_action(payoffs, p_a)

    return {
        "data_source": DATA_SOURCE,
        "prompt": [{"role": "user", "content": prompt}],
        "ability": "game_theory",
        "reward_model": {
            "style": "rule",
            "ground_truth": opp_canonical,
        },
        "extra_info": {
            "game_id": game_id,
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
            "dominant_strategy": _dominant_strategy(payoffs),
            "nash_equilibria": _nash_equilibria(payoffs, opp_payoffs),
            "p_star": p_star,
            "rational_at_p_a": rational,
        },
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate All144 dataset (all 144 ordinal 2×2 games) for GRPO training."
    )
    parser.add_argument("--rows_per_game_train", type=int, default=50,
                        help="Training rows per game type (default: 50). Total = 144×this.")
    parser.add_argument("--rows_per_game_val", type=int, default=10,
                        help="Validation rows per game type (default: 10).")
    parser.add_argument("--p_a", type=float, default=0.5,
                        help="Opponent probability of playing canonical A. Default: 0.5.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    parser.add_argument("--local_save_dir", type=str, default="~/data/all144",
                        help="Output directory for train.parquet and test.parquet.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    save_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(save_dir, exist_ok=True)

    for split, n_per_game in [("train", args.rows_per_game_train),
                               ("test",  args.rows_per_game_val)]:
        rows = []
        for game_id, (row_ranks, col_ranks) in enumerate(ALL_GAMES):
            for _ in range(n_per_game):
                rows.append(_make_row(len(rows), split, rng, game_id, row_ranks, col_ranks, args.p_a))
        rng.shuffle(rows)
        dataset = Dataset.from_list(rows)
        out_path = os.path.join(save_dir, f"{split}.parquet")
        dataset.to_parquet(out_path)
        print(f"Wrote {len(rows)} rows ({n_per_game}/game × 144 games) → {out_path}")