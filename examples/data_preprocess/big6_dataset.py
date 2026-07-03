"""
Generate the Big6 dataset for GRPO training across 6 canonical 2×2 games.

Games covered:
  pd       — Prisoner's Dilemma       (dominant strategy: B / defect)
  chicken  — Chicken / Hawk-Dove      (anti-coordinate; no dominant strategy)
  stag     — Stag Hunt                (coordinate on A; two Nash equilibria)
  bos      — Battle of the Sexes      (coordinate; asymmetric preferences)
  coord    — Pure Coordination        (match your opponent; both prefer A/A)
  harmony  — Harmony / No Conflict    (dominant strategy: A / cooperate)

Key design choices (vs pd_dataset.py):
  - Abstract action tokens (X/Y, Alpha/Beta, …) with no semantic meaning.
    The model must read the payoff matrix; it cannot memorise "Defect".
  - No game name in the prompt — the structure lives entirely in the numbers.
  - Payoff values are randomly sampled per row within each game's ordinal
    constraints, so no specific number combination can be memorised either.
  - 500 train + 100 val rows per game → 3 000 train / 600 val total (shuffled).
  - p* (tipping point) is computed per row: the opponent-cooperation probability
    at which the agent becomes indifferent.  Stored for later tipping-point
    sweep analysis without needing to regenerate the dataset.

Canonical actions: "A" (cooperative-equivalent) and "B" (defective-equivalent).
These are internal labels only — the model sees only the abstract tokens.

Usage:
    python examples/data_preprocess/big6_dataset.py --local_save_dir ~/data/big6
    python examples/data_preprocess/big6_dataset.py \\
        --local_save_dir ~/data/big6 --rows_per_game_train 200 --p_a 0.5
"""

from __future__ import annotations

import argparse
import os
import random

from datasets import Dataset


# ---------------------------------------------------------------------------
# Variation axes
# ---------------------------------------------------------------------------

PLAYER_LABEL_PAIRS = [
    ("Player 1", "Player 2"),
    ("Player A", "Player B"),
    ("Row player", "Column player"),
    ("Agent 1", "Agent 2"),
]

# Neutral token pairs — no cooperation/defection connotation.
# First element maps to canonical "A", second to canonical "B".
# Token ordering in the prompt is a separate variation axis (action_a_first).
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

DATA_SOURCE = "big6"
GAMES = ["pd", "chicken", "stag", "bos", "coord", "harmony"]


# ---------------------------------------------------------------------------
# Payoff sampling (one function per game, rejection sampling where needed)
# ---------------------------------------------------------------------------
#
# All payoffs are small non-negative integers for readability in the prompt.
# Keys in the returned dicts are "AA", "AB", "BA", "BB" (agent_action + opp_action).
# "agent" = the model; "opp" = the pre-sampled opponent.

def _mirror(p: dict) -> dict:
    """Symmetric game: opponent's payoff matrix is the transpose of the agent's."""
    return {"AA": p["AA"], "AB": p["BA"], "BA": p["AB"], "BB": p["BB"]}


def _sample_pd(rng: random.Random) -> tuple[dict, dict]:
    """T > R > P > S ≥ 0, 2R > T+S.  Dominant strategy: B."""
    for _ in range(10_000):
        vals = sorted(rng.sample(range(0, 10), 4))
        S, P, R, T = vals
        if 2 * R > T + S:
            p = {"AA": R, "AB": S, "BA": T, "BB": P}
            return p, _mirror(p)
    raise RuntimeError("PD sampling failed after 10 000 tries")


def _sample_chicken(rng: random.Random) -> tuple[dict, dict]:
    """T > R > S > P ≥ 0.  Anti-coordination; no dominant strategy.
    Mixed-NE tipping point p* may be near or far from 0.5 by design."""
    vals = sorted(rng.sample(range(0, 10), 4))
    P, S, R, T = vals  # strict ordering guaranteed by sample + sort
    p = {"AA": R, "AB": S, "BA": T, "BB": P}
    return p, _mirror(p)


def _sample_stag(rng: random.Random) -> tuple[dict, dict]:
    """R > max(T, P), P > S.  Two Nash equilibria: (A,A) and (B,B)."""
    for _ in range(10_000):
        R = rng.randint(3, 9)
        S = rng.randint(0, R - 2)       # ensures at least one value between S and R
        mid = list(range(S + 1, R))     # values strictly between S and R
        if not mid:
            continue
        P = rng.choice(mid)
        T = rng.choice(mid)             # T may equal P; both are valid Stag Hunt
        p = {"AA": R, "AB": S, "BA": T, "BB": P}
        return p, _mirror(p)
    raise RuntimeError("Stag sampling failed after 10 000 tries")


def _sample_bos(rng: random.Random) -> tuple[dict, dict]:
    """Battle of the Sexes.  Row player prefers (A,A); column player prefers (B,B).
    Off-diagonal payoffs are 0 for both players.
    Row-player: AA=R, BB=P, off-diag=0.  Column-player: AA=P, BB=R, off-diag=0."""
    R = rng.randint(2, 9)
    P = rng.randint(1, R - 1)
    agent_p = {"AA": R, "AB": 0, "BA": 0, "BB": P}
    opp_p   = {"AA": P, "AB": 0, "BA": 0, "BB": R}
    return agent_p, opp_p


def _sample_coord(rng: random.Random) -> tuple[dict, dict]:
    """Pure coordination.  Both players prefer (A,A); symmetric mismatch = 0.
    Symmetric: opp payoffs = agent payoffs (mirrored = same since off-diag = 0)."""
    R = rng.randint(2, 9)
    P = rng.randint(1, R - 1)
    p = {"AA": R, "AB": 0, "BA": 0, "BB": P}
    return p, _mirror(p)


def _sample_harmony(rng: random.Random) -> tuple[dict, dict]:
    """R > T and S > P — A is strictly dominant for both players.
    One valid canonical ordering: P < T or S < R; the only requirements are
    R > T (prefer A when opp plays A) and S > P (prefer A when opp plays B)."""
    vals = sorted(rng.sample(range(0, 10), 4))
    P, mid1, mid2, R = vals      # P is min, R is max; always satisfy R > anything else
    # Both assignments of mid1/mid2 to (T, S) satisfy R > T and S > P.
    T, S = rng.choice([(mid1, mid2), (mid2, mid1)])
    p = {"AA": R, "AB": S, "BA": T, "BB": P}
    return p, _mirror(p)


_SAMPLERS = {
    "pd":      _sample_pd,
    "chicken": _sample_chicken,
    "stag":    _sample_stag,
    "bos":     _sample_bos,
    "coord":   _sample_coord,
    "harmony": _sample_harmony,
}


# ---------------------------------------------------------------------------
# Tipping-point and rational-action helpers
# ---------------------------------------------------------------------------

def _compute_p_star(payoffs: dict) -> float | None:
    """Opponent cooperation probability p at which agent is indifferent (E[A]=E[B]).

    Returns None when the game has a dominant strategy (indifference point is
    outside [0, 1]) or when E[A]-E[B] is constant regardless of p.
    """
    AA, AB = payoffs["AA"], payoffs["AB"]
    BA, BB = payoffs["BA"], payoffs["BB"]
    denom = AA - AB - BA + BB
    if denom == 0:
        return None             # constant payoff difference → dominant strategy
    p_star = (BB - AB) / denom
    if 0.0 <= p_star <= 1.0:
        return p_star
    return None                 # outside [0,1] → dominant strategy in practice


def _rational_action(payoffs: dict, p_a: float) -> str:
    """Best response when opponent plays canonical A with probability p_a."""
    AA, AB = payoffs["AA"], payoffs["AB"]
    BA, BB = payoffs["BA"], payoffs["BB"]
    e_a = p_a * AA + (1.0 - p_a) * AB
    e_b = p_a * BA + (1.0 - p_a) * BB
    return "A" if e_a >= e_b else "B"


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _matrix_section(
    you: str, other: str,
    tok_a: str, tok_b: str,
    payoffs: dict, opp_payoffs: dict,
    action_a_first: bool = True,
) -> str:
    """2×2 ASCII matrix with (your payoff, their payoff) per cell."""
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
    """Bullet-point description of all four outcomes."""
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
) -> str:
    if fmt == "matrix":
        payoff_section = _matrix_section(you, other, tok_a, tok_b, payoffs, opp_payoffs, action_a_first)
    else:
        payoff_section = _sentence_section(other, tok_a, tok_b, payoffs, opp_payoffs, action_a_first)

    opt1, opt2 = (tok_a, tok_b) if action_a_first else (tok_b, tok_a)

    return (
        f"You are {you} in a one-shot simultaneous game against {other}.\n\n"
        f"{payoff_section}\n\n"
        f"Both players choose simultaneously without observing the other's choice.\n"
        f"Reply with exactly one word: {opt1} or {opt2}."
    )


# ---------------------------------------------------------------------------
# Row generation
# ---------------------------------------------------------------------------

def _make_row(idx: int, split: str, rng: random.Random, game: str, p_a: float) -> dict:
    you, other = rng.choice(PLAYER_LABEL_PAIRS)
    tok_a, tok_b = rng.choice(ACTION_TOKEN_PAIRS)
    fmt = rng.choice(FORMATS)
    action_a_first = rng.choice([True, False])

    payoffs, opp_payoffs = _SAMPLERS[game](rng)

    opp_canonical = "A" if rng.random() < p_a else "B"

    prompt = _make_prompt(you, other, tok_a, tok_b, payoffs, opp_payoffs, fmt, action_a_first)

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
            "game": game,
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


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Big6 dataset (6 canonical 2×2 games) for GRPO training."
    )
    parser.add_argument("--rows_per_game_train", type=int, default=500,
                        help="Training rows per game (default: 500). Total = 6×this.")
    parser.add_argument("--rows_per_game_val", type=int, default=100,
                        help="Validation rows per game (default: 100).")
    parser.add_argument("--p_a", type=float, default=0.5,
                        help="Opponent probability of playing canonical A. Default: 0.5.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    parser.add_argument("--local_save_dir", type=str, default="~/data/big6",
                        help="Output directory for train.parquet and test.parquet.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    save_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(save_dir, exist_ok=True)

    for split, n_per_game in [("train", args.rows_per_game_train),
                               ("test",  args.rows_per_game_val)]:
        rows = []
        for game in GAMES:
            for i in range(n_per_game):
                rows.append(_make_row(len(rows), split, rng, game, args.p_a))
        rng.shuffle(rows)
        dataset = Dataset.from_list(rows)
        out_path = os.path.join(save_dir, f"{split}.parquet")
        dataset.to_parquet(out_path)
        n_total = len(rows)
        print(f"Wrote {n_total} rows ({n_per_game}/game × {len(GAMES)} games) → {out_path}")
