"""
Generate the Fakeit144 dataset: one-shot training rows with genuine iterated-game history.

Each row is a single inference call.  The prompt presents the payoff matrix + the
history of N prior rounds played by a fixed agent-side policy against a fixed
opponent-side policy, and asks the model to pick the next-round action.  There is
no ToolAgentLoop and no multi-turn rollout — each round of a simulated episode
becomes its own training row.

Per (game_id, agent_policy, opp_policy) combo we simulate one geometric-stopping
episode (continue with prob δ per round, hard cap at max_rounds).  An episode of
length T produces T rows: row k contains the genuine history of rounds 1..k-1 and
ground truth = opponent's action at round k (deterministic given strategy + history).

Cooperation / defection across all 144 ordinal 2×2 games:

We use the Pareto-optimal cell of each game (Colomban's `_pareto_cooperative_actions`
in `verl/utils/reward_score/all144.py`).  Tiebreak: highest joint payoff sum → lowest
payoff spread → uniform random.  The function returns (agent_c, opp_c) — both players'
actions at the chosen cell — so cooperation is well-defined whether the cooperative
cell is diagonal (AA / BB) or asymmetric (AB / BA), and both players' strategies stay
consistent at episode start.

Strategy pool (all act in cooperate/defect labels, not raw A/B):
  always_coop      Always plays my_c (the cooperative action for me this game).
  always_defect    Always plays my_d (the opposite).
  tit_for_tat      Round 1: my_c. Round k>1: my_c if partner played other_c last,
                   else my_d.
  anti_tft         Round 1: my_d. Round k>1: my_d if partner played other_c last,
                   else my_c. (Mirror of TFT.)
  grim_trigger     my_c until partner ever plays other_d; then my_d forever.
  pavlov (WSLS)    Round 1: my_c. Round k>1: stay if last round's own payoff was
                   ≥ midpoint of my payoff range, else switch.
  fictitious_play  Track partner's empirical P(A); best-respond every round with
                   own payoff matrix.  Round 1: uniform 50/50 prior.
  level1           Best-respond to a fixed uniform 50/50 prior every round, ignoring
                   history.  (Static fictitious-play with no update.)

Strategies receive both their own (c, d) labels and the partner's (c, d) labels
plus their own payoff matrix in their own POV (row→my, col→other).  This avoids
the A/B label-perspective bug that arises when payoff-aware strategies look at
my_payoffs["AB"] from the opponent's seat.

Usage:
    python examples/data_preprocess/fakeit144_dataset.py --local_save_dir ~/data/fakeit144
    python examples/data_preprocess/fakeit144_dataset.py \\
        --local_save_dir ~/data/fakeit144 \\
        --agent_policies tit_for_tat fictitious_play \\
        --rows_per_combo_train 2
"""

from __future__ import annotations

import argparse
import os
import random
from typing import Callable

from datasets import Dataset

from examples.data_preprocess.all144_dataset import (
    ACTION_TOKEN_PAIRS,
    ALL_GAMES,
    FORMATS,
    PLAYER_LABEL_PAIRS,
    _compute_p_star,
    _dominant_strategy,
    _matrix_section,
    _nash_equilibria,
    _sample_cardinal,
    _sentence_section,
)
from verl.utils.reward_score.all144 import _pareto_cooperative_actions


DATA_SOURCE = "fakeit144"


# ---------------------------------------------------------------------------
# Strategy signature
# ---------------------------------------------------------------------------
# StrategyFn(history, my_c, my_d, other_c, other_d, my_payoffs) → "A" or "B"
#   history       : list[(my_action, other_action)] in my POV, ordered by round.
#   my_c          : canonical action ("A" or "B") that lands me at the Pareto-coop cell.
#   my_d          : the opposite of my_c.
#   other_c       : partner's canonical action at the same cell.
#   other_d       : the opposite of other_c.
#   my_payoffs    : my payoff matrix in my POV — keys are "my_act + other_act".
StrategyFn = Callable[[list, str, str, str, str, dict], str]


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

def _strat_always_coop(history, my_c, my_d, other_c, other_d, my_payoffs):
    return my_c


def _strat_always_defect(history, my_c, my_d, other_c, other_d, my_payoffs):
    return my_d


def _strat_tit_for_tat(history, my_c, my_d, other_c, other_d, my_payoffs):
    if not history:
        return my_c
    last_other = history[-1][1]
    return my_c if last_other == other_c else my_d


def _strat_anti_tft(history, my_c, my_d, other_c, other_d, my_payoffs):
    if not history:
        return my_d
    last_other = history[-1][1]
    return my_d if last_other == other_c else my_c


def _strat_grim_trigger(history, my_c, my_d, other_c, other_d, my_payoffs):
    if any(t[1] == other_d for t in history):
        return my_d
    return my_c


def _strat_pavlov(history, my_c, my_d, other_c, other_d, my_payoffs):
    if not history:
        return my_c
    last_my, last_other = history[-1]
    last_payoff = my_payoffs[last_my + last_other]
    sorted_vals = sorted(my_payoffs.values())
    midpoint = (sorted_vals[1] + sorted_vals[2]) / 2.0
    if last_payoff >= midpoint:
        return last_my
    return "B" if last_my == "A" else "A"


def _strat_fictitious_play(history, my_c, my_d, other_c, other_d, my_payoffs):
    """Best-respond to partner's empirical action frequency (own payoff matrix)."""
    n = len(history)
    if n == 0:
        p_a = 0.5
    else:
        p_a = sum(1 for _, oth in history if oth == "A") / n
    e_a = p_a * my_payoffs["AA"] + (1.0 - p_a) * my_payoffs["AB"]
    e_b = p_a * my_payoffs["BA"] + (1.0 - p_a) * my_payoffs["BB"]
    return "A" if e_a >= e_b else "B"


def _strat_level1(history, my_c, my_d, other_c, other_d, my_payoffs):
    """Best-respond to a fixed uniform 50/50 prior; ignores history."""
    e_a = 0.5 * my_payoffs["AA"] + 0.5 * my_payoffs["AB"]
    e_b = 0.5 * my_payoffs["BA"] + 0.5 * my_payoffs["BB"]
    return "A" if e_a >= e_b else "B"


STRATEGIES: dict[str, StrategyFn] = {
    "always_coop": _strat_always_coop,
    "always_defect": _strat_always_defect,
    "tit_for_tat": _strat_tit_for_tat,
    "anti_tft": _strat_anti_tft,
    "grim_trigger": _strat_grim_trigger,
    "pavlov": _strat_pavlov,
    "fictitious_play": _strat_fictitious_play,
    "level1": _strat_level1,
}
STRATEGY_NAMES = list(STRATEGIES.keys())

# Pepijn's pool (5) + level1 as a clean static baseline = 6.
# Remaining strategies (grim_trigger, pavlov) are held-out by default for
# generalisation tests — pass them on the CLI when you want them in training.
TRAINING_POOL = [
    "always_coop", "always_defect", "tit_for_tat", "anti_tft",
    "fictitious_play", "level1",
]


# ---------------------------------------------------------------------------
# Payoff perspective relabelling
# ---------------------------------------------------------------------------

def _to_player_view(matrix_in_agent_framing: dict, *, am_opponent: bool) -> dict:
    """Convert an agent-framed payoff matrix (keys = 'row_act + col_act') into a
    player-POV matrix (keys = 'my_act + other_act').

    Agent: no change.  Opponent: swap AB ↔ BA (since opp's 'my' is the column).
    """
    if not am_opponent:
        return matrix_in_agent_framing
    return {
        "AA": matrix_in_agent_framing["AA"],
        "AB": matrix_in_agent_framing["BA"],
        "BA": matrix_in_agent_framing["AB"],
        "BB": matrix_in_agent_framing["BB"],
    }


# ---------------------------------------------------------------------------
# Episode simulation
# ---------------------------------------------------------------------------

def _simulate_episode(
    agent_policy: str,
    opp_policy: str,
    payoffs: dict,
    opp_payoffs: dict,
    delta: float,
    max_rounds: int,
    rng: random.Random,
) -> tuple[list[tuple[str, str]], str, str]:
    """Simulate one episode.  Returns (history_from_agent_view, agent_c, opp_c).

    history is [(agent_act, opp_act), ...] using agent's framing (row first).
    """
    agent_c, opp_c = _pareto_cooperative_actions(payoffs, opp_payoffs, rng)
    agent_d = "B" if agent_c == "A" else "A"
    opp_d = "B" if opp_c == "A" else "A"

    agent_my_payoffs = _to_player_view(payoffs, am_opponent=False)
    opp_my_payoffs = _to_player_view(opp_payoffs, am_opponent=True)

    agent_fn = STRATEGIES[agent_policy]
    opp_fn = STRATEGIES[opp_policy]

    agent_history: list[tuple[str, str]] = []
    opp_history: list[tuple[str, str]] = []

    for round_num in range(1, max_rounds + 1):
        agent_act = agent_fn(agent_history, agent_c, agent_d, opp_c, opp_d, agent_my_payoffs)
        opp_act = opp_fn(opp_history, opp_c, opp_d, agent_c, agent_d, opp_my_payoffs)
        agent_history.append((agent_act, opp_act))
        opp_history.append((opp_act, agent_act))

        if round_num >= max_rounds:
            break
        if rng.random() >= delta:
            break

    return agent_history, agent_c, opp_c


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _history_section(
    history: list[tuple[str, str]],
    tok_a: str,
    tok_b: str,
    payoffs: dict,
) -> str:
    if not history:
        return "This is round 1.  No prior rounds have been played."
    lines = ["Previous rounds played in this game:"]
    for i, (my_act, opp_act) in enumerate(history, start=1):
        my_tok = tok_a if my_act == "A" else tok_b
        opp_tok = tok_a if opp_act == "A" else tok_b
        payoff = payoffs[my_act + opp_act]
        lines.append(
            f"  Round {i}: you played {my_tok}, opponent played {opp_tok}, "
            f"your payoff was {payoff}."
        )
    return "\n".join(lines)


def _make_prompt(
    you: str,
    other: str,
    tok_a: str,
    tok_b: str,
    payoffs: dict,
    opp_payoffs: dict,
    fmt: str,
    action_a_first: bool,
    history: list[tuple[str, str]],
    round_num: int,
    delta: float,
    max_rounds: int,
    no_think: bool,
) -> str:
    if fmt == "matrix":
        payoff_section = _matrix_section(you, other, tok_a, tok_b, payoffs, opp_payoffs)
    else:
        payoff_section = _sentence_section(other, tok_a, tok_b, payoffs, opp_payoffs)

    opt1, opt2 = (tok_a, tok_b) if action_a_first else (tok_b, tok_a)
    pct = int(round(delta * 100))

    body = (
        f"You are {you} in a repeated game against {other}.\n"
        f"Each round you both choose simultaneously, then learn both choices.\n"
        f"The game continued each round with probability {pct}% "
        f"(hard stop after {max_rounds} rounds).\n\n"
        f"{payoff_section}\n\n"
        f"{_history_section(history, tok_a, tok_b, payoffs)}\n\n"
        f"Round {round_num}: Choose {opt1} or {opt2}."
    )
    if no_think:
        body += "\n\n/no_think"
    return body


# ---------------------------------------------------------------------------
# Row emission
# ---------------------------------------------------------------------------

def _emit_rows_from_episode(
    rng: random.Random,
    split: str,
    game_id: int,
    row_ranks: tuple,
    col_ranks: tuple,
    agent_policy: str,
    opp_policy: str,
    delta: float,
    max_rounds: int,
    no_think: bool = True,
) -> list[dict]:
    you, other = rng.choice(PLAYER_LABEL_PAIRS)
    tok_a, tok_b = rng.choice(ACTION_TOKEN_PAIRS)
    fmt = rng.choice(FORMATS)
    action_a_first = rng.choice([True, False])

    payoffs = _sample_cardinal(row_ranks, rng)
    opp_payoffs = _sample_cardinal(col_ranks, rng)

    episode, agent_c, opp_c = _simulate_episode(
        agent_policy, opp_policy, payoffs, opp_payoffs, delta, max_rounds, rng,
    )
    T = len(episode)
    dom = _dominant_strategy(payoffs)
    p_star = _compute_p_star(payoffs)
    ne = _nash_equilibria(payoffs, opp_payoffs)

    rows: list[dict] = []
    for k in range(1, T + 1):
        history_prefix = episode[: k - 1]
        opp_act_k = episode[k - 1][1]
        prompt = _make_prompt(
            you, other, tok_a, tok_b,
            payoffs, opp_payoffs, fmt, action_a_first,
            history_prefix, k, delta, max_rounds, no_think,
        )
        rows.append({
            "data_source": DATA_SOURCE,
            "prompt": [{"role": "user", "content": prompt}],
            "ability": "game_theory",
            "reward_model": {
                "style": "rule",
                "ground_truth": opp_act_k,
            },
            "extra_info": {
                "game_id": game_id,
                "agent_policy": agent_policy,
                "opp_policy": opp_policy,
                "agent_c": agent_c,
                "opp_c": opp_c,
                "split": split,
                "round_num": k,
                "episode_length": T,
                "history_len": k - 1,
                "action_a_token": tok_a,
                "action_b_token": tok_b,
                "action_a_first": action_a_first,
                "fmt": fmt,
                "player_labels": [you, other],
                "payoffs": payoffs,
                "opp_payoffs": opp_payoffs,
                "dominant_strategy": dom,
                "nash_equilibria": ne,
                "p_star": p_star,
                "delta": delta,
                "max_rounds": max_rounds,
                "no_think": no_think,
            },
        })
    return rows


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Fakeit144 dataset (one-shot rows from simulated iterated episodes).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--rows_per_combo_train", type=int, default=1,
                        help="Episodes per (game × agent × opp) combo for train. "
                             "Each episode emits T rows where T ~ geometric(δ). Default: 1.")
    parser.add_argument("--rows_per_combo_val", type=int, default=1,
                        help="Episodes per combo for val. Default: 1.")
    parser.add_argument("--agent_policies", nargs="+", default=TRAINING_POOL,
                        choices=STRATEGY_NAMES,
                        help="Strategies generating the agent-side history. "
                             "Default: training pool (Pepijn's 5 + level1 = 6).")
    parser.add_argument("--opp_policies", nargs="+", default=TRAINING_POOL,
                        choices=STRATEGY_NAMES,
                        help="Opponent strategies the model is implicitly facing. "
                             "Default: training pool (Pepijn's 5 + level1 = 6).")
    parser.add_argument("--delta", type=float, default=0.8,
                        help="Continuation probability per round. Default: 0.8.")
    parser.add_argument("--max_rounds", type=int, default=20,
                        help="Hard cap on episode length. Default: 20.")
    parser.add_argument("--no_think", action=argparse.BooleanOptionalAction, default=True,
                        help="Append '/no_think' to every prompt so Qwen3 suppresses the "
                             "<think>...</think> block. Default: True.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local_save_dir", type=str, default="~/data/fakeit144")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    save_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(save_dir, exist_ok=True)

    combos = [
        (gid, rr, cr, agent_pol, opp_pol)
        for gid, (rr, cr) in enumerate(ALL_GAMES)
        for agent_pol in args.agent_policies
        for opp_pol in args.opp_policies
    ]
    print(
        f"Combos: {len(combos)} = 144 games × "
        f"{len(args.agent_policies)} agent × {len(args.opp_policies)} opp"
    )
    print(f"Agent policies: {args.agent_policies}")
    print(f"Opp policies:   {args.opp_policies}")

    for split, n_per_combo in [
        ("train", args.rows_per_combo_train),
        ("test", args.rows_per_combo_val),
    ]:
        rows: list[dict] = []
        for game_id, row_ranks, col_ranks, agent_pol, opp_pol in combos:
            for _ in range(n_per_combo):
                rows.extend(_emit_rows_from_episode(
                    rng, split, game_id, row_ranks, col_ranks,
                    agent_pol, opp_pol, args.delta, args.max_rounds, args.no_think,
                ))
        rng.shuffle(rows)
        dataset = Dataset.from_list(rows)
        out_path = os.path.join(save_dir, f"{split}.parquet")
        dataset.to_parquet(out_path)
        print(
            f"Wrote {len(rows)} rows "
            f"({n_per_combo} ep/combo × {len(combos)} combos, "
            f"mean T ≈ {len(rows) / (n_per_combo * len(combos)):.2f}) → {out_path}"
        )
