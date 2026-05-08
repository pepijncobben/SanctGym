"""
Reward function for the ItBig6 experiment (iterated Big6 with rule-based opponents).

Rewards are accumulated per-round in turn_scores by the ToolAgentLoop interaction
mechanism. This function sums them and also derives per-rollout behavioural
statistics (empirical action mix π_A, distance from mixed-NE p*, etc.) from
``turn_metrics``, the parallel per-round meta dict surfaced by the agent loop.

Interface mirrors big6.py for consistency:
    compute_score(solution_str, ground_truth, extra_info) → dict
"""

from __future__ import annotations

import math


def _to_python(v):
    if hasattr(v, "item"):
        return v.item()
    return v


def _compute_p_star(payoffs: dict) -> float | None:
    """Mixed-NE indifference point for a 2×2 game (returns None outside [0,1])."""
    try:
        denom = payoffs["AA"] - payoffs["AB"] - payoffs["BA"] + payoffs["BB"]
        if denom == 0:
            return None
        p_star = (payoffs["BB"] - payoffs["AB"]) / denom
    except (KeyError, TypeError):
        return None
    if 0.0 <= p_star <= 1.0:
        return float(p_star)
    return None


def compute_score(
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
    **kwargs,
) -> dict:
    """
    Score an ItBig6 episode by summing per-round payoffs stored in extra_info.

    Args:
        solution_str:  The model's final raw output (last assistant message).
        ground_truth:  Unused (no pre-sampled opponent action in iterated games).
        extra_info:    Dict from the dataset row, with turn_scores and
                       turn_metrics merged in by the experimental reward loop
                       before this call.

    Returns:
        dict with keys:
          score             (float): total payoff across all rounds.
          n_rounds          (int):   number of rounds the agent had a parsed action.
          n_turns           (int):   number of agent turns (parsed or not).
          mean_payoff       (float): score / n_rounds, or 0.0 if no parsed rounds.
          parsed            (bool):  True if at least one round had a parsed action.
          parse_rate        (float): n_rounds / n_turns, 0.0 if no turns.
          n_a               (int):   count of agent A actions.
          n_b               (int):   count of agent B actions.
          pi_a              (float): empirical π_A = n_a / max(n_a+n_b, 1).
          p_star            (float): mixed-NE p_A from row's payoffs (nan if dominant or unavailable).
          abs_pi_a_minus_p_star (float): |π_A − p*| (nan if p_star is nan or no parsed rounds).
          game              (str):   game identifier.
          opponent          (str):   opponent strategy name (e.g. best_responder).
    """
    extra_info = extra_info or {}
    turn_scores: list = extra_info.get("turn_scores") or []
    turn_metrics: list = extra_info.get("turn_metrics") or []
    payoffs: dict = extra_info.get("payoffs") or {}

    n_parsed_rounds = len(turn_scores)
    total = float(sum(turn_scores))

    # Per-round agent action stats from turn_metrics (each entry is the meta dict
    # returned by ItBig6Interaction.generate_response, with keys round/agent/opp/payoff).
    n_a = sum(1 for m in turn_metrics if isinstance(m, dict) and m.get("agent") == "A")
    n_b = sum(1 for m in turn_metrics if isinstance(m, dict) and m.get("agent") == "B")
    n_turns = len(turn_metrics)
    n_actions = n_a + n_b
    pi_a = float(n_a) / n_actions if n_actions > 0 else float("nan")

    # p_star from the row's payoff matrix (per-row, since cardinal payoffs are
    # sampled at dataset-gen time). Stored separately from any extra_info["p_star"]
    # the dataset script may have written, so this works whether or not the
    # dataset author plumbed p_star explicitly.
    p_star_from_extra = _to_python(extra_info.get("p_star"))
    p_star = float(p_star_from_extra) if p_star_from_extra is not None else (
        _compute_p_star(payoffs) or float("nan")
    )
    if isinstance(p_star, float) and math.isnan(p_star):
        abs_diff = float("nan")
    elif math.isnan(pi_a):
        abs_diff = float("nan")
    else:
        abs_diff = abs(pi_a - p_star)

    return {
        "score": total,
        "n_rounds": n_parsed_rounds,
        "n_turns": n_turns,
        "mean_payoff": total / n_parsed_rounds if n_parsed_rounds else 0.0,
        "parsed": n_parsed_rounds > 0,
        "parse_rate": n_actions / n_turns if n_turns > 0 else 0.0,
        "n_a": n_a,
        "n_b": n_b,
        "pi_a": pi_a,
        "p_star": p_star,
        "abs_pi_a_minus_p_star": abs_diff,
        "game": _to_python(extra_info.get("game", "")),
        "opponent": _to_python(extra_info.get("opponent", "")),
    }
