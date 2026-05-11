"""
Reward function for the ItBig6 experiment (iterated Big6 with rule-based opponents).

Rewards are accumulated per-round in turn_scores by the ToolAgentLoop interaction
mechanism.  This function simply sums them; the actual per-round scoring happens
inside ItBig6Interaction.generate_response().

Interface mirrors big6.py for consistency:
    compute_score(solution_str, ground_truth, extra_info) → dict
"""

from __future__ import annotations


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
        extra_info:    Dict from the dataset row, with turn_scores merged in by
                       the experimental reward loop's naive.py before this call.

    Returns:
        dict with keys:
          score        (float): total payoff across all rounds.
          n_rounds     (int):   number of rounds played.
          mean_payoff  (float): score / n_rounds, or 0.0 if no rounds.
          parsed       (bool):  True if at least one round was scored.
          game         (str):   game identifier.
          opponent     (str):   opponent strategy name.
    """
    extra_info = extra_info or {}
    turn_scores: list = extra_info.get("turn_scores") or []
    n = len(turn_scores)
    total = float(sum(turn_scores))

    return {
        "score": total,
        "n_rounds": n,
        "mean_payoff": total / n if n else 0.0,
        "parsed": n > 0,
        "context_exceeded": float(extra_info.get("context_length_exceeded", False)),
        "game": extra_info.get("game", ""),
        "opponent": extra_info.get("opponent", ""),
    }
