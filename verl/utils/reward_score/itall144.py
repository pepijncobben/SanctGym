"""
Reward function for the ItAll144 experiment (iterated all-144-ordinal-games with rule-based opponents).

Rewards are accumulated per-round in turn_scores by the ToolAgentLoop interaction
mechanism.  This function simply sums them; the actual per-round scoring happens
inside ItAll144Interaction.generate_response().

Interface mirrors itbig6.py:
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
    Score an ItAll144 episode by summing per-round payoffs stored in extra_info.

    Args:
        solution_str:  The model's final raw output (last assistant message).
        ground_truth:  Unused (rewards computed live per round).
        extra_info:    Dict from the dataset row, with turn_scores merged in by
                       the reward loop before this call.

    Returns:
        dict with keys:
          score             (float): total payoff across all rounds.
          n_rounds          (int):   number of rounds played.
          mean_payoff       (float): score / n_rounds, or 0.0 if no rounds.
          parsed            (bool):  True if at least one round was scored.
          game_id           (int):   ordinal game index 0–143.
          dominant_strategy (str|None): "A", "B", or None.
          opponent          (str):   opponent strategy name.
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
        "game_id": extra_info.get("game_id"),
        "dominant_strategy": extra_info.get("dominant_strategy"),
        "opponent": extra_info.get("opponent", ""),
    }
