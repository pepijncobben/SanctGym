"""
Reward function for the ItPdSdpo experiment (iterated Prisoner's Dilemma, SDPO training).

Rewards are accumulated per-round in turn_scores by the interaction mechanism (see
ItPdSdpoInteraction.generate_response()). This function simply sums them; SDPO's
distillation loss (computed separately, see itpd_sdpo_feedback.py and core_algos.py) does
not depend on this reward — SDPO in this experiment uses pure distillation, not a
GRPO/PPO advantage on this score.

Interface mirrors itbig6.py for consistency:
    compute_score(solution_str, ground_truth, extra_info) → dict
"""

from __future__ import annotations

from verl.utils.reward_score.itpd_sdpo_feedback import MIN_ROUNDS_FOR_SIGNAL


def compute_score(
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
    **kwargs,
) -> dict:
    """
    Score an ItPdSdpo episode by summing per-round payoffs stored in extra_info.

    Args:
        solution_str:  The model's final raw output (last assistant message).
        ground_truth:  Unused (no pre-sampled opponent action in iterated games).
        extra_info:    Dict from the dataset row, with turn_scores merged in by
                       the experimental reward loop's naive.py before this call.

    Returns:
        dict with keys:
          score              (float): total payoff across all rounds.
          n_rounds           (int):   number of rounds played.
          mean_payoff        (float): score / n_rounds, or 0.0 if no rounds.
          parsed             (bool):  True if at least one round was scored.
          game               (str):   game identifier ("pd").
          opponent           (str):   opponent strategy name.
          sdpo_eligible      (bool):  True if n_rounds >= MIN_ROUNDS_FOR_SIGNAL, i.e. this
                                       episode has at least one round unmasked from the SDPO
                                       loss. False doesn't mean an error — short episodes are
                                       expected and simply contribute nothing to SDPO.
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
        "sdpo_eligible": n >= MIN_ROUNDS_FOR_SIGNAL,
    }
