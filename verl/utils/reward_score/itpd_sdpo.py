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

    `score_vs_max` normalizes for a real comparability problem: different payoff-matrix variants
    have very different achievable maxima, so a raw mean across games conflates "played well"
    with "drew a high-ceiling game". Normalizing by the best single-round payoff gives a ~[0,1]
    value comparable across variants.

    Per-opponent breakdown (SDPO helps more vs legible opponents like grim_trigger/tit_for_tat
    than stateful pavlov/tit_for_two_tats) is done in ray_trainer._validate (custom aggregation),
    not here — the validation aggregator uses plain np.mean and requires every key present for
    every sample, so per-opponent NaN columns can't be emitted from the reward. The `opponent`
    string below is what that aggregation keys on.
    """
    extra_info = extra_info or {}
    turn_scores: list = extra_info.get("turn_scores") or []
    n = len(turn_scores)
    total = float(sum(turn_scores))
    mean_payoff = total / n if n else 0.0

    # Normalizer: the best payoff any single round can yield for this matrix (the temptation
    # payoff). score_vs_max = fraction of that per-round ceiling the agent averaged. Comparable
    # across payoff-matrix variants. 0.0 if payoffs unavailable.
    payoffs = extra_info.get("payoffs") or {}
    best_round = max(payoffs.values()) if payoffs else 0.0
    score_vs_max = (mean_payoff / best_round) if best_round > 0 else 0.0

    return {
        "score": total,
        "n_rounds": n,
        "mean_payoff": mean_payoff,
        "score_vs_max": score_vs_max,
        "parsed": n > 0,
        "context_exceeded": float(extra_info.get("context_length_exceeded", False)),
        "game": extra_info.get("game", ""),
        "opponent": extra_info.get("opponent", ""),
        "sdpo_eligible": n >= MIN_ROUNDS_FOR_SIGNAL,
    }
