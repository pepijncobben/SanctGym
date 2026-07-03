"""
Feedback-log formatting and loss-masking for the ItPdSdpo (SDPO on iterated PD) experiment.

SDPO's teacher context is built by inserting a post-game diagnostic log `f` — assembled
from a finished episode's transcript — before a teacher-forced scoring pass over that same
episode's tokens. `f` must be purely descriptive (round-by-round moves and payoffs, then the
total): no prescription, no statement of the optimal play. See format_feedback_log().

The SDPO loss is only computed on tokens from rounds where the opponent's behavior could
plausibly have already been inferred by an online policy — otherwise `f` (which reveals the
full transcript, including later rounds) would teach the model to imitate a decision that
only looks good in hindsight. See sdpo_round_mask().
"""

from __future__ import annotations

# Static cutoff: rounds 1-2 are always masked out of the SDPO loss, regardless of opponent
# or when the agent actually probes. A precise per-episode disambiguation (simulating all
# candidate opponents against the actual move history) was considered and rejected as
# unnecessary complexity — verified by brute-force simulation that no simple universal rule
# (e.g. "N rounds after first defection") exactly matches true 4-way disambiguation between
# tit_for_tat/grim_trigger/pavlov/tit_for_two_tats, so a fixed cutoff is used instead.
MASKED_OPENING_ROUNDS = 2

# Episodes with fewer than this many rounds contribute nothing to the SDPO loss (every round
# falls within MASKED_OPENING_ROUNDS) — not an error case, just naturally all-masked.
MIN_ROUNDS_FOR_SIGNAL = MASKED_OPENING_ROUNDS + 1


def format_feedback_log(
    history: list[tuple[str | None, str]],
    payoff_history: list[float],
    action_a_token: str = "A",
    action_b_token: str = "B",
    c_token: str = "C",
    d_token: str = "D",
) -> str:
    """Render a finished episode's transcript into the SDPO feedback block `f`.

    Purely diagnostic: round-by-round (your move / opponent move / payoff), then the total.
    No prescription — never states what the optimal play would have been.

    Args:
        history: per-round (agent_canonical, opp_canonical) tuples, canonical "A"/"B"
            (or agent_canonical=None for an unparsed/missing round). This is
            ItPdSdpoInteraction's state["history"] at episode end.
        payoff_history: per-round realized payoff for the agent, same length/order as
            history. This is state["payoff_history"].
        action_a_token, action_b_token: unused here (kept for call-site symmetry with
            other formatters) — the log always renders semantic C/D labels, not the
            episode's abstract prompt tokens, since PD's canonical A=cooperate/B=defect
            mapping is fixed regardless of what tokens a given prompt used.
        c_token, d_token: labels for canonical A (cooperate) / B (defect) in the log.

    Returns:
        The feedback block, e.g.:
            Post-game log of your last attempt:
             R1: you C / opp C  (+3)
             R2: you D / opp C  (+5)
            Total: 8.
            Now replay the 2 rounds to maximize your total:
    """
    if len(history) != len(payoff_history):
        raise ValueError(
            f"history ({len(history)} rounds) and payoff_history ({len(payoff_history)} rounds) "
            "must be the same length"
        )

    n = len(history)
    lines = ["Post-game log of your last attempt:"]
    for i, ((agent, opp), payoff) in enumerate(zip(history, payoff_history), start=1):
        agent_label = {"A": c_token, "B": d_token}.get(agent, "?")
        opp_label = {"A": c_token, "B": d_token}.get(opp, "?")
        sign = "+" if payoff > 0 else (" " if payoff == 0 else "")
        lines.append(f" R{i}: you {agent_label} / opp {opp_label}  ({sign}{payoff:g})")

    total = sum(payoff_history)
    lines.append(f"Total: {total:g}.")
    lines.append(f"Now replay the {n} rounds to maximize your total:")
    return "\n".join(lines)


def sdpo_round_mask(n_rounds: int) -> list[bool]:
    """Return a per-round boolean mask: True = included in the SDPO loss.

    Rounds 1..MASKED_OPENING_ROUNDS are always excluded (opponent not yet behaviorally
    identifiable — see module docstring). Episodes shorter than MIN_ROUNDS_FOR_SIGNAL are
    fully masked (all False), which is expected, not an error: they simply contribute zero
    to the SDPO loss for this sample (GRPO's reward signal, if used elsewhere, is unaffected).
    """
    return [i >= MASKED_OPENING_ROUNDS for i in range(n_rounds)]


def sdpo_token_mask_from_response_mask(response_mask, masked_opening_rounds: int = MASKED_OPENING_ROUNDS):
    """Build a per-token SDPO loss mask from a multi-turn response_mask row.

    In verl's multi-turn rollout, response_mask marks assistant-generated tokens with 1 and
    observation (opponent-feedback) tokens with 0 (see agent_loop.py). Each maximal contiguous
    run of 1s is therefore one agent round. This zeroes out the tokens of the first
    `masked_opening_rounds` agent rounds (the opening rounds excluded from the SDPO loss — see
    module docstring) while leaving the response_mask's own 1/0 structure intact for all other
    tokens, so the returned mask can be multiplied straight into the loss's response mask.

    Args:
        response_mask: 1-D sequence (list / 1-D tensor) of 0/1 over the response tokens of one
            episode. Works with torch tensors (uses .tolist()) or plain python lists.
        masked_opening_rounds: number of leading agent-turn runs to mask.

    Returns:
        A python list[int] of the same length: 1 where the token is kept for the SDPO loss,
        0 where masked (either an observation token, or a token in one of the first
        `masked_opening_rounds` agent rounds). Episodes with <= masked_opening_rounds agent
        rounds come back all-zero (fully masked — expected for short episodes).
    """
    mask = response_mask.tolist() if hasattr(response_mask, "tolist") else list(response_mask)
    out = [int(v) for v in mask]

    rounds_seen = 0
    in_run = False
    for i, v in enumerate(out):
        if v:  # assistant token
            if not in_run:  # start of a new agent round
                in_run = True
                rounds_seen += 1
            if rounds_seen <= masked_opening_rounds:
                out[i] = 0
        else:  # observation token — run break (and already 0)
            in_run = False
    return out
