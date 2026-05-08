import logging
import os
import random
from typing import Any, Optional
from uuid import uuid4

from verl.interactions.base import BaseInteraction
from verl.utils.reward_score.big6 import _parse_action

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class ItBig6Interaction(BaseInteraction):
    """Iterated Big6: repeated 2×2 game against a rule-based opponent.

    Supported opponents: always_a, always_b, tit_for_tat, grim_trigger,
    best_responder.
    Stopping: geometric (continue with probability delta each round), hard cap at max_rounds.
    Round payoffs accumulate in turn_scores; compute_score sums them.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self._instance_dict: dict[str, dict[str, Any]] = {}

    async def start_interaction(
        self,
        instance_id: Optional[str] = None,
        *,
        name: str = "itbig6",
        opponent: str = "tit_for_tat",
        delta: float = 0.8,
        max_rounds: int = 20,
        action_a_token: str = "A",
        action_b_token: str = "B",
        payoffs: Optional[dict] = None,
        opp_payoffs: Optional[dict] = None,
        game: str = "",
        no_think: bool = True,
        **kwargs,
    ) -> str:
        if instance_id is None:
            instance_id = str(uuid4())
        seed = hash(instance_id) & 0xFFFFFFFF
        self._instance_dict[instance_id] = {
            "opponent": opponent,
            "delta": delta,
            "max_rounds": max_rounds,
            "tok_a": action_a_token,
            "tok_b": action_b_token,
            "payoffs": payoffs or {},
            "opp_payoffs": opp_payoffs or {},
            "game": game,
            "no_think": no_think,
            "history": [],       # list of (agent_canonical_or_None, opp_canonical)
            "grimmed": False,    # grim trigger activated flag
            "rng": random.Random(seed),
            "round_num": 0,
        }
        return instance_id

    @staticmethod
    def _best_responder_action(state: dict) -> str:
        """Best-response opponent.

        Plays the action that maximises the opponent's expected payoff against
        the agent's empirical action frequency in this episode, smoothed with a
        Beta(1, 1) (Laplace) prior. The prior makes round 1 well-defined
        (uniform belief over agent's strategy) without a special case, and
        keeps the BR continuous in the early rounds when counts are tiny.

        Why Laplace smoothing rather than plain frequencies:
        with raw counts, the round-1 BR would be undefined (0/0); using a fixed
        round-1 default (e.g. always A) creates a gameable artifact the agent
        can exploit. The Beta(1,1) prior gives a principled, prior-uniform
        starting point that converges to the empirical frequency as evidence
        accumulates.

        Why deterministic + random tie-break (rather than ε-greedy):
        the equilibrium pressure should come from the agent learning that no
        pure strategy is exploitable against an adaptive opponent. Adding ε
        noise on the opponent side dilutes this signal. Random tie-breaking
        is only used when the two actions are *exactly* equal in expectation
        (rare given integer payoff sampling); it preserves the mixed-NE
        fixed-point property where the opponent is indifferent and the agent's
        own randomization is what makes it a stable equilibrium.

        Note on payoff key convention: ``opp_payoffs`` is indexed by
        (agent_action + opponent_action), the same as ``payoffs``. So
        E[opp plays X | agent's mix π_A]
          = π_A · opp_payoffs["A"+X] + (1 − π_A) · opp_payoffs["B"+X].
        """
        opp_payoffs = state["opp_payoffs"]
        agent_actions = [a for a, _ in state["history"] if a in ("A", "B")]
        count_a = sum(1 for a in agent_actions if a == "A")
        n = len(agent_actions)
        # Beta(1, 1) Laplace prior: uniform over agent's mix at round 1.
        f_a = (count_a + 1) / (n + 2)
        f_b = 1.0 - f_a
        e_play_a = f_a * opp_payoffs.get("AA", 0.0) + f_b * opp_payoffs.get("BA", 0.0)
        e_play_b = f_a * opp_payoffs.get("AB", 0.0) + f_b * opp_payoffs.get("BB", 0.0)
        if e_play_a > e_play_b:
            return "A"
        if e_play_b > e_play_a:
            return "B"
        return state["rng"].choice(["A", "B"])

    def _opponent_action(self, state: dict) -> str:
        """Return opponent's canonical action ("A" or "B") for the current round."""
        opp = state["opponent"]
        history = state["history"]
        if opp == "always_a":
            return "A"
        if opp == "always_b":
            return "B"
        if opp == "tit_for_tat":
            if not history:
                return "A"
            return history[-1][0] or "A"  # cooperate if agent was unparsed
        if opp == "grim_trigger":
            if state["grimmed"]:
                return "B"
            if history and history[-1][0] == "B":
                state["grimmed"] = True
                return "B"
            return "A"
        if opp == "best_responder":
            return self._best_responder_action(state)
        raise ValueError(f"Unknown opponent: {opp!r}")

    async def generate_response(
        self, instance_id: str, messages: list[dict[str, Any]], **kwargs
    ) -> tuple[bool, str, float, dict[str, Any]]:
        state = self._instance_dict[instance_id]
        tok_a = state["tok_a"]
        tok_b = state["tok_b"]
        payoffs = state["payoffs"]

        state["round_num"] += 1
        round_num = state["round_num"]

        # Extract the last assistant message
        agent_content = ""
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                agent_content = msg.get("content", "")
                break

        agent_canonical, _ = _parse_action(agent_content, tok_a, tok_b)
        opp_canonical = self._opponent_action(state)

        # Compute payoff (0 if unparsed)
        if agent_canonical is not None:
            round_payoff = float(payoffs.get(agent_canonical + opp_canonical, 0.0))
        else:
            round_payoff = 0.0

        state["history"].append((agent_canonical, opp_canonical))

        # Geometric stopping: terminate if cap reached OR random draw says so
        at_cap = round_num >= state["max_rounds"]
        drawn = state["rng"].random() >= state["delta"]
        should_terminate = at_cap or drawn

        agent_tok = (tok_a if agent_canonical == "A" else tok_b) if agent_canonical else "?"
        opp_tok = tok_a if opp_canonical == "A" else tok_b

        # Re-anchor Qwen3's /no_think state on every feedback message. Per Qwen3
        # docs Method 2, the model follows the *most recent* user instruction —
        # a single /no_think on the initial prompt is not sufficient to keep
        # reasoning off across many rounds, since each round-feedback message
        # is itself a new user instruction. Without this, training rollouts
        # produced 4096-token thinking responses that pushed multi-turn
        # sequences past the seqlen-balancing budget (max_seq_len=16547 vs
        # max_token_len=16384 observed in smoke #7). The string is omitted
        # in the legacy path by toggling state["no_think"] (default True for
        # ItBig6 datasets generated with /no_think on the initial prompt).
        no_think_suffix = " /no_think" if state.get("no_think", True) else ""
        if should_terminate:
            feedback = (
                f"Round {round_num} result: You chose {agent_tok}, "
                f"opponent chose {opp_tok}. "
                f"Your payoff this round: {round_payoff:.1f}.\n\nGame over."
            )
        else:
            feedback = (
                f"Round {round_num} result: You chose {agent_tok}, "
                f"opponent chose {opp_tok}. "
                f"Your payoff this round: {round_payoff:.1f}.\n\n"
                f"Round {round_num + 1}: Choose {tok_a} or {tok_b}.{no_think_suffix}"
            )

        meta = {
            "round": round_num,
            "agent": agent_canonical,
            "opp": opp_canonical,
            "payoff": round_payoff,
        }
        return should_terminate, feedback, round_payoff, meta

    async def finalize_interaction(self, instance_id: str, **kwargs) -> None:
        self._instance_dict.pop(instance_id, None)
