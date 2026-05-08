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

    Supported opponents: always_a, always_b, tit_for_tat, grim_trigger.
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
            "game": game,
            "history": [],       # list of (agent_canonical_or_None, opp_canonical)
            "grimmed": False,    # grim trigger activated flag
            "rng": random.Random(seed),
            "round_num": 0,
        }
        return instance_id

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
            if any(agent == "B" for agent, _ in history):
                state["grimmed"] = True
                return "B"
            return "A"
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
                f"Round {round_num + 1}: Choose {tok_a} or {tok_b}."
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
