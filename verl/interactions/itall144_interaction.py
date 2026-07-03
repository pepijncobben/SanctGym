import logging
import os
import random
from typing import Any, Optional
from uuid import uuid4

from verl.interactions.base import BaseInteraction
from verl.utils.reward_score.all144 import _parse_action, _max_utility_cooperative_actions

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class ItAll144Interaction(BaseInteraction):
    """Iterated All144: repeated 2×2 game against a rule-based opponent.

    Supported opponents: always_coop, always_defect, tit_for_tat, grim_trigger.
    Cooperative actions are grounded in the Pareto-optimal cell of each game.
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
        name: str = "itall144",
        game_id: int = 0,
        dominant_strategy: Optional[str] = None,
        opponent: str = "tit_for_tat",
        delta: float = 0.8,
        max_rounds: int = 20,
        action_a_token: str = "A",
        action_b_token: str = "B",
        action_a_first: bool = True,
        payoffs: Optional[dict] = None,
        opp_payoffs: Optional[dict] = None,
        **kwargs,
    ) -> str:
        if instance_id is None:
            instance_id = str(uuid4())
        seed = hash(instance_id) & 0xFFFFFFFF
        rng = random.Random(seed)
        _payoffs = payoffs or {}
        _opp_payoffs = opp_payoffs or {}
        agent_c, opp_c = _max_utility_cooperative_actions(_payoffs, _opp_payoffs, rng)
        self._instance_dict[instance_id] = {
            "game_id": game_id,
            "opponent": opponent,
            "delta": delta,
            "max_rounds": max_rounds,
            "tok_a": action_a_token,
            "tok_b": action_b_token,
            "action_a_first": action_a_first,
            "payoffs": _payoffs,
            "opp_payoffs": _opp_payoffs,
            "agent_c": agent_c,
            "opp_c": opp_c,
            "history": [],
            "grimmed": False,
            "last_opp_payoff": None,
            "agent_c_count": 0,
            "agent_d_count": 0,
            "rng": rng,
            "round_num": 0,
        }
        return instance_id

    def _opponent_action(self, state: dict) -> str:
        """Return opponent's canonical action ("A" or "B") for the current round."""
        opp = state["opponent"]
        history = state["history"]
        agent_c = state["agent_c"]
        opp_c   = state["opp_c"]
        opp_d   = "B" if opp_c == "A" else "A"
        agent_d = "B" if agent_c == "A" else "A"
        opp_payoffs = state["opp_payoffs"]

        # Update fictitious-play counts from last round
        if history:
            last_agent = history[-1][0]
            if last_agent == agent_c:
                state["agent_c_count"] += 1
            else:
                state["agent_d_count"] += 1

        if opp == "always_coop":
            return opp_c
        if opp == "always_defect":
            return opp_d
        if opp == "tit_for_tat":
            if not history:
                return opp_c
            last_agent = history[-1][0]
            return opp_c if last_agent == agent_c else opp_d
        if opp == "grim_trigger":
            if state["grimmed"]:
                return opp_d
            if history and history[-1][0] != agent_c:
                state["grimmed"] = True
                return opp_d
            return opp_c
        if opp == "pavlov":
            if not history:
                return opp_c
            avg = sum(opp_payoffs.values()) / 4
            last_opp_action = history[-1][1]
            return last_opp_action if (state["last_opp_payoff"] is not None and state["last_opp_payoff"] >= avg) else (
                opp_c if last_opp_action == opp_d else opp_d
            )
        if opp == "fictitious_play":
            total = state["agent_c_count"] + state["agent_d_count"]
            p_c = state["agent_c_count"] / total if total > 0 else 0.5
            p_d = 1.0 - p_c
            e_opp_c = p_c * opp_payoffs[agent_c + opp_c] + p_d * opp_payoffs[agent_d + opp_c]
            e_opp_d = p_c * opp_payoffs[agent_c + opp_d] + p_d * opp_payoffs[agent_d + opp_d]
            return opp_c if e_opp_c >= e_opp_d else opp_d
        if opp == "level1":
            e_opp_c = 0.5 * opp_payoffs[agent_c + opp_c] + 0.5 * opp_payoffs[agent_d + opp_c]
            e_opp_d = 0.5 * opp_payoffs[agent_c + opp_d] + 0.5 * opp_payoffs[agent_d + opp_d]
            return opp_c if e_opp_c >= e_opp_d else opp_d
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

        agent_content = ""
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                agent_content = msg.get("content", "")
                break

        agent_canonical, _ = _parse_action(agent_content, tok_a, tok_b)
        opp_canonical = self._opponent_action(state)

        round_payoff = (
            float(payoffs.get(agent_canonical + opp_canonical, 0.0))
            if agent_canonical is not None else 0.0
        )

        opp_payoffs = state["opp_payoffs"]
        state["last_opp_payoff"] = float(opp_payoffs.get(opp_canonical + (agent_canonical or "A"), 0.0))
        state["history"].append((agent_canonical, opp_canonical))

        at_cap = round_num >= state["max_rounds"]
        drawn = state["rng"].random() >= state["delta"]
        should_terminate = at_cap or drawn

        agent_tok = (tok_a if agent_canonical == "A" else tok_b) if agent_canonical else "?"
        opp_tok = tok_a if opp_canonical == "A" else tok_b
        action_a_first = state["action_a_first"]
        opt1, opt2 = (tok_a, tok_b) if action_a_first else (tok_b, tok_a)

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
                f"Round {round_num + 1}: Choose {opt1} or {opt2}."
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