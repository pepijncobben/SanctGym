import logging
import os
from typing import Any, Optional

from verl.interactions.itbig6_interaction import ItBig6Interaction

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class ItPdSdpoInteraction(ItBig6Interaction):
    """Iterated Prisoner's Dilemma for SDPO training.

    Supported opponents: tit_for_tat, grim_trigger, pavlov, tit_for_two_tats.
    Cooperative/defect actions are the fixed PD canonical A/B (unlike ItAll144Interaction,
    which grounds cooperation per-game via the Pareto-optimal cell — unnecessary here since
    PD's cooperative cell is unambiguous by construction: 2R > T + S).

    A single rollout per episode (no replay/second pass): SDPO's teacher context is built
    by a teacher-forced scoring pass over this same rollout's tokens, conditioned on a
    feedback log assembled from the finished transcript exposed here (payoff_history,
    opponent_moves in the terminating round's meta) — see
    verl/utils/reward_score/itpd_sdpo_feedback.py.
    """

    async def start_interaction(
        self,
        instance_id: Optional[str] = None,
        *,
        name: str = "itpd_sdpo",
        opponent: str = "tit_for_tat",
        delta: float = 0.8,
        max_rounds: int = 20,
        action_a_token: str = "A",
        action_b_token: str = "B",
        payoffs: Optional[dict] = None,
        opp_payoffs: Optional[dict] = None,
        game: str = "pd",
        **kwargs,
    ) -> str:
        instance_id = await super().start_interaction(
            instance_id,
            name=name,
            opponent=opponent,
            delta=delta,
            max_rounds=max_rounds,
            action_a_token=action_a_token,
            action_b_token=action_b_token,
            payoffs=payoffs,
            opp_payoffs=opp_payoffs,
            game=game,
            **kwargs,
        )
        state = self._instance_dict[instance_id]
        state["opp_payoffs"] = opp_payoffs or {}
        state["payoff_history"] = []
        state["last_opp_payoff"] = None
        return instance_id

    def _opponent_action(self, state: dict) -> str:
        opp = state["opponent"]
        history = state["history"]

        if opp == "pavlov":
            # Win-stay/lose-shift: repeat opponent's own last move if their last
            # realized payoff was at or above their average payoff across the 4
            # cells ("win"), otherwise switch it ("lose"). Ported from
            # ItAll144Interaction._opponent_action, specialized to PD's fixed
            # agent_c="A"/opp_c="A" convention (no Pareto-cell lookup needed).
            if not history:
                return "A"
            opp_payoffs = state["opp_payoffs"]
            avg = sum(opp_payoffs.values()) / 4 if opp_payoffs else 0.0
            last_opp_action = history[-1][1]
            won = state["last_opp_payoff"] is not None and state["last_opp_payoff"] >= avg
            return last_opp_action if won else ("A" if last_opp_action == "B" else "B")

        if opp == "tit_for_two_tats":
            # Cooperate unless the agent defected on each of the last two rounds.
            if len(history) < 2:
                return "A"
            if history[-1][0] == "B" and history[-2][0] == "B":
                return "B"
            return "A"

        # tit_for_tat, grim_trigger, always_a, always_b handled by the base class.
        return super()._opponent_action(state)

    async def generate_response(
        self, instance_id: str, messages: list[dict[str, Any]], **kwargs
    ) -> tuple[bool, str, float, dict[str, Any]]:
        state = self._instance_dict[instance_id]
        should_terminate, feedback, round_payoff, meta = await super().generate_response(
            instance_id, messages, **kwargs
        )

        # Track the opponent's realized payoff this round, needed by pavlov's
        # next-round decision. Must run after super() appends to state["history"].
        #
        # Key order is agent_action + opp_action, matching the convention used
        # everywhere else opp_payoffs is indexed (see all144.py's
        # _max_utility_cooperative_actions and itall144_interaction.py's
        # fictitious_play/level1 branches). Note: itall144_interaction.py's own
        # pavlov branch swaps this to opp_action + agent_action, which looks like
        # a pre-existing bug there (inconsistent with the rest of that same file) —
        # not ported here.
        agent_canonical, opp_canonical = state["history"][-1]
        opp_payoffs = state["opp_payoffs"]
        state["last_opp_payoff"] = float(opp_payoffs.get((agent_canonical or "A") + opp_canonical, 0.0))
        state["payoff_history"].append(round_payoff)

        # Re-inject the brevity cap into each round's prompt. The base feedback ends with
        # "Round N+1: Choose X or Y." with no reasoning constraint, so without this the model
        # reverts to spiraling on rounds 2+ (Qwen3-4B rambles until truncation -> unparseable).
        if not should_terminate:
            feedback = (
                feedback
                + " Reason in AT MOST 2 short sentences, then answer with a single word. "
                "Be decisive; do not repeat yourself."
            )

        if should_terminate:
            meta["payoff_history"] = list(state["payoff_history"])
            meta["agent_moves"] = [agent for agent, _ in state["history"]]
            meta["opponent_moves"] = [opp for _, opp in state["history"]]

        return should_terminate, feedback, round_payoff, meta
