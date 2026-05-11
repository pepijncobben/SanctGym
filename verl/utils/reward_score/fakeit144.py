# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Reward function for the Fakeit144 experiment.

Each row is one round of a simulated iterated episode rendered as a single
inference call.  The model sees the payoff matrix + history of rounds 1..k-1
(produced by some fixed agent-side policy vs fixed opponent-side policy) and is
asked to choose action k.  Reward = single-round payoff against the opponent's
action at round k (which is deterministic given the opponent strategy and the
history-so-far and is therefore stored verbatim as ground_truth).

This is parsing-identical to all144.py — the only conceptual difference is the
prompt shape, which lives in fakeit144_dataset.py.
"""

from __future__ import annotations

from verl.utils.reward_score.all144 import _parse_action


def _to_python(v):
    if hasattr(v, "item"):
        return v.item()
    return v


def compute_score(
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
    **kwargs,
) -> dict:
    """
    Score one Fakeit144 round.

    Args:
        solution_str:  Model's raw output text for round k.
        ground_truth:  Opponent's canonical action at round k ("A" or "B").
        extra_info:    Dict from the dataset row.  Expected keys: action_a_token,
                       action_b_token, payoffs, game_id, opp_policy, agent_policy,
                       round_num, history_len, dominant_strategy, nash_equilibria,
                       p_star.

    Returns:
        dict with keys:
          score             (float): single-round payoff, or 0.0 if unparseable.
          agent_action      (str):   canonical "A" / "B", or "" if unparseable.
          opponent_action   (str):   canonical "A" / "B".
          parsed            (bool):  False if no valid token was found.
          clipped           (bool):  True if <think> opened but never closed.
          game_id           (int)
          opp_policy        (str):   strategy the model is implicitly facing.
          agent_policy      (str):   strategy that generated the history.
          round_num         (int):   round index in the simulated episode.
          history_len       (int):   number of prior rounds visible in the prompt.
          dominant_strategy (str | None)
          nash_equilibria   (list[str])
          p_star            (float): nan when no mixed indifference point.
          action_a_first    (bool):  token listing order, for position-bias diagnostics.
          fmt               (str)
    """
    extra_info = extra_info or {}

    tok_a = extra_info.get("action_a_token", "A")
    tok_b = extra_info.get("action_b_token", "B")
    payoffs: dict = extra_info.get("payoffs", {})

    opp_canonical = ground_truth.strip().upper()
    agent_canonical, is_clipped = _parse_action(solution_str, tok_a, tok_b)

    p_star_raw = _to_python(extra_info.get("p_star"))

    base = {
        "game_id": _to_python(extra_info.get("game_id")),
        "opp_policy": extra_info.get("opp_policy", ""),
        "agent_policy": extra_info.get("agent_policy", ""),
        "round_num": _to_python(extra_info.get("round_num")),
        "history_len": _to_python(extra_info.get("history_len")),
        "dominant_strategy": _to_python(extra_info.get("dominant_strategy")),
        "nash_equilibria": extra_info.get("nash_equilibria", []),
        "opponent_action": opp_canonical,
        "action_a_token": tok_a,
        "action_b_token": tok_b,
        "action_a_first": _to_python(extra_info.get("action_a_first")),
        "fmt": _to_python(extra_info.get("fmt")),
        "p_star": float("nan") if p_star_raw is None else float(p_star_raw),
        "clipped": is_clipped,
    }

    if agent_canonical is None:
        return {"score": 0.0, "agent_action": "", "parsed": False, **base}

    key = agent_canonical + opp_canonical
    score = float(payoffs.get(key, 0.0))
    return {"score": score, "agent_action": agent_canonical, "parsed": True, **base}
