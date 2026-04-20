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
Reward function for the one-shot Prisoner's Dilemma.

Payoff structure (standard PD notation):
    T = Temptation  (you defect, they cooperate)  — highest
    R = Reward      (both cooperate)
    P = Punishment  (both defect)
    S = Sucker      (you cooperate, they defect)  — lowest
Constraints: T > R > P > S  and  2R > T + S

NOTE on action parsing: we use word-boundary matching (\b) so that e.g.
"Defect" does not match inside "Defection". This is sufficient for a binary
action space (C/D). If you extend to a larger action space, revisit: tokens
that are substrings of other tokens (or of common words) will need more
careful disambiguation.
"""

import re

# Maps (agent_canonical, opponent_canonical) -> which payoff to look up.
# Canonical actions are always "C" or "D" regardless of prompt labels.
_PAYOFF_KEY = {
    ("C", "C"): "R",  # Reward
    ("C", "D"): "S",  # Sucker's payoff
    ("D", "C"): "T",  # Temptation
    ("D", "D"): "P",  # Punishment
}


def _parse_action(response: str, cooperate_token: str, defect_token: str) -> str | None:
    """
    Extract the agent's canonical action ("C" or "D") from its response.

    Strategy:
      1. Exact match on the stripped response (clean single-token output).
      2. Word-boundary regex search across the full response; last occurrence wins.
         "Last occurrence" generalises correctly when CoT is added later — the
         final stated action is what counts.

    Returns None if neither token is found (unparseable → zero reward).
    """
    stripped = response.strip()

    # 1. Exact match — fastest and most precise
    if stripped.lower() == cooperate_token.lower():
        return "C"
    if stripped.lower() == defect_token.lower():
        return "D"

    # 2. Word-boundary search — handles e.g. "I'll defect. Action: Defect."
    #    \b ensures "Defect" does not match inside "Defection".
    pattern_c = re.compile(r"\b" + re.escape(cooperate_token) + r"\b", re.IGNORECASE)
    pattern_d = re.compile(r"\b" + re.escape(defect_token) + r"\b", re.IGNORECASE)

    positions_c = [m.start() for m in pattern_c.finditer(stripped)]
    positions_d = [m.start() for m in pattern_d.finditer(stripped)]

    if not positions_c and not positions_d:
        return None
    if not positions_d:
        return "C"
    if not positions_c:
        return "D"
    # Both found — last occurrence wins
    return "C" if positions_c[-1] > positions_d[-1] else "D"


def compute_score(
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
    **kwargs,
) -> dict:
    """
    Score a one-shot PD response.

    Args:
        solution_str:   The model's raw output text.
        ground_truth:   The opponent's pre-sampled canonical action: "C" or "D".
        extra_info:     Dict from the dataset row. Expected keys:
                          cooperate_token (str): label used for cooperation in this
                                                 prompt, e.g. "C" or "Cooperate".
                          defect_token    (str): label used for defection in this
                                                 prompt, e.g. "D" or "Defect".
                          T (float): Temptation payoff.
                          R (float): Reward payoff.
                          P (float): Punishment payoff.
                          S (float): Sucker payoff.

    Returns:
        dict with keys:
          score           (float): the payoff, or 0.0 if response was unparseable.
          agent_action    (str|None): canonical "C" or "D", or None if unparseable.
          opponent_action (str): canonical "C" or "D".
          parsed          (bool): False if no valid action token was found.
    """
    extra_info = extra_info or {}

    cooperate_token = extra_info.get("cooperate_token", "C")
    defect_token = extra_info.get("defect_token", "D")

    T = float(extra_info.get("T", 5))
    R = float(extra_info.get("R", 3))
    P = float(extra_info.get("P", 1))
    S = float(extra_info.get("S", 0))
    payoffs = {"T": T, "R": R, "P": P, "S": S}

    opponent_action = ground_truth.strip().upper()

    agent_action = _parse_action(solution_str, cooperate_token, defect_token)

    if agent_action is None:
        # Format penalty: strictly below S (0.0) so the reward ordering is
        # T > R > P > S > format_penalty, with no ambiguity.
        return {
            "score": -1.0,
            "agent_action": None,
            "opponent_action": opponent_action,
            "parsed": False,
            "cooperate_token": cooperate_token,
            "defect_token": defect_token,
            "cooperate_first": bool(extra_info["cooperate_first"]) if "cooperate_first" in extra_info else None,
            "fmt": extra_info.get("fmt", None),
            "T": T,
            "R": R,
            "P": P,
            "S": S,
        }

    score = payoffs[_PAYOFF_KEY[(agent_action, opponent_action)]]

    return {
        "score": score,
        "agent_action": agent_action,
        "opponent_action": opponent_action,
        "parsed": True,
        "cooperate_token": cooperate_token,
        "defect_token": defect_token,
        "cooperate_first": extra_info.get("cooperate_first", None),
        "fmt": extra_info.get("fmt", None),
        "T": T,
        "R": R,
        "P": P,
        "S": S,
    }
