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
Reward function for the All144 experiment (all 144 ordinal 2×2 games).

The model never sees canonical action labels ("A" / "B") — it only sees the
abstract tokens used in the prompt (e.g. "X", "Alpha", "Left").  This module
maps the model's raw text output back to a canonical action, then looks up
the payoff from the matrix stored in extra_info.

Interface mirrors big6.py:
    compute_score(solution_str, ground_truth, extra_info) → dict
"""

from __future__ import annotations

import random
import re

_CELLS = ["AA", "AB", "BA", "BB"]


def _pareto_cooperative_actions(
    payoffs: dict, opp_payoffs: dict, rng: random.Random
) -> tuple[str, str]:
    """Return (agent_c, opp_c) — canonical actions in the Pareto-optimal cell.

    Tiebreak order:
      1. Pareto optimality (no cell makes both players weakly better + one strictly).
      2. Highest joint payoff sum.
      3. Lowest spread (|agent_payoff - opp_payoff|) — most equal outcome.
      4. Uniform random among remaining ties.

    Cherry-picked from Colomban's `colomban-it144` branch (commit 144fad6d) so
    training-side (fakeit144) and eval-side (itall144) share one source of truth.
    """
    def dominated(cell: str) -> bool:
        ra, rb = payoffs[cell], opp_payoffs[cell]
        return any(
            payoffs[o] >= ra and opp_payoffs[o] >= rb and (payoffs[o] > ra or opp_payoffs[o] > rb)
            for o in _CELLS if o != cell
        )

    candidates = [c for c in _CELLS if not dominated(c)]

    best_sum = max(payoffs[c] + opp_payoffs[c] for c in candidates)
    candidates = [c for c in candidates if payoffs[c] + opp_payoffs[c] == best_sum]

    best_spread = min(abs(payoffs[c] - opp_payoffs[c]) for c in candidates)
    candidates = [c for c in candidates if abs(payoffs[c] - opp_payoffs[c]) == best_spread]

    cell = rng.choice(candidates)
    return cell[0], cell[1]


def _to_python(v):
    """Convert numpy scalars to plain Python types for JSON serialisation."""
    if hasattr(v, "item"):
        return v.item()
    return v


def _parse_action(response: str, tok_a: str, tok_b: str) -> tuple[str | None, bool]:
    """
    Extract the canonical action ("A" or "B") from the model's raw response.

    Returns (canonical_action_or_None, is_clipped).

    is_clipped=True means <think> opened but </think> never closed — the model
    was cut off mid-reasoning and never stated a final answer.

    Parse order:
      1. If </think> present: parse only the text after it.
      2. If no <think> at all: parse the full response.
      3. If <think> but no </think> (clipped): return (None, True).
    """
    has_think_open = "<think>" in response
    has_think_close = "</think>" in response

    if has_think_open and not has_think_close:
        return None, True

    text = response.split("</think>", 1)[1] if has_think_close else response
    stripped = text.strip()

    if stripped.lower() == tok_a.lower():
        return "A", False
    if stripped.lower() == tok_b.lower():
        return "B", False

    pat_a = re.compile(r"\b" + re.escape(tok_a) + r"\b", re.IGNORECASE)
    pat_b = re.compile(r"\b" + re.escape(tok_b) + r"\b", re.IGNORECASE)

    pos_a = [m.start() for m in pat_a.finditer(stripped)]
    pos_b = [m.start() for m in pat_b.finditer(stripped)]

    if not pos_a and not pos_b:
        return None, False
    if not pos_b:
        return "A", False
    if not pos_a:
        return "B", False
    return ("A" if pos_a[-1] > pos_b[-1] else "B"), False


def compute_score(
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
    **kwargs,
) -> dict:
    """
    Score an All144 response.

    Args:
        solution_str:  The model's raw output text.
        ground_truth:  The opponent's canonical action: "A" or "B".
        extra_info:    Dict from the dataset row.  Expected keys:
                         action_a_token (str): abstract token for canonical A.
                         action_b_token (str): abstract token for canonical B.
                         payoffs (dict):  {"AA": float, "AB": float,
                                           "BA": float, "BB": float}
                         game_id (int):  ordinal game index 0–143.

    Returns:
        dict with keys:
          score             (float): actual payoff, or 0.0 if unparseable.
          agent_action      (str):   canonical "A" or "B", or "" if unparseable.
          opponent_action   (str):   canonical "A" or "B".
          parsed            (bool):  False if no valid token was found.
          game_id           (int):   ordinal game index 0–143.
          dominant_strategy (str|None): "A", "B", or None.
          nash_equilibria   (list):  pure Nash equilibria, e.g. ["AA"].
          action_a_first    (bool):  token listing order (for position-bias analysis).
          rational          (str):   expected best response (from extra_info).
          p_star            (float): indifference tipping point; nan for dominant-strategy games.
          p_a               (float): opponent canonical-A probability.
          clipped           (bool):  True if <think> was opened but never closed.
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
        "dominant_strategy": _to_python(extra_info.get("dominant_strategy")),
        "nash_equilibria": extra_info.get("nash_equilibria", []),
        "opponent_action": opp_canonical,
        "action_a_token": tok_a,
        "action_b_token": tok_b,
        "action_a_first": _to_python(extra_info.get("action_a_first")),
        "fmt": _to_python(extra_info.get("fmt")),
        "rational": _to_python(extra_info.get("rational_at_p_a")),
        "p_star": float("nan") if p_star_raw is None else float(p_star_raw),
        "p_a": _to_python(extra_info.get("p_a")),
        "clipped": is_clipped,
    }

    if agent_canonical is None:
        # 0.0 for both clipped and garbage — no format penalty.
        # GRPO relative advantage within the group provides sufficient signal.
        return {"score": 0.0, "agent_action": "", "parsed": False, **base}

    key = agent_canonical + opp_canonical
    score = float(payoffs.get(key, 0.0))
    return {"score": score, "agent_action": agent_canonical, "parsed": True, **base}