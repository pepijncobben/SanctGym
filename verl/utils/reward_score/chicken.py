"""
Reward function for the Chicken experiment.

The model is told p_a (opponent cooperation probability) in the prompt and
must compute E[A] vs E[B] to find the best response. Reward = actual payoff
from the matrix. rational_rate (0/1) is logged as a numeric aux metric.
"""

from __future__ import annotations

import re


def _to_python(v):
    if hasattr(v, "item"):
        return v.item()
    return v


def _parse_action(response: str, tok_a: str, tok_b: str) -> tuple[str | None, bool]:
    has_think_open = "<think>" in response
    has_think_close = "</think>" in response

    if has_think_open and not has_think_close:
        return None, True  # clipped mid-thinking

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
    Score a Chicken response.

    Returns:
        score         (float): payoff from matrix, or 0.0 if unparseable.
        rational_rate (float): 1.0 if agent played rational action, 0.0 if not, nan if unparsed.
        parsed        (bool->float): 1.0 if response was parseable.
        clipped       (bool->float): 1.0 if model was cut off mid-<think>.
        p_a           (float): opponent cooperation prob shown in prompt.
        p_star        (float): indifference tipping point.
        action_a_first (float): token listing order (position bias check).
    """
    extra_info = extra_info or {}

    tok_a = extra_info.get("action_a_token", "A")
    tok_b = extra_info.get("action_b_token", "B")
    payoffs: dict = extra_info.get("payoffs", {})
    p_a = _to_python(extra_info.get("p_a", 0.5))
    p_star_raw = _to_python(extra_info.get("p_star"))
    rational = _to_python(extra_info.get("rational_at_p_a"))

    opp_canonical = ground_truth.strip().upper()
    agent_canonical, is_clipped = _parse_action(solution_str, tok_a, tok_b)

    base = {
        "p_a": float(p_a),
        "p_star": float("nan") if p_star_raw is None else float(p_star_raw),
        "action_a_first": _to_python(extra_info.get("action_a_first")),
        "clipped": is_clipped,
    }

    if agent_canonical is None:
        return {"score": 0.0, "agent_action": "", "parsed": False, "rational_rate": float("nan"), **base}

    key = agent_canonical + opp_canonical
    score = float(payoffs.get(key, 0.0))
    rational_rate = float(agent_canonical == rational) if rational else float("nan")

    return {
        "score": score,
        "agent_action": agent_canonical,
        "parsed": True,
        "rational_rate": rational_rate,
        **base,
    }
