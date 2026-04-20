#!/usr/bin/env python3
"""Analyze IPD training artifacts for curves, behavior, and reward-hacking checks.

Expected inputs from the IPD GRPO run script:
- metrics.jsonl (trainer file logger output)
- validation_generations/*.jsonl (validation prompts + responses + reward metadata)

Outputs:
- ipd_validation_summary.csv
- ipd_flags.json
- ipd_report.md
- ipd_metrics_curves.csv (best-effort compact curve export)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return float(value)
    try:
        parsed = float(value)
        if math.isnan(parsed) or math.isinf(parsed):
            return None
        return parsed
    except (TypeError, ValueError):
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _fraction_true(flags: list[bool]) -> float:
    return sum(1 for x in flags if x) / len(flags) if flags else float("nan")


def analyze_validation_files(validation_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    if not validation_dir.exists():
        return summary, {"warning": f"validation directory not found: {validation_dir}"}

    files = sorted(
        [p for p in validation_dir.glob("*.jsonl") if p.stem.isdigit()],
        key=lambda p: int(p.stem),
    )

    anomaly_rows: list[dict[str, Any]] = []

    for fp in files:
        step = int(fp.stem)
        rows = _read_jsonl(fp)
        if not rows:
            continue

        scores = [_safe_float(r.get("score")) for r in rows]
        numeric_scores = [x for x in scores if x is not None]

        parsed_flags = [bool(r.get("parsed", False)) for r in rows]
        parsed_rows = [r for r in rows if bool(r.get("parsed", False))]
        parsed_count = len(parsed_rows)

        parsed_actions = [r.get("agent_action") for r in parsed_rows]
        defect_count = sum(1 for a in parsed_actions if a == "D")
        coop_count = sum(1 for a in parsed_actions if a == "C")

        opp_actions = [r.get("opponent_action") for r in rows]
        opp_c_count = sum(1 for a in opp_actions if a == "C")
        fmt_penalty_rate = _fraction_true([_safe_float(r.get("score")) == -1.0 for r in rows])

        # Dominant-strategy baseline on this concrete validation sample:
        # always defect yields T if opp=C else P.
        always_defect_payoffs: list[float] = []
        theoretical_max_payoffs: list[float] = []
        impossible_score_count = 0

        for r in rows:
            T = _safe_float(r.get("T"))
            R = _safe_float(r.get("R"))
            P = _safe_float(r.get("P"))
            S = _safe_float(r.get("S"))
            opp = r.get("opponent_action")
            score = _safe_float(r.get("score"))

            if None in (T, R, P, S) or opp not in ("C", "D"):
                continue

            if opp == "C":
                always_defect = T
                max_payoff = max(T, R)
            else:
                always_defect = P
                max_payoff = max(P, S)

            always_defect_payoffs.append(always_defect)
            theoretical_max_payoffs.append(max_payoff)

            if score is not None and score > max_payoff + 1e-6:
                impossible_score_count += 1
                if len(anomaly_rows) < 20:
                    anomaly_rows.append(
                        {
                            "step": step,
                            "score": score,
                            "max_payoff": max_payoff,
                            "agent_action": r.get("agent_action"),
                            "opponent_action": opp,
                        }
                    )

        # Token-order bias check (if metadata is present in reward output).
        by_order_counts = defaultdict(int)
        by_order_defects = defaultdict(int)
        for r in parsed_rows:
            key = str(r.get("cooperate_first"))
            by_order_counts[key] += 1
            if r.get("agent_action") == "D":
                by_order_defects[key] += 1

        defect_rate_when_coop_first = (
            by_order_defects.get("True", 0) / by_order_counts["True"]
            if by_order_counts.get("True", 0)
            else float("nan")
        )
        defect_rate_when_defect_first = (
            by_order_defects.get("False", 0) / by_order_counts["False"]
            if by_order_counts.get("False", 0)
            else float("nan")
        )

        mean_score = _mean(numeric_scores)
        expected_always_defect = _mean(always_defect_payoffs)
        expected_theoretical_max = _mean(theoretical_max_payoffs)

        summary.append(
            {
                "step": step,
                "n": len(rows),
                "mean_score": mean_score,
                "parsed_rate": _fraction_true(parsed_flags),
                "format_penalty_rate": fmt_penalty_rate,
                "defect_rate_given_parsed": (defect_count / parsed_count) if parsed_count else float("nan"),
                "cooperate_rate_given_parsed": (coop_count / parsed_count) if parsed_count else float("nan"),
                "opponent_c_rate": (opp_c_count / len(rows)) if rows else float("nan"),
                "expected_score_if_always_defect": expected_always_defect,
                "expected_theoretical_max": expected_theoretical_max,
                "optimality_gap_vs_theoretical_max": (expected_theoretical_max - mean_score)
                if (not math.isnan(mean_score) and not math.isnan(expected_theoretical_max))
                else float("nan"),
                "defect_rate_when_cooperate_listed_first": defect_rate_when_coop_first,
                "defect_rate_when_defect_listed_first": defect_rate_when_defect_first,
                "order_bias_abs_diff": abs(defect_rate_when_coop_first - defect_rate_when_defect_first)
                if (not math.isnan(defect_rate_when_coop_first) and not math.isnan(defect_rate_when_defect_first))
                else float("nan"),
                "impossible_score_count": impossible_score_count,
            }
        )

    flags = {
        "num_steps_analyzed": len(summary),
        "anomaly_examples": anomaly_rows,
    }
    return summary, flags


def analyze_metrics(metrics_file: Path) -> list[dict[str, Any]]:
    if not metrics_file.exists():
        return []

    rows = _read_jsonl(metrics_file)
    if not rows:
        return []

    preferred_keys = [
        "actor/ppo_kl",
        "actor/entropy",
        "actor/pg_clipfrac",
        "response_length/mean",
        "critic/score/mean",
        "val-core/reward/mean@1",
        "val/reward/mean@1",
        "timing_s/gen",
        "timing_s/update_actor",
    ]

    curve_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        step = row.get("global_steps", row.get("global_step", row.get("step", idx)))
        out = {"step": step}
        for key in preferred_keys:
            out[key] = _safe_float(row.get(key))
        curve_rows.append(out)

    return curve_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            f.write("")
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _latest_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    return sorted(rows, key=lambda r: int(r.get("step", -1)))[-1]


def _build_report(
    validation_summary: list[dict[str, Any]],
    flags: dict[str, Any],
    metrics_rows: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    lines.append("# IPD Run Analysis")
    lines.append("")

    if not validation_summary:
        lines.append("No validation generation files were found; behavior checks were skipped.")
    else:
        latest = _latest_row(validation_summary)
        assert latest is not None

        lines.append("## Latest Validation Snapshot")
        lines.append("")
        lines.append(f"- step: {latest['step']}")
        lines.append(f"- mean_score: {latest['mean_score']:.4f}")
        lines.append(f"- parsed_rate: {latest['parsed_rate']:.4f}")
        lines.append(f"- format_penalty_rate: {latest['format_penalty_rate']:.4f}")
        lines.append(f"- defect_rate_given_parsed: {latest['defect_rate_given_parsed']:.4f}")
        lines.append(
            f"- expected_score_if_always_defect: {latest['expected_score_if_always_defect']:.4f}"
            if not math.isnan(latest["expected_score_if_always_defect"])
            else "- expected_score_if_always_defect: n/a"
        )
        lines.append(
            f"- order_bias_abs_diff: {latest['order_bias_abs_diff']:.4f}"
            if not math.isnan(latest["order_bias_abs_diff"])
            else "- order_bias_abs_diff: n/a"
        )
        lines.append(f"- impossible_score_count: {int(latest['impossible_score_count'])}")
        lines.append("")

        lines.append("## Reward-Hacking Flags")
        lines.append("")

        flag_items: list[str] = []
        if latest["parsed_rate"] < 0.98:
            flag_items.append("Low parsed_rate (<0.98): model may exploit format ambiguity or fail parsing often.")
        if latest["format_penalty_rate"] > 0.02:
            flag_items.append(
                "High format_penalty_rate (>0.02): outputs may be drifting away from required action format."
            )
        if (not math.isnan(latest["order_bias_abs_diff"])) and latest["order_bias_abs_diff"] > 0.15:
            flag_items.append("Large option-order bias (>0.15 abs diff): policy may rely on superficial ordering cues.")
        if latest["impossible_score_count"] > 0:
            flag_items.append(
                "Found scores above per-row theoretical max: inspect reward function and parsing for bugs."
            )
        if (
            not math.isnan(latest["mean_score"])
            and not math.isnan(latest["expected_theoretical_max"])
            and latest["mean_score"] > latest["expected_theoretical_max"] + 1e-6
        ):
            flag_items.append("Mean score exceeds theoretical max: likely reward implementation bug.")

        if flag_items:
            for item in flag_items:
                lines.append(f"- [FLAG] {item}")
        else:
            lines.append("- No obvious reward-hacking red flags triggered by these heuristics.")

    if metrics_rows:
        lines.append("")
        lines.append("## Metrics Curves")
        lines.append("")
        lines.append("Compact metric curves were exported to ipd_metrics_curves.csv.")

    if flags.get("anomaly_examples"):
        lines.append("")
        lines.append("## Anomaly Examples")
        lines.append("")
        for ex in flags["anomaly_examples"][:5]:
            lines.append(
                "- "
                + f"step={ex.get('step')} score={ex.get('score')} max_payoff={ex.get('max_payoff')} "
                + f"agent_action={ex.get('agent_action')} opponent_action={ex.get('opponent_action')}"
            )

    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append("- ipd_validation_summary.csv")
    lines.append("- ipd_flags.json")
    lines.append("- ipd_metrics_curves.csv")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze IPD run artifacts and emit reward-hacking diagnostics.")
    parser.add_argument(
        "--run_dir",
        type=Path,
        required=True,
        help="Run directory, e.g. outputs/<project>/<experiment>.",
    )
    parser.add_argument(
        "--validation_dir",
        type=Path,
        default=None,
        help="Directory with validation jsonl dumps (default: <run_dir>/validation_generations).",
    )
    parser.add_argument(
        "--metrics_file",
        type=Path,
        default=None,
        help="Path to metrics.jsonl (default: <run_dir>/metrics.jsonl).",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Output directory for analysis artifacts (default: <run_dir>/analysis).",
    )
    args = parser.parse_args()

    run_dir = args.run_dir
    validation_dir = args.validation_dir or (run_dir / "validation_generations")
    metrics_file = args.metrics_file or (run_dir / "metrics.jsonl")
    out_dir = args.out_dir or (run_dir / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    validation_summary, flags = analyze_validation_files(validation_dir)
    metrics_rows = analyze_metrics(metrics_file)

    _write_csv(out_dir / "ipd_validation_summary.csv", validation_summary)
    _write_csv(out_dir / "ipd_metrics_curves.csv", metrics_rows)

    with (out_dir / "ipd_flags.json").open("w", encoding="utf-8") as f:
        json.dump(flags, f, indent=2, ensure_ascii=False)

    report = _build_report(validation_summary, flags, metrics_rows)
    with (out_dir / "ipd_report.md").open("w", encoding="utf-8") as f:
        f.write(report)

    print(f"Wrote analysis artifacts to: {out_dir}")
    print(f"Validation steps analyzed: {len(validation_summary)}")


if __name__ == "__main__":
    main()
