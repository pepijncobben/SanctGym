#!/usr/bin/env python3
"""Post-training analysis for an ItBig6 GRPO run.

Reads ``<run_dir>/validation_generations/*.jsonl`` (one file per validation
step, each row is a per-rollout dict from ``itbig6.compute_score``) and
``<run_dir>/metrics.jsonl`` (per-step training scalars), then produces:

  - ``<out_dir>/itbig6_validation_summary.csv`` — per-step, per-game stats:
        n_episodes, parse_rate, mean(pi_a), mean p*, |pi_a - p*|, mean payoff
  - ``<out_dir>/itbig6_pi_a_curves.png`` — per-game empirical π_A across
        validation steps with the mixed-NE p* line overlaid.
  - ``<out_dir>/itbig6_distance_curves.png`` — per-game |π_A − p*|.
  - ``<out_dir>/itbig6_report.md`` — narrative summary.

Why this exists: the standard verl dashboards aggregate
``val-aux/itbig6/parsed/mean@1`` and ``val-aux/itbig6/score/mean@1`` but not
per-game empirical π_A. For mixed-NE-convergence games (Chicken, Stag, BoS,
Coord) the right success signal is *not* "mean rational rate" (which assumes a
pure best response exists) but how close the policy's per-game mixing
frequency π_A gets to the mixed-NE p*. This reporter surfaces that.

Usage:
    conda run -n ml python3 scripts/report_itbig6_run.py \
        --run_dir outputs/itbig6/<experiment>
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


GAMES = ["pd", "chicken", "stag", "bos", "coord", "harmony"]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _safe_mean(xs: list[float]) -> float:
    xs = [x for x in xs if isinstance(x, (int, float)) and not math.isnan(float(x))]
    return float(np.mean(xs)) if xs else float("nan")


def aggregate_step(step: int, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per-game aggregates for one validation step."""
    by_game: dict[str, list] = defaultdict(list)
    for r in rows:
        by_game[r.get("game", "?")].append(r)

    summaries: list[dict[str, Any]] = []
    for game in sorted(by_game.keys()):
        grows = by_game[game]
        n = len(grows)
        parse_rates = [float(r.get("parse_rate", 0.0)) for r in grows]
        pi_a_vals = [float(r["pi_a"]) for r in grows
                     if isinstance(r.get("pi_a"), (int, float))
                     and not math.isnan(float(r["pi_a"]))]
        p_star_vals = [float(r["p_star"]) for r in grows
                       if isinstance(r.get("p_star"), (int, float))
                       and not math.isnan(float(r["p_star"]))]
        abs_diff = [float(r["abs_pi_a_minus_p_star"]) for r in grows
                    if isinstance(r.get("abs_pi_a_minus_p_star"), (int, float))
                    and not math.isnan(float(r["abs_pi_a_minus_p_star"]))]
        payoffs = [float(r["mean_payoff"]) for r in grows
                   if isinstance(r.get("mean_payoff"), (int, float))]
        mean_n_rounds = _safe_mean([float(r.get("n_rounds", 0)) for r in grows])
        mean_n_turns = _safe_mean([float(r.get("n_turns", 0)) for r in grows])
        opponents = sorted({r.get("opponent", "?") for r in grows})

        summaries.append({
            "step": step,
            "game": game,
            "opponent": ",".join(opponents),
            "n_episodes": n,
            "mean_parse_rate": _safe_mean(parse_rates),
            "n_episodes_with_pi_a": len(pi_a_vals),
            "mean_pi_a": _safe_mean(pi_a_vals),
            "mean_p_star": _safe_mean(p_star_vals),
            "mean_abs_diff": _safe_mean(abs_diff),
            "mean_payoff_per_round": _safe_mean(payoffs),
            "mean_n_rounds": mean_n_rounds,
            "mean_n_turns": mean_n_turns,
        })
    return summaries


def write_csv(rows: list[dict[str, Any]], out: Path) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with out.open("w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")


def plot_pi_a(per_step: dict[int, list[dict[str, Any]]], out: Path) -> None:
    if plt is None:
        return
    steps = sorted(per_step.keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    for game in GAMES:
        ys = []
        ystar = []
        for s in steps:
            row = next((r for r in per_step[s] if r["game"] == game), None)
            ys.append(row["mean_pi_a"] if row else float("nan"))
            ystar.append(row["mean_p_star"] if row else float("nan"))
        line, = ax.plot(steps, ys, marker="o", label=f"{game} π_A")
        # p* horizontal reference per game (uses last non-nan value)
        non_nan = [v for v in ystar if not math.isnan(v)]
        if non_nan:
            ax.axhline(non_nan[-1], color=line.get_color(), linestyle="--", alpha=0.4)
    ax.set_xlabel("Validation step")
    ax.set_ylabel("Empirical π_A")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Empirical agent action mix π_A vs mixed-NE p* (dashed)")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_distance(per_step: dict[int, list[dict[str, Any]]], out: Path) -> None:
    if plt is None:
        return
    steps = sorted(per_step.keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    for game in GAMES:
        ys = []
        for s in steps:
            row = next((r for r in per_step[s] if r["game"] == game), None)
            ys.append(row["mean_abs_diff"] if row else float("nan"))
        ax.plot(steps, ys, marker="o", label=game)
    ax.set_xlabel("Validation step")
    ax.set_ylabel("|π_A − p*|")
    ax.set_ylim(-0.02, 0.55)
    ax.set_title("Distance from mixed-NE per game (lower = closer to equilibrium)")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def write_report(per_step: dict[int, list[dict[str, Any]]], out: Path) -> None:
    steps = sorted(per_step.keys())
    if not steps:
        out.write_text("# ItBig6 report\n\nNo validation generations found.\n")
        return
    first = per_step[steps[0]]
    last = per_step[steps[-1]]
    lines = ["# ItBig6 run analysis", ""]
    lines.append(f"Validation steps logged: {steps}")
    lines.append("")
    lines.append("## Per-game π_A vs p* (first vs last validation step)")
    lines.append("")
    lines.append("| Game | n | parse@first | parse@last | π_A@first | π_A@last | p* | |π_A−p*|@first | |π_A−p*|@last |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for game in GAMES:
        f0 = next((r for r in first if r["game"] == game), None)
        f1 = next((r for r in last if r["game"] == game), None)
        if not f0 or not f1:
            continue
        def _f(v):
            return f"{v:.3f}" if isinstance(v, (int, float)) and not math.isnan(float(v)) else "—"
        lines.append(
            f"| {game} | {f0['n_episodes']} | {_f(f0['mean_parse_rate'])} | {_f(f1['mean_parse_rate'])} | "
            f"{_f(f0['mean_pi_a'])} | {_f(f1['mean_pi_a'])} | {_f(f1['mean_p_star'])} | "
            f"{_f(f0['mean_abs_diff'])} | {_f(f1['mean_abs_diff'])} |"
        )
    lines.append("")
    lines.append("**Interpretation cues:**")
    lines.append("- Mixed-NE games (chicken, stag, bos, coord): success = π_A → p*, |π_A − p*| → 0.")
    lines.append("- Dominant-strategy games (pd, harmony): p* is nan; success = π_A → 1.0 for harmony (A dominant), → 0.0 for pd (B dominant).")
    lines.append("- If parse_rate stays low across steps, the model is failing to emit actions — fix prompt/budget/thinking before reading any other signal.")
    lines.append("")
    lines.append("![π_A curves](itbig6_pi_a_curves.png)")
    lines.append("![distance curves](itbig6_distance_curves.png)")
    out.write_text("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", type=Path, required=True,
                   help="Run directory containing validation_generations/ subdir")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Output directory (default: <run_dir>/analysis)")
    args = p.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    out_dir = (args.out_dir or run_dir / "analysis").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    val_dir = run_dir / "validation_generations"
    if not val_dir.exists():
        raise SystemExit(f"No validation_generations/ at {val_dir}")

    per_step: dict[int, list[dict[str, Any]]] = {}
    flat_rows: list[dict[str, Any]] = []
    for fp in sorted(val_dir.glob("*.jsonl"), key=lambda p: int(p.stem)):
        step = int(fp.stem)
        rows = _load_jsonl(fp)
        if not rows:
            continue
        per_step[step] = aggregate_step(step, rows)
        flat_rows.extend(per_step[step])

    write_csv(flat_rows, out_dir / "itbig6_validation_summary.csv")
    plot_pi_a(per_step, out_dir / "itbig6_pi_a_curves.png")
    plot_distance(per_step, out_dir / "itbig6_distance_curves.png")
    write_report(per_step, out_dir / "itbig6_report.md")

    print(f"Wrote: {out_dir}/itbig6_validation_summary.csv")
    print(f"Wrote: {out_dir}/itbig6_pi_a_curves.png")
    print(f"Wrote: {out_dir}/itbig6_distance_curves.png")
    print(f"Wrote: {out_dir}/itbig6_report.md")


if __name__ == "__main__":
    main()
