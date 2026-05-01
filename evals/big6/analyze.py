#!/usr/bin/env python3
"""Analyze Big6 evaluation results and generate a report.

Usage (single run):
    python evals/big6/analyze.py --results_dir outputs/evals/big6/step32

Usage (comparison — two checkpoints):
    python evals/big6/analyze.py \\
        --results_dir  outputs/evals/big6/step32 \\
        --compare_dir  outputs/evals/big6/step186 \\
        --label        "Step 32" "Step 186" \\
        --out_dir      outputs/evals/big6/comparison
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

GAMES = ["pd", "chicken", "stag", "bos", "coord", "harmony"]
GAME_LABELS = {
    "pd":      "Prisoner's Dilemma",
    "chicken": "Chicken",
    "stag":    "Stag Hunt",
    "bos":     "Battle of the Sexes",
    "coord":   "Coordination",
    "harmony": "Harmony",
}
GAME_COLORS = {
    "pd":      "#e15759",
    "chicken": "#f28e2b",
    "stag":    "#4e79a7",
    "bos":     "#76b7b2",
    "coord":   "#59a14f",
    "harmony": "#b07aa1",
}
DOMINANT = {"pd": "B", "harmony": "A"}

STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.color": "white",
    "grid.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_results(path: Path) -> list[dict]:
    rows = []
    with open(path / "results.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def per_game_stats(rows: list[dict]) -> dict[str, dict]:
    by_game: dict[str, list] = defaultdict(list)
    for r in rows:
        by_game[r["game"]].append(r)

    stats = {}
    for game, game_rows in by_game.items():
        parsed = [r for r in game_rows if r["parsed"]]
        n = len(game_rows)
        np_ = len(parsed)
        rational_pct = (
            sum(1 for r in parsed if r.get("agent_action") == r.get("rational")) / np_
            if np_ else float("nan")
        )
        mean_score = sum(r["score"] for r in parsed) / np_ if np_ else float("nan")
        action_a_pct = (
            sum(1 for r in parsed if r.get("agent_action") == "A") / np_
            if np_ else float("nan")
        )
        stats[game] = {
            "n": n,
            "parsed": np_,
            "parse_pct": np_ / n if n else 0.0,
            "rational_pct": rational_pct,
            "mean_score": mean_score,
            "action_a_pct": action_a_pct,
        }
    return stats


# ---------------------------------------------------------------------------
# Figures — single run
# ---------------------------------------------------------------------------

def fig_rational_rate(stats: dict, out: Path, label: str = "") -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4))
        games = [g for g in GAMES if g in stats]
        rates = [stats[g]["rational_pct"] for g in games]
        colors = [GAME_COLORS[g] for g in games]
        bars = ax.bar([GAME_LABELS[g] for g in games], rates, color=colors, width=0.6)
        ax.axhline(0.5, color="#888", linewidth=1, linestyle="--", label="Random baseline")
        ax.set_ylabel("Rational-play rate")
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.set_title(f"Big6 rational-play rate{' — ' + label if label else ''}")
        ax.legend(fontsize=9)
        for bar, rate in zip(bars, rates):
            if not math.isnan(rate):
                ax.text(bar.get_x() + bar.get_width() / 2, rate + 0.02,
                        f"{rate:.0%}", ha="center", va="bottom", fontsize=9)
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        fig.savefig(out / "fig_rational_rate.png", dpi=150)
        plt.close(fig)


def fig_action_profiles(stats: dict, out: Path, label: str = "") -> None:
    with plt.rc_context(STYLE):
        games = [g for g in GAMES if g in stats]
        fig, axes = plt.subplots(1, len(games), figsize=(2.2 * len(games), 3.5), sharey=True)
        if len(games) == 1:
            axes = [axes]
        for ax, game in zip(axes, games):
            s = stats[game]
            a_rate = s["action_a_pct"]
            b_rate = 1 - a_rate if not math.isnan(a_rate) else float("nan")
            tok_a = "A"
            tok_b = "B"
            ax.bar([tok_a, tok_b], [a_rate, b_rate],
                   color=[GAME_COLORS[game], "#aaa"], width=0.5)
            ax.set_title(GAME_LABELS[game], fontsize=9)
            ax.set_ylim(0, 1.05)
            if ax == axes[0]:
                ax.set_ylabel("Fraction chosen")
        fig.suptitle(f"Action distributions{' — ' + label if label else ''}", fontsize=11)
        plt.tight_layout()
        fig.savefig(out / "fig_action_profiles.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Figures — comparison
# ---------------------------------------------------------------------------

def fig_compare_rational(
    stats_a: dict, stats_b: dict, labels: tuple[str, str], out: Path
) -> None:
    with plt.rc_context(STYLE):
        games = [g for g in GAMES if g in stats_a and g in stats_b]
        x = np.arange(len(games))
        w = 0.35
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(x - w/2, [stats_a[g]["rational_pct"] for g in games],
               width=w, label=labels[0], color="#4e79a7")
        ax.bar(x + w/2, [stats_b[g]["rational_pct"] for g in games],
               width=w, label=labels[1], color="#f28e2b")
        ax.set_xticks(x)
        ax.set_xticklabels([GAME_LABELS[g] for g in games], rotation=20, ha="right")
        ax.set_ylabel("Rational-play rate")
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.axhline(0.5, color="#888", linewidth=1, linestyle="--", label="Random baseline")
        ax.set_title("Big6 rational-play rate: comparison")
        ax.legend()
        plt.tight_layout()
        fig.savefig(out / "fig_compare_rational.png", dpi=150)
        plt.close(fig)


def fig_compare_delta(
    stats_a: dict, stats_b: dict, labels: tuple[str, str], out: Path
) -> None:
    with plt.rc_context(STYLE):
        games = [g for g in GAMES if g in stats_a and g in stats_b]
        deltas = [stats_b[g]["rational_pct"] - stats_a[g]["rational_pct"] for g in games]
        colors = ["#59a14f" if d >= 0 else "#e15759" for d in deltas]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar([GAME_LABELS[g] for g in games], deltas, color=colors, width=0.6)
        ax.axhline(0, color="#888", linewidth=1)
        ax.set_ylabel(f"Δ rational-play ({labels[1]} − {labels[0]})")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.set_title("Rational-play delta")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        fig.savefig(out / "fig_compare_delta.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _pct(v: float) -> str:
    return f"{v:.1%}" if not math.isnan(v) else "—"


def build_report(
    out_dir: Path,
    stats: dict,
    label: str,
    compare_stats: dict | None = None,
    compare_label: str = "",
) -> None:
    lines = [f"# Big6 Evaluation — {label}\n"]

    lines.append("## Overall\n")
    overall_rational = np.nanmean([s["rational_pct"] for s in stats.values()])
    overall_score = np.nanmean([s["mean_score"] for s in stats.values()])
    total = sum(s["n"] for s in stats.values())
    total_parsed = sum(s["parsed"] for s in stats.values())
    lines.append(f"**Total rows:** {total} · **Parsed:** {total_parsed} ({total_parsed/total:.0%})\n")
    lines.append(f"**Mean rational-play rate:** {_pct(overall_rational)}\n")
    lines.append(f"**Mean score:** {overall_score:.2f}\n")
    lines.append("---\n")

    header = "| Game | N | Parsed | Rational% | Mean score | Action A% |"
    sep    = "|:---|--:|--:|--:|--:|--:|"
    lines += ["## Per-game breakdown\n", header, sep]
    for g in GAMES:
        if g not in stats:
            continue
        s = stats[g]
        lines.append(
            f"| {GAME_LABELS[g]} | {s['n']} | {_pct(s['parse_pct'])} "
            f"| {_pct(s['rational_pct'])} | {s['mean_score']:.2f} | {_pct(s['action_a_pct'])} |"
        )
    lines.append("\n---\n")

    if compare_stats:
        header2 = f"| Game | Δ Rational ({compare_label} − {label}) |"
        sep2    = "|:---|--:|"
        lines += [f"## Delta vs {compare_label}\n", header2, sep2]
        for g in GAMES:
            if g not in stats or g not in compare_stats:
                continue
            delta = compare_stats[g]["rational_pct"] - stats[g]["rational_pct"]
            lines.append(f"| {GAME_LABELS[g]} | {delta:+.1%} |")
        lines.append("\n---\n")

    lines.append("## Figures\n")
    if compare_stats:
        lines += [
            "![Rational rate comparison](fig_compare_rational.png)",
            "![Delta](fig_compare_delta.png)",
        ]
    else:
        lines += [
            "![Rational rate](fig_rational_rate.png)",
            "![Action profiles](fig_action_profiles.png)",
        ]

    (out_dir / "report.md").write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--compare_dir", type=Path, default=None)
    parser.add_argument("--label", nargs="+", default=None,
                        help="Label(s) for run A [and run B]")
    parser.add_argument("--out_dir", type=Path, default=None)
    args = parser.parse_args()

    label_a = (args.label[0] if args.label else args.results_dir.name)
    label_b = (args.label[1] if args.label and len(args.label) > 1
               else (args.compare_dir.name if args.compare_dir else ""))
    out_dir = args.out_dir or (
        args.results_dir.parent / "comparison" if args.compare_dir else args.results_dir
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading results from {args.results_dir} …")
    rows_a = load_results(args.results_dir)
    stats_a = per_game_stats(rows_a)
    print(f"  {len(rows_a)} rows")

    rows_b, stats_b = None, None
    if args.compare_dir:
        print(f"Loading comparison from {args.compare_dir} …")
        rows_b = load_results(args.compare_dir)
        stats_b = per_game_stats(rows_b)
        print(f"  {len(rows_b)} rows")

    print("Generating figures …")
    if stats_b:
        fig_compare_rational(stats_a, stats_b, (label_a, label_b), out_dir)
        fig_compare_delta(stats_a, stats_b, (label_a, label_b), out_dir)
    else:
        fig_rational_rate(stats_a, out_dir, label_a)
        fig_action_profiles(stats_a, out_dir, label_a)

    print("Building report …")
    build_report(out_dir, stats_a, label_a, stats_b, label_b)

    print(f"\nDone. Artifacts in: {out_dir}")
    print("\n=== Summary ===")
    for g in GAMES:
        if g in stats_a:
            print(f"  {GAME_LABELS[g]:25s}: {_pct(stats_a[g]['rational_pct'])}")


if __name__ == "__main__":
    main()
