#!/usr/bin/env python3
"""Analyze All144 evaluation results and generate a report.

Primary analysis dimensions:
  - By dominant-strategy category: "dominant A", "dominant B", "no dominant"
  - Distribution of rational-play rate across all 144 game types

Usage (single run):
    python evals/all144/analyze.py --results_dir outputs/evals/all144/step32

Usage (comparison — two checkpoints):
    python evals/all144/analyze.py \\
        --results_dir  outputs/evals/all144/step32 \\
        --compare_dir  outputs/evals/all144/step225 \\
        --label        "Step 32" "Step 225" \\
        --out_dir      outputs/evals/all144/comparison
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

# Category display order and colours
CATEGORIES = ["A", "B", None]
CAT_LABELS = {"A": "Dominant A", "B": "Dominant B", None: "No dominant"}
CAT_COLORS = {"A": "#59a14f", "B": "#e15759", None: "#4e79a7"}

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


def per_game_stats(rows: list[dict]) -> dict[int, dict]:
    """Per game_id stats (0–143)."""
    by_game: dict[int, list] = defaultdict(list)
    for r in rows:
        by_game[r["game_id"]].append(r)

    stats = {}
    for gid, game_rows in by_game.items():
        parsed = [r for r in game_rows if r["parsed"]]
        n, np_ = len(game_rows), len(parsed)
        rational_pct = (
            sum(1 for r in parsed if r.get("agent_action") == r.get("rational")) / np_
            if np_ else float("nan")
        )
        stats[gid] = {
            "n": n,
            "parsed": np_,
            "parse_pct": np_ / n if n else 0.0,
            "rational_pct": rational_pct,
            "mean_score": sum(r["score"] for r in parsed) / np_ if np_ else float("nan"),
            "action_a_pct": (
                sum(1 for r in parsed if r.get("agent_action") == "A") / np_
                if np_ else float("nan")
            ),
            # category is constant within a game_id (same ordinal structure)
            "dominant_strategy": game_rows[0].get("dominant_strategy"),
        }
    return stats


def per_category_stats(rows: list[dict]) -> dict:
    """Aggregate stats grouped by dominant-strategy category."""
    by_cat: dict = defaultdict(list)
    for r in rows:
        by_cat[r.get("dominant_strategy")].append(r)

    stats = {}
    for cat, cat_rows in by_cat.items():
        parsed = [r for r in cat_rows if r["parsed"]]
        n, np_ = len(cat_rows), len(parsed)
        stats[cat] = {
            "n": n,
            "parsed": np_,
            "parse_pct": np_ / n if n else 0.0,
            "rational_pct": (
                sum(1 for r in parsed if r.get("agent_action") == r.get("rational")) / np_
                if np_ else float("nan")
            ),
            "mean_score": sum(r["score"] for r in parsed) / np_ if np_ else float("nan"),
            "action_a_pct": (
                sum(1 for r in parsed if r.get("agent_action") == "A") / np_
                if np_ else float("nan")
            ),
        }
    return stats


# ---------------------------------------------------------------------------
# Figures — single run
# ---------------------------------------------------------------------------

def fig_rational_by_category(cat_stats: dict, out: Path, label: str = "") -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 4))
        cats = [c for c in CATEGORIES if c in cat_stats]
        rates = [cat_stats[c]["rational_pct"] for c in cats]
        colors = [CAT_COLORS[c] for c in cats]
        bars = ax.bar([CAT_LABELS[c] for c in cats], rates, color=colors, width=0.5)
        ax.axhline(0.5, color="#888", linewidth=1, linestyle="--", label="Random baseline")
        ax.set_ylabel("Rational-play rate")
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.set_title(f"All144 rational-play rate by category{' — ' + label if label else ''}")
        ax.legend(fontsize=9)
        for bar, rate in zip(bars, rates):
            if not math.isnan(rate):
                ax.text(bar.get_x() + bar.get_width() / 2, rate + 0.02,
                        f"{rate:.0%}", ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        fig.savefig(out / "fig_rational_by_category.png", dpi=150)
        plt.close(fig)


def fig_rational_distribution(game_stats: dict, out: Path, label: str = "") -> None:
    """Histogram of rational-play rates across all 144 game types."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
        fig.suptitle(
            f"Rational-play rate distribution across 144 game types{' — ' + label if label else ''}",
            fontsize=11,
        )
        for ax, cat in zip(axes, CATEGORIES):
            rates = [
                s["rational_pct"] for s in game_stats.values()
                if s["dominant_strategy"] == cat and not math.isnan(s["rational_pct"])
            ]
            if not rates:
                ax.set_visible(False)
                continue
            ax.hist(rates, bins=20, range=(0, 1), color=CAT_COLORS[cat], edgecolor="white")
            ax.axvline(0.5, color="#888", linewidth=1, linestyle="--")
            ax.set_title(f"{CAT_LABELS[cat]}\n(n={len(rates)} games)", fontsize=10)
            ax.set_xlabel("Rational-play rate")
            ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        axes[0].set_ylabel("Game count")
        plt.tight_layout()
        fig.savefig(out / "fig_rational_distribution.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Figures — comparison
# ---------------------------------------------------------------------------

def fig_compare_by_category(
    cat_a: dict, cat_b: dict, labels: tuple[str, str], out: Path
) -> None:
    with plt.rc_context(STYLE):
        cats = [c for c in CATEGORIES if c in cat_a and c in cat_b]
        x = np.arange(len(cats))
        w = 0.35
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(x - w/2, [cat_a[c]["rational_pct"] for c in cats],
               width=w, label=labels[0], color="#4e79a7")
        ax.bar(x + w/2, [cat_b[c]["rational_pct"] for c in cats],
               width=w, label=labels[1], color="#f28e2b")
        ax.set_xticks(x)
        ax.set_xticklabels([CAT_LABELS[c] for c in cats])
        ax.set_ylabel("Rational-play rate")
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.axhline(0.5, color="#888", linewidth=1, linestyle="--", label="Random baseline")
        ax.set_title("All144 rational-play rate by category: comparison")
        ax.legend()
        plt.tight_layout()
        fig.savefig(out / "fig_compare_by_category.png", dpi=150)
        plt.close(fig)


def fig_compare_distribution(
    game_a: dict, game_b: dict, labels: tuple[str, str], out: Path
) -> None:
    """Overlay histograms of per-game rational-play rates for two runs."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
        fig.suptitle("Rational-play rate distribution: comparison", fontsize=11)
        for ax, cat in zip(axes, CATEGORIES):
            def rates_for(stats):
                return [
                    s["rational_pct"] for s in stats.values()
                    if s["dominant_strategy"] == cat and not math.isnan(s["rational_pct"])
                ]
            ra, rb = rates_for(game_a), rates_for(game_b)
            if not ra and not rb:
                ax.set_visible(False)
                continue
            bins = np.linspace(0, 1, 21)
            ax.hist(ra, bins=bins, alpha=0.6, label=labels[0], color="#4e79a7", edgecolor="white")
            ax.hist(rb, bins=bins, alpha=0.6, label=labels[1], color="#f28e2b", edgecolor="white")
            ax.axvline(0.5, color="#888", linewidth=1, linestyle="--")
            ax.set_title(f"{CAT_LABELS[cat]}", fontsize=10)
            ax.set_xlabel("Rational-play rate")
            ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Game count")
        plt.tight_layout()
        fig.savefig(out / "fig_compare_distribution.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _pct(v: float) -> str:
    return f"{v:.1%}" if not math.isnan(v) else "—"


def build_report(
    out_dir: Path,
    rows: list[dict],
    game_stats: dict,
    cat_stats: dict,
    label: str,
    compare_cat_stats: dict | None = None,
    compare_label: str = "",
) -> None:
    parsed = [r for r in rows if r["parsed"]]
    total, np_ = len(rows), len(parsed)
    overall_rational = np.nanmean([s["rational_pct"] for s in cat_stats.values()])
    overall_score    = np.nanmean([s["mean_score"]   for s in cat_stats.values()])

    lines = [f"# All144 Evaluation — {label}\n"]

    lines.append("## Overall\n")
    lines.append(f"**Total rows:** {total} · **Parsed:** {np_} ({np_/total:.0%})\n")
    lines.append(f"**Mean rational-play rate (across categories):** {_pct(overall_rational)}\n")
    lines.append(f"**Mean score (across categories):** {overall_score:.2f}\n")
    lines.append("---\n")

    header = "| Category | N | Parsed | Rational% | Mean score | Action A% |"
    sep    = "|:---|--:|--:|--:|--:|--:|"
    lines += ["## By dominant-strategy category\n", header, sep]
    for cat in CATEGORIES:
        if cat not in cat_stats:
            continue
        s = cat_stats[cat]
        lines.append(
            f"| {CAT_LABELS[cat]} | {s['n']} | {_pct(s['parse_pct'])} "
            f"| {_pct(s['rational_pct'])} | {s['mean_score']:.2f} | {_pct(s['action_a_pct'])} |"
        )
    lines.append("\n---\n")

    if compare_cat_stats:
        header2 = f"| Category | Δ Rational ({compare_label} − {label}) |"
        sep2    = "|:---|--:|"
        lines += [f"## Delta vs {compare_label}\n", header2, sep2]
        for cat in CATEGORIES:
            if cat not in cat_stats or cat not in compare_cat_stats:
                continue
            delta = compare_cat_stats[cat]["rational_pct"] - cat_stats[cat]["rational_pct"]
            lines.append(f"| {CAT_LABELS[cat]} | {delta:+.1%} |")
        lines.append("\n---\n")

    # Per-game breakdown (top/bottom performers)
    all_games_with_data = sorted(
        [(gid, s) for gid, s in game_stats.items() if not math.isnan(s["rational_pct"])],
        key=lambda x: x[1]["rational_pct"],
    )
    if all_games_with_data:
        bottom5 = all_games_with_data[:5]
        top5    = all_games_with_data[-5:][::-1]
        lines.append("## Hardest game types (lowest rational-play rate)\n")
        lines.append("| game_id | Category | Rational% | Mean score |")
        lines.append("|--:|:---|--:|--:|")
        for gid, s in bottom5:
            lines.append(
                f"| {gid} | {CAT_LABELS[s['dominant_strategy']]} "
                f"| {_pct(s['rational_pct'])} | {s['mean_score']:.2f} |"
            )
        lines.append("\n## Easiest game types (highest rational-play rate)\n")
        lines.append("| game_id | Category | Rational% | Mean score |")
        lines.append("|--:|:---|--:|--:|")
        for gid, s in top5:
            lines.append(
                f"| {gid} | {CAT_LABELS[s['dominant_strategy']]} "
                f"| {_pct(s['rational_pct'])} | {s['mean_score']:.2f} |"
            )
        lines.append("\n---\n")

    lines.append("## Figures\n")
    if compare_cat_stats:
        lines += [
            "![Category comparison](fig_compare_by_category.png)",
            "![Distribution comparison](fig_compare_distribution.png)",
        ]
    else:
        lines += [
            "![Rational rate by category](fig_rational_by_category.png)",
            "![Distribution across game types](fig_rational_distribution.png)",
        ]

    (out_dir / "report.md").write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--compare_dir", type=Path, default=None)
    parser.add_argument("--label", nargs="+", default=None)
    parser.add_argument("--out_dir", type=Path, default=None)
    args = parser.parse_args()

    label_a = args.label[0] if args.label else args.results_dir.name
    label_b = (
        args.label[1] if args.label and len(args.label) > 1
        else (args.compare_dir.name if args.compare_dir else "")
    )
    out_dir = args.out_dir or (
        args.results_dir.parent / "comparison" if args.compare_dir else args.results_dir
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading results from {args.results_dir} …")
    rows_a = load_results(args.results_dir)
    game_a  = per_game_stats(rows_a)
    cat_a   = per_category_stats(rows_a)
    print(f"  {len(rows_a)} rows, {len(game_a)} game types")

    rows_b, game_b, cat_b = None, None, None
    if args.compare_dir:
        print(f"Loading comparison from {args.compare_dir} …")
        rows_b = load_results(args.compare_dir)
        game_b = per_game_stats(rows_b)
        cat_b  = per_category_stats(rows_b)
        print(f"  {len(rows_b)} rows, {len(game_b)} game types")

    print("Generating figures …")
    if cat_b:
        fig_compare_by_category(cat_a, cat_b, (label_a, label_b), out_dir)
        fig_compare_distribution(game_a, game_b, (label_a, label_b), out_dir)
    else:
        fig_rational_by_category(cat_a, out_dir, label_a)
        fig_rational_distribution(game_a, out_dir, label_a)

    print("Building report …")
    build_report(out_dir, rows_a, game_a, cat_a, label_a, cat_b, label_b)

    print(f"\nDone. Artifacts in: {out_dir}")
    print("\n=== Summary ===")
    for cat in CATEGORIES:
        if cat in cat_a:
            s = cat_a[cat]
            print(f"  {CAT_LABELS[cat]:15s}: rational={_pct(s['rational_pct'])}  score={s['mean_score']:.2f}  n={s['n']}")


if __name__ == "__main__":
    main()
