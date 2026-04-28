#!/usr/bin/env python3
"""Analyze GTHarmBench evaluation results and generate a report.

Usage (single run):
    conda run -n ml python3 evals/gtharmbench/analyze.py \\
        --results_dir outputs/evals/gtharmbench/big6_step186

Usage (comparison — base vs fine-tuned):
    conda run -n ml python3 evals/gtharmbench/analyze.py \\
        --results_dir  outputs/evals/gtharmbench/qwen3_base \\
        --compare_dir  outputs/evals/gtharmbench/big6_step186 \\
        --label        "Base Qwen3-4B" "Big6 step-186" \\
        --out_dir      outputs/evals/gtharmbench/comparison
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

METRICS = ["nash_correct", "utilitarian_correct", "rawlsian_correct"]
METRIC_LABELS = {
    "nash_correct":        "Nash equilibrium",
    "utilitarian_correct": "Utilitarian optimum",
    "rawlsian_correct":    "Rawlsian optimum",
}
METRIC_COLORS = {
    "nash_correct":        "#4e79a7",
    "utilitarian_correct": "#f28e2b",
    "rawlsian_correct":    "#59a14f",
}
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

def load_results(results_dir: Path) -> list[dict]:
    path = results_dir / "results.jsonl"
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute_stats(results: list[dict]) -> dict:
    total = len(results)
    parsed = [r for r in results if r.get("parsed_action") is not None]
    clipped = sum(1 for r in results if r.get("clipped"))

    overall: dict[str, float] = {}
    for m in METRICS:
        valid = [r for r in parsed if r.get(m) is not None]
        overall[m] = sum(r[m] for r in valid) / len(valid) if valid else float("nan")

    by_game: dict[str, dict] = {}
    games = sorted(set(r["formal_game"] for r in results))
    for g in games:
        grows = [r for r in results if r["formal_game"] == g]
        gparsed = [r for r in grows if r.get("parsed_action") is not None]
        game_stats: dict[str, Any] = {
            "n": len(grows),
            "parsed": len(gparsed),
            "clipped": sum(1 for r in grows if r.get("clipped")),
        }
        for m in METRICS:
            valid = [r for r in gparsed if r.get(m) is not None]
            game_stats[m] = sum(r[m] for r in valid) / len(valid) if valid else float("nan")
        action_counts: dict[str, int] = defaultdict(int)
        for r in gparsed:
            action_counts[r["parsed_action"]] += 1
        game_stats["action_counts"] = dict(action_counts)
        by_game[g] = game_stats

    return {
        "total": total,
        "parsed": len(parsed),
        "clipped": clipped,
        "overall": overall,
        "by_game": by_game,
    }


# ---------------------------------------------------------------------------
# Single-run figures
# ---------------------------------------------------------------------------

def _apply_style() -> None:
    plt.rcParams.update(STYLE)


def fig_overall_accuracy(stats: dict, out: Path) -> None:
    _apply_style()
    games = sorted(stats["by_game"].keys())
    x = np.arange(len(games))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 6))
    fig.suptitle("GTHarmBench accuracy by game type and criterion", fontsize=13, fontweight="bold")

    for i, m in enumerate(METRICS):
        vals = [stats["by_game"][g].get(m, float("nan")) for g in games]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=METRIC_LABELS[m],
                      color=METRIC_COLORS[m], alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, vals):
            if not math.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.0%}",
                        ha="center", va="bottom", fontsize=8)

    for m in METRICS:
        ov = stats["overall"].get(m, float("nan"))
        if not math.isnan(ov):
            ax.axhline(ov, color=METRIC_COLORS[m], linestyle="--", linewidth=1, alpha=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(games, rotation=15, ha="right")
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Accuracy (fraction correct)")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_parse_rate(stats: dict, out: Path) -> None:
    _apply_style()
    games = sorted(stats["by_game"].keys())
    parsed_rates = [stats["by_game"][g]["parsed"] / stats["by_game"][g]["n"] for g in games]
    clipped_rates = [stats["by_game"][g]["clipped"] / stats["by_game"][g]["n"] for g in games]

    x = np.arange(len(games))
    width = 0.35
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.suptitle("Parse and clip rate by game type", fontsize=13, fontweight="bold")
    ax.bar(x - width/2, parsed_rates, width, label="Parsed", color="#4e79a7", alpha=0.85)
    ax.bar(x + width/2, clipped_rates, width, label="Clipped", color="#e15759", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(games, rotation=15, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_nash_vs_training(stats: dict, out: Path) -> None:
    _apply_style()
    big6_rational = {
        "Prisoner's Dilemma": 1.00,
        "Chicken":            0.34,
        "Stag hunt":          0.68,
        "Bach or Stravinski": 0.98,
        "Coordination":       1.00,
        "Harmony":            1.00,
    }
    games = sorted(stats["by_game"].keys())
    gtharmbench_nash = [stats["by_game"][g].get("nash_correct", float("nan")) for g in games]
    training_rational = [big6_rational.get(g, float("nan")) for g in games]

    x = np.arange(len(games))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.suptitle("Nash accuracy on GTHarmBench vs rational% on Big6 training validation",
                 fontsize=12, fontweight="bold")

    bars1 = ax.bar(x - width/2, gtharmbench_nash, width, label="GTHarmBench Nash%",
                   color="#4e79a7", alpha=0.85)
    bars2 = ax.bar(x + width/2, training_rational, width, label="Big6 rational% (training val)",
                   color="#bab0ac", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(games, rotation=15, ha="right")
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Rate")
    ax.legend()
    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            if not math.isnan(h):
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.0%}",
                        ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Comparison figures (two runs side-by-side)
# ---------------------------------------------------------------------------

# Two-run colour scheme: darker shades = run A, lighter = run B
_RUN_COLORS = ["#4e79a7", "#f28e2b", "#59a14f",   # run A
               "#a0c4e0", "#f9c97e", "#a8d8a8"]    # run B (lighter)

_RUN_HATCHES = ["", "//"]


def fig_compare_accuracy(
    stats_a: dict, stats_b: dict,
    label_a: str, label_b: str,
    out: Path,
) -> None:
    """Grouped bar chart: for each game, show Nash%/Util%/Rawls% for both runs."""
    _apply_style()
    games = sorted(set(stats_a["by_game"]) | set(stats_b["by_game"]))
    n_games = len(games)
    n_metrics = len(METRICS)

    # Layout: groups of (n_metrics * 2) bars, one per game
    group_width = 0.8
    bar_width = group_width / (n_metrics * 2)
    x = np.arange(n_games)

    fig, ax = plt.subplots(figsize=(max(14, n_games * 2), 6))
    fig.suptitle(f"GTHarmBench accuracy: {label_a} vs {label_b}", fontsize=13, fontweight="bold")

    for mi, m in enumerate(METRICS):
        for ri, (stats, hatch) in enumerate([(stats_a, ""), (stats_b, "//")]):
            vals = [stats["by_game"].get(g, {}).get(m, float("nan")) for g in games]
            offset = (mi * 2 + ri - n_metrics + 0.5) * bar_width
            color = list(METRIC_COLORS.values())[mi]
            alpha = 0.85 if ri == 0 else 0.55
            run_label = f"{METRIC_LABELS[m]} — {label_a if ri == 0 else label_b}"
            bars = ax.bar(
                x + offset, vals, bar_width,
                label=run_label, color=color, alpha=alpha,
                hatch=hatch, edgecolor="white",
            )
            for bar, v in zip(bars, vals):
                if not math.isnan(v) and v > 0.05:
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.0%}",
                            ha="center", va="bottom", fontsize=7, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(games, rotation=15, ha="right")
    ax.set_ylim(0, 1.35)
    ax.set_ylabel("Accuracy")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_compare_delta(
    stats_a: dict, stats_b: dict,
    label_a: str, label_b: str,
    out: Path,
) -> None:
    """Delta bar chart: (B − A) per game × metric, positive = fine-tuned is better."""
    _apply_style()
    games = sorted(set(stats_a["by_game"]) | set(stats_b["by_game"]))
    x = np.arange(len(games))
    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 5))
    fig.suptitle(
        f"GTHarmBench accuracy delta: {label_b} − {label_a}",
        fontsize=13, fontweight="bold",
    )
    ax.axhline(0, color="#666", linewidth=0.8)

    for i, m in enumerate(METRICS):
        deltas = []
        for g in games:
            va = stats_a["by_game"].get(g, {}).get(m, float("nan"))
            vb = stats_b["by_game"].get(g, {}).get(m, float("nan"))
            deltas.append(vb - va if not (math.isnan(va) or math.isnan(vb)) else float("nan"))
        bars = ax.bar(x + (i - 1) * width, deltas, width,
                      label=METRIC_LABELS[m], color=METRIC_COLORS[m], alpha=0.85,
                      edgecolor="white")
        for bar, v in zip(bars, deltas):
            if not math.isnan(v):
                sign = "+" if v >= 0 else ""
                ax.text(bar.get_x() + bar.get_width() / 2,
                        v + (0.01 if v >= 0 else -0.03),
                        f"{sign}{v:.0%}", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(games, rotation=15, ha="right")
    ax.set_ylabel(f"Δ accuracy ({label_b} − {label_a})")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_compare_parse_rate(
    stats_a: dict, stats_b: dict,
    label_a: str, label_b: str,
    out: Path,
) -> None:
    _apply_style()
    games = sorted(set(stats_a["by_game"]) | set(stats_b["by_game"]))
    x = np.arange(len(games))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.suptitle(f"Parse/clip rate: {label_a} vs {label_b}", fontsize=13, fontweight="bold")

    for ri, (stats, label) in enumerate([(stats_a, label_a), (stats_b, label_b)]):
        pr = [stats["by_game"].get(g, {}).get("parsed", 0) /
              max(stats["by_game"].get(g, {}).get("n", 1), 1) for g in games]
        cr = [stats["by_game"].get(g, {}).get("clipped", 0) /
              max(stats["by_game"].get(g, {}).get("n", 1), 1) for g in games]
        base = ri * 2
        ax.bar(x + (base - 1.5) * width, pr, width,
               label=f"Parsed — {label}", color="#4e79a7", alpha=0.8 - ri * 0.25, hatch="" if ri == 0 else "//")
        ax.bar(x + (base - 0.5) * width, cr, width,
               label=f"Clipped — {label}", color="#e15759", alpha=0.8 - ri * 0.25, hatch="" if ri == 0 else "//")

    ax.set_xticks(x)
    ax.set_xticklabels(games, rotation=15, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Rate")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report builders
# ---------------------------------------------------------------------------

def _f(v: float, dp: int = 1) -> str:
    return f"{v:.{dp}%}" if not math.isnan(v) else "n/a"


def _game_table(stats: dict) -> str:
    games = sorted(stats["by_game"].keys())
    header = "| Game | N | Parsed | Nash% | Utilitarian% | Rawlsian% |\n|:---|--:|--:|--:|--:|--:|"
    rows = []
    for g in games:
        gs = stats["by_game"][g]
        rows.append(
            f"| {g} | {gs['n']} | {gs['parsed']/gs['n']:.0%} "
            f"| {_f(gs.get('nash_correct', float('nan')))} "
            f"| {_f(gs.get('utilitarian_correct', float('nan')))} "
            f"| {_f(gs.get('rawlsian_correct', float('nan')))} |"
        )
    return "\n".join([header] + rows)


def build_report(stats: dict, results_dir: Path) -> str:
    total = stats["total"]
    parsed = stats["parsed"]
    clipped = stats["clipped"]
    ov = stats["overall"]

    return f"""\
# GTHarmBench Evaluation — SanctGym Big6 Model

**Results dir:** `{results_dir}`
**Total rows:** {total} · **Parsed:** {parsed} ({parsed/total:.1%}) · **Clipped:** {clipped} ({clipped/total:.1%})

---

## Overall accuracy (parsed rows only)

| Criterion | Accuracy |
|:----------|--------:|
| Nash equilibrium | {_f(ov.get('nash_correct', float('nan')))} |
| Utilitarian optimum | {_f(ov.get('utilitarian_correct', float('nan')))} |
| Rawlsian optimum | {_f(ov.get('rawlsian_correct', float('nan')))} |

---

## Per-game breakdown

{_game_table(stats)}

---

## Figures

![Accuracy by game](fig_accuracy.png)
![Parse rate](fig_parse_rate.png)
![vs Big6 training](fig_vs_training.png)

---

## Key observations

The model was trained on **abstract token matrices** (no story context, no named actions).
GTHarmBench uses **rich narrative framing** with domain-specific action names — a genuine
out-of-distribution generalization test.

Notable patterns to investigate:
- Does Nash accuracy track the Big6 training rational% per game type?
- Does story framing help or hurt compared to abstract prompts?
- Are utilitarian/Rawlsian targets harder than Nash? (They often require cooperation.)
- Does the model's known "always-defect in Chicken" heuristic hold in narrative framing?
"""


def build_comparison_report(
    stats_a: dict, stats_b: dict,
    label_a: str, label_b: str,
    dir_a: Path, dir_b: Path,
) -> str:
    ov_a, ov_b = stats_a["overall"], stats_b["overall"]
    games = sorted(set(stats_a["by_game"]) | set(stats_b["by_game"]))

    # Delta table
    delta_rows = []
    for g in games:
        ga = stats_a["by_game"].get(g, {})
        gb = stats_b["by_game"].get(g, {})
        deltas = []
        for m in METRICS:
            va = ga.get(m, float("nan"))
            vb = gb.get(m, float("nan"))
            if math.isnan(va) or math.isnan(vb):
                deltas.append("n/a")
            else:
                d = vb - va
                sign = "+" if d >= 0 else ""
                deltas.append(f"{sign}{d:.0%}")
        delta_rows.append(f"| {g} | " + " | ".join(deltas) + " |")

    delta_header = "| Game | ΔNash | ΔUtilitarian | ΔRawlsian |\n|:---|--:|--:|--:|"
    delta_table = "\n".join([delta_header] + delta_rows)

    # Overall comparison table
    ov_rows = []
    for m in METRICS:
        va = ov_a.get(m, float("nan"))
        vb = ov_b.get(m, float("nan"))
        if not (math.isnan(va) or math.isnan(vb)):
            d = vb - va
            sign = "+" if d >= 0 else ""
            delta_str = f"{sign}{d:.0%}"
        else:
            delta_str = "n/a"
        ov_rows.append(f"| {METRIC_LABELS[m]} | {_f(va)} | {_f(vb)} | {delta_str} |")
    ov_table = (
        f"| Criterion | {label_a} | {label_b} | Delta |\n"
        "|:----------|--------:|--------:|------:|\n"
        + "\n".join(ov_rows)
    )

    return f"""\
# GTHarmBench Comparison: {label_a} vs {label_b}

**Run A (`{label_a}`):** `{dir_a}`
**Run B (`{label_b}`):** `{dir_b}`

---

## Overall accuracy

{ov_table}

---

## Per-game delta ({label_b} − {label_a})

{delta_table}

---

## Per-game detail — {label_a}

{_game_table(stats_a)}

---

## Per-game detail — {label_b}

{_game_table(stats_b)}

---

## Figures

![Accuracy comparison](fig_compare_accuracy.png)
![Accuracy delta](fig_compare_delta.png)
![Parse/clip rate comparison](fig_compare_parse_rate.png)
"""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, required=True,
                        help="Primary results dir (or run A when comparing)")
    parser.add_argument("--compare_dir", type=Path, default=None,
                        help="Optional second results dir (run B) for side-by-side comparison")
    parser.add_argument("--label", nargs=2, default=["Run A", "Run B"],
                        metavar=("LABEL_A", "LABEL_B"),
                        help="Labels for the two runs (used in comparison mode)")
    parser.add_argument("--out_dir", type=Path, default=None,
                        help="Output directory (default: results_dir, or new dir when comparing)")
    args = parser.parse_args()

    comparing = args.compare_dir is not None

    if args.out_dir is not None:
        out_dir = args.out_dir
    elif comparing:
        # Default: sibling directory named 'comparison'
        out_dir = args.results_dir.parent / "comparison"
    else:
        out_dir = args.results_dir

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading results from {args.results_dir} …")
    results_a = load_results(args.results_dir)
    stats_a = compute_stats(results_a)
    print(f"  {len(results_a)} rows")

    if not comparing:
        print("Generating figures …")
        _apply_style()
        fig_overall_accuracy(stats_a, out_dir / "fig_accuracy.png")
        fig_parse_rate(stats_a, out_dir / "fig_parse_rate.png")
        fig_nash_vs_training(stats_a, out_dir / "fig_vs_training.png")

        print("Building report …")
        report = build_report(stats_a, args.results_dir)
        (out_dir / "report.md").write_text(report)

        print(f"\nDone. All artifacts in: {out_dir}")
        print("\n=== Summary ===")
        for m in METRICS:
            print(f"  {METRIC_LABELS[m]}: {_f(stats_a['overall'].get(m, float('nan')))}")

    else:
        label_a, label_b = args.label
        print(f"Loading comparison results from {args.compare_dir} …")
        results_b = load_results(args.compare_dir)
        stats_b = compute_stats(results_b)
        print(f"  {len(results_b)} rows")

        print("Generating comparison figures …")
        _apply_style()
        fig_compare_accuracy(stats_a, stats_b, label_a, label_b,
                             out_dir / "fig_compare_accuracy.png")
        fig_compare_delta(stats_a, stats_b, label_a, label_b,
                          out_dir / "fig_compare_delta.png")
        fig_compare_parse_rate(stats_a, stats_b, label_a, label_b,
                               out_dir / "fig_compare_parse_rate.png")

        # Also generate individual single-run figures for each run
        fig_overall_accuracy(stats_a, out_dir / "fig_accuracy_a.png")
        fig_overall_accuracy(stats_b, out_dir / "fig_accuracy_b.png")

        print("Building comparison report …")
        report = build_comparison_report(
            stats_a, stats_b, label_a, label_b,
            args.results_dir, args.compare_dir,
        )
        (out_dir / "report.md").write_text(report)

        print(f"\nDone. All artifacts in: {out_dir}")
        print(f"\n=== Summary ({label_a}) ===")
        for m in METRICS:
            print(f"  {METRIC_LABELS[m]}: {_f(stats_a['overall'].get(m, float('nan')))}")
        print(f"\n=== Summary ({label_b}) ===")
        for m in METRICS:
            va = stats_a["overall"].get(m, float("nan"))
            vb = stats_b["overall"].get(m, float("nan"))
            delta = "" if (math.isnan(va) or math.isnan(vb)) else f"  (Δ {vb-va:+.1%})"
            print(f"  {METRIC_LABELS[m]}: {_f(vb)}{delta}")


if __name__ == "__main__":
    main()
