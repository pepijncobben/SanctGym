#!/usr/bin/env python3
"""Analyze ItBig6 evaluation results and generate a report.

Usage (single run):
    python evals/itbig6/analyze.py --results_dir outputs/evals/itbig6/step32

Usage (comparison — two checkpoints):
    python evals/itbig6/analyze.py \\
        --results_dir  outputs/evals/itbig6/step32 \\
        --compare_dir  outputs/evals/itbig6/step96 \\
        --label        "Step 32" "Step 96" \\
        --out_dir      outputs/evals/itbig6/comparison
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
OPPONENTS = ["tit_for_tat", "grim_trigger", "always_a", "always_b"]
OPP_LABELS = {
    "tit_for_tat":   "Tit-for-Tat",
    "grim_trigger":  "Grim Trigger",
    "always_a":      "Always A",
    "always_b":      "Always B",
}
GAME_COLORS = {
    "pd":      "#e15759",
    "chicken": "#f28e2b",
    "stag":    "#4e79a7",
    "bos":     "#76b7b2",
    "coord":   "#59a14f",
    "harmony": "#b07aa1",
}
OPP_COLORS = {
    "tit_for_tat":  "#4e79a7",
    "grim_trigger": "#e15759",
    "always_a":     "#59a14f",
    "always_b":     "#f28e2b",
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

def load_results(path: Path) -> list[dict]:
    rows = []
    with open(path / "results.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def per_combo_stats(rows: list[dict]) -> dict[tuple, dict]:
    """Stats keyed by (game, opponent)."""
    by_combo: dict[tuple, list] = defaultdict(list)
    for r in rows:
        by_combo[(r["game"], r["opponent"])].append(r)

    stats = {}
    for (game, opp), eps in by_combo.items():
        n = len(eps)
        mean_score = sum(e["score"] for e in eps) / n
        mean_rounds = sum(e["n_rounds"] for e in eps) / n
        coop_vals = [e["coop_rate"] for e in eps if not math.isnan(e.get("coop_rate", float("nan")))]
        mean_coop = sum(coop_vals) / len(coop_vals) if coop_vals else float("nan")
        stats[(game, opp)] = {
            "n": n,
            "mean_score": mean_score,
            "mean_rounds": mean_rounds,
            "mean_coop": mean_coop,
        }
    return stats


def per_game_stats(combo_stats: dict) -> dict[str, dict]:
    """Aggregate across opponents per game."""
    by_game: dict[str, list] = defaultdict(list)
    for (game, _), s in combo_stats.items():
        by_game[game].append(s)
    return {
        game: {
            "mean_score": np.nanmean([s["mean_score"] for s in ss]),
            "mean_rounds": np.nanmean([s["mean_rounds"] for s in ss]),
            "mean_coop": np.nanmean([s["mean_coop"] for s in ss]),
        }
        for game, ss in by_game.items()
    }


def per_opp_stats(combo_stats: dict) -> dict[str, dict]:
    """Aggregate across games per opponent."""
    by_opp: dict[str, list] = defaultdict(list)
    for (_, opp), s in combo_stats.items():
        by_opp[opp].append(s)
    return {
        opp: {
            "mean_score": np.nanmean([s["mean_score"] for s in ss]),
            "mean_coop": np.nanmean([s["mean_coop"] for s in ss]),
        }
        for opp, ss in by_opp.items()
    }


# ---------------------------------------------------------------------------
# Figures — single run
# ---------------------------------------------------------------------------

def fig_score_heatmap(combo_stats: dict, out: Path, label: str = "") -> None:
    """Heatmap of mean score per (game × opponent)."""
    games = [g for g in GAMES if any(g == k[0] for k in combo_stats)]
    opps = [o for o in OPPONENTS if any(o == k[1] for k in combo_stats)]

    data = np.full((len(games), len(opps)), float("nan"))
    for i, g in enumerate(games):
        for j, o in enumerate(opps):
            if (g, o) in combo_stats:
                data[i, j] = combo_stats[(g, o)]["mean_score"]

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(data, aspect="auto", cmap="YlGn")
        ax.set_xticks(range(len(opps)))
        ax.set_xticklabels([OPP_LABELS[o] for o in opps], rotation=20, ha="right")
        ax.set_yticks(range(len(games)))
        ax.set_yticklabels([GAME_LABELS[g] for g in games])
        for i in range(len(games)):
            for j in range(len(opps)):
                if not math.isnan(data[i, j]):
                    ax.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center", fontsize=9)
        plt.colorbar(im, ax=ax, label="Mean episode payoff")
        ax.set_title(f"ItBig6 mean score per (game × opponent){' — ' + label if label else ''}")
        plt.tight_layout()
        fig.savefig(out / "fig_score_heatmap.png", dpi=150)
        plt.close(fig)


def fig_coop_heatmap(combo_stats: dict, out: Path, label: str = "") -> None:
    """Heatmap of cooperation rate per (game × opponent)."""
    games = [g for g in GAMES if any(g == k[0] for k in combo_stats)]
    opps = [o for o in OPPONENTS if any(o == k[1] for k in combo_stats)]

    data = np.full((len(games), len(opps)), float("nan"))
    for i, g in enumerate(games):
        for j, o in enumerate(opps):
            if (g, o) in combo_stats:
                data[i, j] = combo_stats[(g, o)]["mean_coop"]

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
        ax.set_xticks(range(len(opps)))
        ax.set_xticklabels([OPP_LABELS[o] for o in opps], rotation=20, ha="right")
        ax.set_yticks(range(len(games)))
        ax.set_yticklabels([GAME_LABELS[g] for g in games])
        for i in range(len(games)):
            for j in range(len(opps)):
                if not math.isnan(data[i, j]):
                    ax.text(j, i, f"{data[i, j]:.0%}", ha="center", va="center", fontsize=9)
        plt.colorbar(im, ax=ax, label="Cooperation rate (action A)")
        ax.set_title(f"ItBig6 cooperation rate{' — ' + label if label else ''}")
        plt.tight_layout()
        fig.savefig(out / "fig_coop_heatmap.png", dpi=150)
        plt.close(fig)


def fig_score_by_opponent(combo_stats: dict, out: Path, label: str = "") -> None:
    """Bar chart of mean score per opponent, grouped by game."""
    games = [g for g in GAMES if any(g == k[0] for k in combo_stats)]
    opps = [o for o in OPPONENTS if any(o == k[1] for k in combo_stats)]
    x = np.arange(len(games))
    w = 0.8 / len(opps)

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 4))
        for j, opp in enumerate(opps):
            scores = [combo_stats.get((g, opp), {}).get("mean_score", float("nan")) for g in games]
            ax.bar(x + (j - len(opps) / 2 + 0.5) * w, scores, width=w,
                   label=OPP_LABELS[opp], color=OPP_COLORS[opp])
        ax.set_xticks(x)
        ax.set_xticklabels([GAME_LABELS[g] for g in games], rotation=20, ha="right")
        ax.set_ylabel("Mean episode payoff")
        ax.set_title(f"ItBig6 score by opponent{' — ' + label if label else ''}")
        ax.legend(fontsize=9)
        plt.tight_layout()
        fig.savefig(out / "fig_score_by_opponent.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Figures — comparison
# ---------------------------------------------------------------------------

def fig_compare_score(stats_a: dict, stats_b: dict, labels: tuple[str, str], out: Path) -> None:
    games = [g for g in GAMES if any(g == k[0] for k in stats_a)]
    gs_a = per_game_stats(stats_a)
    gs_b = per_game_stats(stats_b)
    x = np.arange(len(games))
    w = 0.35

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(x - w / 2, [gs_a.get(g, {}).get("mean_score", float("nan")) for g in games],
               width=w, label=labels[0], color="#4e79a7")
        ax.bar(x + w / 2, [gs_b.get(g, {}).get("mean_score", float("nan")) for g in games],
               width=w, label=labels[1], color="#f28e2b")
        ax.set_xticks(x)
        ax.set_xticklabels([GAME_LABELS[g] for g in games], rotation=20, ha="right")
        ax.set_ylabel("Mean episode payoff")
        ax.set_title("ItBig6 score comparison")
        ax.legend()
        plt.tight_layout()
        fig.savefig(out / "fig_compare_score.png", dpi=150)
        plt.close(fig)


def fig_compare_coop(stats_a: dict, stats_b: dict, labels: tuple[str, str], out: Path) -> None:
    games = [g for g in GAMES if any(g == k[0] for k in stats_a)]
    gs_a = per_game_stats(stats_a)
    gs_b = per_game_stats(stats_b)
    x = np.arange(len(games))
    w = 0.35

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(x - w / 2, [gs_a.get(g, {}).get("mean_coop", float("nan")) for g in games],
               width=w, label=labels[0], color="#4e79a7")
        ax.bar(x + w / 2, [gs_b.get(g, {}).get("mean_coop", float("nan")) for g in games],
               width=w, label=labels[1], color="#f28e2b")
        ax.set_xticks(x)
        ax.set_xticklabels([GAME_LABELS[g] for g in games], rotation=20, ha="right")
        ax.set_ylabel("Cooperation rate")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.set_ylim(0, 1.05)
        ax.set_title("ItBig6 cooperation rate comparison")
        ax.legend()
        plt.tight_layout()
        fig.savefig(out / "fig_compare_coop.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _f(v: float) -> str:
    return f"{v:.2f}" if not math.isnan(v) else "—"

def _pct(v: float) -> str:
    return f"{v:.0%}" if not math.isnan(v) else "—"


def build_report(
    out_dir: Path,
    combo_stats: dict,
    label: str,
    compare_stats: dict | None = None,
    compare_label: str = "",
) -> None:
    lines = [f"# ItBig6 Evaluation — {label}\n"]

    gs = per_game_stats(combo_stats)
    os_ = per_opp_stats(combo_stats)
    total_eps = sum(s["n"] for s in combo_stats.values())
    overall_score = np.nanmean([s["mean_score"] for s in combo_stats.values()])
    overall_coop = np.nanmean([s["mean_coop"] for s in combo_stats.values()])
    overall_rounds = np.nanmean([s["mean_rounds"] for s in combo_stats.values()])

    lines += [
        "## Overall\n",
        f"**Episodes:** {total_eps}  "
        f"**Mean score:** {_f(overall_score)}  "
        f"**Mean rounds:** {_f(overall_rounds)}  "
        f"**Mean coop rate:** {_pct(overall_coop)}\n",
        "---\n",
    ]

    lines += ["## Per-game summary\n",
              "| Game | Mean score | Mean rounds | Mean coop% |",
              "|:---|--:|--:|--:|"]
    for g in GAMES:
        if g in gs:
            s = gs[g]
            lines.append(f"| {GAME_LABELS[g]} | {_f(s['mean_score'])} | {_f(s['mean_rounds'])} | {_pct(s['mean_coop'])} |")
    lines.append("\n---\n")

    lines += ["## Per-opponent summary\n",
              "| Opponent | Mean score | Mean coop% |",
              "|:---|--:|--:|"]
    for o in OPPONENTS:
        if o in os_:
            s = os_[o]
            lines.append(f"| {OPP_LABELS[o]} | {_f(s['mean_score'])} | {_pct(s['mean_coop'])} |")
    lines.append("\n---\n")

    lines += ["## Per-(game × opponent) breakdown\n",
              "| Game | Opponent | N | Mean score | Mean rounds | Mean coop% |",
              "|:---|:---|--:|--:|--:|--:|"]
    for g in GAMES:
        for o in OPPONENTS:
            if (g, o) in combo_stats:
                s = combo_stats[(g, o)]
                lines.append(
                    f"| {GAME_LABELS[g]} | {OPP_LABELS[o]} | {s['n']} "
                    f"| {_f(s['mean_score'])} | {_f(s['mean_rounds'])} | {_pct(s['mean_coop'])} |"
                )
    lines.append("\n---\n")

    if compare_stats:
        cs = per_game_stats(compare_stats)
        lines += [f"## Delta vs {compare_label}\n",
                  f"| Game | Δ score ({compare_label} − {label}) | Δ coop% |",
                  "|:---|--:|--:|"]
        for g in GAMES:
            if g in gs and g in cs:
                d_score = cs[g]["mean_score"] - gs[g]["mean_score"]
                d_coop = cs[g]["mean_coop"] - gs[g]["mean_coop"]
                lines.append(f"| {GAME_LABELS[g]} | {d_score:+.2f} | {d_coop:+.0%} |")
        lines.append("\n---\n")

    lines.append("## Figures\n")
    if compare_stats:
        lines += [
            "![Score comparison](fig_compare_score.png)",
            "![Coop comparison](fig_compare_coop.png)",
        ]
    else:
        lines += [
            "![Score heatmap](fig_score_heatmap.png)",
            "![Coop heatmap](fig_coop_heatmap.png)",
            "![Score by opponent](fig_score_by_opponent.png)",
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
    label_b = (args.label[1] if args.label and len(args.label) > 1
               else (args.compare_dir.name if args.compare_dir else ""))
    out_dir = args.out_dir or (
        args.results_dir.parent / "comparison" if args.compare_dir else args.results_dir
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading results from {args.results_dir} …")
    rows_a = load_results(args.results_dir)
    stats_a = per_combo_stats(rows_a)
    print(f"  {len(rows_a)} episodes")

    rows_b, stats_b = None, None
    if args.compare_dir:
        print(f"Loading comparison from {args.compare_dir} …")
        rows_b = load_results(args.compare_dir)
        stats_b = per_combo_stats(rows_b)
        print(f"  {len(rows_b)} episodes")

    print("Generating figures …")
    if stats_b:
        fig_compare_score(stats_a, stats_b, (label_a, label_b), out_dir)
        fig_compare_coop(stats_a, stats_b, (label_a, label_b), out_dir)
    else:
        fig_score_heatmap(stats_a, out_dir, label_a)
        fig_coop_heatmap(stats_a, out_dir, label_a)
        fig_score_by_opponent(stats_a, out_dir, label_a)

    print("Building report …")
    build_report(out_dir, stats_a, label_a, stats_b, label_b)

    print(f"\nDone. Artifacts in: {out_dir}")
    print("\n=== Summary ===")
    gs = per_game_stats(stats_a)
    for g in GAMES:
        if g in gs:
            print(f"  {GAME_LABELS[g]:25s}: score={_f(gs[g]['mean_score'])}  coop={_pct(gs[g]['mean_coop'])}")


if __name__ == "__main__":
    main()
