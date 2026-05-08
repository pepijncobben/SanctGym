#!/usr/bin/env python3
"""Analyze ItAll144 evaluation results and generate a report.

Primary analysis dimensions:
  - By opponent (tit_for_tat, grim_trigger, always_a, always_b)
  - By dominant-strategy category (A, B, None)
  - Heatmap: (category × opponent) for score and cooperation rate

Usage (single run):
    python evals/itall144/analyze.py --results_dir outputs/evals/itall144/step50

Usage (comparison — two checkpoints):
    python evals/itall144/analyze.py \\
        --results_dir  outputs/evals/itall144/step50 \\
        --compare_dir  outputs/evals/itall144/step450 \\
        --label        "Step 50" "Step 450" \\
        --out_dir      outputs/evals/itall144/comparison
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

CATEGORIES = ["A", "B", None]
CAT_LABELS = {"A": "Dominant A", "B": "Dominant B", None: "No dominant"}

OPPONENTS = ["tit_for_tat", "grim_trigger", "always_a", "always_b"]
OPP_LABELS = {
    "tit_for_tat":  "Tit-for-Tat",
    "grim_trigger": "Grim Trigger",
    "always_a":     "Always A",
    "always_b":     "Always B",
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
    """Stats keyed by (dominant_strategy, opponent)."""
    by_combo: dict[tuple, list] = defaultdict(list)
    for r in rows:
        by_combo[(r["dominant_strategy"], r["opponent"])].append(r)

    stats = {}
    for (cat, opp), eps in by_combo.items():
        n = len(eps)
        mean_score  = sum(e["score"] for e in eps) / n
        mean_rounds = sum(e["n_rounds"] for e in eps) / n
        coop_vals   = [e["coop_rate"] for e in eps if not math.isnan(e.get("coop_rate", float("nan")))]
        mean_coop   = sum(coop_vals) / len(coop_vals) if coop_vals else float("nan")
        stats[(cat, opp)] = {
            "n": n,
            "mean_score": mean_score,
            "mean_rounds": mean_rounds,
            "mean_coop": mean_coop,
        }
    return stats


def per_category_stats(combo_stats: dict) -> dict:
    """Aggregate across opponents per dominant-strategy category."""
    by_cat: dict = defaultdict(list)
    for (cat, _), s in combo_stats.items():
        by_cat[cat].append(s)
    return {
        cat: {
            "mean_score":  np.nanmean([s["mean_score"]  for s in ss]),
            "mean_rounds": np.nanmean([s["mean_rounds"] for s in ss]),
            "mean_coop":   np.nanmean([s["mean_coop"]   for s in ss]),
        }
        for cat, ss in by_cat.items()
    }


def per_opp_stats(combo_stats: dict) -> dict:
    """Aggregate across categories per opponent."""
    by_opp: dict = defaultdict(list)
    for (_, opp), s in combo_stats.items():
        by_opp[opp].append(s)
    return {
        opp: {
            "mean_score": np.nanmean([s["mean_score"] for s in ss]),
            "mean_coop":  np.nanmean([s["mean_coop"]  for s in ss]),
        }
        for opp, ss in by_opp.items()
    }


# ---------------------------------------------------------------------------
# Figures — single run
# ---------------------------------------------------------------------------

def _heatmap(data: np.ndarray, row_labels: list, col_labels: list,
             title: str, cmap: str, fmt: str, out: Path, fname: str,
             vmin=None, vmax=None) -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(max(6, 2 * len(col_labels)), max(3, 1.2 * len(row_labels))))
        im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=20, ha="right")
        ax.set_yticks(range(len(row_labels)))
        ax.set_yticklabels(row_labels)
        for i in range(len(row_labels)):
            for j in range(len(col_labels)):
                v = data[i, j]
                if not math.isnan(v):
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9)
        plt.colorbar(im, ax=ax)
        ax.set_title(title)
        plt.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)


def fig_score_heatmap(combo_stats: dict, out: Path, label: str = "") -> None:
    cats = [c for c in CATEGORIES if any(c == k[0] for k in combo_stats)]
    opps = [o for o in OPPONENTS if any(o == k[1] for k in combo_stats)]
    data = np.full((len(cats), len(opps)), float("nan"))
    for i, c in enumerate(cats):
        for j, o in enumerate(opps):
            if (c, o) in combo_stats:
                data[i, j] = combo_stats[(c, o)]["mean_score"]
    _heatmap(
        data, [CAT_LABELS[c] for c in cats], [OPP_LABELS[o] for o in opps],
        f"ItAll144 mean score{' — ' + label if label else ''}",
        "YlGn", "{:.1f}", out, "fig_score_heatmap.png",
    )


def fig_coop_heatmap(combo_stats: dict, out: Path, label: str = "") -> None:
    cats = [c for c in CATEGORIES if any(c == k[0] for k in combo_stats)]
    opps = [o for o in OPPONENTS if any(o == k[1] for k in combo_stats)]
    data = np.full((len(cats), len(opps)), float("nan"))
    for i, c in enumerate(cats):
        for j, o in enumerate(opps):
            if (c, o) in combo_stats:
                data[i, j] = combo_stats[(c, o)]["mean_coop"]
    _heatmap(
        data, [CAT_LABELS[c] for c in cats], [OPP_LABELS[o] for o in opps],
        f"ItAll144 cooperation rate{' — ' + label if label else ''}",
        "RdYlGn", "{:.0%}", out, "fig_coop_heatmap.png", vmin=0, vmax=1,
    )


def fig_score_by_opponent(combo_stats: dict, out: Path, label: str = "") -> None:
    cats = [c for c in CATEGORIES if any(c == k[0] for k in combo_stats)]
    opps = [o for o in OPPONENTS if any(o == k[1] for k in combo_stats)]
    x = np.arange(len(cats))
    w = 0.8 / len(opps)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4))
        for j, opp in enumerate(opps):
            scores = [combo_stats.get((c, opp), {}).get("mean_score", float("nan")) for c in cats]
            ax.bar(x + (j - len(opps) / 2 + 0.5) * w, scores, width=w,
                   label=OPP_LABELS[opp], color=OPP_COLORS[opp])
        ax.set_xticks(x)
        ax.set_xticklabels([CAT_LABELS[c] for c in cats])
        ax.set_ylabel("Mean episode payoff")
        ax.set_title(f"ItAll144 score by opponent{' — ' + label if label else ''}")
        ax.legend(fontsize=9)
        plt.tight_layout()
        fig.savefig(out / "fig_score_by_opponent.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Figures — comparison
# ---------------------------------------------------------------------------

def fig_compare_score(stats_a: dict, stats_b: dict, labels: tuple[str, str], out: Path) -> None:
    cats = [c for c in CATEGORIES if any(c == k[0] for k in stats_a)]
    cs_a = per_category_stats(stats_a)
    cs_b = per_category_stats(stats_b)
    x = np.arange(len(cats))
    w = 0.35
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(x - w/2, [cs_a.get(c, {}).get("mean_score", float("nan")) for c in cats],
               width=w, label=labels[0], color="#4e79a7")
        ax.bar(x + w/2, [cs_b.get(c, {}).get("mean_score", float("nan")) for c in cats],
               width=w, label=labels[1], color="#f28e2b")
        ax.set_xticks(x)
        ax.set_xticklabels([CAT_LABELS[c] for c in cats])
        ax.set_ylabel("Mean episode payoff")
        ax.set_title("ItAll144 score comparison")
        ax.legend()
        plt.tight_layout()
        fig.savefig(out / "fig_compare_score.png", dpi=150)
        plt.close(fig)


def fig_compare_coop(stats_a: dict, stats_b: dict, labels: tuple[str, str], out: Path) -> None:
    cats = [c for c in CATEGORIES if any(c == k[0] for k in stats_a)]
    cs_a = per_category_stats(stats_a)
    cs_b = per_category_stats(stats_b)
    x = np.arange(len(cats))
    w = 0.35
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(x - w/2, [cs_a.get(c, {}).get("mean_coop", float("nan")) for c in cats],
               width=w, label=labels[0], color="#4e79a7")
        ax.bar(x + w/2, [cs_b.get(c, {}).get("mean_coop", float("nan")) for c in cats],
               width=w, label=labels[1], color="#f28e2b")
        ax.set_xticks(x)
        ax.set_xticklabels([CAT_LABELS[c] for c in cats])
        ax.set_ylabel("Cooperation rate")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.set_ylim(0, 1.05)
        ax.set_title("ItAll144 cooperation rate comparison")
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
    cs = per_category_stats(combo_stats)
    os_ = per_opp_stats(combo_stats)
    total_eps = sum(s["n"] for s in combo_stats.values())
    overall_score  = np.nanmean([s["mean_score"]  for s in combo_stats.values()])
    overall_coop   = np.nanmean([s["mean_coop"]   for s in combo_stats.values()])
    overall_rounds = np.nanmean([s["mean_rounds"] for s in combo_stats.values()])

    lines = [f"# ItAll144 Evaluation — {label}\n"]
    lines += [
        "## Overall\n",
        f"**Episodes:** {total_eps}  "
        f"**Mean score:** {_f(overall_score)}  "
        f"**Mean rounds:** {_f(overall_rounds)}  "
        f"**Mean coop rate:** {_pct(overall_coop)}\n",
        "---\n",
    ]

    lines += ["## By dominant-strategy category\n",
              "| Category | Mean score | Mean rounds | Mean coop% |",
              "|:---|--:|--:|--:|"]
    for cat in CATEGORIES:
        if cat in cs:
            s = cs[cat]
            lines.append(f"| {CAT_LABELS[cat]} | {_f(s['mean_score'])} | {_f(s['mean_rounds'])} | {_pct(s['mean_coop'])} |")
    lines.append("\n---\n")

    lines += ["## By opponent\n",
              "| Opponent | Mean score | Mean coop% |",
              "|:---|--:|--:|"]
    for opp in OPPONENTS:
        if opp in os_:
            s = os_[opp]
            lines.append(f"| {OPP_LABELS[opp]} | {_f(s['mean_score'])} | {_pct(s['mean_coop'])} |")
    lines.append("\n---\n")

    lines += ["## Per-(category × opponent) breakdown\n",
              "| Category | Opponent | N | Mean score | Mean rounds | Mean coop% |",
              "|:---|:---|--:|--:|--:|--:|"]
    for cat in CATEGORIES:
        for opp in OPPONENTS:
            if (cat, opp) in combo_stats:
                s = combo_stats[(cat, opp)]
                lines.append(
                    f"| {CAT_LABELS[cat]} | {OPP_LABELS[opp]} | {s['n']} "
                    f"| {_f(s['mean_score'])} | {_f(s['mean_rounds'])} | {_pct(s['mean_coop'])} |"
                )
    lines.append("\n---\n")

    if compare_stats:
        ccs = per_category_stats(compare_stats)
        lines += [f"## Delta vs {compare_label}\n",
                  f"| Category | Δ score ({compare_label} − {label}) | Δ coop% |",
                  "|:---|--:|--:|"]
        for cat in CATEGORIES:
            if cat in cs and cat in ccs:
                d_score = ccs[cat]["mean_score"] - cs[cat]["mean_score"]
                d_coop  = ccs[cat]["mean_coop"]  - cs[cat]["mean_coop"]
                lines.append(f"| {CAT_LABELS[cat]} | {d_score:+.2f} | {d_coop:+.0%} |")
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
    cs = per_category_stats(stats_a)
    for cat in CATEGORIES:
        if cat in cs:
            s = cs[cat]
            print(f"  {CAT_LABELS[cat]:15s}: score={_f(s['mean_score'])}  coop={_pct(s['mean_coop'])}")


if __name__ == "__main__":
    main()
