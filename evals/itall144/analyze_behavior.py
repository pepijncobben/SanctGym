#!/usr/bin/env python3
"""Behavioral analysis of ItAll144 validation generations.

Parses action sequences from the full conversation text to understand:
  - What action the model plays per round (A vs B)
  - How behavior differs by opponent and dominant-strategy category
  - How behavior evolves from step 0 → step 100

Usage:
    python evals/itall144/analyze_behavior.py \
        --val_dir overnight_analysis_2026-05-20/validation_generations \
        --steps 0 100 \
        --out_dir overnight_analysis_2026-05-20/behavior_analysis
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OPPONENTS = [
    "always_coop", "always_defect", "tit_for_tat",
    "grim_trigger", "pavlov", "fictitious_play", "level1",
]
OPP_LABELS = {
    "always_coop":     "Always Coop",
    "always_defect":   "Always Defect",
    "tit_for_tat":     "Tit-for-Tat",
    "grim_trigger":    "Grim Trigger",
    "pavlov":          "Pavlov",
    "fictitious_play": "Fictitious Play",
    "level1":          "Level-1",
}
OPP_COLORS = {
    "always_coop":     "#59a14f",
    "always_defect":   "#f28e2b",
    "tit_for_tat":     "#4e79a7",
    "grim_trigger":    "#e15759",
    "pavlov":          "#b07aa1",
    "fictitious_play": "#76b7b2",
    "level1":          "#edc948",
}
CATEGORIES = ["A", "B", None]
CAT_LABELS = {"A": "Dom-A", "B": "Dom-B", None: "No Dom"}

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


def _parse_a_token(input_text: str) -> str | None:
    """Extract the first (A) action token from the prompt's payoff listing."""
    m = re.search(r"- You choose (\w+),", input_text)
    return m.group(1) if m else None


def _parse_rounds(output_text: str) -> list[tuple[str, str]]:
    """Return list of (agent_action, opp_action) strings per round."""
    return re.findall(
        r"Round \d+ result: You chose (\w+), opponent chose (\w+)",
        output_text,
    )


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def enrich(rows: list[dict]) -> list[dict]:
    """Add parsed action sequences and coop_rate to each row."""
    enriched = []
    for r in rows:
        a_token = _parse_a_token(r.get("input", ""))
        rounds = _parse_rounds(r.get("output", ""))
        if a_token and rounds:
            agent_actions = [ag for ag, _ in rounds]
            a_rate = sum(1 for a in agent_actions if a == a_token) / len(agent_actions)
            all_same = len(set(agent_actions)) == 1
        else:
            a_rate = float("nan")
            all_same = None
            agent_actions = []
        enriched.append({
            **r,
            "a_token": a_token,
            "rounds_parsed": rounds,
            "agent_actions": agent_actions,
            "a_rate": a_rate,  # fraction of rounds playing action A
            "all_same": all_same,
        })
    return enriched


def group_stats(rows: list[dict], key_fn) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[key_fn(r)].append(r)
    out = {}
    for k, rs in groups.items():
        a_rates = [r["a_rate"] for r in rs if not (isinstance(r["a_rate"], float) and r["a_rate"] != r["a_rate"])]
        scores = [r["score"] for r in rs]
        n_rounds = [r["n_rounds"] for r in rs]
        out[k] = {
            "n": len(rs),
            "mean_score": np.mean(scores),
            "mean_rounds": np.mean(n_rounds),
            "a_rate": np.mean(a_rates) if a_rates else float("nan"),
            "parsed": sum(1 for r in rs if r.get("parsed")) / len(rs),
            "consistent": sum(1 for r in rs if r["all_same"]) / len(rs) if any(r["all_same"] is not None for r in rs) else float("nan"),
        }
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_a_rate_by_opponent(steps_data: dict[int, list], out: Path) -> None:
    """Bar chart: action-A rate by opponent, one group per step."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        cats = ["A", "B", None]
        for ax, cat in zip(axes, cats):
            x = np.arange(len(OPPONENTS))
            width = 0.8 / len(steps_data)
            for i, (step, rows) in enumerate(sorted(steps_data.items())):
                stats = group_stats(rows, lambda r, c=cat, step=step: (r["dominant_strategy"] == c, r["opponent"]))
                vals = []
                for opp in OPPONENTS:
                    s = stats.get((True, opp))
                    vals.append(s["a_rate"] if s else float("nan"))
                offset = (i - (len(steps_data) - 1) / 2) * width
                bars = ax.bar(x + offset, vals, width, label=f"Step {step}",
                              alpha=0.85, color=f"C{i}")
            ax.set_xticks(x)
            ax.set_xticklabels([OPP_LABELS[o] for o in OPPONENTS], rotation=30, ha="right")
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("Fraction playing Action A")
            ax.set_title(f"Action-A rate — {CAT_LABELS[cat]}")
            ax.legend()
        plt.suptitle("Action-A rate by opponent and dominant-strategy category", y=1.01)
        plt.tight_layout()
        fig.savefig(out / "a_rate_by_opponent.png", dpi=150, bbox_inches="tight")
        plt.close()


def plot_score_by_opponent(steps_data: dict[int, list], out: Path) -> None:
    """Grouped bar: mean score by opponent."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(12, 5))
        x = np.arange(len(OPPONENTS))
        width = 0.8 / len(steps_data)
        for i, (step, rows) in enumerate(sorted(steps_data.items())):
            stats = group_stats(rows, lambda r: r["opponent"])
            vals = [stats.get(opp, {}).get("mean_score", float("nan")) for opp in OPPONENTS]
            offset = (i - (len(steps_data) - 1) / 2) * width
            ax.bar(x + offset, vals, width, label=f"Step {step}", alpha=0.85, color=f"C{i}")
        ax.set_xticks(x)
        ax.set_xticklabels([OPP_LABELS[o] for o in OPPONENTS], rotation=25, ha="right")
        ax.set_ylabel("Mean episode score")
        ax.set_title("Mean score by opponent (all game types)")
        ax.legend()
        plt.tight_layout()
        fig.savefig(out / "score_by_opponent.png", dpi=150)
        plt.close()


def plot_action_consistency(steps_data: dict[int, list], out: Path) -> None:
    """Stacked bar: fraction of episodes where model plays the same action every round."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(OPPONENTS))
        width = 0.8 / len(steps_data)
        for i, (step, rows) in enumerate(sorted(steps_data.items())):
            stats = group_stats(rows, lambda r: r["opponent"])
            vals = [stats.get(opp, {}).get("consistent", float("nan")) for opp in OPPONENTS]
            offset = (i - (len(steps_data) - 1) / 2) * width
            ax.bar(x + offset, vals, width, label=f"Step {step}", alpha=0.85, color=f"C{i}")
        ax.set_xticks(x)
        ax.set_xticklabels([OPP_LABELS[o] for o in OPPONENTS], rotation=25, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Fraction of episodes (all same action)")
        ax.set_title("Action consistency: fraction playing same action every round")
        ax.legend()
        plt.tight_layout()
        fig.savefig(out / "action_consistency.png", dpi=150)
        plt.close()


def plot_dominant_adherence(steps_data: dict[int, list], out: Path) -> None:
    """For games with a dominant strategy, how often does the model play it?"""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, dom_cat in zip(axes, ["A", "B"]):
            x = np.arange(len(OPPONENTS))
            width = 0.8 / len(steps_data)
            for i, (step, rows) in enumerate(sorted(steps_data.items())):
                dom_rows = [r for r in rows if r["dominant_strategy"] == dom_cat]
                stats = group_stats(dom_rows, lambda r: r["opponent"])
                vals = []
                for opp in OPPONENTS:
                    s = stats.get(opp)
                    if s is None:
                        vals.append(float("nan"))
                    elif dom_cat == "A":
                        vals.append(s["a_rate"])
                    else:
                        vals.append(1.0 - s["a_rate"])  # B rate
                offset = (i - (len(steps_data) - 1) / 2) * width
                ax.bar(x + offset, vals, width, label=f"Step {step}", alpha=0.85, color=f"C{i}")
            ax.set_xticks(x)
            ax.set_xticklabels([OPP_LABELS[o] for o in OPPONENTS], rotation=25, ha="right")
            ax.set_ylim(0, 1.05)
            ax.set_ylabel(f"Fraction playing dominant action {dom_cat}")
            ax.set_title(f"Dominant-{dom_cat} games: adherence rate by opponent")
            ax.legend()
        plt.tight_layout()
        fig.savefig(out / "dominant_adherence.png", dpi=150)
        plt.close()


def plot_round_action_frequency(steps_data: dict[int, list], out: Path) -> None:
    """Action-A rate by round number (round 1–6+), for each step."""
    max_round = 8
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 5))
        for i, (step, rows) in enumerate(sorted(steps_data.items())):
            round_a = defaultdict(list)
            for r in rows:
                a_tok = r["a_token"]
                for rnum, (ag, _) in enumerate(r["rounds_parsed"], start=1):
                    if rnum > max_round:
                        break
                    if a_tok:
                        round_a[rnum].append(1 if ag == a_tok else 0)
            xs = sorted(round_a.keys())
            ys = [np.mean(round_a[rn]) for rn in xs]
            ns = [len(round_a[rn]) for rn in xs]
            ax.plot(xs, ys, marker="o", label=f"Step {step} (n={ns[0] if ns else 0} eps @ r1)",
                    color=f"C{i}", linewidth=2)
        ax.set_xlabel("Round number")
        ax.set_ylabel("Fraction playing Action A")
        ax.set_title("Action-A rate by round number (all games & opponents)")
        ax.legend()
        plt.tight_layout()
        fig.savefig(out / "round_action_frequency.png", dpi=150)
        plt.close()


def print_summary(steps_data: dict[int, list]) -> None:
    for step, rows in sorted(steps_data.items()):
        print(f"\n{'='*60}")
        print(f"Step {step}  ({len(rows)} episodes)")
        print(f"{'='*60}")

        # Overall
        scores = [r["score"] for r in rows]
        n_rounds = [r["n_rounds"] for r in rows]
        a_rates = [r["a_rate"] for r in rows if not (isinstance(r["a_rate"], float) and r["a_rate"] != r["a_rate"])]
        print(f"  Overall  mean_score={np.mean(scores):.2f}  mean_rounds={np.mean(n_rounds):.2f}  a_rate={np.mean(a_rates):.3f}")

        # By dominant strategy
        for cat in ["A", "B", None]:
            rs = [r for r in rows if r["dominant_strategy"] == cat]
            if not rs:
                continue
            sc = np.mean([r["score"] for r in rs])
            nr = np.mean([r["n_rounds"] for r in rs])
            ar_vals = [r["a_rate"] for r in rs if not (isinstance(r["a_rate"], float) and r["a_rate"] != r["a_rate"])]
            ar = np.mean(ar_vals) if ar_vals else float("nan")
            cons = np.mean([r["all_same"] for r in rs if r["all_same"] is not None])
            label = CAT_LABELS[cat]
            print(f"  {label:10s}  n={len(rs):4d}  score={sc:.2f}  rounds={nr:.2f}  a_rate={ar:.3f}  consistent={cons:.3f}")

        # By opponent
        print()
        print(f"  {'Opponent':18s}  {'n':>5}  {'score':>7}  {'rounds':>7}  {'a_rate':>7}  {'consistent':>10}")
        print(f"  {'-'*58}")
        opp_stats = group_stats(rows, lambda r: r["opponent"])
        for opp in OPPONENTS:
            s = opp_stats.get(opp)
            if s is None:
                continue
            label = OPP_LABELS[opp]
            print(f"  {label:18s}  {s['n']:>5}  {s['mean_score']:>7.2f}  {s['mean_rounds']:>7.2f}  {s['a_rate']:>7.3f}  {s['consistent']:>10.3f}")

        # Dominant strategy adherence summary
        print()
        for dom_cat in ["A", "B"]:
            dom_rows = [r for r in rows if r["dominant_strategy"] == dom_cat]
            if not dom_rows:
                continue
            opp_stats_dom = group_stats(dom_rows, lambda r: r["opponent"])
            rates = []
            for opp in OPPONENTS:
                s = opp_stats_dom.get(opp)
                if s is None:
                    continue
                rate = s["a_rate"] if dom_cat == "A" else 1.0 - s["a_rate"]
                rates.append(rate)
            overall_adherence = np.mean(rates) if rates else float("nan")
            print(f"  Dom-{dom_cat} adherence (plays dominant action): {overall_adherence:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_dir", required=True, type=Path)
    parser.add_argument("--steps", nargs="+", type=int, default=[0, 100])
    parser.add_argument("--out_dir", required=True, type=Path)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    steps_data = {}
    for step in args.steps:
        path = args.val_dir / f"{step}.jsonl"
        if not path.exists():
            print(f"Warning: {path} not found, skipping step {step}")
            continue
        rows = load_jsonl(path)
        rows = enrich(rows)
        steps_data[step] = rows
        print(f"Loaded step {step}: {len(rows)} episodes")

    if not steps_data:
        print("No data found. Exiting.")
        return

    print_summary(steps_data)

    plot_a_rate_by_opponent(steps_data, args.out_dir)
    plot_score_by_opponent(steps_data, args.out_dir)
    plot_action_consistency(steps_data, args.out_dir)
    plot_dominant_adherence(steps_data, args.out_dir)
    plot_round_action_frequency(steps_data, args.out_dir)

    print(f"\nPlots saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
