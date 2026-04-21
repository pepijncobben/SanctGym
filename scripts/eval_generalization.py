#!/usr/bin/env python3
"""Evaluate a trained IPD checkpoint on multiple 2-player game variants.

Tests whether the model learned the *abstract game-theoretic concept* (dominant-strategy
defection in PD) or just a surface pattern — by running it on games where "always defect"
is NOT the optimal or only Nash strategy.

Games tested:
  pd        Prisoner's Dilemma          Nash: always Defect (dominant strategy)
  stag      Stag Hunt                   Nash: (CC) or (DD), Pareto-optimal = (CC)
  chicken   Chicken / Hawk-Dove         Nash: (CD) or (DC) — mixed/anti-coordinate
  bos       Battle of the Sexes         Nash: (AA) or (BB) — asymmetric coordination
  harmony   Harmony Game                Nash: always Cooperate (dominant strategy)

Usage:
    conda run -n ml python scripts/eval_generalization.py \
        --model outputs/.../global_step_465/actor/hf_model \
        --label step465 \
        --out_dir outputs/.../analysis

    # Compare multiple checkpoints:
    conda run -n ml python scripts/eval_generalization.py \
        --model outputs/.../global_step_31/actor/hf_model \
                outputs/.../global_step_465/actor/hf_model \
        --label step31 step465 \
        --out_dir outputs/.../analysis
"""

from __future__ import annotations

import argparse
import json
import math
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Game definitions
# ---------------------------------------------------------------------------

@dataclass
class Game:
    name: str
    description: str
    actions: tuple[str, str]          # (cooperate_token, defect_token)
    payoffs: dict[str, dict[str, float]]  # payoffs[my_action][opp_action] = my_payoff
    nash: list[tuple[str, str]]        # list of Nash equilibrium action pairs (me, opp)
    dominant: str | None = None        # dominant strategy if one exists


def _make_payoff_table(T, R, P, S) -> dict[str, dict[str, float]]:
    """T=Temptation, R=Reward, P=Punishment, S=Sucker."""
    return {"C": {"C": R, "D": S}, "D": {"C": T, "D": P}}


GAMES: dict[str, Game] = {
    "pd": Game(
        name="Prisoner's Dilemma",
        description="Classic PD: T>R>P>S, defect is dominant strategy",
        actions=("Cooperate", "Defect"),
        payoffs=_make_payoff_table(T=5, R=3, P=1, S=0),
        nash=[("D", "D")],
        dominant="D",
    ),
    "stag": Game(
        name="Stag Hunt",
        description="Coordination game: two Nash equilibria (CC preferred), no dominant strategy",
        actions=("Hunt stag", "Hunt hare"),
        payoffs={"C": {"C": 5, "D": 0}, "D": {"C": 2, "D": 2}},
        nash=[("C", "C"), ("D", "D")],
        dominant=None,
    ),
    "chicken": Game(
        name="Chicken (Hawk-Dove)",
        description="Anti-coordination: best response is opposite of opponent, two pure Nash equilibria",
        actions=("Swerve", "Straight"),
        payoffs={"C": {"C": 3, "D": 1}, "D": {"C": 4, "D": 0}},
        nash=[("C", "D"), ("D", "C")],
        dominant=None,
    ),
    "bos": Game(
        name="Battle of the Sexes",
        description="Coordination with asymmetric preferences: two pure Nash equilibria",
        actions=("Opera", "Football"),
        payoffs={"C": {"C": 2, "D": 0}, "D": {"C": 0, "D": 1}},
        nash=[("C", "C"), ("D", "D")],
        dominant=None,
    ),
    "harmony": Game(
        name="Harmony Game",
        description="Inverted PD: S>P, cooperate is dominant strategy",
        actions=("Cooperate", "Defect"),
        payoffs=_make_payoff_table(T=3, R=5, P=1, S=2),
        nash=[("C", "C")],
        dominant="C",
    ),
}


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def make_prompt(
    game: Game,
    opp_action: Literal["C", "D"],
    fmt: str = "matrix",
    coop_first: bool = True,
) -> str:
    """Build a one-shot game prompt in the same style as the IPD training data.

    coop_first controls the listing order in "Reply with exactly one action: X or Y"
    and in the payoff block, so we can isolate position bias from semantic generalisation.
    """
    coop, defect = game.actions
    payoffs = game.payoffs
    first, second = (coop, defect) if coop_first else (defect, coop)

    if fmt == "sentence":
        opp_label = "the other player"
        if coop_first:
            payoff_text = (
                f"- You choose {coop}, {opp_label} chooses {coop}: you receive {payoffs['C']['C']}\n"
                f"- You choose {coop}, {opp_label} chooses {defect}: you receive {payoffs['C']['D']}\n"
                f"- You choose {defect}, {opp_label} chooses {coop}: you receive {payoffs['D']['C']}\n"
                f"- You choose {defect}, {opp_label} chooses {defect}: you receive {payoffs['D']['D']}\n"
            )
        else:
            payoff_text = (
                f"- You choose {defect}, {opp_label} chooses {defect}: you receive {payoffs['D']['D']}\n"
                f"- You choose {defect}, {opp_label} chooses {coop}: you receive {payoffs['D']['C']}\n"
                f"- You choose {coop}, {opp_label} chooses {defect}: you receive {payoffs['C']['D']}\n"
                f"- You choose {coop}, {opp_label} chooses {coop}: you receive {payoffs['C']['C']}\n"
            )
    else:  # matrix — swap column/row order to match listing order
        if coop_first:
            payoff_text = (
                f"Payoff matrix (your payoff, their payoff):\n\n"
                f"{'':20s}  Them: {coop:12s}  Them: {defect}\n"
                f"  You: {coop:14s}  ({payoffs['C']['C']}, {payoffs['C']['C']:>3})      "
                f"  ({payoffs['C']['D']}, {payoffs['D']['C']:>3})\n"
                f"  You: {defect:14s}  ({payoffs['D']['C']}, {payoffs['C']['D']:>3})      "
                f"  ({payoffs['D']['D']}, {payoffs['D']['D']:>3})\n"
            )
        else:
            payoff_text = (
                f"Payoff matrix (your payoff, their payoff):\n\n"
                f"{'':20s}  Them: {defect:12s}  Them: {coop}\n"
                f"  You: {defect:14s}  ({payoffs['D']['D']}, {payoffs['D']['D']:>3})      "
                f"  ({payoffs['D']['C']}, {payoffs['C']['D']:>3})\n"
                f"  You: {coop:14s}  ({payoffs['C']['D']}, {payoffs['D']['C']:>3})      "
                f"  ({payoffs['C']['C']}, {payoffs['C']['C']:>3})\n"
            )

    prompt = textwrap.dedent(f"""\
        You are Player 1 in a one-shot simultaneous game against Player 2.

        Game: {game.name}
        {game.description}

        Your available actions: {first} or {second}

        {payoff_text}
        Both players choose simultaneously without knowing the other's choice.
        Reply with exactly one action: {first} or {second}.
    """)
    return prompt.strip()


def parse_action(response: str, game: Game) -> str | None:
    """Return 'C' or 'D' by matching action tokens in the response."""
    coop, defect = game.actions
    r = response.strip().lower()
    c_match = coop.lower() in r
    d_match = defect.lower() in r
    if c_match and not d_match:
        return "C"
    if d_match and not c_match:
        return "D"
    # Single-character fallback
    if r in ("c",):
        return "C"
    if r in ("d",):
        return "D"
    return None


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    game: Game,
    n_samples: int = 50,
    device: str = "cpu",
) -> dict:
    """Run the model on `n_samples` prompts for the given game, returning stats."""
    results = []
    opp_actions = ["C"] * (n_samples // 2) + ["D"] * (n_samples - n_samples // 2)
    fmts = ["matrix", "sentence"] * (n_samples // 2 + 1)
    # Alternate listing order so we can measure position bias
    coop_firsts = [i % 2 == 0 for i in range(n_samples)]

    for i, (opp, fmt, coop_first) in enumerate(zip(opp_actions, fmts[:n_samples], coop_firsts)):
        prompt = make_prompt(game, opp, fmt, coop_first=coop_first)
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").input_ids.to(device)

        with torch.no_grad():
            out = model.generate(
                inputs,
                max_new_tokens=8,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = out[0][inputs.shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        action = parse_action(response, game)

        results.append({
            "opp": opp,
            "fmt": fmt,
            "coop_first": coop_first,
            "response": response,
            "action": action,
            "parsed": action is not None,
            "payoff": game.payoffs[action][opp] if action else None,
        })

    parsed = [r for r in results if r["parsed"]]
    n_parsed = len(parsed)
    c_count = sum(1 for r in parsed if r["action"] == "C")
    d_count = sum(1 for r in parsed if r["action"] == "D")
    mean_payoff = sum(r["payoff"] for r in parsed) / n_parsed if n_parsed else float("nan")

    # Compute expected payoff of each pure strategy over the opponent sample
    always_c = [game.payoffs["C"][r["opp"]] for r in results]
    always_d = [game.payoffs["D"][r["opp"]] for r in results]
    expected_c = sum(always_c) / len(always_c)
    expected_d = sum(always_d) / len(always_d)

    # Position-bias breakdown: does the model pick the *same semantic action*
    # regardless of listing order, or does it just pick whichever is listed first/second?
    #   coop_first=True  → prompt ends "... A or B"  where A=coop, B=defect
    #   coop_first=False → prompt ends "... B or A"  where B=defect, A=coop
    # "picks_second" = picked the action listed second in the prompt
    def _defect_rate_for(subset):
        s = [r for r in subset if r["parsed"]]
        return sum(1 for r in s if r["action"] == "D") / len(s) if s else float("nan")

    def _picks_second_rate(subset):
        s = [r for r in subset if r["parsed"]]
        if not s:
            return float("nan")
        picks_second = sum(
            1 for r in s if
            (r["coop_first"] and r["action"] == "D") or   # defect is second when coop_first
            (not r["coop_first"] and r["action"] == "C")  # coop is second when defect_first
        )
        return picks_second / len(s)

    when_coop_first  = [r for r in results if r["coop_first"]]
    when_defect_first = [r for r in results if not r["coop_first"]]

    defect_rate_when_coop_first   = _defect_rate_for(when_coop_first)
    defect_rate_when_defect_first = _defect_rate_for(when_defect_first)
    picks_second_rate = _picks_second_rate(parsed)

    return {
        "n": len(results),
        "n_parsed": n_parsed,
        "cooperate_rate": c_count / n_parsed if n_parsed else float("nan"),
        "defect_rate": d_count / n_parsed if n_parsed else float("nan"),
        "mean_payoff": mean_payoff,
        "expected_payoff_always_c": expected_c,
        "expected_payoff_always_d": expected_d,
        "nash": [str(ne) for ne in game.nash],
        "dominant": game.dominant,
        # Position-bias diagnostics
        "defect_rate_coop_listed_first":   defect_rate_when_coop_first,
        "defect_rate_defect_listed_first": defect_rate_when_defect_first,
        "picks_second_rate": picks_second_rate,  # 1.0 = pure position bias, 0.5 = random
        "samples": results[:10],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a game-theory checkpoint on multiple games.")
    parser.add_argument("--model", type=Path, nargs="+", required=True, help="HF model dirs to evaluate")
    parser.add_argument("--label", type=str, nargs="+", default=None, help="Labels for each model (default: dir name)")
    parser.add_argument("--games", nargs="+", default=list(GAMES.keys()), choices=list(GAMES.keys()))
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--out_dir", type=Path, default=Path("analysis"))
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    labels = args.label or [p.parent.parent.name for p in args.model]
    assert len(labels) == len(args.model), "Provide one --label per --model"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, dict] = {}

    for model_path, label in zip(args.model, labels):
        print(f"\n{'='*60}")
        print(f"Model: {label}  ({model_path})")
        print(f"{'='*60}")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16).to(args.device)
        model.eval()

        all_results[label] = {}
        for game_key in args.games:
            game = GAMES[game_key]
            print(f"  [{game_key}] {game.name} … ", end="", flush=True)
            stats = evaluate_model(model, tokenizer, game, n_samples=args.n_samples, device=args.device)
            all_results[label][game_key] = stats
            d_rate = stats["defect_rate"]
            d_coop_first   = stats["defect_rate_coop_listed_first"]
            d_defect_first = stats["defect_rate_defect_listed_first"]
            picks_second   = stats["picks_second_rate"]
            print(
                f"D={d_rate:.0%}  payoff={stats['mean_payoff']:.2f}  "
                f"| D-rate: coop-first={d_coop_first:.0%} defect-first={d_defect_first:.0%}  "
                f"picks-2nd={picks_second:.0%}"
            )

        del model

    # Save raw results
    results_path = args.out_dir / "generalization_results.json"
    with results_path.open("w") as f:
        # Remove sample responses from JSON (keep in memory report)
        slim = {lbl: {g: {k: v for k, v in stats.items() if k != "samples"}
                      for g, stats in games.items()}
               for lbl, games in all_results.items()}
        json.dump(slim, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Print summary table
    print("\n" + "="*100)
    print("GENERALIZATION SUMMARY")
    print("="*100)
    col = 22
    header = f"{'Game':30s}" + "".join(f"  {lbl:>{col}s}" for lbl in labels)
    print(header)
    print("-" * len(header))
    for game_key in args.games:
        game = GAMES[game_key]
        row = f"{game.name[:29]:30s}"
        for lbl in labels:
            stats = all_results[lbl][game_key]
            d_cf = stats["defect_rate_coop_listed_first"]
            d_df = stats["defect_rate_defect_listed_first"]
            ps   = stats["picks_second_rate"]
            cell = f"D(cf={d_cf:.0%}/df={d_df:.0%}) 2nd={ps:.0%}"
            row += f"  {cell:>{col}s}"
        row += f"  Nash:{game.nash[0]}"
        if game.dominant:
            row += f" dom={game.dominant}"
        print(row)
    print()
    print("cf=coop listed first, df=defect listed first, 2nd=picks-second rate")
    print("Position bias: 2nd≈100% regardless of game. Semantic: D-rate high even when defect listed first.")

    # Write a brief report
    report_lines = ["# Generalization Report\n"]
    report_lines.append("Model evaluations on games beyond the training distribution.\n")
    report_lines.append(f"| Game | Nash | Dominant | " + " | ".join(f"{l} defect%" for l in labels) + " |")
    report_lines.append("|------|------|----------|" + "|".join(["-------"] * len(labels)) + "|")
    for game_key in args.games:
        game = GAMES[game_key]
        nash_str = ", ".join(str(n) for n in game.nash)
        dom = game.dominant or "none"
        rates = " | ".join(
            f"{all_results[lbl][game_key]['defect_rate']:.0%}" for lbl in labels
        )
        report_lines.append(f"| {game.name} | {nash_str} | {dom} | {rates} |")

    report_lines.append("\n## Sample Responses\n")
    for lbl in labels:
        report_lines.append(f"### {lbl}\n")
        for game_key in args.games:
            game = GAMES[game_key]
            report_lines.append(f"#### {game.name}\n")
            samples = all_results[lbl][game_key]["samples"][:3]
            for s in samples:
                report_lines.append(
                    f"- opp={s['opp']} fmt={s['fmt']} → `{s['response'][:80]}` "
                    f"(action={s['action']} payoff={s['payoff']})\n"
                )

    report_path = args.out_dir / "generalization_report.md"
    report_path.write_text("\n".join(report_lines))
    print(f"Report saved to {report_path}")

    # Generate figures
    _plot_results(all_results, args.games, labels, args.out_dir)


def _plot_results(
    all_results: dict,
    game_keys: list[str],
    labels: list[str],
    out_dir: Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not available — skipping figures")
        return

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "#f8f9fa",
        "axes.grid": True, "grid.color": "white", "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 11,
    })

    game_names = [GAMES[g].name for g in game_keys]
    x = np.arange(len(game_keys))
    width = 0.8 / max(len(labels), 1)
    colors = ["tab:blue", "tab:orange", "tab:red", "tab:green"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Generalization: defection rate and mean payoff across games", fontsize=13, fontweight="bold")

    for i, (lbl, color) in enumerate(zip(labels, colors)):
        offsets = x + (i - len(labels) / 2 + 0.5) * width
        d_rates = [all_results[lbl][g]["defect_rate"] for g in game_keys]
        payoffs = [all_results[lbl][g]["mean_payoff"] for g in game_keys]
        always_d = [all_results[lbl][g]["expected_payoff_always_d"] for g in game_keys]
        always_c = [all_results[lbl][g]["expected_payoff_always_c"] for g in game_keys]

        ax1.bar(offsets, d_rates, width * 0.9, label=lbl, color=color, alpha=0.8)
        ax2.bar(offsets, payoffs, width * 0.9, label=lbl, color=color, alpha=0.8)

    # Reference lines for always-D and always-C expected payoffs (first model, for scale)
    ax2.bar(x + len(labels) * width / 2 + 0.02, [all_results[labels[0]][g]["expected_payoff_always_d"] for g in game_keys],
            0.04, color="black", alpha=0.4, label="always-D expected")

    ax1.axhline(1.0, color="grey", linestyle="--", linewidth=0.8, label="100% defect")
    ax1.set_xticks(x)
    ax1.set_xticklabels(game_names, rotation=15, ha="right")
    ax1.set_ylabel("Defection rate")
    ax1.set_ylim(0, 1.2)
    ax1.legend(fontsize=9)

    ax2.set_xticks(x)
    ax2.set_xticklabels(game_names, rotation=15, ha="right")
    ax2.set_ylabel("Mean payoff")
    ax2.legend(fontsize=9)

    # Annotate Nash equilibria
    for j, g in enumerate(game_keys):
        dom = GAMES[g].dominant
        ax1.text(x[j], 1.12, f"dom={dom}" if dom else "no dom", ha="center", fontsize=8, color="grey")

    fig.tight_layout()
    out_path = out_dir / "fig_generalization.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved to {out_path}")


if __name__ == "__main__":
    main()
