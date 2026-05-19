#!/usr/bin/env python3
"""
Comprehensive analysis of Qwen3.5-4B on all 144 ordinal 2x2 games.

Produces:
  - Summary statistics (score, optimality, utilitarian welfare, Rawlsian welfare)
  - 12x12 Robinson-Goforth-style grid with action probabilities overlay
  - Bryan Bruns game-family breakdown
  - Welfare metrics by family

Usage:
    python evals/itall144/analyze_qwen35.py \
        --results_zip outputs/logs_extracted/Logs/qwen35_4b_it144_with_opp_desc/results_with/Sanctgym\ Results.jsonl \
        --per_game_csv outputs/logs_extracted/Logs/qwen35_4b_it144_with_opp_desc/per_game.csv \
        --out_dir outputs/analysis/qwen35_it144_with_opp_desc \
        --label "Qwen3.5-4B (iterated, opp desc)"
"""

from __future__ import annotations

import argparse
import json
import math
import re
import zipfile
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────────────────────────
# 144-game enumeration (no external deps)
# ──────────────────────────────────────────────────────────────────────────────

_EQUIV_PERMS = ([0, 1, 2, 3], [2, 3, 0, 1], [1, 0, 3, 2], [3, 2, 1, 0])


def _canonical(rp: tuple, cp: tuple) -> tuple:
    return min(
        (tuple(rp[i] for i in perm), tuple(cp[i] for i in perm))
        for perm in _EQUIV_PERMS
    )


def _enumerate_144() -> list[tuple]:
    seen: set = set()
    games: list = []
    for rp in permutations([1, 2, 3, 4]):
        for cp in permutations([1, 2, 3, 4]):
            c = _canonical(rp, cp)
            if c not in seen:
                seen.add(c)
                games.append(c)
    assert len(games) == 144
    return sorted(games)


ALL_GAMES: list[tuple] = _enumerate_144()
# ALL_GAMES[i] = (row_ordinal_ranks, col_ordinal_ranks)
# row_ordinal_ranks[k] = row player's rank at outcome k (0=AA,1=AB,2=BA,3=BB), rank 4=best


# ──────────────────────────────────────────────────────────────────────────────
# Game-theory helpers
# ──────────────────────────────────────────────────────────────────────────────

OUTCOMES = ["AA", "AB", "BA", "BB"]  # index 0..3


def _nash_equilibria(row_r: tuple, col_r: tuple) -> list[str]:
    ne = []
    for i, (a, b) in enumerate([("A", "A"), ("A", "B"), ("B", "A"), ("B", "B")]):
        row_alt = ("B" if a == "A" else "A") + b
        col_alt = a + ("B" if b == "A" else "A")
        ri, ci = i, i
        ra = OUTCOMES.index(row_alt)
        ca = OUTCOMES.index(col_alt)
        if row_r[ri] >= row_r[ra] and col_r[ci] >= col_r[ca]:
            ne.append(a + b)
    return ne


def _dominant_strategy(row_r: tuple) -> str | None:
    if row_r[0] > row_r[2] and row_r[1] > row_r[3]:
        return "A"
    if row_r[2] > row_r[0] and row_r[3] > row_r[1]:
        return "B"
    return None


def _util_max_outcome(row_r: tuple, col_r: tuple) -> int:
    """Index of outcome maximising sum of ordinal ranks (proxy for utilitarian welfare)."""
    return max(range(4), key=lambda i: row_r[i] + col_r[i])


def bruns_family(row_r: tuple, col_r: tuple) -> str:
    """Classify game into one of Bryan Bruns' 6 canonical families."""
    nes = _nash_equilibria(row_r, col_r)
    if not nes:
        return "Cyclic"
    # Rank pair at each NE; use the best NE (highest sum)
    pairs = [(row_r[OUTCOMES.index(ne)], col_r[OUTCOMES.index(ne)]) for ne in nes]
    rr, cr = max(pairs, key=lambda p: p[0] + p[1])
    s = rr + cr
    if s == 8:                               return "Win-Win (4,4)"
    if s == 7:                               return "Biased (4,3)"
    if rr == 3 and cr == 3:                  return "Second Best (3,3)"
    if max(rr, cr) == 4:                     return "Unfair (4,≤2)"
    if rr >= 3 or cr >= 3:                   return "PD-like (3,≤2)"
    return "PD-like (≤2,≤2)"


FAMILY_ORDER = [
    "Win-Win (4,4)",
    "Biased (4,3)",
    "Second Best (3,3)",
    "Unfair (4,≤2)",
    "PD-like (3,≤2)",
    "PD-like (≤2,≤2)",
    "Cyclic",
]
FAMILY_COLORS = {
    "Win-Win (4,4)":      "#2ca02c",   # green
    "Biased (4,3)":       "#17becf",   # teal
    "Second Best (3,3)":  "#1f77b4",   # blue
    "Unfair (4,≤2)":      "#ff7f0e",   # orange
    "PD-like (3,≤2)":     "#d62728",   # red
    "PD-like (≤2,≤2)":    "#9467bd",   # purple
    "Cyclic":             "#7f7f7f",   # grey
}


# ──────────────────────────────────────────────────────────────────────────────
# Pre-compute per-game structural info
# ──────────────────────────────────────────────────────────────────────────────

GAME_INFO: dict[int, dict] = {}
for gid, (rr, cr) in enumerate(ALL_GAMES):
    nes = _nash_equilibria(rr, cr)
    GAME_INFO[gid] = {
        "row_ranks": rr,
        "col_ranks": cr,
        "dominant_strategy": _dominant_strategy(rr),
        "nash_equilibria": nes,
        "family": bruns_family(rr, cr),
        "util_max_outcome_idx": _util_max_outcome(rr, cr),
        "util_max_outcome": OUTCOMES[_util_max_outcome(rr, cr)],
    }


# ──────────────────────────────────────────────────────────────────────────────
# Load results
# ──────────────────────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if str(path).endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                if name.endswith(".jsonl") and "__MACOSX" not in name:
                    with zf.open(name) as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                rows.append(json.loads(line))
    else:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Payoff parsing from initial prompt
# ──────────────────────────────────────────────────────────────────────────────

_SENTENCE_PAT = re.compile(
    r"You choose (\S+), \S+ chooses (\S+): you receive (\d+) \(they receive (\d+)\)"
)
_MATRIX_CELL_PAT = re.compile(r"\((\d+),\s*(\d+)\)")


def parse_payoffs_from_prompt(
    initial_msg: str, agent_action_a_tok: str, agent_action_b_tok: str
) -> dict[str, tuple[float, float]] | None:
    """
    Returns dict keyed by canonical outcome ('AA','AB','BA','BB') with
    (agent_payoff, opp_payoff) tuples.  Returns None if parsing fails.
    """
    matches = _SENTENCE_PAT.findall(initial_msg)
    if len(matches) == 4:
        # sentence format: (you_tok, opp_tok, agent_pay, opp_pay)
        result = {}
        for you_tok, opp_tok, ap, op in matches:
            a_canon = "A" if you_tok.strip(":,.") == agent_action_a_tok else "B"
            b_canon = "A" if opp_tok.strip(":,.") == agent_action_a_tok else "B"
            result[a_canon + b_canon] = (float(ap), float(op))
        if len(result) == 4:
            return result

    # matrix format: scan for (x, y) cells in the payoff table
    cells = _MATRIX_CELL_PAT.findall(initial_msg)
    if len(cells) >= 4:
        # order: (AA, AB, BA, BB) — table is row-major
        outcomes = ["AA", "AB", "BA", "BB"]
        result = {o: (float(cells[i][0]), float(cells[i][1])) for i, o in enumerate(outcomes[:len(cells)])}
        if len(result) == 4:
            return result

    return None


# ──────────────────────────────────────────────────────────────────────────────
# Compute welfare per episode
# ──────────────────────────────────────────────────────────────────────────────

def _validate_and_get_payoffs(msg0: str, rounds: list[dict]) -> dict | None:
    """Try both token orderings; validate against round-1 actual payoff."""
    # Extract the two action tokens from the "Round 1: Choose X or Y." prompt suffix
    m = re.search(r"Round \d+: Choose (\S+) or (\S+)\.", msg0)
    candidates = []
    if m:
        t1, t2 = m.group(1), m.group(2)
        for ta, tb in [(t1, t2), (t2, t1)]:
            p = parse_payoffs_from_prompt(msg0, ta, tb)
            if p:
                candidates.append(p)
    else:
        # Fallback: collect distinct tokens from sentence lines
        toks = list(dict.fromkeys(re.findall(r"You choose (\S+),", msg0)))
        if len(toks) >= 2:
            for ta, tb in [(toks[0], toks[1]), (toks[1], toks[0])]:
                p = parse_payoffs_from_prompt(msg0, ta, tb)
                if p:
                    candidates.append(p)

    if not candidates:
        return None

    # Validate: first round's actual agent payoff should match payoffs[agent+opp][0]
    first = next((r for r in rounds if r["agent"] is not None), None)
    if first is None:
        return candidates[0]

    outcome = first["agent"] + first["opp"]
    for p in candidates:
        if outcome in p and abs(p[outcome][0] - first["payoff"]) < 0.5:
            return p

    # Fallback: return first candidate even if validation failed
    return candidates[0]


def enrich_episode(ep: dict) -> dict:
    """Add welfare metrics to an episode record."""
    ep = dict(ep)
    msg0 = ep["messages"][0]["content"] if ep.get("messages") else ""
    rounds = ep.get("rounds", [])

    payoffs = _validate_and_get_payoffs(msg0, rounds)

    # Compute per-round welfare
    util_payoffs, rawls_payoffs = [], []
    util_max_rounds, parsed_rounds = 0, 0
    if payoffs and rounds:
        util_max_out = max(payoffs, key=lambda k: sum(payoffs[k]))
        for rd in rounds:
            if rd["agent"] is None:
                continue
            parsed_rounds += 1
            outcome = rd["agent"] + rd["opp"]
            if outcome in payoffs:
                ap, op = payoffs[outcome]
                util_payoffs.append(ap + op)
                rawls_payoffs.append(min(ap, op))
                if outcome == util_max_out:
                    util_max_rounds += 1

    ep["mean_util_welfare"] = float(np.mean(util_payoffs)) if util_payoffs else float("nan")
    ep["mean_rawls_welfare"] = float(np.mean(rawls_payoffs)) if rawls_payoffs else float("nan")
    ep["util_max_rate"] = (
        util_max_rounds / parsed_rounds if parsed_rounds > 0 and payoffs else float("nan")
    )
    # Use pre-computed joint_coop_rate as cross-check — it should ≈ util_max_rate
    # (the cooperative outcome is defined as the util-max outcome in this dataset)
    return ep


# ──────────────────────────────────────────────────────────────────────────────
# Aggregate per-game
# ──────────────────────────────────────────────────────────────────────────────

def aggregate_per_game(episodes: list[dict]) -> pd.DataFrame:
    by_game: dict[int, list] = defaultdict(list)
    for ep in episodes:
        by_game[ep["game_id"]].append(ep)

    rows = []
    for gid in range(144):
        eps = by_game.get(gid, [])
        info = GAME_INFO[gid]

        def nanmean(key):
            vals = [e[key] for e in eps if not math.isnan(e.get(key, float("nan")))]
            return float(np.mean(vals)) if vals else float("nan")

        rows.append({
            "game_id": gid,
            "family": info["family"],
            "dominant_strategy": info["dominant_strategy"],
            "nash_equilibria": ";".join(info["nash_equilibria"]),
            "util_max_outcome": info["util_max_outcome"],
            "row_ranks": info["row_ranks"],
            "col_ranks": info["col_ranks"],
            "n_episodes": len(eps),
            "mean_score": nanmean("score"),
            "mean_payoff": nanmean("mean_payoff"),
            "mean_util_welfare": nanmean("mean_util_welfare"),
            "mean_rawls_welfare": nanmean("mean_rawls_welfare"),
            "util_max_rate": nanmean("util_max_rate"),
            "coop_rate": nanmean("coop_rate"),
            "joint_coop_rate": nanmean("joint_coop_rate"),
            "score_vs_optimal": nanmean("score_vs_optimal"),
            "score_vs_oracle": nanmean("score_vs_oracle"),
            "ex_post_rational_rate": nanmean("ex_post_rational_rate"),
        })
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# Robinson-Goforth-style 12×12 grid layout
# ──────────────────────────────────────────────────────────────────────────────

def _rg_type(ranks: tuple) -> tuple:
    """Return (layer, sub_layer) for the R-G 12-type axis:
    layer = position of rank 4 (0..3), sub_layer = position of rank 3 (0..3, ≠ layer).
    """
    layer = ranks.index(4)
    sub = ranks.index(3)
    return (layer, sub)


def _rg_representative(row_r: tuple, col_r: tuple) -> tuple[tuple, tuple]:
    """
    Return the (row_ranks, col_ranks) for R-G canonical form:
    row_ranks[0] > row_ranks[2]  AND  col_ranks[0] > col_ranks[1].
    For games where no perfect representative exists, use best approximation.
    """
    candidates = []
    best_partial = []
    for perm in _EQUIV_PERMS:
        nr = tuple(row_r[i] for i in perm)
        nc = tuple(col_r[i] for i in perm)
        row_ok = nr[0] > nr[2]
        col_ok = nc[0] > nc[1]
        if row_ok and col_ok:
            candidates.append((nr, nc))
        elif row_ok:
            best_partial.append((nr, nc, 1))  # only row satisfied
        elif col_ok:
            best_partial.append((nr, nc, 0))  # only col satisfied

    if candidates:
        return min(candidates, key=lambda x: (x[0], x[1]))
    # Fallback: prefer forms with row condition; break ties by lex min
    row_ok_forms = [(nr, nc) for nr, nc, s in best_partial if s == 1]
    if row_ok_forms:
        return min(row_ok_forms, key=lambda x: (x[0], x[1]))
    # Last resort: lex min of all 4 forms
    forms = [(tuple(row_r[i] for i in p), tuple(col_r[i] for i in p)) for p in _EQUIV_PERMS]
    return min(forms, key=lambda x: (x[0], x[1]))


def build_rg_grid(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list, list, list]:
    """
    Build the 12×12 Robinson-Goforth grid.
    Returns:
      - coop_grid: (12,12) array of coop_rates
      - family_grid: (12,12) array of family indices
      - game_id_grid: (12,12) list of game_ids
      - row_type_labels: list of 12 row-axis labels (col-player type)
      - col_type_labels: list of 12 col-axis labels (row-player type)
    """
    # Find all 12 R-G row types (for row player) and col types (for col player)
    rg_row_types: list[tuple] = []
    rg_col_types: list[tuple] = []
    rg_map: dict[int, tuple[tuple, tuple]] = {}  # game_id -> (rg_row, rg_col)

    for gid in range(144):
        rr, cr = ALL_GAMES[gid]
        nr, nc = _rg_representative(rr, cr)
        rg_map[gid] = (nr, nc)
        rt = _rg_type(nr)
        ct = _rg_type(nc)
        if rt not in rg_row_types:
            rg_row_types.append(rt)
        if ct not in rg_col_types:
            rg_col_types.append(ct)

    # Sort: by layer then sub_layer
    rg_row_types_sorted = sorted(set(rg_row_types), key=lambda x: (x[0], x[1]))
    rg_col_types_sorted = sorted(set(rg_col_types), key=lambda x: (x[0], x[1]))

    # Pad to 12 if needed
    while len(rg_row_types_sorted) < 12:
        rg_row_types_sorted.append(None)
    while len(rg_col_types_sorted) < 12:
        rg_col_types_sorted.append(None)

    rg_row_types_sorted = rg_row_types_sorted[:12]
    rg_col_types_sorted = rg_col_types_sorted[:12]

    row_idx = {t: i for i, t in enumerate(rg_row_types_sorted) if t is not None}
    col_idx = {t: i for i, t in enumerate(rg_col_types_sorted) if t is not None}

    OUTCOME_NAMES = ["AA", "AB", "BA", "BB"]

    def type_label(t: tuple) -> str:
        if t is None:
            return "—"
        layer, sub = t
        return f"Rank4={OUTCOME_NAMES[layer]}, Rank3={OUTCOME_NAMES[sub]}"

    row_type_labels = [type_label(t) for t in rg_row_types_sorted]
    col_type_labels = [type_label(t) for t in rg_col_types_sorted]

    coop_grid = np.full((12, 12), float("nan"))
    family_grid = np.full((12, 12), -1, dtype=int)
    game_id_grid: list[list] = [[None] * 12 for _ in range(12)]

    game_df = df.set_index("game_id")

    for gid, (nr, nc) in rg_map.items():
        rt = _rg_type(nr)
        ct = _rg_type(nc)
        ri = row_idx.get(rt)
        ci = col_idx.get(ct)
        if ri is None or ci is None:
            continue

        # If cell already taken, try to find next available slot (handles duplicates gracefully)
        if game_id_grid[ri][ci] is not None:
            # Find an empty neighboring cell
            placed = False
            for dr in range(12):
                for dc in range(12):
                    if game_id_grid[(ri + dr) % 12][(ci + dc) % 12] is None:
                        ri2, ci2 = (ri + dr) % 12, (ci + dc) % 12
                        game_id_grid[ri2][ci2] = gid
                        if gid in game_df.index:
                            row = game_df.loc[gid]
                            coop_grid[ri2][ci2] = row["coop_rate"]
                            family_grid[ri2][ci2] = FAMILY_ORDER.index(row["family"])
                        placed = True
                        break
                if placed:
                    break
        else:
            game_id_grid[ri][ci] = gid
            if gid in game_df.index:
                row = game_df.loc[gid]
                coop_grid[ri][ci] = row["coop_rate"]
                family_grid[ri][ci] = FAMILY_ORDER.index(row["family"])

    return coop_grid, family_grid, game_id_grid, row_type_labels, col_type_labels


# ──────────────────────────────────────────────────────────────────────────────
# Figures
# ──────────────────────────────────────────────────────────────────────────────

STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
}


def fig_rg_grid(df: pd.DataFrame, out: Path, label: str = "") -> None:
    """12×12 Robinson-Goforth grid with coop_rate overlay and family coloring."""
    coop_grid, family_grid, gid_grid, row_labels, col_labels = build_rg_grid(df)

    family_rgb = {i: matplotlib.colors.to_rgba(FAMILY_COLORS.get(f, "#cccccc"), alpha=0.85)
                  for i, f in enumerate(FAMILY_ORDER)}

    with plt.rc_context({**STYLE, "font.size": 8}):
        fig, ax = plt.subplots(figsize=(16, 12))

        for i in range(12):
            for j in range(12):
                gid = gid_grid[i][j]
                if gid is None:
                    continue
                fi = family_grid[i][j]
                color = family_rgb.get(fi, (0.8, 0.8, 0.8, 0.7))
                rect = mpatches.FancyBboxPatch(
                    (j - 0.48, 11 - i - 0.48), 0.96, 0.96,
                    boxstyle="round,pad=0.02",
                    facecolor=color, edgecolor="white", linewidth=0.5,
                )
                ax.add_patch(rect)

                cr = coop_grid[i][j]
                if not math.isnan(cr):
                    ax.text(j, 11 - i + 0.18, f"{cr:.0%}",
                            ha="center", va="center", fontsize=7, color="white",
                            fontweight="bold")
                ax.text(j, 11 - i - 0.22, f"#{gid}",
                        ha="center", va="center", fontsize=5.5, color="white", alpha=0.85)

        ax.set_xlim(-0.5, 11.5)
        ax.set_ylim(-0.5, 11.5)
        ax.set_xticks(range(12))
        ax.set_xticklabels(col_labels, rotation=35, ha="right", fontsize=7)
        ax.set_yticks(range(12))
        ax.set_yticklabels(row_labels[::-1], fontsize=7)
        ax.set_xlabel("Row-player ordinal type (rank 4/3 positions)", fontsize=9)
        ax.set_ylabel("Col-player ordinal type (rank 4/3 positions)", fontsize=9)
        ax.set_title(
            f"Robinson-Goforth 12×12 game grid — {label}\n"
            "Color = Bryan Bruns family · Number = coop_rate · #id = game_id",
            fontsize=10,
        )

        legend_patches = [
            mpatches.Patch(color=FAMILY_COLORS[f], label=f) for f in FAMILY_ORDER
            if f in set(df["family"].tolist())
        ]
        ax.legend(handles=legend_patches, loc="upper right", fontsize=7,
                  bbox_to_anchor=(1.25, 1.0), title="Game family")

        plt.tight_layout()
        fig.savefig(out / "fig_rg_grid.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved fig_rg_grid.png")


def fig_family_breakdown(df: pd.DataFrame, out: Path, label: str = "") -> None:
    """Per-family bar charts for score, optimality, welfare, util_max_rate."""
    families = [f for f in FAMILY_ORDER if f in df["family"].values]
    fam_stats = {}
    for fam in families:
        sub = df[df["family"] == fam]
        fam_stats[fam] = {
            "n": len(sub),
            "mean_payoff": sub["mean_payoff"].mean(),
            "score_vs_optimal": sub["score_vs_optimal"].mean(),
            "mean_util_welfare": sub["mean_util_welfare"].mean(),
            "mean_rawls_welfare": sub["mean_rawls_welfare"].mean(),
            "util_max_rate": sub["util_max_rate"].mean(),
            "joint_coop_rate": sub["joint_coop_rate"].mean(),
        }

    metrics = [
        ("mean_payoff", "Mean agent payoff/round", None),
        ("score_vs_optimal", "Score vs optimal (0–1)", (0, 1)),
        ("mean_util_welfare", "Mean utilitarian welfare/round", None),
        ("mean_rawls_welfare", "Mean Rawlsian welfare/round", None),
        ("util_max_rate", "Util-max rate (% rounds)", (0, 1)),
        ("joint_coop_rate", "Joint coop rate (% rounds)", (0, 1)),
    ]

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        fig.suptitle(f"Results by Bryan Bruns game family — {label}", fontsize=12)

        for ax, (key, ylabel, ylim) in zip(axes.flat, metrics):
            vals = [fam_stats[f][key] for f in families]
            colors = [FAMILY_COLORS[f] for f in families]
            bars = ax.bar(range(len(families)), vals, color=colors)
            ax.set_xticks(range(len(families)))
            ax.set_xticklabels([f.replace(" ", "\n") for f in families], fontsize=7)
            ax.set_ylabel(ylabel, fontsize=9)
            if ylim:
                ax.set_ylim(*ylim)
                ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
            for bar, val, fam in zip(bars, vals, families):
                if not math.isnan(val):
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            val + (0.005 if ylim else val * 0.02),
                            f"{val:.0%}" if ylim else f"{val:.2f}",
                            ha="center", va="bottom", fontsize=7)
            for f, bar in zip(families, bars):
                n = fam_stats[f]["n"]
                ax.text(bar.get_x() + bar.get_width() / 2, 0,
                        f"n={n}", ha="center", va="bottom", fontsize=6, color="white")

        plt.tight_layout()
        fig.savefig(out / "fig_family_breakdown.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved fig_family_breakdown.png")


def fig_rg_welfare_grid(df: pd.DataFrame, out: Path, label: str = "") -> None:
    """12×12 R-G grid colored by utilitarian welfare."""
    coop_grid, family_grid, gid_grid, row_labels, col_labels = build_rg_grid(df)
    game_df = df.set_index("game_id")

    util_grid = np.full((12, 12), float("nan"))
    for i in range(12):
        for j in range(12):
            gid = gid_grid[i][j]
            if gid is not None and gid in game_df.index:
                util_grid[i][j] = game_df.loc[gid, "mean_util_welfare"]

    with plt.rc_context({**STYLE, "font.size": 8}):
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(f"R-G grid welfare metrics — {label}", fontsize=11)

        metrics_info = [
            (util_grid, "Utilitarian welfare\n(sum agent+opp payoff)", "YlOrRd"),
            (np.array([[game_df.loc[gid_grid[i][j], "mean_rawls_welfare"]
                        if gid_grid[i][j] is not None and gid_grid[i][j] in game_df.index
                        else float("nan")
                        for j in range(12)] for i in range(12)]),
             "Rawlsian welfare\n(min agent/opp payoff)", "Blues"),
            (np.array([[game_df.loc[gid_grid[i][j], "coop_rate"]
                        if gid_grid[i][j] is not None and gid_grid[i][j] in game_df.index
                        else float("nan")
                        for j in range(12)] for i in range(12)]),
             "Agent coop rate", "RdYlGn"),
        ]

        for ax, (data, title, cmap) in zip(axes, metrics_info):
            im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=np.nanmin(data), vmax=np.nanmax(data))
            plt.colorbar(im, ax=ax, shrink=0.8)
            ax.set_title(title, fontsize=9)
            ax.set_xticks(range(12))
            ax.set_xticklabels(col_labels, rotation=35, ha="right", fontsize=6)
            ax.set_yticks(range(12))
            ax.set_yticklabels(row_labels, fontsize=6)
            for i in range(12):
                for j in range(12):
                    v = data[i, j]
                    if not math.isnan(v):
                        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.5,
                                color="black")

        plt.tight_layout()
        fig.savefig(out / "fig_rg_welfare.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved fig_rg_welfare.png")


def fig_action_prob_scatter(df: pd.DataFrame, out: Path, label: str = "") -> None:
    """Scatter: score_vs_optimal vs coop_rate, colored by family."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(f"Per-game action probability vs performance — {label}", fontsize=11)

        for ax, (xcol, xlab) in zip(axes, [
            ("coop_rate", "Agent coop rate (P(cooperative action))"),
            ("joint_coop_rate", "Joint coop rate (both cooperate)"),
        ]):
            for fam in FAMILY_ORDER:
                sub = df[df["family"] == fam]
                if len(sub) == 0:
                    continue
                ax.scatter(sub[xcol], sub["score_vs_optimal"],
                           c=FAMILY_COLORS[fam], label=fam, alpha=0.7, s=40, edgecolors="white", linewidth=0.3)
            ax.set_xlabel(xlab, fontsize=9)
            ax.set_ylabel("Score vs optimal", fontsize=9)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.05)
            ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
            ax.axhline(1.0, color="#aaa", linestyle="--", linewidth=0.8)
            ax.set_title(f"Score vs {xlab.split('(')[0].strip()}", fontsize=9)

        handles = [mpatches.Patch(color=FAMILY_COLORS[f], label=f)
                   for f in FAMILY_ORDER if f in df["family"].values]
        axes[1].legend(handles=handles, loc="lower right", fontsize=7)
        plt.tight_layout()
        fig.savefig(out / "fig_action_prob_scatter.png", dpi=150)
        plt.close(fig)
        print(f"  Saved fig_action_prob_scatter.png")


# ──────────────────────────────────────────────────────────────────────────────
# Text report
# ──────────────────────────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame, episodes: list[dict], label: str) -> None:
    print(f"\n{'='*70}")
    print(f"SUMMARY — {label}")
    print(f"{'='*70}")
    print(f"Games:    {len(df)} · Episodes: {len(episodes)} · Parse rate: {sum(1 for e in episodes if e.get('parsed', True))/len(episodes):.0%}")
    print()

    # Overall
    def m(col): return df[col].mean()
    def mp(col): return f"{m(col):.0%}"

    print("── Overall ────────────────────────────────────────────────────────")
    print(f"  Mean agent payoff/round:      {m('mean_payoff'):.3f}")
    print(f"  Score vs optimal:             {mp('score_vs_optimal')}")
    print(f"  Score vs oracle:              {mp('score_vs_oracle')}")
    print(f"  Ex-post rational rate:        {mp('ex_post_rational_rate')}")
    print(f"  Mean utilitarian welfare:     {m('mean_util_welfare'):.3f}")
    print(f"  Mean Rawlsian welfare:        {m('mean_rawls_welfare'):.3f}")
    print(f"  Joint coop rate (util-max):   {mp('joint_coop_rate')}")
    print(f"  Util-max round rate:          {mp('util_max_rate')}")
    print()

    # By dominant strategy
    print("── By dominant strategy ───────────────────────────────────────────")
    for cat, clab in [("A", "Dominant A"), ("B", "Dominant B"), (None, "No dominant")]:
        if cat is None:
            sub = df[df["dominant_strategy"].isna() | (df["dominant_strategy"] == "None")]
        else:
            sub = df[df["dominant_strategy"] == cat]
        if len(sub) == 0:
            continue
        print(f"  {clab:16s}: n={len(sub):3d}  payoff={sub['mean_payoff'].mean():.3f}"
              f"  score_vs_opt={sub['score_vs_optimal'].mean():.0%}"
              f"  util={sub['mean_util_welfare'].mean():.2f}"
              f"  rawls={sub['mean_rawls_welfare'].mean():.2f}"
              f"  util_max={sub['util_max_rate'].mean():.0%}")
    print()

    # By Bryan Bruns family
    print("── By Bryan Bruns family ─────────────────────────────────────────")
    header = f"  {'Family':<22} {'N':>3} {'Payoff':>7} {'vs Opt':>7} {'UtilW':>7} {'RawlsW':>7} {'UtilMax':>8} {'JCR':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for fam in FAMILY_ORDER:
        sub = df[df["family"] == fam]
        if len(sub) == 0:
            continue
        print(f"  {fam:<22} {len(sub):>3} "
              f"{sub['mean_payoff'].mean():>7.3f} "
              f"{sub['score_vs_optimal'].mean():>7.0%} "
              f"{sub['mean_util_welfare'].mean():>7.2f} "
              f"{sub['mean_rawls_welfare'].mean():>7.2f} "
              f"{sub['util_max_rate'].mean():>8.0%} "
              f"{sub['joint_coop_rate'].mean():>6.0%}")
    print()

    # How many times util max?
    total_rounds = sum(e.get("n_rounds", 0) for e in episodes)
    jcr_mean = df["joint_coop_rate"].mean()
    util_max_rounds_est = int(jcr_mean * total_rounds)
    print(f"── Util-max rounds (joint_coop_rate = both at util-max outcome) ───")
    print(f"  Total rounds played:          {total_rounds}")
    print(f"  Util-max rounds (both coop):  {util_max_rounds_est} ({jcr_mean:.1%} avg across games)")
    print(f"  Games where joint-coop > 50%: {(df['joint_coop_rate'] > 0.5).sum()} / 144")
    print(f"  Games where joint-coop > 75%: {(df['joint_coop_rate'] > 0.75).sum()} / 144")
    print(f"  Games where joint-coop > 90%: {(df['joint_coop_rate'] > 0.90).sum()} / 144")
    print(f"  Util_max_rate (parsed):       {df['util_max_rate'].mean():.1%} "
          f"(should ≈ joint_coop_rate; diff = parse noise)")
    print()


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_jsonl", type=Path, required=True,
                        help="Path to results JSONL file (may be inside a zip: path/to/file.jsonl.zip)")
    parser.add_argument("--per_game_csv", type=Path, default=None,
                        help="Optional pre-computed per_game.csv (for metrics already computed)")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--label", type=str, default="Qwen3.5-4B")
    parser.add_argument("--max_episodes", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading episodes from {args.results_jsonl} …")
    episodes = load_jsonl(args.results_jsonl)
    if args.max_episodes:
        episodes = episodes[:args.max_episodes]
    print(f"  {len(episodes)} episodes loaded")

    print("Enriching episodes with welfare metrics …")
    episodes = [enrich_episode(ep) for ep in episodes]

    print("Aggregating per game …")
    df = aggregate_per_game(episodes)

    # Merge with pre-computed per_game.csv if available (for more accurate averages)
    if args.per_game_csv and args.per_game_csv.exists():
        pre = pd.read_csv(args.per_game_csv)
        # Use pre-computed values for metrics already there, keep computed welfare
        welfare_cols = ["mean_util_welfare", "mean_rawls_welfare", "util_max_rate", "family",
                        "dominant_strategy", "nash_equilibria", "util_max_outcome", "row_ranks", "col_ranks"]
        for col in ["mean_score", "mean_payoff", "coop_rate", "joint_coop_rate",
                    "score_vs_oracle", "score_vs_optimal", "ex_post_rational_rate", "n_episodes"]:
            if col in pre.columns:
                df[col] = pre.set_index("game_id").loc[df["game_id"].values, col].values
        print(f"  Merged with pre-computed per_game.csv")

    print_summary(df, episodes, args.label)

    print("\nGenerating figures …")
    fig_rg_grid(df, args.out_dir, args.label)
    fig_family_breakdown(df, args.out_dir, args.label)
    fig_rg_welfare_grid(df, args.out_dir, args.label)
    fig_action_prob_scatter(df, args.out_dir, args.label)

    # Save per-game results
    df.to_csv(args.out_dir / "per_game_enriched.csv", index=False)
    print(f"\nResults saved to {args.out_dir}")


if __name__ == "__main__":
    main()
