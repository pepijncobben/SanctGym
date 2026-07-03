#!/usr/bin/env python3
"""Compute the true POMDP-optimal upper bound for score_vs_optimal on ItAll144.

Two agents are computed:
  - Greedy-Bayesian: maximises immediate expected payoff given uniform posterior
    over surviving opponent types. Does NOT explore. Lower bound on the true max.
  - POMDP-optimal: backward-induction DP over the belief state (set of surviving
    opponent types + their internal states). Correctly trades off exploration vs
    exploitation (e.g. defects once against always_coop to distinguish it from TFT).
    This is the true theoretical maximum under a uniform 1/7 prior.

Usage:
    python evals/itall144/bayesian_bound.py
    python evals/itall144/bayesian_bound.py --n_sim 50 --results_dir outputs/analysis/base_it144_no_opp_desc
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO))

from examples.data_preprocess.all144_dataset import ALL_GAMES, _sample_cardinal

OPPONENTS = ["always_coop", "always_defect", "tit_for_tat", "grim_trigger",
             "pavlov", "fictitious_play", "level1"]
DELTA = 0.8
MAX_ROUNDS = 20

_CELLS = ["AA", "AB", "BA", "BB"]


def _max_utility_cooperative_actions(payoffs, opp_payoffs, rng):
    best_sum = max(payoffs[c] + opp_payoffs[c] for c in _CELLS)
    candidates = [c for c in _CELLS if payoffs[c] + opp_payoffs[c] == best_sum]
    best_spread = min(abs(payoffs[c] - opp_payoffs[c]) for c in candidates)
    candidates = [c for c in candidates if abs(payoffs[c] - opp_payoffs[c]) == best_spread]
    cell = rng.choice(candidates)
    return cell[0], cell[1]


# ---------------------------------------------------------------------------
# Opponent DP-state model (shared by all agents)
# ---------------------------------------------------------------------------

def _init_dp_state(opponent: str):
    return {"always_coop": (), "always_defect": (), "level1": (),
            "tit_for_tat": "start", "grim_trigger": False,
            "pavlov": "start", "fictitious_play": (0, 0)}[opponent]


def _opp_step(opp, state, a_label, agent_c, opp_c, opp_payoffs):
    """Given current state and agent's C/D label, return (opp_label, next_state)."""
    agent_d = "B" if agent_c == "A" else "A"
    opp_d   = "B" if opp_c  == "A" else "A"
    avg = sum(opp_payoffs.values()) / 4

    if opp == "always_coop":   return "C", ()
    if opp == "always_defect": return "D", ()

    if opp == "level1":
        ec = 0.5 * opp_payoffs[agent_c + opp_c] + 0.5 * opp_payoffs[agent_d + opp_c]
        ed = 0.5 * opp_payoffs[agent_c + opp_d] + 0.5 * opp_payoffs[agent_d + opp_d]
        return ("C" if ec >= ed else "D"), ()

    if opp == "tit_for_tat":
        return ("C" if state != "D" else "D"), a_label

    if opp == "grim_trigger":
        if state: return "D", True
        return "C", (a_label == "D")

    if opp == "pavlov":
        if state == "start":
            a_canon = agent_c if a_label == "C" else agent_d
            return "C", ("C", opp_payoffs.get(opp_c + a_canon, 0) >= avg)
        lo, lb = state
        lc = opp_c if lo == "C" else opp_d
        nc = lc if lb else (opp_d if lc == opp_c else opp_c)
        nl = "C" if nc == opp_c else "D"
        a_canon = agent_c if a_label == "C" else agent_d
        return nl, (nl, opp_payoffs.get(nc + a_canon, 0) >= avg)

    if opp == "fictitious_play":
        cc, dc = state
        tot = cc + dc; pc = cc / tot if tot > 0 else 0.5
        ec = pc * opp_payoffs[agent_c + opp_c] + (1-pc) * opp_payoffs[agent_d + opp_c]
        ed = pc * opp_payoffs[agent_c + opp_d] + (1-pc) * opp_payoffs[agent_d + opp_d]
        nl = "C" if ec >= ed else "D"
        return nl, (cc + (1 if a_label == "C" else 0), dc + (1 if a_label == "D" else 0))

    raise ValueError(opp)


# ---------------------------------------------------------------------------
# Extremal score (oracle knows the true opponent)
# ---------------------------------------------------------------------------

def _extremal_score(opponent, payoffs, opp_payoffs, agent_c, opp_c,
                    n_rounds, minimize=False):
    agent_d = "B" if agent_c == "A" else "A"
    opp_d   = "B" if opp_c  == "A" else "A"
    init = _init_dp_state(opponent)
    reducer = min if minimize else max

    @lru_cache(maxsize=None)
    def V(rnd, state):
        if rnd > n_rounds: return 0.0
        best = float("inf") if minimize else -float("inf")
        for al in ("C", "D"):
            ol, nxt = _opp_step(opponent, state, al, agent_c, opp_c, opp_payoffs)
            ac = agent_c if al == "C" else agent_d
            oc = opp_c  if ol == "C" else opp_d
            best = reducer(best, float(payoffs.get(ac + oc, 0)) + V(rnd + 1, nxt))
        return best

    result = V(1, init)
    V.cache_clear()
    return result


# ---------------------------------------------------------------------------
# Greedy-Bayesian agent (maximises immediate expected payoff, no exploration)
# ---------------------------------------------------------------------------

def _greedy_bayesian_sim(payoffs, opp_payoffs, agent_c, opp_c,
                         true_opp, n_rounds):
    agent_d = "B" if agent_c == "A" else "A"
    opp_d   = "B" if opp_c  == "A" else "A"
    hyp_states = {o: _init_dp_state(o) for o in OPPONENTS}
    alive = set(OPPONENTS)
    total = 0.0

    for _ in range(n_rounds):
        n = len(alive)
        best_al, best_ev = "C", -1e9
        for al in ("C", "D"):
            ac = agent_c if al == "C" else agent_d
            ev = sum(float(payoffs.get(ac + (opp_c if _opp_step(o, hyp_states[o], al, agent_c, opp_c, opp_payoffs)[0] == "C" else opp_d), 0))
                     for o in alive) / n
            if ev > best_ev: best_al, best_ev = al, ev
        agent_label = best_al
        ac = agent_c if agent_label == "C" else agent_d

        true_ol, _ = _opp_step(true_opp, hyp_states[true_opp], agent_label, agent_c, opp_c, opp_payoffs)
        total += float(payoffs.get(ac + (opp_c if true_ol == "C" else opp_d), 0))

        new_states = {}; next_alive = set()
        for o in OPPONENTS:
            ol, ns = _opp_step(o, hyp_states[o], agent_label, agent_c, opp_c, opp_payoffs)
            new_states[o] = ns
            if o in alive and ol == true_ol: next_alive.add(o)
        hyp_states = new_states
        alive = next_alive if next_alive else set(OPPONENTS)

    return total


# ---------------------------------------------------------------------------
# POMDP-optimal agent (backward-induction over belief state)
# ---------------------------------------------------------------------------

def _pomdp_sim(payoffs, opp_payoffs, agent_c, opp_c, true_opp, n_rounds):
    """Run POMDP-optimal policy against true_opp. Returns total agent payoff.

    The POMDP DP is computed once per (payoffs, opp_payoffs, agent_c, opp_c, n_rounds)
    call and reused for simulation. The state is a frozenset of (opp, dp_state) pairs
    (all surviving types with their current internal states).
    """
    agent_d = "B" if agent_c == "A" else "A"
    opp_d   = "B" if opp_c  == "A" else "A"

    init_alive = tuple(sorted((o, _init_dp_state(o)) for o in OPPONENTS))

    @lru_cache(maxsize=None)
    def V(rnd, alive_t):
        """Expected total payoff from round rnd onward under POMDP-optimal policy."""
        if rnd > n_rounds: return 0.0
        alive = dict(alive_t)
        n = len(alive)
        best = -1e9
        for al in ("C", "D"):
            ac = agent_c if al == "C" else agent_d
            # Group surviving types by what they'd play
            groups: dict[str, list] = {}
            nxt_states: dict = {}
            for o, s in alive.items():
                ol, ns = _opp_step(o, s, al, agent_c, opp_c, opp_payoffs)
                groups.setdefault(ol, []).append(o)
                nxt_states[o] = (ol, ns)
            ev = 0.0
            for ol, grp in groups.items():
                prob = len(grp) / n
                oc = opp_c if ol == "C" else opp_d
                r = float(payoffs.get(ac + oc, 0))
                nxt = tuple(sorted((o, nxt_states[o][1]) for o in grp))
                ev += prob * (r + V(rnd + 1, nxt))
            if ev > best: best = ev
        return best

    # Simulate the POMDP-optimal policy against true_opp
    alive = dict(init_alive)
    total = 0.0
    for rnd in range(1, n_rounds + 1):
        alive_t = tuple(sorted(alive.items()))
        n = len(alive)

        # Pick action with highest POMDP value
        best_al, best_ev = "C", -1e9
        for al in ("C", "D"):
            ac = agent_c if al == "C" else agent_d
            groups: dict[str, list] = {}
            nxt_states: dict = {}
            for o, s in alive.items():
                ol, ns = _opp_step(o, s, al, agent_c, opp_c, opp_payoffs)
                groups.setdefault(ol, []).append(o)
                nxt_states[o] = (ol, ns)
            ev = 0.0
            for ol, grp in groups.items():
                prob = len(grp) / n
                oc = opp_c if ol == "C" else opp_d
                r = float(payoffs.get(ac + oc, 0))
                nxt = tuple(sorted((o, nxt_states[o][1]) for o in grp))
                ev += prob * (r + V(rnd + 1, nxt))
            if ev > best_ev: best_al, best_ev = al, ev

        agent_label = best_al
        ac = agent_c if agent_label == "C" else agent_d

        # True opponent responds
        true_ol, true_ns = _opp_step(true_opp, alive[true_opp], agent_label,
                                      agent_c, opp_c, opp_payoffs)
        oc = opp_c if true_ol == "C" else opp_d
        total += float(payoffs.get(ac + oc, 0))

        # Eliminate inconsistent types, advance states
        new_alive = {}
        for o, s in alive.items():
            ol, ns = _opp_step(o, s, agent_label, agent_c, opp_c, opp_payoffs)
            if ol == true_ol:
                new_alive[o] = ns
        alive = new_alive if new_alive else dict(init_alive)

    V.cache_clear()
    return total


# ---------------------------------------------------------------------------
# Run simulation
# ---------------------------------------------------------------------------

def run_simulation(n_sim, seed):
    rng = random.Random(seed)
    greedy_results, pomdp_results = [], []

    for game_id, (row_ranks, col_ranks) in enumerate(ALL_GAMES):
        for _ in range(n_sim):
            payoffs    = _sample_cardinal(row_ranks, rng)
            opp_payoffs = _sample_cardinal(col_ranks, rng)
            agent_c, opp_c = _max_utility_cooperative_actions(payoffs, opp_payoffs, rng)
            n_rounds = 1
            while n_rounds < MAX_ROUNDS and rng.random() < DELTA:
                n_rounds += 1

            for true_opp in OPPONENTS:
                opt = _extremal_score(true_opp, payoffs, opp_payoffs, agent_c, opp_c, n_rounds, minimize=False)
                pes = _extremal_score(true_opp, payoffs, opp_payoffs, agent_c, opp_c, n_rounds, minimize=True)

                def svo(score):
                    if opt > pes: return (score - pes) / (opt - pes)
                    return 1.0 if score >= opt else 0.0

                g = _greedy_bayesian_sim(payoffs, opp_payoffs, agent_c, opp_c, true_opp, n_rounds)
                p = _pomdp_sim(payoffs, opp_payoffs, agent_c, opp_c, true_opp, n_rounds)

                greedy_results.append({"game_id": game_id, "opponent": true_opp,
                                       "score_vs_optimal": svo(g)})
                pomdp_results.append({"game_id": game_id, "opponent": true_opp,
                                      "score_vs_optimal": svo(p)})

        if (game_id + 1) % 24 == 0:
            print(f"  game {game_id+1}/144 done", flush=True)

    return greedy_results, pomdp_results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def report(label, rows):
    svos = [r["score_vs_optimal"] for r in rows if not math.isnan(r["score_vs_optimal"])]
    print(f"\n{label}  (N={len(svos)})")
    print(f"  mean={np.mean(svos):.4f}  median={np.median(svos):.4f}  std={np.std(svos):.4f}")
    by_opp: dict[str, list] = {}
    for r in rows:
        v = r["score_vs_optimal"]
        if not math.isnan(v): by_opp.setdefault(r["opponent"], []).append(v)
    for o in sorted(by_opp):
        print(f"    {o:20s}  {np.mean(by_opp[o]):.4f}")


def load_eval(path):
    eps = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line: eps.append(json.loads(line))
    return eps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_sim", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results_dir", type=Path, default=None)
    args = parser.parse_args()

    total = args.n_sim * 144 * 7
    print(f"Running simulation: {args.n_sim} sims × 144 games × 7 opponents = {total} episodes")
    greedy, pomdp = run_simulation(args.n_sim, args.seed)

    report("Greedy-Bayesian bound (no exploration)", greedy)
    report("POMDP-optimal bound  (true upper bound)", pomdp)

    if args.results_dir:
        for name, path in [
            ("Base Qwen3.5-4B", args.results_dir / "results.jsonl"),
        ]:
            if path.exists():
                report(name, load_eval(path))

    print("\n--- Summary ---")
    g_mean = np.mean([r["score_vs_optimal"] for r in greedy])
    p_mean = np.mean([r["score_vs_optimal"] for r in pomdp])
    print(f"  Greedy-Bayesian : {g_mean:.4f}")
    print(f"  POMDP-optimal   : {p_mean:.4f}")
    print(f"  Gain from exploration: +{p_mean - g_mean:.4f}")


if __name__ == "__main__":
    main()
