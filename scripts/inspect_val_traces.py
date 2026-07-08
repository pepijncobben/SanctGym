"""
Diagnose the itpd_sdpo validation-reward drift (step 0 -> step 10 went DOWN).

Run ON THE POD from ~/SanctGym:
    python3 inspect_val_traces.py \
        --run outputs/itpd_sdpo/qwen3-4b_sdpo_itpd_20260708.141321 \
        --steps 0 10

The validation set is fixed, so step 0 vs step 10 is an apples-to-apples behavioral
diff. We're checking four hypotheses for why validation reward fell:
  (A) bad play        -- model defects/cooperates worse; payoff genuinely lower
  (B) unparseable     -- output truncated mid-<think>, no move extracted (parsed drops)
  (C) rambling longer -- response_length up, hitting the 4096 clip more, truncating moves
  (D) opening shift   -- round-1 behavior changed (masked in loss, but weights are shared)

It prints aggregate stats per step, then dumps a few side-by-side example transcripts
(same prompt index) so you can eyeball what actually changed.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def get_text(row):
    """validation_generations rows vary in schema across verl versions; find the output text."""
    for k in ("output", "response", "generation", "completion", "text", "outputs"):
        if k in row:
            v = row[k]
            return v[0] if isinstance(v, list) and v else v
    # fall back: longest string value
    strs = [(len(v), v) for v in row.values() if isinstance(v, str)]
    return max(strs)[1] if strs else ""


def get_input(row):
    for k in ("input", "prompt", "inputs", "question"):
        if k in row:
            v = row[k]
            return v[0] if isinstance(v, list) and v else v
    return ""


MOVE_RE = re.compile(r"\b([ABCD]|Cooperate|Defect|C|D)\b")


def last_move(text, tail_chars=200):
    """Heuristic: the move is usually the last single-token line. Look at the tail."""
    tail = text[-tail_chars:]
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if len(ln) <= 12 and MOVE_RE.fullmatch(ln.replace(".", "").strip() or ""):
            return ln
    m = MOVE_RE.findall(tail)
    return m[-1] if m else None


def has_closing_think(text):
    return "</think>" in text


def summarize(step, rows):
    n = len(rows)
    lens = [len(get_text(r)) for r in rows]
    moves = Counter()
    n_closed_think = 0
    n_move_found = 0
    for r in rows:
        t = get_text(r)
        if has_closing_think(t):
            n_closed_think += 1
        mv = last_move(t)
        if mv:
            n_move_found += 1
            moves[mv.upper()] += 1
    print(f"\n===== step {step}: {n} records =====")
    print(f"  mean output chars : {sum(lens)/n:,.0f}   (max {max(lens):,})")
    print(f"  closed </think>   : {n_closed_think}/{n}  ({n_closed_think/n:.0%})  "
          f"<- low => rambling/truncated mid-think")
    print(f"  final move found  : {n_move_found}/{n}  ({n_move_found/n:.0%})")
    print(f"  final-move dist   : {dict(moves.most_common())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[0, 10])
    ap.add_argument("--n_examples", type=int, default=3)
    args = ap.parse_args()

    data = {}
    for s in args.steps:
        path = f"{args.run}/validation_generations/{s}.jsonl"
        data[s] = load(path)
        summarize(s, data[s])

    # side-by-side examples on the same prompt index
    a, b = args.steps[0], args.steps[-1]
    print(f"\n\n########## SAME-PROMPT DIFF: step {a} vs step {b} ##########")
    n = min(len(data[a]), len(data[b]))
    for i in range(min(args.n_examples, n)):
        print(f"\n---------- prompt #{i} ----------")
        print("PROMPT (truncated):")
        print("   " + get_input(data[a][i])[:400].replace("\n", "\n   "))
        for s in (a, b):
            t = get_text(data[s][i])
            print(f"\n  [step {s}] {len(t)} chars | move={last_move(t)} | closed_think={has_closing_think(t)}")
            # show head + tail of the response
            head = t[:500].replace("\n", "\n     ")
            tail = t[-500:].replace("\n", "\n     ")
            print("     HEAD:", head)
            print("     ...")
            print("     TAIL:", tail)


if __name__ == "__main__":
    main()
