# ItBig6 run analysis

Validation steps logged: [0, 6, 12, 18, 24, 30, 36, 42, 48, 54]

## Per-game π_A vs p* (first vs last validation step)

| Game | n | parse@first | parse@last | π_A@first | π_A@last | p* | |π_A−p*|@first | |π_A−p*|@last |
|---|---|---|---|---|---|---|---|---|
| pd | 40 | 1.000 | 1.000 | 0.210 | 0.122 | — | — | — |
| chicken | 40 | 1.000 | 0.975 | 0.441 | 0.439 | 0.478 | 0.320 | 0.452 |
| stag | 40 | 0.950 | 0.975 | 0.421 | 0.562 | 0.502 | 0.500 | 0.423 |
| bos | 40 | 0.975 | 0.950 | 0.512 | 0.600 | 0.309 | 0.366 | 0.483 |
| coord | 40 | 1.000 | 0.975 | 0.873 | 0.875 | 0.320 | 0.596 | 0.586 |
| harmony | 40 | 1.000 | 0.975 | 0.941 | 0.904 | — | — | — |

**Interpretation cues:**
- Mixed-NE games (chicken, stag, bos, coord): success = π_A → p*, |π_A − p*| → 0.
- Dominant-strategy games (pd, harmony): p* is nan; success = π_A → 1.0 for harmony (A dominant), → 0.0 for pd (B dominant).
- If parse_rate stays low across steps, the model is failing to emit actions — fix prompt/budget/thinking before reading any other signal.

![π_A curves](itbig6_pi_a_curves.png)
![distance curves](itbig6_distance_curves.png)
