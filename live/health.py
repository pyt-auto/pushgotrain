"""Health bands for one training iteration.

A chain job checks every iteration against these bands. An iteration outside
them HALTS the chain: the job publishes what it has (so the bad iteration is on
record), marks the chain state `halted`, and fails; the watchdog then raises an
alarm and never restarts a halted chain. A person clears `halted` by hand after
looking.

The bands are deliberately loose first guesses (Phase 3 is where they get
tuned): each one catches a broken run, not a weak one.
"""
from __future__ import annotations

import math

MIN_GAME_SHARE = 0.9       # valid games / games asked for
MAX_DROPPED = 0            # games that failed the engine replay check
MAX_CAP_HIT_RATE = 0.25    # share of games that hit the ply cap
MAX_LOSS_RISE = 1.5        # loss at the end of training / at the start


def check_iteration(summary: dict, games_expected: int) -> list[str]:
    """Return the problems with one iteration summary (empty = healthy)."""
    problems = []
    games = summary.get("games", 0)
    if games < MIN_GAME_SHARE * games_expected:
        problems.append(f"only {games} of {games_expected} games were valid")
    dropped = summary.get("dropped_games", 0)
    if dropped > MAX_DROPPED:
        problems.append(f"{dropped} games failed the engine replay check")
    cap = summary.get("cap_hit_rate", 0.0)
    if cap > MAX_CAP_HIT_RATE:
        problems.append(f"{cap:.0%} of games hit the ply cap (band {MAX_CAP_HIT_RATE:.0%})")
    lo, hi = summary.get("loss_start"), summary.get("loss_end")
    if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)):
        problems.append(f"training loss missing or not finite ({lo} -> {hi})")
    elif lo > 0 and hi > MAX_LOSS_RISE * lo:
        problems.append(f"training loss rose {lo:.3f} -> {hi:.3f}")
    # Not a band: the recipe's komi-retention alarm is sticky ("erosion occurred
    # at least once") and fired by iteration 4 in every earlier run of this recipe, so it would halt
    # every chain. It stays in summaries.json as telemetry.
    return problems
