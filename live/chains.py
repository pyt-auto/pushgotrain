"""The chains the watchdog keeps alive, and how fast each one may go.

A chain's name is its rule (the real recipe, seed 0); tiny test chains are
never listed, so the watchdog leaves them alone.

    enabled        the watchdog starts and restarts this chain
    max_jobs       stop starting jobs once the chain has run this many (a cap,
                   not a target: the recipe's --iters still decides `done`)
    min_gap_hours  hours from the end of one job to the start of the next.
                   0 = each job starts the next itself (full speed);
                   > 0 = jobs never start the next, the watchdog does once the
                   gap has passed (a low, steady pace).

Phase 3 runs one chain at a low cap: 5x5 wall, one job a day, seven jobs.
"""
from __future__ import annotations

CHAINS: dict[str, dict] = {
    "wall5": {"enabled": True, "max_jobs": 7, "min_gap_hours": 24},
}

# What a dispatched job is given (chain.yml inputs). Blank = the recipe's own value.
JOB_INPUTS = {"tiny": "false", "target_iters": "", "iters_per_job": "",
              "budget_secs": "18900", "chain_next": "true"}


def wants_next_job(chain: str, state: dict) -> bool:
    """Should the job that just ended start the chain's next job itself?"""
    if state.get("done") or state.get("halted"):
        return False
    cfg = CHAINS.get(chain)
    if cfg is None:                      # a chain run by hand (tiny tests): no pacing
        return True
    return cfg["min_gap_hours"] == 0 and state["job"] < cfg["max_jobs"]
