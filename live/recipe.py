"""The sanctioned product recipe per rule, as run_az.py arguments.

Each recipe is the full flag set of the maintainer's sanctioned training run
for that rule. A chain may change only the machine knobs in CHAIN_SETS and the
measurements in CHAIN_DROPS below; the maintainer's tests fail if a recipe here
drifts from the sanctioned one.

Only settle recipes are listed (5x5 wall and cliff, 7x7 wrap). Recipes without
the end-of-game settle step train bots that are easy to exploit.
"""
from __future__ import annotations

import hashlib
import json

# rule key -> recipe tokens (run_az.py arguments)
RECIPES: dict[str, list[str]] = {
    "wall5": [
        "--game", "pushgo", "--size", "5", "--rule", "wall", "--komi", "0.5",
        "--komi-range", "-4", "10", "--seed", "0",
        "--channels", "64", "--blocks", "5", "--search", "gumbel", "--gumbel-actions", "16",
        "--iters", "150", "--games", "96", "--sims", "100", "--eval-sims", "100",
        "--arena-games", "16", "--replay-window", "8", "--epochs", "5", "--temp-threshold", "16",
        "--strength-probe", "8", "--uct-sims", "1200", "--vs-random", "40", "--vs-uct", "40",
        "--settle-selfplay", "--score-utility", "0.25", "--settle-max-states", "100000",
        "--retention-buckets", "1.5", "6.5", "--retention-alarm", "0.05", "3",
    ],
    "cliff5": [
        "--game", "pushgo", "--size", "5", "--rule", "cliff", "--komi", "0.5",
        "--komi-range", "-4", "10", "--seed", "0",
        "--channels", "64", "--blocks", "5", "--search", "gumbel", "--gumbel-actions", "16",
        "--iters", "150", "--games", "96", "--sims", "100", "--eval-sims", "100",
        "--arena-games", "16", "--replay-window", "8", "--epochs", "5", "--temp-threshold", "16",
        "--strength-probe", "8", "--uct-sims", "1200", "--vs-random", "40", "--vs-uct", "40",
        "--settle-selfplay", "--score-utility", "0.25", "--settle-max-states", "100000",
        "--retention-buckets", "1.5", "6.5", "--retention-alarm", "0.05", "3",
    ],
    # The last sanctioned 7x7 wrap queue (train_kc_7x7_wrap_queue.ps1 at 50f7b0d) plus
    # --settle-selfplay (maintainer decision 2026-11-30, docs/WRAP7_PLAN.md decision 3).
    # No retention gauge: its komi buckets were fitted at 5x5 and 7x7's fair komi is unknown.
    "wrap7": [
        "--game", "pushgo", "--size", "7", "--rule", "wrap", "--komi", "0.5",
        "--komi-range", "-4", "12", "--seed", "0",
        "--channels", "64", "--blocks", "8", "--search", "gumbel", "--gumbel-actions", "16",
        "--iters", "100", "--games", "96", "--sims", "120", "--eval-sims", "100",
        "--arena-games", "16", "--replay-window", "8", "--epochs", "5", "--temp-threshold", "20",
        "--strength-probe", "8", "--uct-sims", "800", "--vs-random", "40", "--vs-uct", "40",
        "--settle-selfplay", "--score-utility", "0.25", "--settle-max-states", "100000",
    ],
}

# Knobs a chain job sets itself (machine size, its own seed and paths).
CHAIN_SETS = ("--seed", "--workers", "--threads", "--allow-dirty",
              "--checkpoint-dir", "--bundle", "--init-from", "--init-weights-only")
# Knobs a chain job switches off, with the reason. These are the only recipe
# deviations; each one removes a measurement, never changes what is trained.
CHAIN_DROPS = {
    "--strength-probe": "0",   # read 100% vs UCT@1200 every iteration (Phase 1a); the ladder replaces it
    "--vs-random": "0",        # final ladder of a whole run; a chain job never ends a run
    "--vs-uct": "0",
}
# Knobs a tiny development config may shrink (run_chain_local --tiny, the tests).
# A shrunk recipe has a different recipe hash, so it can never resume a real chain.
SCALABLE = ("--games", "--sims", "--eval-sims", "--arena-games", "--epochs",
            "--channels", "--blocks", "--settle-max-states", "--iters",
            "--replay-window", "--gumbel-actions")

TINY = {"--games": "4", "--sims": "8", "--eval-sims": "8", "--arena-games": "2",
        "--epochs": "1", "--channels": "16", "--blocks": "1",
        "--settle-max-states": "2000", "--gumbel-actions": "4"}


def flags(tokens: list[str]) -> dict[str, list[str]]:
    """Ordered argv tokens -> {flag: [values]}; a valueless flag maps to []."""
    out: dict[str, list[str]] = {}
    cur = None
    for tok in tokens:
        if tok.startswith("--"):
            cur = tok
            out[cur] = []
        elif cur is None:
            raise ValueError(f"value {tok!r} before any flag")
        else:
            out[cur].append(tok)
    return out


def unflag(fl: dict[str, list[str]]) -> list[str]:
    return [t for k, v in fl.items() for t in (k, *v)]


def recipe_flags(rule: str, overrides: dict[str, str] | None = None) -> dict[str, list[str]]:
    """The recipe a chain job trains with: the sanctioned recipe, minus the chain's
    own knobs, with CHAIN_DROPS applied and any SCALABLE overrides."""
    if rule not in RECIPES:
        raise KeyError(f"unknown rule {rule!r}; known: {sorted(RECIPES)}")
    fl = flags(RECIPES[rule])
    for k in CHAIN_SETS:
        fl.pop(k, None)
    for k, v in CHAIN_DROPS.items():
        fl[k] = [v]
    for k, v in (overrides or {}).items():
        if k not in SCALABLE:
            raise ValueError(f"{k} is not a scalable knob; scalable: {SCALABLE}")
        fl[k] = [str(v)]
    return fl


def recipe_hash(fl: dict[str, list[str]]) -> str:
    """Stable hash of a recipe (flag order does not matter)."""
    blob = json.dumps(sorted((k, v) for k, v in fl.items()), separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def chain_argv(fl: dict[str, list[str]], *, seed: int, workers: int, threads: int,
               checkpoint_dir: str, init_from: str | None = None) -> list[str]:
    """Full run_az argv for build.capture: the recipe plus the chain's knobs.
    --allow-dirty because a chain is product-only and passes no --bundle."""
    argv = unflag(fl) + ["--seed", str(seed), "--workers", str(workers),
                         "--threads", str(threads), "--allow-dirty",
                         "--checkpoint-dir", checkpoint_dir]
    if init_from:
        argv += ["--init-from", init_from, "--init-weights-only"]
    return argv
