"""Run ONE chain job against the GitHub store (called by .github/workflows/chain.yml).

    python -m live.run_chain_gh --repo OWNER/NAME --rule wall5 --tiny \
        --target-iters 3 --iters-per-job 1 --workers 2

Resumes from the chain's latest release, runs until the time guard (or
--iters-per-job), publishes, commits state/<chain>.json, and writes
`done=`, `iter=` and `next=true|false` to $GITHUB_OUTPUT. `next` (live/chains.py)
decides whether this job dispatches the next one or leaves it to the watchdog.
A chain halted by the health bands (live/health.py) exits 1. Needs GH_TOKEN in the environment and a
checkout of the repository as the working directory.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    from live import recipe
    from live.chain import run_job
    from live.chains import wants_next_job
    from live.gh_store import GhCli, GitHubStore

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True, help="OWNER/NAME of the training repository")
    ap.add_argument("--checkout", default=".", help="checkout of that repository (state/ lives here)")
    ap.add_argument("--rule", default="wall5", choices=sorted(recipe.RECIPES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true", help="shrunken recipe (a test chain)")
    ap.add_argument("--target-iters", type=int, default=None, help="override the recipe's --iters")
    ap.add_argument("--iters-per-job", type=int, default=None)
    ap.add_argument("--publish-every", type=int, default=4)
    ap.add_argument("--budget-secs", type=float, default=5.25 * 3600)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--no-push", action="store_true", help="commit state but do not push (testing)")
    a = ap.parse_args(argv)

    overrides = dict(recipe.TINY) if a.tiny else {}
    if a.target_iters is not None:
        overrides["--iters"] = str(a.target_iters)
    chain = a.rule + ("-tiny" if a.tiny else "")
    store = GitHubStore(GhCli(a.repo), a.checkout, push=not a.no_push)
    workdir = tempfile.mkdtemp(prefix="chain-")
    state = run_job(store, chain, a.rule, workdir=workdir, seed=a.seed, workers=a.workers,
                    threads=a.threads, overrides=overrides, budget_secs=a.budget_secs,
                    max_iters=a.iters_per_job, publish_every=a.publish_every)
    nxt = wants_next_job(chain, state)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"done={'true' if state['done'] else 'false'}\niter={state['iter']}\n"
                    f"next={'true' if nxt else 'false'}\n")
    if state.get("halted"):
        print(f"[{chain}] HALTED at iter {state['halted']['iter']}: "
              f"{'; '.join(state['halted']['problems'])}")
        return 1                      # a failed run; the watchdog raises the alarm
    print(f"[{chain}] job done: iter {state['iter']}, latest {state['latest_tag']}, "
          f"chain {'finished' if state['done'] else 'continues'}"
          f"{'' if nxt or state['done'] else ' (the watchdog starts the next job)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
