"""Run chain jobs on this machine against a local store (development and CI).

Each job resumes from the store's last release, exactly as a GitHub job will.

    python -m live.run_chain_local --store C:/tmp/chainstore --tiny --jobs 2 --iters-per-job 1
    python -m live.run_chain_local --store C:/tmp/chainstore --rule wall5 --budget-secs 3600 \
        --workers 6 --init-from path/to/donor.pt

--tiny shrinks the recipe (live.recipe.TINY) so a job takes about a minute; a
tiny chain has its own recipe hash and can never resume a real one.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    from live import recipe
    from live.chain import run_job
    from live.state import LocalStore

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--store", required=True, help="local store directory")
    ap.add_argument("--rule", default="wall5", choices=sorted(recipe.RECIPES))
    ap.add_argument("--chain", default=None, help="chain name (default: the rule, plus -tiny)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--iters-per-job", type=int, default=None)
    ap.add_argument("--publish-every", type=int, default=4)
    ap.add_argument("--budget-secs", type=float, default=5.25 * 3600)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--target-iters", type=int, default=None, help="override the recipe's --iters")
    ap.add_argument("--init-from", default=None, help="donor weights for a NEW chain's first job")
    ap.add_argument("--workdir", default=None)
    a = ap.parse_args(argv)

    overrides = dict(recipe.TINY) if a.tiny else {}
    if a.target_iters is not None:
        overrides["--iters"] = str(a.target_iters)
    chain = a.chain or (a.rule + ("-tiny" if a.tiny else ""))
    store = LocalStore(a.store)
    workdir = a.workdir or os.path.join(a.store, "work")
    state = None
    for _ in range(a.jobs):
        state = run_job(store, chain, a.rule, workdir=workdir, seed=a.seed, workers=a.workers,
                        threads=a.threads, overrides=overrides, budget_secs=a.budget_secs,
                        max_iters=a.iters_per_job, publish_every=a.publish_every,
                        init_from=a.init_from)
        if state["done"]:
            break
    print(json.dumps(state, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
