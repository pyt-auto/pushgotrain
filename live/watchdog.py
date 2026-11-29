"""The watchdog: keeps each listed chain moving, and is the alarm.

Run every 30 minutes by .github/workflows/watchdog.yml. For each chain in
live/chains.py it reads state/<chain>.json and the chain's recent runs, then:

  * starts the next job once `min_gap_hours` have passed since the last job
    ended (this is also how a cancelled, timed-out, dropped or crashed job is
    recovered: no job ended, so the old end time stays and the job is due);
  * stops retrying after MAX_RETRIES failed attempts since the last job ended;
  * raises an alarm when a chain is halted (health bands), out of retries, or
    overdue (no job has ended for min_gap_hours + OVERDUE_HOURS).

The alarm is a FAILED watchdog run: GitHub emails a scheduled workflow's
failures to the person who last edited its cron line. Alarms are
edge-triggered: the open alarms are kept in state/_watchdog.json, and a run
fails only when a new one appears, so you get one email per problem, not one
every 30 minutes. An alarm that clears is dropped from the file, so it can
fire again.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAX_RETRIES = 2          # failed attempts since the last job ended before giving up
OVERDUE_HOURS = 14       # past min_gap_hours with no job ended = overdue
ACTIVE = {"queued", "in_progress", "waiting", "pending", "requested"}
WATCHDOG_STATE = "_watchdog"


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def run_title(chain: str) -> str:
    """The run-name chain.yml gives a run of `chain`."""
    return f"chain {chain}"


def decide(chain: str, cfg: dict, state: dict | None, runs: list[dict], now: datetime):
    """Return (dispatch: bool, alarms: {key: message}, status: str) for one chain.

    `runs` are chain.yml runs of this chain: {status, conclusion, createdAt}.
    """
    if not cfg.get("enabled"):
        return False, {}, "disabled"
    if state and state.get("done"):
        return False, {}, f"done at iter {state['iter']}"
    if state and state.get("halted"):
        h = state["halted"]
        return False, {f"{chain}:halted:{h['iter']}":
                       f"{chain} halted at iter {h['iter']}: {'; '.join(h['problems'])}"}, "halted"
    if state and state["job"] >= cfg["max_jobs"]:
        return False, {}, f"capped at {state['job']} jobs (iter {state['iter']})"
    if any(r["status"] in ACTIVE for r in runs):
        return False, {}, "job running or queued"

    ended = None
    if state:
        ended = _ts(state.get("job_finished") or state["updated"])
    since = [r for r in runs if ended is None or _ts(r["createdAt"]) > ended]
    failed = [r for r in since if r["status"] == "completed" and r["conclusion"] != "success"]
    alarms = {}
    if ended is not None and now - ended > timedelta(hours=cfg["min_gap_hours"] + OVERDUE_HOURS):
        alarms[f"{chain}:overdue:{ended.isoformat()}"] = (
            f"{chain}: no job has ended since {ended.isoformat()} "
            f"({(now - ended).total_seconds() / 3600:.0f} h)")
    if len(failed) > MAX_RETRIES:
        key = f"{chain}:failing:{ended.isoformat() if ended else 'start'}"
        alarms[key] = (f"{chain}: {len(failed)} failed attempts since the last job ended "
                       f"({', '.join(r['conclusion'] or '?' for r in failed)}); not retrying")
        return False, alarms, "out of retries"
    due = ended is None or now - ended >= timedelta(hours=cfg["min_gap_hours"])
    if not due:
        wait = ended + timedelta(hours=cfg["min_gap_hours"]) - now
        return False, alarms, f"next job in {wait.total_seconds() / 3600:.1f} h"
    why = "first job" if ended is None else ("retry" if failed else "due")
    return True, alarms, f"dispatch ({why}; {len(failed)} failed since last end)"


def update_alarms(saved: dict, current: dict) -> tuple[dict, list[str]]:
    """The alarm file's next contents, and the keys that are new (= fail the run)."""
    new = sorted(k for k in current if k not in saved)
    return dict(current), new


# -- GitHub side ---------------------------------------------------------
def _gh(*args: str) -> str:
    r = subprocess.run(["gh", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args[:3])} failed: {r.stderr.strip()[-500:]}")
    return r.stdout


def chain_runs(repo: str, chain: str, limit: int = 50) -> list[dict]:
    out = _gh("run", "list", "--repo", repo, "--workflow", "chain.yml", "--limit", str(limit),
              "--json", "status,conclusion,createdAt,displayTitle,databaseId")
    return [r for r in json.loads(out) if r["displayTitle"] == run_title(chain)]


def dispatch(repo: str, ref: str, chain: str, cfg: dict) -> None:
    from live.chains import JOB_INPUTS
    args = ["workflow", "run", "chain.yml", "--repo", repo, "--ref", ref, "-f", f"rule={chain}"]
    for k, v in JOB_INPUTS.items():
        args += ["-f", f"{k}={v}"]
    _gh(*args)


def main(argv=None) -> int:
    from live.chains import CHAINS
    from live.gh_store import GhCli, GitHubStore

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--checkout", default=".")
    ap.add_argument("--ref", default="main")
    ap.add_argument("--dry-run", action="store_true", help="decide and report; dispatch nothing")
    a = ap.parse_args(argv)

    store = GitHubStore(GhCli(a.repo), a.checkout, push=not a.dry_run)
    now = datetime.now(timezone.utc)
    lines, current = [], {}
    for chain, cfg in CHAINS.items():
        state = store.read_state(chain)
        go, alarms, status = decide(chain, cfg, state, chain_runs(a.repo, chain), now)
        current.update(alarms)
        if go and not a.dry_run:
            dispatch(a.repo, a.ref, chain, cfg)
        it = f"iter {state['iter']}, job {state['job']}" if state else "not started"
        lines.append(f"- **{chain}** ({it}): {status}")

    saved = (store.read_state(WATCHDOG_STATE) or {}).get("alarms", {})
    nxt, new = update_alarms(saved, current)
    if nxt != saved and not a.dry_run:
        store.write_state(WATCHDOG_STATE, {"alarms": nxt, "updated": now.isoformat(timespec="seconds")})

    report = ["## Chains", *lines, "", "## Alarms"]
    report += [f"- {'NEW ' if k in new else ''}{m}" for k, m in sorted(nxt.items())] or ["- none"]
    text = "\n".join(report)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    if new:
        print(f"::error::{len(new)} new alarm(s): " + " | ".join(nxt[k] for k in new))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
