"""Self-play under a watch: fail fast instead of hanging until the job's time cap.

`multiprocessing.Pool.map` waits forever when a worker process dies mid-task
(SIGKILL from the kernel's OOM killer, say): the pool quietly starts a new
worker, but the dead one's task never returns a result. On GitHub Actions that
showed up as wrap7 jobs that logged nothing after their start line and were
cancelled at the 350-minute `timeout-minutes` (6 of the first 28 jobs). A retry
of the same iteration replays the same games (randomness is keyed on
(seed, iter, game)) and finished in normal time, so the games were not the cause.

`watched_map` submits each task with `apply_async` and collects the results in
task order, so what it returns is exactly what `pool.map(fn, tasks, chunksize=1)`
would have returned. While it waits it:

  * raises PoolStallError at once if a worker process dies (the pool's set of
    worker pids changes; the chain never sets maxtasksperchild, so a change
    means a death);
  * raises PoolStallError if no task finishes for `stall_secs`;
  * logs a heartbeat every `beat_secs`: tasks done, free memory, and each
    worker's resident memory, so the next failure says what happened.

A raised error fails the job; nothing is published, and the watchdog retries
the chain within the hour, as it does for any failed job.
"""
from __future__ import annotations

import os
import time


class PoolStallError(RuntimeError):
    pass


def _meminfo_mb(key: str) -> int | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def _rss_mb(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def _worker_pids(pool) -> list[int]:
    # Pool keeps its worker Process objects in `_pool`; stable since Python 2.
    return sorted(p.pid for p in getattr(pool, "_pool", []) if p.pid is not None)


def memory_line(pids) -> str:
    avail = _meminfo_mb("MemAvailable")
    parts = [f"mem avail {avail} MB" if avail is not None else "mem avail ?"]
    if pids:
        rss = [_rss_mb(p) for p in pids]
        parts.append("worker rss " + ",".join("?" if r is None else str(r) for r in rss) + " MB")
    me = _rss_mb(os.getpid())
    if me is not None:
        parts.append(f"main rss {me} MB")
    return "; ".join(parts)


def watched_map(pool, fn, tasks, *, stall_secs: float, beat_secs: float,
                log=print, label: str = "", poll_secs: float = 5.0,
                clock=time.monotonic) -> list:
    """`pool.map(fn, tasks, chunksize=1)`, but fails fast on a dead or stuck worker."""
    pids = _worker_pids(pool)
    pending = [pool.apply_async(fn, (t,)) for t in tasks]
    n = len(pending)
    t0 = last_progress = last_beat = clock()
    done = 0
    while True:
        now_done = sum(r.ready() for r in pending)
        now = clock()
        if now_done != done:
            done, last_progress = now_done, now
        if done == n:
            break
        cur = _worker_pids(pool)
        if cur != pids:
            dead = sorted(set(pids) - set(cur))
            raise PoolStallError(
                f"{label}self-play worker(s) {dead} died with {done}/{n} games done "
                f"after {now - t0:.0f}s (likely killed by the OOM killer); {memory_line(cur)}")
        if now - last_progress > stall_secs:
            raise PoolStallError(
                f"{label}no self-play game finished for {now - last_progress:.0f}s "
                f"({done}/{n} done after {now - t0:.0f}s); {memory_line(cur)}")
        if now - last_beat >= beat_secs:
            log(f"{label}self-play {done}/{n} games, {now - t0:.0f}s; {memory_line(cur)}")
            last_beat = now
        pending[[r.ready() for r in pending].index(False)].wait(poll_secs)
    return [r.get() for r in pending]     # .get() re-raises a worker exception, as map does
