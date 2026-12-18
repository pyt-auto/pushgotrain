"""Watch the main process after self-play: heartbeat, and fail fast with a stack dump.

Self-play has its own watch (poolwatch.py). The rest of an iteration (checking
the games, training, the gate) runs in the main process, and that is where the
wrap7 jobs that ran into the 350-minute `timeout-minutes` were stuck: their
self-play heartbeats reached 82-95 of 96 games, then the log said nothing for
five hours until GitHub cancelled the job. All 16 such hangs (2026-11-30 to
2026-12-11) came in the first iteration after a resume, and a retry of the same
iteration finished in normal time. Nothing said where they were stuck.

(Found with this watch, 2026-12-17: they were not stuck but slow. Training ran
at a steady 1.00 cores for hours on Intel runners, where subnormal weights made
it 17x slower; live/denormal.py is the fix. The watch stays as the guard for a
real hang.)

PhaseWatch: while a phase is open, a daemon thread looks every `poll_secs` and

  * logs a heartbeat every `beat_secs`: the phase, how long it has run, the CPU
    the process used since the last beat (in cores), free memory, swap in use
    and new major page faults, so a slow phase, a blocked one and a thrashing
    one look different in the log;
  * fails the job if the process used less than `idle_cpu` cores over the last
    `idle_secs`: every phase is CPU work in this process, so near-zero CPU
    means it is blocked (a deadlock, or waiting on swap).

arm_deadline: a backstop for the case the thread cannot see. If the main thread
is stuck inside C code holding the GIL, no Python thread runs, so there are no
heartbeats and no idle check. faulthandler's timer is a C thread that needs no
GIL: at the deadline (set from the job's time budget, so it fires before
GitHub's timeout cancels the job in silence) it dumps every thread's stack and
exits 1.

Failing = log the reason, dump every thread's Python stack, exit the process.
A failed job publishes nothing past the last release and the watchdog retries
the chain, as it does for any failed job.

Neither touches the net, the replay window or any random generator (the thread
reads only clocks, /proc and resource counters), so a watched job trains bit for
bit the net an unwatched one would.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager

from .poolwatch import _meminfo_mb, memory_line

EXIT_CODE = 3            # the idle check's exit; the faulthandler deadline exits 1


def arm_deadline(secs: float) -> None:
    """Dump every thread's stack and exit 1 if the process is still running after `secs`."""
    faulthandler.dump_traceback_later(secs, exit=True, file=sys.stderr)


def disarm_deadline() -> None:
    faulthandler.cancel_dump_traceback_later()


def _major_faults() -> int | None:
    try:
        import resource                     # not on Windows
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_majflt


def _swap_used_mb() -> int | None:
    total, free = _meminfo_mb("SwapTotal"), _meminfo_mb("SwapFree")
    return None if total is None or free is None else total - free


def _dump_and_exit(message: str, log) -> None:
    log(message)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
    sys.stderr.flush()
    os._exit(EXIT_CODE)


class PhaseWatch:
    """Open a phase with `with watch.phase("train", label="iter 5: "):`."""

    def __init__(self, *, log=print, beat_secs: float = 600.0, idle_secs: float = 900.0,
                 idle_cpu: float = 0.05, poll_secs: float = 5.0,
                 clock=time.monotonic, cpu=time.process_time, on_stall=None):
        self.log = log
        self.beat_secs = beat_secs
        self.idle_secs = idle_secs
        self.idle_cpu = idle_cpu
        self.poll_secs = poll_secs
        self.clock = clock
        self.cpu = cpu
        self.on_stall = on_stall or _dump_and_exit
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._phase: str | None = None

    @contextmanager
    def phase(self, name: str, label: str = ""):
        now, cpu = self.clock(), self.cpu()
        with self._lock:
            self._phase, self._label = name, label
            self._since = self._beat_at = now
            self._cpu_at_beat = cpu
            self._faults_at_beat = _major_faults()
            self._samples = deque([(now, cpu)])
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="phasewatch", daemon=True)
            self._thread.start()
        try:
            yield
        finally:
            with self._lock:
                self._phase = None

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.poll_secs + 1)

    def _run(self) -> None:
        while not self._stop.wait(self.poll_secs):
            message = self.check()
            if message:
                self.on_stall(message, self.log)
                return

    def _state(self, now: float, cpu: float) -> str:
        cores = (cpu - self._cpu_at_beat) / max(now - self._beat_at, 1e-9)
        parts = [f"{self._label}{self._phase} {now - self._since:.0f}s",
                 f"cpu {cores:.2f} cores", memory_line(())]
        swap = _swap_used_mb()
        if swap is not None:
            parts.append(f"swap used {swap} MB")
        faults = _major_faults()
        if faults is not None and self._faults_at_beat is not None:
            parts.append(f"major faults +{faults - self._faults_at_beat}")
        return "; ".join(parts)

    def check(self) -> str | None:
        """One look: logs a heartbeat when one is due; returns a failure message or None."""
        with self._lock:
            if self._phase is None:
                return None
            now, cpu = self.clock(), self.cpu()
            s = self._samples
            s.append((now, cpu))
            while len(s) > 1 and s[1][0] <= now - self.idle_secs:
                s.popleft()
            t_old, cpu_old = s[0]
            if now - t_old >= self.idle_secs:
                used = (cpu - cpu_old) / (now - t_old)
                if used < self.idle_cpu:
                    return (f"STALL: {self._state(now, cpu)}. The process used {used:.3f} CPU "
                            f"cores over the last {now - t_old:.0f}s (blocked: a deadlock or "
                            f"waiting on swap); dumping every thread's stack and exiting {EXIT_CODE}")
            if now - self._beat_at >= self.beat_secs:
                self.log(self._state(now, cpu))
                self._beat_at, self._cpu_at_beat = now, cpu
                self._faults_at_beat = _major_faults()
            return None
