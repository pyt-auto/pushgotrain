"""One training iteration of a chain: self-play, validate, train, gate.

This is the body of pushgo/az/coach.py `Coach._learn_loop`, step for step, with
three differences a chain needs:

1. The iteration number `it` is the chain's GLOBAL count, not a per-process
   loop index. Self-play randomness is keyed on (seed, it, game), and workers
   reload the net when `it` changes, so a resumed job neither replays an
   earlier iteration's games nor plays on stale weights. (Calling Coach.learn
   one iteration at a time would get both wrong: its index restarts at 0.)
2. Every game is checked by validate.GameValidator before it enters the
   replay window; a failing game is dropped and reported.
3. The gate's RNG is re-seeded from (seed, it), so an iteration's outcome
   depends only on the state it starts from. (Defensive today: the settle
   recipes gate with deterministic Gumbel search at a fixed komi, which draws
   no random numbers, so removing the re-seed changes nothing measurable.)
   A chain split across jobs trains exactly the net an unbroken chain would;
   tests/test_live_chain.py checks that bit for bit.

Everything else (the sliding window, the pre-train snapshot, NNetWrapper.train,
Coach.arena with the score-blended predict, accept/revert, the Wilson interval,
settle and retention telemetry) calls the same pushgo code the Coach uses.
"""
from __future__ import annotations

import os
import random
import time
from contextlib import nullcontext

from pushgo.az import parallel
from pushgo.az.coach import _sum_settle_infos

from . import replay as replay_io
from .poolwatch import watched_map


class ChainTrainer:
    """Holds a Coach (for its configuration and helpers), the self-play pool,
    and the replay window in both forms (light, for saving; rebuilt, for training)."""

    def __init__(self, coach, pool, validator, base_rules, seed: int, *,
                 log=print, stall_secs: float = 3600.0, beat_secs: float = 600.0,
                 watch=None):
        self.coach = coach
        self.log = log
        self.watch = watch               # live/phasewatch.PhaseWatch for the steps after self-play
        self.stall_secs = stall_secs     # no game finished for this long -> fail the job
        self.beat_secs = beat_secs       # self-play progress + memory heartbeat
        self.pool = pool
        self.validator = validator
        self.base_rules = base_rules
        self.seed = seed
        self.conditioned = bool(coach.selfplay_build and coach.selfplay_build.get("komi_conditioned"))
        self.light_window: list[list[tuple]] = []

    def load_window(self, light_buckets) -> None:
        self.light_window = list(light_buckets)[-self.coach.replay_window:]
        self.coach.replay.clear()
        for b in self.light_window:
            self.coach.replay.append(replay_io.to_training(b, self.base_rules, self.conditioned))

    def _phase(self, name: str, it: int):
        return self.watch.phase(name, label=f"iter {it}: ") if self.watch else nullcontext()

    def _selfplay(self, it: int):
        c = self.coach
        c.net.save_checkpoint(c.checkpoint_dir, "selfplay_net.pt")
        wpath = os.path.join(c.checkpoint_dir, "selfplay_net.pt")
        tasks = [(wpath, it, self.seed, it, g) for g in range(c.games_per_iter)]
        if self.pool.pool is not None:
            return watched_map(self.pool.pool, parallel._play, tasks,
                               stall_secs=self.stall_secs, beat_secs=self.beat_secs,
                               log=self.log, label=f"iter {it}: ")
        return [parallel._play(t) for t in tasks]

    def run(self, it: int) -> tuple[dict, list[dict]]:
        """Run iteration `it`; returns (summary, per-game records)."""
        c = self.coach
        t0 = time.perf_counter()
        results = self._selfplay(it)
        sp_secs = time.perf_counter() - t0
        with self._phase("check games", it):
            valid, dropped = self.validator.split(results)
            bucket, cap_hits, infos = parallel._aggregate(valid, self.pool.payload)
            light_bucket = [e for r in sorted(valid, key=lambda r: r[0]) for e in r[1]]

            if not bucket:
                raise RuntimeError(f"iteration {it}: every game failed validation: {dropped[:3]}")
            c.replay.append(bucket)
            self.light_window.append(light_bucket)
            while len(c.replay) > c.replay_window:
                c.replay.popleft()
                self.light_window.pop(0)
            train_examples = [e for b in c.replay for e in b]

        t1 = time.perf_counter()
        with self._phase("train", it):
            c.net.save_checkpoint(c.checkpoint_dir, "prev.pt")
            prev = c.make_net()
            prev.load_checkpoint(c.checkpoint_dir, "prev.pt")
            trace = c.net.train(train_examples, epochs=c.train_epochs, batch_size=c.batch_size)
        train_secs = time.perf_counter() - t1

        t2 = time.perf_counter()
        with self._phase("gate", it):
            c.rng = random.Random(f"{self.seed}:gate:{it}")
            if c.arena_games:
                new_wins = c.arena(c._blended_predict(c.net), c._blended_predict(prev), c.arena_games)
                accepted = new_wins / c.arena_games >= c.accept_threshold
            else:
                new_wins, accepted = 0, True
            if not accepted:
                c.net.load_checkpoint(c.checkpoint_dir, "prev.pt")    # revert, as the Coach does
        gate_secs = time.perf_counter() - t2

        n_valid = len(valid)
        summary = {
            "iter": it,
            "examples": len(bucket),
            "games": n_valid,
            "dropped_games": len(dropped),
            "cap_hit_rate": cap_hits / max(1, n_valid),
            "selfplay_secs": round(sp_secs, 2),
            "train_secs": round(train_secs, 2),
            "gate_secs": round(gate_secs, 2),
            "loss_start": trace[0] if trace else None,
            "loss_end": trace[-1] if trace else None,
            "arena_new_wins": new_wins,
            "accepted": accepted,
        }
        if dropped:
            summary["dropped"] = [{"game": g, "problems": p[:5]} for g, p in dropped]
        if infos:
            summary["settle"] = _sum_settle_infos(infos)
        c._attach_retention(summary)
        if c.arena_games:
            from pushgo.stats import wilson
            p, lo, hi = wilson(new_wins, c.arena_games)
            summary["arena_winrate"] = p
            summary["arena_ci"] = [lo, hi]
        summary["iteration_secs"] = round(time.perf_counter() - t0, 2)

        games = [{"iter": it, "game": r[0], "plies": r[2], "hit_cap": bool(r[3]),
                  "komi": r[1][0][2] if r[1] else None,
                  "settled_margin": (r[4] or {}).get("settled_margin"),
                  "raw_margin": (r[4] or {}).get("raw_margin"),
                  "examples": len(r[1])} for r in sorted(valid, key=lambda r: r[0])]
        return summary, games
