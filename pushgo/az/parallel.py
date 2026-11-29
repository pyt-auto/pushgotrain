"""Reproducible multiprocess self-play (ROADMAP P6-2) — the CPU-scaling lever for
7x7 (torch here is CPU-only, so near-linear-in-cores self-play beats batched
inference on this box).

**Reproducibility design.** Each game's randomness is keyed PER GAME on
`(master_seed, iter, game_index)` via a `random.Random`, and ALL MCTS randomness
flows through that rng (Dirichlet/Gumbel/tie-breaks — verified in `mcts.py`); each
worker forces `torch.set_num_threads(1)` so the net forward is deterministic. So a
game's examples depend ONLY on `(master_seed, iter, game_index)` — independent of
worker count and of completion order. The parent aggregates examples sorted by
game_index, so the trained net is **bit-identical for any number of workers**.

This is a NEW, freshly-pinned determinism baseline (per-game rng), distinct from the
single-process shared-rng path the Coach uses by default (P6_PLAN.md Decision B). It
does NOT change the default path or any existing 5x5 result.

Windows-safe: module-level worker fns + a `spawn` Pool created from inside the
launcher's `__main__` guard.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import random

from .selfplay import selfplay_game

# Per-process worker state (built once per worker, weights reloaded per iteration).
_STATE: dict = {}


def _build(payload):
    """Reconstruct (game, net wrapper) in a worker from a picklable payload."""
    from ..engine import Rules
    from .game import PushGoGame
    from .wrapper import NNetWrapper, encode_komi
    rules = Rules(size=payload["size"], komi=payload["komi"], **payload["rule_flags"])
    game = PushGoGame(rules=rules, ply_cap=payload["ply_cap"])
    # A komi-conditioned run's net is a 5-plane net (encode_komi); it MUST be built
    # to match or the selfplay_net.pt checkpoint won't load into the worker (P5-5b).
    # Same for the K4 score-dist head: the worker's net must carry it or the
    # strict load of a head-on checkpoint crashes the pool.
    kw = dict(score_dist=bool(payload.get("score_dist")))
    if payload.get("komi_conditioned"):
        net = NNetWrapper(game, channels=payload["channels"], blocks=payload["blocks"],
                          encoder=encode_komi, in_planes=5, **kw)
    else:
        net = NNetWrapper(game, channels=payload["channels"], blocks=payload["blocks"],
                          **kw)
    return game, net


def _init_worker(payload):
    import faulthandler
    import torch
    faulthandler.enable()                       # dump a C-level traceback on a worker fatal signal
    torch.set_num_threads(1)                    # single-thread => deterministic forward
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:                           # noqa: BLE001 - best effort; threads=1 is the guarantee
        pass
    game, net = _build(payload)
    _STATE.update(game=game, net=net, params=payload["params"], ver=None)


def _play(task):
    weights_path, ver, master_seed, it, g = task
    st = _STATE
    if st["ver"] != ver:                        # weights change each iteration
        folder, fname = os.path.split(weights_path)
        st["net"].load_checkpoint(folder or ".", fname)
        st["ver"] = ver
    rng = random.Random(f"{master_seed}:{it}:{g}")
    # Margin-blended leaf eval (P5-5d), mirroring Coach._blended_predict: with
    # score_utility == 0 the worker passes the net's plain predict itself.
    if st["params"].get("score_utility"):
        from .mcts import score_utility_predict
        scale = (st["params"].get("score_scale")
                 or float(st["game"].n ** 2))
        predict = score_utility_predict(st["net"].predict_full,
                                        coeff=st["params"]["score_utility"],
                                        scale=scale)
    else:
        predict = st["net"].predict
    ex, ply, hit, info = selfplay_game(st["game"], predict, st["params"], rng)
    # Light transport: strip each example to (board bytes, to_play, komi, pi, z, own,
    # score); the encoder only needs board + to_play (+ komi for a komi-conditioned
    # net), so we avoid pickling the history set. own/score are the P2-7 self-play
    # targets. komi rides along so _aggregate can rebuild the Position at the game's
    # (possibly per-game sampled) komi; for a fixed-komi run it is just payload["komi"].
    light = [(bytes(b.board), int(b.to_play), float(b.rules.komi), list(pi), z, list(own), score)
             for (b, pi, z, own, score) in ex]
    return g, light, ply, int(hit), info


def _aggregate(results, payload):
    """Sort worker results by game index and rebuild minimal training Positions.
    Returns (bucket, cap_hits, infos) — `infos` are the per-game settle info
    dicts (P5-5d) in game-index order (empty dicts dropped), so the Coach's
    metric aggregation is worker-count- and completion-order-independent."""
    import dataclasses
    from ..engine import Position, Rules
    results = sorted(results, key=lambda r: r[0])     # game index -> order-deterministic
    base_rules = Rules(size=payload["size"], komi=payload["komi"], **payload["rule_flags"])
    conditioned = bool(payload.get("komi_conditioned"))
    bucket, cap_hits, infos = [], 0, []
    for _g, light, _ply, hit, info in results:
        cap_hits += hit
        if info:
            infos.append(info)
        for board_bytes, to_play, komi, pi, z, own, score in light:
            # minimal Position (board + to_play only); the encoder reads nothing
            # else EXCEPT komi for a komi-conditioned net -> rebuild the Rules at the
            # game's komi so encode_komi sees the right value. A fixed-komi run uses
            # base_rules unchanged (komi == payload["komi"]), so it stays byte-identical.
            rules = dataclasses.replace(base_rules, komi=komi) if conditioned else base_rules
            bucket.append(
                (Position.from_minimal(rules, board_bytes, to_play), pi, z, own, score))
    return bucket, cap_hits, infos


class SelfPlayPool:
    """A PERSISTENT worker pool reused across training iterations, so the spawn +
    torch-import cost (~seconds/worker) is paid ONCE, not every iteration. Workers
    reload the net only when the iteration (version) changes."""

    def __init__(self, payload, workers):
        self.payload = payload
        self.workers = workers
        if workers and workers > 1:
            ctx = mp.get_context("spawn")
            self.pool = ctx.Pool(processes=workers, initializer=_init_worker,
                                 initargs=(payload,))
        else:
            _init_worker(payload)              # in-process (W<=1): build state once
            self.pool = None

    def run(self, weights_path, n_games, it, master_seed):
        """One iteration's self-play -> (bucket, cap_hits, infos),
        worker-count-independent."""
        tasks = [(weights_path, it, master_seed, it, g) for g in range(n_games)]
        results = (self.pool.map(_play, tasks, chunksize=1) if self.pool
                   else [_play(t) for t in tasks])
        return _aggregate(results, self.payload)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def parallel_self_play(payload, weights_path, n_games, it, master_seed, workers):
    """One-shot convenience (spins a pool, runs one iteration, closes). For
    persistent use across iterations build a `SelfPlayPool` and call `.run` per
    iteration. Used only by tests today (the Coach builds a SelfPlayPool directly)."""
    with SelfPlayPool(payload, workers) as sp:
        return sp.run(weights_path, n_games, it, master_seed)
