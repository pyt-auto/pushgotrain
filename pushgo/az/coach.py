"""Single-process AlphaZero self-play training loop (M3 step 2).

Like `mcts.py`, this stays **torch-free** by dependency injection: the Coach
takes a `net` (anything with `predict` / `train` / `save_checkpoint` /
`load_checkpoint` — the M2 `NNetWrapper`) and a `make_net` factory used to build
the eval opponent. The torch dependency lives entirely in the injected objects;
`coach.py` itself imports only the stdlib and the torch-free MCTS.

It speaks only the `Game` interface (`getInitBoard`, `getNextState`,
`getCanonicalForm`, `getGameEnded`, `stringRepresentation`), so the same loop
trains push-Go and the tic-tac-toe calibration game (M3 step 3) unchanged.

Per iteration: self-play N games → append to a sliding replay window → train →
**eval-gate** the new net against the pre-train snapshot (colour-swap paired
arena) → accept iff it clears the win threshold, else revert. Checkpoints each
iteration. The ply cap is enforced by the game's own `getGameEnded` (which scores
the board at the cap), so a game's cap-hit is recorded for the M3 §gate(b) work.

Self-play runs sequentially via `self_play_game` when `parallel_workers == 0`
(the default + the test path); with `parallel_workers > 0` it fans out to a
persistent `pushgo/az/parallel.SelfPlayPool` (P6-2). Both share the one torch-free
`selfplay.selfplay_game`, so `self_play_game` itself is bypassed under parallelism.
"""

from __future__ import annotations

import os
import random
import time
from collections import deque


def _sum_settle_infos(infos):
    """Aggregate per-game settle info dicts (P5-5d) into one per-iteration
    record. Integer counts are summed in game order (the pool path hands them
    over sorted by game index, the sequential path appends in play order) and
    every ratio is derived HERE, once, from integer numerators/denominators —
    so the sequential and parallel paths cannot drift and the result is
    worker-count-independent. Per-game (komi, raw_margin, settled_margin)
    triples ride along for post-hoc histograms (48/iter ≈ nothing)."""
    n = len(infos)
    ints = ("raw_groups", "raw_dead", "settled_groups", "settled_dead",
            "settled_unknown", "settle_plies", "vetoes", "epilogue_cap_hit",
            "from_cap", "winner_flip", "raw_len")
    out = {k: sum(i[k] for i in infos) for k in ints}
    out["games"] = n
    out["settle_secs"] = round(sum(i["settle_secs"] for i in infos), 2)
    out["raw_dead_frac"] = round(out["raw_dead"] / max(1, out["raw_groups"]), 4)
    out["settled_dead_frac"] = round(
        out["settled_dead"] / max(1, out["settled_groups"]), 4)
    out["flip_rate"] = round(out["winner_flip"] / max(1, n), 4)
    out["margins"] = [(i["komi"], i["raw_margin"], i["settled_margin"])
                      for i in infos]
    return out


class Coach:
    def __init__(self, game, net, make_net, *,
                 num_iters: int = 15, games_per_iter: int = 40,
                 mcts_sims: int = 50, eval_sims: int = 100,
                 c_puct: float = 1.5, dirichlet_alpha: float = 0.5,
                 dirichlet_eps: float = 0.25, temp_threshold: int = 10,
                 train_epochs: int = 10, batch_size: int = 64,
                 replay_window: int = 5, arena_games: int = 20,
                 accept_threshold: float = 0.55, augment_symmetries: bool = False,
                 strength_probe=None, search: str = "puct", gumbel_actions: int = 16,
                 gumbel_c_visit: float = 50.0,
                 parallel_workers: int = 0, master_seed: int = 0, selfplay_build=None,
                 komi_range=None, komi_tail=None, arena_komi_range=None,
                 settle=None, score_utility: float = 0.0, score_scale=None,
                 score_center=None, retention_buckets=None, retention_alarm=None,
                 checkpoint_dir: str = "checkpoints", rng=None):
        self.game = game
        self.net = net
        self.make_net = make_net
        self.num_iters = num_iters
        self.games_per_iter = games_per_iter
        self.mcts_sims = mcts_sims
        self.eval_sims = eval_sims
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.temp_threshold = temp_threshold
        self.train_epochs = train_epochs
        self.batch_size = batch_size
        self.replay_window = replay_window
        self.arena_games = arena_games
        self.accept_threshold = accept_threshold
        # 8× dihedral data augmentation in self-play (ROADMAP P1-5). Off by
        # default. Only enable for a game that implements `getSymmetries` AND an
        # encoder whose planes are symmetry-clean — the current 4-plane
        # [my,opp,empty,ones] encoder is, but a history/pass plane (P5-7) would
        # NOT be, because `transform_position` re-baselines history/passes.
        self.augment_symmetries = augment_symmetries
        # Optional per-iteration strength probe (ROADMAP P2-3): a callable
        # `probe(predict) -> dict` run on the finalized net each iteration; its
        # result is stored under summary["strength"] to build a strength curve.
        # Injected (not imported) so the Coach stays game-agnostic + torch-free —
        # the UCT anchor lives in the launch layer.
        self.strength_probe = strength_probe
        # Root search algorithm: "puct" (visit-count policy, temperature schedule
        # + Dirichlet noise) or "gumbel" (Gumbel-Top-k + Sequential Halving,
        # ROADMAP P2-6 — its own exploration, so no temp/Dirichlet). gumbel_actions
        # is the candidate count m.
        if search not in ("puct", "gumbel"):
            raise ValueError(f"unknown search {search!r}; use 'puct' or 'gumbel'")
        self.search = search
        self.gumbel_actions = gumbel_actions
        # σ(Q) scale for the Gumbel completed-Q policy target. The paper default
        # 50 over-peaks the target on noisy Q at low sims (it dominates the
        # logits); a smaller value keeps σ(Q) comparable to log-priors so the
        # target stays a gentle, robust adjustment of the prior.
        self.gumbel_c_visit = gumbel_c_visit
        # Multiprocess self-play (ROADMAP P6-2). parallel_workers>0 + a
        # selfplay_build payload (size/rule_flags/komi/ply_cap/channels/blocks)
        # switches the self-play phase to reproducible per-game-seeded workers
        # (pushgo/az/parallel.py) — a NEW determinism baseline keyed on
        # (master_seed, iter, game_index), independent of worker count. Default 0
        # keeps the bit-identical shared-rng sequential path.
        self.parallel_workers = parallel_workers
        self.master_seed = master_seed
        self.selfplay_build = selfplay_build
        # Komi-conditioned self-play (P5-5b): None (fixed komi) or (lo, hi) to draw
        # each self-play game's komi from that range so a komi-aware net learns to
        # play for the komi. Flows into the self-play params (both paths).
        self.komi_range = komi_range
        # Wide-komi TAIL (P5-5d K2): None (no tail) or (prob, lo, hi) — with
        # probability `prob` a self-play game's komi is drawn from the symmetric
        # half-integer tail ±[lo, hi] instead of komi_range, so wipeout games
        # (±n² beats every in-range komi) still produce komi-DECIDED outcomes.
        # Self-play only; the eval gate keeps arena_komi_range. Rides the same
        # params dict to the workers.
        self.komi_tail = komi_tail
        # Komi-RANDOMIZED eval gate (P5-5b): None (arena at the game's fixed komi)
        # or (lo, hi) to play each colour-swapped arena PAIR at a komi drawn from
        # the half-integers in that range, so checkpoint acceptance gates ALL-komi
        # strength — a fixed-komi arena can accept a net that improved at komi 0.5
        # but regressed elsewhere in a komi-conditioned run.
        self.arena_komi_range = arena_komi_range
        # Settle-before-scoring (P5-5d): None (raw-terminal targets, byte-
        # identical) or dict(veto_sims, settle_ply_cap, max_states) — finished
        # self-play games are played out past oracle-DEAD groups and the z /
        # ownership / score targets read the SETTLED board (selfplay.py).
        self.settle = settle
        # Margin-blended leaf eval in TRAINING self-play (P5-5d): 0.0 keeps the
        # plain net.predict; > 0 wraps predict_full with mcts.score_utility_
        # predict (v' = v + coeff*tanh(score/scale), scale default n²) so search
        # can prefer cleanup lines over the cached raw-terminal ±1. The arena
        # gates with the SAME blended predict, so accept/reject judges the agent
        # actually being trained.
        self.score_utility = score_utility
        self.score_scale = score_scale
        # Per-GAME recentering of the score utility (P5-5d K1): None (uncentered,
        # byte-identical) or "game" — each self-play game AND each arena game
        # recenters the blended predict on its initial board (after the komi
        # draw), so the utility rewards margin relative to the game's starting
        # expectation instead of pulling every won game toward the wipeout.
        self.score_center = score_center
        # Komi-retention gate (P5-5d K3, telemetry only — no rng, no training-
        # path change). `retention_buckets`: None (terciles of komi_range) or
        # (lo_edge, hi_edge) — per-iteration Black settled-win at komi <= lo vs
        # >= hi, K2 tail games excluded (see pushgo/az/retention.py).
        # `retention_alarm`: None (off) or (min_gap, n_consec) — flag the run
        # ERODED once the gap reads below min_gap for n_consec consecutive
        # iterations of THIS process (pre-registered thresholds live in the
        # K5/K6 docs). The gap history is per-Coach: a warm-start resume
        # restarts the window — see retention_eroded's scope note for the
        # post-hoc recompute rule a resumable gated run must pin.
        self.retention_buckets = retention_buckets
        self.retention_alarm = retention_alarm
        self._retention_gaps = []
        self.checkpoint_dir = checkpoint_dir
        self.rng = rng or random.Random()
        self.replay: deque = deque()

    # -- search helpers -------------------------------------------------
    def _mcts(self, predict, sims, game=None):
        # Root Dirichlet noise is requested per call via `get_action_prob(...,
        # add_noise=)`, not baked into the tree, so the MCTS object itself takes
        # no noise flag (ROADMAP P1-6: dropped the unused `with_noise` param).
        from .mcts import MCTS  # local import keeps the module graph lean
        return MCTS(game or self.game, predict, c_puct=self.c_puct, num_sims=sims,
                    dirichlet_alpha=self.dirichlet_alpha,
                    dirichlet_eps=self.dirichlet_eps, rng=self.rng)

    def _attach_retention(self, summary) -> None:
        """P5-5d K3: turn this iteration's settle margins into the live komi-
        retention read (+ the erosion alarm when configured). Telemetry only —
        requires komi-VARIED settled games (komi_range + settle margins), else
        attaches nothing. The gap history accumulates across iterations so the
        alarm's consecutive-window criterion is evaluated live."""
        if self.komi_range is None or "settle" not in summary:
            return
        from .retention import retention_eroded, retention_from_margins
        ret = retention_from_margins(summary["settle"]["margins"],
                                     self.komi_range,
                                     buckets=self.retention_buckets)
        self._retention_gaps.append(ret["gap"])
        if self.retention_alarm is not None:
            ret["eroded"] = retention_eroded(self._retention_gaps,
                                             self.retention_alarm[0],
                                             self.retention_alarm[1])
        summary["retention"] = ret

    def _selfplay_params(self) -> dict:
        """The self-play knobs as a picklable dict (shared by the sequential path
        and the parallel workers, ROADMAP P6-2)."""
        from .selfplay import selfplay_params
        return selfplay_params(
            sims=self.mcts_sims, search=self.search,
            temp_threshold=self.temp_threshold, c_puct=self.c_puct,
            dirichlet_alpha=self.dirichlet_alpha, dirichlet_eps=self.dirichlet_eps,
            gumbel_actions=self.gumbel_actions, gumbel_c_visit=self.gumbel_c_visit,
            augment_symmetries=self.augment_symmetries, komi_range=self.komi_range,
            komi_tail=self.komi_tail, settle=self.settle,
            score_utility=self.score_utility,
            score_scale=self.score_scale, score_center=self.score_center)

    def _blended_predict(self, net):
        """The self-play/arena leaf-eval callable for `net`: the plain
        `net.predict`, or — when score_utility > 0 (P5-5d) — the margin-blended
        wrapper over `net.predict_full`. OFF returns `net.predict` ITSELF (the
        same object as before this feature existed), so the default path's
        byte-identity is auditable by inspection."""
        if not self.score_utility:
            return net.predict
        from .mcts import score_utility_predict
        scale = self.score_scale or float(self.game.n ** 2)
        return score_utility_predict(net.predict_full,
                                     coeff=self.score_utility, scale=scale)

    def _select_eval(self, mcts, canonical):
        """Greedy action for an evaluation move, per self.search."""
        if self.search == "gumbel":
            a, _ = mcts.get_action_gumbel(canonical, num_actions=self.gumbel_actions,
                                          add_gumbel=False,   # deterministic
                                          c_visit=self.gumbel_c_visit)
            return a
        pi = mcts.get_action_prob(canonical, temp=0.0, add_noise=False)
        return max(range(len(pi)), key=pi.__getitem__)

    # -- self-play ------------------------------------------------------
    def self_play_game(self):
        """One self-play game → (examples, plies, hit_cap, info), via the shared
        `selfplay.selfplay_game` (same logic, with `self.rng`) so the sequential
        path stays bit-identical while the parallel workers reuse the same code.
        """
        from .selfplay import selfplay_game
        return selfplay_game(self.game, self._blended_predict(self.net),
                             self._selfplay_params(), self.rng)

    # -- evaluation (paired, colour-swapped arena) ----------------------
    def _play_match(self, black_predict, white_predict, game=None) -> float:
        """Play one game; return +1 if Black wins, -1 if White wins.

        `game` (default `self.game`) lets the komi-randomized arena play the
        match at a different komi (both the scoring and — via the positions'
        `rules` — the komi input plane of a komi-conditioned net)."""
        game = game or self.game
        bm = self._mcts(black_predict, self.eval_sims, game)
        wm = self._mcts(white_predict, self.eval_sims, game)
        board, cur, ply = game.getInitBoard(), 1, 0
        if self.score_center == "game":
            # P5-5d K1: the arena's two blended wrappers are built ONCE in
            # learn() and shared across every arena game, so the per-game
            # center is refreshed here, on this game's initial board (which
            # carries the pair's drawn komi under arena_komi_range). A plain
            # predict has no `recenter` -> no-op; flag off -> byte-identical.
            for p in (black_predict, white_predict):
                recenter = getattr(p, "recenter", None)
                if recenter is not None:
                    recenter(board)
        while True:
            mcts = bm if cur == 1 else wm
            canonical = game.getCanonicalForm(board, cur)
            a = self._select_eval(mcts, canonical)
            board, cur = game.getNextState(board, cur, a)
            ply += 1
            r = game.getGameEnded(board, cur)
            if r != 0:
                return r if cur == 1 else -r      # value for Black
            if ply > 10_000:
                return 0.0

    def arena(self, new_predict, old_predict, n: int) -> int:
        """Return how many of n colour-swapped games the NEW net won.

        With `arena_komi_range` set, each colour-swapped PAIR plays at one komi
        drawn from the half-integers in the range (both games of the pair share
        it, keeping the pairing a same-conditions colour swap). Gated on the
        attribute so the default fixed-komi path draws no rng and stays
        byte-identical."""
        new_wins = 0
        game = None                              # None -> self.game in _play_match
        for i in range(n):
            if self.arena_komi_range is not None and i % 2 == 0:
                from .selfplay import half_integer_komis
                komi = self.rng.choice(half_integer_komis(*self.arena_komi_range))
                game = self.game.with_komi(komi)
            if i % 2 == 0:
                black_val = self._play_match(new_predict, old_predict, game)
                new_value = black_val            # new played Black
            else:
                black_val = self._play_match(old_predict, new_predict, game)
                new_value = -black_val           # new played White
            if new_value > 0:
                new_wins += 1
        return new_wins

    # -- the loop -------------------------------------------------------
    def learn(self, on_iter=None) -> list[dict]:
        # on_iter(summary) is called once per iteration AS IT COMPLETES (so a
        # launcher can stream per-iter progress to a log live, instead of only
        # after the whole run). Default None ⇒ unchanged behaviour.
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        summaries = []
        # A PERSISTENT self-play worker pool (P6-2), built once so the spawn +
        # torch-import cost is amortized across all iterations (not re-paid each).
        sp_pool = None
        if self.parallel_workers and self.selfplay_build is not None:
            from .parallel import SelfPlayPool
            payload = {**self.selfplay_build, "params": self._selfplay_params()}
            sp_pool = SelfPlayPool(payload, self.parallel_workers)
        try:
            summaries = self._learn_loop(sp_pool, on_iter)
        finally:
            if sp_pool is not None:
                sp_pool.close()
        return summaries

    def _learn_loop(self, sp_pool, on_iter=None) -> list[dict]:
        summaries = []
        for it in range(self.num_iters):
            sp_t0 = time.perf_counter()
            if sp_pool is not None:
                # Reproducible multiprocess self-play: write the current net, fan
                # games to workers keyed per (master_seed, iter, game_index).
                self.net.save_checkpoint(self.checkpoint_dir, "selfplay_net.pt")
                wpath = os.path.join(self.checkpoint_dir, "selfplay_net.pt")
                bucket, cap_hits, infos = sp_pool.run(wpath, self.games_per_iter,
                                                      it, self.master_seed)
            else:
                bucket, cap_hits, infos = [], 0, []
                for _ in range(self.games_per_iter):
                    ex, _ply, hit, info = self.self_play_game()
                    bucket.extend(ex)
                    cap_hits += int(hit)
                    if info:
                        infos.append(info)
            sp_secs = time.perf_counter() - sp_t0
            self.replay.append(bucket)
            while len(self.replay) > self.replay_window:
                self.replay.popleft()
            train_examples = [e for b in self.replay for e in b]

            # snapshot the pre-train net, then train, then eval-gate
            self.net.save_checkpoint(self.checkpoint_dir, "prev.pt")
            prev = self.make_net()
            prev.load_checkpoint(self.checkpoint_dir, "prev.pt")
            trace = self.net.train(train_examples, epochs=self.train_epochs,
                                   batch_size=self.batch_size)

            if self.arena_games:
                # Gate with the SAME (possibly margin-blended) predict the
                # self-play data generator uses, so accept/reject judges the
                # agent being trained; with score_utility == 0 these are the
                # nets' plain predicts, byte-identical to before.
                new_wins = self.arena(self._blended_predict(self.net),
                                      self._blended_predict(prev), self.arena_games)
                accepted = new_wins / self.arena_games >= self.accept_threshold
            else:
                new_wins, accepted = 0, True
            if not accepted:
                self.net.load_checkpoint(self.checkpoint_dir, "prev.pt")  # revert
            self.net.save_checkpoint(self.checkpoint_dir, f"iter_{it}.pt")
            if accepted:
                self.net.save_checkpoint(self.checkpoint_dir, "best.pt")

            summary = {
                "iter": it,
                "examples": len(bucket),
                "cap_hit_rate": cap_hits / self.games_per_iter,
                "selfplay_secs": round(sp_secs, 2),
                "loss_start": trace[0] if trace else None,
                "loss_end": trace[-1] if trace else None,
                "arena_new_wins": new_wins,
                "accepted": accepted,
            }
            if infos:
                summary["settle"] = _sum_settle_infos(infos)
            self._attach_retention(summary)
            if self.arena_games:
                # State the eval-gate decision's uncertainty (ROADMAP P2-4): a
                # Wilson CI on the arena win-rate, so a borderline accept at a
                # small arena size is visibly noisy rather than falsely crisp.
                from pushgo.stats import wilson
                p, lo, hi = wilson(new_wins, self.arena_games)
                summary["arena_winrate"] = p
                summary["arena_ci"] = [lo, hi]
            if self.strength_probe is not None:
                # measure the finalized (post-gate) net vs the fixed anchor
                summary["strength"] = self.strength_probe(self.net.predict)
            summaries.append(summary)
            if on_iter is not None:
                on_iter(summary)
        return summaries
